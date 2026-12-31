import os
import shutil
from copy import deepcopy
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset

from bergson.collection import collect_gradients
from bergson.collector.low_rank import LowRankQueryCollector
from bergson.config.config import (
    DataConfig,
    IndexConfig,
    PreprocessConfig,
    QuerySetConfig,
    ScoreConfig,
)
from bergson.data import allocate_batches, load_gradients
from bergson.distributed import (
    DIST_TIMEOUT,
    cap_world_size_to_dataset,
    launch_distributed_run,
    parent_barrier,
)
from bergson.process_grads import normalize_flat_grad
from bergson.utils.batch_size import maybe_auto_batch_size
from bergson.utils.utils import (
    convert_precision_to_torch,
    dist_backend,
    dist_device_id,
    get_device_index,
    setup_reproducibility,
)
from bergson.utils.worker_utils import (
    create_processor,
    setup_data_pipeline,
    setup_model_and_peft,
)


def build_worker(
    rank: int,  # global
    local_rank: int,  # local
    world_size: int,
    index_cfg: IndexConfig,
    preprocess_cfg: PreprocessConfig,
    ds: Dataset,
    low_rank: ScoreConfig | None = None,
):
    """
    Build worker executed per rank to collect gradients to populate the
    on-disk index.

    Parameters
    ----------
    rank : int
        Distributed rank / GPU ID for this worker.
    local_rank : int
        Local rank / GPU ID for this worker on the node.
    world_size : int
        Total number of workers participating in the run.
    index_cfg : IndexConfig
        Specifies the model, tokenizer, PEFT adapters, and other settings.
    preprocess_cfg : PreprocessConfig
        Specifies preprocessing strategy (preconditioning, unit normalization,
        aggregation).
    ds : Dataset
        The entire dataset to be processed. A subset is assigned to each worker.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(get_device_index(local_rank))

    # These should be set by the main process
    if world_size > 1:
        addr = os.environ.get("MASTER_ADDR", "localhost")
        port = os.environ.get("MASTER_PORT", "29500")

        dist.init_process_group(
            dist_backend(),
            init_method=f"tcp://{addr}:{port}",
            device_id=dist_device_id(local_rank),
            rank=rank,
            timeout=DIST_TIMEOUT,
            world_size=world_size,
        )

    model, target_modules = setup_model_and_peft(index_cfg)
    processor = create_processor(model, index_cfg, target_modules)

    attention_cfgs = {
        module: index_cfg.attention for module in index_cfg.split_attention_modules
    }

    maybe_auto_batch_size(
        index_cfg,
        model,
        ds,
        processor,
        target_modules,
        attention_cfgs,
        preprocess_cfg,
    )

    kwargs = {
        "model": model,
        "data": ds,
        "processor": processor,
        "cfg": index_cfg,
        "target_modules": target_modules,
        "attention_cfgs": attention_cfgs,
        "preprocess_cfg": preprocess_cfg,
    }

    batches = allocate_batches(
        ds["length"][:],
        index_cfg.token_batch_size,
        max_batch_size=index_cfg.max_batch_size,
    )
    if low_rank is not None:
        assert low_rank.query_rank is not None
        dtype = (
            convert_precision_to_torch(low_rank.precision)
            if low_rank.precision != "auto"
            else None
        )
        kwargs["collector_cls"] = partial(
            LowRankQueryCollector,
            query_rank=low_rank.query_rank,
            full_svd=low_rank.query_full_svd,
            query_dtype=dtype,
        )
    kwargs["batches"] = batches
    collect_gradients(**kwargs)


def build(
    index_cfg: IndexConfig,
    preprocess_cfg: PreprocessConfig,
    *,
    low_rank: ScoreConfig | None = None,
):
    """
    Convert a dataset to an on-disk index.

    Parameters
    ----------
    index_cfg : IndexConfig
        Specifies the run path, dataset, model, tokenizer, PEFT adapters,
        and many other gradient collection settings.
    preprocess_cfg : PreprocessConfig
        Preprocessing configuration for gradient normalization, preconditioning,
        and aggregation.
    low_rank : ScoreConfig | None
        For individual influence queries, solve and save factors during collection
        using this rank, SVD method and score precision.
    """
    if index_cfg.debug:
        setup_reproducibility()

    index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    ds, _ = setup_data_pipeline(index_cfg)

    dist_cfg = index_cfg.distributed
    if isinstance(ds, Dataset) and len(ds) < dist_cfg.world_size:
        dist_cfg = cap_world_size_to_dataset(index_cfg.distributed, len(ds))
        print(
            f"reducing to nnode=1 and nproc_per_node={dist_cfg.nproc_per_node} for step"
        )

    launch_distributed_run(
        "build",
        build_worker,
        [index_cfg, preprocess_cfg, ds, low_rank],
        dist_cfg,
    )

    if dist_cfg.rank == 0:
        shutil.move(index_cfg.partial_run_path, index_cfg.run_path)

    if dist_cfg.world_size < index_cfg.distributed.world_size:
        parent_barrier(index_cfg.distributed)


def build_query(
    index_cfg: IndexConfig,
    query_set_cfg: QuerySetConfig,
    preprocess_cfg: PreprocessConfig,
) -> str:
    """Build the query index at ``index_cfg.run_path`` and return its path.
    ``query_set_cfg.path`` names an index built earlier and is returned as is.
    ``index_cfg`` carries the model, projection and collection settings; the
    dataset and aggregation come from ``query_set_cfg``.

    Aggregating collapses per-token query gradients into one target gradient,
    so a per-token query index is built per example instead.
    """
    if query_set_cfg.contrast is not None and query_set_cfg.aggregation == "none":
        raise ValueError("query.contrast needs query.aggregation 'mean' or 'sum'")
    if query_set_cfg.path:
        if not os.path.exists(query_set_cfg.path):
            raise FileNotFoundError(
                f"query_set_cfg.path does not exist: {query_set_cfg.path}"
            )
        return query_set_cfg.path

    # Imported here: cli.commands imports this module.
    from bergson.cli.commands import Build, save_run_config

    index_cfg.data = query_set_cfg.to_data()
    if index_cfg.data.span_column:
        raise ValueError(
            "span_column attributes training data; a query's rows are its "
            "documents or their aggregate."
        )
    preprocess_cfg = deepcopy(preprocess_cfg)
    preprocess_cfg.aggregation = query_set_cfg.aggregation
    if query_set_cfg.aggregation != "none" and index_cfg.attribute_tokens:
        print(
            "Query aggregation is not compatible with query-side token "
            "attribution; building a per-example query instead."
        )
        index_cfg.attribute_tokens = False
    save_run_config(Build(index_cfg, preprocess_cfg), index_cfg.partial_run_path)
    query_preprocess = preprocess_cfg
    if query_set_cfg.contrast is not None:
        query_preprocess = deepcopy(preprocess_cfg)
        query_preprocess.normalize_aggregated_grad = False
    build(index_cfg, query_preprocess)
    if query_set_cfg.contrast is not None:
        subtract_control(index_cfg, query_set_cfg.contrast, preprocess_cfg)
    return index_cfg.run_path


def subtract_control(
    index_cfg: IndexConfig, control: DataConfig, preprocess_cfg: PreprocessConfig
):
    """Build ``control`` under ``<run_path>/contrast`` with the query's settings
    and subtract its aggregated gradient from the query index's row in place,
    so the index holds ``mean_grad(query) - mean_grad(control)``."""
    contrast_cfg = deepcopy(index_cfg)
    contrast_cfg.data = control
    contrast_cfg.run_path = os.path.join(index_cfg.run_path, "contrast")
    contrast_preprocess = deepcopy(preprocess_cfg)
    contrast_preprocess.normalize_aggregated_grad = False
    build(contrast_cfg, contrast_preprocess)

    if index_cfg.distributed.rank != 0:
        return
    index = load_gradients(index_cfg.run_path)
    ctrl = load_gradients(contrast_cfg.run_path)
    assert index.shape == ctrl.shape == (1, index.shape[1])
    diff = torch.from_numpy(index[0].astype(np.float32) - ctrl[0].astype(np.float32))
    if preprocess_cfg.normalize_aggregated_grad:
        diff = normalize_flat_grad(diff, torch.device("cpu"))
    grads = np.memmap(
        os.path.join(index_cfg.run_path, "gradients.bin"),
        dtype=index.dtype,
        mode="r+",
        shape=index.shape,
    )
    grads[0] = diff.numpy()
    grads.flush()
