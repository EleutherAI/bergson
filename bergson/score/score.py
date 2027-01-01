import json
import os
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset, Value
from tqdm.auto import tqdm

from bergson.collection import collect_gradients
from bergson.collector.gradient_collectors import GradientCollector
from bergson.config.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.config.config_io import load_subconfig
from bergson.data import (
    allocate_batches,
    column_offsets,
    load_gradients,
    pad_and_tensor,
)
from bergson.distributed import (
    DIST_TIMEOUT,
    cap_world_size_to_dataset,
    launch_distributed_run,
    parent_barrier,
)
from bergson.hessians.preconditioner import (
    DensePreconditioner,
    FactoredPreconditioner,
    JointDensePreconditioner,
    Preconditioner,
    is_factored_hessian,
    load_preconditioner,
)
from bergson.process_grads import normalize_and_aggregate_grads
from bergson.score.candidates import select_candidates
from bergson.score.input_influence import ATTENTION, input_token_influence
from bergson.score.low_rank_index import load_low_rank_queries
from bergson.score.score_writer import (
    MemmapSequenceScoreWriter,
    MemmapTokenScoreWriter,
)
from bergson.score.scorer import Scorer, low_rank_query
from bergson.score.token_influence import (
    check_on_gpus,
    check_token_influence_supported,
    input_slope,
    output_token_influence,
    query_directions,
)
from bergson.spans import TOKEN_INFLUENCE_SHIFT, span_gather
from bergson.utils.utils import (
    convert_precision_to_torch,
    dist_backend,
    dist_device_id,
    get_device,
    get_device_index,
    get_gradient_dtype,
)
from bergson.utils.worker_utils import (
    create_processor,
    processor_for,
    setup_data_pipeline,
    setup_model_and_peft,
)


def get_query_grads(
    score_cfg: ScoreConfig,
    query_range: tuple[int, int] | None = None,
) -> tuple[dict[str, torch.Tensor], PreprocessConfig]:
    """
    Load query gradients from the mmap index and return as a dict of tensors.

    ``query_range`` selects a half-open row slice of the query set; ``None``
    loads all queries.

    Returns
    -------
    tuple[dict[str, torch.Tensor], bool]
        The query gradients and whether they were already preconditioned
        (e.g. during a reduce step).
    """
    query_path = Path(score_cfg.query_path)
    if not query_path.exists():
        raise FileNotFoundError(
            f"Query dataset not found at {score_cfg.query_path}. "
            "Please build a query dataset index first."
        )

    with open(query_path / "info.json", "r") as f:
        metadata = json.load(f)
        if "query_rank" in metadata:
            raise ValueError(
                "Saved low-rank queries have no dense gradients. Use create_scorer."
            )
        grad_sizes = metadata["grad_sizes"]
        target_modules = list(grad_sizes)

    preprocess_cfg = (
        load_subconfig(query_path, "preprocess_cfg", PreprocessConfig)
        or PreprocessConfig()
    )

    if not score_cfg.modules:
        score_cfg.modules = target_modules

    mmap = load_gradients(Path(score_cfg.query_path))
    if query_range is not None:
        mmap = mmap[query_range[0] : query_range[1]]

    # Cast to float32 only for dtypes not natively supported by numpy (e.g. bfloat16)
    needs_cast = not np.issubdtype(mmap.dtype, np.floating)
    grads: dict[str, torch.Tensor] = {}
    for name, (lo, hi) in column_offsets(grad_sizes).items():
        if name not in target_modules:
            continue
        sliced = mmap[:, lo:hi]
        if needs_cast:
            grads[name] = torch.from_numpy(sliced.astype(np.float32))
        else:
            grads[name] = torch.from_numpy(sliced.copy())

    return grads, preprocess_cfg


def _make_split_hessian(
    hessians: dict[str, torch.Tensor],
    modules: list[str],
    device: torch.device,
    dtype: torch.dtype,
):
    """Build a per-batch index transform for split (two-sided) preconditioning."""
    # `hessians` is fp32; cast to the scoring dtype so the per-batch bmm matches.
    stacked = torch.stack([hessians[m] for m in modules]).to(dtype)

    def transform(
        grads: dict[str, torch.Tensor],
        _modules: list[str] = modules,
        _stacked: torch.Tensor = stacked,
        _device: torch.device = device,
        _dtype: torch.dtype = dtype,
    ) -> dict[str, torch.Tensor]:
        g = torch.stack(
            [grads[m].to(_device, _dtype, non_blocking=True) for m in _modules],
            dim=1,
        )
        result = torch.bmm(g.permute(1, 0, 2), _stacked).permute(1, 0, 2)
        return {m: result[:, i] for i, m in enumerate(_modules)}

    return transform


def _factored_shapes(
    score_cfg: ScoreConfig, preconditioner: Preconditioner | None
) -> dict[str, tuple[int, int]]:
    """The ``[out, in]`` shapes of the query gradients that ``preconditioner``, or
    an earlier step, preconditioned with a factored Hessian."""
    if isinstance(preconditioner, FactoredPreconditioner):
        eigen_g, eigen_a = preconditioner.eigen_g, preconditioner.eigen_a
        return {m: (eigen_g[m].shape[1], eigen_a[m].shape[1]) for m in eigen_a}
    with open(Path(score_cfg.query_path) / "info.json") as f:
        return json.load(f).get("module_shapes", {})


def create_scorer(
    path: Path,
    data: Dataset,
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    device: torch.device,
    dtype: torch.dtype,
    *,
    attribute_tokens: bool = False,
    span_column: str | None = None,
    query_range: tuple[int, int] | None = None,
    num_queries_total: int | None = None,
) -> Scorer:
    """Create a Scorer with MemmapScoreWriter for disk-based scoring.

    Loads query gradients from disk, preprocesses them if not already
    preprocessed, and constructs the Scorer.

    * Loads hessian from ``preprocess_cfg.hessian_path``.
    * Applies to query grads once here (unless already preconditioned).
    * Normalizes and aggregates (unless already done).
    * Builds an ``index_transform`` closure for per-batch index
      preconditioning in split mode (``unit_normalize=True``).

    ``query_range`` scores only that row slice of the query set, writing its
    columns at the matching offset of the full-width (``num_queries_total``)
    score file.

    Queries preconditioned with a factored Hessian, here or upstream, are cut to
    ``score_cfg.query_rank`` when it is set.
    """
    if query_range is not None and score_cfg.score != "individual":
        raise ValueError(
            "query_batch_size requires score='individual': 'nearest' reduces "
            "over all queries, which per-chunk passes would compute wrongly."
        )

    full_queries, query_low_rank, num_queries, index_transform = _prepare_queries(
        score_cfg, preprocess_cfg, device, dtype, query_range
    )
    modules = score_cfg.modules
    if score_cfg.score == "nearest":
        # 'nearest' maxes over all queries, producing a single column.
        num_scores = 1
    else:
        num_scores = num_queries_total if num_queries_total is not None else num_queries
    if span_column is not None:
        writer = MemmapTokenScoreWriter.from_spans(
            path,
            data,
            num_scores,
            span_column,
            TOKEN_INFLUENCE_SHIFT[score_cfg.token_influence],
            dtype=dtype,
        )
    elif attribute_tokens:
        writer = MemmapTokenScoreWriter.from_dataset(
            path,
            data,
            num_scores,
            dtype=dtype,
        )
    else:
        writer = MemmapSequenceScoreWriter(path, len(data), num_scores, dtype=dtype)

    return Scorer(
        query_grads=full_queries,
        modules=modules,
        writer=writer,
        device=device,
        dtype=dtype,
        unit_normalize=preprocess_cfg.unit_normalize,
        score_mode=score_cfg.score,
        attribute_tokens=attribute_tokens,
        index_transform=index_transform,
        query_offset=query_range[0] if query_range is not None else 0,
        query_low_rank=query_low_rank,
    )


def _prepare_queries(
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    device: torch.device,
    dtype: torch.dtype,
    query_range: tuple[int, int] | None,
):
    """Prepare dense queries or map factors already solved at build time."""
    path = Path(score_cfg.query_path)
    if (path / "query_factors.bin").is_file():
        info = json.loads((path / "info.json").read_text())
        dense, factors, count = load_low_rank_queries(
            score_cfg, preprocess_cfg, info, query_range
        )
        return dense, factors, count, None

    query_grads, query_preprocess_cfg = get_query_grads(score_cfg, query_range)

    # Load hessian: H^(-1/2) for split, H^(-1) for one-sided.
    preconditioner = load_preconditioner(
        preprocess_cfg.hessian_path,
        inversion_cfg=preprocess_cfg.inversion_cfg,
        power=-0.5 if preprocess_cfg.unit_normalize else -1.0,
        ev_correction=preprocess_cfg.ev_correction,
        device=device,
    )

    # In split (two-sided) mode both sides get H^(-1/2); build a per-batch
    # transform applying it to the index gradients as they stream in. The dense
    # case uses a batched matmul over the per-module ``h_inv`` matrices; the
    # factored case reuses ``apply`` (rotate / scale / rotate back per batch).
    if preconditioner is None or not preprocess_cfg.unit_normalize:
        index_transform = None
    elif isinstance(preconditioner, DensePreconditioner):
        index_transform = _make_split_hessian(
            preconditioner.h_inv, score_cfg.modules, device, dtype
        )
    else:
        index_transform = preconditioner.apply

    # Maybe apply aggregation if it hasn't already been applied.
    normalize_aggregated_grad = (
        False
        if query_preprocess_cfg.normalize_aggregated_grad
        else preprocess_cfg.normalize_aggregated_grad
    )
    aggregation = (
        "none"
        if query_preprocess_cfg.aggregation != "none"
        else preprocess_cfg.aggregation
    )
    unit_normalize = (
        False if query_preprocess_cfg.unit_normalize else preprocess_cfg.unit_normalize
    )

    if query_range is not None and aggregation != "none":
        raise ValueError(
            "query_batch_size requires aggregation='none': aggregation mixes "
            "gradients across queries, which a row slice would corrupt."
        )
    rank = score_cfg.query_rank
    shapes = _factored_shapes(score_cfg, preconditioner) if rank else {}

    # Take one module at a time where nothing mixes them, so that the full query
    # gradients are never all on the device.
    mixes_modules = (
        aggregation != "none"
        or unit_normalize
        or isinstance(preconditioner, JointDensePreconditioner)
    )
    modules = score_cfg.modules
    num_queries = len(query_grads[modules[0]]) if aggregation == "none" else 1
    full_queries, query_low_rank = {}, {}
    for names in [modules] if mixes_modules else [[m] for m in modules]:
        grads = {name: query_grads.pop(name) for name in names}
        # Precondition the query once here, unless it was already applied upstream
        # (e.g. during reduce, recorded in the query's saved preprocess_cfg).
        if preconditioner is not None and not query_preprocess_cfg.hessian_path:
            grads = preconditioner.apply(grads)
        grads = normalize_and_aggregate_grads(
            grads,
            names,
            unit_normalize=unit_normalize,
            device=device,
            aggregate_grads=aggregation,
            normalize_aggregated_grad=normalize_aggregated_grad,
            dtype=dtype,
        )
        for name, grad in grads.items():
            shape = shapes.get(name)
            if rank is None or shape is None or min(shape) <= rank:
                full_queries[name] = grad
                continue
            left, right = low_rank_query(grad, shape, rank, score_cfg.query_full_svd)
            query_low_rank[name] = (left.to(dtype), right.to(dtype))

    return full_queries, query_low_rank, num_queries, index_transform


def score_worker(
    rank: int,  # global
    local_rank: int,  # local
    world_size: int,
    index_cfg: IndexConfig,
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    ds: Dataset,
):
    """
    Score worker executed per rank to produce and score gradients against a query.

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
    score_cfg : ScoreConfig
        Score configuration specifying query path, target modules, and scoring
        method (mean/nearest/individual).
    preprocess_cfg : PreprocessConfig
        Preprocessing configuration for gradient normalization/preconditioning.
    ds : Dataset
        The entire dataset to be indexed. A subset is assigned to each worker.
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

    kwargs = {
        "model": model,
        "data": ds,
        "processor": processor,
        "cfg": index_cfg,
        "target_modules": target_modules,
        "attention_cfgs": attention_cfgs,
    }

    score_dtype = (
        convert_precision_to_torch(score_cfg.precision)
        if score_cfg.precision != "auto"
        else get_gradient_dtype(model)
    )
    score_device = torch.device(get_device(local_rank))

    kwargs["batches"] = allocate_batches(
        ds["length"][:],
        index_cfg.token_batch_size,
        max_batch_size=index_cfg.max_batch_size,
    )

    with open(Path(score_cfg.query_path) / "info.json") as f:
        num_queries = json.load(f)["num_grads"]
    qbs = score_cfg.query_batch_size
    if qbs is None or qbs >= num_queries:
        query_ranges = [None]
    else:
        # Every rank loops the same slices so the collectives inside
        # collect_gradients stay aligned.
        query_ranges = [
            (start, min(start + qbs, num_queries))
            for start in range(0, num_queries, qbs)
        ]

    scorer_cfg = preprocess_cfg
    if index_cfg.projection_target == "global" and preprocess_cfg.hessian_path:
        # The collector preconditions the gradients before projecting them, as the
        # query was.
        kwargs["preprocess_cfg"] = preprocess_cfg
        scorer_cfg = replace(preprocess_cfg, hessian_path=None)

    for query_range in query_ranges:
        kwargs["scorer"] = create_scorer(
            index_cfg.partial_run_path,
            ds,
            score_cfg,
            scorer_cfg,
            device=score_device,
            dtype=score_dtype,
            attribute_tokens=index_cfg.attribute_tokens,
            span_column=index_cfg.data.span_column,
            query_range=query_range,
            num_queries_total=num_queries,
        )

        collect_gradients(**kwargs)
        kwargs["scorer"].writer.flush()
        del kwargs["scorer"]


def token_influence_worker(
    rank: int,
    local_rank: int,
    world_size: int,
    index_cfg: IndexConfig,
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    ds: Dataset,
):
    """Score every loss term or input token in ``ds`` by its rate of change
    along the query."""
    if torch.cuda.is_available():
        torch.cuda.set_device(get_device_index(local_rank))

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

    span_column = index_cfg.data.span_column
    # The fused attention kernels don't implement forward-mode derivatives.
    model, target_modules = setup_model_and_peft(
        index_cfg,
        device_map_auto=score_cfg.device_map_auto,
        attn_implementation=(
            ATTENTION if score_cfg.token_influence == "input" else "eager"
        ),
    )
    # Dropout would give each query column its own random model.
    model.eval()
    check_on_gpus(model)
    # Saves the processor config beside the scores, as score_worker does.
    create_processor(model, index_cfg, target_modules)
    device = torch.device(get_device(local_rank))

    scorer = create_scorer(
        index_cfg.partial_run_path,
        ds,
        score_cfg,
        preprocess_cfg,
        device=device,
        dtype=(
            convert_precision_to_torch(score_cfg.precision)
            if score_cfg.precision != "auto"
            else get_gradient_dtype(model)
        ),
        attribute_tokens=index_cfg.attribute_tokens,
        span_column=span_column,
    )
    directions = query_directions(
        model,
        {**scorer.query_grads_t, **scorer.query_low_rank},
        GradientCollector.discover_targets(
            model.base_model,
            target_modules,
            index_cfg.include_bias,
            index_cfg.filter_modules,
        ),
    )
    # The directions hold the query blocks they need, each on its weight's GPU.
    scorer.query_grads_t.clear()
    scorer.query_low_rank.clear()

    per_doc_losses = torch.zeros(len(ds), device=device, dtype=torch.float32)
    batches = allocate_batches(
        ds["length"][:],
        index_cfg.token_batch_size,
        max_batch_size=index_cfg.max_batch_size,
    )
    influence_fn = {
        "output": output_token_influence,
        "input": partial(input_token_influence, window=score_cfg.input_window),
        "input_slope": input_slope,
    }[score_cfg.token_influence]
    for indices in tqdm(
        batches, desc=f"Scoring {score_cfg.token_influence} token influence"
    ):
        batch = ds[indices]
        x, y, _, collection_mask = pad_and_tensor(
            batch["input_ids"],
            labels=batch.get("labels"),
            device=device,
            sync_max_len=False,
        )
        rates, losses = influence_fn(
            model, x, y, directions, index_cfg, batch.get("advantage")
        )
        per_doc_losses[indices] = losses
        if score_cfg.token_influence == "output":
            # Row t of a ragged store is the loss on token t + 1.
            rates = torch.cat([rates, rates.new_zeros(rates[:, :1].shape)], dim=1)
        if index_cfg.attribute_tokens:
            # A document's last input token feeds no loss term, so dropping
            # its always-zero input row loses nothing.
            rates = rates[collection_mask]
        elif span_column is not None:
            index, valid = span_gather(
                batch,
                span_column,
                rates.shape[1],
                rates.device,
                TOKEN_INFLUENCE_SHIFT["output"],
            )
            rates = rates.flatten(0, 1)[index].mul_(valid.unsqueeze(-1)).sum(dim=1)
        else:
            rates = rates.sum(dim=1)
        scorer.write_scores(indices, rates)

    scorer.writer.flush()

    # The dataset beside the scores, as GradientCollector.teardown saves it.
    if dist.is_initialized():
        dist.reduce(per_doc_losses, dst=0)
    if rank == 0:
        data = ds.remove_columns(["input_ids"]) if index_cfg.drop_columns else ds
        data = data.add_column(
            "loss",
            per_doc_losses.cpu().numpy(),
            feature=Value("float32"),
            new_fingerprint="loss",
        )
        data.save_to_disk(str(index_cfg.partial_run_path / "data.hf"))


def uses_forward_mode(
    index_cfg: IndexConfig, score_cfg: ScoreConfig, preprocess_cfg: PreprocessConfig
) -> bool:
    """Whether the rows are scored with forward-mode passes along the queries.
    Raises if those don't support the run's settings."""
    # Per-example scores are the same either way, and the gradient path is cheaper.
    per_token = index_cfg.attribute_tokens or index_cfg.data.span_column is not None
    forward_mode = score_cfg.token_influence != "gradient" and (
        per_token or score_cfg.token_influence != "output"
    )
    if score_cfg.input_window is not None and (
        score_cfg.token_influence != "input" or score_cfg.input_window < 1
    ):
        raise ValueError(
            "input_window needs token_influence='input' and must be "
            f"at least 1, but it is {score_cfg.input_window} with "
            f"token_influence={score_cfg.token_influence!r}."
        )
    if forward_mode:
        check_token_influence_supported(
            index_cfg, preprocess_cfg, score_cfg.token_influence
        )
    return forward_mode


def score_dataset(
    index_cfg: IndexConfig,
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
):
    """
    Score a dataset against an existing gradient index.

    Parameters
    ----------
    index_cfg : IndexConfig
        Specifies the run path, dataset, model, tokenizer, PEFT adapters,
        and other gradient collection settings.
    score_cfg : ScoreConfig
        Specifies the query path, target modules, and scoring method
        (mean/nearest/individual).
    preprocess_cfg : PreprocessConfig
        Preprocessing configuration for gradient normalization/preconditioning.
    """
    # A factored (EKFAC) preconditioner needs full, unprojected gradients, which
    # a global projection preconditions before projecting them.
    if (
        preprocess_cfg.hessian_path
        and index_cfg.projection_dim != 0
        and index_cfg.projection_target != "global"
        and is_factored_hessian(preprocess_cfg.hessian_path)
    ):
        if preprocess_cfg.unit_normalize:
            raise ValueError(
                f"Scoring with a factored (EKFAC) hessian at "
                f"{preprocess_cfg.hessian_path} and unit_normalize=True (cosine "
                f"similarity) requires projection_dim=0: split (two-sided "
                f"H^-1/2) scoring needs full, unprojected index gradients, but "
                f"index_cfg.projection_dim={index_cfg.projection_dim}. Rebuild "
                f"the index and query with projection_dim=0, or use a dense "
                f"(autocorrelation) hessian."
            )
        raise ValueError(
            f"Scoring with a factored (EKFAC) hessian at "
            f"{preprocess_cfg.hessian_path} requires projection_dim=0, but "
            f"index_cfg.projection_dim={index_cfg.projection_dim}. Rebuild the "
            f"index and query with projection_dim=0, or use a dense "
            f"(autocorrelation) hessian."
        )

    if score_cfg.candidates.scores and index_cfg.attribute_tokens:
        raise ValueError("score_cfg.candidates does not support attribute_tokens.")

    forward_mode = uses_forward_mode(index_cfg, score_cfg, preprocess_cfg)
    if score_cfg.device_map_auto and index_cfg.distributed.nnode > 1:
        raise ValueError("device_map_auto runs on a single node.")
    if score_cfg.device_map_auto and not (
        forward_mode and score_cfg.token_influence == "output"
    ):
        raise ValueError(
            "device_map_auto needs token_influence='output' with attribute_tokens "
            "or a span_column."
        )

    processor = processor_for(index_cfg)
    processor.check_saved_projection(score_cfg.query_path, "The query")
    if preprocess_cfg.hessian_path and not is_factored_hessian(
        preprocess_cfg.hessian_path
    ):
        processor.check_saved_projection(preprocess_cfg.hessian_path, "The Hessian")

    index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    ds, _ = setup_data_pipeline(index_cfg)

    if score_cfg.candidates.scores:
        candidates = select_candidates(score_cfg.candidates, len(ds))
        print(f"Scoring {len(candidates)} of {len(ds)} rows")
        np.save(index_cfg.partial_run_path / "candidates.npy", candidates)
        ds = ds.select(candidates)

    dist_cfg = index_cfg.distributed
    if isinstance(ds, Dataset) and len(ds) < dist_cfg.world_size:
        dist_cfg = cap_world_size_to_dataset(dist_cfg, len(ds))
        print(
            f"reducing to nnode=1 and nproc_per_node={dist_cfg.nproc_per_node} for step"
        )
    # launch_distributed_run gives each process one GPU, so one process sees them all.
    if score_cfg.device_map_auto and dist_cfg.world_size > 1:
        dist_cfg = cap_world_size_to_dataset(dist_cfg, 1)
        print("reducing to one process to split the model across every GPU")

    launch_distributed_run(
        "score",
        token_influence_worker if forward_mode else score_worker,
        [index_cfg, score_cfg, preprocess_cfg, ds],
        dist_cfg,
    )

    if dist_cfg.rank == 0:
        shutil.move(index_cfg.partial_run_path, index_cfg.run_path)

    if dist_cfg.world_size < index_cfg.distributed.world_size:
        parent_barrier(index_cfg.distributed)
