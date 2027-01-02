import json
import shutil
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from ..build import build, build_query
from ..cli.commands import Score
from ..config.config import (
    AstraConfig,
    HessianConfig,
    HessianPipelineConfig,
    IndexConfig,
    InversionConfig,
    PreprocessConfig,
    ScoreConfig,
)
from ..config.config_io import save_run_config
from ..data import create_index, load_gradients, record_module_shapes
from ..distributed import launch_distributed_run
from ..score.score import score_dataset, uses_forward_mode
from ..utils.step_state import partial_path, prepare_step, promote_step
from ..utils.worker_utils import validate_run_path
from .apply_hessian import EkfacConfig, apply_worker
from .astra import AstraPaths, astra_worker, save_adam_preconditioner
from .hessian_approximations import approximate_hessians


def _step_complete(path: str, resume: bool, resumable: bool = False) -> bool:
    """Whether the step writing to `path` is already done and can be skipped.

    Clears any interrupted ``.part`` output so the step restarts cleanly,
    unless the step is `resumable` and `resume` is set.
    """
    if prepare_step(path, resume=resume, resumable=resumable):
        return False
    print(f"  Skipping (already complete at {path})")
    return True


@contextmanager
def _timed(label: str, durations: dict[str, float]):
    """Time a pipeline step and print the wall-clock duration on exit."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        durations[label] = elapsed
        print(f"  [{label}] took {elapsed:.1f}s")


def hessian_pipeline(
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    hessian_pipeline_cfg: HessianPipelineConfig,
):
    """Run the full Hessian-preconditioned influence pipeline.

    1. Prepare queries, deferring their collection when saving low-rank factors.
    2. Fit Hessian factors (kfac, tkfac, shampoo) on the training dataset.
    3. Apply the inverse Hessian to the query gradients, refining them with
       ASTRA when ``hessian_pipeline_cfg.astra.num_steps > 0``.
    4. Score each training example against the transformed query gradient.
    """
    if (
        hessian_pipeline_cfg.astra.num_steps > 0
        and index_cfg.distributed.device_map_auto
    ):
        raise ValueError(
            "ASTRA doesn't support device_map_auto; set astra.gpus_per_process."
        )
    if preprocess_cfg.unit_normalize:
        raise ValueError(
            "preprocess_cfg.unit_normalize (cosine similarity) is not "
            "supported with Kronecker-factored Hessians; hessian_pipeline "
            "only ever fits and applies a factored (kfac/tkfac/shampoo) "
            "Hessian."
        )
    # With a global projection the factors and query stay unprojected, keyed per
    # module, and only the transformed query is projected.
    global_projection = (
        index_cfg.projection_dim > 0 and index_cfg.projection_target == "global"
    )
    precondition_index = hessian_pipeline_cfg.precondition_index
    if precondition_index and not global_projection:
        raise ValueError("precondition_index needs projection_target='global'.")

    run_path = index_cfg.run_path
    method = hessian_cfg.method
    query_path = f"{run_path}/query"
    hessian_path = f"{run_path}/hessian"
    transformed_query_path = f"{run_path}/{method}_query"
    scores_path = f"{run_path}/scores"
    resume = hessian_pipeline_cfg.resume

    def _validate(cfg: IndexConfig):
        if resume and cfg.partial_run_path.exists():
            return
        validate_run_path(cfg)

    durations: dict[str, float] = {}

    # ── Step 1: Build query gradient(s) ───────────────────────────────────
    query_set_cfg = hessian_pipeline_cfg.query
    aggregation = query_set_cfg.aggregation
    limit = hessian_pipeline_cfg.stats_sample_size
    if limit is not None and limit < 0:
        raise ValueError("stats_sample_size must be nonnegative")
    save_factors = hessian_pipeline_cfg.save_low_rank_queries
    print(f"Step 1/4: Preparing query gradient(s) (aggregation={aggregation})...")
    if save_factors:
        if not score_cfg.query_rank or score_cfg.query_rank < 1:
            raise ValueError(
                "save_low_rank_queries requires a positive score_cfg.query_rank"
            )
        if (
            query_set_cfg.path
            or aggregation != "none"
            or query_set_cfg.contrast
            or query_set_cfg.span_column
        ):
            raise ValueError(
                "save_low_rank_queries requires individual queries from a dataset"
            )
        if (
            index_cfg.projection_dim
            or index_cfg.projection_target == "global"
            or hessian_pipeline_cfg.astra.num_steps
        ):
            raise ValueError(
                "save_low_rank_queries does not support projection or ASTRA"
            )
        if preprocess_cfg.hessian_path or preprocess_cfg.aggregation != "none":
            raise ValueError(
                "Saved queries already include the inverse Hessian and require "
                "preprocess_cfg.aggregation='none'."
            )
        if hessian_pipeline_cfg.inversion_cfg.inversion == "factored_tikhonov":
            raise ValueError("save_low_rank_queries does not support factored_tikhonov")
        # Check the scoring mode before spending time fitting the Hessian.
        uses_forward_mode(index_cfg, score_cfg, preprocess_cfg)
        print("  Collecting queries after the fit to save only the solved factors.")
    elif query_set_cfg.path:
        query_path = query_set_cfg.path
        print(f"  using the existing query index at {query_path}")
    elif not _step_complete(query_path, resume):
        with _timed("step1_build_query", durations):
            # The factors are projected to match the query.
            query_cfg = deepcopy(index_cfg)
            query_cfg.run_path = query_path
            if global_projection:
                query_cfg.projection_dim = 0
            _validate(query_cfg)
            build_query(query_cfg, query_set_cfg, PreprocessConfig())

    # ── Step 2: Fit Hessian factors on training data ──────────────────────
    print(f"Step 2/4: Fitting {method} factors on training data...")
    # A checkpointed fit picks up from its interrupted output.
    fit_resumable = hessian_cfg.checkpoint_interval > 0
    if not _step_complete(f"{hessian_path}/{method}", resume, fit_resumable):
        with _timed("step2_fit_hessian", durations):
            hessian_index_cfg = deepcopy(index_cfg)
            # approximate_hessians writes to this exact path; step 3 reads it
            # back from `{hessian_path}/{method}`.
            hessian_index_cfg.run_path = f"{hessian_path}/{method}"
            if global_projection:
                hessian_index_cfg.projection_dim = 0
            _validate(hessian_index_cfg)

            approximate_hessians(
                hessian_index_cfg, hessian_cfg, stats_sample_size=limit
            )

    # ── Step 3: Apply inverse Hessian to query gradients ──────────
    print(f"Step 3/4: Applying {method} inverse Hessian to query gradients...")
    build_transformed = not _step_complete(transformed_query_path, resume)
    if build_transformed and save_factors:
        with _timed("step3_build_low_rank_queries", durations):
            query_cfg = replace(
                index_cfg,
                run_path=transformed_query_path,
                data=query_set_cfg.to_data(),
                attribute_tokens=False,
                auto_batch_size=False,
            )
            _validate(query_cfg)
            build(
                query_cfg,
                PreprocessConfig(
                    hessian_path=f"{hessian_path}/{method}",
                    ev_correction=hessian_cfg.ev_correction,
                    inversion_cfg=hessian_pipeline_cfg.inversion_cfg,
                ),
                low_rank=score_cfg,
            )
    elif build_transformed:
        hessian_method_path = f"{hessian_path}/{method}"
        # Written to .part and promoted below, so an interrupted apply reruns.
        ekfac_cfg = EkfacConfig(
            hessian_method_path=hessian_method_path,
            gradient_path=query_path,
            run_path=str(partial_path(transformed_query_path)),
            ev_correction=hessian_cfg.ev_correction,
            power=-0.5 if precondition_index else -1.0,
            rotate_back=not precondition_index,
            projection_dim=index_cfg.projection_dim,
            projection_target=index_cfg.projection_target,
            projection_type=index_cfg.projection_type,
            projection_scale=index_cfg.projection_scale,
            projection_seed=index_cfg.projection_seed,
            apply_batch_size=hessian_pipeline_cfg.inversion_cfg.apply_batch_size,
            module_partitions=hessian_cfg.module_partitions,
        )
        launch_distributed_run(
            "apply_hessian",
            apply_worker,
            [ekfac_cfg, hessian_pipeline_cfg.inversion_cfg],
            index_cfg.distributed,
        )
        if index_cfg.distributed.rank == 0:
            promote_step(transformed_query_path)

    astra_cfg = hessian_pipeline_cfg.astra
    if astra_cfg.num_steps > 0:
        print(f"Step 3/4: Refining with ASTRA ({astra_cfg.num_steps} steps)...")
        astra_query_path = f"{run_path}/astra_query"
        if not _step_complete(astra_query_path, resume):
            with _timed("step3_astra", durations):
                run_astra(
                    index_cfg,
                    query_path,
                    transformed_query_path,
                    astra_query_path,
                    f"{hessian_path}/{method}",
                    hessian_pipeline_cfg.inversion_cfg,
                    astra_cfg,
                    hessian_cfg.ev_correction,
                )
        transformed_query_path = astra_query_path

    # ── Step 4: Score training examples ───────────────────────────────────
    print("Step 4/4: Scoring training data against transformed query...")
    if not _step_complete(scores_path, resume):
        score_index_cfg = deepcopy(index_cfg)
        score_index_cfg.run_path = scores_path
        score_cfg.query_path = transformed_query_path
        score_cfg.higher_is_better = True
        if precondition_index:
            preprocess_cfg = replace(
                preprocess_cfg,
                hessian_path=f"{hessian_path}/{method}",
                ev_correction=hessian_cfg.ev_correction,
                inversion_cfg=hessian_pipeline_cfg.inversion_cfg,
            )
        _validate(score_index_cfg)

        save_run_config(
            Score(score_cfg, score_index_cfg, preprocess_cfg),
            score_index_cfg.partial_run_path,
        )
        score_dataset(score_index_cfg, score_cfg, preprocess_cfg)

    print(f"Done! Scores saved to: {scores_path}")
    if durations:
        total = sum(durations.values())
        print(f"Step timings (s): {durations} | total {total:.1f}s")


def _astra_index_cfg(index_cfg: IndexConfig, astra_cfg: AstraConfig) -> IndexConfig:
    """``index_cfg`` as the ASTRA step runs it. With ``astra.gpus_per_process``
    above 1 the step runs one process per that many visible GPUs, each loading
    the whole model, in place of ``nproc_per_node`` processes and FSDP."""
    per_process = astra_cfg.gpus_per_process
    if per_process == 1:
        return index_cfg
    visible = torch.cuda.device_count()
    if visible < per_process or visible % per_process:
        raise ValueError(
            f"astra.gpus_per_process={per_process} must divide the {visible} "
            "visible GPUs."
        )
    distributed = replace(index_cfg.distributed, nproc_per_node=visible // per_process)
    return replace(index_cfg, fsdp=False, distributed=distributed)


def run_astra(
    index_cfg: IndexConfig,
    query_path: str,
    init_path: str | None,
    out_path: str,
    hessian_path: str,
    inversion_cfg: InversionConfig,
    astra_cfg: AstraConfig,
    ev_correction: bool,
    adam_preconditioner_path: str | None = None,
):
    """Refine the solutions in ``init_path`` and write them to ``out_path``.

    With ``adam_preconditioner_path`` (see :class:`AstraPaths`), or one built
    here from ``astra_cfg.adam_optimizer_state``, the damping comes from it
    instead of ``inversion_cfg`` and ``init_path`` is unused."""
    if index_cfg.distributed.nnode > 1:
        raise ValueError("ASTRA runs on a single node.")
    if index_cfg.projection_dim > 0:
        raise ValueError("ASTRA needs projection_dim=0.")

    built_path = f"{out_path}.adam_preconditioner.safetensors"
    if astra_cfg.adam_optimizer_state and not adam_preconditioner_path:
        save_adam_preconditioner(index_cfg, astra_cfg, hessian_path, built_path)
        adam_preconditioner_path = built_path

    if adam_preconditioner_path:
        init_path, dtype = None, np.dtype(np.float32)
        with safe_open(adam_preconditioner_path, framework="pt") as f:
            shapes = {n: f.get_slice(n).get_shape() for n in f.keys()}
        grad_sizes = {n: o * i for n, (o, i) in shapes.items()}
    else:
        assert init_path is not None
        dtype = load_gradients(init_path).dtype
        with open(f"{init_path}/info.json") as f:
            info = json.load(f)
        grad_sizes, shapes = info["grad_sizes"], info.get("module_shapes", {})
    part = partial_path(out_path)
    create_index(part, load_gradients(query_path).shape[0], grad_sizes, dtype)
    record_module_shapes(part, shapes)
    shutil.copy(f"{init_path or query_path}/processor_config.yaml", part)

    checkpoints = Path(f"{out_path}.checkpoints")
    paths = AstraPaths(
        query_path=query_path,
        init_path=init_path,
        hessian_path=hessian_path,
        run_path=str(part),
        checkpoint_path=str(checkpoints),
        adam_preconditioner_path=adam_preconditioner_path,
    )
    index_cfg = _astra_index_cfg(index_cfg, astra_cfg)
    launch_distributed_run(
        "astra",
        astra_worker,
        [paths, index_cfg, inversion_cfg, astra_cfg, ev_correction],
        index_cfg.distributed,
        gpus_per_process=astra_cfg.gpus_per_process,
    )
    promote_step(out_path)
    if checkpoints.is_dir():
        shutil.rmtree(checkpoints)
    if adam_preconditioner_path == built_path:
        Path(built_path).unlink()
