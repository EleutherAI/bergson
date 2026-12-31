"""Top-level orchestrator for the approximate unrolling
training-data attribution pipeline.

We follow Training Data Attribution via Approximate Unrolled Differentiation
(Bae et al.). We compute Equation (15)/(22) by first gathering Hessian approximations
that we need. In Step 6 we multiply the query gradient with (16) to get pullbacked
per-segment query gradients and in Step 7 we multiply by F_segment(sigma) (20) which
allows us to compute per-segment average scores in Step 8 that sum to the final score.

Pipeline steps
--------------
1. Per-checkpoint covariance precompute (raw cov shards only, no eigvecs).
2. Per-segment cov aggregation + eigendecomposition (one combined launch).
3. Per-checkpoint lambda in segment eigenbasis.
4. Per-segment lambda aggregation.
5. Mean query gradient at the final checkpoint.
6. Phase 1: walk query backwards via F_backward to build
query_grad_0.. query_grad_{L-1} and save at
   ``<run>/segment_{l}/query_grad/`` (query_grad_{L-1} is just the top-level query).
7. Phase 2: Apply per-segment F_segment on query_grad_l to build query_grad_segment at
   ``<run>/segment_{l}/query_grad_segment/``, or with ``approx_unrolling_cfg.astra``
   solve ``(G_l + 1 / (lr K)_l)^-1 query_grad_l`` with ASTRA (ASTRA-SOURCE), or
   ``(G_l + M_l / (lr K)_l)^-1 query_grad_l`` for Adam's ``M_l = sqrt(v_hat) + eps``.
8. Phase 3: per-segment scores at ``<run>/segment_{l}/scores/``, summed
   into ``<run>/scores/``.
"""

import gc
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from ..build import build_query
from ..config import (
    ApproxUnrollingConfig,
    HessianConfig,
    IndexConfig,
    PreprocessConfig,
    ScoreConfig,
)
from ..distributed import parent_barrier
from ..score.score import uses_forward_mode
from ..utils.logger import get_logger
from .adam_preconditioner import (
    OPTIMIZER_STATE_FILE,
    build_segment_preconditioners,
)
from .approx_unrolling_math import (
    compute_lr_times_steps_per_segment,
    score_per_segment_and_aggregate,
    walk_query_phase1,
    walk_query_phase2,
    walk_query_phase2_astra,
)
from .precompute_checkpoints import (
    precompute_checkpoint_averaged_lambdas,
    precompute_checkpoint_hessians,
)
from .segment_aggregation import (
    aggregate_segment_covariances,
    aggregate_segment_lambdas,
)
from .train_cfg_io import resolve

# Total number of steps in the full approximate unrolling pipeline. Used only for the
# user-facing "Step k/N_TOTAL_STEPS:" prefix. Bump as steps land.
_N_TOTAL_STEPS = 8


def approx_unrolling_pipeline(
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    approx_unrolling_cfg: ApproxUnrollingConfig,
):
    """Run the approximate unrolling (approximate unrolling) training-data
    attribution pipeline.

    Parameters
    ----------
    index_cfg : IndexConfig
        Base run config. ``index_cfg.run_path`` is the parent directory for
        **all** approximate unrolling artifacts (per-checkpoint outputs, per-segment
        outputs, transformed query, scores).
    hessian_cfg : HessianConfig
        EKFAC method and dtype. When ``ev_correction=True``, steps 3-4
        produce the segment-eigenbasis lambda; otherwise they're skipped.
    approx_unrolling_cfg : ApproxUnrollingConfig
        Checkpoints, segment count, query dataset, etc.
    resume : bool
        If ``True``, skip steps whose output directories already exist.
    """
    logger = get_logger("approx_unrolling_pipeline")

    # Use the Bergson training run to resolve unset config fields if present.
    approx_unrolling_cfg = resolve(approx_unrolling_cfg)

    n_ckpts = len(approx_unrolling_cfg.checkpoints)
    n_segments = approx_unrolling_cfg.segments
    if n_ckpts == 0:
        raise ValueError("approx_unrolling_cfg.checkpoints is empty.")
    if n_segments < 1:
        raise ValueError(
            f"approx_unrolling_cfg.segments must be ≥ 1, got {n_segments}."
        )
    if n_ckpts % n_segments != 0:
        raise ValueError(
            f"checkpoints ({n_ckpts}) must be divisible by segments "
            f"({n_segments}); got {n_ckpts}/{n_segments} = "
            f"{n_ckpts / n_segments:.3f} per segment."
        )

    assert hessian_cfg.ev_correction, "Approximate unrolling pipeline currently only "
    "supports EV correction on."

    score_cfg = ScoreConfig(
        higher_is_better=True,
        query_batch_size=approx_unrolling_cfg.query_batch_size,
        query_rank=approx_unrolling_cfg.query_rank,
        query_full_svd=approx_unrolling_cfg.query_full_svd,
        token_influence=approx_unrolling_cfg.token_influence,
        input_window=approx_unrolling_cfg.input_window,
    )
    # Raise on unsupported settings before the Hessian fits rather than after.
    uses_forward_mode(
        replace(index_cfg, projection_dim=0), score_cfg, PreprocessConfig()
    )

    astra_cfg = approx_unrolling_cfg.astra
    if astra_cfg.num_steps > 0:
        if astra_cfg.adam_optimizer_state:
            raise ValueError(
                "ASTRA-SOURCE reads each checkpoint's optimizer state; set "
                "use_adam_preconditioner instead of astra.adam_optimizer_state."
            )
        if index_cfg.distributed.nnode > 1:
            raise ValueError("ASTRA runs on a single node.")

    if approx_unrolling_cfg.use_adam_preconditioner:
        for ckpt in approx_unrolling_cfg.checkpoints:
            state_path = Path(ckpt) / OPTIMIZER_STATE_FILE
            if not state_path.exists():
                raise FileNotFoundError(
                    f"use_adam_preconditioner requires {state_path}; write it "
                    "during training with TrainingConfig.save_optimizer_state."
                )

    lr_times_steps_per_segment = compute_lr_times_steps_per_segment(
        approx_unrolling_cfg
    )
    if astra_cfg.num_steps > 0 and min(lr_times_steps_per_segment) <= 0:
        raise ValueError(
            "ASTRA-SOURCE damps each segment by 1 / (lr K), which needs lr K > 0; "
            f"got {lr_times_steps_per_segment}."
        )
    segment_checkpoints = [
        [
            str(c)
            for c in approx_unrolling_cfg.checkpoints[
                l * (n_ckpts // n_segments) : (l + 1) * (n_ckpts // n_segments)
            ]
        ]
        for l in range(n_segments)
    ]

    logger.info("=" * 70)
    logger.info(f"approximate unrolling pipeline -> {index_cfg.run_path}")
    logger.info(f"  base model        : {index_cfg.model}")
    logger.info(f"  checkpoints (C)   : {len(approx_unrolling_cfg.checkpoints)}")
    logger.info(f"  segments (L)      : {approx_unrolling_cfg.segments}")
    logger.info(f"  hessian method    : {hessian_cfg.method}")
    logger.info(f"  overwrite         : {index_cfg.overwrite}")
    logger.info("=" * 70)

    # ── Step 1: Per-checkpoint Hessian precompute
    logger.info(
        f"Step 1/{_N_TOTAL_STEPS}: "
        f"Precomputing {hessian_cfg.method} factors at each checkpoint..."
    )
    precompute_checkpoint_hessians(
        index_cfg,
        hessian_cfg,
        approx_unrolling_cfg,
        overwrite=index_cfg.overwrite,
    )
    # Encourage GC between expensive steps; matters most in single-GPU mode
    # where the worker ran in-process and may still hold model references.
    gc.collect()

    # ── Step 2: Per-segment covariance aggregation + eigendecomposition
    logger.info(
        f"Step 2/{_N_TOTAL_STEPS}: "
        f"Aggregating per-checkpoint covariances into segment averages..."
    )
    aggregate_segment_covariances(
        run_path=index_cfg.run_path,
        method=hessian_cfg.method,
        n_segments=n_segments,
        per_segment=n_ckpts // n_segments,
        distributed=index_cfg.distributed,
        resume=not index_cfg.overwrite,
    )

    # ── Step 3: Per-checkpoint lambda in segment eigenbasis

    logger.info(
        f"Step 3/{_N_TOTAL_STEPS}: Per-checkpoint lambda using segment eigvecs..."
    )
    precompute_checkpoint_averaged_lambdas(
        index_cfg,
        hessian_cfg,
        approx_unrolling_cfg,
        resume=not index_cfg.overwrite,
    )

    # ── Step 4: Per-segment lambda aggregation
    logger.info(
        f"Step 4/{_N_TOTAL_STEPS}: "
        f"Aggregating per-checkpoint lambdas into segment lambdas..."
    )
    aggregate_segment_lambdas(
        run_path=index_cfg.run_path,
        method=hessian_cfg.method,
        n_segments=n_segments,
        per_segment=n_ckpts // n_segments,
        distributed=index_cfg.distributed,
        resume=not index_cfg.overwrite,
    )

    # ── Step 5: Mean query gradient at the final checkpoint
    logger.info(
        f"Step 5/{_N_TOTAL_STEPS}: "
        f"Building mean query gradient at the final checkpoint..."
    )
    query_path = Path(index_cfg.run_path) / "query"
    if approx_unrolling_cfg.query.path:
        query_path = Path(approx_unrolling_cfg.query.path)
        logger.info(f"  using the existing query index at {query_path}")
    elif not index_cfg.overwrite and query_path.exists():
        logger.info(f"  skip — exists at {query_path}")
    else:
        if query_path.exists():
            shutil.rmtree(query_path)
        query_cfg = deepcopy(index_cfg)
        query_cfg.model = str(approx_unrolling_cfg.checkpoints[-1])
        query_cfg.run_path = str(query_path)
        query_cfg.projection_dim = 0
        build_query(query_cfg, approx_unrolling_cfg.query, PreprocessConfig())

    # Per-segment Adam preconditioners from the checkpoints' second moments
    preconditioner_paths: list[Path] = []
    if approx_unrolling_cfg.use_adam_preconditioner:
        logger.info("Building per-segment Adam preconditioners...")
        if index_cfg.distributed._node_rank == 0:
            preconditioner_paths = build_segment_preconditioners(
                run_path=index_cfg.run_path,
                method=hessian_cfg.method,
                checkpoints=[str(c) for c in approx_unrolling_cfg.checkpoints],
                segments=n_segments,
            )
        else:
            preconditioner_paths = [
                Path(index_cfg.run_path) / f"segment_{l}" / "preconditioner.safetensors"
                for l in range(n_segments)
            ]
        parent_barrier(index_cfg.distributed)

    # ── Step 6: Phase 1 -- walk query backwards to get segment queries
    logger.info(
        f"Step 6/{_N_TOTAL_STEPS}: "
        f"Phase 1 -- walking query backwards via F_backward to build "
        f"query_grad_0..query_grad_(L-1)..."
    )
    logger.info(f"  lr_times_steps per segment: {lr_times_steps_per_segment}")
    logger.info(
        f"  optimizer variant         : "
        f"{'preconditioned (Adam/AdamW)' if preconditioner_paths else 'sgd'}"
        + (
            f", momentum={approx_unrolling_cfg.momentum}"
            if approx_unrolling_cfg.momentum
            else ""
        )
    )
    query_grad_paths = walk_query_phase1(
        run_path=index_cfg.run_path,
        method=hessian_cfg.method,
        lr_times_steps_per_segment=lr_times_steps_per_segment,
        distributed=index_cfg.distributed,
        preconditioner_paths=[str(p) for p in preconditioner_paths] or None,
        inversion_cfg=approx_unrolling_cfg.inversion_cfg,
    )

    # ── Step 7: Phase 2 -- Get per-ckpt queries from segment queries
    logger.info(
        f"Step 7/{_N_TOTAL_STEPS}: "
        f"Phase 2 -- per-segment F_segment on query_grad_l to build "
        f"query_grad_segment_0..query_grad_segment_(L-1)..."
    )
    if astra_cfg.num_steps > 0:
        query_grad_segment_paths = walk_query_phase2_astra(
            index_cfg=index_cfg,
            method=hessian_cfg.method,
            lr_times_steps_per_segment=lr_times_steps_per_segment,
            query_grad_paths=query_grad_paths,
            segment_checkpoints=segment_checkpoints,
            astra_cfg=astra_cfg,
            preconditioner_paths=[str(p) for p in preconditioner_paths] or None,
        )
    else:
        query_grad_segment_paths = walk_query_phase2(
            run_path=index_cfg.run_path,
            method=hessian_cfg.method,
            lr_times_steps_per_segment=lr_times_steps_per_segment,
            query_grad_paths=query_grad_paths,
            distributed=index_cfg.distributed,
            preconditioner_paths=[str(p) for p in preconditioner_paths] or None,
            inversion_cfg=approx_unrolling_cfg.inversion_cfg,
        )

    # ── Step 8: Phase 3 -- per-segment scoring + sum
    logger.info(
        f"Step 8/{_N_TOTAL_STEPS}: Phase 3 -- per-segment scoring + aggregation..."
    )
    out_path = score_per_segment_and_aggregate(
        index_cfg=index_cfg,
        query_grad_segment_paths=query_grad_segment_paths,
        segment_checkpoints=segment_checkpoints,
        score_cfg=score_cfg,
    )
    logger.info(f"[approximate unrolling pipeline] DONE. Final scores at {out_path}")
