import gc
import hashlib
import json
import os
import shutil
import warnings
from contextlib import ExitStack
from dataclasses import asdict
from typing import cast

import pyarrow as pa
import torch
import torch.distributed as dist
from datasets import Dataset
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from transformers import PreTrainedModel

from bergson.collector.collector import (
    CollectorComputer,
    HookCollectorBase,
    fwd_bwd_hessian_factory,
    rng_state,
    set_rng_state,
)
from bergson.config.config import AttentionConfig, HessianConfig, IndexConfig
from bergson.data import allocate_batches
from bergson.distributed import init_dist, launch_distributed_run
from bergson.gradients import GradientProcessor
from bergson.hessians.autocorrelation import (
    AutocorrelationCollector,
    JointAutocorrelationCollector,
)
from bergson.hessians.eigenvectors import (
    LambdaCollector,
    compute_eigendecomposition,
    eigendecompose_owned,
    save_eigenvectors,
    save_uncorrected_eigenvalues,
)
from bergson.hessians.foof import FoofCollector
from bergson.hessians.kfac import CovarianceCollector
from bergson.hessians.shampoo import ShampooCollector
from bergson.hessians.sharded_computation import BackgroundSaves
from bergson.hessians.tkfac import TraceCovarianceCollector
from bergson.utils.utils import (
    convert_precision_to_torch,
    setup_reproducibility,
)
from bergson.utils.worker_utils import (
    create_processor,
    setup_data_pipeline,
    setup_model_and_peft,
)

HESSIAN_APPROXIMATIONS = {
    "kfac": CovarianceCollector,
    "foof": FoofCollector,
    "tkfac": TraceCovarianceCollector,
    "shampoo": ShampooCollector,
}

FACTOR_SUBDIRS = (
    "activation_sharded",
    "gradient_sharded",
    "eigen_activation_sharded",
    "eigen_gradient_sharded",
    "eigenvalue_sharded",
    "factor_eig_a",
    "factor_eig_g",
    "eigenvalue_correction_sharded",
)
"""Factor stores under a Hessian run path, one ``shard_{rank}.safetensors`` each."""


def partition_modules(names: list[str], num_partitions: int) -> list[list[str]]:
    """Split ``names`` into ``num_partitions`` contiguous groups of near-equal size."""
    if num_partitions < 1:
        raise ValueError(f"module_partitions must be >= 1, got {num_partitions}")
    num_partitions = min(num_partitions, len(names))
    size, extra = divmod(len(names), num_partitions)
    groups, start = [], 0
    for i in range(num_partitions):
        end = start + size + (1 if i < extra else 0)
        groups.append(names[start:end])
        start = end
    return groups


def merge_files(files: list[str], out_path: str):
    """Save the tensors of every safetensors file in ``files`` to ``out_path``.

    The loaded tensors map their source files until they're freed, and on NFS
    a deleted file that's still mapped keeps its directory from being removed.
    Returning frees them before ``merge_partitions`` deletes the sources."""
    merged = {}
    with ExitStack() as stack:
        for f in files:
            handle = stack.enter_context(safe_open(f, framework="pt", device="cpu"))
            for key in handle.keys():
                merged[key] = handle.get_tensor(key)
        save_file(merged, out_path)


def merge_partitions(run_path: str | os.PathLike, num_partitions: int, rank: int):
    """Merge this rank's shard from every ``partition_{i}`` under ``run_path`` into
    the run's factor stores; rank 0 then deletes the partition directories."""
    part_dirs = [
        os.path.join(run_path, f"partition_{p}") for p in range(num_partitions)
    ]
    shard = f"shard_{rank}.safetensors"
    for sub in FACTOR_SUBDIRS:
        files = [os.path.join(d, sub, shard) for d in part_dirs]
        present = [os.path.exists(f) for f in files]
        if not any(present):
            continue
        if not all(present):
            missing = [f for f, ok in zip(files, present) if not ok]
            raise FileNotFoundError(f"Partition shards missing for {sub}: {missing}")

        os.makedirs(os.path.join(run_path, sub), exist_ok=True)
        merge_files(files, os.path.join(run_path, sub, shard))

    dist.barrier() if dist.is_initialized() else None
    if rank == 0:
        for d in part_dirs:
            shutil.rmtree(d)


def approximate_hessians(
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    *,
    do_eigendecomposition: bool = True,
    stats_sample_size: int | None = None,
) -> str:
    """
    Approximate Hessian matrices using KFAC or EKFAC.

    For KFAC: Computes Kronecker-factored covariance matrices and their
    eigendecompositions.

    For EKFAC: Additionally computes eigenvalue corrections for more
    accurate Hessian approximation.

    Parameters
    ----------
    index_cfg : IndexConfig
        Specifies the run path, dataset, model, tokenizer, PEFT adapters,
        and gradient collection settings.
    hessian_cfg : HessianConfig
        Specifies the Hessian approximation method (kfac or ekfac).
    do_eigendecomposition : bool
        If True (default), compute the eigendecomposition of the covariance
        matrices. Not needed when doing approximate unrolling
    stats_sample_size : int | None
        If positive, limit both fit passes to the same shuffled subset.

    Returns
    -------
    str
        Path to the directory containing the computed Hessian approximations.
    """
    if hessian_cfg.ev_correction and index_cfg.projection_dim != 0:
        raise ValueError(
            "EK-FAC (ev_correction=True) does not support gradient "
            f"projection; got index_cfg.projection_dim={index_cfg.projection_dim}. "
            "Set projection_dim=0."
        )
    if hessian_cfg.method == "foof" and hessian_cfg.ev_correction:
        raise ValueError(
            "FOOF has no gradient covariance to correct; set ev_correction=False."
        )

    if hessian_cfg.method == "autocorrelation" and index_cfg.projection_dim == 0:
        warnings.warn(
            "Computing an autocorrelation (dense) Hessian with "
            "index_cfg.projection_dim=0 (uncompressed gradients); this scales "
            "quadratically with the (possibly large) uncompressed gradient "
            "dimension. Set projection_dim (e.g. 16) unless this is "
            "intentional."
        )

    if index_cfg.debug:
        setup_reproducibility()
    index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    ds, _ = setup_data_pipeline(index_cfg)
    if stats_sample_size is not None and 0 < stats_sample_size < len(ds):
        # Sample before allocating batches, so the fit is independent of the
        # world size, token budget and length sorting. Scoring uses the full ds.
        print(f"Fitting on {stats_sample_size} of {len(ds)} documents (seed 0)")
        ds = ds.shuffle(seed=0, keep_in_memory=True).select(range(stats_sample_size))

    launch_distributed_run(
        "hessian",
        hessian_worker,
        [index_cfg, hessian_cfg, ds, do_eigendecomposition],
        index_cfg.distributed,
    )

    rank = index_cfg.distributed.rank
    if rank == 0:
        shutil.move(index_cfg.partial_run_path, index_cfg.run_path)
        if hessian_cfg.checkpoint_interval:
            # The finished fit no longer needs what a resume reads.
            shutil.rmtree(
                os.path.join(index_cfg.run_path, "checkpoint"), ignore_errors=True
            )

    return index_cfg.run_path


def hessian_worker(
    rank: int,  # global
    local_rank: int,  # local
    world_size: int,
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    ds: Dataset,
    do_eigendecomposition: bool = True,
    target_modules: set[str] | None = None,
):
    """
    Worker function for distributed Hessian approximation.

    Parameters
    ----------
    rank : int
        Global rank of this worker.
    local_rank : int
        Local rank on this node.
    world_size : int
        Total number of workers.
    index_cfg : IndexConfig
        Configuration for model, data, and gradient collection.
    hessian_cfg : HessianConfig
        Configuration for Hessian approximation method (kfac or ekfac).
    ds : Dataset
        Dataset to use for covariance estimation.
    do_eigendecomposition : bool
        If True (default), compute the eigendecomposition after collection.
    target_modules : set[str] | None
        Optional override for the target module set. When `None` (default)
        we fall back to what `setup_model_and_peft` returns.
    """
    init_dist(rank, local_rank, world_size)

    model, peft_target_modules = setup_model_and_peft(
        index_cfg, batched_experts=hessian_cfg.method == "kfac"
    )
    if target_modules is None:
        target_modules = peft_target_modules

    attention_cfgs = {
        module: index_cfg.attention for module in index_cfg.split_attention_modules
    }
    batches = allocate_batches(ds["length"][:], index_cfg.token_batch_size)

    # The autocorrelation Hessian is a dense gradient Gram, one per module or
    # one over the global projection, so it computes in one pass and skips the
    # factored eigendecomposition.
    if hessian_cfg.method == "autocorrelation":
        fit_autocorrelation_hessian(
            model,  # type: ignore
            ds,
            index_cfg,
            hessian_cfg,
            target_modules=target_modules,
            attention_cfgs=attention_cfgs,
            batches=batches,
        )
        return

    kwargs = {
        "model": model,
        "data": ds,
        "index_cfg": index_cfg,
        "hessian_cfg": hessian_cfg,
        "attention_cfgs": attention_cfgs,
        "batches": batches,
        "do_eigendecomposition": do_eigendecomposition,
    }

    if hessian_cfg.module_partitions == 1:
        fit_factored_hessians(
            **kwargs,
            target_modules=target_modules,
            path=str(index_cfg.partial_run_path),
        )
        return

    target_info = HookCollectorBase.discover_targets(
        model.base_model,  # type: ignore
        target_modules,
        index_cfg.include_bias,
        index_cfg.filter_modules,
    )
    groups = partition_modules(list(target_info), hessian_cfg.module_partitions)
    for i, group in enumerate(groups):
        print(f"Fitting module partition {i + 1}/{len(groups)} ({len(group)} modules)")
        fit_factored_hessians(
            **kwargs,
            target_modules=set(group),
            path=os.path.join(index_cfg.partial_run_path, f"partition_{i}"),
        )

    rank = dist.get_rank() if dist.is_initialized() else 0
    merge_partitions(index_cfg.partial_run_path, len(groups), rank)


def fit_autocorrelation_hessian(
    model: PreTrainedModel,
    data: Dataset,
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    *,
    target_modules: set[str] | None,
    attention_cfgs: dict[str, AttentionConfig],
    batches: list[list[int]],
):
    """Fit the gradient Gram of ``target_modules``, one per module or one over
    the global projection, saving the processor that holds it under
    ``index_cfg.partial_run_path``."""
    processor = create_processor(model, index_cfg, target_modules)
    collector_cls = (
        JointAutocorrelationCollector
        if processor.projection_target == "global"
        else AutocorrelationCollector
    )
    collector = collector_cls(
        model=model.base_model,  # type: ignore
        data=data,
        path=str(index_cfg.partial_run_path),
        processor=processor,
        target_modules=target_modules,
        attention_cfgs=attention_cfgs,
        filter_modules=index_cfg.filter_modules,
    )

    # The Gram is over the projected gradients, so it depends on the projection.
    settings = _checkpoint_settings(
        index_cfg, hessian_cfg, data, target_modules, attention_cfgs
    )
    for key in PROJECTION_SETTINGS:
        settings[key] = getattr(index_cfg, key)

    computer = CollectorComputer(
        model=model,  # type: ignore
        data=data,
        collector=collector,
        batches=batches,
        cfg=index_cfg,
        checkpoint_path=os.path.join(
            index_cfg.partial_run_path, "checkpoint", "autocorrelation"
        ),
        checkpoint_interval=hessian_cfg.checkpoint_interval,
        checkpoint_settings=settings,
    )
    computer.run_with_collector_hooks(
        desc=f"Approximating {hessian_cfg.method} Hessian"
    )


def fit_factored_hessians(
    model: PreTrainedModel,
    data: Dataset,
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    *,
    target_modules: set[str] | None,
    attention_cfgs: dict[str, AttentionConfig],
    batches: list[list[int]],
    path: str,
    do_eigendecomposition: bool,
):
    """Fit the covariances of ``target_modules``, eigendecompose them and, for
    EK-FAC, collect the eigenvalue corrections, writing everything under ``path``."""
    if target_modules is not None:
        attention_cfgs = {
            k: v for k, v in attention_cfgs.items() if k in target_modules
        }

    kwargs = {
        "model": model,
        "data": data,
        "index_cfg": index_cfg,
        "hessian_cfg": hessian_cfg,
        "target_modules": target_modules,
        "attention_cfgs": attention_cfgs,
        "batches": batches,
        "path": path,
    }

    # The shards are written while the fit goes on
    saves = BackgroundSaves()
    kwargs["saves"] = saves

    # A resumed fit only reruns the phases its marker does not record.
    settings = None
    if hessian_cfg.checkpoint_interval > 0:
        settings = _checkpoint_settings(
            index_cfg, hessian_cfg, data, target_modules, attention_cfgs
        )
        kwargs["checkpoint_settings"] = settings
    device = torch.device(model.device)  # type: ignore[attr-defined]
    done = _load_phase(path, settings, device) if settings else None
    finished = FIT_PHASES.index(done["phase"]) + 1 if done else 0
    num_positions = done["num_positions"] if done else None

    collector = None
    if finished < 1:
        collector = collect_hessians(**kwargs)
        if not do_eigendecomposition and isinstance(collector, CovarianceCollector):
            # Only the eigendecomposition reads the covariances kept in memory.
            collector.A_cov_dict.clear()
            collector.S_cov_dict.clear()
        if isinstance(collector, CovarianceCollector):
            num_positions = collector.num_positions
        _release_device_memory()
        _save_phase(path, "covariance", num_positions, settings, device, saves)

    dist.barrier() if dist.is_initialized() else None

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    if not do_eigendecomposition:
        saves.wait()
        return

    total_processed = torch.load(
        f"{index_cfg.partial_run_path}/total_processed.pt",
        map_location="cpu",
        weights_only=False,
    )

    eigenvectors = None
    # Written during the correction pass, which takes the eigenvectors from memory
    eigen_saves = BackgroundSaves()
    if finished < 2:
        if isinstance(collector, CovarianceCollector):
            # Each rank still holds the covariances it owns, so skip the files.
            eigenvectors_a, owned_a = eigendecompose_owned(
                collector.A_cov_dict, total_processed, collector.dtype, num_positions
            )
            eigenvectors_g, owned_g = eigendecompose_owned(
                collector.S_cov_dict, total_processed, collector.dtype, num_positions
            )
            eigenvalues_a = save_eigenvectors(
                eigenvectors_a,
                owned_a,
                collector.A_shapes,
                collector.owners,
                os.path.join(path, "eigen_activation_sharded"),
                collector.dtype,
                saves=eigen_saves,
            )
            eigenvalues_g = save_eigenvectors(
                eigenvectors_g,
                owned_g,
                collector.S_shapes,
                collector.owners,
                os.path.join(path, "eigen_gradient_sharded"),
                collector.dtype,
                saves=eigen_saves,
            )
            eigenvectors = (eigenvectors_a, eigenvectors_g)
        else:
            eigenvalues_a = compute_eigendecomposition(
                os.path.join(path, "activation_sharded"),
                total_processed=total_processed,
                num_positions=num_positions,
            )
            eigenvalues_g = compute_eigendecomposition(
                os.path.join(path, "gradient_sharded"),
                total_processed=total_processed,
                num_positions=num_positions,
            )

        dist.barrier() if dist.is_initialized() else None

        save_uncorrected_eigenvalues(
            partial_run_path=path,
            eigenvalues_a=eigenvalues_a,
            eigenvalues_g=eigenvalues_g,
            total_processed=total_processed,
            rank=rank,
            world_size=world_size,
            num_documents=len(data),
            num_positions=num_positions,
            saves=eigen_saves,
        )
        # A checkpointed fit waits for the eigenvector files here.
        _save_phase(
            path, "eigendecomposition", num_positions, settings, device, eigen_saves
        )

    if hessian_cfg.ev_correction and finished < 3:
        # Without eigenvectors in memory, the collector reads them from `path`.
        # The covariances are on disk before the correction pass, so a crash in
        # it keeps them for a rerun from the eigendecomposition; the
        # eigenvectors keep writing during the pass.
        saves.wait()
        collect_hessians(
            **kwargs,
            ev_correction=True,
            num_documents=len(data),
            eigenvectors=eigenvectors,
        )
        _release_device_memory()
        _save_phase(path, "ev_correction", num_positions, settings, device, saves)
    eigen_saves.wait()
    saves.wait()


FIT_PHASES = ("covariance", "eigendecomposition", "ev_correction")


PROJECTION_SETTINGS = (
    "projection_dim",
    "projection_type",
    "projection_scale",
    "projection_target",
    "projection_seed",
)


def _save_phase(
    path: str,
    phase: str,
    num_positions: dict[str, int] | None,
    settings: dict | None,
    device: torch.device,
    saves: BackgroundSaves,
):
    """Record that the fit under ``path`` finished ``phase``, with the counts
    the later phases divide by and each rank's RNG state, so a resume can start
    after it. ``settings`` is None when the fit is not checkpointed."""
    if settings is None:
        return
    # A resume reads the phase's files, so they are whole before it is recorded.
    saves.wait()
    rank = dist.get_rank() if dist.is_initialized() else 0
    # Named by phase so it always matches the marker, even if a crash comes
    # between writing the two.
    rng_file = os.path.join(path, "checkpoint", f"rng_{phase}_rank_{rank}.pt")
    os.makedirs(os.path.dirname(rng_file), exist_ok=True)
    torch.save(rng_state(device), rng_file + ".tmp")
    os.replace(rng_file + ".tmp", rng_file)

    dist.barrier() if dist.is_initialized() else None
    if rank == 0:
        file = os.path.join(path, "checkpoint", "fit_phase.json")
        marker = {"phase": phase, "num_positions": num_positions, **settings}
        with open(file + ".tmp", "w") as f:
            json.dump(marker, f)
        os.replace(file + ".tmp", file)
    dist.barrier() if dist.is_initialized() else None


def _load_phase(path: str, settings: dict, device: torch.device) -> dict | None:
    """The last phase the fit under ``path`` recorded, if any, restoring this
    rank's RNG state from then. A fit recorded with other ``settings`` is an
    error."""
    file = os.path.join(path, "checkpoint", "fit_phase.json")
    if not os.path.exists(file):
        return None
    with open(file) as f:
        done = json.load(f)
    changed = [key for key, value in settings.items() if done.get(key) != value]
    if changed:
        raise ValueError(f"Cannot resume from {file}: {', '.join(changed)} changed")
    rank = dist.get_rank() if dist.is_initialized() else 0
    rng_file = os.path.join(path, "checkpoint", f"rng_{done['phase']}_rank_{rank}.pt")
    set_rng_state(torch.load(rng_file, weights_only=True), device)
    return done


def _fit_data_digest(data: Dataset) -> str:
    """Hash the ordered inputs, including row boundaries and masked labels.

    Different datasets can share a cache fingerprint (e.g. after adding the
    advantage column). Read bounded Arrow batches in logical dataset order.
    """
    digest = hashlib.sha256()
    columns = [
        k for k in ("input_ids", "labels", "advantage") if k in data.column_names
    ]
    for batch in data.with_format("arrow", columns=columns).iter(batch_size=128):
        for name in columns:
            values = cast(pa.Table, batch)[name].combine_chunks()
            digest.update(f"{name}:{values.type}".encode())
            if name != "advantage":
                digest.update(values.value_lengths().to_numpy())
                values = values.flatten()
            digest.update(values.to_numpy(zero_copy_only=False))
    return digest.hexdigest()


def _checkpoint_settings(
    index_cfg: IndexConfig,
    hessian_cfg: HessianConfig,
    data: Dataset,
    target_modules: set[str] | None,
    attention_cfgs: dict[str, AttentionConfig] | None,
) -> dict:
    """The settings a fit's saved sums depend on."""
    if not hessian_cfg.checkpoint_interval:
        return {}
    return {
        "model": index_cfg.model,
        "revision": index_cfg.revision,
        "precision": index_cfg.precision,
        "num_documents": len(data),
        "dataset": _fit_data_digest(data),
        "loss_fn": index_cfg.loss_fn,
        "loss_reduction": index_cfg.loss_reduction,
        "label_smoothing": index_cfg.label_smoothing,
        "logit_scale": index_cfg.logit_scale,
        "include_bias": index_cfg.include_bias,
        "target_modules": (
            sorted(target_modules) if target_modules is not None else None
        ),
        "filter_modules": index_cfg.filter_modules,
        "attention": {k: asdict(v) for k, v in (attention_cfgs or {}).items()},
        "method": hessian_cfg.method,
        "hessian_dtype": hessian_cfg.hessian_dtype,
        "use_dataset_labels": hessian_cfg.use_dataset_labels,
    }


def _release_device_memory():
    """Drop a finished collector's device tensors; the collector, computer and
    hooks form a reference cycle, so they otherwise outlive the pass."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect_hessians(
    model: PreTrainedModel,
    data: Dataset,
    index_cfg: IndexConfig,
    *,
    batches: list[list[int]] | None = None,
    target_modules: set[str] | None = None,
    attention_cfgs: dict[str, AttentionConfig] | None = None,
    hessian_cfg: HessianConfig,
    ev_correction: bool = False,
    eigen_path: str | None = None,
    output_subdir: str = "eigenvalue_correction_sharded",
    path: str | None = None,
    num_documents: int = 1,
    eigenvectors: tuple[dict[str, Tensor], dict[str, Tensor]] | None = None,
    saves: BackgroundSaves | None = None,
    checkpoint_settings: dict | None = None,
) -> HookCollectorBase:
    """
    Compute Hessian approximations using the hooks specified in the collector.
    If ev_correction is True, uses LambdaCollector to compute eigenvalue corrections.
    ``path`` overrides where the collector writes. ``eigenvectors`` are passed to
    the LambdaCollector. The K-FAC collectors save their shards on ``saves``'
    thread when given. Returns the finished collector.
    """

    hessian_dtype = convert_precision_to_torch(hessian_cfg.hessian_dtype)

    collector_args = {
        "model": model.base_model,  # type: ignore
        "target_modules": target_modules,
        "attention_cfgs": attention_cfgs or {},
        "path": path or str(index_cfg.partial_run_path),
        "filter_modules": index_cfg.filter_modules,
        "processor": GradientProcessor(include_bias=index_cfg.include_bias),
        "dtype": hessian_dtype,
    }
    local_bytes = 0.0
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(torch.cuda.current_device())
        local_bytes = hessian_cfg.local_factor_memory * total.total_memory
    desc = f"Approximating Hessians with {hessian_cfg.method}"
    if ev_correction:
        collector = LambdaCollector(
            **collector_args,
            local_bytes=local_bytes,
            eigen_path=eigen_path,
            output_subdir=output_subdir,
            num_documents=num_documents,
            eigenvectors=eigenvectors,
            saves=saves,
        )
        desc += " (eigenvalue correction)"
    elif hessian_cfg.method == "kfac":
        collector = CovarianceCollector(
            **collector_args, local_bytes=local_bytes, saves=saves
        )
    else:
        collector = HESSIAN_APPROXIMATIONS[hessian_cfg.method](**collector_args)

    computer = CollectorComputer(
        model=model,  # type: ignore
        data=data,
        collector=collector,
        batches=batches,
        cfg=index_cfg,
        checkpoint_path=os.path.join(
            collector_args["path"],
            "checkpoint",
            "ev_correction" if ev_correction else "covariance",
        ),
        checkpoint_interval=hessian_cfg.checkpoint_interval,
        checkpoint_settings=checkpoint_settings
        or _checkpoint_settings(
            index_cfg, hessian_cfg, data, target_modules, attention_cfgs
        ),
    )

    computer.forward_backward = fwd_bwd_hessian_factory(index_cfg, hessian_cfg)

    computer.run_with_collector_hooks(desc=desc)
    return collector
