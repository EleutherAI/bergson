"""Train a model with ``bergson train``, and the run steps MAGIC and
validation share with it."""

import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import Dataset
from peft import PeftModel
from transformers import AutoTokenizer, PreTrainedModel
from transformers.utils.logging import (
    disable_progress_bar as hf_disable_pbar,
)
from transformers.utils.logging import (
    set_verbosity_error as hf_set_verbosity_error,
)

from ..config.config import TrainingConfig
from ..config.config_io import save_run_config
from ..distributed import DIST_TIMEOUT, launch_distributed_run
from ..utils.load_from_optimizer import (
    save_second_moments_as_optimizer_pt,
)
from ..utils.logging import wandb_log_fn
from ..utils.utils import (
    dist_backend,
    dist_device_id,
    get_device,
    get_device_index,
)
from ..utils.worker_utils import setup_data_pipeline
from .data_stream import (
    DataStream,
    Padding,
    attach_doc_ids_if_missing,
    attach_example_ids,
    pad_dataset_to_batch_size,
    shuffled_epochs,
)
from .fsdp import full_state_dict
from .trainer import Trainer, TrainerState, prepare_trainer, write_lr_history


def prepare_run_path(run_cfg: TrainingConfig) -> None:
    """Create the run directory and save the config to it, on the main node."""
    if int(os.environ.get("SLURM_PROCID", 0)) != 0:
        return

    run_path = Path(run_cfg.run_path)
    if run_path.exists() and not run_cfg.resume:
        if run_cfg.overwrite:
            shutil.rmtree(run_path)
        else:
            raise FileExistsError(
                f"Run path {run_path} already exists. "
                f"Use --overwrite to overwrite it."
            )

    run_path.mkdir(parents=True, exist_ok=True)
    save_run_config(run_cfg, run_path)


@contextmanager
def main_node_first(run_cfg: TrainingConfig) -> Iterator[None]:
    """Hold the other nodes of a multi-node run until the main node leaves
    the block.

    HF datasets caches are not safe for concurrent writers, so the main node
    must finish populating the cache before others read from it.
    """
    if run_cfg.distributed.nnode <= 1:
        yield
        return

    is_main_node = int(os.environ.get("SLURM_PROCID", 0)) == 0
    # The job id keeps a stale barrier from releasing the wait early.
    job_id = os.environ.get("SLURM_JOB_ID", "")
    barrier = Path(run_cfg.run_path) / f".preprocess_done{job_id}"
    if not is_main_node:
        # Don't create run_path here to avoid multi-node hang.
        while not barrier.exists():
            time.sleep(0.5)

    yield

    if is_main_node:
        barrier.touch()


def load_train_dataset(
    run_cfg: TrainingConfig, per_epoch_scores: bool = False
) -> tuple[Dataset, int]:
    """Load the training set as the shuffled epochs the trainer steps through.

    With ``per_epoch_scores`` each epoch's pass over a document counts as its
    own document.
    """
    train_ds, train_n = setup_data_pipeline(run_cfg)
    train_ds = attach_doc_ids_if_missing(train_ds)
    train_ds = attach_example_ids(train_ds)

    num_epochs = max(1, run_cfg.num_epochs)
    train_ds = shuffled_epochs(
        train_ds,
        run_cfg.seed,
        num_epochs,
        epoch_doc_offset=train_n if per_epoch_scores else 0,
    )
    if per_epoch_scores:
        train_n *= num_epochs
    return train_ds, train_n


def init_worker(
    run_cfg: TrainingConfig, global_rank: int, rank: int, world_size: int
) -> None:
    """Select this rank's device and join the process group."""
    if torch.cuda.is_available():
        torch.cuda.set_device(get_device_index(rank))

    # For each non-main local rank, suppress HF info and warning messages
    if rank != 0:
        hf_disable_pbar()
        hf_set_verbosity_error()

    if world_size > 1:
        addr = os.environ.get("MASTER_ADDR", "localhost")
        port = os.environ.get("MASTER_PORT", "29500")

        dist.init_process_group(
            dist_backend(mixed=True),
            init_method=f"tcp://{addr}:{port}",
            device_id=dist_device_id(rank),
            rank=global_rank,
            timeout=DIST_TIMEOUT,
            world_size=world_size,
        )

    # Ensure total effective batch size is divisible by world size
    assert run_cfg.batch_size % world_size == 0


def build_train_stream(
    run_cfg: TrainingConfig,
    train_dataset: Dataset,
    num_train_docs: int,
    rank: int,
    global_rank: int,
    per_token: bool = False,
) -> tuple[Dataset, DataStream, Padding]:
    """Pad the training set to a multiple of the batch size and stream it.

    ``per_token`` gives the stream one weight per token of each example in
    place of one per document.
    """
    if per_token:
        train_dataset = attach_example_ids(train_dataset)

    # Pad train dataset to be divisible by batch_size (weight=0 for padding)
    train_dataset, num_train_docs, padding = pad_dataset_to_batch_size(
        train_dataset, run_cfg.batch_size, num_train_docs, "Train", global_rank
    )

    if per_token:
        seq_len = run_cfg.data.chunk_length
        if seq_len <= 0:
            seq_len = max(train_dataset["length"])
            print(f"Using max sequence length {seq_len} for per-token attribution")

        # One weight row per example; the pad rows share one synthetic row.
        w_shape = (max(train_dataset["example_ids"]) + 1, seq_len)
    else:
        w_shape = (num_train_docs,)

    stream = DataStream(
        train_dataset,
        run_cfg.batch_size,
        device=get_device(rank),
        input_key=run_cfg.data.prompt_column,
        weight_shape=w_shape,
    )
    padding.zero_weights(stream.weights.data)
    return train_dataset, stream, padding


def prepare_seeded_trainer(
    run_cfg: TrainingConfig, rank: int, schedule: Callable
) -> tuple[Trainer, TrainerState, PreTrainedModel | PeftModel]:
    """Build ``run_cfg``'s trainer from its seed, once every rank is ready."""
    if dist.is_initialized():
        dist.barrier()

    torch.manual_seed(run_cfg.seed)
    torch.cuda.manual_seed_all(run_cfg.seed)
    return prepare_trainer(run_cfg, rank, schedule)


def prepare_trained_state(
    run_cfg: TrainingConfig,
    stream: DataStream,
    schedule: Callable,
    ckpts_path: str,
    rank: int,
    global_rank: int,
    baseline_model: str = "",
) -> tuple[Trainer, TrainerState, PreTrainedModel | PeftModel]:
    """Train ``run_cfg`` on ``stream``, saving checkpoints to ``ckpts_path``.

    A ``baseline_model`` is loaded as the trained state in place of training.
    """
    log_fn = None
    if run_cfg.wandb_project and global_rank == 0:
        log_fn = wandb_log_fn(run_cfg.wandb_project, config=asdict(run_cfg))

    if baseline_model:
        return prepare_seeded_trainer(
            replace(run_cfg, model=baseline_model), rank, schedule
        )

    trainer, fwd_state, model = prepare_seeded_trainer(run_cfg, rank, schedule)

    if global_rank == 0:
        write_lr_history(ckpts_path, schedule, len(stream))

    fwd_state = trainer.train(
        fwd_state,
        stream,
        debug=run_cfg.debug,
        inplace=True,
        save_dir=ckpts_path,
        save_mode=run_cfg.save_mode,
        log_fn=log_fn,
        resume=run_cfg.resume,
        fsdp=run_cfg.fsdp,
        max_grad_norm=run_cfg.max_grad_norm,
        grad_accum_steps=run_cfg.grad_accum_steps,
        optimizer_cfg=(
            dict(
                betas=(run_cfg.adam_beta1, run_cfg.adam_beta2),
                eps=run_cfg.adam_eps,
                eps_root=run_cfg.eps_root,
            )
            if run_cfg.save_optimizer_state == "all"
            else None
        ),
        save_interval=run_cfg.save_interval,
    )
    # Called on every rank: FSDP moments are DTensors whose gather is a
    # collective; rank 0 writes inside.
    if run_cfg.save_optimizer_state != "none":
        save_second_moments_as_optimizer_pt(
            model,  # type: ignore[reportArgumentType]
            fwd_state.opt_state,
            os.path.join(run_cfg.run_path, "optimizer.pt"),
        )
    return trainer, fwd_state, model


def save_model(
    run_cfg: TrainingConfig,
    fwd_state: TrainerState,
    model: PreTrainedModel | PeftModel,
    out_dir: str,
    global_rank: int,
) -> None:
    """Save ``fwd_state``'s model and its tokenizer to ``out_dir`` in HF format."""
    # Gather on every rank, save on rank 0.
    with fwd_state.activate(model), torch.no_grad():
        state = full_state_dict(model)
    if global_rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(run_cfg.tokenizer or run_cfg.model)
        tokenizer.save_pretrained(out_dir)
    del state


def worker(
    global_rank: int,
    rank: int,
    world_size: int,
    train_dataset: Dataset,
    num_train_docs: int,
    run_cfg: TrainingConfig,
):
    init_worker(run_cfg, global_rank, rank, world_size)
    train_dataset, stream, _ = build_train_stream(
        run_cfg, train_dataset, num_train_docs, rank, global_rank
    )
    schedule = run_cfg.lr_schedule.get_schedule(len(stream))
    _, fwd_state, model = prepare_trained_state(
        run_cfg,
        stream,
        schedule,
        os.path.join(run_cfg.run_path, "checkpoints"),
        rank,
        global_rank,
    )
    if run_cfg.save_models:
        save_model(
            run_cfg,
            fwd_state,
            model,
            os.path.join(run_cfg.run_path, "model"),
            global_rank,
        )


def run_training(run_cfg: TrainingConfig):
    """Train ``run_cfg`` and save its checkpoints."""
    prepare_run_path(run_cfg)
    with main_node_first(run_cfg):
        train_ds, train_n = load_train_dataset(run_cfg)

    launch_distributed_run(
        "run_training", worker, [train_ds, train_n, run_cfg], run_cfg.distributed
    )
