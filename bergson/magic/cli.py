import gc
import json
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset, concatenate_datasets
from scipy.stats import describe
from simple_parsing import ArgumentParser
from torch.distributed._functional_collectives import (
    all_reduce as differentiable_all_reduce,
)
from torch.distributed._functional_collectives import (
    wait_tensor,
)
from torchopt.pytree import tree_iter
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.utils.logging import (
    disable_progress_bar as hf_disable_pbar,
)
from transformers.utils.logging import (
    set_verbosity_error as hf_set_verbosity_error,
)

from ..config.config import TrainingConfig, ValidationConfig
from ..config.config_io import save_run_config
from ..config.validation import LDSConfig
from ..data import (
    compute_num_token_grads,
    load_scores_loss_signed,
    sorted_checkpoints,
)
from ..distributed import DIST_TIMEOUT, launch_distributed_run
from ..score.score_writer import save_sequence_scores, save_token_scores
from ..utils.load_from_optimizer import (
    save_second_moments_as_optimizer_pt,
)
from ..utils.logging import wandb_log_fn
from ..utils.utils import (
    current_device,
    dist_backend,
    dist_device_id,
    get_device,
    get_device_index,
)
from ..utils.worker_utils import setup_data_pipeline
from ..validate import build_contrast_stream, validate_scores
from .config import MagicConfig

if TYPE_CHECKING:
    from ..gnh_unroll.config import GnhUnrollConfig
from ..training.data_stream import (
    DataStream,
    Padding,
    mask_padded_rows,
    pad_dataset_to_batch_size,
)
from ..training.fsdp import full_state_dict
from ..training.grad_accum import accumulate_grads
from ..training.trainer import (
    BackwardState,
    TrainerState,
    prepare_trainer,
    write_lr_history,
)
from .score_plot import (
    plot_score_trajectory,
    score_rows_by_step,
)


def compute_query_gradients(
    fwd_state: TrainerState,
    model: torch.nn.Module,
    query_stream: DataStream,
    method: str = "mean",
    fsdp: bool = False,
    grad_accum_steps: int = 1,
    ckpts_path: str | None = None,
    ckpt_avg_k: int = 1,
) -> tuple[dict[str, torch.Tensor], float]:
    """Compute reduced query gradients over the query dataset.

    Iterates over the query stream, computing per-batch parameter gradients
    and reducing them into a single gradient dict. If ``ckpt_avg_k > 1``, the
    result is averaged over the last ``ckpt_avg_k`` checkpoints in
    ``ckpts_path``.
    """
    if ckpt_avg_k > 1:
        assert ckpts_path is not None
        paths = [p for _, p in sorted_checkpoints(ckpts_path)[-ckpt_avg_k:]]
        if len(paths) < ckpt_avg_k:
            raise ValueError(
                f"ckpt_avg_k={ckpt_avg_k} but only {len(paths)} checkpoints "
                f"saved under {ckpts_path}"
            )

        final = fwd_state.to("cpu")
        grads, loss = {}, 0.0
        try:
            for path in paths:
                fwd_state.load(path)
                g, l = compute_query_gradients(
                    fwd_state, model, query_stream, method, fsdp, grad_accum_steps
                )
                grads = {k: grads[k] + v for k, v in g.items()} if grads else g
                loss += l
        finally:
            fwd_state.copy_(final)

        return {k: v / len(paths) for k, v in grads.items()}, loss / len(paths)

    grad_accum: dict[str, torch.Tensor] | None = None
    loss_accum = 0.0
    denom = 0

    main = not dist.is_initialized() or dist.get_rank() == 0

    with fwd_state.activate(model) as params:
        for batch in tqdm(query_stream, desc="Query", disable=not main):
            batch, n_tokens = mask_padded_rows(batch)
            denom += n_tokens
            grads, loss = accumulate_grads(
                model,
                params,
                batch,
                grad_accum_steps,
                create_graph=False,
                loss_scale=n_tokens,
            )

            if grad_accum is None:
                grad_accum = {k: g.detach().clone() for k, g in grads.items()}
            else:
                for k, g in grads.items():
                    grad_accum[k] += g.detach()

            loss_accum += loss * n_tokens

    assert grad_accum is not None, "Query stream was empty"

    if dist.is_initialized():
        denom_t = torch.tensor(denom, device=current_device())
        dist.all_reduce(denom_t)
        denom = int(denom_t.item())

    if method != "sum":
        for k in grad_accum:
            grad_accum[k] /= denom

        loss_accum /= denom

    if dist.is_initialized():
        if not fsdp:
            grad_accum = {
                k: wait_tensor(
                    differentiable_all_reduce(
                        g,
                        "sum",
                        dist.distributed_c10d._get_default_group(),
                    )
                )
                for k, g in grad_accum.items()
            }

        # Loss is never a DTensor
        loss_tensor = torch.tensor(loss_accum, device=current_device())
        dist.all_reduce(loss_tensor)
        loss_accum = loss_tensor.item()

    return grad_accum, float(loss_accum)


def compute_per_query_magic_scores(
    trainer,
    ckpts_path: str,
    stream: DataStream,
    fwd_state: TrainerState,
    model: torch.nn.Module,
    query_dataset: Dataset,
    num_query_docs: int,
    run_cfg: "MagicConfig",
    world_size: int,
    global_rank: int,
    padding: Padding,
) -> torch.Tensor:
    """Per-query MAGIC scores: one backward per query, sharing the forward.

    ``run_magic`` reduces the queries to one gradient before the backward, so it
    yields a single aggregate-query score. This scores each query separately:
    for each query document it takes that document's gradient at the final model
    as the backward cotangent and runs ``Trainer.backward`` over the saved
    trajectory, producing ``[num_train_docs, num_query_docs]`` — or
    ``[num_train_docs, seq_len, num_query_docs]`` when attributing tokens.

    The backward is linear in the cotangent, so this is exact; the forward runs
    once and every query reuses its checkpoints (``cleanup=False``).
    ``queries_per_backward`` queries go down the trajectory together, sharing
    each replayed step. Per-query scores are written incrementally to
    ``<run_path>/per_query/q{i}.pt``. The final state is restored before each
    query so the next query can backpropagate through the same trajectory.
    """
    main = global_rank == 0
    device = stream.weights.device
    scores_dir = os.path.join(run_cfg.run_path, "per_query")
    if main:
        os.makedirs(scores_dir, exist_ok=True)

    # Snapshot the final state (CPU) to restore before each query's backward, and
    # the forward's checkpoint files so per-query temp checkpoints can be cleaned.
    final_state = fwd_state.to("cpu").detach_()
    orig_ckpts = set(os.listdir(ckpts_path)) if os.path.isdir(ckpts_path) else set()
    opt_grads_zero = [
        torch.zeros_like(buf)
        for buf in tree_iter(fwd_state.opt_state)
        if isinstance(buf, torch.Tensor) and buf.is_floating_point()
    ]

    # Ensure all backward states are present on-disk before each query.
    traj_ckpts = sorted(n for n in orig_ckpts if n.startswith("step_"))

    def assert_ckpts_exist():
        # `.metadata` is written last, so the resume path treats a checkpoint
        # without one as incomplete.
        missing = [
            n
            for n in traj_ckpts
            if not os.path.exists(os.path.join(ckpts_path, n, ".metadata"))
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)}/{len(traj_ckpts)} trajectory checkpoints "
                f"missing from {ckpts_path} (e.g. {missing[:3]}); exiting."
            )

    per_query: dict[int, torch.Tensor] = {}
    todo = []
    for qi in range(num_query_docs):
        qpath = os.path.join(scores_dir, f"q{qi}.pt")
        if os.path.exists(qpath):  # resume: already scored
            per_query[qi] = torch.load(qpath, map_location="cpu")
        else:
            todo.append(qi)

    group_size = run_cfg.queries_per_backward
    for start in range(0, len(todo), group_size):
        group = todo[start : start + group_size]
        bwd_states = []
        for qi in group:
            # Restore the final trained state (the backward walks it back down
            # the trajectory). detach_ first: the previous iteration left params
            # requiring grad, and copy_ is an in-place write a
            # leaf-requiring-grad forbids. Free the GPU copy so states don't
            # accumulate across queries.
            fwd_state.detach_()
            restored = final_state.to(device)
            fwd_state.copy_(restored)
            del restored

            # A one-document stream indexes its weights by row, not by doc id.
            # One row per rank; more rows are zero-weight padding.
            one = query_dataset.select([qi])
            if "doc_ids" in one.column_names:
                one = one.remove_columns("doc_ids")
            one, n_one, one_padding = pad_dataset_to_batch_size(
                one, world_size, 1, f"Query {qi}", global_rank
            )
            qstream = DataStream(
                one,
                world_size,
                device=device,
                input_key=run_cfg.query.prompt_column,
                weight_shape=(n_one,),
            )
            one_padding.zero_weights(qstream.weights.data)
            assert_ckpts_exist()
            qgrads, _ = compute_query_gradients(
                fwd_state,
                model,
                qstream,
                "mean",
                run_cfg.fsdp,
                run_cfg.grad_accum_steps,
            )
            bwd_states.append(
                BackwardState(
                    qgrads,
                    [g.clone() for g in opt_grads_zero],
                    torch.zeros_like(stream.weights),
                )
            )
            del qgrads, qstream, one

        fwd_state.detach_()  # clear requires_grad set by the activation above
        stream.requires_grad = True
        stream.weights.grad = None
        state_prefix = (
            f"backward_q{group[0]}"
            if len(group) == 1
            else f"backward_q{group[0]}-{group[-1]}"
        )
        bwd_states = trainer.backward(
            ckpts_path,
            stream,
            bwd_states,
            fwd_state,
            cleanup=False,  # reuse the forward's checkpoints for every query
            debug=run_cfg.debug,
            inplace=True,
            fsdp=run_cfg.fsdp,
            resume=run_cfg.resume,
            save_every=run_cfg.backward_save_every,
            save_mode=run_cfg.save_mode,
            max_grad_norm=run_cfg.max_grad_norm,
            grad_accum_steps=run_cfg.grad_accum_steps,
            double_backward_batch_size=run_cfg.double_backward_batch_size,
            state_prefix=state_prefix,
        )
        for qi, bwd_state in zip(group, bwd_states):
            if world_size > 1:
                dist.all_reduce(bwd_state.weight_grads, op=dist.ReduceOp.SUM)

            s = padding.trim(bwd_state.weight_grads.detach().cpu())
            if main:
                # Atomic write
                qpath = os.path.join(scores_dir, f"q{qi}.pt")
                torch.save(s, qpath + ".tmp")
                os.replace(qpath + ".tmp", qpath)
            per_query[qi] = s

        # Free per-query state and any temp checkpoints the backward wrote.
        del bwd_states
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if main and os.path.isdir(ckpts_path):
            for name in set(os.listdir(ckpts_path)) - orig_ckpts:
                fp = os.path.join(ckpts_path, name)
                shutil.rmtree(fp) if os.path.isdir(fp) else os.remove(fp)
        if main:
            print(f"[per-query MAGIC] scored {len(per_query)}/{num_query_docs} queries")

    # The last backward walked fwd_state down the trajectory; validate_scores
    # needs the trained state for the multi-query baseline.
    fwd_state.detach_()
    restored = final_state.to(device)
    fwd_state.copy_(restored)
    del restored

    return torch.stack([per_query[qi] for qi in range(num_query_docs)], dim=-1)


def scores_are_per_token(score_path: str) -> bool:
    """Whether a store's scores load as a ``[docs, seq_len]`` token grid, as
    per-token and span stores do."""
    info_path = os.path.join(score_path, "info.json")
    if not os.path.isfile(info_path):
        return False
    with open(info_path) as f:
        info = json.load(f)
    return bool(info.get("attribute_tokens") or info.get("attribute_spans"))


def attach_doc_ids_if_missing(dataset: Dataset) -> Dataset:
    """Ensure the dataset has a ``doc_ids`` column.

    ``doc_ids`` is a per-row list of length ``max_seq_len`` giving the
    document id of every token position in that row. Chunked/packed
    datasets already have it (multiple docs may share a chunk). For
    one-doc-per-row datasets the column is synthesized as
    ``[row_index] * max_seq_len`` so the two cases look identical to
    downstream code (DataStream indexing, per-doc aggregation via
    ``scatter_add(doc_ids, scores)``).

    No-op if ``doc_ids`` is already present.
    """
    if "doc_ids" in dataset.column_names:
        return dataset
    if "length" in dataset.column_names:
        seq_len = max(dataset["length"])
    else:
        seq_len = max(len(row) for row in dataset["input_ids"])
    return dataset.map(
        lambda _, idx: {"doc_ids": [idx] * seq_len},
        with_indices=True,
        desc="Attaching doc_ids",
    )


def save_magic_scores(
    run_path: str,
    scores: torch.Tensor,
    train_dataset: Dataset,
    padding: Padding,
    per_token: bool,
) -> str:
    """Write MAGIC scores as a score directory under ``<run_path>/scores``.

    Columns past a row's ``length - 1`` never receive gradient, so the dense
    per-token grid packs into the ragged store without loss.
    """
    path = Path(run_path) / "scores"

    if not per_token:
        arr = scores.float().numpy()
        save_sequence_scores(path, arr if arr.ndim > 1 else arr[:, None])
        print(f"Saved attribution scores to {path}")
        return str(path)

    num_token_grads = compute_num_token_grads(train_dataset)
    doc_ids = np.asarray(train_dataset["doc_ids"], dtype=np.int64)
    if "example_ids" in train_dataset.column_names:
        # The grid has one row per example; the stream's rows (shuffled
        # epochs, then padding past the grid) fold onto it.
        example_ids = np.asarray(train_dataset["example_ids"], dtype=np.int64)
        keep = example_ids < len(scores)
        per_example_ntg = np.zeros(len(scores), dtype=np.int64)
        per_example_ntg[example_ids[keep]] = num_token_grads[keep]
        per_example_doc_ids = np.zeros((len(scores), doc_ids.shape[1]), np.int64)
        per_example_doc_ids[example_ids[keep]] = doc_ids[keep]
        num_token_grads, doc_ids = per_example_ntg, per_example_doc_ids
    elif padding:
        num_token_grads = num_token_grads[: -padding.num_rows]
        doc_ids = doc_ids[: -padding.num_rows]

    offsets = np.zeros(len(num_token_grads) + 1, dtype=np.int64)
    np.cumsum(num_token_grads, out=offsets[1:])

    grid = scores.float().numpy()
    if grid.ndim == 2:
        grid = grid[:, :, None]
    flat = np.concatenate(
        [grid[r, : num_token_grads[r]] for r in range(len(num_token_grads))]
    )

    save_token_scores(path, flat, offsets)
    np.save(path / "doc_ids.npy", doc_ids)
    print(f"Saved attribution scores to {path}")
    return str(path)


def attach_example_ids(dataset: Dataset) -> Dataset:
    """Number the rows so per-token weights and scores keep one row per
    example across the shuffled epochs. No-op if ``example_ids`` is present."""
    if "example_ids" in dataset.column_names:
        return dataset
    return dataset.add_column("example_ids", list(range(len(dataset))))


def shuffled_epochs(
    dataset: Dataset, seed: int, num_epochs: int, epoch_doc_offset: int = 0
) -> Dataset:
    """Concatenate `num_epochs` independently shuffled copies of `dataset`.

    Each epoch is seeded off `seed`, so the full sequence is reproducible:
    MAGIC's backward pass replays these exact steps. A nonzero
    `epoch_doc_offset` adds `epoch * epoch_doc_offset` to epoch `epoch`'s
    doc_ids, so each epoch's pass over a document gets its own weight.
    """
    assert num_epochs >= 1, f"num_epochs must be >= 1, got {num_epochs}"
    epochs = []
    for epoch in range(num_epochs):
        shuffled = dataset.shuffle(seed=seed + epoch)
        if epoch_doc_offset and epoch:
            shuffled = shuffled.map(
                lambda batch, offset: {
                    "doc_ids": [[d + offset for d in row] for row in batch["doc_ids"]]
                },
                batched=True,
                fn_kwargs={"offset": epoch * epoch_doc_offset},
                desc=f"Numbering epoch {epoch} doc_ids",
            )
        epochs.append(shuffled)
    return concatenate_datasets(epochs)


def save_scores(
    run_cfg: "MagicConfig | GnhUnrollConfig",
    scores: torch.Tensor,
    train_dataset: Dataset,
    padding: Padding,
    per_token: bool,
) -> tuple[str, torch.Tensor]:
    """Write the score store; return its path and the per-document scores.

    With ``per_epoch_scores`` the rows of ``scores`` are ``epoch *
    num_train_docs + doc_id``: they go to ``epoch_scores/`` with the step each
    row was trained at, and their sum over epochs to ``scores/``.
    """
    if run_cfg.per_epoch_scores:
        epoch_path = Path(run_cfg.run_path) / "epoch_scores"
        arr = scores.float().numpy()
        save_sequence_scores(epoch_path, arr if arr.ndim > 1 else arr[:, None])
        step_rows = score_rows_by_step(
            train_dataset, run_cfg.batch_size, len(scores), "doc_ids"
        )
        # The first step at which each row was trained on, or -1 if never.
        first = np.full(len(scores), -1, dtype=np.int64)
        for step, rows in enumerate(step_rows):
            first[rows[first[rows] < 0]] = step
        np.save(epoch_path / "steps.npy", first)
        print(f"Saved per-epoch attribution scores to {epoch_path}")
        num_epochs = max(1, run_cfg.num_epochs)
        scores = scores.reshape(num_epochs, -1, *scores.shape[1:]).sum(0)

    score_path = save_magic_scores(
        run_cfg.run_path, scores, train_dataset, padding, per_token
    )
    return score_path, scores


def plot_scores(
    run_cfg: "MagicConfig | GnhUnrollConfig",
    scores: torch.Tensor,
    train_dataset: Dataset,
    per_token: bool,
    lrs: list[float],
) -> None:
    """Write ``score_vs_step.png`` from the scores before ``save_scores`` sums them."""
    num_epochs = max(1, run_cfg.num_epochs)
    # A summed score mixes a document's epochs, so it can't be placed at one step.
    if num_epochs > 1 and not run_cfg.per_epoch_scores:
        print(
            "Skipping score_vs_step.png: each document's score sums its "
            f"{num_epochs} epochs. Set per_epoch_scores to plot one score per step."
        )
        return
    plot_score_trajectory(
        scores.float().numpy(),
        train_dataset,
        run_cfg.batch_size,
        Path(run_cfg.run_path) / "score_vs_step.png",
        id_column="example_ids" if per_token else "doc_ids",
        num_epochs=num_epochs,
        lrs=lrs,
    )


def worker(
    global_rank: int,  # global
    rank: int,  # local
    world_size: int,
    train_dataset: Dataset,
    query_dataset: Dataset | None,
    num_train_docs: int,
    num_query_docs: int,
    run_cfg: TrainingConfig,
    score_path: str = "",
    validate: bool = False,
    baseline_model: str = "",
):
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

    # Plain magic runs enter with score_path="" (scores are computed below).
    per_token = (isinstance(run_cfg, MagicConfig) and run_cfg.attribute_tokens) or (
        score_path and scores_are_per_token(score_path)
    )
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

    log_fn = None
    if run_cfg.wandb_project and global_rank == 0:
        log_fn = wandb_log_fn(run_cfg.wandb_project, config=asdict(run_cfg))

    if dist.is_initialized():
        dist.barrier()

    schedule = run_cfg.lr_schedule.get_schedule(len(stream))
    torch.manual_seed(run_cfg.seed)
    torch.cuda.manual_seed_all(run_cfg.seed)
    ckpts_path = os.path.join(run_cfg.run_path, "checkpoints")

    if baseline_model:
        # The leave-k-out retrains still start from run_cfg.model.
        trainer, fwd_state, model = prepare_trainer(
            replace(run_cfg, model=baseline_model), rank, schedule
        )
    else:
        trainer, fwd_state, model = prepare_trainer(run_cfg, rank, schedule)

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

    # A sliced run leaves the shared baseline to the process that starts at 0.
    trails_slice = (
        isinstance(run_cfg, ValidationConfig)
        and isinstance(run_cfg.method, LDSConfig)
        and run_cfg.method.start != 0
    )
    if run_cfg.save_models and not trails_slice:
        # Gather on every rank, save on rank 0.
        with fwd_state.activate(model), torch.no_grad():
            state = full_state_dict(model)
        if global_rank == 0:
            # For the leave-k-out family the trained model is the query baseline
            # that evaluate_retrained reads from retrained/base.
            if isinstance(run_cfg, ValidationConfig):
                base_dir = os.path.join(run_cfg.run_path, "retrained", "base")
            else:
                base_dir = os.path.join(run_cfg.run_path, "model")
            os.makedirs(base_dir, exist_ok=True)
            model.save_pretrained(base_dir, state_dict=state, safe_serialization=True)
            base_tokenizer = AutoTokenizer.from_pretrained(
                run_cfg.tokenizer or run_cfg.model
            )
            base_tokenizer.save_pretrained(base_dir)
        del state

    # If no query dataset is provided, skip backward and validation entirely
    if query_dataset is None:
        return
    elif not isinstance(run_cfg, ValidationConfig):
        raise RuntimeError(
            "run_cfg must be a ValidationConfig if query_dataset is provided"
        )

    # Pad query dataset to be divisible by batch_size (weight=0 for padding)
    num_real_query_docs = num_query_docs
    query_dataset, num_query_docs, query_padding = pad_dataset_to_batch_size(
        query_dataset, run_cfg.batch_size, num_query_docs, "Query", global_rank
    )
    if len(query_dataset) < run_cfg.batch_size:
        raise ValueError(
            f"Query dataset has {len(query_dataset)} examples, fewer than "
            f"batch_size={run_cfg.batch_size}. Use a larger query split or "
            f"smaller batch_size."
        )

    # Compute query gradients
    query_stream = DataStream(
        query_dataset,
        run_cfg.batch_size,
        device=get_device(rank),
        input_key=run_cfg.query.prompt_column,
        weight_shape=(num_query_docs,),
    )
    # query_stream.weights is always 1D (weight_shape=(num_query_docs,))
    query_padding.zero_weights(query_stream.weights.data)

    query_grads, baseline = compute_query_gradients(
        fwd_state,
        model,
        query_stream,
        run_cfg.query.aggregation,
        run_cfg.fsdp,
        run_cfg.grad_accum_steps,
        ckpts_path,
        run_cfg.ckpt_avg_k,
    )

    # A contrast set turns the query into ``loss(query) - loss(contrast)``:
    # subtract its aggregated gradient and baseline loss.
    contrast_stream = build_contrast_stream(
        run_cfg, run_cfg.query, get_device(rank), global_rank
    )
    if contrast_stream is not None:
        contrast_grads, contrast_baseline = compute_query_gradients(
            fwd_state,
            model,
            contrast_stream,
            run_cfg.query.aggregation,
            run_cfg.fsdp,
            run_cfg.grad_accum_steps,
            ckpts_path,
            run_cfg.ckpt_avg_k,
        )
        query_grads = {k: g - contrast_grads[k] for k, g in query_grads.items()}
        baseline = baseline - contrast_baseline

    multi_query = False
    if not score_path and run_cfg.query.aggregation == "none":
        # Per-query MAGIC: one backward per query, sharing the forward. Yields
        # the unit for a per-query LDS.
        if not isinstance(run_cfg, MagicConfig):
            raise RuntimeError("run_cfg must be a MagicConfig to compute scores")
        assert query_dataset is not None

        scores = compute_per_query_magic_scores(
            trainer,
            ckpts_path,
            stream,
            fwd_state,
            model,
            query_dataset,
            num_real_query_docs,
            run_cfg,
            world_size,
            global_rank,
            padding,
        )
        multi_query = True
        if global_rank == 0:
            print(f"Baseline loss: {baseline}")
            print(f"Score summary: {describe(scores.flatten())}")
            score_path, doc_scores = save_scores(
                run_cfg, scores, train_dataset, padding, bool(per_token)
            )
            plot_scores(
                run_cfg,
                scores,
                train_dataset,
                bool(per_token),
                [float(schedule(step)) for step in range(len(stream))],
            )
            scores = doc_scores
    elif not score_path:
        # Sanity check
        if not isinstance(run_cfg, MagicConfig):
            raise RuntimeError("run_cfg must be a MagicConfig to compute scores")
        if run_cfg.save_mode == "interval":
            raise ValueError("save_mode='interval' not supported for MAGIC attribution")

        stream.requires_grad = True
        opt_grads = [
            torch.zeros_like(buf)
            for buf in tree_iter(fwd_state.opt_state)
            if isinstance(buf, torch.Tensor) and buf.is_floating_point()
        ]
        bwd_state = BackwardState(
            query_grads,
            opt_grads,
            torch.zeros_like(stream.weights),
        )

        bwd_state = trainer.backward(
            ckpts_path,
            stream,
            bwd_state,
            fwd_state,
            cleanup=run_cfg.cleanup_ckpts,
            debug=run_cfg.debug,
            inplace=True,
            fsdp=run_cfg.fsdp,
            resume=run_cfg.resume,
            save_every=run_cfg.backward_save_every,
            save_mode=run_cfg.save_mode,
            max_grad_norm=run_cfg.max_grad_norm,
            grad_accum_steps=run_cfg.grad_accum_steps,
            double_backward_batch_size=run_cfg.double_backward_batch_size,
        )
        if world_size > 1:
            dist.all_reduce(bwd_state.weight_grads, op=dist.ReduceOp.SUM)

        scores = padding.trim(bwd_state.weight_grads.cpu())

        if global_rank == 0:
            print(f"Baseline loss: {baseline}")

            summ = describe(scores.flatten())
            print(f"Score summary: {summ}")

            score_path, doc_scores = save_scores(
                run_cfg, scores, train_dataset, padding, bool(per_token)
            )
            plot_scores(
                run_cfg,
                scores,
                train_dataset,
                bool(per_token),
                [float(schedule(step)) for step in range(len(stream))],
            )
            scores = doc_scores
    else:
        scores, multi_query = load_scores_loss_signed(score_path)

    stream.requires_grad = False

    if not validate:
        return

    validate_scores(
        run_cfg,
        scores,
        multi_query,
        global_rank=global_rank,
        rank=rank,
        schedule=schedule,
        stream=stream,
        query_stream=query_stream,
        contrast_stream=contrast_stream,
        fwd_state=fwd_state,
        model=model,
        baseline=baseline,
        num_query_docs=num_query_docs,
        query_padding=query_padding,
        padding=padding,
    )


def run_magic(
    run_cfg: TrainingConfig,
    *,
    score_path: str = "",
    validate: bool = False,
    baseline_model: str = "",
):
    """Train ``run_cfg``, score the query set, and validate those scores."""
    if validate and not isinstance(run_cfg, ValidationConfig):
        raise TypeError("validation requires a ValidationConfig")

    run_path = Path(run_cfg.run_path)
    is_main_node = int(os.environ.get("SLURM_PROCID", 0)) == 0
    multi_node = run_cfg.distributed.nnode > 1

    if is_main_node:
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

    # HF datasets caches are not safe for concurrent writers, so the main node
    # must finish populating the cache before others read from it. The job id
    # keeps a stale barrier from releasing the wait early.
    job_id = os.environ.get("SLURM_JOB_ID", "")
    barrier = run_path / f".preprocess_done{job_id}" if multi_node else None
    if barrier is not None and not is_main_node:
        # Don't create run_path here to avoid multi-node hang.
        while not barrier.exists():
            time.sleep(0.5)

    train_ds, train_n = setup_data_pipeline(run_cfg)
    train_ds = attach_doc_ids_if_missing(train_ds)
    train_ds = attach_example_ids(train_ds)

    num_epochs = max(1, run_cfg.num_epochs)
    per_epoch = isinstance(run_cfg, MagicConfig) and run_cfg.per_epoch_scores
    train_ds = shuffled_epochs(
        train_ds, run_cfg.seed, num_epochs, epoch_doc_offset=train_n if per_epoch else 0
    )
    if per_epoch:
        train_n *= num_epochs

    if isinstance(run_cfg, ValidationConfig):
        query_ds, query_n = setup_data_pipeline(run_cfg, run_cfg.query)
    else:
        query_ds, query_n = None, 0

    if barrier is not None and is_main_node:
        barrier.touch()

    launch_distributed_run(
        "run_magic",
        worker,
        [
            train_ds,
            query_ds,
            train_n,
            query_n,
            run_cfg,
            score_path,
            validate,
            baseline_model,
        ],
        run_cfg.distributed,
    )


def main():
    parser = ArgumentParser()
    parser.add_arguments(MagicConfig, dest="run_cfg")
    args = parser.parse_args()

    run_cfg: MagicConfig = args.run_cfg
    run_magic(run_cfg)


if __name__ == "__main__":
    main()
