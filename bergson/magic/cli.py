import gc
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset
from scipy.stats import describe
from simple_parsing import ArgumentParser
from torchopt.pytree import tree_iter

from ..data import (
    compute_num_token_grads,
)
from ..distributed import launch_distributed_run
from ..score.score_writer import save_sequence_scores, save_token_scores
from ..utils.utils import (
    get_device,
)
from ..utils.worker_utils import setup_data_pipeline
from ..validate import save_baseline_model
from .config import MagicConfig

if TYPE_CHECKING:
    from ..gnh_unroll.config import GnhUnrollConfig
from ..training.data_stream import (
    DataStream,
    Padding,
    pad_dataset_to_batch_size,
)
from ..training.query import (
    build_query_stream,
    compute_contrasted_query_gradients,
    compute_query_gradients,
)
from ..training.run import (
    build_train_stream,
    init_worker,
    load_train_dataset,
    main_node_first,
    prepare_run_path,
    prepare_trained_state,
)
from ..training.trainer import BackwardState, TrainerState
from .score_plot import (
    plot_score_trajectory,
    score_rows_by_step,
)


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
    query_dataset: Dataset,
    num_train_docs: int,
    num_query_docs: int,
    run_cfg: MagicConfig,
):
    init_worker(run_cfg, global_rank, rank, world_size)

    per_token = run_cfg.attribute_tokens
    train_dataset, stream, padding = build_train_stream(
        run_cfg, train_dataset, num_train_docs, rank, global_rank, per_token
    )

    schedule = run_cfg.lr_schedule.get_schedule(len(stream))
    ckpts_path = os.path.join(run_cfg.run_path, "checkpoints")
    trainer, fwd_state, model = prepare_trained_state(
        run_cfg, stream, schedule, ckpts_path, rank, global_rank
    )
    save_baseline_model(run_cfg, fwd_state, model, global_rank)

    num_real_query_docs = num_query_docs
    query_dataset, query_stream, _, _ = build_query_stream(
        run_cfg, query_dataset, num_query_docs, get_device(rank), global_rank
    )
    query_grads, baseline, _ = compute_contrasted_query_gradients(
        run_cfg, fwd_state, model, query_stream, ckpts_path, global_rank
    )

    if run_cfg.query.aggregation == "none":
        # Per-query MAGIC: one backward per query, sharing the forward. Yields
        # the unit for a per-query LDS.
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
    else:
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
        print(f"Score summary: {describe(scores.flatten())}")
        save_scores(run_cfg, scores, train_dataset, padding, per_token)
        plot_scores(
            run_cfg,
            scores,
            train_dataset,
            per_token,
            [float(schedule(step)) for step in range(len(stream))],
        )


def run_magic(run_cfg: MagicConfig):
    """Train ``run_cfg`` and score its training documents against the query set."""
    prepare_run_path(run_cfg)
    with main_node_first(run_cfg):
        train_ds, train_n = load_train_dataset(run_cfg, run_cfg.per_epoch_scores)
        query_ds, query_n = setup_data_pipeline(run_cfg, run_cfg.query)

    launch_distributed_run(
        "run_magic",
        worker,
        [train_ds, query_ds, train_n, query_n, run_cfg],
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
