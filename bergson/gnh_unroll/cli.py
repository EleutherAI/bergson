"""The ``gnh-unroll`` command: unrolled Gauss-Newton scores of a query set
against the documents of an AdamW training run."""

import os
from collections.abc import Callable

import torch
import torch.distributed as dist
from datasets import Dataset
from scipy.stats import describe
from tqdm import tqdm

from ..data import sorted_checkpoints
from ..distributed import launch_distributed_run
from ..magic.cli import plot_scores, save_scores
from ..training.data_stream import (
    DataStream,
    Padding,
)
from ..training.query import (
    build_one_query_stream,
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
    prepare_seeded_trainer,
    prepare_trained_state,
    save_model,
)
from ..training.trainer import Trainer, TrainerState
from ..utils.utils import get_device
from ..utils.worker_utils import setup_data_pipeline
from .config import GnhUnrollConfig
from .unroll import unroll_scores, unrolled_names


def replay_to_end(
    trainer: Trainer,
    state: TrainerState,
    stream: DataStream,
    ckpts_path: str,
    grad_accum_steps: int,
) -> TrainerState:
    """Load the last complete checkpoint in ``ckpts_path`` into ``state`` and
    step it to the end of ``stream`` without writing anything."""
    complete = [
        (i, p)
        for i, p in sorted_checkpoints(ckpts_path)
        if os.path.exists(os.path.join(p, ".metadata"))
    ]
    if not complete:
        raise FileNotFoundError(f"No complete checkpoints in {ckpts_path}")
    last, path = complete[-1]
    if last > len(stream):
        raise ValueError(
            f"{path} is past the end of this run ({len(stream)} steps); the "
            "training options must match the run that wrote the checkpoints."
        )
    state.load(path)
    state.detach_()
    state.batch_index = last
    main = not dist.is_initialized() or dist.get_rank() == 0
    for t in tqdm(range(last, len(stream)), desc="Replaying", disable=not main):
        state = trainer.step(
            state, stream[t], inplace=True, grad_accum_steps=grad_accum_steps
        )
    return state


def score_queries(
    trainer: Trainer,
    ckpts_path: str,
    stream: DataStream,
    fwd_state: TrainerState,
    query_grad: Callable[[int], dict[str, torch.Tensor]],
    num_queries: int,
    run_cfg: GnhUnrollConfig,
    world_size: int,
    global_rank: int,
    padding: Padding,
    schedule: Callable[[int], float],
) -> torch.Tensor:
    """Scores of ``num_queries`` queries against every training document,
    ``[num_train_docs, num_queries]``.

    ``query_grad(i)`` is a collective that returns query ``i``'s gradient on
    every rank. Queries are dealt round-robin to the ranks and each rank scores
    ``query_batch_size`` of its own per pass back through the run. Each pass
    writes ``<run_path>/per_query/q{i}.pt``, and a pass on disk is skipped on
    resume.
    """
    device = stream.weights.device
    scores_dir = os.path.join(run_cfg.run_path, "per_query")
    if global_rank == 0:
        os.makedirs(scores_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    def query_path(qi: int) -> str:
        return os.path.join(scores_dir, f"q{qi}.pt")

    names = unrolled_names(trainer.model, fwd_state.params)
    mine = list(range(global_rank, num_queries, world_size))
    size = run_cfg.query_batch_size
    passes = -(-max(1, -(-num_queries // world_size)) // size)
    for p in range(passes):
        group = mine[p * size : (p + 1) * size]
        todo = [qi for qi in group if not os.path.exists(query_path(qi))]
        done = torch.tensor([len(todo) == 0], device=device)
        if world_size > 1:
            dist.all_reduce(done, op=dist.ReduceOp.MIN)
        if bool(done.item()):
            continue

        queries = []
        for qi in range(num_queries):
            # Every rank takes part in each gradient, then keeps its own.
            if (qi // world_size) // size != p:
                continue
            grads = query_grad(qi)
            if qi in group:
                queries.append({k: grads[k] for k in names})
            del grads

        scores = unroll_scores(
            trainer,
            ckpts_path,
            stream,
            fwd_state,
            queries,
            lr=schedule,
            betas=(run_cfg.adam_beta1, run_cfg.adam_beta2),
            eps=run_cfg.adam_eps,
            eps_root=run_cfg.eps_root,
            weight_decay=run_cfg.weight_decay,
            grad_accum_steps=run_cfg.grad_accum_steps,
            double_backward_batch_size=run_cfg.double_backward_batch_size,
            log_dir=run_cfg.run_path if run_cfg.debug else "",
        )
        del queries
        for j, qi in enumerate(group):
            s = padding.trim(scores[..., j].cpu())
            torch.save(s, query_path(qi) + ".tmp")
            os.replace(query_path(qi) + ".tmp", query_path(qi))
        if world_size > 1:
            dist.barrier()
        if global_rank == 0:
            print(f"[gnh-unroll] pass {p + 1}/{passes} scored")

    return torch.stack([torch.load(query_path(qi)) for qi in range(num_queries)], -1)


def worker(
    global_rank: int,
    rank: int,
    world_size: int,
    train_dataset: Dataset,
    query_dataset: Dataset,
    num_train_docs: int,
    num_query_docs: int,
    run_cfg: GnhUnrollConfig,
):
    init_worker(run_cfg, global_rank, rank, world_size)
    device = get_device(rank)

    train_dataset, stream, padding = build_train_stream(
        run_cfg,
        train_dataset,
        num_train_docs,
        rank,
        global_rank,
        run_cfg.attribute_tokens,
    )
    schedule = run_cfg.lr_schedule.get_schedule(len(stream))

    if run_cfg.checkpoints:
        ckpts_path = run_cfg.checkpoints
        trainer, fwd_state, model = prepare_seeded_trainer(run_cfg, rank, schedule)
        fwd_state = replay_to_end(
            trainer, fwd_state, stream, ckpts_path, run_cfg.grad_accum_steps
        )
    else:
        ckpts_path = os.path.join(run_cfg.run_path, "checkpoints")
        trainer, fwd_state, model = prepare_trained_state(
            run_cfg, stream, schedule, ckpts_path, rank, global_rank
        )

    if run_cfg.save_models:
        # The leave-k-out family reads the trained model from retrained/base
        # as the query baseline.
        save_model(
            run_cfg,
            fwd_state,
            model,
            os.path.join(run_cfg.run_path, "retrained", "base"),
            global_rank,
        )

    num_real_query_docs = num_query_docs
    query_dataset, query_stream, _, _ = build_query_stream(
        run_cfg, run_cfg.query, query_dataset, num_query_docs, device, global_rank
    )
    query_grads, baseline, _ = compute_contrasted_query_gradients(
        run_cfg, run_cfg.query, fwd_state, model, query_stream, global_rank
    )
    fwd_state.detach_()

    def one_query_grad(qi: int) -> dict[str, torch.Tensor]:
        qstream = build_one_query_stream(
            run_cfg.query, query_dataset, qi, world_size, device, global_rank
        )
        grads, _ = compute_query_gradients(
            fwd_state, model, qstream, "mean", False, run_cfg.grad_accum_steps
        )
        fwd_state.detach_()
        return grads

    if run_cfg.query.aggregation == "none":
        query_grad, num_queries = one_query_grad, num_real_query_docs
    else:
        query_grad, num_queries = lambda qi: query_grads, 1

    scores = score_queries(
        trainer,
        ckpts_path,
        stream,
        fwd_state,
        query_grad,
        num_queries,
        run_cfg,
        world_size,
        global_rank,
        padding,
        schedule,
    )

    if global_rank == 0:
        print(f"Baseline loss: {baseline}")
        print(f"Score summary: {describe(scores.flatten())}")
        save_scores(run_cfg, scores, train_dataset, padding, run_cfg.attribute_tokens)
        if not run_cfg.attribute_tokens:
            plot_scores(
                run_cfg,
                scores,
                train_dataset,
                False,
                [float(schedule(step)) for step in range(len(stream))],
            )


def run_gnh_unroll(run_cfg: GnhUnrollConfig):
    """Score ``run_cfg.query`` against the documents of ``run_cfg``'s training
    run with unrolled Gauss-Newton."""
    prepare_run_path(run_cfg)
    with main_node_first(run_cfg):
        train_ds, train_n = load_train_dataset(run_cfg, run_cfg.per_epoch_scores)
        query_ds, query_n = setup_data_pipeline(run_cfg, run_cfg.query)

    launch_distributed_run(
        "run_gnh_unroll",
        worker,
        [train_ds, query_ds, train_n, query_n, run_cfg],
        run_cfg.distributed,
    )
