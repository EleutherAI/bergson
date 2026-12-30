"""Query streams and the gradient of their loss at a trained state."""

import torch
import torch.distributed as dist
from datasets import Dataset
from torch.distributed._functional_collectives import (
    all_reduce as differentiable_all_reduce,
)
from torch.distributed._functional_collectives import (
    wait_tensor,
)
from tqdm import tqdm

from ..config.config import QuerySetConfig, TrainingConfig, ValidationConfig
from ..data import sorted_checkpoints
from ..utils.utils import current_device
from ..utils.worker_utils import setup_data_pipeline
from .data_stream import (
    DataStream,
    Padding,
    mask_padded_rows,
    pad_dataset_to_batch_size,
)
from .grad_accum import accumulate_grads
from .trainer import TrainerState


def build_query_stream(
    run_cfg: ValidationConfig,
    query_dataset: Dataset,
    num_query_docs: int,
    device: torch.device | str,
    rank: int,
) -> tuple[Dataset, DataStream, Padding, int]:
    """Pad the query set to a multiple of the batch size and stream it.

    Returns the padded dataset, its stream, the padding and the padded
    document count.
    """
    query_dataset, num_query_docs, query_padding = pad_dataset_to_batch_size(
        query_dataset, run_cfg.batch_size, num_query_docs, "Query", rank
    )
    if len(query_dataset) < run_cfg.batch_size:
        raise ValueError(
            f"Query dataset has {len(query_dataset)} examples, fewer than "
            f"batch_size={run_cfg.batch_size}. Use a larger query split or "
            f"smaller batch_size."
        )

    query_stream = DataStream(
        query_dataset,
        run_cfg.batch_size,
        device=device,
        input_key=run_cfg.query.prompt_column,
        weight_shape=(num_query_docs,),
    )
    query_padding.zero_weights(query_stream.weights.data)
    return query_dataset, query_stream, query_padding, num_query_docs


def build_contrast_stream(
    run_cfg: TrainingConfig,
    query: QuerySetConfig,
    device: torch.device | str,
    rank: int,
) -> DataStream | None:
    """The ``query.contrast`` stream, padded like the query stream, or None."""
    if query.contrast is None:
        return None
    ds, n = setup_data_pipeline(run_cfg, query.contrast)
    ds, n, padding = pad_dataset_to_batch_size(
        ds, run_cfg.batch_size, n, "Contrast", rank
    )
    stream = DataStream(
        ds,
        run_cfg.batch_size,
        device=device,
        input_key=query.contrast.prompt_column,
        weight_shape=(n,),
    )
    padding.zero_weights(stream.weights.data)
    return stream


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


def compute_contrasted_query_gradients(
    run_cfg: ValidationConfig,
    fwd_state: TrainerState,
    model: torch.nn.Module,
    query_stream: DataStream,
    ckpts_path: str,
    rank: int,
) -> tuple[dict[str, torch.Tensor], float, DataStream | None]:
    """Compute the query gradients and baseline loss of ``run_cfg.query``.

    A contrast set turns the query into ``loss(query) - loss(contrast)``: its
    aggregated gradient and baseline loss are subtracted, and its stream is
    returned.
    """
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

    contrast_stream = build_contrast_stream(
        run_cfg, run_cfg.query, query_stream.device, rank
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

    return query_grads, baseline, contrast_stream
