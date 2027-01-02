from collections.abc import Callable, Iterator, Mapping

import torch
from peft import PeftModel
from torch import Tensor
from torch.func import functional_call, jvp
from transformers import PreTrainedModel

from bergson.collector.collector import (
    labeled_positions,
    logits_at,
    position_chunks,
    token_losses,
)
from bergson.config.config import IndexConfig, PreprocessConfig
from bergson.gradients import LayerAdapter
from bergson.score.block_backward import embedding_gradient
from bergson.utils.forward_ad import NormTangentDtype

Direction = tuple[Tensor | tuple[Tensor, Tensor], str, str | None, bool]
"""A module's queries, its weight and bias names, and whether it stores its
weight ``[in, out]``. See :func:`query_directions`."""


def check_token_influence_supported(
    index_cfg: IndexConfig, preprocess_cfg: PreprocessConfig, token_influence: str
):
    """Raise if the run needs something forward-mode scoring can't reproduce."""
    unsupported = {
        "projection_dim != 0": index_cfg.projection_dim != 0,
        "unit_normalize": preprocess_cfg.unit_normalize,
        "loss_fn='kl'": index_cfg.loss_fn == "kl",
        "optimizer_state": bool(index_cfg.optimizer_state),
        "split_attention_modules": bool(index_cfg.split_attention_modules),
        "fsdp": index_cfg.fsdp,
        "moe_experts": bool(index_cfg.moe_experts),
        f"precision={index_cfg.precision!r}": index_cfg.precision in ("int4", "int8"),
        # Input token rows don't sum to the per-example score.
        "attribute_tokens=False": (
            token_influence != "output" and not index_cfg.attribute_tokens
        ),
        "data.span_column": (
            token_influence != "output" and index_cfg.data.span_column is not None
        ),
    }
    found = [name for name, bad in unsupported.items() if bad]
    if found:
        raise ValueError(
            f"token_influence={token_influence!r} doesn't support "
            f"{', '.join(found)}. Set "
            "token_influence='gradient' to score per-token gradients."
        )


def check_on_gpus(model: PreTrainedModel | PeftModel):
    """Raise if part of the model is offloaded to the CPU or disk."""
    offloaded = {"cpu", "disk"} & set(getattr(model, "hf_device_map", {}).values())
    # Offloading reloads each weight before its module runs, which would replace
    # the weight that carries the query direction.
    if offloaded and torch.cuda.is_available():
        raise ValueError(
            f"Forward-mode token_influence can't score a model offloaded to "
            f"{', '.join(sorted(offloaded))}. Use more GPUs or a lower precision."
        )


def query_directions(
    model: PreTrainedModel | PeftModel,
    queries: Mapping[str, Tensor | tuple[Tensor, Tensor]],
    target_info: dict[str, tuple[torch.device, torch.Size, bool]],
) -> list[Direction]:
    """Match each scored module's query block to the parameters it moves.

    ``queries`` maps a module name under ``model.base_model`` to its
    ``[grad_dim, num_queries]`` query block, or to the block's factors from
    ``low_rank_query``. Queries are laid out ``[out, in]`` with the bias as a
    trailing column when the module's bias is collected. Only
    modules in both the query and ``target_info`` are scored, as with gradients.
    Returns ``(block, weight name, bias name, transposed)`` per module, with the
    block on the weight's device, where ``transposed`` marks layers that store
    their weight ``[in, out]``.
    """
    param_names = {id(p): name for name, p in model.named_parameters()}
    directions = []
    seen = set()
    for name, block in queries.items():
        if name not in target_info:
            continue
        module = model.base_model.get_submodule(name)
        if not isinstance(module, LayerAdapter.supported_modules):
            raise ValueError(
                f"token_influence can't score {name}: "
                f"{type(module).__name__} is not a supported layer type."
            )
        out_dim = getattr(module, LayerAdapter.out_attr(module))
        in_dim = getattr(module, LayerAdapter.in_attr(module))
        if module.weight.numel() != out_dim * in_dim:
            raise ValueError(
                f"token_influence can't score {name}: its weight has "
                f"{module.weight.numel()} entries but the gradient block covers "
                f"{out_dim * in_dim}, so no direction maps onto the weight."
            )
        has_bias = target_info[name][2]
        cols = in_dim + int(has_bias)
        if isinstance(block, tuple):
            entries = block[0].shape[1] * block[1].shape[2]
        else:
            entries = block.shape[0]
        if entries != out_dim * cols:
            raise ValueError(
                f"The query for {name} has {entries} entries, but the "
                f"module has {out_dim * cols} parameters. Forward-mode "
                "token_influence needs an unprojected query."
            )

        weight_name = param_names[id(module.weight)]
        bias_name = param_names[id(module.bias)] if has_bias else None
        # Moving a shared weight would move every module that uses it.
        for param in (weight_name, bias_name):
            if param in seen:
                raise ValueError(
                    f"token_influence can't score shared parameter {param}."
                )
            if param is not None:
                seen.add(param)
        device = module.weight.device
        block = (
            tuple(factor.to(device) for factor in block)
            if isinstance(block, tuple)
            else block.to(device)
        )
        directions.append(
            (block, weight_name, bias_name, LayerAdapter.weight_transposed(module))
        )
    if not directions:
        raise ValueError("The query has no modules in common with the scored ones.")
    return directions


def count_queries(directions: list[Direction]) -> int:
    block = directions[0][0]
    return len(block[0]) if isinstance(block, tuple) else block.shape[1]


def query_direction(
    directions: list[Direction],
    params: dict[str, Tensor],
    q: int,
) -> dict[str, Tensor]:
    """Reshape query column ``q`` into a direction for each parameter it moves."""
    direction = {}
    for block, weight_name, bias_name, transposed in directions:
        weight = params[weight_name]
        out_dim = weight.shape[1] if transposed else weight.shape[0]
        in_dim = weight.numel() // out_dim
        if isinstance(block, tuple):
            v = block[0][q] @ block[1][q]
        else:
            v = block[:, q].reshape(out_dim, -1)
        v = v.to(weight.dtype)
        w = v[:, :in_dim]
        direction[weight_name] = (w.T if transposed else w).reshape(weight.shape)
        if bias_name is not None:
            direction[bias_name] = v[:, in_dim]
    return direction


def query_moves(
    model: PreTrainedModel | PeftModel,
    directions: list[Direction],
) -> Iterator[tuple[dict[str, Tensor], dict[str, Tensor]]]:
    """Yield the parameters each query column moves and its direction for them."""
    params = {name: p.detach() for name, p in model.named_parameters()}
    for q in range(count_queries(directions)):
        direction = query_direction(directions, params, q)
        yield {name: params[name] for name in direction}, direction


def loss_weights(y: Tensor, cfg: IndexConfig, advantage: list[float] | None) -> Tensor:
    """The weight ``fwd_bwd_factory`` gives each loss term, ``[N, S - 1]``."""
    masks = y[:, 1:] != -100
    weights = torch.ones_like(masks, dtype=torch.float32)
    if cfg.loss_reduction == "mean":
        weights = weights / masks.sum(dim=1, keepdim=True).clamp_min(1)
    if advantage is not None:
        weights = weights * torch.tensor(advantage, device=y.device).unsqueeze(1)
    return weights


def labeled_losses(
    labels: Tensor, weights: Tensor, cfg: IndexConfig
) -> Callable[[Tensor, slice], Tensor]:
    """The weighted loss terms of the logits at a slice of the positions of
    ``labels`` and ``weights``, both ``[N, positions]``."""

    def losses(logits: Tensor, chunk: slice) -> Tensor:
        # On the last block's GPU when the model is split across several.
        terms = token_losses(
            cfg.loss_fn,
            logits.float(),
            labels[:, chunk].to(logits.device),
            cfg.label_smoothing,
        )
        return terms.float() * weights[:, chunk].to(logits.device)

    return losses


def output_token_influence(
    model: PreTrainedModel | PeftModel,
    x: Tensor,
    y: Tensor,
    directions: list[Direction],
    cfg: IndexConfig,
    advantage: list[float] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return how fast each loss term changes as the weights move along each
    query, ``[N, S - 1, num_queries]``, and each document's loss, ``[N]``.

    Entry ``t`` belongs to the loss on token ``t + 1``, weighted as
    ``fwd_bwd_factory`` weights it, so the entries of a document sum to its
    gradient's dot product with the query, and its loss is the one
    ``fwd_bwd_factory`` returns. ``torch.func.jvp`` computes the rates in one
    forward pass per query.
    """
    labels = y[:, 1:]
    keep = labeled_positions(labels)
    weights = loss_weights(y, cfg, advantage)[:, keep]
    losses = labeled_losses(labels[:, keep], weights, cfg)

    def all_losses(moved: dict[str, Tensor]) -> Tensor:
        def run(**kwargs) -> Tensor:
            return functional_call(model, moved, (x,), kwargs).logits

        logits = logits_at(model, run, keep)
        return torch.cat(
            [losses(logits[:, chunk], chunk) for chunk in position_chunks(logits)],
            dim=1,
        )

    scores = weights.new_zeros(*labels.shape, count_queries(directions))
    doc_losses = weights.new_zeros(len(weights))
    with torch.no_grad(), NormTangentDtype():
        for q, (moved, direction) in enumerate(query_moves(model, directions)):
            result = jvp(all_losses, (moved,), (direction,))
            scores[:, keep, q] = result[1]
            # The losses themselves are the same for every query column.
            doc_losses = result[0].sum(dim=1)
    return scores, doc_losses


def input_slope(
    model: PreTrainedModel | PeftModel,
    x: Tensor,
    y: Tensor,
    directions: list[Direction],
    cfg: IndexConfig,
    advantage: list[float] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return how fast each document's gradient dot product with each query
    changes as each input token's embedding is scaled up, ``[N, S,
    num_queries]``, and each document's loss, ``[N]``.

    Entry ``t`` is the derivative of the query's rate along the weights with
    respect to scaling position ``t``'s embedding by ``1 + eps``, the input
    token influence of Grosse et al. (2023, Eq. 38), computed exactly with one
    backward pass and one forward-mode pass per query instead of their finite
    differences.
    """
    labels = y[:, 1:]
    keep = labeled_positions(labels)
    weights = loss_weights(y, cfg, advantage)
    losses = labeled_losses(labels[:, keep], weights[:, keep], cfg)

    def embedding_scale_gradient(moved: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        embeddings, grad_e, terms = embedding_gradient(
            model, moved, dict(input_ids=x), keep, losses
        )
        scores = (grad_e.float() * embeddings.float()).sum(-1)
        return scores.to(x.device), terms.sum(dim=1).to(x.device)

    scores = []
    doc_losses = weights.new_zeros(len(weights))
    # Differentiating the forward-mode pass instead is wrong through
    # F.layer_norm. torch.func.grad differentiates inside no_grad, which keeps
    # the scores off the autograd graph of the unmoved parameters.
    with torch.no_grad(), NormTangentDtype():
        for moved, direction in query_moves(model, directions):
            result = jvp(embedding_scale_gradient, (moved,), (direction,))
            # Each side is the scale gradient and the per-document losses.
            doc_losses = result[0][1]
            scores.append(result[1][0])
    return torch.stack(scores, dim=-1), doc_losses
