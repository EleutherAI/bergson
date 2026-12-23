"""Input token influence: how a document's score changes when one input token's
embedding is set to zero.

Zeroing token ``t`` leaves every position before ``t`` unchanged, so only
positions ``t`` onward are recomputed. A first pass over the document saves
each layer's keys and values. Each candidate's positions then run as one row
of a batch whose attention reads the saved keys and values before ``t`` and
its own after.
"""

from dataclasses import dataclass, field

import torch
from peft import PeftModel
from torch import Tensor
from torch.func import functional_call, jvp
from transformers import PreTrainedModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bergson.collector.collector import token_losses
from bergson.config.config import IndexConfig
from bergson.score.token_influence import (
    _NormTangentDtype,
    loss_weights,
    query_moves,
)

ATTENTION = "bergson_input_influence"


@dataclass
class Layer:
    """One attention layer's keys and values for the whole document,
    ``[KV, T, D]`` per key-value head."""

    k: Tensor
    v: Tensor


@dataclass
class ZeroingPass:
    """What the attention does on one forward pass, passed to it through the
    model's keyword arguments."""

    layers: list[Layer] = field(default_factory=list)
    """Filled in by the first pass and read by the candidates' passes."""

    first: Tensor | None = None
    """Each row's zeroed position, ``[n]``, on a candidates' pass."""

    prefix: int = 0
    """The last row's zeroed position: no row reads a saved key past it."""

    layer: int = 0
    """The next layer a candidates' pass reaches."""


def _causal(logits: Tensor) -> Tensor:
    T = logits.shape[-1]
    keep = torch.ones(T, T, dtype=torch.bool, device=logits.device).tril()
    return logits.masked_fill(~keep, float("-inf"))


def _wide(x: Tensor) -> Tensor:
    """``x`` in at least single precision."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def zeroing_attention(
    module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
):
    """Causal attention over one document on the first pass, and over the
    saved prefix plus each row's own positions on a candidates' pass.

    ``attention_mask`` is ignored: the first pass is one unpadded document and
    the candidates' pass builds its own mask.
    """
    state = kwargs.get("zeroing")
    if state is None:
        raise ValueError(f"{ATTENTION} attention needs a ZeroingPass.")
    unsupported = [
        name for name in ("softcap", "s_aux") if kwargs.get(name) is not None
    ]
    if unsupported:
        raise ValueError(f"Input token influence doesn't support {unsupported}.")

    q = query * scaling
    if state.first is None:
        groups = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(groups, 1)
        v = value.repeat_interleave(groups, 1)
        p = _wide(_causal(q @ k.transpose(-1, -2))).softmax(-1).to(v.dtype)
        state.layers.append(Layer(key[0], value[0]))
        return (p @ v).transpose(1, 2), None

    saved = state.layers[state.layer]
    state.layer += 1
    P, m = state.prefix, q.shape[2]
    # Query heads grouped by the key-value head they share, [n, KV, G, m, D].
    q = q.unflatten(1, (key.shape[1], -1))
    # Each row's positions see the unchanged document before its zeroed token,
    # then each other causally.
    prefix = torch.arange(P, device=q.device) < state.first[:, None]
    own = torch.ones(m, m, dtype=torch.bool, device=q.device).tril()
    logits = torch.cat(
        [
            torch.einsum("nkgjd,ksd->nkgjs", q, saved.k[:, :P]).masked_fill(
                ~prefix[:, None, None, None, :], float("-inf")
            ),
            torch.einsum("nkgjd,nkid->nkgji", q, key).masked_fill(~own, float("-inf")),
        ],
        dim=-1,
    )
    p = _wide(logits).softmax(-1).to(value.dtype)
    o = torch.einsum("nkgjs,ksd->nkgjd", p[..., :P], saved.v[:, :P])
    o = o + torch.einsum("nkgji,nkid->nkgjd", p[..., P:], value)
    return o.flatten(1, 2).transpose(1, 2), None


ALL_ATTENTION_FUNCTIONS.register(ATTENTION, zeroing_attention)


def zeroing_changes(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    x: Tensor,
    y: Tensor,
    weights: Tensor,
    cfg: IndexConfig,
) -> tuple[Tensor, Tensor]:
    """The change in one document's loss when each of its first ``T - 1``
    tokens' embeddings is zeroed, ``[T - 1]``, and the loss itself.

    ``x`` and ``y`` are the document's tokens and labels, ``[T]``, and
    ``weights`` its loss terms' weights, ``[T - 1]``.
    """
    T = len(x)
    # Position j's loss term predicts label j + 1; the last position has none.
    labels = torch.cat([y[1:], y.new_full((1,), -100)])
    weights = torch.cat([weights, weights.new_zeros(1)])

    def losses(logits: Tensor, positions: Tensor) -> Tensor:
        terms = token_losses(
            cfg.loss_fn, _wide(logits), labels[positions], cfg.label_smoothing
        )
        return _wide(terms) * weights[positions]

    config = model.config.get_text_config()
    sliding = getattr(config, "sliding_window", None)
    if sliding and getattr(config, "use_sliding_window", True) and T > sliding:
        raise ValueError(
            f"Input token influence doesn't support documents longer than the "
            f"model's {sliding}-token sliding window."
        )

    state = ZeroingPass()
    inputs = dict(input_ids=x[None], use_cache=False, zeroing=state)
    logits = functional_call(model, params, (), inputs).logits[0]
    base = losses(logits, torch.arange(T, device=x.device))
    # Other layers, like convolutions, would need the prefix too.
    if len(state.layers) != config.num_hidden_layers:
        raise ValueError(
            f"Input token influence needs every one of the model's "
            f"{config.num_hidden_layers} layers to be attention through "
            f"transformers' attention functions, but found {len(state.layers)}."
        )

    changes = []
    start = 0
    while start < T - 1:
        # The chunk's first candidate has the most positions to recompute.
        m = T - start
        stop = min(start + max(1, cfg.token_batch_size // m), T - 1)
        first = torch.arange(start, stop, device=x.device)
        # Positions past the document trail each row, so causal attention
        # keeps them from the real ones, and their labels are -100.
        positions = (first[:, None] + torch.arange(m, device=x.device)).clamp(max=T - 1)

        def zero_first(module, args, output):
            keep = torch.ones(positions.shape, device=output.device)
            keep[:, 0] = 0
            return output * keep.unsqueeze(-1).to(output.dtype)

        inputs = dict(
            input_ids=x[positions],
            position_ids=positions,
            use_cache=False,
            zeroing=ZeroingPass(state.layers, first=first, prefix=stop - 1),
        )
        hook = model.get_input_embeddings().register_forward_hook(zero_first)
        try:
            logits = functional_call(model, params, (), inputs).logits
        finally:
            hook.remove()
        changes.append((losses(logits, positions) - base[positions]).sum(dim=1))
        start = stop
    return torch.cat(changes), base.sum()


def input_token_influence(
    model: PreTrainedModel | PeftModel,
    x: Tensor,
    y: Tensor,
    directions: list[tuple[Tensor, str, str | None, bool]],
    cfg: IndexConfig,
    advantage: list[float] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return how much each document's gradient dot product with each query
    drops when each input token's embedding is set to zero, ``[N, S,
    num_queries]``, and each document's loss, ``[N]``.

    Tokens from a document's last label on can't change its loss, so they
    score zero and aren't run; that covers its padding. The model must use
    ``attn_implementation=ATTENTION``. ``torch.func.jvp`` finds the changes
    along the query, once per query column.
    """
    weights = loss_weights(y, cfg, advantage)
    positions = torch.arange(y.shape[1], device=y.device)
    lengths = torch.where(y != -100, positions + 1, 0).amax(dim=1)
    scores = torch.zeros(*x.shape, directions[0][0].shape[1], device=x.device)
    doc_losses = weights.new_zeros(len(x))
    with torch.no_grad(), _NormTangentDtype():
        for q, (moved, direction) in enumerate(query_moves(model, directions)):
            for i, T in enumerate(lengths.tolist()):
                if T < 2:
                    continue
                result = jvp(
                    lambda p: zeroing_changes(
                        model, p, x[i, :T], y[i, :T], weights[i, : T - 1], cfg
                    ),
                    (moved,),
                    (direction,),
                )
                # Each side is the loss changes and the document's loss.
                scores[i, : T - 1, q] = -result[1][0]
                doc_losses[i] = result[0][1]
    return scores, doc_losses
