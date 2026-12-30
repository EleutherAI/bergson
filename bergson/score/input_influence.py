"""Input token influence: how a document's score changes when one input token's
embedding is set to zero.

Zeroing token ``t`` leaves every position before ``t`` unchanged, so only
positions ``t`` onward are recomputed. A first pass over the document saves
each layer's keys and values. Each candidate's positions then run as one row
of a batch whose attention reads the saved keys and values before ``t`` and
its own after.

With a window ``w``, each row recomputes only positions ``t`` to ``t + w - 1``.
A later position ``s`` sees new keys and values there, and the change they
make to its attention output at each layer is exact given its original query.
That change is taken to the loss linearly, through the gradient of the loss
with respect to the attention output, which a backward pass over the first
pass finds.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from peft import PeftModel
from torch import Tensor, nn
from torch.func import functional_call, grad, jvp
from transformers import PreTrainedModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bergson.collector.collector import token_losses
from bergson.config.config import IndexConfig
from bergson.score.token_influence import loss_weights, query_moves
from bergson.utils.forward_ad import NormTangentDtype

ATTENTION = "bergson_input_influence"


@dataclass
class Layer:
    """One attention layer's view of the whole document: keys and values
    ``[KV, T, D]`` per key-value head, the rest ``[H, T, D]`` or ``[H, T]``
    per query head."""

    k: Tensor
    v: Tensor
    q: Tensor | None = None
    """Pre-scaled queries, kept only for a window."""
    grad_o: Tensor | None = None
    """The gradient of the document's loss with respect to the attention
    output."""


@dataclass
class ZeroingPass:
    """What the attention does on one forward pass, passed to it through the
    model's keyword arguments."""

    layers: list[Layer] = field(default_factory=list)
    """Filled in by the first pass and read by the candidates' passes."""

    estimate_later: bool = False
    """Keep what ``_later_changes`` reads."""

    first: Tensor | None = None
    """Each row's zeroed position, ``[n]``, on a candidates' pass."""

    prefix: int = 0
    """The last row's zeroed position: no row reads a saved key past it."""

    new_kv: list[tuple[Tensor, Tensor]] = field(default_factory=list)
    """Each layer's recomputed keys and values, ``[n, KV, m, D]``, from a
    candidates' pass."""

    layer: int = 0
    """The next layer a candidates' pass reaches."""

    grad_probe: Tensor | None = None
    """Added to the attention output of the one layer being differentiated."""


class _CausalAttention(torch.autograd.Function):
    """Causal ``softmax(q k^T) v`` and each query's log-normalizer. It saves
    ``q``, ``k``, ``v`` and the log-normalizers rather than the ``[T, T]``
    probabilities, and recomputes those in its backward and forward-mode
    rules."""

    @staticmethod
    def forward(q, k, v):
        logits = _wide(_causal(q @ k.transpose(-1, -2)))
        lse = logits.logsumexp(-1)
        return (logits - lse[..., None]).exp().to(v.dtype) @ v, lse

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)
        ctx.save_for_forward(*inputs, *output)

    @staticmethod
    def backward(ctx, *grads):
        grad_o, grad_lse = grads
        q, k, v, o, lse = ctx.saved_tensors
        p = _probabilities(q, k, lse)
        grad_p = _wide(grad_o @ v.transpose(-1, -2))
        grad_logits = p * (grad_p - _wide((grad_o * o).sum(-1, keepdim=True)))
        grad_logits = (grad_logits + p * grad_lse[..., None]).to(q.dtype)
        p = p.to(v.dtype)
        return (
            grad_logits @ k,
            grad_logits.transpose(-1, -2) @ q,
            p.transpose(-1, -2) @ grad_o,
        )

    @staticmethod
    def jvp(ctx, *tangents):
        dq, dk, dv = tangents
        q, k, v, o, lse = ctx.saved_tensors
        p = _probabilities(q, k, lse)
        # Unmasked: masked entries have zero probability, and masking would
        # give 0 * -inf.
        d_logits = _wide(dq @ k.transpose(-1, -2) + q @ dk.transpose(-1, -2))
        d_lse = (p * d_logits).sum(-1)
        d_p = (p * (d_logits - d_lse[..., None])).to(v.dtype)
        return d_p @ v + p.to(v.dtype) @ dv, d_lse


def _causal(logits: Tensor) -> Tensor:
    T = logits.shape[-1]
    keep = torch.ones(T, T, dtype=torch.bool, device=logits.device).tril()
    return logits.masked_fill(~keep, float("-inf"))


def _wide(x: Tensor) -> Tensor:
    """``x`` in at least single precision."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _probabilities(q: Tensor, k: Tensor, lse: Tensor) -> Tensor:
    return (_wide(_causal(q @ k.transpose(-1, -2))) - lse[..., None]).exp()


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
        o, _ = _CausalAttention.apply(q, k, v)
        if state.grad_probe is not None:
            return (o + state.grad_probe).transpose(1, 2), None
        layer = Layer(key[0], value[0])
        if state.estimate_later:
            layer.q = q[0]
        state.layers.append(layer)
        return o.transpose(1, 2), None

    saved = state.layers[state.layer]
    state.layer += 1
    if state.estimate_later:
        state.new_kv.append((key, value))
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


def _decoder_layers(model: PreTrainedModel | PeftModel) -> list[tuple[str, nn.Module]]:
    """The model's transformer blocks, named as in ``model.named_modules()``."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    kinds = set(getattr(base, "_no_split_modules", None) or [])
    layers: list[tuple[str, nn.Module]] = [
        (n, m) for n, m in model.named_modules() if type(m).__name__ in kinds
    ]
    if not layers:
        raise ValueError(
            f"Can't find {type(base).__name__}'s transformer blocks for "
            "score_cfg.input_window."
        )
    return layers


def _record_gradients(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    x: Tensor,
    losses: Callable[[Tensor, Tensor], Tensor],
    state: ZeroingPass,
) -> Tensor:
    """Run the first pass over the document, fill in each layer's
    ``grad_o``, and return the document's loss terms.

    The backward goes one block at a time from each block's saved input, so
    only one block's activations are held at once.
    """
    blocks = _decoder_layers(model)
    block_inputs = []

    def save_input(module, args, kwargs):
        block_inputs.append((args, kwargs))

    def loss_from_last_block(probe: Tensor) -> tuple[Tensor, Tensor]:
        def add_probe(module, args, output):
            if isinstance(output, tuple):
                return (output[0] + probe, *output[1:])
            return output + probe

        hook = blocks[-1][1].register_forward_hook(add_probe)
        try:
            inputs = dict(input_ids=x[None], use_cache=False, zeroing=state)
            logits = functional_call(model, params, (), inputs).logits[0]
        finally:
            hook.remove()
        terms = losses(logits, torch.arange(len(x), device=x.device))
        return terms.sum(), terms

    hooks = [
        block.register_forward_pre_hook(save_input, with_kwargs=True)
        for _, block in blocks
    ]
    try:
        width = model.config.get_text_config().hidden_size
        grad_h, terms = grad(loss_from_last_block, has_aux=True)(
            torch.zeros(1, len(x), width, device=x.device, dtype=model.dtype)
        )
    finally:
        for hook in hooks:
            hook.remove()

    if not len(blocks) == len(block_inputs) == len(state.layers):
        raise ValueError(
            f"score_cfg.input_window needs one attention call in each of the "
            f"{len(blocks)} transformer blocks, but {len(block_inputs)} blocks "
            f"ran {len(state.layers)} attention calls."
        )
    for (name, block), (args, kwargs), layer in reversed(
        list(zip(blocks, block_inputs, state.layers))
    ):
        own = {
            key[len(name) + 1 :]: value
            for key, value in params.items()
            if key.startswith(name + ".")
        }

        def block_loss(h: Tensor, probe: Tensor) -> Tensor:
            state.grad_probe = probe
            out = functional_call(block, own, (h, *args[1:]), kwargs)
            out = out[0] if isinstance(out, tuple) else out
            return (out * grad_h).sum()

        assert layer.q is not None
        try:
            grad_h, grad_o = grad(block_loss, argnums=(0, 1))(
                args[0], torch.zeros_like(layer.q)[None]
            )
        finally:
            state.grad_probe = None
        layer.grad_o = grad_o[0]
    return terms


def _per_head(x: Tensor, y: Tensor) -> Tensor:
    """Dot products of query heads ``x`` ``[H, T, D]`` with their key-value
    heads' window entries ``y`` ``[n, KV, m, D]``, ``[n, H, T, m]``."""
    x = x.unflatten(0, (y.shape[1], -1))
    return torch.einsum("kgsd,nkjd->nkgsj", x, y).flatten(1, 2)


class _LogCumSumExp(torch.autograd.Function):
    """``logcumsumexp`` over the last dimension. PyTorch's forward-mode rule
    scales every entry by the dimension's largest, so the derivative of a sum
    far below a later entry rounds to zero."""

    @staticmethod
    def forward(x):
        return x.logcumsumexp(-1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_forward(inputs[0])

    @staticmethod
    def jvp(ctx, *tangents):
        (dx,) = tangents
        (x,) = ctx.saved_tensors
        # Shifted so that logits around 1e5 don't round the sums.
        top = x.amax(-1, keepdim=True)
        x = x - torch.where(top.isfinite(), top, 0)
        out = x.logcumsumexp(-1)

        # The derivative is the tangents' average weighted by exp(x) so far,
        # summed in logarithms one sign at a time. An empty sum's is zero.
        def part(t: Tensor) -> Tensor:
            return ((x + t.log()).logcumsumexp(-1) - out).exp()

        rate = part(dx.clamp(min=0)) - part(-dx.clamp(max=0))
        return torch.where(out == float("-inf"), 0, rate)


def _log_outside(x: Tensor, first: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """Logarithms of the sums of ``exp(x)``, ``x`` ``[H, T, T]``, over its last
    dimension before each row's position ``first`` and from its ``end`` on,
    each ``[n, H, T]``.

    The positions before and after are summed separately rather than
    subtracted from the total, which cancels when the positions between hold
    almost all of it. Summing logarithms keeps sums that are tiny next to the
    positions between from rounding to zero.
    """
    none = x.new_full((*x.shape[:-1], 1), float("-inf"))
    before = torch.cat([none, _LogCumSumExp.apply(x)], dim=-1)
    after = torch.cat([_LogCumSumExp.apply(x.flip(-1)).flip(-1), none], dim=-1)
    return before[..., first].movedim(-1, 0), after[..., end].movedim(-1, 0)


def _later_changes(
    layers: list[Layer],
    new_kv: list[tuple[Tensor, Tensor]],
    first: Tensor,
    positions: Tensor,
    valid: Tensor,
) -> Tensor:
    """Each row's change in the loss from the positions after its window,
    ``[n]``, linear in each layer's change of attention output.

    A later position's attention output, dotted with the gradient, is the
    sum of the gradient's dot products with the values weighted by attention,
    over the total attention. Only the window's terms change, so the old and
    new outputs share the sums over the rest of the document.
    """
    T = layers[0].k.shape[1]
    end = (first + positions.shape[1]).clamp(max=T)
    later = torch.arange(T, device=first.device) > positions[:, -1:]
    # [n, 1, T, m]: a window position j that a later position s sees.
    pairs = (later[:, :, None] & valid[:, None, :])[:, None]
    total = first.new_zeros(len(first), dtype=torch.float32)
    for layer, (k, v) in zip(layers, new_kv):
        assert layer.q is not None and layer.grad_o is not None
        q, g = _wide(layer.q), _wide(layer.grad_o)
        groups = q.shape[0] // layer.k.shape[0]
        all_k = _wide(layer.k).repeat_interleave(groups, 0)
        all_v = _wide(layer.v).repeat_interleave(groups, 0)
        logits = _causal(q @ all_k.transpose(-1, -2))
        g_dot_v = g @ all_v.transpose(-1, -2)
        # The dot products' weighted sums go in logarithms one sign at a time.
        weighted = logits + g_dot_v.abs().log()
        weights = _log_outside(logits, first, end)
        positive = _log_outside(
            torch.where(g_dot_v > 0, weighted, float("-inf")), first, end
        )
        negative = _log_outside(
            torch.where(g_dot_v < 0, weighted, float("-inf")), first, end
        )

        def output_dot(keys: Tensor, values: Tensor) -> Tensor:
            window = _per_head(q, _wide(keys)).masked_fill(~pairs, float("-inf"))
            top = torch.stack([*weights, window.amax(-1)]).amax(0)

            def total(parts: tuple[Tensor, Tensor]) -> Tensor:
                return (parts[0] - top).exp() + (parts[1] - top).exp()

            p = (window - top[..., None]).exp()
            dot = total(positive) - total(negative)
            dot = dot + (p * _per_head(g, _wide(values))).sum(-1)
            return dot / (total(weights) + p.sum(-1))

        old_k = layer.k[:, positions].transpose(0, 1)
        old_v = layer.v[:, positions].transpose(0, 1)
        change = output_dot(k, v) - output_dot(old_k, old_v)
        change = torch.where(later[:, None], change, 0)
        total = total + change.sum(dim=(1, 2))
    return total


def zeroing_changes(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    x: Tensor,
    y: Tensor,
    weights: Tensor,
    cfg: IndexConfig,
    window: int | None = None,
) -> tuple[Tensor, Tensor]:
    """The change in one document's loss when each of its first ``T - 1``
    tokens' embeddings is zeroed, ``[T - 1]``, and the loss itself.

    ``x`` and ``y`` are the document's tokens and labels, ``[T]``, and
    ``weights`` its loss terms' weights, ``[T - 1]``. With ``window``, each
    token recomputes only that many positions, and the later ones' changes
    are estimated.
    """
    T = len(x)
    window = min(window or T, T)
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

    estimate = window < T
    state = ZeroingPass(estimate_later=estimate)
    if estimate:
        base = _record_gradients(model, params, x, losses, state)
    else:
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
        m = min(window, T - start)
        stop = min(start + max(1, cfg.token_batch_size // m), T - 1)
        first = torch.arange(start, stop, device=x.device)
        positions = first[:, None] + torch.arange(m, device=x.device)
        # Positions past the document trail each row, so causal attention
        # keeps them from the real ones, and their labels are -100.
        valid = positions < T
        positions = positions.clamp(max=T - 1)

        def zero_first(module, args, output):
            keep = torch.ones(positions.shape, device=output.device)
            keep[:, 0] = 0
            return output * keep.unsqueeze(-1).to(output.dtype)

        chunk = ZeroingPass(
            state.layers, estimate_later=estimate, first=first, prefix=stop - 1
        )
        inputs = dict(
            input_ids=x[positions],
            position_ids=positions,
            use_cache=False,
            zeroing=chunk,
        )
        hook = model.get_input_embeddings().register_forward_hook(zero_first)
        try:
            logits = functional_call(model, params, (), inputs).logits
        finally:
            hook.remove()
        change = (losses(logits, positions) - base[positions]).sum(dim=1)
        if estimate:
            change = change + _later_changes(
                state.layers, chunk.new_kv, first, positions, valid
            )
        changes.append(change)
        start = stop
    return torch.cat(changes), base.sum()


def input_token_influence(
    model: PreTrainedModel | PeftModel,
    x: Tensor,
    y: Tensor,
    directions: list[tuple[Tensor, str, str | None, bool]],
    cfg: IndexConfig,
    advantage: list[float] | None = None,
    window: int | None = None,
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
    with torch.no_grad(), NormTangentDtype():
        for q, (moved, direction) in enumerate(query_moves(model, directions)):
            for i, T in enumerate(lengths.tolist()):
                if T < 2:
                    continue
                result = jvp(
                    lambda p: zeroing_changes(
                        model, p, x[i, :T], y[i, :T], weights[i, : T - 1], cfg, window
                    ),
                    (moved,),
                    (direction,),
                )
                # Each side is the loss changes and the document's loss.
                scores[i, : T - 1, q] = -result[1][0]
                doc_losses[i] = result[0][1]
    return scores, doc_losses
