"""Run an MoE layer's experts as batched matrix products.

Calling one module per expert projection costs a pair of hooks and several small
GPU kernels for each, over a thousand times a layer in models with 512 experts.
Collectors that only need sums over the rows an expert sees, such as K-FAC's
covariances or a document's gradient, get those rows here from many experts at
once instead.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, Iterator, Protocol

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.func import functional_call
from torch.torch_version import TorchVersion

from bergson.utils.utils import start_gradient

# Set by a collector on the module that routes an MoE layer's tokens, to have its
# experts run by run_experts.
EXPERT_SUMS_ATTR = "_bergson_expert_sums"

# Set on the module that routes an MoE layer's tokens to the dtype its experts are
# multiplied in, when their weights may be stored in a narrower one.
EXPERT_DTYPE_ATTR = "_bergson_expert_dtype"

MAX_ELEMENTS = 1 << 27
"""Largest tensor to form for a group of experts, unless one expert's is larger."""


def group_by_size(
    sizes: list[int], max_items: int, max_rows: int
) -> list[tuple[list[int], int]]:
    """Group the indices of similar nonzero ``sizes``, to pad each group to its
    largest. Returns each group with its largest size. A group has at most
    ``max_items`` indices and, past its first, ``max_rows`` padded rows."""
    groups: list[tuple[list[int], int]] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        size = sizes[i]
        if size == 0:
            break
        if groups:
            items, width = groups[-1]
            if (
                len(items) < max_items
                and (len(items) + 1) * width <= max_rows
                and size >= min(0.75 * width, width - 32)
            ):
                items.append(i)
                continue
        groups.append(([i], size))
    return groups


def can_group(weights: Tensor) -> bool:
    """Whether ``torch._grouped_mm`` multiplies by ``weights``."""
    if not hasattr(torch, "_grouped_mm") or weights.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return False
    # Before 2.9 it needs a newer GPU and has no CPU kernel
    if torch.__version__ < TorchVersion("2.9"):
        return False
    return weights.is_cpu or (
        weights.is_cuda and torch.cuda.get_device_capability(weights.device) >= (8, 0)
    )


@dataclass
class ExpertLayer:
    """The experts of one MoE layer, each computing
    ``down(activation(up(x)))``."""

    router: nn.Module
    """The module whose forward or ``moe`` method runs the experts."""

    names: dict[str, list[str]]
    """The module names of every expert's "up" and "down" projections."""

    projections: dict[str, list[Any]]
    """Those projections, as modules with a ``weight`` and ``bias``."""

    activation: Callable[[Tensor], Tensor]

    transposed: bool
    """Whether the weights are [in, out]."""

    dtype: torch.dtype
    """The dtype the weights are multiplied in."""

    def parameters(self) -> list[nn.Parameter]:
        """The parameters that hold the experts' weights and biases."""
        experts = getattr(self.router, "experts", None)
        module = experts if isinstance(experts, nn.ModuleList) else self.router
        return list(module.parameters())

    def features(self, which: str) -> tuple[int, int]:
        """The input and output widths of the "up" or "down" projections."""
        weight = self.projections[which][0].weight
        rows, cols = weight.shape
        return (rows, cols) if self.transposed else (cols, rows)

    def largest_width(self) -> int:
        return max(*self.features("up"), *self.features("down"))

    def group(self, sizes: list[int]) -> list[tuple[list[int], int]]:
        """Group the experts by the number of tokens routed to them."""
        width = self.largest_width()
        return group_by_size(
            sizes, max(1, MAX_ELEMENTS // width**2), MAX_ELEMENTS // width
        )

    def weights(self, which: str, experts: list[int]) -> Tensor:
        """The projections' weights in ``dtype``, [experts, in, out]."""
        stacked = torch.stack([self.projections[which][e].weight for e in experts])
        stacked = stacked.to(self.dtype)
        return stacked if self.transposed else stacked.mT

    def fused_weights(self, which: str) -> Tensor | None:
        """Every expert's weights [experts, in, out], if one parameter holds them
        and ``torch._grouped_mm`` can multiply by it."""
        projection = self.projections[which][0]
        if not hasattr(projection, "fused_weight"):
            return None
        weights = projection.fused_weight
        if not can_group(weights):
            return None
        return weights if self.transposed else weights.mT

    def biases(self, which: str, experts: list[int]) -> Tensor | None:
        """The projections' biases, [experts, out]."""
        biases = [self.projections[which][e].bias for e in experts]
        return None if biases[0] is None else torch.stack(biases)


def computes_down_activation_up(expert: nn.Module) -> bool:
    """Whether ``expert`` returns ``down_proj(act_fn(up_proj(x)))``, checked on
    small random weights."""
    linears = {n: m for n, m in expert.named_modules() if isinstance(m, nn.Linear)}
    if (
        linears.keys() != {"up_proj", "down_proj"}
        # Quantized layers subclass nn.Linear and store other weights.
        or any(type(m) is not nn.Linear for m in linears.values())
        or not callable(getattr(expert, "act_fn", None))
    ):
        return False

    generator = torch.Generator().manual_seed(0)
    x, up, down = (
        torch.randn(shape, generator=generator) for shape in ((5, 2), (3, 2), (2, 3))
    )
    probe = {"up_proj.weight": up, "down_proj.weight": down}
    up_bias, down_bias = torch.zeros(3), torch.zeros(2)
    if linears["up_proj"].bias is not None:
        up_bias = probe["up_proj.bias"] = torch.randn(3, generator=generator)
    if linears["down_proj"].bias is not None:
        down_bias = probe["down_proj.bias"] = torch.randn(2, generator=generator)
    with torch.no_grad():
        act_fn: Any = expert.act_fn
        expected = act_fn(x @ up.mT + up_bias) @ down.mT + down_bias
        try:
            actual = functional_call(expert, probe, (x,))
        except (RuntimeError, TypeError):
            return False
    return (
        isinstance(actual, Tensor)
        and actual.shape == expected.shape
        and torch.allclose(actual, expected)
    )


def same_layout(experts: nn.ModuleList) -> bool:
    """Whether every expert has the class and parameter shapes of the first."""

    def layout(expert: nn.Module):
        shapes = {n: p.shape for n, p in expert.named_parameters()}
        return type(expert), type(getattr(expert, "act_fn", None)), shapes

    return all(layout(expert) == layout(experts[0]) for expert in experts)


class ExpertSums(Protocol):
    """Takes an MoE layer's rows from :func:`run_experts`."""

    layer: ExpertLayer
    has_targets: bool
    """Whether any of the layer's modules has rows to sum."""

    def collected(self) -> Tensor | None:
        """Mask [N*S] of the tokens to sum, or None for all of them."""
        ...

    def begin(
        self, documents: Tensor, tokens: Tensor, experts: Tensor, summed: Tensor | None
    ) -> Any:
        """Count the (token, expert) pairs, given each one's document, its index
        into the batch's N*S tokens, its expert and whether to sum it, or None to
        sum them all. If ``add`` communicates, the counts' ``group_sizes`` must be
        the same on every rank."""
        ...

    def add(
        self, which: str, experts: list[int], a: Tensor, g: Tensor, counts: Any
    ) -> None:
        """Sum the rows of the "up" or "down" projections of ``experts``:
        activations ``a`` [experts, width, in] and gradients ``g`` [experts,
        width, out]. The rows to sum come first for each expert, ordered by
        document."""
        ...


@dataclass
class Routing:
    """The (token, expert) pairs of a batch, sorted by expert, with the pairs to
    sum first for each expert, then by token."""

    token: Tensor
    starts: Tensor
    """Each expert's first pair."""
    counts: Tensor
    """Each expert's number of pairs."""

    @cached_property
    def sizes(self) -> list[int]:
        """``counts`` on the CPU, which waits for the GPU."""
        return self.counts.tolist()

    def rows(self, experts: list[int]) -> tuple[Tensor, Tensor]:
        """Each expert's pairs, [experts, width] padded with zeros, and which
        entries are real."""
        device = self.token.device
        width = max(self.sizes[e] for e in experts)
        sizes = torch.tensor([self.sizes[e] for e in experts], device=device)
        column = torch.arange(width, device=device)
        real = column < sizes.unsqueeze(1)
        starts = self.starts[torch.tensor(experts, device=device)]
        return torch.where(real, starts.unsqueeze(1) + column, 0), real


class PaddedExperts:
    """Experts with similar numbers of rows, multiplied as [experts, width, D]
    tensors padded with zeros."""

    def __init__(self, layer: ExpertLayer, routing: Routing, experts: list[int]):
        self.layer, self.experts = layer, experts
        self.pair, real = routing.rows(experts)
        self.padding = ~real.unsqueeze(-1)
        self.weights: dict[str, Tensor] = {}

    def zero_padding(self, x: Tensor) -> Tensor:
        return x.masked_fill_(self.padding, 0)

    def multiply(self, which: str, x: Tensor, transpose: bool = False) -> Tensor:
        """Each expert's rows of ``x`` times its "up" or "down" weights."""
        if which not in self.weights:
            self.weights[which] = self.layer.weights(which, self.experts)
        weights = self.weights[which]
        out = torch.bmm(x.to(weights.dtype), weights.mT if transpose else weights)
        return out.to(x.dtype)

    def project(self, which: str, x: Tensor) -> Tensor:
        out = self.multiply(which, x)
        biases = self.layer.biases(which, self.experts)
        return out if biases is None else out + biases.unsqueeze(1)


class GroupedExperts:
    """Consecutive experts whose weights are in one parameter, multiplied without
    copying the weights or padding the rows, as [rows, D] tensors."""

    def __init__(self, layer: ExpertLayer, routing: Routing, experts: range):
        self.layer, self.routing, self.experts = layer, routing, experts
        start, stop = 0, len(routing.token)
        if len(experts) < len(routing.starts):
            start = sum(routing.sizes[: experts.start])
            stop = start + sum(routing.sizes[e] for e in experts)
        self.pair = torch.arange(start, stop, device=routing.token.device)
        ends = (routing.starts + routing.counts)[experts.start : experts.stop]
        self.offsets = (ends - start).int()

    def zero_padding(self, x: Tensor) -> Tensor:
        return x

    def multiply(self, which: str, x: Tensor, transpose: bool = False) -> Tensor:
        """Each expert's rows of ``x`` times its "up" or "down" weights."""
        weights = self.layer.fused_weights(which)
        assert weights is not None
        # Cast only this group, as ExpertLayer.weights does for padded experts.
        weights = weights[self.experts.start : self.experts.stop].to(self.layer.dtype)
        if transpose:
            weights = weights.mT
        if not len(x):
            return x.new_zeros(0, weights.shape[2])
        out = torch._grouped_mm(x.to(weights.dtype), weights, offs=self.offsets)
        return out.to(x.dtype)

    def project(self, which: str, x: Tensor) -> Tensor:
        out = self.multiply(which, x)
        biases = self.layer.biases(which, list(self.experts))
        if biases is None:
            return out
        counts = self.routing.counts[self.experts.start : self.experts.stop]
        return out + biases.repeat_interleave(counts, dim=0, output_size=len(out))


def expert_batches(
    layer: ExpertLayer, routing: Routing, sizes: list[int] | None = None
) -> Iterator[PaddedExperts | GroupedExperts]:
    """Split a layer's experts into batches of at most ``MAX_ELEMENTS`` elements per
    tensor, or one expert. With ``sizes``, at least each expert's number of rows, they
    are padded and grouped by those."""
    fused = all(layer.fused_weights(which) is not None for which in ("up", "down"))
    if sizes is not None or not fused:
        for experts, _ in layer.group(sizes or routing.sizes):
            yield PaddedExperts(layer, routing, experts)
        return

    num_experts, width = len(layer.projections["up"]), layer.largest_width()
    if len(routing.token) * width <= MAX_ELEMENTS:
        yield GroupedExperts(layer, routing, range(num_experts))
        return
    start, rows = 0, 0
    for expert, size in enumerate(routing.sizes):
        if rows and (rows + size) * width > MAX_ELEMENTS:
            yield GroupedExperts(layer, routing, range(start, expert))
            start, rows = expert, 0
        rows += size
    yield GroupedExperts(layer, routing, range(start, num_experts))


class ExpertsFunction(torch.autograd.Function):
    """Sum the experts' outputs, weighted, over each token's experts.

    The backward pass repeats a group's forward pass rather than keep its
    activations, and hands the group's rows to ``sums``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden_states: Tensor,
        weights: Tensor,
        sums: ExpertSums,
        routing: Routing,
        counts: Any,
    ) -> Tensor:
        ctx.save_for_backward(hidden_states, weights)
        ctx.sums, ctx.routing, ctx.counts = sums, routing, counts
        layer = sums.layer
        out = hidden_states.new_zeros(hidden_states.shape[0], layer.features("down")[1])
        for batch in expert_batches(layer, routing):
            token = routing.token[batch.pair]
            h = layer.activation(batch.project("up", hidden_states[token]))
            h = batch.project("down", h)
            h = batch.zero_padding(
                (h * weights[batch.pair].unsqueeze(-1)).to(out.dtype)
            )
            out.index_add_(0, token.flatten(), h.view(-1, h.shape[-1]))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):  # type: ignore[override]
        hidden_states, weights = ctx.saved_tensors
        sums, routing = ctx.sums, ctx.routing
        layer = sums.layer
        grad_hidden = torch.zeros_like(hidden_states)
        grad_weights = torch.zeros_like(weights)

        # ``sums`` takes padded rows. Ranks that exchange rows take the same groups,
        # even those they have no rows for.
        sizes = ctx.counts.group_sizes() if sums.has_targets else None
        for batch in expert_batches(layer, routing, sizes):
            pair, token = batch.pair, routing.token[batch.pair]
            x = batch.zero_padding(hidden_states[token])
            h = batch.project("up", x).requires_grad_()
            with torch.enable_grad():
                activated = layer.activation(h)
            y = batch.project("down", activated.detach())

            # Gradient of (y * weight).to(grad.dtype)
            weight = weights[pair].unsqueeze(-1)
            g = batch.zero_padding(grad[token])
            g = g.to(torch.promote_types(y.dtype, weight.dtype))
            grad_weights.index_add_(
                0, pair.flatten(), (g * y).sum(-1).flatten().to(weights.dtype)
            )
            g_down = (g * weight).to(y.dtype)
            del y, g

            g_act = batch.multiply("down", g_down, transpose=True)
            (g_up,) = torch.autograd.grad(activated, h, g_act)
            g_x = batch.multiply("up", g_up, transpose=True)
            grad_hidden.index_add_(0, token.flatten(), g_x.view(-1, g_x.shape[-1]))
            del g_act, g_x, h

            if isinstance(batch, PaddedExperts) and sums.has_targets:
                batch.weights.clear()
                sums.add("up", batch.experts, x, g_up, ctx.counts)
                sums.add("down", batch.experts, activated.detach(), g_down, ctx.counts)
        return grad_hidden, grad_weights, None, None, None


def run_experts(
    sums: ExpertSums,
    hidden_states: Tensor,
    expert: Tensor,
    token: Tensor,
    weights: Tensor,
    num_examples: int,
) -> Tensor:
    """Run every expert on the tokens of ``hidden_states`` [N*S, hidden] routed to
    it, giving ``sums`` its rows in the backward pass. ``expert``, ``token`` and
    ``weights`` describe each (token, expert) pair, sorted by expert then token."""
    # The backward pass gives ``sums`` its rows, so it has to reach this layer
    if sums.has_targets:
        hidden_states = start_gradient(hidden_states)
    seq_len = hidden_states.shape[0] // num_examples
    collected = sums.collected()
    summed = None if collected is None else collected.to(token.device)[token]
    counts = sums.begin(token // seq_len, token, expert, summed)
    if summed is not None:
        order = (expert * 2 + ~summed).argsort(stable=True)
        token, weights = token[order], weights[order]
    with torch.no_grad():
        sizes = torch.bincount(expert, minlength=len(sums.layer.projections["up"]))
        routing = Routing(token, sizes.cumsum(0) - sizes, sizes)
    out = ExpertsFunction.apply(hidden_states, weights, sums, routing, counts)
    assert isinstance(out, Tensor)
    return out
