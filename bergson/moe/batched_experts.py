"""Run an MoE layer's experts as batched matrix products.

Calling one module per expert projection costs a pair of hooks and several small
GPU kernels for each, over a thousand times a layer in models with 512 experts.
Collectors that only need sums over the rows an expert sees, such as K-FAC's
covariances, get those rows here from many experts at once instead.
"""

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.func import functional_call

from bergson.utils.utils import start_gradient

# Set by a collector on the module that routes an MoE layer's tokens, to have its
# experts run by run_experts.
EXPERT_SUMS_ATTR = "_bergson_expert_sums"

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
        """The projections' weights, [experts, in, out]."""
        stacked = torch.stack([self.projections[which][e].weight for e in experts])
        return stacked if self.transposed else stacked.mT

    def project(
        self, which: str, experts: list[int], x: Tensor, weights: Tensor
    ) -> Tensor:
        """Each expert's projection of its rows of ``x`` [experts, width, in]."""
        out = torch.bmm(x.to(weights.dtype), weights).to(x.dtype)
        biases = [self.projections[which][e].bias for e in experts]
        return out if biases[0] is None else out + torch.stack(biases).unsqueeze(1)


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
    saved_outputs: list[Tensor]
    """The experts' outputs from passes that will be run again."""

    def will_rerun(self) -> bool:
        """Whether this is the first of a checkpointed layer's two passes."""
        ...

    def collected(self) -> Tensor | None:
        """Mask [N*S] of the tokens to sum, or None for all of them."""
        ...

    def begin(self, documents: Tensor, experts: Tensor, summed: Tensor | None) -> Any:
        """Count the (token, expert) pairs, given each one's document and expert
        and whether to sum it, or None to sum them all. If the layer has targets,
        the counts' ``group_sizes`` are the same on every rank."""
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
    sizes: list[int]
    """Each expert's number of pairs."""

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
        saved: list[Tensor],
    ) -> Tensor:
        ctx.save_for_backward(hidden_states, weights)
        ctx.sums, ctx.routing, ctx.counts = sums, routing, counts
        if saved:
            return saved.pop()
        layer = sums.layer
        out = hidden_states.new_zeros(hidden_states.shape[0], layer.features("down")[1])
        for experts, _ in layer.group(routing.sizes):
            pair, real = routing.rows(experts)
            token = routing.token[pair]
            h = layer.project(
                "up", experts, hidden_states[token], layer.weights("up", experts)
            )
            h = layer.activation(h)
            h = layer.project("down", experts, h, layer.weights("down", experts))
            h = (h * weights[pair].unsqueeze(-1)).to(out.dtype)
            h.masked_fill_(~real.unsqueeze(-1), 0)
            out.index_add_(0, token.flatten(), h.flatten(0, 1))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):  # type: ignore[override]
        hidden_states, weights = ctx.saved_tensors
        sums, routing = ctx.sums, ctx.routing
        layer = sums.layer
        grad_hidden = torch.zeros_like(hidden_states)
        grad_weights = torch.zeros_like(weights)

        # Every rank takes the same groups, even those it has no rows for.
        for experts, _ in layer.group(ctx.counts.group_sizes()):
            pair, real = routing.rows(experts)
            token = routing.token[pair]
            padding = ~real.unsqueeze(-1)
            up, down = layer.weights("up", experts), layer.weights("down", experts)

            x = hidden_states[token].masked_fill_(padding, 0)
            h = layer.project("up", experts, x, up).requires_grad_()
            with torch.enable_grad():
                activated = layer.activation(h)
            y = layer.project("down", experts, activated.detach(), down)

            # Gradient of (y * weight).to(grad.dtype)
            weight = weights[pair].unsqueeze(-1)
            g = grad[token].masked_fill_(padding, 0)
            g = g.to(torch.promote_types(y.dtype, weight.dtype))
            grad_weights.index_add_(
                0, pair.flatten(), (g * y).sum(-1).flatten().to(weights.dtype)
            )
            g_down = (g * weight).to(y.dtype)
            del y, g

            g_act = torch.bmm(g_down.to(down.dtype), down.mT).to(activated.dtype)
            (g_up,) = torch.autograd.grad(activated, h, g_act)
            g_x = torch.bmm(g_up.to(up.dtype), up.mT).to(x.dtype)
            grad_hidden.index_add_(0, token.flatten(), g_x.flatten(0, 1))
            del up, down, g_act, g_x, h

            sums.add("up", experts, x, g_up, ctx.counts)
            sums.add("down", experts, activated.detach(), g_down, ctx.counts)
        return grad_hidden, grad_weights, None, None, None, None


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
    ``weights`` describe each (token, expert) pair, sorted by expert then token.

    A checkpointed layer's experts run in its first pass only. Its second pass takes
    their output from the first, and only prepares the backward pass, which runs
    them again itself."""
    # The backward pass gives ``sums`` its rows, so it has to reach this layer
    if sums.has_targets:
        hidden_states = start_gradient(hidden_states)
    seq_len = hidden_states.shape[0] // num_examples
    collected = sums.collected()
    summed = None if collected is None else collected[token]
    # Counting communicates, and only the backward pass reads the counts
    counts = None
    if torch.is_grad_enabled():
        counts = sums.begin(token // seq_len, expert, summed)
    if summed is not None:
        order = (expert * 2 + ~summed).argsort(stable=True)
        token, weights = token[order], weights[order]
    with torch.no_grad():
        sizes = torch.bincount(expert, minlength=len(sums.layer.projections["up"]))
        routing = Routing(token, sizes.cumsum(0) - sizes, sizes.tolist())
    # A layer that runs several times reruns its last pass first
    saved = []
    if torch.is_grad_enabled() and sums.saved_outputs:
        saved = [sums.saved_outputs.pop()]
    out = ExpertsFunction.apply(hidden_states, weights, sums, routing, counts, saved)
    assert isinstance(out, Tensor)
    if sums.will_rerun():
        # The rest of the layer could change its input in place
        sums.saved_outputs.append(out.clone())
    return out
