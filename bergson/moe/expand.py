"""Expose an MoE layer's experts as one module per expert projection.

``transformers`` 5.x stores every expert of a layer in one 3D ``nn.Parameter``,
which gradient collection skips. :func:`expand_moe` attaches an
:class:`ExpertLinear` per expert projection and runs the experts in a loop.

Other models, such as Nemotron-H, keep each expert as its own module in an
``nn.ModuleList`` but call it on the flattened tokens routed to it, which
carry no batch or sequence dimension. :func:`expand_moe` runs those experts on
one row of routed tokens per example instead.
"""

import types
from fnmatch import fnmatchcase
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor

from bergson.moe.batched_experts import (
    EXPERT_DTYPE_ATTR,
    EXPERT_SUMS_ATTR,
    ExpertLayer,
    ExpertSums,
    computes_down_activation_up,
    run_experts,
    same_layout,
)

# The experts module only sees hidden states flattened to [N*S, hidden], so a
# pre-hook on its parent records the batch size here for the forward to read.
NUM_EXAMPLES_ATTR = "_bergson_num_examples"

# Marks a linear module that expand_moe feeds one row of routed tokens per
# example, so its rows are not sequence positions.
ROUTED_ATTR = "_bergson_routed"


class ExpertLinear(nn.Module):
    """Present one expert's slice of a fused MoE parameter as a linear layer.

    ``weight`` and ``bias`` are unregistered views in the parent's orientation,
    so ``state_dict`` is unchanged.
    """

    def __init__(self, experts: nn.Module, weight_name: str, expert_idx: int):
        super().__init__()

        # Via __dict__: registering the parent as a child would make
        # named_modules() recurse into it.
        self.__dict__["_experts"] = experts
        self.weight_name = weight_name
        self.expert_idx = expert_idx
        self.transposed = bool(experts.is_transposed)  # type: ignore[attr-defined]

        rows, cols = self.weight.shape
        self.in_features, self.out_features = (
            (rows, cols) if self.transposed else (cols, rows)
        )

    @property
    def fused_weight(self) -> Tensor:
        """The parameter holding every expert's weights."""
        return getattr(self._experts, self.weight_name)

    @property
    def weight(self) -> Tensor:
        return self.fused_weight[self.expert_idx]

    @property
    def bias(self) -> Tensor | None:
        bias = getattr(self._experts, f"{self.weight_name}_bias", None)
        return None if bias is None else bias[self.expert_idx]

    def forward(self, x: Tensor) -> Tensor:
        # transformers dequantizes gpt-oss's expert weights to bf16 whatever
        # dtype the rest of the model is loaded in.
        weight = self.weight if self.transposed else self.weight.mT
        out = (x.to(weight.dtype) @ weight).to(x.dtype)
        bias = self.bias
        return out if bias is None else out + bias


def is_routed(module: nn.Module) -> bool:
    """Whether ``module`` is an expert projection that only sees the tokens
    routed to its expert."""
    return isinstance(module, ExpertLinear) or getattr(module, ROUTED_ATTR, False)


def projection_names(experts: nn.Module) -> tuple[str, str]:
    """Name the fused parameters holding each expert's projections.

    A fused gate shows up in the name of the up projection, which
    ``transformers`` reports as ``has_gate`` from 5.3 on.
    """
    up = "gate_up_proj" if hasattr(experts, "gate_up_proj") else "up_proj"
    return (up, "down_proj")


def routed_pairs(
    top_k_index: Tensor, top_k_weights: Tensor, num_tokens: int, num_experts: int
) -> tuple[Tensor, Tensor, Tensor]:
    """The expert, token and weight of every (token, expert) pair, sorted by expert
    then token.

    Expert-parallel layouts route padding past the last expert, which is dropped
    here, and a token that names an expert twice gets the sum of its weights."""
    top_k_index = top_k_index.reshape(num_tokens, -1)
    top_k_weights = top_k_weights.reshape(num_tokens, -1)
    token = torch.arange(num_tokens, device=top_k_index.device)
    token = token.unsqueeze(1).expand_as(top_k_index)
    valid = (top_k_index >= 0) & (top_k_index < num_experts)
    key = top_k_index[valid] * num_tokens + token[valid]
    key, order = key.sort(stable=True)
    key, pair = torch.unique_consecutive(key, return_inverse=True)
    weights = top_k_weights.new_zeros(key.shape[0])
    weights = weights.index_add(0, pair, top_k_weights[valid][order])
    return key // num_tokens, key % num_tokens, weights


def route_experts(
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    num_examples: int,
    num_experts: int,
    run_expert: Callable[[int, Tensor, Tensor], Tensor],
    sums: ExpertSums | None = None,
) -> Tensor:
    """Run each expert over the tokens routed to it and sum the weighted outputs.

    ``hidden_states`` is [N*S, hidden]. ``run_expert(expert_idx, a, positions)``
    gets one row of routed tokens per example, ``a`` [N, width, hidden] padded to
    the widest example, with ``positions`` [N, width] holding each row's source
    sequence position and -1 for padding, and returns the expert's output
    [N, width, out].

    An expert with no tokens still runs, or its backward hook never fires and
    the index comes up a module short.

    With ``sums``, the experts run in batches that give it their rows instead of
    calling ``run_expert``.
    """
    assert hidden_states.ndim == 2, f"Expected [N*S, hidden], got {hidden_states.shape}"
    num_tokens, hidden_dim = hidden_states.shape
    assert (
        num_tokens % num_examples == 0
    ), f"{num_tokens} tokens do not divide into {num_examples} examples"
    seq_len = num_tokens // num_examples

    expert, token, weights = routed_pairs(
        top_k_index, top_k_weights, num_tokens, num_experts
    )
    if sums is not None:
        return run_experts(sums, hidden_states, expert, token, weights, num_examples)
    example, pos = token // seq_len, token % seq_len

    # Each pair's column in its expert's [N, width] grid: its rank among the
    # pairs of the same expert and example.
    group = expert * num_examples + example
    group_sizes = torch.bincount(group, minlength=num_experts * num_examples)
    group_starts = group_sizes.cumsum(0) - group_sizes
    col = torch.arange(len(token), device=token.device) - group_starts[group]
    group_sizes = group_sizes.view(num_experts, num_examples)
    counts = group_sizes.sum(1).tolist()
    widths = group_sizes.max(1).values.clamp(min=1).tolist()

    outputs = []
    start = 0
    for expert_idx in range(num_experts):
        rows = slice(start, start + counts[expert_idx])
        start = rows.stop
        if num_examples == 1 and counts[expert_idx]:
            # One example's routed tokens are already a dense [1, width] grid.
            positions = pos[rows].unsqueeze(0)
            h = run_expert(
                expert_idx, hidden_states[token[rows]].unsqueeze(0), positions
            )
            outputs.append(h[0])
            continue

        # One row per example, padded to the widest.
        width = widths[expert_idx]
        positions = pos.new_full((num_examples, width), -1)
        positions[example[rows], col[rows]] = pos[rows]
        a = hidden_states.new_zeros(num_examples, width, hidden_dim)
        a[example[rows], col[rows]] = hidden_states[token[rows]]
        outputs.append(run_expert(expert_idx, a, positions)[example[rows], col[rows]])

    routed = (torch.cat(outputs) * weights.unsqueeze(-1)).to(hidden_states.dtype)
    return routed.new_zeros(num_tokens, routed.shape[-1]).index_add(0, token, routed)


def moe_forward(
    self: nn.Module,
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
) -> Tensor:
    """Run each fused expert over the tokens routed to it, one ExpertLinear at
    a time. Returns the shape it was given, [N*S, hidden] or [N, S, hidden]."""
    up_name, down_name = projection_names(self)
    gated = up_name == "gate_up_proj"

    def run_expert(expert_idx: int, a: Tensor, positions: Tensor) -> Tensor:
        expert = getattr(self, f"expert_{expert_idx}")
        for projection in expert.children():
            projection._positions = positions

        h = getattr(expert, up_name)(a)
        h = self._apply_gate(h) if gated else self.act_fn(h)  # type: ignore[attr-defined]
        return getattr(expert, down_name)(h)

    out = route_experts(
        hidden_states.reshape(-1, hidden_states.shape[-1]),
        top_k_index,
        top_k_weights,
        getattr(self, NUM_EXAMPLES_ATTR),
        self.num_experts,  # type: ignore[arg-type]
        run_expert,
        getattr(self, EXPERT_SUMS_ATTR, None),
    )
    return out.view(*hidden_states.shape[:-1], out.shape[-1])


def module_list_moe_forward(
    self: nn.Module,
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
) -> Tensor:
    """Run each expert of ``self.experts``, an ``nn.ModuleList``, over the tokens
    routed to it. Replaces the layer's ``moe`` method, and returns the shape it
    was given, [N*S, hidden] or [N, S, hidden]."""
    experts = self.experts
    assert isinstance(experts, nn.ModuleList)

    def run_expert(expert_idx: int, a: Tensor, positions: Tensor) -> Tensor:
        expert = experts[expert_idx]
        for module in expert.modules():
            if isinstance(module, nn.Linear):
                module._positions = positions
        return expert(a)

    out = route_experts(
        hidden_states.reshape(-1, hidden_states.shape[-1]),
        top_k_index,
        top_k_weights,
        getattr(self, NUM_EXAMPLES_ATTR),
        len(experts),
        run_expert,
        getattr(self, EXPERT_SUMS_ATTR, None),
    )
    return out.view(*hidden_states.shape[:-1], out.shape[-1])


def _record_num_examples(experts: nn.Module):
    """Build a pre-hook recording its module's batch size on ``experts``."""

    def hook(module: nn.Module, args: tuple):
        assert (
            args and args[0].ndim == 3
        ), f"Expected [N, S, hidden] into {type(module).__name__}"
        setattr(experts, NUM_EXAMPLES_ATTR, args[0].shape[0])

    return hook


def _unflatten(layer: nn.Module):
    """Build a pre-hook giving a linear module its input as [N, S, hidden] when
    ``layer`` flattened it to [N*S, hidden]."""

    def hook(module: nn.Module, args: tuple):
        if args and args[0].ndim == 2:
            num_examples = getattr(layer, NUM_EXAMPLES_ATTR)
            return (args[0].view(num_examples, -1, args[0].shape[-1]), *args[1:])

    return hook


def _expand_module_list(model: nn.Module, name: str, experts: nn.ModuleList):
    """Give each linear module of ``experts`` the tokens routed to its expert as
    [N, width, hidden] rows. Returns the names of those linear modules.

    For layers that keep their experts in an ``nn.ModuleList`` and run them from
    a ``moe(hidden_states, topk_indices, topk_weights)`` method, as Nemotron-H
    and the original DeepSeek-V3 code do. Such a layer flattens the hidden states
    to [N*S, hidden] before its own linear projections and its experts, so its
    linear children are given [N, S, hidden] instead.
    """
    layer = model.get_submodule(name.rpartition(".")[0])
    if not callable(getattr(layer, "moe", None)):
        raise ValueError(
            f"moe_experts matched '{name}', an nn.ModuleList whose parent "
            f"({type(layer).__name__}) has no moe() method to run its experts."
        )

    names = []
    for module_name, module in experts.named_modules():
        if isinstance(module, nn.Linear):
            setattr(module, ROUTED_ATTR, True)
            names.append(f"{name}.{module_name}")
    if hasattr(layer, NUM_EXAMPLES_ATTR):
        return names

    setattr(layer, NUM_EXAMPLES_ATTR, 1)
    setattr(layer, "moe", types.MethodType(module_list_moe_forward, layer))
    layer.register_forward_pre_hook(_record_num_examples(layer))
    for child in layer.children():
        if isinstance(child, nn.Linear):
            child.register_forward_pre_hook(_unflatten(layer))
    return names


def _check_fused(name: str, experts: nn.Module) -> None:
    """Fail on a pattern that matched something other than a fused MoE layer."""
    down = getattr(experts, "down_proj", None)
    up = getattr(experts, projection_names(experts)[0], None)
    attrs = ("num_experts", "is_transposed")
    if (
        not isinstance(down, nn.Parameter)
        or not isinstance(up, nn.Parameter)
        or down.ndim != 3
        or up.ndim != 3
        or not all(hasattr(experts, attr) for attr in attrs)
    ):
        raise ValueError(
            f"moe_experts matched '{name}' ({type(experts).__name__}), which has "
            f"no 3D expert parameters; expected e.g. 'model.layers.*.mlp.experts'."
        )


def expand_moe(model: nn.Module, patterns: str) -> list[str]:
    """Give every expert projection of the matching MoE layers its own module.

    ``patterns`` is a comma-separated list of globs over ``named_modules()``.
    Returns the names of the modules it exposes.
    """
    names = []
    matched = []

    for name, experts in list(model.named_modules()):
        if not any(fnmatchcase(name, p.strip()) for p in patterns.split(",")):
            continue

        matched.append(name)
        if isinstance(experts, nn.ModuleList):
            names += _expand_module_list(model, name, experts)
            continue
        _check_fused(name, experts)

        projections = projection_names(experts)
        num_experts = int(experts.num_experts)  # type: ignore[arg-type]
        names += [
            f"{name}.expert_{i}.{w}" for i in range(num_experts) for w in projections
        ]
        if hasattr(experts, "expert_0"):
            continue

        for expert_idx in range(num_experts):
            expert = nn.Module()
            for weight_name in projections:
                expert.add_module(
                    weight_name, ExpertLinear(experts, weight_name, expert_idx)
                )
            experts.add_module(f"expert_{expert_idx}", expert)

        setattr(experts, NUM_EXAMPLES_ATTR, 1)
        experts.forward = types.MethodType(moe_forward, experts)
        parent = model.get_submodule(name.rpartition(".")[0])
        parent.register_forward_pre_hook(_record_num_examples(experts))
        # Nemotron-H flattens the hidden states before its latent projections
        for child_name, child in parent.named_children():
            if child_name.endswith("latent_proj") and isinstance(child, nn.Linear):
                child.register_forward_pre_hook(_unflatten(experts))

    if not matched:
        raise ValueError(
            f"moe_experts={patterns!r} matched no module, "
            f"e.g. 'model.layers.*.mlp.experts'."
        )
    return names


def expert_layers(model: nn.Module) -> list[ExpertLayer]:
    """The MoE layers of ``model`` expanded by :func:`expand_moe` whose experts can
    run in batches. An ``nn.ModuleList`` of experts that compute anything other
    than ``down_proj(act_fn(up_proj(x)))`` can't."""
    layers = []
    for name, module in model.named_modules():
        if not hasattr(module, NUM_EXAMPLES_ATTR):
            continue

        if hasattr(module, "expert_0"):
            ups, down = projection_names(module)
            experts = [
                module.get_submodule(f"expert_{i}")
                for i in range(int(module.num_experts))  # type: ignore[arg-type]
            ]
            prefixes = [f"expert_{i}" for i in range(len(experts))]
            gated = ups == "gate_up_proj"
            activation = module._apply_gate if gated else module.act_fn
            transposed = bool(module.is_transposed)
        else:
            experts = module.experts
            assert isinstance(experts, nn.ModuleList)
            if not (computes_down_activation_up(experts[0]) and same_layout(experts)):
                continue
            ups, down = "up_proj", "down_proj"
            prefixes = [f"experts.{i}" for i in range(len(experts))]
            activation, transposed = experts[0].act_fn, False

        path = f"{name}." if name else ""
        layers.append(
            ExpertLayer(
                router=module,
                names={
                    which: [f"{path}{prefix}.{projection}" for prefix in prefixes]
                    for which, projection in (("up", ups), ("down", down))
                },
                projections={
                    which: [expert.get_submodule(projection) for expert in experts]
                    for which, projection in (("up", ups), ("down", down))
                },
                activation=activation,  # type: ignore[arg-type]
                transposed=transposed,
                dtype=getattr(module, EXPERT_DTYPE_ATTR, None)
                or experts[0].get_submodule(ups).weight.dtype,  # type: ignore
            )
        )
    return layers
