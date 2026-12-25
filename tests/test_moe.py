"""Gradient collection for MoE models whose experts share one fused parameter.

gpt-oss and Mixtral cover transposed vs not, biased vs not, and interleaved vs
concatenated gate. Models are built from configs in-process to stay offline.

``ListMoEModel`` covers experts kept in an ``nn.ModuleList``, as in Nemotron-H.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    GptOssConfig,
    MixtralConfig,
    Qwen3MoeConfig,
)

from bergson.collector.collector import HookCollectorBase
from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import HessianConfig, IndexConfig
from bergson.gradients import GradientProcessor, LayerAdapter
from bergson.hessians.hessian_approximations import fit_factored_hessians
from bergson.hessians.kfac import CovarianceCollector
from bergson.moe import ExpertLinear, expand_moe
from bergson.utils.utils import get_device

PATTERN = "model.layers.*.mlp.experts"
FAMILIES = ("gpt_oss", "mixtral")
NUM_LAYERS = 2
NUM_EXPERTS = 4
TOP_K = 2
SEQ_LEN = 7

# Mixtral has no biased module, so include_bias only varies for gpt-oss, and
# Qwen3-MoE varies the block wiring around the same fused layout.
GRADIENT_CASES = [
    ("gpt_oss", False),
    ("gpt_oss", True),
    ("mixtral", False),
    ("qwen3_moe", False),
]

SHARED = dict(
    hidden_size=32,
    num_hidden_layers=NUM_LAYERS,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    max_position_embeddings=64,
    num_experts_per_tok=TOP_K,
)

# Qwen3-MoE varies the block wiring around the same fused layout. DeepSeek-V3 is
# left out: its kv_b_proj takes a 4D input, which bergson cannot hook.
CONFIGS = {
    "gpt_oss": lambda: GptOssConfig(
        intermediate_size=16, num_local_experts=NUM_EXPERTS, head_dim=8, **SHARED
    ),
    "mixtral": lambda: MixtralConfig(
        intermediate_size=16, num_local_experts=NUM_EXPERTS, **SHARED
    ),
    "qwen3_moe": lambda: Qwen3MoeConfig(
        intermediate_size=32,
        moe_intermediate_size=16,
        num_experts=NUM_EXPERTS,
        head_dim=8,
        **SHARED,
    ),
}


def build_model(family: str) -> nn.Module:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[family](), dtype=torch.float32)
    model.eval()
    return model


def expert_names(target_info) -> list[str]:
    """Expert projections among the discovered targets."""
    return [n for n in target_info if ".experts.expert_" in n]


def make_collector(model, *, processor=None, **cfg_kwargs) -> GradientCollector:
    return GradientCollector(
        model=model,
        cfg=IndexConfig(run_path="/tmp/bergson-moe-test", **cfg_kwargs),
        data=Dataset.from_dict({"input_ids": [[1] * SEQ_LEN]}),
        processor=processor or GradientProcessor(),
        skip_index=True,
    )


def backward_pass(model, x: torch.Tensor) -> None:
    model.zero_grad()
    (model(input_ids=x).logits ** 2).sum().backward()


def autograd_gradient(model, name: str, include_bias: bool) -> torch.Tensor:
    """``name``'s weight gradient from the last backward, read off the *fused*
    parameter and oriented to [out, in]."""
    layer = model.get_submodule(name)
    grad = getattr(layer._experts, layer.weight_name).grad[layer.expert_idx]
    if LayerAdapter.weight_transposed(layer):
        grad = grad.T

    fused_bias = getattr(layer._experts, f"{layer.weight_name}_bias", None)
    if include_bias and fused_bias is not None:
        grad = torch.cat([grad, fused_bias.grad[layer.expert_idx, :, None]], dim=1)
    return grad.flatten()


def collect_and_compare(model, batch_size: int, include_bias: bool) -> None:
    """Check each collected per-example gradient against a per-example backward."""
    expand_moe(model, PATTERN)
    model.requires_grad_(True)
    x = torch.randint(0, 64, (batch_size, SEQ_LEN))

    collector = make_collector(
        model, processor=GradientProcessor(include_bias=include_bias)
    )
    names = expert_names(collector.target_info)
    assert len(names) == NUM_LAYERS * NUM_EXPERTS * 2

    with collector:
        backward_pass(model, x)
    collected = {k: v.clone() for k, v in collector.mod_grads.items()}

    # Builder concatenates every module in shapes(), including experts that
    # received no tokens.
    assert set(collected) == set(collector.shapes())

    for example in range(batch_size):
        backward_pass(model, x[example : example + 1])
        for name in names:
            torch.testing.assert_close(
                collected[name][example].float(),
                autograd_gradient(model, name, include_bias).float(),
                atol=1e-5,
                rtol=1e-4,
                msg=f"{name}, example {example}",
            )
    assert max(g.abs().max() for g in collected.values()) > 0, "all-zero gradients"


@pytest.mark.parametrize("family,include_bias", GRADIENT_CASES)
def test_per_example_gradients_match_autograd(family, include_bias):
    collect_and_compare(build_model(family), batch_size=3, include_bias=include_bias)


@pytest.mark.parametrize("family", FAMILIES)
def test_expansion_covers_every_fused_expert(family):
    """Expansion adds exactly the fused expert weights and changes nothing else."""
    model = build_model(family)

    def tracked() -> int:
        total = 0
        for name in HookCollectorBase.discover_targets(model):
            layer = model.get_submodule(name)
            total += getattr(layer, LayerAdapter.in_attr(layer)) * getattr(
                layer, LayerAdapter.out_attr(layer)
            )
        return total

    x = torch.randint(0, 64, (3, SEQ_LEN))
    with torch.no_grad():
        reference = model(input_ids=x).logits.clone()

    parameters = {n for n, _ in model.named_parameters()}
    state_dict = set(model.state_dict())
    modules = set(dict(model.named_modules()))

    before = tracked()
    added = expand_moe(model, PATTERN)
    after = tracked()
    assert len(added) == NUM_LAYERS * NUM_EXPERTS * 2
    assert expand_moe(model, PATTERN) == added, "expansion should be idempotent"

    fused = sum(p.numel() for p in model.parameters() if p.ndim == 3)
    assert fused and after - before == fused

    total = sum(p.numel() for p in model.parameters())
    assert before / total < 0.5 < after / total

    assert {n for n, _ in model.named_parameters()} == parameters
    assert set(model.state_dict()) == state_dict
    assert modules < set(dict(model.named_modules()))
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=x).logits, reference)


def test_covariance_honors_the_collection_mask(tmp_path):
    """The collection mask reaches an expert's routed rows."""
    # CovarianceCollector accumulates on get_device(rank); keep everything there
    device = get_device(0)
    model = build_model("gpt_oss").to(device)
    expand_moe(model, PATTERN)
    model.requires_grad_(True)
    x = torch.randint(0, 64, (3, SEQ_LEN), device=device)

    for keep in (True, False):
        collector = CovarianceCollector(
            model=model, dtype=torch.float32, path=str(tmp_path)
        )
        names = expert_names(collector.target_info)
        assert len(names) == NUM_LAYERS * NUM_EXPERTS * 2

        with collector.with_batch(torch.full((3, SEQ_LEN), keep, device=device)):
            backward_pass(model, x)

        for name in names:
            size = model.get_submodule(name).in_features
            assert collector.A_cov_dict[name].shape == (size, size)

        collected = sum(collector.A_cov_dict[n].abs().sum() for n in names)
        assert bool(collected > 0) is keep


def test_kfac_normalizes_experts_by_their_routed_positions(tmp_path):
    """An expert's covariances sum only the positions routed to it, so they must
    be averaged over that count, not over every position in the dataset.

    Each document has one gradient-carrying position, where a module's gradient
    is ``g aᵀ``. The EK-FAC corrected eigenvalues then sum to the exact mean
    per-document Fisher trace ``E[|a|² |g|²]``, and the uncorrected K-FAC grid
    sums to ``E[|a|²] E[|g|²]``. These agree up to the correlation of ``|a|`` and
    ``|g|``; averaging an expert's sums over every position instead scales its
    K-FAC trace by the fraction of positions routed to it, about 1/4 here.
    """
    device = get_device(0)
    torch.manual_seed(0)
    config = CONFIGS["mixtral"]()
    config.num_experts_per_tok = 1
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model = model.eval().to(device)
    expand_moe(model, PATTERN)
    model.requires_grad_(True)

    num_documents = 64
    data = Dataset.from_dict(
        {"input_ids": torch.randint(0, 64, (num_documents, 2)).tolist()}
    )
    index_cfg = IndexConfig(run_path=str(tmp_path / "run"))
    index_cfg.partial_run_path.mkdir(parents=True)
    path = str(tmp_path / "hessian")
    fit_factored_hessians(
        model,
        data,
        index_cfg,
        HessianConfig(method="kfac", ev_correction=True, use_dataset_labels=True),
        target_modules=None,
        attention_cfgs={},
        batches=[[i] for i in range(num_documents)],
        path=path,
        do_eigendecomposition=True,
    )

    def traces(subdir: str) -> dict[str, float]:
        tensors = load_file(f"{path}/{subdir}/shard_0.safetensors")
        return {name: float(t.sum()) for name, t in tensors.items()}

    kfac = traces("eigenvalue_sharded")
    exact = traces("eigenvalue_correction_sharded")
    assert len(expert_names(kfac)) == NUM_LAYERS * NUM_EXPERTS * 2
    for name in kfac:
        if exact[name] > 0:
            assert 0.7 < kfac[name] / exact[name] < 1.4, name


def test_bad_patterns_raise():
    model = build_model("gpt_oss")
    with pytest.raises(ValueError, match="matched no module"):
        expand_moe(model, "model.layers.*.mlp.wizards")

    with pytest.raises(ValueError, match="no 3D expert parameters"):
        expand_moe(model, "model.layers.*.mlp")


def test_experts_are_untracked_without_the_pattern():
    """Tracking is opt-in."""
    model = build_model("gpt_oss")
    assert expert_names(HookCollectorBase.discover_targets(model)) == []
    assert not any(isinstance(m, ExpertLinear) for m in model.modules())


def test_attribute_tokens_is_rejected():
    model = build_model("gpt_oss")
    expand_moe(model, PATTERN)
    collector = make_collector(model, attribute_tokens=True)

    with pytest.raises(ValueError, match="incompatible with MoE experts"):
        with collector:
            pass


LIST_PATTERN = "layers.*.mixer.experts"
LATENT = 12


class ListExpert(nn.Module):
    def __init__(self, size: int, inner: int):
        super().__init__()
        self.up_proj = nn.Linear(size, inner, bias=False)
        self.down_proj = nn.Linear(inner, size, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)) ** 2)


class ListMoE(nn.Module):
    """An MoE layer wired as Nemotron-H's: experts in an ``nn.ModuleList``, run
    from ``moe()`` on the flattened tokens routed to them, between two latent
    projections that are also called on flattened tokens."""

    def __init__(self, hidden: int):
        super().__init__()
        self.router = nn.Parameter(torch.randn(NUM_EXPERTS, hidden))
        self.fc1_latent_proj = nn.Linear(hidden, LATENT, bias=False)
        self.fc2_latent_proj = nn.Linear(LATENT, hidden, bias=False)
        self.experts = nn.ModuleList(ListExpert(LATENT, 16) for _ in range(NUM_EXPERTS))
        self.shared_experts = ListExpert(hidden, 16)

    def moe(self, hidden_states, topk_indices, topk_weights):
        out = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        mask = F.one_hot(topk_indices, num_classes=len(self.experts)).permute(2, 0, 1)
        for expert_idx, expert in enumerate(self.experts):
            token, slot = torch.where(mask[expert_idx])
            if token.numel() > 0:
                weights = topk_weights[token, slot].unsqueeze(-1)
                out.index_add_(0, token, expert(hidden_states[token]) * weights)
        return out.type(hidden_states.dtype)

    def forward(self, hidden_states):
        residuals = hidden_states
        shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, shape[-1])
        scores = F.linear(hidden_states, self.router).softmax(-1)
        topk_weights, topk_indices = scores.topk(TOP_K, dim=-1)

        hidden_states = self.fc1_latent_proj(hidden_states)
        hidden_states = self.moe(hidden_states, topk_indices, topk_weights)
        hidden_states = self.fc2_latent_proj(hidden_states)
        return hidden_states.view(*shape) + self.shared_experts(residuals)


class ListBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.mixer = ListMoE(hidden)


class ListMoEModel(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.embed = nn.Embedding(64, hidden)
        self.layers = nn.ModuleList(ListBlock(hidden) for _ in range(NUM_LAYERS))
        self.head = nn.Linear(hidden, 64, bias=False)

    @property
    def device(self) -> torch.device:
        return self.head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.head.weight.dtype

    def forward(self, input_ids):
        hidden_states = self.embed(input_ids)
        for layer in self.layers:
            hidden_states = hidden_states + layer.mixer(hidden_states)
        return SimpleNamespace(logits=self.head(hidden_states))


def build_list_model() -> ListMoEModel:
    torch.manual_seed(0)
    return ListMoEModel().eval()


def test_module_list_experts_match_autograd():
    """Per-example gradients of the experts, the latent projections and the
    shared expert all match a per-example backward."""
    model = build_list_model()
    names = expand_moe(model, LIST_PATTERN)
    assert len(names) == NUM_LAYERS * NUM_EXPERTS * 2
    assert names[0] == "layers.0.mixer.experts.0.up_proj"

    batch_size = 3
    x = torch.randint(0, 64, (batch_size, SEQ_LEN))
    collector = make_collector(model, filter_modules="head")
    assert set(names) < set(collector.target_info)
    assert "layers.0.mixer.fc1_latent_proj" in collector.target_info

    with collector:
        backward_pass(model, x)
    collected = {k: v.clone() for k, v in collector.mod_grads.items()}
    assert set(collected) == set(collector.shapes())

    for example in range(batch_size):
        backward_pass(model, x[example : example + 1])
        for name in collected:
            torch.testing.assert_close(
                collected[name][example],
                model.get_submodule(name).weight.grad.flatten(),
                atol=1e-5,
                rtol=1e-4,
                msg=f"{name}, example {example}",
            )
    assert all(collected[name].abs().max() > 0 for name in names[:2])


def test_module_list_expansion_keeps_the_model():
    model = build_list_model()
    x = torch.randint(0, 64, (3, SEQ_LEN))
    with torch.no_grad():
        reference = model(input_ids=x).logits
    state_dict = set(model.state_dict())
    modules = set(dict(model.named_modules()))

    # A second call patches nothing more.
    assert expand_moe(model, LIST_PATTERN) == expand_moe(model, LIST_PATTERN)

    assert set(model.state_dict()) == state_dict
    assert set(dict(model.named_modules())) == modules
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=x).logits, reference)


def test_module_list_covariance_counts_routed_positions(tmp_path):
    """An expert's covariances sum the collected positions routed to it."""
    device = get_device(0)
    model = build_list_model().to(device)
    names = expand_moe(model, LIST_PATTERN)
    x = torch.randint(0, 64, (3, SEQ_LEN), device=device)

    routed = []
    mixer = model.layers[0].mixer
    hook = mixer.fc1_latent_proj.register_forward_pre_hook(
        lambda module, args: routed.append(
            F.linear(args[0].flatten(0, -2), mixer.router).topk(TOP_K, dim=-1).indices
        )
    )
    collector = CovarianceCollector(
        model=model, dtype=torch.float32, path=str(tmp_path), filter_modules="head"
    )
    mask = torch.ones(3, SEQ_LEN, dtype=torch.bool, device=device)
    mask[:, -1] = False
    with collector.with_batch(mask):
        backward_pass(model, x)
    hook.remove()

    for expert_idx in range(NUM_EXPERTS):
        name = f"layers.0.mixer.experts.{expert_idx}.up_proj"
        assert name in names
        expected = ((routed[0] == expert_idx).any(-1) & mask.flatten()).sum()
        assert collector.num_positions[name] == expected
    assert collector.num_positions["layers.0.mixer.fc1_latent_proj"] == mask.sum()


def test_module_list_without_moe_method_raises():
    model = build_list_model()
    with pytest.raises(ValueError, match="no moe\\(\\) method"):
        expand_moe(model, "layers")


def test_module_list_rejects_attribute_tokens():
    model = build_list_model()
    expand_moe(model, LIST_PATTERN)
    collector = make_collector(model, attribute_tokens=True)

    with pytest.raises(ValueError, match="incompatible with MoE experts"):
        with collector:
            pass
