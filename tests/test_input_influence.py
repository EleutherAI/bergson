import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from torch.func import jvp
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.gradients import LayerAdapter
from bergson.score.input_influence import (
    ATTENTION,
    Layer,
    _causal,
    _CausalAttention,
    _later_changes,
    _LogCumSumExp,
    input_token_influence,
    zeroing_changes,
)
from bergson.score.score import score_dataset
from bergson.score.token_influence import (
    input_slope,
    loss_weights,
    query_directions,
    query_moves,
)

from .test_output_influence import CONV1D_MODEL, MODEL, _dataset, _query, _score

# Separate query, key and value projections, two query heads per key head.
GQA_MODEL = "EleutherAI/tiny-LlamaForCausalLM-3.2"


@pytest.mark.parametrize(
    "loss_reduction, model_name",
    [("sum", MODEL), ("mean", CONV1D_MODEL)],
)
def test_input_slope_rows_are_embedding_scale_derivatives(
    tmp_path: Path, chunk_numel, loss_reduction, model_name
):
    """Row t is the derivative of the query's dot product with the document's
    gradient with respect to scaling token t's embedding, found here by
    differentiating the gradient a second time. GPT-2 uses F.layer_norm and ties
    its output layer to the embeddings that bergson leaves trainable."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager"
    )
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=2)
    tokens = _score(
        tmp_path,
        "input_tokens",
        dataset,
        query_path,
        token_influence="input_slope",
        attribute_tokens=True,
        loss_reduction=loss_reduction,
        model=model_name,
        # The tiny GPT-2's context is 512 tokens.
        token_batch_size=512,
    )

    assert tokens.offsets is not None
    data = Dataset.load_from_disk(dataset)
    query = torch.from_numpy(
        np.fromfile(query_path / "gradients.bin", "<f4").reshape(2, -1)
    )
    modules = GradientCollector(
        model.base_model, data=data, cfg=IndexConfig(run_path=str(tmp_path))
    ).shapes()
    layers = [model.base_model.get_submodule(m) for m in modules]
    weights = [layer.weight for layer in layers]

    for doc in (1, 2):
        x = torch.tensor([data[doc]["input_ids"]])
        labels = torch.tensor(data[doc]["labels"][1:])
        scale = torch.zeros(x.shape[1], requires_grad=True)
        embeds = model.get_input_embeddings()(x) * (1 + scale)[:, None]
        losses = F.cross_entropy(
            model(inputs_embeds=embeds).logits[0, :-1], labels, reduction="none"
        )
        loss = losses.sum() * data[doc]["advantage"]
        if loss_reduction == "mean":
            loss = loss / (labels != -100).sum()
        grads = torch.autograd.grad(loss, weights, create_graph=True)
        # Query blocks are laid out [out, in] whatever the layer stores.
        flat = torch.cat(
            [
                (g.T if LayerAdapter.weight_transposed(layer) else g).flatten()
                for g, layer in zip(grads, layers)
            ]
        )

        rows = tokens[tokens.offsets[doc] : tokens.offsets[doc + 1]]
        assert len(rows) == x.shape[1] - 1
        for q in range(2):
            (expected,) = torch.autograd.grad(flat @ query[q], scale, retain_graph=True)
            # The last token feeds no loss term.
            assert expected[-1] == 0
            np.testing.assert_allclose(
                rows[:, q], expected[:-1].numpy(), rtol=1e-4, atol=1e-5
            )


def _query_score(model, query, layers, x, labels, weight, zeroed=None):
    """The query's dot product with the gradient of one document's loss, with
    token ``zeroed``'s embedding set to zero."""

    def zero(module, args, output):
        if zeroed is None:
            return output
        keep = torch.ones(output.shape[1], 1)
        keep[zeroed] = 0
        return output * keep

    hook = model.get_input_embeddings().register_forward_hook(zero)
    try:
        logits = model(x[None]).logits[0, :-1]
    finally:
        hook.remove()
    loss = F.cross_entropy(logits, labels, reduction="sum") * weight
    grads = torch.autograd.grad(loss, [layer.weight for layer in layers])
    # Query blocks are laid out [out, in] whatever the layer stores.
    flat = torch.cat(
        [
            (g.T if LayerAdapter.weight_transposed(layer) else g).flatten()
            for g, layer in zip(grads, layers)
        ]
    )
    return query @ flat


@pytest.mark.parametrize(
    "loss_reduction, model_name, token_batch_size",
    [
        ("sum", MODEL, 2048),
        ("mean", CONV1D_MODEL, 512),
        ("sum", GQA_MODEL, 2048),
        # Several passes per document, and documents split across them.
        ("sum", MODEL, 9),
    ],
)
def test_input_influence_rows_are_zeroing_effects(
    tmp_path: Path, loss_reduction, model_name, token_batch_size
):
    """Row t is how much the query's dot product with the document's gradient
    drops when token t's embedding is set to zero."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager"
    )
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=2)
    tokens = _score(
        tmp_path,
        "input_tokens",
        dataset,
        query_path,
        token_influence="input",
        attribute_tokens=True,
        loss_reduction=loss_reduction,
        model=model_name,
        token_batch_size=token_batch_size,
    )

    assert tokens.offsets is not None
    data = Dataset.load_from_disk(dataset)
    # The saved losses are the gradient path's.
    _score(
        tmp_path,
        "grad",
        dataset,
        query_path,
        token_influence="gradient",
        loss_reduction=loss_reduction,
        model=model_name,
        token_batch_size=512,
    )
    np.testing.assert_allclose(
        Dataset.load_from_disk(str(tmp_path / "input_tokens" / "data.hf"))["loss"],
        Dataset.load_from_disk(str(tmp_path / "grad" / "data.hf"))["loss"],
        rtol=1e-4,
    )
    query = torch.from_numpy(
        np.fromfile(query_path / "gradients.bin", "<f4").reshape(2, -1)
    )
    modules = GradientCollector(
        model.base_model, data=data, cfg=IndexConfig(run_path=str(tmp_path))
    ).shapes()
    layers = [model.base_model.get_submodule(m) for m in modules]

    for doc in range(len(data)):
        x = torch.tensor(data[doc]["input_ids"])
        labels = torch.tensor(data[doc]["labels"][1:])
        weight = data[doc]["advantage"]
        if loss_reduction == "mean":
            weight = weight / (labels != -100).sum()
        base = _query_score(model, query, layers, x, labels, weight)
        expected = torch.stack(
            [
                base - _query_score(model, query, layers, x, labels, weight, t)
                for t in range(len(x) - 1)
            ]
        )
        rows = tokens[tokens.offsets[doc] : tokens.offsets[doc + 1]]
        # Each row is a difference of two scores, so its rounding error scales
        # with the scores.
        atol = 1e-5 * max(1.0, expected.abs().max().item())
        np.testing.assert_allclose(rows, expected.numpy(), rtol=1e-4, atol=atol)


@pytest.mark.parametrize(
    "setting, match",
    [
        ({"attribute_tokens": False}, "attribute_tokens"),
        ({"attribute_tokens": True, "projection_dim": 16}, "projection_dim"),
    ],
)
def test_input_influence_rejects_unsupported(tmp_path: Path, setting, match):
    cfg = IndexConfig(run_path=str(tmp_path / "scores"), **setting)
    with pytest.raises(ValueError, match=match):
        score_dataset(
            cfg,
            ScoreConfig(query_path="unused", token_influence="input_slope"),
            PreprocessConfig(),
        )


def _attention_records(model, x, probes=None):
    """Run ``model`` on ``x`` ``[n, T]`` with eager attention, and return the
    logits and each layer's pre-scaled queries, keys, values and outputs,
    ``[n, H, T, D]``. ``probes`` are added to the outputs, to differentiate
    the loss with respect to them."""
    records = []

    def record(module, query, key, value, attention_mask, scaling, **kwargs):
        groups = getattr(module, "num_key_value_groups", 1)
        q = query * scaling
        k = key.repeat_interleave(groups, 1)
        v = value.repeat_interleave(groups, 1)
        T = q.shape[2]
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        p = (q @ k.transpose(-1, -2)).masked_fill(~causal, float("-inf")).softmax(-1)
        o = p @ v
        if probes is not None:
            o = o + probes[len(records)]
        records.append((q, k, v, o))
        return o.transpose(1, 2), None

    ALL_ATTENTION_FUNCTIONS.register("test_record", record)
    model.set_attn_implementation("test_record")
    try:
        logits = model(x, use_cache=False).logits
    finally:
        model.set_attn_implementation("eager")
    return logits, records


@pytest.mark.parametrize("model_name", [MODEL, CONV1D_MODEL, GQA_MODEL])
def test_input_window_matches_its_definition(chunk_numel, model_name):
    """With a window w, a token's change in the loss is the change in the
    loss terms of positions t to t + w - 1, plus, for each later position
    s and layer, the gradient of the loss with respect to s's attention
    output dotted with how that output changes when positions t to t + w - 1
    have the zeroed document's keys and values."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float64, attn_implementation="eager"
    ).eval()
    x = torch.tensor(np.random.default_rng(0).integers(2, 100, size=11))
    y = x.clone()
    y[:2] = -100
    weights = torch.rand(len(x) - 1, generator=torch.Generator().manual_seed(0))
    window, T = 3, len(x)

    def losses(logits, n):
        terms = F.cross_entropy(logits[0, :n], y[1 : n + 1], reduction="none")
        return terms * weights[:n]

    num_layers = model.config.num_hidden_layers
    _, records = _attention_records(model, x[None])
    probes = [torch.zeros_like(o, requires_grad=True) for *_, o in records]
    logits, _ = _attention_records(model, x[None], probes)
    base = losses(logits, T - 1)
    grads = torch.autograd.grad(base.sum(), probes)
    assert len(grads) == num_layers

    expected = []
    for t in range(T - 1):
        end = min(t + window, T)

        def zero(module, args, output):
            output = output.clone()
            output[:, t] = 0
            return output

        hook = model.get_input_embeddings().register_forward_hook(zero)
        try:
            # Causal attention: the first `end` positions don't see the rest.
            logits, zeroed = _attention_records(model, x[None, :end])
        finally:
            hook.remove()
        n = min(end, T - 1)
        change = (losses(logits, n) - base[:n])[t:].sum()
        for (q, k, v, o), (_, k2, v2, _), g in zip(records, zeroed, grads):
            k, v = k.clone(), v.clone()
            k[:, :, t:end], v[:, :, t:end] = k2[:, :, t:end], v2[:, :, t:end]
            causal = torch.ones(T, T, dtype=torch.bool).tril()
            p = (q @ k.transpose(-1, -2)).masked_fill(~causal, float("-inf"))
            moved = p.softmax(-1) @ v
            change = change + (g * (moved - o))[:, :, end:].sum()
        expected.append(change)

    model.set_attn_implementation(ATTENTION)
    params = {name: p.detach() for name, p in model.named_parameters()}
    cfg = IndexConfig(run_path="unused", token_batch_size=7)
    with torch.no_grad():
        changes, loss = zeroing_changes(model, params, x, y, weights, cfg, window)
    np.testing.assert_allclose(changes, torch.stack(expected).detach(), rtol=1e-6)
    assert loss.item() == pytest.approx(base.sum().item())


@pytest.mark.parametrize("window", [1, 4, None])
def test_input_influence_rows_are_derivatives_of_loss_changes(chunk_numel, window):
    """Each row is the rate at which minus its loss change moves as the
    weights move along the query, checked by finite differences. GPT-2's
    learned positions keep the model in fp64 throughout, where rotary
    embeddings are computed in fp32."""
    model = AutoModelForCausalLM.from_pretrained(
        CONV1D_MODEL, dtype=torch.float64, attn_implementation=ATTENTION
    ).eval()
    targets = GradientCollector.discover_targets(model.base_model, None, False, None)
    rng = torch.Generator().manual_seed(0)
    query = {
        name: torch.randn(
            model.base_model.get_submodule(name).weight.numel(),
            1,
            generator=rng,
            dtype=torch.float64,
        )
        for name in targets
    }
    directions = query_directions(model, query, targets)
    x = torch.tensor(np.random.default_rng(0).integers(2, 100, size=(1, 10)))
    y = x.clone()
    y[0, :2] = -100
    cfg = IndexConfig(run_path="unused", token_batch_size=8)
    rows, _ = input_token_influence(model, x, y, directions, cfg, window=window)

    ((moved, direction),) = list(query_moves(model, directions))
    params = dict(model.named_parameters())
    weights = loss_weights(y, cfg, None)[0]

    def changes(eps):
        shifted = {n: params[n].detach() + eps * direction[n] for n in moved}
        return zeroing_changes(model, shifted, x[0], y[0], weights, cfg, window)[0]

    eps = 1e-7
    with torch.no_grad():
        expected = -(changes(eps) - changes(-eps)) / (2 * eps)
    np.testing.assert_allclose(rows[0, :-1, 0], expected, rtol=1e-5, atol=1e-8)


def test_input_window_scores_through_score_dataset(tmp_path: Path):
    """The window reaches the scorer, and each document's rows land in order."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation=ATTENTION
    ).eval()
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=2)
    tokens = _score(
        tmp_path,
        "window",
        dataset,
        query_path,
        token_influence="input",
        input_window=2,
        attribute_tokens=True,
    )

    assert tokens.offsets is not None
    data = Dataset.load_from_disk(dataset)
    query = np.fromfile(query_path / "gradients.bin", "<f4").reshape(2, -1)
    modules = GradientCollector(
        model.base_model, data=data, cfg=IndexConfig(run_path=str(tmp_path))
    ).shapes()
    blocks, offset = {}, 0
    for name, shape in modules.items():
        size = math.prod(shape)
        blocks[name] = torch.from_numpy(query[:, offset : offset + size].T.copy())
        offset += size
    targets = GradientCollector.discover_targets(model.base_model, None, False, None)
    directions = query_directions(model, blocks, targets)
    cfg = IndexConfig(run_path="unused")
    for doc in range(len(data)):
        x = torch.tensor([data[doc]["input_ids"]])
        y = torch.tensor([data[doc]["labels"]])
        expected, _ = input_token_influence(
            model, x, y, directions, cfg, [data[doc]["advantage"]], window=2
        )
        rows = tokens[tokens.offsets[doc] : tokens.offsets[doc + 1]]
        np.testing.assert_allclose(rows, expected[0, :-1], rtol=1e-5, atol=1e-6)


def test_input_window_needs_input_influence(tmp_path: Path):
    cfg = IndexConfig(run_path=str(tmp_path / "scores"), attribute_tokens=True)
    with pytest.raises(ValueError, match="input_window"):
        score_dataset(
            cfg, ScoreConfig(query_path="unused", input_window=8), PreprocessConfig()
        )


def test_input_influence_rejects_layers_other_than_attention(tmp_path: Path):
    """LFM2's convolution layers would need the prefix too."""
    dataset = _dataset(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/tiny-random-Lfm2ForCausalLM"
    )
    # Depthwise convolution weights don't map onto gradient blocks.
    query_path = _query(
        tmp_path, model, dataset, num_queries=1, filter_modules="*conv.conv"
    )
    with pytest.raises(ValueError, match="layers to be attention"):
        _score(
            tmp_path,
            "hybrid",
            dataset,
            query_path,
            token_influence="input",
            model="EleutherAI/tiny-random-Lfm2ForCausalLM",
            attribute_tokens=True,
            filter_modules="*conv.conv",
        )


def test_input_window_supports_peft_modules_to_save(tmp_path: Path):
    """A wrapped embedding module, with LoRA names prefixed by PEFT."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float64, attn_implementation=ATTENTION
    ).eval()
    model = get_peft_model(
        model,
        LoraConfig(target_modules=["qkv_proj"], modules_to_save=["embed_tokens"]),
    ).eval()
    targets = GradientCollector.discover_targets(model.base_model, None, False, None)
    query = {
        name: torch.randn(
            model.base_model.get_submodule(name).weight.numel(),
            1,
            dtype=torch.float64,
        )
        for name in targets
    }
    directions = query_directions(model, query, targets)
    x = torch.tensor(np.random.default_rng(0).integers(2, 100, size=(1, 8)))
    cfg = IndexConfig(run_path="unused")
    exact, _ = input_token_influence(model, x, x, directions, cfg)
    full, _ = input_token_influence(model, x, x, directions, cfg, window=7)
    windowed, _ = input_token_influence(model, x, x, directions, cfg, window=3)
    assert windowed.abs().sum() > 0
    # A window that leaves out only the last position, which has no label,
    # still runs the estimate.
    np.testing.assert_allclose(full, exact, rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["input_slope", "input", "input_window"])
def test_input_influence_half_precision_cuda(dtype, mode):
    """Input influence runs in half precision on CUDA, where the forward-mode
    derivative of layer norm is float32 (pytorch/pytorch#207119)."""
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        rotary_pct=0.25,
        attn_implementation="eager" if mode == "input_slope" else ATTENTION,
    )
    model = GPTNeoXForCausalLM(cfg).cuda().eval()
    model.requires_grad_(False)
    targets = GradientCollector.discover_targets(model.base_model, None, False, None)
    query = {
        name: torch.randn(info[1].numel(), 2, device="cuda")
        for name, info in targets.items()
    }
    x = torch.randint(0, 100, (2, 16), device="cuda")
    index_cfg = IndexConfig(run_path="unused", model="unused")

    def run():
        directions = query_directions(model, query, targets)
        if mode == "input_slope":
            return input_slope(model, x, x.clone(), directions, index_cfg)
        window = 4 if mode == "input_window" else None
        return input_token_influence(
            model, x, x.clone(), directions, index_cfg, window=window
        )

    expected, _ = run()
    model.to(dtype)
    scores, losses = run()

    assert torch.isfinite(scores).all() and torch.isfinite(losses).all()
    corr = torch.corrcoef(torch.stack([scores.flatten(), expected.flatten()]))[0, 1]
    assert corr > 0.99


@pytest.mark.parametrize("gap", [20.0, 200.0])
def test_input_window_handles_attention_sinks(gap):
    """When a window holds almost all of a later position's attention, as when
    zeroing a token every later position attends to, the single precision
    estimate and its derivative match the change in attention output computed
    in fp64. With a gap of 200, the rest of the attention is too small for
    single precision."""
    rng = torch.Generator().manual_seed(0)
    T, D = 6, 4
    q = torch.randn(1, T, D, generator=rng, dtype=torch.float64)
    k = torch.randn(1, T, D, generator=rng, dtype=torch.float64)
    v = torch.randn(1, T, D, generator=rng, dtype=torch.float64)
    g = torch.randn(1, T, D, generator=rng, dtype=torch.float64)
    dq = torch.randn(1, T, D, generator=rng, dtype=torch.float64)
    # Every query gives the first token's key a logit about `gap` above the rest.
    q[..., 0], k[..., 0] = 10.0, 0.0
    k[:, 0, 0] = gap / 10
    first = torch.tensor([0, 1])
    positions = first[:, None] + torch.arange(2)
    new_k = k[:, positions].transpose(0, 1).clone()
    new_v = v[:, positions].transpose(0, 1) + 0.1
    new_k[0, :, 0, 0] = 0.0

    def expected(q):
        def attention_dot(keys, values):
            logits = _causal(q @ keys.transpose(-1, -2))
            return (g * (logits.softmax(-1) @ values)).sum(-1)

        changes = []
        for n in range(len(first)):
            keys, values = k.clone(), v.clone()
            keys[:, positions[n]], values[:, positions[n]] = new_k[n], new_v[n]
            change = attention_dot(keys, values) - attention_dot(k, v)
            changes.append(change[:, positions[n, -1] + 1 :].sum())
        return torch.stack(changes)

    def estimate(dtype):
        def changes(q):
            layer = Layer(k.to(dtype), v.to(dtype), q=q, grad_o=g.to(dtype))
            new_kv = [(new_k.to(dtype), new_v.to(dtype))]
            valid = torch.ones_like(positions, dtype=torch.bool)
            return _later_changes([layer], new_kv, first, positions, valid)

        return jvp(changes, (q.to(dtype),), (dq.to(dtype),))

    eps = 1e-6
    slope = (expected(q + eps * dq) - expected(q - eps * dq)) / (2 * eps)
    for dtype, rtol in [(torch.float64, 1e-7), (torch.float32, 1e-4)]:
        changes, rates = estimate(dtype)
        np.testing.assert_allclose(changes, expected(q), rtol=rtol, atol=1e-6)
        np.testing.assert_allclose(rates, slope, rtol=rtol, atol=1e-5)


def test_log_cumulative_sum_rates_with_large_logits():
    """The forward-mode rule stays accurate in single precision when the
    entries are as large as Pythia's attention logits, about 1e5."""
    rng = torch.Generator().manual_seed(0)
    x = (1e5 + 5 * torch.randn(3, 32, generator=rng)).double()
    dx = torch.randn(3, 32, generator=rng).double()
    weights = torch.ones(32, 32, dtype=torch.bool).tril()
    p = (x[:, None, :] - x.amax(-1)[:, None, None]).exp() * weights
    expected = (p * dx[:, None, :]).sum(-1) / p.sum(-1)
    _, rates = jvp(_LogCumSumExp.apply, (x.float(),), (dx.float(),))
    np.testing.assert_allclose(rates, expected, rtol=1e-4, atol=1e-4)


def test_attention_gradients_with_large_logits():
    """Logits as large as Pythia's last layer's, about 1e5, leave the single
    precision attention gradients as accurate as autograd's softmax."""
    rng = torch.Generator().manual_seed(0)
    H, T, D = 2, 16, 8
    q, k, v, g = (
        torch.randn(1, H, T, D, generator=rng, dtype=torch.float64) for _ in range(4)
    )
    # Every key shares a component the queries weigh heavily, so the logits
    # are about 1e5 but differ by ordinary amounts.
    q[..., 0], k[..., 0] = 1e5, 1.0

    def gradients(attention, dtype):
        qkv = [t.to(dtype).requires_grad_() for t in (q, k, v)]
        out = attention(*qkv)
        return torch.autograd.grad((out * g.to(dtype)).sum(), qkv)

    def softmax_attention(q, k, v):
        return _causal(q @ k.transpose(-1, -2)).softmax(-1) @ v

    expected = gradients(softmax_attention, torch.float64)
    for ours, baseline, want in zip(
        gradients(_CausalAttention.apply, torch.float32),
        gradients(softmax_attention, torch.float32),
        expected,
    ):
        error = (ours.double() - want).norm() / want.norm()
        baseline_error = (baseline.double() - want).norm() / want.norm()
        assert error <= 1.2 * baseline_error
