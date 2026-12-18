import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.data import load_scores
from bergson.gradients import LayerAdapter
from bergson.score.input_influence import (
    ATTENTION,
    input_token_influence,
    zeroing_changes,
)
from bergson.score.score import score_dataset
from bergson.score.token_influence import (
    loss_weights,
    query_directions,
    query_moves,
)

from .test_score import _write_query_index

MODEL = "trl-internal-testing/tiny-Phi3ForCausalLM-3"
# GPT-2 keeps its weights [in, out] in HF Conv1D modules.
CONV1D_MODEL = "hf-internal-testing/tiny-random-gpt2"
# Separate query, key and value projections, two query heads per key head.
GQA_MODEL = "trl-internal-testing/tiny-LlamaForCausalLM-3.2"


def _dataset(tmp_path: Path) -> str:
    """Documents with a masked prompt, so some loss terms don't exist."""
    rng = np.random.default_rng(0)
    ids, labels = [], []
    for length in (7, 5, 9, 6):
        doc = rng.integers(2, 100, size=length).tolist()
        ids.append(doc)
        labels.append([-100, -100] + doc[2:])
    path = str(tmp_path / "train.hf")
    Dataset.from_dict(
        {"input_ids": ids, "labels": labels, "advantage": [1.0, -0.5, 2.0, 0.25]}
    ).save_to_disk(path)
    return path


def _query(tmp_path: Path, model, dataset: str, num_queries: int, **kwargs) -> Path:
    shapes = GradientCollector(
        model.base_model,
        data=Dataset.load_from_disk(dataset),
        cfg=IndexConfig(run_path=str(tmp_path), **kwargs),
    ).shapes()
    rng = torch.Generator().manual_seed(0)
    grads = {
        name: torch.randn(num_queries, math.prod(shape), generator=rng)
        for name, shape in shapes.items()
    }
    return _write_query_index(
        tmp_path / "query", grads, PreprocessConfig(), num_queries
    )


def _score(
    tmp_path,
    name,
    dataset,
    query_path,
    token_influence: Literal["gradient", "output", "input", "input_slope"],
    model=MODEL,
    input_window: int | None = None,
    **kwargs,
):
    cfg = IndexConfig(run_path=str(tmp_path / name), model=model, **kwargs)
    cfg.data.dataset = dataset
    cfg.distributed.nproc_per_node = 1
    # Keep the advantage column.
    cfg.drop_columns = False
    score_cfg = ScoreConfig(
        query_path=str(query_path),
        token_influence=token_influence,
        input_window=input_window,
    )
    score_dataset(cfg, score_cfg, PreprocessConfig())
    return load_scores(tmp_path / name)


@pytest.mark.parametrize(
    "loss_reduction, filter_modules, model_name",
    [
        ("sum", None, MODEL),
        ("mean", None, MODEL),
        ("sum", "*.mlp.*", MODEL),
        ("sum", None, CONV1D_MODEL),
    ],
)
def test_output_influence_matches_gradient_scores(
    tmp_path: Path, loss_reduction, filter_modules, model_name
):
    """Per-token output influence scores sum to the gradient dot products, and
    the saved dataset carries the same losses."""
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=2)

    common = dict(
        loss_reduction=loss_reduction, filter_modules=filter_modules, model=model_name
    )
    if model_name == CONV1D_MODEL:
        # The tiny GPT-2's context is 512 tokens.
        common["token_batch_size"] = 512
    expected = _score(
        tmp_path, "grad", dataset, query_path, token_influence="gradient", **common
    )[:]
    tokens = _score(
        tmp_path,
        "output_tokens",
        dataset,
        query_path,
        token_influence="output",
        attribute_tokens=True,
        **common,
    )

    assert tokens.offsets is not None
    summed = np.stack(
        [
            tokens[tokens.offsets[d] : tokens.offsets[d + 1]].sum(0)
            for d in range(len(tokens))
        ]
    )
    np.testing.assert_allclose(summed, expected, rtol=1e-4, atol=1e-5)

    grad_data = Dataset.load_from_disk(str(tmp_path / "grad" / "data.hf"))
    data = Dataset.load_from_disk(str(tmp_path / "output_tokens" / "data.hf"))
    assert data.column_names == grad_data.column_names
    np.testing.assert_allclose(data["loss"], grad_data["loss"], rtol=1e-4, atol=1e-5)


def test_output_influence_token_rows_are_single_loss_terms(tmp_path: Path):
    """Row t is the query's dot product with the gradient of the loss on token
    t + 1 alone, times the document's advantage, and rows without a label are
    zero."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    )
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=1)
    tokens = _score(
        tmp_path,
        "output_tokens",
        dataset,
        query_path,
        token_influence="output",
        attribute_tokens=True,
    )

    data = Dataset.load_from_disk(dataset)
    query = torch.from_numpy(np.fromfile(query_path / "gradients.bin", "<f4"))
    # The query's modules, in the order its columns are laid out.
    modules = GradientCollector(
        model.base_model, data=data, cfg=IndexConfig(run_path=str(tmp_path))
    ).shapes()
    weights = [model.base_model.get_submodule(m).weight for m in modules]

    # Document 1 is the shortest, so it's padded in the batch.
    for doc in (1, 2):
        x = torch.tensor([data[doc]["input_ids"]])
        labels = torch.tensor(data[doc]["labels"][1:])
        losses = F.cross_entropy(model(x).logits[0, :-1], labels, reduction="none")
        rows = tokens[tokens.offsets[doc] : tokens.offsets[doc + 1]][:, 0]
        assert len(rows) == len(labels)

        for t in range(len(labels)):
            if labels[t] == -100:
                assert rows[t] == 0
                continue
            grads = torch.autograd.grad(losses[t], weights, retain_graph=True)
            expected = torch.dot(torch.cat([g.flatten() for g in grads]), query)
            expected = expected * data[doc]["advantage"]
            assert rows[t] == pytest.approx(expected.item(), rel=1e-4, abs=1e-5)


@pytest.mark.parametrize(
    "loss_reduction, model_name",
    [("sum", MODEL), ("mean", CONV1D_MODEL)],
)
def test_input_slope_rows_are_embedding_scale_derivatives(
    tmp_path: Path, loss_reduction, model_name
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


@pytest.mark.parametrize(
    "setting, match",
    [({"projection_dim": 16}, "projection_dim"), ({"precision": "int8"}, "int8")],
)
def test_output_influence_rejects_unsupported(tmp_path: Path, setting, match):
    """Per-token scoring defaults to output token influence, which raises on
    settings it can't reproduce."""
    cfg = IndexConfig(
        run_path=str(tmp_path / "scores"), attribute_tokens=True, **setting
    )
    with pytest.raises(ValueError, match=match):
        score_dataset(cfg, ScoreConfig(query_path="unused"), PreprocessConfig())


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
        np.testing.assert_allclose(rows, expected.numpy(), rtol=1e-4, atol=1e-5)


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
def test_input_window_matches_its_definition(model_name):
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
def test_input_influence_rows_are_derivatives_of_loss_changes(window):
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
        "onnx-internal-testing/tiny-random-Lfm2ForCausalLM"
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
            model="onnx-internal-testing/tiny-random-Lfm2ForCausalLM",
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
