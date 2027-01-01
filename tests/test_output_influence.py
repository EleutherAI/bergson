import math
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.data import load_scores
from bergson.score.input_influence import ATTENTION, input_token_influence
from bergson.score.score import score_dataset
from bergson.score.token_influence import (
    check_on_gpus,
    input_slope,
    output_token_influence,
    query_directions,
)

from .test_score import _write_query_index

MODEL = "EleutherAI/tiny-Phi3ForCausalLM-3"
# GPT-2 keeps its weights [in, out] in HF Conv1D modules.
CONV1D_MODEL = "EleutherAI/tiny-random-gpt2"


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
    device_map_auto: bool = False,
    nproc_per_node: int = 1,
    **kwargs,
):
    cfg = IndexConfig(run_path=str(tmp_path / name), model=model, **kwargs)
    cfg.data.dataset = dataset
    cfg.distributed.nproc_per_node = nproc_per_node
    # Keep the advantage column.
    cfg.drop_columns = False
    score_cfg = ScoreConfig(
        query_path=str(query_path),
        token_influence=token_influence,
        input_window=input_window,
        device_map_auto=device_map_auto,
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


def test_output_influence_token_rows_are_single_loss_terms(tmp_path: Path, chunk_numel):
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_output_influence_half_precision_cuda(dtype):
    """Output influence runs in half precision on CUDA, where the forward-mode
    derivative of layer norm is float32 (pytorch/pytorch#207119)."""
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        rotary_pct=0.25,
        attn_implementation="eager",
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

    expected, _ = output_token_influence(
        model, x, x.clone(), query_directions(model, query, targets), index_cfg
    )
    model.to(dtype)
    scores, losses = output_token_influence(
        model, x, x.clone(), query_directions(model, query, targets), index_cfg
    )

    assert scores.shape == expected.shape == (2, 15, 2)
    assert torch.isfinite(scores).all() and torch.isfinite(losses).all()
    corr = torch.corrcoef(torch.stack([scores.flatten(), expected.flatten()]))[0, 1]
    assert corr > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("token_influence", ["output", "input_slope", "input"])
def test_device_map_auto_scores_as_one_gpu_does(tmp_path: Path, token_influence):
    """device_map_auto runs in one process over every GPU and scores as the
    default path does. On one GPU this checks the path, not the split."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    dataset = _dataset(tmp_path)
    query_path = _query(tmp_path, model, dataset, num_queries=2)

    expected = _score(
        tmp_path,
        "one",
        dataset,
        query_path,
        token_influence,
        attribute_tokens=True,
    )
    split = _score(
        tmp_path,
        "auto",
        dataset,
        query_path,
        token_influence,
        device_map_auto=True,
        nproc_per_node=torch.cuda.device_count(),
        attribute_tokens=True,
    )
    np.testing.assert_allclose(split[:], expected[:], rtol=1e-5, atol=1e-6)


def _split_across_two_gpus(model_name: str, attention: str, head: str = "cuda:1"):
    load = partial(
        AutoModelForCausalLM.from_pretrained,
        model_name,
        dtype=torch.float32,
        attn_implementation=attention,
        # Hub kernels have no forward-mode derivatives; bergson loads without them.
        use_kernels=False,
    )
    one_gpu = load(device_map={"": "cuda:0"})
    names = [name for name, _ in one_gpu.named_children()]
    inner = getattr(one_gpu, names[0])
    layers = [f"{names[0]}.layers.{i}" for i in range(len(inner.layers))]
    half = len(layers) // 2
    device_map = {name: "cuda:0" for name in layers[:half]}
    device_map.update({name: "cuda:1" for name in layers[half:]})
    for name, _ in inner.named_children():
        if name != "layers":
            device_map[f"{names[0]}.{name}"] = (
                "cuda:0" if name == "embed_tokens" else "cuda:1"
            )
    for name in names[1:]:
        device_map[name] = head
    return one_gpu, load(device_map=device_map)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs two GPUs")
@pytest.mark.parametrize(
    "influence_fn, attention",
    [
        (output_token_influence, "eager"),
        (input_slope, "eager"),
        (input_token_influence, ATTENTION),
        (partial(input_token_influence, window=3), ATTENTION),
    ],
    ids=["output", "input_slope", "input", "input_window"],
)
def test_split_model_matches_one_gpu(tmp_path: Path, influence_fn, attention):
    """Split across two GPUs, the model gives the same scores and losses as on
    one: each query direction moves to its weight's GPU, and no backward pass
    crosses GPUs, which torch.func.grad can't differentiate."""
    one_gpu, split = _split_across_two_gpus(MODEL, attention)
    assert {p.device for p in split.parameters()} == {
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    }

    targets = GradientCollector.discover_targets(one_gpu.base_model)
    rng = torch.Generator().manual_seed(0)
    # Forward mode copies a non-contiguous direction onto its weight's device,
    # so a single query column is the case that needs the direction moved.
    query = {
        name: torch.randn(math.prod(shape), 1, generator=rng).cuda()
        for name, (_, shape, _) in targets.items()
    }
    data = Dataset.load_from_disk(_dataset(tmp_path))
    x = torch.tensor(data["input_ids"][2:3], device="cuda:0")
    y = torch.tensor(data["labels"][2:3], device="cuda:0")
    cfg = IndexConfig(run_path=str(tmp_path))

    results = [
        influence_fn(model, x, y, query_directions(model, query, targets), cfg, [2.0])
        for model in (one_gpu, split)
    ]
    for expected, actual in zip(*results):
        torch.testing.assert_close(
            actual.to(expected.device), expected, rtol=1e-5, atol=1e-6
        )


def test_device_map_auto_rejects_gradient(tmp_path: Path):
    with pytest.raises(ValueError, match="forward-mode"):
        score_dataset(
            IndexConfig(run_path=str(tmp_path / "scores"), attribute_tokens=True),
            ScoreConfig(
                query_path="unused",
                device_map_auto=True,
                token_influence="gradient",
            ),
            PreprocessConfig(),
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs two GPUs")
def test_input_slope_rejects_output_layer_off_last_gpu(tmp_path: Path):
    """As with an output layer tied to the input embeddings on the first GPU."""
    _, split = _split_across_two_gpus(MODEL, "eager", head="cuda:0")
    targets = GradientCollector.discover_targets(split.base_model)
    query = {
        name: torch.randn(math.prod(shape), 1).cuda()
        for name, (_, shape, _) in targets.items()
    }
    x = torch.randint(0, 100, (1, 8), device="cuda:0")
    cfg = IndexConfig(run_path=str(tmp_path))
    with pytest.raises(ValueError, match="after the last transformer block"):
        input_slope(split, x, x, query_directions(split, query, targets), cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_check_on_gpus_rejects_offload():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        device_map={"model": "cuda:0", "lm_head": "cpu"},
        use_kernels=False,
    )
    with pytest.raises(ValueError, match="offloaded to cpu"):
        check_on_gpus(model)
