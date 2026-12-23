from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.gradients import LayerAdapter
from bergson.score.score import score_dataset
from bergson.score.token_influence import input_slope, query_directions

from .test_output_influence import CONV1D_MODEL, MODEL, _dataset, _query, _score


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_input_influence_half_precision_cuda(dtype):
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

    def run():
        directions = query_directions(model, query, targets)
        return input_slope(model, x, x.clone(), directions, index_cfg)

    expected, _ = run()
    model.to(dtype)
    scores, losses = run()

    assert torch.isfinite(scores).all() and torch.isfinite(losses).all()
    corr = torch.corrcoef(torch.stack([scores.flatten(), expected.flatten()]))[0, 1]
    assert corr > 0.99
