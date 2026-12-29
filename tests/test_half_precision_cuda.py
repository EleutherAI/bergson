"""Forward-mode AD through a half-precision model on CUDA, where the tangent of
layer norm comes out float32 (pytorch/pytorch#207119)."""

import pytest
import torch
from datasets import Dataset
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig
from bergson.gnh_unroll.unroll import _gauss_newton_and_scores, unrolled_names
from bergson.hessians.astra import GaussNewtonProduct

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16]),
]


def _model() -> GPTNeoXForCausalLM:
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
    return GPTNeoXForCausalLM(cfg).cuda().eval()


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    pair = torch.stack([a.flatten().float(), b.flatten().float()])
    return torch.corrcoef(pair)[0, 1].item()


def test_astra_gauss_newton_product(dtype):
    model = _model()
    model.requires_grad_(False)
    names = list(
        GradientCollector.discover_targets(model.base_model, None, False, None)
    )
    rows = torch.randint(0, 100, (2, 16)).tolist()
    data = Dataset.from_dict({"input_ids": rows, "labels": rows})
    index_cfg = IndexConfig(run_path="unused", model="unused")

    def product() -> dict[str, torch.Tensor]:
        gnp = GaussNewtonProduct(model, data, index_cfg, names)
        torch.manual_seed(1)
        v = {n: torch.randn(gnp.layers[n].weight.numel(), device="cuda") for n in names}
        return gnp(v, [0, 1])

    expected = product()
    model.to(dtype)
    out = product()

    for n in names:
        assert torch.isfinite(out[n]).all()
        assert _correlation(out[n], expected[n]) > 0.99


def test_unrolled_gauss_newton_product(dtype):
    model = _model()
    x = torch.randint(0, 100, (2, 16), device="cuda")

    def product() -> tuple[list[torch.Tensor], torch.Tensor]:
        params = {k: v.detach() for k, v in model.named_parameters()}
        buffers = dict(model.named_buffers())
        names = unrolled_names(model, params)
        torch.manual_seed(1)
        z = [torch.randn(2, *params[k].shape, device="cuda") for k in names]
        weights = torch.ones(2, device="cuda", requires_grad=True)
        batch = {"input_ids": x, "labels": x, "example_weight": weights}
        scores = torch.zeros(2, 2, device="cuda")
        gz = _gauss_newton_and_scores(
            model,
            params,
            buffers,
            batch,
            names,
            z,
            weights,
            scores,
            double_backward_batch_size=None,
        )
        return gz, scores

    expected, expected_scores = product()
    model.to(dtype)
    out, scores = product()

    assert _correlation(scores, expected_scores) > 0.99
    for o, e in zip(out, expected):
        assert torch.isfinite(o).all()
        assert _correlation(o, e) > 0.99
