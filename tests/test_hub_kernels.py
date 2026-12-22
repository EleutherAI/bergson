import math

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, PreTrainedModel

from bergson.config import IndexConfig
from bergson.utils.worker_utils import setup_model_and_peft


def gelu_tanh(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


@pytest.mark.parametrize("train", [False, True])
def test_gelu_has_double_backward(tmp_path, train):
    """The loaded model's GELU must have a second derivative, which MAGIC needs.

    With `kernels` installed, recent transformers swaps in a hub GELU kernel
    whose backward has no autograd, and the second derivative comes out None.
    """
    config = GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "model")
    cfg = IndexConfig(run_path=str(tmp_path / "run"), model=str(tmp_path / "model"))
    model, _ = setup_model_and_peft(cfg, attn_implementation="eager")
    assert isinstance(model, PreTrainedModel)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)  # type: ignore[reportArgumentType]
    model.train(train)
    assert not model.use_kernels

    act = model.get_submodule("transformer.h.0.mlp.act")
    torch.manual_seed(0)
    x0 = torch.randn(256, device=device) * 3
    v, w = torch.randn_like(x0), torch.randn_like(x0)
    second = []
    for f in (act, gelu_tanh):
        x = x0.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(f(x), x, v, create_graph=True)
        (h,) = torch.autograd.grad(g, x, w, allow_unused=True)
        second.append(h)
    assert second[0] is not None
    torch.testing.assert_close(second[0], second[1], atol=1e-5, rtol=1e-5)
