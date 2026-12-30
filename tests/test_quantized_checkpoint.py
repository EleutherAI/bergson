"""gpt-oss checkpoints store their expert weights quantized. bergson has
transformers dequantize them, to bf16 whatever dtype the rest of the model is
loaded in."""

import torch
from transformers import AutoModelForCausalLM, Mxfp4Config, PreTrainedModel

from bergson.config import IndexConfig
from bergson.utils.worker_utils import setup_model_and_peft

MODEL = "trl-internal-testing/tiny-GptOssForCausalLM"


def load(tmp_path, moe_experts=""):
    cfg = IndexConfig(
        run_path=str(tmp_path / "run"),
        model=MODEL,
        precision="fp32",
        moe_experts=moe_experts,
    )
    model, _ = setup_model_and_peft(cfg)
    assert isinstance(model, PreTrainedModel)
    reference = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float32,
        use_kernels=False,
        quantization_config=Mxfp4Config(dequantize=True),
    )
    return model, reference.to(model.device)


def test_quantized_experts_keep_their_weights(tmp_path):
    model, reference = load(tmp_path)

    for (name, param), expected in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(param, expected, rtol=0, atol=0, msg=name)


def test_expanded_bf16_experts_match_transformers(tmp_path):
    model, reference = load(tmp_path, moe_experts="model.layers.*.mlp.experts")
    dtypes = {param.dtype for param in model.parameters()}
    assert dtypes == {param.dtype for param in reference.parameters()}

    torch.manual_seed(0)
    ids = torch.randint(1, 1000, (4, 24), device=model.device)
    # The two differ by bf16 rounding inside the experts, about 1e-5.
    torch.testing.assert_close(
        model(ids).logits, reference(ids).logits, rtol=0, atol=1e-4
    )
