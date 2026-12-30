import torch
from transformers import AutoModelForCausalLM

from bergson.config import IndexConfig
from bergson.utils.worker_utils import setup_model_and_peft

MODEL = "trl-internal-testing/tiny-GptOssForCausalLM"


def test_quantized_experts_load_in_the_requested_dtype(tmp_path):
    """gpt-oss checkpoints store their expert weights quantized. The loaded model
    must hold those weights, in the same dtype as the rest."""
    cfg = IndexConfig(run_path=str(tmp_path / "run"), model=MODEL, precision="fp32")
    model, _ = setup_model_and_peft(cfg)
    reference = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, use_kernels=False
    )

    for (name, param), expected in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        assert param.dtype == torch.float32, name
        torch.testing.assert_close(param, expected.to(param), rtol=0, atol=0, msg=name)
