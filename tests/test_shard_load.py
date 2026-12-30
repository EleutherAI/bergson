import torch
from safetensors.torch import save_file
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from bergson.training.shard_load import (
    ShardReader,
    chunk_bounds,
    lora_init,
    materialize_buffers,
)


def test_chunk_bounds_matches_torch_chunk():
    for n in (1, 7, 32, 35):
        for world in (1, 3, 4, 128):
            want = [c.shape[0] for c in torch.arange(n).chunk(world)]
            want += [0] * (world - len(want))
            got = [
                hi - lo for lo, hi in (chunk_bounds(n, world, r) for r in range(world))
            ]
            assert got == want


def test_lora_init_is_deterministic():
    shape = torch.Size((32, 128))
    path = "base_model.model.layers.0.q_proj.lora_A.default.weight"
    a = lora_init(path, shape, torch.float32)
    assert torch.equal(a, lora_init(path, shape, torch.float32))
    assert a.abs().max() <= 1.0 / 128**0.5
    b = lora_init(path.replace("lora_A", "lora_B"), shape, torch.float32)
    assert torch.count_nonzero(b) == 0
    assert not torch.equal(a, lora_init(path, shape, torch.float32, seed=1))


def test_slices_reconstruct_the_checkpoint(tmp_path):
    truth = {
        "model.layers.0.q_proj.weight": torch.randn(35, 8),
        "model.embed_tokens.weight": torch.randn(3, 8),
    }
    save_file(truth, tmp_path / "model.safetensors")
    prefix = "base_model.model."
    paths = {
        prefix
        + "model.layers.0.q_proj.base_layer.weight": ("model.layers.0.q_proj.weight"),
        prefix + "model.embed_tokens.weight": "model.embed_tokens.weight",
    }
    for world in (1, 4):
        readers = [ShardReader(tmp_path, world, r) for r in range(world)]
        for path, key in paths.items():
            pieces = [r.local(path, truth[key]) for r in readers]
            assert torch.equal(torch.cat(pieces), truth[key])
        for reader in readers:
            reader.close()


def test_buffers_rebuilt_from_meta():
    config = GPTNeoXConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=1, vocab_size=64
    )
    with torch.device("meta"):
        model = GPTNeoXForCausalLM(config)
    materialize_buffers(model, config, "cpu")
    truth = dict(GPTNeoXForCausalLM(config).named_buffers())
    for name, buf in model.named_buffers():
        assert torch.equal(buf, truth[name])


def test_new_adapter_starts_from_lora_init(tmp_path):
    """Without FSDP a new LoRA adapter starts from the weights a sharded load
    builds, so the two kinds of run train the same adapter."""
    from bergson.config.config import TrainingConfig
    from bergson.utils.worker_utils import setup_model_and_peft

    def adapter(seed):
        cfg = TrainingConfig(
            run_path=str(tmp_path),
            model="EleutherAI/tiny-Phi3ForCausalLM-3",
            peft_init_kwargs="r=4,target_modules=qkv_proj|o_proj",
            seed=seed,
        )
        model, _ = setup_model_and_peft(cfg, apply_fsdp=False)
        return {n: p for n, p in model.named_parameters() if ".lora_" in n}

    weights = adapter(seed=3)
    assert weights
    for path, param in weights.items():
        expected = lora_init(path, param.shape, param.dtype, seed=3)
        assert torch.equal(param.cpu(), expected), path
    other = adapter(seed=4)
    assert any(not torch.equal(weights[n], other[n]) for n in weights)
