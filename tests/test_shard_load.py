import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
)

import bergson.utils.worker_utils as worker_utils
from bergson.config import IndexConfig
from bergson.hessians.kfac import CovarianceCollector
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


def test_reader_follows_the_names_transformers_stores(tmp_path):
    """Nemotron-H's checkpoint renames its parameters and holds one tensor per
    expert; Mixtral's also joins two of them, which no slice can be read from."""
    from tests.test_grad_checkpointing import nemotron_h_config
    from tests.test_moe import build_model

    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(nemotron_h_config()).save_pretrained(
        tmp_path / "nemotron_h"
    )
    build_model("mixtral").save_pretrained(tmp_path / "mixtral")

    def meta_model(name):
        with torch.device("meta"):
            return AutoModelForCausalLM.from_config(
                AutoConfig.from_pretrained(tmp_path / name)
            )

    truth = AutoModelForCausalLM.from_pretrained(tmp_path / "nemotron_h").state_dict()
    model = meta_model("nemotron_h")
    world = 3
    readers = [ShardReader(tmp_path / "nemotron_h", world, r) for r in range(world)]
    for reader in readers:
        reader.map_names(model)
        assert reader.covers(model)
    for path, param in model.named_parameters():
        pieces = [reader.local(path, param) for reader in readers]
        assert torch.equal(torch.cat(pieces), truth[path]), path

    reader = ShardReader(tmp_path / "mixtral", 1, 0)
    reader.map_names(meta_model("mixtral"))
    assert not reader.covers(meta_model("mixtral"))


IDS = torch.tensor([[3, 9, 27, 17, 51, 26, 14, 42], [1, 2, 3, 4, 5, 6, 7, 8]])


def _logits(model_path: str, fsdp: bool, out: str) -> torch.Tensor:
    """The model's logits, saving its covariances under ``out``."""
    cfg = IndexConfig(
        run_path="unused",
        model=model_path,
        precision="fp32",
        fsdp=fsdp,
        moe_experts="model.layers.1.mixer.experts",
    )
    model, _ = worker_utils.setup_model_and_peft(cfg, batched_experts=True)
    if fsdp:
        dtypes = {n: p.dtype for n, p in model.named_parameters()}
        experts = {n for n in dtypes if ".experts." in n}
        assert experts
        for name, dtype in dtypes.items():
            assert dtype == (torch.bfloat16 if name in experts else torch.float32)

    x = IDS.to(model.device)
    collector = CovarianceCollector(
        model=model.base_model,  # type: ignore
        dtype=torch.float32,
        path=out,
        filter_modules="*latent_proj,*conv1d",
    )
    with collector.with_batch(torch.ones_like(x, dtype=torch.bool)):
        logits = model(x).logits
        (logits**2).sum().backward()
    collector.teardown()
    return logits.detach().cpu()


def _load_on_rank(rank: int, world_size: int, port: int, model_path: str, out: str):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    def whole_load(*args, **kwargs):
        raise AssertionError("a rank loaded the whole checkpoint")

    worker_utils.AutoModelForCausalLM.from_pretrained = whole_load
    torch.save(_logits(model_path, fsdp=True, out=out), f"{out}.{rank}")
    dist.destroy_process_group()


def test_fsdp_ranks_load_only_their_slices(tmp_path, monkeypatch):
    """Under FSDP no rank loads the whole checkpoint and experts stay in the
    checkpoint's bf16, but the fp32 logits and covariances are those of a model
    loaded whole in one process."""
    from tests.ekfac_tests.test_module_ownership import full_matrices
    from tests.test_grad_checkpointing import nemotron_h_config

    # Gloo can't gather CUDA tensors
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.manual_seed(0)
    model_path = str(tmp_path / "model")
    saved = AutoModelForCausalLM.from_config(nemotron_h_config())
    # The router's correction bias is a stored buffer. The weights are large enough
    # for the experts it picks to change the logits.
    moe = saved.get_submodule("model.layers.1.mixer")
    with torch.no_grad():
        for tensor in [*moe.parameters(), *moe.buffers()]:
            tensor.normal_()
    saved.to(torch.bfloat16).save_pretrained(model_path)

    world_size = 2
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ranks")
    mp.spawn(_load_on_rank, args=(world_size, port, model_path, out), nprocs=world_size)

    expected = _logits(model_path, fsdp=False, out=str(tmp_path / "whole"))
    for rank in range(world_size):
        torch.testing.assert_close(torch.load(f"{out}.{rank}"), expected)
    for sub in ("activation_sharded", "gradient_sharded"):
        whole = full_matrices(str(tmp_path / "whole" / sub), 1)
        for name, matrix in full_matrices(f"{out}/{sub}", world_size).items():
            # Every rank ran the same documents
            torch.testing.assert_close(matrix, world_size * whole[name], msg=name)


def test_fsdp_builds_the_model_from_pretrained_would(tmp_path, monkeypatch):
    """The slices are read into a model in evaluation mode and, with
    ``trust_remote_code``, of the class the checkpoint ships rather than the one
    transformers has for its model type."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
    )
    config.update({"auto_map": {"AutoModelForCausalLM": "modeling_own.OwnLlama"}})
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "model")
    (tmp_path / "model" / "modeling_own.py").write_text(
        "from transformers import LlamaForCausalLM\n\n\n"
        "class OwnLlama(LlamaForCausalLM):\n    pass\n"
    )
    cfg = IndexConfig(
        run_path="unused",
        model=str(tmp_path / "model"),
        model_kwargs="trust_remote_code=True",
        precision="fp32",
        fsdp=True,
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        model, _ = worker_utils.setup_model_and_peft(cfg)
    finally:
        dist.destroy_process_group()
    assert "OwnLlama" in type(model).__name__
    assert not any(module.training for module in model.modules())
