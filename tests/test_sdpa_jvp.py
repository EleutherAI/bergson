"""Tests for fused Triton SDPA forward-mode derivatives (JVP)."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig
from bergson.hessians.astra import GaussNewtonProduct
from bergson.score.output_influence import output_token_influence, query_directions
from bergson.utils.sdpa_jvp import (
    _math_sdpa,
    check_sdpa_jvp_compatible,
    fused_scaled_dot_product_attention,
    fused_sdpa_jvp,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2
    return 5e-2, 6e-2


def _make_qkv(
    b: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_kv: int,
    d_qk: int,
    d_v: int,
    dtype: torch.dtype,
    device: str,
    *,
    non_contiguous: bool = False,
    seed: int = 0,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    if non_contiguous:
        q = torch.randn(
            b, n_q, h_q, d_qk, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
        k = torch.randn(
            b, n_kv, h_kv, d_qk, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
        v = torch.randn(
            b, n_kv, h_kv, d_v, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
        dq = torch.randn(
            b, n_q, h_q, d_qk, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
        dk = torch.randn(
            b, n_kv, h_kv, d_qk, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
        dv = torch.randn(
            b, n_kv, h_kv, d_v, dtype=dtype, device=device, generator=gen
        ).transpose(1, 2)
    else:
        q = torch.randn(b, h_q, n_q, d_qk, dtype=dtype, device=device, generator=gen)
        k = torch.randn(b, h_kv, n_kv, d_qk, dtype=dtype, device=device, generator=gen)
        v = torch.randn(b, h_kv, n_kv, d_v, dtype=dtype, device=device, generator=gen)
        dq = torch.randn(b, h_q, n_q, d_qk, dtype=dtype, device=device, generator=gen)
        dk = torch.randn(b, h_kv, n_kv, d_qk, dtype=dtype, device=device, generator=gen)
        dv = torch.randn(b, h_kv, n_kv, d_v, dtype=dtype, device=device, generator=gen)
    return q, k, v, dq, dk, dv


def _ref_jvp(q, k, v, dq, dk, dv, **kwargs):
    """Reference primal and JVP in fp32 using standard PyTorch ops."""
    mask = kwargs.get("attn_mask")
    if mask is not None and mask.is_floating_point():
        kwargs = {**kwargs, "attn_mask": mask.float()}
    out, dout = torch.func.jvp(
        lambda q_, k_, v_: _math_sdpa(q_, k_, v_, **kwargs),
        (q.float(), k.float(), v.float()),
        (dq.float(), dk.float(), dv.float()),
    )
    return out.to(q.dtype), dout.to(q.dtype)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 4, 17, 17, 64, 64),
        (2, 8, 2, 130, 130, 128, 128),
        (1, 4, 1, 65, 97, 80, 80),
        (2, 4, 4, 7, 7, 8, 8),
        (1, 2, 2, 33, 33, 64, 96),
        (1, 2, 2, 40, 40, 256, 256),
    ],
)
def test_triton_sdpa_jvp_parity(dtype, is_causal, shape):
    b, h_q, h_kv, n_q, n_kv, d_qk, d_v = shape
    enable_gqa = h_q != h_kv
    q, k, v, dq, dk, dv = _make_qkv(b, h_q, h_kv, n_q, n_kv, d_qk, d_v, dtype, "cuda")
    kwargs = dict(is_causal=is_causal, enable_gqa=enable_gqa)

    ref_o, ref_do = _ref_jvp(q, k, v, dq, dk, dv, **kwargs)
    out, dout = torch.func.jvp(
        lambda q_, k_, v_: fused_scaled_dot_product_attention(q_, k_, v_, **kwargs),
        (q, k, v),
        (dq, dk, dv),
    )

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(out, ref_o, rtol=rtol, atol=atol)
    torch.testing.assert_close(dout, ref_do, rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("mask_kind", ["bool_2d", "bool_4d", "float_4d", "key_pad"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_triton_sdpa_jvp_masks(mask_kind, dtype):
    b, h_q, h_kv, n_q, n_kv, d = 2, 4, 2, 70, 70, 64
    q, k, v, dq, dk, dv = _make_qkv(b, h_q, h_kv, n_q, n_kv, d, d, dtype, "cuda")

    if mask_kind == "bool_2d":
        mask = torch.ones(n_q, n_kv, dtype=torch.bool, device="cuda").tril()
    elif mask_kind == "bool_4d":
        causal = torch.ones(n_q, n_kv, dtype=torch.bool, device="cuda").tril()
        mask = causal.unsqueeze(0).unsqueeze(0).expand(b, 1, n_q, n_kv).clone()
        # Mask out all keys for one query row to verify zero output and no NaN.
        mask[1, 0, 5, :] = False
    elif mask_kind == "float_4d":
        causal = torch.ones(n_q, n_kv, dtype=torch.bool, device="cuda").tril()
        mask = torch.zeros(b, 1, n_q, n_kv, dtype=dtype, device="cuda")
        mask = mask.masked_fill(~causal, float("-inf"))
        mask[0, 0, :, 0] = -0.5
        mask[1, 0, 3, :] = float("-inf")
    else:
        mask = torch.ones(b, 1, 1, n_kv, dtype=torch.bool, device="cuda")
        mask[0, :, :, 50:] = False
        mask[1, :, :, 30:] = False

    kwargs = dict(attn_mask=mask, is_causal=False, enable_gqa=True)
    ref_o, ref_do = _ref_jvp(q, k, v, dq, dk, dv, **kwargs)
    out, dout = torch.func.jvp(
        lambda q_, k_, v_: fused_scaled_dot_product_attention(q_, k_, v_, **kwargs),
        (q, k, v),
        (dq, dk, dv),
    )

    assert not torch.isnan(out).any()
    assert not torch.isnan(dout).any()
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(out, ref_o, rtol=rtol, atol=atol)
    torch.testing.assert_close(dout, ref_do, rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("active", ["q", "k", "v", "qk", "none"])
def test_triton_sdpa_jvp_partial_tangents(active):
    b, h, s, d = 2, 4, 75, 64
    q, k, v, dq, dk, dv = _make_qkv(
        b, h, h, s, s, d, d, torch.float32, "cuda", non_contiguous=True
    )
    primals = []
    tangents = []
    if "q" in active:
        primals.append(q)
        tangents.append(dq)
    if "k" in active:
        primals.append(k)
        tangents.append(dk)
    if "v" in active:
        primals.append(v)
        tangents.append(dv)

    def build_args(xs):
        it = iter(xs)
        return (
            next(it) if "q" in active else q,
            next(it) if "k" in active else k,
            next(it) if "v" in active else v,
        )

    if active == "none":
        with fused_sdpa_jvp():
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = _math_sdpa(q, k, v, is_causal=True)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
        return

    with fused_sdpa_jvp():
        out, dout = torch.func.jvp(
            lambda *xs: F.scaled_dot_product_attention(
                *build_args(xs), is_causal=True, scale=0.17
            ),
            tuple(primals),
            tuple(tangents),
        )
    ref_o, ref_do = torch.func.jvp(
        lambda *xs: _math_sdpa(*build_args(xs), is_causal=True, scale=0.17),
        tuple(primals),
        tuple(tangents),
    )
    torch.testing.assert_close(out, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dout, ref_do, rtol=1e-4, atol=1e-4)


@requires_cuda
@pytest.mark.parametrize("scale_factor", [1e-5, 1e3])
def test_triton_sdpa_jvp_fp16_extreme_tangent_scales(scale_factor):
    """Per-tile scaling prevents fp16 overflow/underflow for extreme tangents."""
    b, h, s, d = 2, 4, 64, 64
    q, k, v, dq, dk, dv = _make_qkv(b, h, h, s, s, d, d, torch.float16, "cuda")
    dq = (dq.float() * scale_factor).to(torch.float16)
    dk = (dk.float() * scale_factor).to(torch.float16)
    dv = (dv.float() * scale_factor).to(torch.float16)

    ref_o, ref_do = _ref_jvp(q, k, v, dq, dk, dv, is_causal=True)
    out, dout = torch.func.jvp(
        lambda q_, k_, v_: fused_scaled_dot_product_attention(
            q_, k_, v_, is_causal=True
        ),
        (q, k, v),
        (dq, dk, dv),
    )

    assert torch.isfinite(out).all()
    assert torch.isfinite(dout).all()
    torch.testing.assert_close(out, ref_o, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        dout.float() / scale_factor,
        ref_do.float() / scale_factor,
        rtol=3e-2,
        atol=3e-2,
    )


@requires_cuda
def test_triton_sdpa_forward_ad_context():
    """Verify compatibility with torch.autograd.forward_ad (fwAD)."""
    b, h, s, d = 2, 4, 96, 64
    q, k, v, dq, dk, dv = _make_qkv(b, h, h, s, s, d, d, torch.float32, "cuda")

    with fwAD.dual_level(), fused_sdpa_jvp():
        out_dual = F.scaled_dot_product_attention(
            fwAD.make_dual(q, dq),
            fwAD.make_dual(k, dk),
            fwAD.make_dual(v, dv),
            is_causal=True,
        )
        out, dout = fwAD.unpack_dual(out_dual)

    ref_o, ref_do = _ref_jvp(q, k, v, dq, dk, dv, is_causal=True)
    assert dout is not None
    torch.testing.assert_close(out, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dout, ref_do, rtol=1e-4, atol=1e-4)


def test_cpu_math_fallback_under_jvp():
    """On CPU (or with use_triton=False), fused_sdpa_jvp falls back cleanly."""
    b, h_q, h_kv, s, d = 2, 4, 2, 19, 16
    q, k, v, dq, dk, dv = _make_qkv(b, h_q, h_kv, s, s, d, d, torch.float32, "cpu")
    mask = torch.ones(b, 1, s, s, dtype=torch.bool).tril()
    mask[0, 0, 2, :] = False

    with fused_sdpa_jvp():
        out, dout = torch.func.jvp(
            lambda q_, k_, v_: F.scaled_dot_product_attention(
                q_, k_, v_, attn_mask=mask, enable_gqa=True
            ),
            (q, k, v),
            (dq, dk, dv),
        )
    ref_o, ref_do = _ref_jvp(q, k, v, dq, dk, dv, attn_mask=mask, enable_gqa=True)
    assert not torch.isnan(out).any()
    assert not torch.isnan(dout).any()
    torch.testing.assert_close(out, ref_o, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dout, ref_do, rtol=1e-5, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_end_to_end_output_token_influence_sdpa_vs_eager(tmp_path: Path, dtype):
    """End-to-end output_token_influence matches between fused SDPA and eager."""
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    eager_model = LlamaForCausalLM(config).to(device="cuda", dtype=dtype).eval()
    eager_model.config._attn_implementation = "eager"

    sdpa_model = LlamaForCausalLM(config).to(device="cuda", dtype=dtype).eval()
    sdpa_model.load_state_dict(eager_model.state_dict())
    sdpa_model.config._attn_implementation = "sdpa"

    x = torch.randint(1, 128, (2, 130), device="cuda")
    y = x.clone()
    y[:, :10] = -100

    ds = Dataset.from_dict({"input_ids": x.cpu().tolist(), "labels": y.cpu().tolist()})
    cfg = IndexConfig(run_path=str(tmp_path), loss_reduction="sum")
    target_info = GradientCollector.discover_targets(
        sdpa_model.base_model, None, cfg.include_bias, cfg.filter_modules
    )
    shapes = GradientCollector(sdpa_model.base_model, data=ds, cfg=cfg).shapes()
    gen = torch.Generator(device="cuda").manual_seed(42)
    query_grads_t = {
        name: torch.randn(math.prod(shape), 2, device="cuda", generator=gen) * 0.01
        for name, shape in shapes.items()
    }

    eager_dirs = query_directions(eager_model, query_grads_t, target_info)
    sdpa_dirs = query_directions(sdpa_model, query_grads_t, target_info)

    eager_rates, eager_losses = output_token_influence(
        eager_model, x, y, eager_dirs, cfg
    )
    sdpa_rates, sdpa_losses = output_token_influence(sdpa_model, x, y, sdpa_dirs, cfg)

    rtol, atol = (1e-3, 1e-3) if dtype == torch.float32 else (5e-2, 5e-2)
    torch.testing.assert_close(sdpa_losses, eager_losses, rtol=rtol, atol=atol)
    torch.testing.assert_close(sdpa_rates, eager_rates, rtol=rtol, atol=atol)


@requires_cuda
def test_hf_pretrained_models_output_token_influence_sdpa(tmp_path: Path):
    """Pretrained Phi-3 and GPT-2 models run output_token_influence with SDPA."""
    for model_name in (
        "trl-internal-testing/tiny-Phi3ForCausalLM-3",
        "hf-internal-testing/tiny-random-gpt2",
    ):
        eager_model = (
            AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
        sdpa_model = (
            AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float32, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )

        x = torch.randint(2, 50, (2, 19), device="cuda")
        y = x.clone()
        y[:, :3] = -100
        ds = Dataset.from_dict(
            {"input_ids": x.cpu().tolist(), "labels": y.cpu().tolist()}
        )
        cfg = IndexConfig(run_path=str(tmp_path), loss_reduction="mean")
        target_info = GradientCollector.discover_targets(
            sdpa_model.base_model, None, cfg.include_bias, cfg.filter_modules
        )
        shapes = GradientCollector(sdpa_model.base_model, data=ds, cfg=cfg).shapes()
        gen = torch.Generator(device="cuda").manual_seed(0)
        query_grads_t = {
            name: torch.randn(math.prod(shape), 1, device="cuda", generator=gen) * 0.01
            for name, shape in shapes.items()
        }

        eager_rates, eager_losses = output_token_influence(
            eager_model,
            x,
            y,
            query_directions(eager_model, query_grads_t, target_info),
            cfg,
        )
        sdpa_rates, sdpa_losses = output_token_influence(
            sdpa_model,
            x,
            y,
            query_directions(sdpa_model, query_grads_t, target_info),
            cfg,
        )
        torch.testing.assert_close(sdpa_losses, eager_losses, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sdpa_rates, eager_rates, rtol=1e-4, atol=1e-4)


def test_check_sdpa_jvp_compatible():
    """Accept sdpa/eager/unset and reject backends that bypass SDPA."""
    for ok in (None, "sdpa", "eager"):
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=ok))
        check_sdpa_jvp_compatible(model)

    for bad in ("flash_attention_2", "flash_attention_3", "flex_attention"):
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=bad))
        with pytest.raises(ValueError, match="attn_implementation"):
            check_sdpa_jvp_compatible(model)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [True, False])
def test_triton_sdpa_backward_parity(dtype, is_causal):
    """Reverse-mode backward matches reference SDPA under fused_sdpa_jvp."""
    b, h_q, h_kv, s, d = 2, 8, 2, 70, 64
    q, k, v, _, _, _ = _make_qkv(b, h_q, h_kv, s, s, d, d, dtype, "cuda")
    grad_out = torch.randn_like(q)

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    out_ref = _math_sdpa(q_ref, k_ref, v_ref, is_causal=is_causal, enable_gqa=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(
        out_ref, (q_ref, k_ref, v_ref), grad_out.float()
    )

    q_t = q.detach().requires_grad_(True)
    k_t = k.detach().requires_grad_(True)
    v_t = v.detach().requires_grad_(True)
    with fused_sdpa_jvp():
        out_t = F.scaled_dot_product_attention(
            q_t, k_t, v_t, is_causal=is_causal, enable_gqa=True
        )
        dq_t, dk_t, dv_t = torch.autograd.grad(out_t, (q_t, k_t, v_t), grad_out)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(dq_t, dq_ref.to(dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(dk_t, dk_ref.to(dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(dv_t, dv_ref.to(dtype), rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gauss_newton_product_sdpa_vs_eager(tmp_path: Path, dtype):
    """ASTRA/LiSSA GaussNewtonProduct (fwAD + backward) matches eager."""
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    eager_model = LlamaForCausalLM(config).to(device="cuda", dtype=dtype).eval()
    eager_model.requires_grad_(False)
    eager_model.config._attn_implementation = "eager"

    sdpa_model = LlamaForCausalLM(config).to(device="cuda", dtype=dtype).eval()
    sdpa_model.load_state_dict(eager_model.state_dict())
    sdpa_model.requires_grad_(False)
    sdpa_model.config._attn_implementation = "sdpa"

    x = torch.randint(1, 128, (2, 70))
    ds = Dataset.from_dict({"input_ids": x.tolist()})
    cfg = IndexConfig(run_path=str(tmp_path), loss_reduction="mean")
    names = ["layers.0.self_attn.q_proj", "layers.1.mlp.down_proj"]

    eager_gn = GaussNewtonProduct(eager_model, ds, cfg, names)
    sdpa_gn = GaussNewtonProduct(sdpa_model, ds, cfg, names)

    gen = torch.Generator(device="cuda").manual_seed(7)
    v = {
        n: torch.randn(
            sdpa_gn.layers[n].weight.numel(),
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        * 0.01
        for n in names
    }
    eager_hv = eager_gn(v, [0, 1])
    sdpa_hv = sdpa_gn(v, [0, 1])

    rtol, atol = (1e-3, 1e-3) if dtype == torch.float32 else (5e-2, 5e-2)
    for n in names:
        torch.testing.assert_close(sdpa_hv[n], eager_hv[n], rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("arch", ["qwen2", "mistral_sliding"])
def test_additional_hf_architectures_sdpa_vs_eager(tmp_path: Path, arch):
    """Qwen2 (with QKV biases) and Mistral (sliding window) match eager."""
    torch.manual_seed(0)
    if arch == "qwen2":
        config = Qwen2Config(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        cls = Qwen2ForCausalLM
    else:
        config = MistralConfig(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            sliding_window=32,
        )
        cls = MistralForCausalLM

    eager_model = cls(config).to(device="cuda", dtype=torch.float32).eval()
    eager_model.config._attn_implementation = "eager"
    sdpa_model = cls(config).to(device="cuda", dtype=torch.float32).eval()
    sdpa_model.load_state_dict(eager_model.state_dict())
    sdpa_model.config._attn_implementation = "sdpa"

    x = torch.randint(1, 128, (2, 75), device="cuda")
    y = x.clone()
    y[:, :5] = -100
    ds = Dataset.from_dict({"input_ids": x.cpu().tolist(), "labels": y.cpu().tolist()})
    cfg = IndexConfig(run_path=str(tmp_path), loss_reduction="mean")
    target_info = GradientCollector.discover_targets(
        sdpa_model.base_model, None, cfg.include_bias, cfg.filter_modules
    )
    shapes = GradientCollector(sdpa_model.base_model, data=ds, cfg=cfg).shapes()
    gen = torch.Generator(device="cuda").manual_seed(11)
    query_grads_t = {
        name: torch.randn(math.prod(shape), 1, device="cuda", generator=gen) * 0.01
        for name, shape in shapes.items()
    }

    eager_rates, eager_losses = output_token_influence(
        eager_model,
        x,
        y,
        query_directions(eager_model, query_grads_t, target_info),
        cfg,
    )
    sdpa_rates, sdpa_losses = output_token_influence(
        sdpa_model,
        x,
        y,
        query_directions(sdpa_model, query_grads_t, target_info),
        cfg,
    )
    torch.testing.assert_close(sdpa_losses, eager_losses, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sdpa_rates, eager_rates, rtol=1e-3, atol=1e-3)
