"""Benchmark fused Triton SDPA JVP vs eager math JVP (latency & peak VRAM)."""

from __future__ import annotations

import argparse
import gc

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig
from bergson.score.output_influence import output_token_influence, query_directions
from bergson.utils.sdpa_jvp import _math_sdpa, fused_scaled_dot_product_attention

MODEL_PRESETS: dict[str, dict] = {
    # ~1B Llama-3 style
    "1b": dict(
        vocab_size=32000,
        hidden_size=2048,
        intermediate_size=5632,
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=4,
    ),
    # Llama-3 8B / 7B-class GQA architecture (32 layers, H_q=32, H_kv=8, D=128)
    "7b": dict(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
    ),
    # Qwen2.5-14B-class GQA architecture (48 layers, H_q=40, H_kv=8, D=128)
    "14b": dict(
        vocab_size=32000,
        hidden_size=5120,
        intermediate_size=13824,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
    ),
}


def _time_fn(fn, warmup: int = 3, iters: int = 10) -> tuple[float, float]:
    """Return ``(median_ms, peak_vram_mb)`` for a CUDA callable."""
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    start_mem = torch.cuda.memory_allocated()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak_mb = (torch.cuda.max_memory_allocated() - start_mem) / (1024**2)
    times.sort()
    return times[len(times) // 2], peak_mb


def bench_attention(seq_lens: list[int], dtype: torch.dtype, batch_size: int = 2):
    b, h_q, h_kv, d = batch_size, 32, 8, 128
    print(
        f"\n=== SDPA JVP Microbenchmark "
        f"(B={b}, H_q={h_q}, H_kv={h_kv}, D={d}, {dtype}) ==="
    )
    print(
        f"{'SeqLen':>8} | {'Eager ms':>10} | {'Triton ms':>10} | {'Speedup':>8} | "
        f"{'Eager MB':>10} | {'Triton MB':>10} | {'MemRatio':>8} | {'MaxErr':>9}"
    )
    print("-" * 93)
    for s in seq_lens:
        q = torch.randn(b, h_q, s, d, device="cuda", dtype=dtype)
        k = torch.randn(b, h_kv, s, d, device="cuda", dtype=dtype)
        v = torch.randn(b, h_kv, s, d, device="cuda", dtype=dtype)
        dq = torch.randn_like(q)
        dk = torch.randn_like(k)
        dv = torch.randn_like(v)

        def run_triton(q=q, k=k, v=v, dq=dq, dk=dk, dv=dv):
            return torch.func.jvp(
                lambda q_, k_, v_: fused_scaled_dot_product_attention(
                    q_, k_, v_, is_causal=True, enable_gqa=True
                ),
                (q, k, v),
                (dq, dk, dv),
            )

        def run_eager(q=q, k=k, v=v, dq=dq, dk=dk, dv=dv):
            return torch.func.jvp(
                lambda q_, k_, v_: _math_sdpa(
                    q_, k_, v_, is_causal=True, enable_gqa=True
                ),
                (q, k, v),
                (dq, dk, dv),
            )

        try:
            triton_ms, triton_mb = _time_fn(run_triton, warmup=5, iters=15)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
                f"{s:8d} |        OOM |        OOM |      N/A | "
                f"       OOM |        OOM |      N/A |       N/A"
            )
            continue

        try:
            eager_ms, eager_mb = _time_fn(run_eager, warmup=3, iters=10)
            _, ref_do = run_eager()
            _, tri_do = run_triton()
            max_err = (tri_do.float() - ref_do.float()).abs().max().item()
            speedup = f"{eager_ms / triton_ms:7.2f}x"
            mem_ratio = f"{eager_mb / max(triton_mb, 1e-3):7.1f}x"
            eager_ms_s = f"{eager_ms:10.2f}"
            eager_mb_s = f"{eager_mb:10.1f}"
            err_s = f"{max_err:9.2e}"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eager_ms_s = "       OOM"
            eager_mb_s = "       OOM"
            speedup = "     N/A"
            mem_ratio = "     N/A"
            err_s = "      N/A"

        print(
            f"{s:8d} | {eager_ms_s} | {triton_ms:10.2f} | {speedup} | "
            f"{eager_mb_s} | {triton_mb:10.1f} | {mem_ratio} | {err_s}"
        )
        gc.collect()
        torch.cuda.empty_cache()


def bench_end_to_end(
    seq_lens: list[int],
    dtype: torch.dtype,
    model_preset: str,
    hf_model: str | None = None,
    batch_size: int = 1,
):
    torch.manual_seed(0)
    if hf_model is not None:
        model = AutoModelForCausalLM.from_pretrained(
            hf_model, dtype=dtype, device_map="cuda"
        ).eval()
        label = hf_model
        vocab_size = model.config.vocab_size
    else:
        preset = MODEL_PRESETS[model_preset]
        config = LlamaConfig(**preset)
        # Instantiate directly on CUDA in target dtype to avoid fp32 peak RAM/VRAM.
        with torch.device("cuda"):
            model = LlamaForCausalLM(config).to(dtype=dtype).eval()
        n_params_b = sum(p.numel() for p in model.parameters()) / 1e9
        label = f"Llama-{model_preset.upper()} ({n_params_b:.2f}B)"
        vocab_size = config.vocab_size

    cfg = IndexConfig(run_path="/tmp/bench_sdpa_jvp", loss_reduction="mean")
    target_info = GradientCollector.discover_targets(
        model.base_model, None, cfg.include_bias, cfg.filter_modules
    )
    query_grads_t = {}
    for name, (_, shape, has_bias) in target_info.items():
        cols = shape[1] + int(has_bias)
        query_grads_t[name] = (
            torch.randn(shape[0] * cols, 1, device="cuda", dtype=dtype) * 1e-4
        )
    dirs = query_directions(model, query_grads_t, target_info)
    del query_grads_t
    gc.collect()
    torch.cuda.empty_cache()

    base_mem_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"\n=== End-to-End output_token_influence: {label}, B={batch_size}, {dtype} "
        f"(model+query={base_mem_gb:.2f} GB) ==="
    )
    print(
        f"{'SeqLen':>8} | {'Eager ms':>10} | {'SDPA ms':>10} | {'Speedup':>8} | "
        f"{'Eager PeakGB':>12} | {'SDPA PeakGB':>11} | "
        f"{'ActMB(E/S)':>15} | {'MaxRelErr':>9}"
    )
    print("-" * 105)

    for s in seq_lens:
        x = torch.randint(1, vocab_size, (batch_size, s), device="cuda")
        y = x.clone()

        def run_step(x=x, y=y):
            return output_token_influence(model, x, y, dirs, cfg)

        try:
            model.config._attn_implementation = "sdpa"
            sdpa_ms, sdpa_act_mb = _time_fn(run_step, warmup=2, iters=5)
            sdpa_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            sdpa_rates, _ = run_step()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
                f"{s:8d} |        OOM |        OOM |      N/A |          OOM | "
                f"        OOM |             OOM |       N/A"
            )
            continue

        try:
            model.config._attn_implementation = "eager"
            eager_ms, eager_act_mb = _time_fn(run_step, warmup=2, iters=5)
            eager_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            eager_rates, _ = run_step()
            rel_err = (
                (sdpa_rates - eager_rates).abs().max()
                / eager_rates.abs().max().clamp_min(1e-8)
            ).item()
            eager_ms_s = f"{eager_ms:10.2f}"
            eager_peak_s = f"{eager_peak_gb:12.2f}"
            speedup = f"{eager_ms / sdpa_ms:7.2f}x"
            act_s = f"{eager_act_mb:6.0f}/{sdpa_act_mb:6.0f}"
            err_s = f"{rel_err:9.2e}"
            del eager_rates
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eager_ms_s = "       OOM"
            eager_peak_s = "         OOM"
            speedup = "     N/A"
            act_s = f"   OOM/{sdpa_act_mb:6.0f}"
            err_s = "      N/A"

        print(
            f"{s:8d} | {eager_ms_s} | {sdpa_ms:10.2f} | {speedup} | "
            f"{eager_peak_s} | {sdpa_peak_gb:11.2f} | {act_s:>15} | {err_s}"
        )
        del sdpa_rates
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 4096, 8192, 16384],
    )
    parser.add_argument(
        "--e2e-seq-lens",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--model-size", choices=list(MODEL_PRESETS), default="1b")
    parser.add_argument("--hf-model", type=str, default=None)
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    if not args.skip_micro:
        bench_attention(args.seq_lens, dtype)
    if not args.skip_e2e:
        bench_end_to_end(
            args.e2e_seq_lens,
            dtype,
            args.model_size,
            args.hf_model,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
