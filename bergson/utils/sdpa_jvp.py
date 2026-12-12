"""Fused Triton scaled dot-product attention with forward-mode derivatives (JVP).

PyTorch's fused SDPA backends (FlashAttention, cuDNN, memory-efficient) do not
implement forward-mode AD, forcing callers of ``torch.func.jvp`` or
``torch.autograd.forward_ad`` to fall back to eager O(S^2) attention. This
module provides O(S)-memory Triton kernels for SDPA and its exact JVP, a
reverse-mode ``backward`` delegating to native fused SDPA, and a
``TorchFunctionMode`` context manager that transparently intercepts
``torch.nn.functional.scaled_dot_product_attention``.
"""

from __future__ import annotations

# pyright: reportInvalidTypeForm=false
import math
import threading
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.overrides import TorchFunctionMode

triton: Any
tl: Any
try:
    import triton  # pyright: ignore[reportMissingImports]
    import triton.language as tl  # pyright: ignore[reportMissingImports]

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only builds without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_LOG2E = 1.4426950408889634
_MAX_HEAD_DIM = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_COMPATIBLE_ATTN_IMPLS = (None, "sdpa", "eager")
_BYPASS_STATE = threading.local()


@contextmanager
def _bypass_fused_sdpa():
    """Temporarily disable ``fused_sdpa_jvp`` interception on the current thread."""
    prev = getattr(_BYPASS_STATE, "active", False)
    _BYPASS_STATE.active = True
    try:
        yield
    finally:
        _BYPASS_STATE.active = prev


def check_sdpa_jvp_compatible(model: Any) -> None:
    """Raise if ``model`` uses an attention backend that bypasses SDPA JVP."""
    config = getattr(model, "config", None)
    attn_impl = getattr(config, "_attn_implementation", None)
    if attn_impl not in _COMPATIBLE_ATTN_IMPLS:
        raise ValueError(
            f"Forward-mode attention does not support "
            f"attn_implementation={attn_impl!r}; use 'sdpa' (default) or 'eager'."
        )


if _HAS_TRITON:

    @triton.jit
    def _fwd_step(
        q,
        m_i,
        l_i,
        acc_o,
        k_base,
        v_base,
        mask_base,
        sk_n,
        sk_d,
        sv_n,
        sv_d,
        sm_m,
        sm_n,
        offs_m,
        offs_dk,
        offs_dv,
        start_n,
        N_Q,
        N_KV,
        D_QK,
        D_V,
        sm_scale_log2e,
        BLOCK_N: tl.constexpr,
        CHECK_BOUNDS: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_IS_BOOL: tl.constexpr,
        IS_FP32: tl.constexpr,
        MASK_D_QK: tl.constexpr,
        MASK_D_V: tl.constexpr,
    ):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[:, None] * sk_n + offs_dk[None, :] * sk_d
        if CHECK_BOUNDS:
            n_in_bounds = offs_n < N_KV
            if MASK_D_QK:
                k = tl.load(
                    k_ptrs,
                    mask=n_in_bounds[:, None] & (offs_dk[None, :] < D_QK),
                    other=0.0,
                )
            else:
                k = tl.load(k_ptrs, mask=n_in_bounds[:, None], other=0.0)
        elif MASK_D_QK:
            k = tl.load(k_ptrs, mask=offs_dk[None, :] < D_QK, other=0.0)
        else:
            k = tl.load(k_ptrs)

        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            qk = tl.dot(q, tl.trans(k))
        qk = qk * sm_scale_log2e

        if (CHECK_BOUNDS or IS_CAUSAL) or HAS_MASK:
            valid = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_KV)
            if IS_CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            if HAS_MASK:
                m_ptrs = mask_base + offs_m[:, None] * sm_m + offs_n[None, :] * sm_n
                if MASK_IS_BOOL:
                    m_val = tl.load(m_ptrs, mask=valid, other=False)
                    valid = valid & (m_val != 0)
                    qk = tl.where(valid, qk, float("-inf"))
                else:
                    m_val = tl.load(m_ptrs, mask=valid, other=float("-inf")).to(
                        tl.float32
                    )
                    valid = valid & (m_val > float("-inf"))
                    qk = tl.where(valid, qk + m_val * 1.4426950408889634, float("-inf"))
            else:
                qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new > float("-inf"), tl.math.exp2(m_i - m_new), 1.0)
            p = tl.where(valid, tl.math.exp2(qk - m_new[:, None]), 0.0)
        else:
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_o = acc_o * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None] * sv_n + offs_dv[None, :] * sv_d
        if CHECK_BOUNDS:
            if MASK_D_V:
                v = tl.load(
                    v_ptrs,
                    mask=(offs_n[:, None] < N_KV) & (offs_dv[None, :] < D_V),
                    other=0.0,
                )
            else:
                v = tl.load(v_ptrs, mask=offs_n[:, None] < N_KV, other=0.0)
        elif MASK_D_V:
            v = tl.load(v_ptrs, mask=offs_dv[None, :] < D_V, other=0.0)
        else:
            v = tl.load(v_ptrs)

        if IS_FP32:
            acc_o += tl.dot(p, v, input_precision="ieee")
        else:
            acc_o += tl.dot(p.to(v.dtype), v)

        return m_new, l_i, acc_o

    @triton.jit
    def _sdpa_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Mask_ptr,
        O_ptr,
        L_ptr,
        sq_b,
        sq_h,
        sq_m,
        sq_d,
        sk_b,
        sk_h,
        sk_n,
        sk_d,
        sv_b,
        sv_h,
        sv_n,
        sv_d,
        sm_b,
        sm_h,
        sm_m,
        sm_n,
        so_b,
        so_h,
        so_m,
        so_d,
        sl_b,
        sl_h,
        sl_m,
        H_q,
        N_Q,
        N_KV,
        D_QK,
        D_V,
        sm_scale_log2e,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM_QK: tl.constexpr,
        HEAD_DIM_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_IS_BOOL: tl.constexpr,
        IS_FP32: tl.constexpr,
        MASK_D_QK: tl.constexpr,
        MASK_D_V: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_b = pid_bh // H_q
        off_h_q = pid_bh % H_q
        off_h_kv = off_h_q // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, HEAD_DIM_QK)
        offs_dv = tl.arange(0, HEAD_DIM_V)

        q_mask = (offs_m[:, None] < N_Q) & (offs_dk[None, :] < D_QK)
        q_ptrs = (
            Q_ptr
            + off_b * sq_b
            + off_h_q * sq_h
            + offs_m[:, None] * sq_m
            + offs_dk[None, :] * sq_d
        )
        q = tl.load(q_ptrs, mask=q_mask, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_o = tl.zeros([BLOCK_M, HEAD_DIM_V], dtype=tl.float32)

        end_n = tl.minimum(N_KV, (pid_m + 1) * BLOCK_M) if IS_CAUSAL else N_KV
        k_base = K_ptr + off_b * sk_b + off_h_kv * sk_h
        v_base = V_ptr + off_b * sv_b + off_h_kv * sv_h
        mask_base = Mask_ptr + off_b * sm_b + off_h_q * sm_h

        if HAS_MASK:
            for start_n in range(0, end_n, BLOCK_N):
                m_i, l_i, acc_o = _fwd_step(
                    q,
                    m_i,
                    l_i,
                    acc_o,
                    k_base,
                    v_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale_log2e,
                    BLOCK_N,
                    True,
                    IS_CAUSAL,
                    True,
                    MASK_IS_BOOL,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )
        else:
            full_n_blocks = (N_KV // BLOCK_N) * BLOCK_N
            lo_end = (
                tl.minimum(pid_m * BLOCK_M, full_n_blocks)
                if IS_CAUSAL
                else full_n_blocks
            )
            for start_n in range(0, lo_end, BLOCK_N):
                m_i, l_i, acc_o = _fwd_step(
                    q,
                    m_i,
                    l_i,
                    acc_o,
                    k_base,
                    v_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale_log2e,
                    BLOCK_N,
                    False,
                    False,
                    False,
                    False,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )
            for start_n in range(lo_end, end_n, BLOCK_N):
                m_i, l_i, acc_o = _fwd_step(
                    q,
                    m_i,
                    l_i,
                    acc_o,
                    k_base,
                    v_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale_log2e,
                    BLOCK_N,
                    True,
                    IS_CAUSAL,
                    False,
                    False,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )

        has_valid = l_i > 0.0
        inv_l = tl.where(has_valid, 1.0 / tl.where(has_valid, l_i, 1.0), 0.0)
        o = acc_o * inv_l[:, None]
        lse = tl.where(
            has_valid,
            m_i + tl.math.log2(tl.where(has_valid, l_i, 1.0)),
            0.0,
        )

        o_mask = (offs_m[:, None] < N_Q) & (offs_dv[None, :] < D_V)
        o_ptrs = (
            O_ptr
            + off_b * so_b
            + off_h_q * so_h
            + offs_m[:, None] * so_m
            + offs_dv[None, :] * so_d
        )
        tl.store(o_ptrs, o.to(O_ptr.dtype.element_ty), mask=o_mask)

        l_ptrs = L_ptr + off_b * sl_b + off_h_q * sl_h + offs_m * sl_m
        tl.store(l_ptrs, lse, mask=offs_m < N_Q)

    @triton.jit
    def _jvp_step(
        q,
        dq,
        lse,
        acc_do,
        acc_c,
        k_base,
        v_base,
        dk_base,
        dv_base,
        mask_base,
        sk_n,
        sk_d,
        sv_n,
        sv_d,
        sdk_n,
        sdk_d,
        sdv_n,
        sdv_d,
        sm_m,
        sm_n,
        offs_m,
        offs_dk,
        offs_dv,
        start_n,
        N_Q,
        N_KV,
        D_QK,
        D_V,
        sm_scale,
        sm_scale_log2e,
        BLOCK_N: tl.constexpr,
        CHECK_BOUNDS: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_IS_BOOL: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
        IS_FP16: tl.constexpr,
        IS_FP32: tl.constexpr,
        MASK_D_QK: tl.constexpr,
        MASK_D_V: tl.constexpr,
    ):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[:, None] * sk_n + offs_dk[None, :] * sk_d
        if CHECK_BOUNDS:
            n_in_bounds = offs_n < N_KV
            if MASK_D_QK:
                k = tl.load(
                    k_ptrs,
                    mask=n_in_bounds[:, None] & (offs_dk[None, :] < D_QK),
                    other=0.0,
                )
            else:
                k = tl.load(k_ptrs, mask=n_in_bounds[:, None], other=0.0)
        elif MASK_D_QK:
            k = tl.load(k_ptrs, mask=offs_dk[None, :] < D_QK, other=0.0)
        else:
            k = tl.load(k_ptrs)
        k_t = tl.trans(k)

        if IS_FP32:
            qk = tl.dot(q, k_t, input_precision="ieee")
        else:
            qk = tl.dot(q, k_t)
        qk = qk * sm_scale_log2e

        if (CHECK_BOUNDS or IS_CAUSAL) or HAS_MASK:
            valid = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_KV)
            if IS_CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            if HAS_MASK:
                m_ptrs = mask_base + offs_m[:, None] * sm_m + offs_n[None, :] * sm_n
                if MASK_IS_BOOL:
                    m_val = tl.load(m_ptrs, mask=valid, other=False)
                    valid = valid & (m_val != 0)
                else:
                    m_val = tl.load(m_ptrs, mask=valid, other=float("-inf")).to(
                        tl.float32
                    )
                    valid = valid & (m_val > float("-inf"))
                    qk = tl.where(valid, qk + m_val * 1.4426950408889634, float("-inf"))
            p = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
        else:
            p = tl.math.exp2(qk - lse[:, None])

        if HAS_DV:
            dv_ptrs = dv_base + offs_n[:, None] * sdv_n + offs_dv[None, :] * sdv_d
            if CHECK_BOUNDS:
                if MASK_D_V:
                    dv = tl.load(
                        dv_ptrs,
                        mask=(offs_n[:, None] < N_KV) & (offs_dv[None, :] < D_V),
                        other=0.0,
                    )
                else:
                    dv = tl.load(dv_ptrs, mask=offs_n[:, None] < N_KV, other=0.0)
            elif MASK_D_V:
                dv = tl.load(dv_ptrs, mask=offs_dv[None, :] < D_V, other=0.0)
            else:
                dv = tl.load(dv_ptrs)
            if IS_FP32:
                acc_do += tl.dot(p, dv, input_precision="ieee")
            else:
                acc_do += tl.dot(p.to(dv.dtype), dv)

        if HAS_DQ or HAS_DK:
            if HAS_DQ:
                if IS_FP32:
                    ds = tl.dot(dq, k_t, input_precision="ieee")
                else:
                    ds = tl.dot(dq, k_t)
            if HAS_DK:
                dk_ptrs = dk_base + offs_n[:, None] * sdk_n + offs_dk[None, :] * sdk_d
                if CHECK_BOUNDS:
                    if MASK_D_QK:
                        dk = tl.load(
                            dk_ptrs,
                            mask=(offs_n[:, None] < N_KV) & (offs_dk[None, :] < D_QK),
                            other=0.0,
                        )
                    else:
                        dk = tl.load(dk_ptrs, mask=offs_n[:, None] < N_KV, other=0.0)
                elif MASK_D_QK:
                    dk = tl.load(dk_ptrs, mask=offs_dk[None, :] < D_QK, other=0.0)
                else:
                    dk = tl.load(dk_ptrs)
                if IS_FP32:
                    ds_dk = tl.dot(q, tl.trans(dk), input_precision="ieee")
                else:
                    ds_dk = tl.dot(q, tl.trans(dk))
                if HAS_DQ:
                    ds = ds + ds_dk  # pyright: ignore[reportPossiblyUnboundVariable]
                else:
                    ds = ds_dk

            ds = ds * sm_scale  # pyright: ignore[reportPossiblyUnboundVariable]
            if (CHECK_BOUNDS or IS_CAUSAL) or HAS_MASK:
                dp_raw = tl.where(
                    valid, p * ds, 0.0  # pyright: ignore[reportPossiblyUnboundVariable]
                )
            else:
                dp_raw = p * ds
            acc_c += tl.sum(dp_raw, axis=1)

            v_ptrs = v_base + offs_n[:, None] * sv_n + offs_dv[None, :] * sv_d
            if CHECK_BOUNDS:
                if MASK_D_V:
                    v = tl.load(
                        v_ptrs,
                        mask=(offs_n[:, None] < N_KV) & (offs_dv[None, :] < D_V),
                        other=0.0,
                    )
                else:
                    v = tl.load(v_ptrs, mask=offs_n[:, None] < N_KV, other=0.0)
            elif MASK_D_V:
                v = tl.load(v_ptrs, mask=offs_dv[None, :] < D_V, other=0.0)
            else:
                v = tl.load(v_ptrs)

            if IS_FP32:
                acc_do += tl.dot(dp_raw, v, input_precision="ieee")
            elif IS_FP16:
                # Rescale per tile so arbitrary tangent magnitudes never
                # overflow or underflow fp16 before tensor-core matmul.
                tile_scale = tl.max(tl.abs(dp_raw))
                safe_scale = tl.where(tile_scale > 0.0, tile_scale, 1.0)
                dp_scaled = (dp_raw / safe_scale).to(v.dtype)
                acc_do += tl.dot(dp_scaled, v) * tile_scale
            else:
                acc_do += tl.dot(dp_raw.to(v.dtype), v)

        return acc_do, acc_c

    @triton.jit
    def _sdpa_jvp_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dQ_ptr,
        dK_ptr,
        dV_ptr,
        Mask_ptr,
        O_ptr,
        L_ptr,
        dO_ptr,
        sq_b,
        sq_h,
        sq_m,
        sq_d,
        sk_b,
        sk_h,
        sk_n,
        sk_d,
        sv_b,
        sv_h,
        sv_n,
        sv_d,
        sdq_b,
        sdq_h,
        sdq_m,
        sdq_d,
        sdk_b,
        sdk_h,
        sdk_n,
        sdk_d,
        sdv_b,
        sdv_h,
        sdv_n,
        sdv_d,
        sm_b,
        sm_h,
        sm_m,
        sm_n,
        so_b,
        so_h,
        so_m,
        so_d,
        sl_b,
        sl_h,
        sl_m,
        sdo_b,
        sdo_h,
        sdo_m,
        sdo_d,
        H_q,
        N_Q,
        N_KV,
        D_QK,
        D_V,
        sm_scale,
        sm_scale_log2e,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM_QK: tl.constexpr,
        HEAD_DIM_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_IS_BOOL: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
        IS_FP16: tl.constexpr,
        IS_FP32: tl.constexpr,
        MASK_D_QK: tl.constexpr,
        MASK_D_V: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_b = pid_bh // H_q
        off_h_q = pid_bh % H_q
        off_h_kv = off_h_q // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, HEAD_DIM_QK)
        offs_dv = tl.arange(0, HEAD_DIM_V)

        q_mask = (offs_m[:, None] < N_Q) & (offs_dk[None, :] < D_QK)
        q = tl.load(
            Q_ptr
            + off_b * sq_b
            + off_h_q * sq_h
            + offs_m[:, None] * sq_m
            + offs_dk[None, :] * sq_d,
            mask=q_mask,
            other=0.0,
        )
        if HAS_DQ:
            dq = tl.load(
                dQ_ptr
                + off_b * sdq_b
                + off_h_q * sdq_h
                + offs_m[:, None] * sdq_m
                + offs_dk[None, :] * sdq_d,
                mask=q_mask,
                other=0.0,
            )
        else:
            dq = q

        lse = tl.load(
            L_ptr + off_b * sl_b + off_h_q * sl_h + offs_m * sl_m,
            mask=offs_m < N_Q,
            other=0.0,
        )

        acc_do = tl.zeros([BLOCK_M, HEAD_DIM_V], dtype=tl.float32)
        acc_c = tl.zeros([BLOCK_M], dtype=tl.float32)

        end_n = tl.minimum(N_KV, (pid_m + 1) * BLOCK_M) if IS_CAUSAL else N_KV
        k_base = K_ptr + off_b * sk_b + off_h_kv * sk_h
        v_base = V_ptr + off_b * sv_b + off_h_kv * sv_h
        dk_base = dK_ptr + off_b * sdk_b + off_h_kv * sdk_h
        dv_base = dV_ptr + off_b * sdv_b + off_h_kv * sdv_h
        mask_base = Mask_ptr + off_b * sm_b + off_h_q * sm_h

        if HAS_MASK:
            for start_n in range(0, end_n, BLOCK_N):
                acc_do, acc_c = _jvp_step(
                    q,
                    dq,
                    lse,
                    acc_do,
                    acc_c,
                    k_base,
                    v_base,
                    dk_base,
                    dv_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sdk_n,
                    sdk_d,
                    sdv_n,
                    sdv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale,
                    sm_scale_log2e,
                    BLOCK_N,
                    True,
                    IS_CAUSAL,
                    True,
                    MASK_IS_BOOL,
                    HAS_DQ,
                    HAS_DK,
                    HAS_DV,
                    IS_FP16,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )
        else:
            full_n_blocks = (N_KV // BLOCK_N) * BLOCK_N
            lo_end = (
                tl.minimum(pid_m * BLOCK_M, full_n_blocks)
                if IS_CAUSAL
                else full_n_blocks
            )
            for start_n in range(0, lo_end, BLOCK_N):
                acc_do, acc_c = _jvp_step(
                    q,
                    dq,
                    lse,
                    acc_do,
                    acc_c,
                    k_base,
                    v_base,
                    dk_base,
                    dv_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sdk_n,
                    sdk_d,
                    sdv_n,
                    sdv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale,
                    sm_scale_log2e,
                    BLOCK_N,
                    False,
                    False,
                    False,
                    False,
                    HAS_DQ,
                    HAS_DK,
                    HAS_DV,
                    IS_FP16,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )
            for start_n in range(lo_end, end_n, BLOCK_N):
                acc_do, acc_c = _jvp_step(
                    q,
                    dq,
                    lse,
                    acc_do,
                    acc_c,
                    k_base,
                    v_base,
                    dk_base,
                    dv_base,
                    mask_base,
                    sk_n,
                    sk_d,
                    sv_n,
                    sv_d,
                    sdk_n,
                    sdk_d,
                    sdv_n,
                    sdv_d,
                    sm_m,
                    sm_n,
                    offs_m,
                    offs_dk,
                    offs_dv,
                    start_n,
                    N_Q,
                    N_KV,
                    D_QK,
                    D_V,
                    sm_scale,
                    sm_scale_log2e,
                    BLOCK_N,
                    True,
                    IS_CAUSAL,
                    False,
                    False,
                    HAS_DQ,
                    HAS_DK,
                    HAS_DV,
                    IS_FP16,
                    IS_FP32,
                    MASK_D_QK,
                    MASK_D_V,
                )

        o_mask = (offs_m[:, None] < N_Q) & (offs_dv[None, :] < D_V)
        if HAS_DQ or HAS_DK:
            o = tl.load(
                O_ptr
                + off_b * so_b
                + off_h_q * so_h
                + offs_m[:, None] * so_m
                + offs_dv[None, :] * so_d,
                mask=o_mask,
                other=0.0,
            ).to(tl.float32)
            do = acc_do - acc_c[:, None] * o
        else:
            do = acc_do

        do_ptrs = (
            dO_ptr
            + off_b * sdo_b
            + off_h_q * sdo_h
            + offs_m[:, None] * sdo_m
            + offs_dv[None, :] * sdo_d
        )
        tl.store(do_ptrs, do.to(dO_ptr.dtype.element_ty), mask=o_mask)


def _select_block_sizes(
    head_dim: int, is_fp32: bool, *, is_jvp: bool
) -> tuple[int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, num_warps, num_stages)`` for a head dim."""
    if head_dim <= 64:
        if is_fp32:
            return (32, 32, 4, 2)
        return (128, 32, 8, 2) if is_jvp else (128, 64, 4, 2)
    if head_dim <= 128:
        if is_fp32:
            return (32, 32, 4, 1)
        return (128, 32, 8, 2) if is_jvp else (128, 32, 4, 2)
    if is_fp32:
        return (16, 16, 4, 1)
    return (32, 32, 4, 2)


def _normalize_4d(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, tuple[int, ...]]:
    """Reshape arbitrary leading batch dimensions into ``[B, H, S, D]``."""
    orig_shape = q.shape[:-2]
    n_q, d_qk = q.shape[-2], q.shape[-1]
    n_kv, d_v = k.shape[-2], v.shape[-1]

    if q.ndim == 2:
        q4 = q.unsqueeze(0).unsqueeze(0)
        k4 = k.unsqueeze(0).unsqueeze(0)
        v4 = v.unsqueeze(0).unsqueeze(0)
        b, h_q = 1, 1
    elif q.ndim == 3:
        h_q = q.shape[0]
        q4 = q.unsqueeze(0)
        k4 = k.unsqueeze(0)
        v4 = v.unsqueeze(0)
        b = 1
    else:
        h_q = q.shape[-3]
        h_kv = k.shape[-3]
        b = math.prod(q.shape[:-3])
        q4 = q.reshape(b, h_q, n_q, d_qk)
        k4 = k.reshape(b, h_kv, n_kv, d_qk)
        v4 = v.reshape(b, h_kv, n_kv, d_v)

    if attn_mask is not None:
        target = (*orig_shape, n_q, n_kv) if q.ndim >= 3 else (n_q, n_kv)
        m = attn_mask.expand(target)
        m4 = m.reshape(b, h_q, n_q, n_kv)
    else:
        m4 = None

    return q4, k4, v4, m4, orig_shape


def _run_fwd_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> tuple[Tensor, Tensor]:
    q4, k4, v4, m4, orig_shape = _normalize_4d(q, k, v, attn_mask)
    b, h_q, n_q, d_qk = q4.shape
    _, h_kv, n_kv, d_v = v4.shape

    if h_q != h_kv and not enable_gqa:
        raise RuntimeError(
            f"Number of query heads ({h_q}) and key/value heads ({h_kv}) "
            "must match unless enable_gqa=True."
        )
    group_size = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d_qk)) if scale is None else float(scale)

    head_dim_qk = max(16, triton.next_power_of_2(d_qk))
    head_dim_v = max(16, triton.next_power_of_2(d_v))
    is_fp32 = q4.dtype == torch.float32
    block_m, block_n, num_warps, num_stages = _select_block_sizes(
        max(head_dim_qk, head_dim_v), is_fp32, is_jvp=False
    )

    out4 = torch.empty((b, h_q, n_q, d_v), device=q4.device, dtype=q4.dtype)
    lse4 = torch.empty((b, h_q, n_q), device=q4.device, dtype=torch.float32)

    has_mask = m4 is not None
    mask_is_bool = bool(has_mask and m4.dtype == torch.bool)
    mask_tensor = m4 if has_mask else q4
    sm_b, sm_h, sm_m, sm_n = m4.stride() if has_mask else (0, 0, 0, 0)

    grid = (triton.cdiv(n_q, block_m), b * h_q)
    _sdpa_fwd_kernel[grid](  # pyright: ignore[reportCallIssue]
        q4,
        k4,
        v4,
        mask_tensor,
        out4,
        lse4,
        *q4.stride(),
        *k4.stride(),
        *v4.stride(),
        sm_b,
        sm_h,
        sm_m,
        sm_n,
        *out4.stride(),
        *lse4.stride(),
        h_q,
        n_q,
        n_kv,
        d_qk,
        d_v,
        sm_scale * _LOG2E,
        GROUP_SIZE=group_size,
        HEAD_DIM_QK=head_dim_qk,
        HEAD_DIM_V=head_dim_v,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_CAUSAL=is_causal,
        HAS_MASK=has_mask,
        MASK_IS_BOOL=mask_is_bool,
        IS_FP32=is_fp32,
        MASK_D_QK=d_qk != head_dim_qk,
        MASK_D_V=d_v != head_dim_v,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out4.reshape(*orig_shape, n_q, d_v), lse4


def _run_jvp_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor | None,
    dk: Tensor | None,
    dv: Tensor | None,
    attn_mask: Tensor | None,
    out: Tensor,
    lse4: Tensor,
    is_causal: bool,
    scale: float | None,
) -> Tensor:
    q4, k4, v4, m4, orig_shape = _normalize_4d(q, k, v, attn_mask)
    b, h_q, n_q, d_qk = q4.shape
    _, h_kv, n_kv, d_v = v4.shape
    out4 = out.reshape(b, h_q, n_q, d_v)

    has_dq = dq is not None
    has_dk = dk is not None
    has_dv = dv is not None
    dq4 = dq.reshape(b, h_q, n_q, d_qk) if has_dq else q4
    dk4 = dk.reshape(b, h_kv, n_kv, d_qk) if has_dk else k4
    dv4 = dv.reshape(b, h_kv, n_kv, d_v) if has_dv else v4

    group_size = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d_qk)) if scale is None else float(scale)

    head_dim_qk = max(16, triton.next_power_of_2(d_qk))
    head_dim_v = max(16, triton.next_power_of_2(d_v))
    is_fp32 = q4.dtype == torch.float32
    is_fp16 = q4.dtype == torch.float16
    block_m, block_n, num_warps, num_stages = _select_block_sizes(
        max(head_dim_qk, head_dim_v), is_fp32, is_jvp=True
    )

    do4 = torch.empty((b, h_q, n_q, d_v), device=q4.device, dtype=q4.dtype)

    has_mask = m4 is not None
    mask_is_bool = bool(has_mask and m4.dtype == torch.bool)
    mask_tensor = m4 if has_mask else q4
    sm_b, sm_h, sm_m, sm_n = m4.stride() if has_mask else (0, 0, 0, 0)

    grid = (triton.cdiv(n_q, block_m), b * h_q)
    _sdpa_jvp_kernel[grid](  # pyright: ignore[reportCallIssue]
        q4,
        k4,
        v4,
        dq4,
        dk4,
        dv4,
        mask_tensor,
        out4,
        lse4,
        do4,
        *q4.stride(),
        *k4.stride(),
        *v4.stride(),
        *dq4.stride(),
        *dk4.stride(),
        *dv4.stride(),
        sm_b,
        sm_h,
        sm_m,
        sm_n,
        *out4.stride(),
        *lse4.stride(),
        *do4.stride(),
        h_q,
        n_q,
        n_kv,
        d_qk,
        d_v,
        sm_scale,
        sm_scale * _LOG2E,
        GROUP_SIZE=group_size,
        HEAD_DIM_QK=head_dim_qk,
        HEAD_DIM_V=head_dim_v,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_CAUSAL=is_causal,
        HAS_MASK=has_mask,
        MASK_IS_BOOL=mask_is_bool,
        HAS_DQ=has_dq,
        HAS_DK=has_dk,
        HAS_DV=has_dv,
        IS_FP16=is_fp16,
        IS_FP32=is_fp32,
        MASK_D_QK=d_qk != head_dim_qk,
        MASK_D_V=d_v != head_dim_v,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return do4.reshape(*orig_shape, n_q, d_v)


@torch.library.custom_op("bergson::sdpa_fwd", mutates_args=())
def _sdpa_fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> tuple[Tensor, Tensor]:
    return _run_fwd_triton(q, k, v, attn_mask, is_causal, scale, enable_gqa)


@_sdpa_fwd_op.register_fake
def _sdpa_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> tuple[Tensor, Tensor]:
    orig_shape = q.shape[:-2]
    n_q = q.shape[-2]
    d_v = v.shape[-1]
    h_q = 1 if q.ndim == 2 else q.shape[-3]
    b = 1 if q.ndim <= 3 else math.prod(q.shape[:-3])
    out = q.new_empty((*orig_shape, n_q, d_v))
    lse = q.new_empty((b, h_q, n_q), dtype=torch.float32)
    return out, lse


@torch.library.custom_op("bergson::sdpa_jvp", mutates_args=())
def _sdpa_jvp_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor | None,
    dk: Tensor | None,
    dv: Tensor | None,
    attn_mask: Tensor | None,
    out: Tensor,
    lse4: Tensor,
    is_causal: bool,
    scale: float | None,
) -> Tensor:
    return _run_jvp_triton(q, k, v, dq, dk, dv, attn_mask, out, lse4, is_causal, scale)


@_sdpa_jvp_op.register_fake
def _sdpa_jvp_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor | None,
    dk: Tensor | None,
    dv: Tensor | None,
    attn_mask: Tensor | None,
    out: Tensor,
    lse4: Tensor,
    is_causal: bool,
    scale: float | None,
) -> Tensor:
    return torch.empty_like(out)


def _math_sdpa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    """Reference SDPA built from standard PyTorch ops that natively support JVP."""
    if is_causal and attn_mask is not None:
        raise RuntimeError("Explicit attn_mask should not be set when is_causal=True.")

    l_len, s_len = query.shape[-2], key.shape[-2]
    sm_scale = (1.0 / math.sqrt(query.shape[-1])) if scale is None else float(scale)

    if enable_gqa and key.shape[-3] != query.shape[-3]:
        repeat = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(repeat, dim=-3)
        value = value.repeat_interleave(repeat, dim=-3)

    scores = torch.matmul(query, key.transpose(-2, -1)) * sm_scale

    if is_causal:
        causal = torch.ones((l_len, s_len), dtype=torch.bool, device=query.device).tril(
            diagonal=0
        )
        scores = scores.masked_fill(~causal, float("-inf"))
        all_masked = ~causal.any(dim=-1, keepdim=True)
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
            all_masked = ~attn_mask.any(dim=-1, keepdim=True)
        else:
            scores = scores + attn_mask.to(scores.dtype)
            all_masked = (attn_mask == float("-inf")).all(dim=-1, keepdim=True)
    else:
        all_masked = None

    if all_masked is not None:
        # Avoid softmax(all -inf) which produces NaN in both primal and JVP.
        scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        attn_weight = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weight = torch.where(
            all_masked, torch.zeros_like(attn_weight), attn_weight
        )
    else:
        attn_weight = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)

    if dropout_p > 0.0:
        attn_weight = F.dropout(attn_weight, p=dropout_p)

    return torch.matmul(attn_weight, value)


class _FusedSDPAJVP(torch.autograd.Function):
    """Autograd Function pairing Triton flash forward/JVP with native SDPA backward."""

    @staticmethod
    def forward(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attn_mask: Tensor | None,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
    ) -> tuple[Tensor, Tensor]:
        return _sdpa_fwd_op(q, k, v, attn_mask, is_causal, scale, enable_gqa)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]):
        q, k, v, attn_mask, is_causal, scale, enable_gqa = inputs
        out, lse = output
        ctx.mark_non_differentiable(lse)
        ctx.has_mask = attn_mask is not None
        if attn_mask is not None:
            ctx.save_for_forward(q, k, v, out, lse, attn_mask)
            ctx.save_for_backward(q, k, v, attn_mask)
        else:
            ctx.save_for_forward(q, k, v, out, lse)
            ctx.save_for_backward(q, k, v)
        ctx.is_causal = is_causal
        ctx.scale = scale
        ctx.enable_gqa = enable_gqa

    @staticmethod
    def jvp(  # type: ignore[override]
        ctx: Any,
        dq: Tensor | None,
        dk: Tensor | None,
        dv: Tensor | None,
        d_mask: Tensor | None,
        _d_causal: Any,
        _d_scale: Any,
        _d_gqa: Any,
    ) -> tuple[Tensor | None, None]:
        if dq is None and dk is None and dv is None and d_mask is None:
            return None, None
        saved = ctx.saved_for_forward
        if ctx.has_mask:
            q, k, v, out, lse, attn_mask = saved
        else:
            q, k, v, out, lse = saved
            attn_mask = None
        if d_mask is not None:
            # Rare case where the attention bias itself depends on weights.
            jvp_res = torch.func.jvp(
                lambda q_, k_, v_, m_: _math_sdpa(
                    q_,
                    k_,
                    v_,
                    attn_mask=m_,
                    is_causal=ctx.is_causal,
                    scale=ctx.scale,
                    enable_gqa=ctx.enable_gqa,
                ),
                (q, k, v, attn_mask),
                (
                    torch.zeros_like(q) if dq is None else dq,
                    torch.zeros_like(k) if dk is None else dk,
                    torch.zeros_like(v) if dv is None else dv,
                    d_mask,
                ),
            )
            return jvp_res[1], None
        d_out = _sdpa_jvp_op(
            q, k, v, dq, dk, dv, attn_mask, out, lse, ctx.is_causal, ctx.scale
        )
        return d_out, None

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor, _grad_lse: Any):  # type: ignore[override]
        saved = ctx.saved_tensors
        if ctx.has_mask:
            q, k, v, attn_mask = saved
        else:
            q, k, v = saved
            attn_mask = None

        needs = ctx.needs_input_grad
        q_ = q.detach().requires_grad_(needs[0])
        k_ = k.detach().requires_grad_(needs[1])
        v_ = v.detach().requires_grad_(needs[2])
        m_ = (
            attn_mask.detach().requires_grad_(needs[3])
            if attn_mask is not None and attn_mask.is_floating_point()
            else attn_mask
        )

        # Delegate VJP to native PyTorch SDPA (FlashAttention / cuDNN / math).
        with torch.enable_grad(), _bypass_fused_sdpa():
            out = F.scaled_dot_product_attention(
                q_,
                k_,
                v_,
                attn_mask=m_,
                dropout_p=0.0,
                is_causal=ctx.is_causal,
                scale=ctx.scale,
                enable_gqa=ctx.enable_gqa,
            )
            candidates = (q_, k_, v_, m_)
            active_idx: list[int] = []
            active_tensors: list[Tensor] = []
            for i, t in enumerate(candidates):
                if isinstance(t, Tensor) and t.requires_grad:
                    active_idx.append(i)
                    active_tensors.append(t)
            grads_active = (
                torch.autograd.grad(out, active_tensors, grad_out)
                if active_tensors
                else ()
            )

        grads: list[Tensor | None] = [None, None, None, None]
        for idx, g in zip(active_idx, grads_active):
            grads[idx] = g
        return grads[0], grads[1], grads[2], grads[3], None, None, None


def _can_use_triton(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None,
    dropout_p: float,
    is_causal: bool,
) -> bool:
    if not _HAS_TRITON:
        return False
    if not query.is_cuda or not key.is_cuda or not value.is_cuda:
        return False
    if query.is_nested or key.is_nested or value.is_nested:
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if dropout_p != 0.0:
        return False
    if is_causal and attn_mask is not None:
        return False
    if max(query.shape[-1], value.shape[-1]) > _MAX_HEAD_DIM:
        return False
    if attn_mask is not None and not attn_mask.is_cuda:
        return False
    return True


def fused_scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    *,
    use_triton: bool = True,
) -> Tensor:
    """Drop-in SDPA supporting forward-mode AD via Triton (or math fallback)."""
    if use_triton and _can_use_triton(
        query, key, value, attn_mask, dropout_p, is_causal
    ):
        result = _FusedSDPAJVP.apply(
            query, key, value, attn_mask, is_causal, scale, enable_gqa
        )
        assert result is not None
        return result[0]
    return _math_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


class fused_sdpa_jvp(TorchFunctionMode):
    """Intercept ``F.scaled_dot_product_attention`` to enable fused JVP.

    On CUDA with supported dtypes and ``dropout_p=0``, dispatches to the
    O(S)-memory Triton SDPA forward + JVP kernels. Falls back to math SDPA on
    CPU, ``float64``, nonzero dropout, or when ``use_triton=False``.
    """

    def __init__(self, *, use_triton: bool = True):
        super().__init__()
        self.use_triton = use_triton

    def __torch_function__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func is F.scaled_dot_product_attention and not getattr(
            _BYPASS_STATE, "active", False
        ):
            kw = {} if kwargs is None else dict(kwargs)
            return fused_scaled_dot_product_attention(
                *args, **kw, use_triton=self.use_triton
            )
        return func(*args, **(kwargs or {}))
