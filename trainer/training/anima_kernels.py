"""Custom SM89+ (RTX 4090 / Ada Lovelace and newer) Triton kernels for Anima DiT training.

All Triton ops are registered via ``torch.library.triton_op`` (built on
``torch.library.custom_op`` with automatic FakeTensor tracing + ``register_autograd``
and zero-Python-overhead Inductor lowering) so ``torch.compile(fullgraph=True, dynamic=True)``
compiles forward and backward with ZERO graph breaks and near-zero launch latency.

Kernels provided (all with exact PyTorch fallbacks on CPU / Windows / <SM89 / non-Triton):
  1. ``anima_flash_cross_attn`` — Exact Zero-Pad-Folded Triton Flash Cross-Attention
     supporting 4D batched, 3D packed varlen, and mixed 4D Q + 3D packed KV with
     per-sample ``pad_counts`` folded analytically into online softmax (zero approximation,
     zero memory reads for zero-padded tokens, deterministic zero-atomic Split-Q backward).
  2. ``anima_qk_rmsnorm_rope3d`` — Fused QK head-wise RMSNorm + 3D split-half VideoRoPE
     matching Forge Neo ``ck.rms_rope_split_half`` (single launch for Q+K, compact
     ``(S, D//2)`` cos/sin tables, exact autograd for ``dq, dk, dq_weight, dk_weight``).
  3. ``anima_qk_rmsnorm`` — Single-launch fused QK head-wise RMSNorm supporting
     asymmetric sequence lengths (``L_q != L_kv``) for cross-attention.
  4. ``anima_adaln_layernorm`` — Fused ``LayerNorm(elementwise_affine=False)`` + AdaLN
     ``(1 + scale) * LN(x) + shift`` with FP32 variance accumulation and batched,
     per-token, or compact ``sample_ids`` packed broadcast.
  5. ``anima_res_gate`` — Fused ``x + gate * out`` with single-pass ``dout`` + ``dgate``
     backward and zero-copy ``dx`` pass-through.

Environment controls:
  - ``BLUFLOW_ANIMA_KERNELS=0`` (or ``BLUFLOW_SM89_KERNELS=0``): disable Triton kernels
    and force exact PyTorch fallbacks.
  - ``BLUFLOW_ANIMA_KERNELS=1``: enable Triton kernels on SM 8.0+ CUDA GPUs with Triton
    (SM < 8.0 falls back to exact PyTorch implementations to respect Turing's 64 KB SMEM limit).
"""
from __future__ import annotations

import os
from typing import Optional
import warnings

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    triton_op = None
    wrap_triton = None
    _HAS_TRITON = False


_LOG2E: float = 1.4426950408889634

# Per-kernel default enable flags (calibrated empirically on RTX 4090 vs torch.compile).
# Dense batched res_gate is left on compiled PyTorch by default because Inductor already
# hits peak 966 GB/s HBM bandwidth (0.80x-1.01x for Triton) and can fuse with neighbors;
# compact packed sample_ids res_gate wins (1.04x-1.09x + avoids gathering (1,N,D)).
_ENABLE_FLASH_CROSS_ATTN: bool = True
_ENABLE_QK_RMSNORM_ROPE3D: bool = True
_ENABLE_QK_RMSNORM: bool = True
_ENABLE_ADALN_LAYERNORM: bool = True
_ENABLE_RES_GATE_DENSE: bool = False
_ENABLE_RES_GATE_PACKED: bool = True


def _require_triton() -> None:
    if not _HAS_TRITON:
        raise RuntimeError("Anima SM89+ Triton kernels require Triton to be installed")


def _triton_jit(fn):
    if _HAS_TRITON:
        return triton.jit(fn)

    def _unavailable(*_args, **_kwargs):
        _require_triton()

    return _unavailable


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


_SM_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SM89_PLUS_CACHE: dict[int, bool] = {}
_WARNED_SM_LT_80: set[int] = set()


def _device_capability(device_index: int) -> tuple[int, int]:
    cap = _SM_CAP_CACHE.get(device_index)
    if cap is None:
        cap = torch.cuda.get_device_capability(device_index)
        _SM_CAP_CACHE[device_index] = cap
        _SM89_PLUS_CACHE[device_index] = cap >= (8, 9)
    return cap


def _is_sm89_plus(device_index: int) -> bool:
    cached = _SM89_PLUS_CACHE.get(device_index)
    if cached is None:
        cached = _device_capability(device_index) >= (8, 9)
        _SM89_PLUS_CACHE[device_index] = cached
    return cached


def warmup_anima_kernels_cache(device: torch.device) -> None:
    """Populate SM capability cache outside ``torch.compile`` tracing."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        _device_capability(idx)


def anima_kernels_enabled(device: torch.device) -> bool:
    """Return True when SM89+ (or forced SM80+) Triton kernels should be used for ``device``."""
    if not _HAS_TRITON or device.type != "cuda":
        return False
    from .custom_kernels import is_builtin_disabled

    if is_builtin_disabled("anima_kernels"):
        return False
    flag = os.environ.get("BLUFLOW_ANIMA_KERNELS", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _device_capability(idx)
    if flag in ("1", "true", "on", "yes"):
        if cap < (8, 0):
            if idx not in _WARNED_SM_LT_80:
                _WARNED_SM_LT_80.add(idx)
                warnings.warn(
                    f"BLUFLOW_ANIMA_KERNELS=1 ignored on cuda:{idx} (SM {cap[0]}.{cap[1]} < 8.0): "
                    "Anima Flash Cross-Attention Triton kernels require >= 96 KB shared memory "
                    "(SM 8.0+); falling back to exact PyTorch implementations.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return False
        return True
    sm89_flag = os.environ.get("BLUFLOW_SM89_KERNELS", "").strip().lower()
    if sm89_flag in ("0", "false", "off", "no"):
        return False
    return _is_sm89_plus(idx)


def _kernel_enabled(device: torch.device, default_flag: bool) -> bool:
    if not anima_kernels_enabled(device):
        return False
    if default_flag:
        return True
    force = os.environ.get("BLUFLOW_ANIMA_FORCE_TRITON", "").strip().lower()
    return force in ("1", "true", "on", "yes")


def _flatten_attn_tensor(t: torch.Tensor) -> torch.Tensor:
    """View 4D (B, L, H, D) or 3D (N, H, D) as 3D (total, H, D) with unit last stride."""
    if t.ndim == 4:
        if t.stride(-1) != 1 or t.stride(0) != t.shape[1] * t.stride(1):
            t = t.contiguous()
        return t.reshape(-1, t.shape[2], t.shape[3])
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t


# ============================================================================
# 1. Exact Zero-Pad-Folded Triton Flash Cross-Attention
# ============================================================================

@_triton_jit
def _flash_cross_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    lse_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    pad_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_vm,
    stride_vh,
    stride_om,
    stride_oh,
    total_q,
    fixed_lq,
    fixed_lkv,
    pad_scalar,
    qk_scale,
    H: tl.constexpr,
    D: tl.constexpr,
    IS_VARLEN_Q: tl.constexpr,
    IS_VARLEN_KV: tl.constexpr,
    HAS_PAD_TENSOR: tl.constexpr,
    IS_FP32: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    if IS_VARLEN_Q:
        q_start = tl.load(cu_q_ptr + b).to(tl.int64)
        q_end = tl.load(cu_q_ptr + b + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)
    else:
        q_len = fixed_lq
        q_start = b.to(tl.int64) * fixed_lq

    start_m = pid_m * BLOCK_M
    if start_m >= q_len:
        return

    if IS_VARLEN_KV:
        kv_start = tl.load(cu_kv_ptr + b).to(tl.int64)
        kv_end = tl.load(cu_kv_ptr + b + 1).to(tl.int64)
        kv_len = (kv_end - kv_start).to(tl.int32)
    else:
        kv_len = fixed_lkv
        kv_start = b.to(tl.int64) * fixed_lkv

    if HAS_PAD_TENSOR:
        pad_c = tl.maximum(tl.load(pad_ptr + b).to(tl.int32), 0)
    else:
        pad_c = tl.maximum(pad_scalar, 0)

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < q_len
    d_mask = offs_d < D

    q_ptrs = (
        q_ptr
        + (q_start + offs_m[:, None].to(tl.int64)) * stride_qm
        + h.to(tl.int64) * stride_qh
        + offs_d[None, :]
    )
    if EVEN_D:
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

    # Analytically fold `pad_c` virtual zero tokens (k=0, v=0 => logit=0, exp2(0)=1)
    # directly into the initial online softmax state (exact, overflow-free).
    pad_f = pad_c.to(tl.float32)
    m_init = tl.where(pad_c > 0, 0.0, float("-inf"))
    l_init = tl.where(pad_c > 0, pad_f, 0.0)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + m_init
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + l_init
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    k_base = k_ptr + kv_start * stride_km + h.to(tl.int64) * stride_kh
    v_base = v_ptr + kv_start * stride_vm + h.to(tl.int64) * stride_vh

    # Full tiles: zero masking overhead in inner loop
    n_full = (kv_len // BLOCK_N) * BLOCK_N
    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_km + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_ptrs)
        else:
            k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)

        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        else:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_vm + offs_d[None, :]
        if EVEN_D:
            v = tl.load(v_ptrs)
        else:
            v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

        if IS_FP32:
            acc = tl.dot(p, v, acc, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
        m_i = m_new

    # Optional single masked tail tile
    if n_full < kv_len:
        offs_n = n_full + tl.arange(0, BLOCK_N)
        n_mask = offs_n < kv_len
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_km + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        else:
            k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        else:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_vm + offs_d[None, :]
        if EVEN_D:
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        else:
            v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        if IS_FP32:
            acc = tl.dot(p, v, acc, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o = acc * inv_l[:, None]
    if IS_FP32:
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    else:
        lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))

    o_ptrs = (
        out_ptr
        + (q_start + offs_m[:, None].to(tl.int64)) * stride_om
        + h.to(tl.int64) * stride_oh
        + offs_d[None, :]
    )
    if EVEN_D:
        tl.store(o_ptrs, o.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
    else:
        tl.store(o_ptrs, o.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])

    lse_ptrs = lse_ptr + h.to(tl.int64) * total_q + q_start + offs_m.to(tl.int64)
    tl.store(lse_ptrs, lse, mask=m_mask)


@_triton_jit
def _flash_cross_attn_bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    delta_ptr,
    stride_om,
    stride_oh,
    stride_dom,
    stride_doh,
    total_q,
    D: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < total_q
    d_mask = offs_d < D

    o_ptrs = o_ptr + offs_m[:, None].to(tl.int64) * stride_om + h * stride_oh + offs_d[None, :]
    do_ptrs = do_ptr + offs_m[:, None].to(tl.int64) * stride_dom + h * stride_doh + offs_d[None, :]
    if EVEN_D:
        o = tl.load(o_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    else:
        mask_2d = m_mask[:, None] & d_mask[None, :]
        o = tl.load(o_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + h * total_q + offs_m.to(tl.int64), delta, mask=m_mask)


@_triton_jit
def _flash_cross_attn_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_vm,
    stride_vh,
    stride_dom,
    stride_doh,
    stride_dqm,
    stride_dqh,
    total_q,
    fixed_lq,
    fixed_lkv,
    sm_scale,
    qk_scale,
    H: tl.constexpr,
    D: tl.constexpr,
    IS_VARLEN_Q: tl.constexpr,
    IS_VARLEN_KV: tl.constexpr,
    IS_FP32: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    if IS_VARLEN_Q:
        q_start = tl.load(cu_q_ptr + b).to(tl.int64)
        q_end = tl.load(cu_q_ptr + b + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)
    else:
        q_len = fixed_lq
        q_start = b.to(tl.int64) * fixed_lq

    start_m = pid_m * BLOCK_M
    if start_m >= q_len:
        return

    if IS_VARLEN_KV:
        kv_start = tl.load(cu_kv_ptr + b).to(tl.int64)
        kv_end = tl.load(cu_kv_ptr + b + 1).to(tl.int64)
        kv_len = (kv_end - kv_start).to(tl.int32)
    else:
        kv_len = fixed_lkv
        kv_start = b.to(tl.int64) * fixed_lkv

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < q_len
    d_mask = offs_d < D

    q_idx = q_start + offs_m[:, None].to(tl.int64)
    q_ptrs = q_ptr + q_idx * stride_qm + h.to(tl.int64) * stride_qh + offs_d[None, :]
    do_ptrs = do_ptr + q_idx * stride_dom + h.to(tl.int64) * stride_doh + offs_d[None, :]
    if EVEN_D:
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        mask_2d = m_mask[:, None] & d_mask[None, :]
        q = tl.load(q_ptrs, mask=mask_2d, other=0.0)
        do = tl.load(do_ptrs, mask=mask_2d, other=0.0)

    stat_offs = h.to(tl.int64) * total_q + q_start + offs_m.to(tl.int64)
    lse = tl.load(lse_ptr + stat_offs, mask=m_mask, other=0.0)
    di = tl.load(delta_ptr + stat_offs, mask=m_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    k_base = k_ptr + kv_start * stride_km + h.to(tl.int64) * stride_kh
    v_base = v_ptr + kv_start * stride_vm + h.to(tl.int64) * stride_vh

    n_full = (kv_len // BLOCK_N) * BLOCK_N
    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_km + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_vm + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        else:
            k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            p = tl.math.exp2(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
            ds = p * (dp - di[:, None])
            dq = tl.dot(ds, k, dq, input_precision="ieee", out_dtype=tl.float32)
        else:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            p = tl.exp2(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            ds = p * (dp - di[:, None])
            dq = tl.dot(ds.to(k.dtype), k, dq, out_dtype=tl.float32)

    if n_full < kv_len:
        offs_n = n_full + tl.arange(0, BLOCK_N)
        n_mask = offs_n < kv_len
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_km + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_vm + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        else:
            mask_kd = n_mask[:, None] & d_mask[None, :]
            k = tl.load(k_ptrs, mask=mask_kd, other=0.0)
            v = tl.load(v_ptrs, mask=mask_kd, other=0.0)

        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            p = tl.where(n_mask[None, :], tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
            ds = p * (dp - di[:, None])
            dq = tl.dot(ds, k, dq, input_precision="ieee", out_dtype=tl.float32)
        else:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            p = tl.where(n_mask[None, :], tl.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            ds = p * (dp - di[:, None])
            dq = tl.dot(ds.to(k.dtype), k, dq, out_dtype=tl.float32)

    dq = dq * sm_scale
    dq_ptrs = dq_ptr + q_idx * stride_dqm + h.to(tl.int64) * stride_dqh + offs_d[None, :]
    if EVEN_D:
        tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=m_mask[:, None])
    else:
        tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])


@_triton_jit
def _flash_cross_attn_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_vm,
    stride_vh,
    stride_dom,
    stride_doh,
    stride_dks,
    stride_dkm,
    stride_dkh,
    stride_dvs,
    stride_dvm,
    stride_dvh,
    total_q,
    fixed_lq,
    fixed_lkv,
    sm_scale,
    qk_scale,
    num_splits,
    H: tl.constexpr,
    D: tl.constexpr,
    IS_VARLEN_Q: tl.constexpr,
    IS_VARLEN_KV: tl.constexpr,
    IS_FP32: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    split_id = tl.program_id(2)
    b = bh // H
    h = bh % H

    if IS_VARLEN_KV:
        kv_start = tl.load(cu_kv_ptr + b).to(tl.int64)
        kv_end = tl.load(cu_kv_ptr + b + 1).to(tl.int64)
        kv_len = (kv_end - kv_start).to(tl.int32)
    else:
        kv_len = fixed_lkv
        kv_start = b.to(tl.int64) * fixed_lkv

    start_n = pid_n * BLOCK_N
    if start_n >= kv_len:
        return

    if IS_VARLEN_Q:
        q_start = tl.load(cu_q_ptr + b).to(tl.int64)
        q_end = tl.load(cu_q_ptr + b + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)
    else:
        q_len = fixed_lq
        q_start = b.to(tl.int64) * fixed_lq

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < kv_len
    d_mask = offs_d < D

    kv_idx = kv_start + offs_n[:, None].to(tl.int64)
    k_ptrs = k_ptr + kv_idx * stride_km + h.to(tl.int64) * stride_kh + offs_d[None, :]
    v_ptrs = v_ptr + kv_idx * stride_vm + h.to(tl.int64) * stride_vh + offs_d[None, :]
    if EVEN_D:
        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
    else:
        mask_nd = n_mask[:, None] & d_mask[None, :]
        k = tl.load(k_ptrs, mask=mask_nd, other=0.0)
        v = tl.load(v_ptrs, mask=mask_nd, other=0.0)

    q_tiles_total = tl.cdiv(q_len, BLOCK_M)
    tiles_per_split = tl.cdiv(q_tiles_total, num_splits)
    tile_start = split_id * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, q_tiles_total)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    q_base = q_ptr + q_start * stride_qm + h.to(tl.int64) * stride_qh
    do_base = do_ptr + q_start * stride_dom + h.to(tl.int64) * stride_doh
    stat_base = h.to(tl.int64) * total_q + q_start

    full_tiles = q_len // BLOCK_M
    full_end = tl.minimum(tile_end, full_tiles)

    for tile_m in range(tile_start, full_end):
        offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        q_ptrs = q_base + offs_m[:, None].to(tl.int64) * stride_qm + offs_d[None, :]
        do_ptrs = do_base + offs_m[:, None].to(tl.int64) * stride_dom + offs_d[None, :]
        if EVEN_D:
            q = tl.load(q_ptrs)
            do = tl.load(do_ptrs)
        else:
            q = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0)
            do = tl.load(do_ptrs, mask=d_mask[None, :], other=0.0)

        lse = tl.load(lse_ptr + stat_base + offs_m.to(tl.int64))
        di = tl.load(delta_ptr + stat_base + offs_m.to(tl.int64))

        if IS_FP32:
            qk = tl.dot(k, tl.trans(q), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            p = tl.math.exp2(qk - lse[None, :])
            dv = tl.dot(p, do, dv, input_precision="ieee", out_dtype=tl.float32)
            dp = tl.dot(v, tl.trans(do), input_precision="ieee", out_dtype=tl.float32)
            ds = p * (dp - di[None, :])
            dk = tl.dot(ds, q, dk, input_precision="ieee", out_dtype=tl.float32)
        else:
            qk = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale
            p = tl.exp2(qk - lse[None, :])
            dv = tl.dot(p.to(do.dtype), do, dv, out_dtype=tl.float32)
            dp = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            ds = p * (dp - di[None, :])
            dk = tl.dot(ds.to(q.dtype), q, dk, out_dtype=tl.float32)

    if full_end < tile_end:
        offs_m = full_end * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < q_len
        q_ptrs = q_base + offs_m[:, None].to(tl.int64) * stride_qm + offs_d[None, :]
        do_ptrs = do_base + offs_m[:, None].to(tl.int64) * stride_dom + offs_d[None, :]
        if EVEN_D:
            q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
            do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)
        else:
            mask_md = m_mask[:, None] & d_mask[None, :]
            q = tl.load(q_ptrs, mask=mask_md, other=0.0)
            do = tl.load(do_ptrs, mask=mask_md, other=0.0)

        lse = tl.load(lse_ptr + stat_base + offs_m.to(tl.int64), mask=m_mask, other=0.0)
        di = tl.load(delta_ptr + stat_base + offs_m.to(tl.int64), mask=m_mask, other=0.0)

        if IS_FP32:
            qk = tl.dot(k, tl.trans(q), input_precision="ieee", out_dtype=tl.float32) * qk_scale
            p = tl.where(m_mask[None, :], tl.math.exp2(qk - lse[None, :]), 0.0)
            dv = tl.dot(p, do, dv, input_precision="ieee", out_dtype=tl.float32)
            dp = tl.dot(v, tl.trans(do), input_precision="ieee", out_dtype=tl.float32)
            ds = p * (dp - di[None, :])
            dk = tl.dot(ds, q, dk, input_precision="ieee", out_dtype=tl.float32)
        else:
            qk = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale
            p = tl.where(m_mask[None, :], tl.exp2(qk - lse[None, :]), 0.0)
            dv = tl.dot(p.to(do.dtype), do, dv, out_dtype=tl.float32)
            dp = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            ds = p * (dp - di[None, :])
            dk = tl.dot(ds.to(q.dtype), q, dk, out_dtype=tl.float32)

    dk = dk * sm_scale
    s64 = split_id.to(tl.int64)
    dk_ptrs = dk_ptr + s64 * stride_dks + kv_idx * stride_dkm + h.to(tl.int64) * stride_dkh + offs_d[None, :]
    dv_ptrs = dv_ptr + s64 * stride_dvs + kv_idx * stride_dvm + h.to(tl.int64) * stride_dvh + offs_d[None, :]
    if EVEN_D:
        tl.store(dk_ptrs, dk.to(dk_ptr.dtype.element_ty), mask=n_mask[:, None])
        tl.store(dv_ptrs, dv.to(dv_ptr.dtype.element_ty), mask=n_mask[:, None])
    else:
        mask_nd = n_mask[:, None] & d_mask[None, :]
        tl.store(dk_ptrs, dk.to(dk_ptr.dtype.element_ty), mask=mask_nd)
        tl.store(dv_ptrs, dv.to(dv_ptr.dtype.element_ty), mask=mask_nd)


@_triton_jit
def _reduce_split_pair_kernel(
    p1_ptr,
    p2_ptr,
    o1_ptr,
    o2_ptr,
    num_splits,
    numel_per_split,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
    mask = offs < numel_per_split
    acc1 = tl.zeros([BLOCK_E], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_E], dtype=tl.float32)
    stride = tl.full((), 1, dtype=tl.int64) * numel_per_split
    for s in range(0, num_splits):
        base = s * stride + offs
        acc1 += tl.load(p1_ptr + base, mask=mask, other=0.0)
        acc2 += tl.load(p2_ptr + base, mask=mask, other=0.0)
    tl.store(o1_ptr + offs, acc1.to(o1_ptr.dtype.element_ty), mask=mask)
    tl.store(o2_ptr + offs, acc2.to(o2_ptr.dtype.element_ty), mask=mask)


if _HAS_TRITON:

    @triton_op("bluflow_anima::flash_cross_attn_bwd", mutates_args=())
    def _flash_cross_attn_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        do: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor],
        cu_seqlens_kv: Optional[torch.Tensor],
        max_seqlen_q: int,
        max_seqlen_kv: int,
        scale: float,
        use_split_q: bool,
        need_dq: bool,
        need_dk: bool,
        need_dv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q3 = _flatten_attn_tensor(q)
        k3 = _flatten_attn_tensor(k)
        v3 = _flatten_attn_tensor(v)
        o3 = _flatten_attn_tensor(out)
        do3 = _flatten_attn_tensor(do)

        total_q, H, D = q3.shape
        total_kv = k3.shape[0]
        is_varlen_q = cu_seqlens_q is not None
        is_varlen_kv = cu_seqlens_kv is not None
        if is_varlen_q:
            cu_q = cu_seqlens_q.to(torch.int32).contiguous()
            B = cu_q.shape[0] - 1
            fixed_lq = 0
            mq = max_seqlen_q
        else:
            cu_q = q3
            B = q.shape[0]
            fixed_lq = q.shape[1]
            mq = fixed_lq

        if is_varlen_kv:
            cu_kv = cu_seqlens_kv.to(torch.int32).contiguous()
            fixed_lkv = 0
            mkv = max_seqlen_kv
        else:
            cu_kv = k3
            fixed_lkv = k.shape[1]
            mkv = fixed_lkv

        dq = torch.empty_like(q3) if need_dq else q3.new_empty((0,))
        dk = torch.empty_like(k3) if need_dk else k3.new_empty((0,))
        dv = torch.empty_like(v3) if need_dv else v3.new_empty((0,))

        BLOCK_D = max(16, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        is_fp32 = q3.dtype == torch.float32
        qk_scale = float(scale) * _LOG2E

        delta = torch.empty((H, total_q), device=q3.device, dtype=torch.float32)
        PRE_BM = 64
        with torch.cuda.device(q3.device):
            wrap_triton(_flash_cross_attn_bwd_preprocess_kernel)[((total_q + PRE_BM - 1) // PRE_BM, H)](
                o3, do3, delta,
                o3.stride(0), o3.stride(1),
                do3.stride(0), do3.stride(1),
                total_q,
                D=D, EVEN_D=EVEN_D, BLOCK_M=PRE_BM, BLOCK_D=BLOCK_D, num_warps=4,
            )

            if need_dq:
                if is_fp32:
                    BM_Q, BN_Q, nw_q, ns_q = 32, 32, 4, 2
                else:
                    BM_Q, BN_Q, nw_q, ns_q = 128, 64, 8, 2
                wrap_triton(_flash_cross_attn_bwd_dq_kernel)[((mq + BM_Q - 1) // BM_Q, B * H)](
                    q3, k3, v3, do3, lse, delta, dq, cu_q, cu_kv,
                    q3.stride(0), q3.stride(1),
                    k3.stride(0), k3.stride(1),
                    v3.stride(0), v3.stride(1),
                    do3.stride(0), do3.stride(1),
                    dq.stride(0), dq.stride(1),
                    total_q, fixed_lq, fixed_lkv,
                    float(scale), qk_scale,
                    H=H, D=D,
                    IS_VARLEN_Q=is_varlen_q, IS_VARLEN_KV=is_varlen_kv,
                    IS_FP32=is_fp32, EVEN_D=EVEN_D,
                    BLOCK_M=BM_Q, BLOCK_N=BN_Q, BLOCK_D=BLOCK_D,
                    num_warps=nw_q, num_stages=ns_q,
                )

            if need_dk or need_dv:
                if is_fp32:
                    BM_KV, BN_KV, nw_kv, ns_kv = 32, 32, 4, 2
                else:
                    BM_KV, BN_KV, nw_kv, ns_kv = 64, 128, 8, 2
                n_kv_blocks = (mkv + BN_KV - 1) // BN_KV
                dk_target = dk if need_dk else torch.empty_like(k3)
                dv_target = dv if need_dv else torch.empty_like(v3)

                if use_split_q:
                    num_splits = 4
                    p_dk = torch.empty((num_splits, total_kv, H, D), device=k3.device, dtype=torch.float32)
                    p_dv = torch.empty((num_splits, total_kv, H, D), device=v3.device, dtype=torch.float32)
                    wrap_triton(_flash_cross_attn_bwd_dkdv_kernel)[(n_kv_blocks, B * H, num_splits)](
                        q3, k3, v3, do3, lse, delta, p_dk, p_dv, cu_q, cu_kv,
                        q3.stride(0), q3.stride(1),
                        k3.stride(0), k3.stride(1),
                        v3.stride(0), v3.stride(1),
                        do3.stride(0), do3.stride(1),
                        p_dk.stride(0), p_dk.stride(1), p_dk.stride(2),
                        p_dv.stride(0), p_dv.stride(1), p_dv.stride(2),
                        total_q, fixed_lq, fixed_lkv,
                        float(scale), qk_scale, num_splits,
                        H=H, D=D,
                        IS_VARLEN_Q=is_varlen_q, IS_VARLEN_KV=is_varlen_kv,
                        IS_FP32=is_fp32, EVEN_D=EVEN_D,
                        BLOCK_M=BM_KV, BLOCK_N=BN_KV, BLOCK_D=BLOCK_D,
                        num_warps=nw_kv, num_stages=ns_kv,
                    )
                    numel = total_kv * H * D
                    BLOCK_E = 1024
                    wrap_triton(_reduce_split_pair_kernel)[((numel + BLOCK_E - 1) // BLOCK_E,)](
                        p_dk, p_dv, dk_target, dv_target,
                        num_splits, numel, BLOCK_E=BLOCK_E, num_warps=4,
                    )
                else:
                    wrap_triton(_flash_cross_attn_bwd_dkdv_kernel)[(n_kv_blocks, B * H, 1)](
                        q3, k3, v3, do3, lse, delta, dk_target, dv_target, cu_q, cu_kv,
                        q3.stride(0), q3.stride(1),
                        k3.stride(0), k3.stride(1),
                        v3.stride(0), v3.stride(1),
                        do3.stride(0), do3.stride(1),
                        0, dk_target.stride(0), dk_target.stride(1),
                        0, dv_target.stride(0), dv_target.stride(1),
                        total_q, fixed_lq, fixed_lkv,
                        float(scale), qk_scale, 1,
                        H=H, D=D,
                        IS_VARLEN_Q=is_varlen_q, IS_VARLEN_KV=is_varlen_kv,
                        IS_FP32=is_fp32, EVEN_D=EVEN_D,
                        BLOCK_M=BM_KV, BLOCK_N=BN_KV, BLOCK_D=BLOCK_D,
                        num_warps=nw_kv, num_stages=ns_kv,
                    )

        return (
            dq.view_as(q) if need_dq else dq,
            dk.view_as(k) if need_dk else dk,
            dv.view_as(v) if need_dv else dv,
        )

    @triton_op("bluflow_anima::flash_cross_attn_fwd", mutates_args=())
    def _flash_cross_attn_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor],
        cu_seqlens_kv: Optional[torch.Tensor],
        pad_counts: Optional[torch.Tensor],
        pad_count_scalar: int,
        max_seqlen_q: int,
        max_seqlen_kv: int,
        scale: float,
        use_split_q: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q3 = _flatten_attn_tensor(q)
        k3 = _flatten_attn_tensor(k)
        v3 = _flatten_attn_tensor(v)
        total_q, H, D = q3.shape

        is_varlen_q = cu_seqlens_q is not None
        is_varlen_kv = cu_seqlens_kv is not None
        if is_varlen_q:
            cu_q = cu_seqlens_q.to(torch.int32).contiguous()
            B = cu_q.shape[0] - 1
            fixed_lq = 0
            mq = max_seqlen_q
        else:
            cu_q = q3
            B = q.shape[0]
            fixed_lq = q.shape[1]
            mq = fixed_lq

        if is_varlen_kv:
            cu_kv = cu_seqlens_kv.to(torch.int32).contiguous()
            fixed_lkv = 0
        else:
            cu_kv = k3
            fixed_lkv = k.shape[1]

        has_pad_tensor = pad_counts is not None
        pad_t = pad_counts.to(torch.int32).contiguous() if has_pad_tensor else q3

        out3 = torch.empty_like(q3)
        lse = torch.empty((H, total_q), device=q3.device, dtype=torch.float32)

        BLOCK_D = max(16, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        is_fp32 = q3.dtype == torch.float32
        if is_fp32:
            BM, BN, nw, ns = 32, 32, 4, 2
        else:
            BM, BN, nw, ns = 128, 64, 8, 3

        with torch.cuda.device(q3.device):
            wrap_triton(_flash_cross_attn_fwd_kernel)[((mq + BM - 1) // BM, B * H)](
                q3, k3, v3, out3, lse, cu_q, cu_kv, pad_t,
                q3.stride(0), q3.stride(1),
                k3.stride(0), k3.stride(1),
                v3.stride(0), v3.stride(1),
                out3.stride(0), out3.stride(1),
                total_q, fixed_lq, fixed_lkv,
                int(pad_count_scalar),
                float(scale) * _LOG2E,
                H=H, D=D,
                IS_VARLEN_Q=is_varlen_q, IS_VARLEN_KV=is_varlen_kv,
                HAS_PAD_TENSOR=has_pad_tensor,
                IS_FP32=is_fp32, EVEN_D=EVEN_D,
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_D=BLOCK_D,
                num_warps=nw, num_stages=ns,
            )
        return out3.view_as(q), lse

    def _flash_cross_attn_setup_context(ctx, inputs, output):
        (
            q, k, v, cu_seqlens_q, cu_seqlens_kv, _pad_counts,
            _pad_count_scalar, max_seqlen_q, max_seqlen_kv, scale, use_split_q,
        ) = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_kv)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_kv = max_seqlen_kv
        ctx.scale = scale
        ctx.use_split_q = use_split_q

    def _flash_cross_attn_backward(ctx, grad_out, _grad_lse):
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_kv = ctx.saved_tensors
        need_dq, need_dk, need_dv = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )
        if not (need_dq or need_dk or need_dv):
            return (None,) * 11
        dq, dk, dv = _flash_cross_attn_bwd_op(
            q, k, v, out, lse, grad_out,
            cu_seqlens_q, cu_seqlens_kv,
            ctx.max_seqlen_q, ctx.max_seqlen_kv,
            ctx.scale, ctx.use_split_q, need_dq, need_dk, need_dv,
        )
        return (
            dq if need_dq else None,
            dk if need_dk else None,
            dv if need_dv else None,
            None, None, None, None, None, None, None, None,
        )

    _flash_cross_attn_fwd_op.register_autograd(
        _flash_cross_attn_backward,
        setup_context=_flash_cross_attn_setup_context,
    )


def _exact_zero_pad_attn_fp32_batched(
    q_bhqd: torch.Tensor,
    k_bhkd: torch.Tensor,
    v_bhkd: torch.Tensor,
    pad_counts: torch.Tensor,
    scale: float,
    chunk_q: int = 1024,
) -> torch.Tensor:
    """Exact FP32 chunked zero-pad-folded cross-attention for PyTorch fallback (zero sync)."""
    B, H, L_q, D = q_bhqd.shape
    L_kv = k_bhkd.shape[2]
    if L_kv == 0:
        return q_bhqd * 0.0
    pad_f = pad_counts.to(device=q_bhqd.device, dtype=torch.float32).clamp_min(0.0)
    has_pad = pad_f > 0.0
    log_pad = torch.where(has_pad, pad_f.clamp_min(1.0).log(), torch.full_like(pad_f, float("-inf")))
    log_pad = log_pad.view(B, 1, 1, 1)

    kt = k_bhkd.float().transpose(-2, -1)
    vf = v_bhkd.float()
    out_chunks = []
    for start in range(0, L_q, chunk_q):
        end = min(start + chunk_q, L_q)
        qf = q_bhqd[:, :, start:end, :].float()
        scores = torch.matmul(qf, kt) * scale
        pad_col = log_pad.expand(B, H, end - start, 1)
        scores_ext = torch.cat([scores, pad_col], dim=-1)
        probs = torch.softmax(scores_ext, dim=-1)[..., :L_kv]
        out_chunks.append(torch.matmul(probs, vf).to(q_bhqd.dtype))
    return torch.cat(out_chunks, dim=2)


def _flash_cross_attn_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_kv: Optional[torch.Tensor],
    pad_counts: Optional[torch.Tensor | int],
    scale: float,
) -> torch.Tensor:
    """Exact PyTorch fallback matching ``anima_flash_cross_attn`` across all layouts."""
    if cu_seqlens_q is None and cu_seqlens_kv is None:
        q_bh = q.transpose(1, 2)
        k_bh = k.transpose(1, 2)
        v_bh = v.transpose(1, 2)
        if pad_counts is None:
            return F.scaled_dot_product_attention(q_bh, k_bh, v_bh, scale=scale).transpose(1, 2)
        if isinstance(pad_counts, int):
            p = max(pad_counts, 0)
            if p == 0:
                return F.scaled_dot_product_attention(q_bh, k_bh, v_bh, scale=scale).transpose(1, 2)
            if p <= 512:
                k_p = F.pad(k_bh, (0, 0, 0, p))
                v_p = F.pad(v_bh, (0, 0, 0, p))
                return F.scaled_dot_product_attention(q_bh, k_p, v_p, scale=scale).transpose(1, 2)
            pad_t = torch.full((q.shape[0],), p, device=q.device, dtype=torch.int32)
            return _exact_zero_pad_attn_fp32_batched(q_bh, k_bh, v_bh, pad_t, scale).transpose(1, 2)
        return _exact_zero_pad_attn_fp32_batched(q_bh, k_bh, v_bh, pad_counts, scale).transpose(1, 2)

    is_q_4d = q.ndim == 4
    if cu_seqlens_q is not None:
        cu_q_list = cu_seqlens_q.tolist()
        B = len(cu_q_list) - 1
    else:
        B = q.shape[0]
        Lq = q.shape[1]
        cu_q_list = [i * Lq for i in range(B + 1)]
    if cu_seqlens_kv is not None:
        cu_kv_list = cu_seqlens_kv.tolist()
    else:
        Lkv = k.shape[1]
        cu_kv_list = [i * Lkv for i in range(B + 1)]

    q3 = _flatten_attn_tensor(q)
    k3 = _flatten_attn_tensor(k)
    v3 = _flatten_attn_tensor(v)

    if pad_counts is None:
        pad_list = [0] * B
    elif isinstance(pad_counts, int):
        pad_list = [max(pad_counts, 0)] * B
    else:
        pad_list = [max(int(x), 0) for x in pad_counts.tolist()]

    outs = []
    for b in range(B):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_kv_list[b], cu_kv_list[b + 1]
        qb = q3[qs:qe].unsqueeze(0).transpose(1, 2)
        kb = k3[ks:ke].unsqueeze(0).transpose(1, 2)
        vb = v3[ks:ke].unsqueeze(0).transpose(1, 2)
        p = pad_list[b]
        if qe == qs:
            outs.append(q3[qs:qe])
        elif ke == ks:
            outs.append(q3[qs:qe] * 0.0)
        elif p == 0:
            ob = F.scaled_dot_product_attention(qb, kb, vb, scale=scale).transpose(1, 2).squeeze(0)
            outs.append(ob)
        elif p <= 512:
            kp = F.pad(kb, (0, 0, 0, p))
            vp = F.pad(vb, (0, 0, 0, p))
            ob = F.scaled_dot_product_attention(qb, kp, vp, scale=scale).transpose(1, 2).squeeze(0)
            outs.append(ob)
        else:
            pt = torch.tensor([p], device=q.device, dtype=torch.int32)
            ob = _exact_zero_pad_attn_fp32_batched(qb, kb, vb, pt, scale).transpose(1, 2).squeeze(0)
            outs.append(ob)

    out3 = torch.cat(outs, dim=0) if outs else q3.new_empty((0, q3.shape[1], q3.shape[2]))
    return out3.view_as(q) if is_q_4d else out3


def anima_flash_cross_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
    pad_counts: Optional[torch.Tensor | int] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Exact zero-pad-folded Flash Cross-Attention for Anima DiT.

    Mathematically equivalent to zero-padding ``k, v`` by ``pad_counts[b]`` zero
    tokens per sample (``k=0, v=0`` => ``exp(0)=1`` in softmax denominator, ``0`` in
    numerator) without ever allocating or reading zero-padded tokens.
    """
    D = q.shape[-1]
    sm_scale = float(D ** -0.5) if scale is None else float(scale)

    if q.ndim == 3 and cu_seqlens_q is None:
        raise ValueError("anima_flash_cross_attn requires cu_seqlens_q for 3D packed q")
    if k.ndim == 3 and cu_seqlens_kv is None:
        raise ValueError("anima_flash_cross_attn requires cu_seqlens_kv for 3D packed k/v")

    if (
        _kernel_enabled(q.device, _ENABLE_FLASH_CROSS_ATTN)
        and D <= 128
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.dtype == k.dtype == v.dtype
    ):
        if isinstance(pad_counts, torch.Tensor):
            pad_tensor: Optional[torch.Tensor] = pad_counts
            pad_scalar = 0
        elif pad_counts is not None:
            pad_tensor = None
            pad_scalar = max(int(pad_counts), 0)
        else:
            pad_tensor = None
            pad_scalar = 0

        if cu_seqlens_q is None:
            mq = q.shape[1]
        elif max_seqlen_q is not None:
            mq = int(max_seqlen_q)
        else:
            mq = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()) if cu_seqlens_q.numel() > 1 else 0

        if cu_seqlens_kv is None:
            mkv = k.shape[1]
        elif max_seqlen_kv is not None:
            mkv = int(max_seqlen_kv)
        else:
            mkv = int((cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]).max().item()) if cu_seqlens_kv.numel() > 1 else 0

        B = (cu_seqlens_q.shape[0] - 1) if cu_seqlens_q is not None else q.shape[0]
        H = q.shape[-2]
        bn_kv = 32 if q.dtype == torch.float32 else 128
        bm_kv = 32 if q.dtype == torch.float32 else 64
        base_ctas = ((mkv + bn_kv - 1) // bn_kv) * B * H
        use_split_q = bool((base_ctas < 128) and (mq >= bm_kv * 4))

        out, _ = _flash_cross_attn_fwd_op(
            q, k, v, cu_seqlens_q, cu_seqlens_kv,
            pad_tensor, pad_scalar, mq, mkv, sm_scale, use_split_q,
        )
        return out

    return _flash_cross_attn_pytorch(q, k, v, cu_seqlens_q, cu_seqlens_kv, pad_counts, sm_scale)


# ============================================================================
# 2. Fused QK-RMSNorm + 3D Split-Half VideoRoPE & Fused QK-RMSNorm
# ============================================================================

@_triton_jit
def _qk_rmsnorm_rope3d_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    qw_ptr,
    kw_ptr,
    qo_ptr,
    ko_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_cm,
    stride_sm,
    stride_qom,
    stride_qoh,
    stride_kom,
    stride_koh,
    cos_seq_len,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    HAS_COS_MOD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    EVEN_HALF: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h_start = tl.program_id(1) * BLOCK_H
    offs_h = h_start + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_HALF)
    h_mask = offs_h < H
    d_mask = offs_d < HALF_D
    mask_2d = h_mask[:, None] & d_mask[None, :]

    cos_row = (m % cos_seq_len) if HAS_COS_MOD else m
    if EVEN_HALF:
        c = tl.load(cos_ptr + cos_row * stride_cm + offs_d).to(tl.float32)
        s = tl.load(sin_ptr + cos_row * stride_sm + offs_d).to(tl.float32)
        qw0 = tl.load(qw_ptr + offs_d).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF_D + offs_d).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs_d).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF_D + offs_d).to(tl.float32)
    else:
        c = tl.load(cos_ptr + cos_row * stride_cm + offs_d, mask=d_mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + cos_row * stride_sm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        qw0 = tl.load(qw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF_D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF_D + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    inv_d = 1.0 / D

    q_base = q_ptr + m * stride_qm + offs_h[:, None].to(tl.int64) * stride_qh
    q0 = tl.load(q_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    q1 = tl.load(q_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    rstd_q = (1.0 / tl.sqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * inv_d + eps))[:, None]
    qn0 = (q0 * rstd_q) * qw0[None, :]
    qn1 = (q1 * rstd_q) * qw1[None, :]
    qo0 = qn0 * c[None, :] - qn1 * s[None, :]
    qo1 = qn1 * c[None, :] + qn0 * s[None, :]
    qo_base = qo_ptr + m * stride_qom + offs_h[:, None].to(tl.int64) * stride_qoh
    tl.store(qo_base + offs_d[None, :], qo0.to(qo_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(qo_base + HALF_D + offs_d[None, :], qo1.to(qo_ptr.dtype.element_ty), mask=mask_2d)

    k_base = k_ptr + m * stride_km + offs_h[:, None].to(tl.int64) * stride_kh
    k0 = tl.load(k_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    k1 = tl.load(k_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    rstd_k = (1.0 / tl.sqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * inv_d + eps))[:, None]
    kn0 = (k0 * rstd_k) * kw0[None, :]
    kn1 = (k1 * rstd_k) * kw1[None, :]
    ko0 = kn0 * c[None, :] - kn1 * s[None, :]
    ko1 = kn1 * c[None, :] + kn0 * s[None, :]
    ko_base = ko_ptr + m * stride_kom + offs_h[:, None].to(tl.int64) * stride_koh
    tl.store(ko_base + offs_d[None, :], ko0.to(ko_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(ko_base + HALF_D + offs_d[None, :], ko1.to(ko_ptr.dtype.element_ty), mask=mask_2d)


@_triton_jit
def _qk_rmsnorm_rope3d_bwd_kernel(
    q_ptr,
    k_ptr,
    dqo_ptr,
    dko_ptr,
    cos_ptr,
    sin_ptr,
    qw_ptr,
    kw_ptr,
    dq_ptr,
    dk_ptr,
    pdqw_ptr,
    pdkw_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_dqom,
    stride_dqoh,
    stride_dkom,
    stride_dkoh,
    stride_cm,
    stride_sm,
    stride_dqm,
    stride_dqh,
    stride_dkm,
    stride_dkh,
    M,
    cos_seq_len,
    eps,
    rows_per_cta,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    HAS_COS_MOD: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    NEED_DQW: tl.constexpr,
    NEED_DKW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    EVEN_HALF: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_h_blocks = tl.num_programs(1)
    cta_id = (pid_m * num_h_blocks + pid_h).to(tl.int64)

    h_start = pid_h * BLOCK_H
    offs_h = h_start + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_HALF)
    h_mask = offs_h < H
    d_mask = offs_d < HALF_D
    mask_2d = h_mask[:, None] & d_mask[None, :]
    inv_d = 1.0 / D

    if EVEN_HALF:
        qw0 = tl.load(qw_ptr + offs_d).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF_D + offs_d).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs_d).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF_D + offs_d).to(tl.float32)
    else:
        qw0 = tl.load(qw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF_D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF_D + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_dqw0 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc_dqw1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc_dkw0 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc_dkw1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)

    m_start = pid_m.to(tl.int64) * rows_per_cta
    m_end = tl.minimum(m_start + rows_per_cta, M)

    for m in range(m_start, m_end):
        cos_row = (m % cos_seq_len) if HAS_COS_MOD else m
        if EVEN_HALF:
            c = tl.load(cos_ptr + cos_row * stride_cm + offs_d).to(tl.float32)
            s = tl.load(sin_ptr + cos_row * stride_sm + offs_d).to(tl.float32)
        else:
            c = tl.load(cos_ptr + cos_row * stride_cm + offs_d, mask=d_mask, other=1.0).to(tl.float32)
            s = tl.load(sin_ptr + cos_row * stride_sm + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        if NEED_DQ or NEED_DQW:
            q_base = q_ptr + m * stride_qm + offs_h[:, None].to(tl.int64) * stride_qh
            dqo_base = dqo_ptr + m * stride_dqom + offs_h[:, None].to(tl.int64) * stride_dqoh
            q0 = tl.load(q_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            q1 = tl.load(q_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy0 = tl.load(dqo_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy1 = tl.load(dqo_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)

            gn0 = dy0 * c[None, :] + dy1 * s[None, :]
            gn1 = dy1 * c[None, :] - dy0 * s[None, :]

            rstd = (1.0 / tl.sqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * inv_d + eps))[:, None]
            if NEED_DQW:
                acc_dqw0 += tl.sum(gn0 * (q0 * rstd), axis=0)
                acc_dqw1 += tl.sum(gn1 * (q1 * rstd), axis=0)
            if NEED_DQ:
                g0 = gn0 * qw0[None, :]
                g1 = gn1 * qw1[None, :]
                dot_gx = tl.sum(g0 * q0 + g1 * q1, axis=1)[:, None]
                coeff = dot_gx * (rstd * rstd * inv_d)
                dx0 = (g0 - q0 * coeff) * rstd
                dx1 = (g1 - q1 * coeff) * rstd
                dq_base = dq_ptr + m * stride_dqm + offs_h[:, None].to(tl.int64) * stride_dqh
                tl.store(dq_base + offs_d[None, :], dx0.to(dq_ptr.dtype.element_ty), mask=mask_2d)
                tl.store(dq_base + HALF_D + offs_d[None, :], dx1.to(dq_ptr.dtype.element_ty), mask=mask_2d)

        if NEED_DK or NEED_DKW:
            k_base = k_ptr + m * stride_km + offs_h[:, None].to(tl.int64) * stride_kh
            dko_base = dko_ptr + m * stride_dkom + offs_h[:, None].to(tl.int64) * stride_dkoh
            k0 = tl.load(k_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            k1 = tl.load(k_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy0 = tl.load(dko_base + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy1 = tl.load(dko_base + HALF_D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)

            gn0 = dy0 * c[None, :] + dy1 * s[None, :]
            gn1 = dy1 * c[None, :] - dy0 * s[None, :]

            rstd = (1.0 / tl.sqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * inv_d + eps))[:, None]
            if NEED_DKW:
                acc_dkw0 += tl.sum(gn0 * (k0 * rstd), axis=0)
                acc_dkw1 += tl.sum(gn1 * (k1 * rstd), axis=0)
            if NEED_DK:
                g0 = gn0 * kw0[None, :]
                g1 = gn1 * kw1[None, :]
                dot_gx = tl.sum(g0 * k0 + g1 * k1, axis=1)[:, None]
                coeff = dot_gx * (rstd * rstd * inv_d)
                dx0 = (g0 - k0 * coeff) * rstd
                dx1 = (g1 - k1 * coeff) * rstd
                dk_base = dk_ptr + m * stride_dkm + offs_h[:, None].to(tl.int64) * stride_dkh
                tl.store(dk_base + offs_d[None, :], dx0.to(dk_ptr.dtype.element_ty), mask=mask_2d)
                tl.store(dk_base + HALF_D + offs_d[None, :], dx1.to(dk_ptr.dtype.element_ty), mask=mask_2d)

    if NEED_DQW:
        p_base = pdqw_ptr + cta_id * D
        tl.store(p_base + offs_d, acc_dqw0, mask=d_mask)
        tl.store(p_base + HALF_D + offs_d, acc_dqw1, mask=d_mask)
    if NEED_DKW:
        p_base = pdkw_ptr + cta_id * D
        tl.store(p_base + offs_d, acc_dkw0, mask=d_mask)
        tl.store(p_base + HALF_D + offs_d, acc_dkw1, mask=d_mask)


def _normalize_cos_sin(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool, int]:
    """Return contiguous 2D (L_cos, D//2) cos/sin, has_mod flag, and cos_seq_len."""
    half_d = q.shape[-1] // 2
    c = cos.contiguous()
    s = sin.contiguous()
    if q.ndim == 4 and c.ndim == 2:
        S = q.shape[1]
        return c.reshape(S, half_d), s.reshape(S, half_d), True, S
    if q.ndim == 4 and c.ndim == 3 and c.shape[0] == 1:
        S = q.shape[1]
        return c.reshape(S, half_d), s.reshape(S, half_d), True, S
    M = q.shape[0] * q.shape[1] if q.ndim == 4 else q.shape[0]
    return c.reshape(M, half_d), s.reshape(M, half_d), False, 0


if _HAS_TRITON:

    @triton_op("bluflow_anima::qk_rmsnorm_rope3d_bwd", mutates_args=())
    def _qk_rmsnorm_rope3d_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        eps: float,
        need_dq: bool,
        need_dk: bool,
        need_dqw: bool,
        need_dkw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q3 = _flatten_attn_tensor(q)
        k3 = _flatten_attn_tensor(k)
        dqo3 = _flatten_attn_tensor(dq_out)
        dko3 = _flatten_attn_tensor(dk_out)
        c2, s2, has_mod, cos_seq_len = _normalize_cos_sin(q, cos, sin)
        qw = q_weight.contiguous()
        kw = k_weight.contiguous()

        M, H, D = q3.shape
        half_d = D // 2
        dq = torch.empty_like(q3) if need_dq else q3.new_empty((0,))
        dk = torch.empty_like(k3) if need_dk else k3.new_empty((0,))
        dqw = torch.zeros_like(qw) if need_dqw else qw.new_empty((0,))
        dkw = torch.zeros_like(kw) if need_dkw else kw.new_empty((0,))

        BLOCK_HALF = max(16, _next_pow2(half_d))
        EVEN_HALF = half_d == BLOCK_HALF
        BLOCK_H = min(8, _next_pow2(H))
        num_h_blocks = (H + BLOCK_H - 1) // BLOCK_H

        if need_dqw or need_dkw:
            num_m_blocks = max(1, 256 // num_h_blocks)
            rows_per_cta = (M + num_m_blocks - 1) // num_m_blocks
        else:
            rows_per_cta = 4
            num_m_blocks = (M + rows_per_cta - 1) // rows_per_cta

        num_ctas = num_m_blocks * num_h_blocks
        pdqw = torch.empty((num_ctas, D), device=q.device, dtype=torch.float32) if need_dqw else q3
        pdkw = torch.empty((num_ctas, D), device=k.device, dtype=torch.float32) if need_dkw else k3

        with torch.cuda.device(q3.device):
            wrap_triton(_qk_rmsnorm_rope3d_bwd_kernel)[(num_m_blocks, num_h_blocks)](
                q3, k3, dqo3, dko3, c2, s2, qw, kw,
                dq if need_dq else q3,
                dk if need_dk else k3,
                pdqw, pdkw,
                q3.stride(0), q3.stride(1),
                k3.stride(0), k3.stride(1),
                dqo3.stride(0), dqo3.stride(1),
                dko3.stride(0), dko3.stride(1),
                c2.stride(0), s2.stride(0),
                dq.stride(0) if need_dq else 0, dq.stride(1) if need_dq else 0,
                dk.stride(0) if need_dk else 0, dk.stride(1) if need_dk else 0,
                M, cos_seq_len, float(eps), rows_per_cta,
                H=H, D=D, HALF_D=half_d,
                HAS_COS_MOD=has_mod,
                NEED_DQ=need_dq, NEED_DK=need_dk,
                NEED_DQW=need_dqw, NEED_DKW=need_dkw,
                BLOCK_H=BLOCK_H, BLOCK_HALF=BLOCK_HALF, EVEN_HALF=EVEN_HALF,
                num_warps=4,
            )

        if need_dqw:
            dqw = pdqw.sum(dim=0).to(qw.dtype)
        if need_dkw:
            dkw = pdkw.sum(dim=0).to(kw.dtype)

        return (
            dq.view_as(q) if need_dq else dq,
            dk.view_as(k) if need_dk else dk,
            dqw,
            dkw,
        )

    @triton_op("bluflow_anima::qk_rmsnorm_rope3d_fwd", mutates_args=())
    def _qk_rmsnorm_rope3d_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q3 = _flatten_attn_tensor(q)
        k3 = _flatten_attn_tensor(k)
        c2, s2, has_mod, cos_seq_len = _normalize_cos_sin(q, cos, sin)
        qw = q_weight.contiguous()
        kw = k_weight.contiguous()

        M, H, D = q3.shape
        half_d = D // 2
        qo3 = torch.empty_like(q3)
        ko3 = torch.empty_like(k3)

        BLOCK_HALF = max(16, _next_pow2(half_d))
        EVEN_HALF = half_d == BLOCK_HALF
        BLOCK_H = min(8, _next_pow2(H))
        with torch.cuda.device(q3.device):
            wrap_triton(_qk_rmsnorm_rope3d_fwd_kernel)[(M, (H + BLOCK_H - 1) // BLOCK_H)](
                q3, k3, c2, s2, qw, kw, qo3, ko3,
                q3.stride(0), q3.stride(1),
                k3.stride(0), k3.stride(1),
                c2.stride(0), s2.stride(0),
                qo3.stride(0), qo3.stride(1),
                ko3.stride(0), ko3.stride(1),
                cos_seq_len, float(eps),
                H=H, D=D, HALF_D=half_d,
                HAS_COS_MOD=has_mod,
                BLOCK_H=BLOCK_H, BLOCK_HALF=BLOCK_HALF, EVEN_HALF=EVEN_HALF,
                num_warps=4,
            )
        return qo3.view_as(q), ko3.view_as(k)

    def _qk_rmsnorm_rope3d_setup_context(ctx, inputs, output):
        q, k, cos, sin, q_weight, k_weight, eps = inputs
        ctx.save_for_backward(q, k, cos, sin, q_weight, k_weight)
        ctx.eps = eps

    def _qk_rmsnorm_rope3d_backward(ctx, dq_out, dk_out):
        q, k, cos, sin, q_weight, k_weight = ctx.saved_tensors
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dqw = ctx.needs_input_grad[4]
        need_dkw = ctx.needs_input_grad[5]
        if not (need_dq or need_dk or need_dqw or need_dkw):
            return (None,) * 7
        if dq_out is None:
            dq_out = torch.zeros_like(q)
        if dk_out is None:
            dk_out = torch.zeros_like(k)
        dq, dk, dqw, dkw = _qk_rmsnorm_rope3d_bwd_op(
            q, k, cos, sin, q_weight, k_weight, dq_out, dk_out,
            ctx.eps, need_dq, need_dk, need_dqw, need_dkw,
        )
        return (
            dq if need_dq else None,
            dk if need_dk else None,
            None, None,
            dqw if need_dqw else None,
            dkw if need_dkw else None,
            None,
        )

    _qk_rmsnorm_rope3d_fwd_op.register_autograd(
        _qk_rmsnorm_rope3d_backward,
        setup_context=_qk_rmsnorm_rope3d_setup_context,
    )


def _apply_split_half_rope_pytorch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x.float()
    c = cos.float()
    s = sin.float()
    if x.ndim == 4:
        if c.ndim == 2:
            c = c[None, :, None, :]
            s = s[None, :, None, :]
        elif c.ndim == 3:
            c = c[:, :, None, :]
            s = s[:, :, None, :]
    elif x.ndim == 3:
        if c.ndim == 2:
            c = c[:, None, :]
            s = s[:, None, :]
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    return torch.cat([o0, o1], dim=-1).to(x.dtype)


def _qk_rmsnorm_rope3d_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    qn = F.rms_norm(q.float(), (D,), q_weight.float(), eps)
    kn = F.rms_norm(k.float(), (D,), k_weight.float(), eps)
    qo = _apply_split_half_rope_pytorch(qn, cos, sin).to(q.dtype)
    ko = _apply_split_half_rope_pytorch(kn, cos, sin).to(k.dtype)
    return qo, ko


def anima_qk_rmsnorm_rope3d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK head-wise RMSNorm + 3D split-half VideoRoPE (Forge Neo exact convention)."""
    if q.shape != k.shape:
        raise ValueError(f"anima_qk_rmsnorm_rope3d expects matching q/k shapes, got {tuple(q.shape)} vs {tuple(k.shape)}")
    D = q.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"anima_qk_rmsnorm_rope3d requires even head_dim, got {D}")
    if (
        _kernel_enabled(q.device, _ENABLE_QK_RMSNORM_ROPE3D)
        and D <= 512
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _qk_rmsnorm_rope3d_fwd_op(q, k, cos, sin, q_weight, k_weight, float(eps))
    return _qk_rmsnorm_rope3d_pytorch(q, k, cos, sin, q_weight, k_weight, float(eps))


# ---- Fused QK-RMSNorm (asymmetric L_q != L_kv supported) ----

@_triton_jit
def _qk_rmsnorm_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    qo_ptr,
    ko_ptr,
    mq,
    mk,
    q_blocks,
    eps,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid = tl.program_id(0)
    is_q = pid < q_blocks
    local_pid = tl.where(is_q, pid, pid - q_blocks).to(tl.int64)
    m_limit = tl.where(is_q, mq, mk).to(tl.int64)

    offs_r = local_pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    r_mask = offs_r < m_limit
    d_mask = offs_d < D
    mask_2d = r_mask[:, None] & d_mask[None, :]
    inv_d = 1.0 / D

    if is_q:
        x = tl.load(q_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        if EVEN_D:
            w = tl.load(qw_ptr + offs_d).to(tl.float32)
        else:
            w = tl.load(qw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        rstd = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) * inv_d + eps))[:, None]
        y = (x * rstd) * w[None, :]
        tl.store(qo_ptr + offs_r[:, None] * D + offs_d[None, :], y.to(qo_ptr.dtype.element_ty), mask=mask_2d)
    else:
        x = tl.load(k_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        if EVEN_D:
            w = tl.load(kw_ptr + offs_d).to(tl.float32)
        else:
            w = tl.load(kw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        rstd = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) * inv_d + eps))[:, None]
        y = (x * rstd) * w[None, :]
        tl.store(ko_ptr + offs_r[:, None] * D + offs_d[None, :], y.to(ko_ptr.dtype.element_ty), mask=mask_2d)


@_triton_jit
def _qk_rmsnorm_bwd_kernel(
    q_ptr,
    k_ptr,
    dqo_ptr,
    dko_ptr,
    qw_ptr,
    kw_ptr,
    dq_ptr,
    dk_ptr,
    pdqw_ptr,
    pdkw_ptr,
    mq,
    mk,
    q_ctas,
    q_rows_per_cta,
    k_rows_per_cta,
    eps,
    D: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    NEED_DQW: tl.constexpr,
    NEED_DKW: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid = tl.program_id(0)
    is_q = pid < q_ctas
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    if is_q:
        if not (NEED_DQ or NEED_DQW):
            return
        local_pid = pid.to(tl.int64)
        if EVEN_D:
            w = tl.load(qw_ptr + offs_d).to(tl.float32)
        else:
            w = tl.load(qw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        r_start = local_pid * q_rows_per_cta
        r_end = tl.minimum(r_start + q_rows_per_cta, mq)
        for r0 in range(r_start, r_end, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = offs_r < r_end
            mask_2d = r_mask[:, None] & d_mask[None, :]
            x = tl.load(q_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy = tl.load(dqo_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            rstd = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) * inv_d + eps))[:, None]
            if NEED_DQW:
                acc_dw += tl.sum(dy * (x * rstd), axis=0)
            if NEED_DQ:
                g = dy * w[None, :]
                c = tl.sum(g * x, axis=1)[:, None] * (rstd * rstd * inv_d)
                dx = (g - x * c) * rstd
                tl.store(dq_ptr + offs_r[:, None] * D + offs_d[None, :], dx.to(dq_ptr.dtype.element_ty), mask=mask_2d)
        if NEED_DQW:
            tl.store(pdqw_ptr + local_pid * D + offs_d, acc_dw, mask=d_mask)
    else:
        if not (NEED_DK or NEED_DKW):
            return
        local_pid = (pid - q_ctas).to(tl.int64)
        if EVEN_D:
            w = tl.load(kw_ptr + offs_d).to(tl.float32)
        else:
            w = tl.load(kw_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        r_start = local_pid * k_rows_per_cta
        r_end = tl.minimum(r_start + k_rows_per_cta, mk)
        for r0 in range(r_start, r_end, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = offs_r < r_end
            mask_2d = r_mask[:, None] & d_mask[None, :]
            x = tl.load(k_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy = tl.load(dko_ptr + offs_r[:, None] * D + offs_d[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            rstd = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) * inv_d + eps))[:, None]
            if NEED_DKW:
                acc_dw += tl.sum(dy * (x * rstd), axis=0)
            if NEED_DK:
                g = dy * w[None, :]
                c = tl.sum(g * x, axis=1)[:, None] * (rstd * rstd * inv_d)
                dx = (g - x * c) * rstd
                tl.store(dk_ptr + offs_r[:, None] * D + offs_d[None, :], dx.to(dk_ptr.dtype.element_ty), mask=mask_2d)
        if NEED_DKW:
            tl.store(pdkw_ptr + local_pid * D + offs_d, acc_dw, mask=d_mask)


if _HAS_TRITON:

    @triton_op("bluflow_anima::qk_rmsnorm_bwd", mutates_args=())
    def _qk_rmsnorm_bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        eps: float,
        need_dq: bool,
        need_dk: bool,
        need_dqw: bool,
        need_dkw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        D = q.shape[-1]
        q2 = q.contiguous().reshape(-1, D)
        k2 = k.contiguous().reshape(-1, D)
        dqo2 = dq_out.contiguous().reshape(-1, D)
        dko2 = dk_out.contiguous().reshape(-1, D)
        qw = q_weight.contiguous()
        kw = k_weight.contiguous()
        mq, mk = q2.shape[0], k2.shape[0]

        dq = torch.empty_like(q2) if need_dq else q2.new_empty((0,))
        dk = torch.empty_like(k2) if need_dk else k2.new_empty((0,))
        dqw = torch.zeros_like(qw) if need_dqw else qw.new_empty((0,))
        dkw = torch.zeros_like(kw) if need_dkw else kw.new_empty((0,))

        BLOCK_D = max(16, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        BLOCK_R = 8 if BLOCK_D <= 256 else 4

        if need_dqw:
            q_ctas = 128
            q_rows_per_cta = (mq + q_ctas - 1) // q_ctas
        elif need_dq:
            q_rows_per_cta = BLOCK_R * 4
            q_ctas = (mq + q_rows_per_cta - 1) // q_rows_per_cta
        else:
            q_rows_per_cta = BLOCK_R
            q_ctas = 0

        if need_dkw:
            k_ctas = 64
            k_rows_per_cta = (mk + k_ctas - 1) // k_ctas
        elif need_dk:
            k_rows_per_cta = BLOCK_R * 4
            k_ctas = (mk + k_rows_per_cta - 1) // k_rows_per_cta
        else:
            k_rows_per_cta = BLOCK_R
            k_ctas = 0

        pdqw = torch.empty((128, D), device=q.device, dtype=torch.float32) if need_dqw else q2
        pdkw = torch.empty((64, D), device=k.device, dtype=torch.float32) if need_dkw else k2

        with torch.cuda.device(q2.device):
            wrap_triton(_qk_rmsnorm_bwd_kernel)[(q_ctas + k_ctas,)](
                q2, k2, dqo2, dko2, qw, kw,
                dq if need_dq else q2,
                dk if need_dk else k2,
                pdqw, pdkw,
                mq, mk, q_ctas, q_rows_per_cta, k_rows_per_cta,
                float(eps),
                D=D,
                NEED_DQ=need_dq, NEED_DK=need_dk,
                NEED_DQW=need_dqw, NEED_DKW=need_dkw,
                BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D,
                num_warps=4,
            )

        if need_dqw:
            dqw = pdqw.sum(dim=0).to(qw.dtype)
        if need_dkw:
            dkw = pdkw.sum(dim=0).to(kw.dtype)

        return (
            dq.view_as(q) if need_dq else dq,
            dk.view_as(k) if need_dk else dk,
            dqw,
            dkw,
        )

    @triton_op("bluflow_anima::qk_rmsnorm_fwd", mutates_args=())
    def _qk_rmsnorm_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        D = q.shape[-1]
        q2 = q.contiguous().reshape(-1, D)
        k2 = k.contiguous().reshape(-1, D)
        qw = q_weight.contiguous()
        kw = k_weight.contiguous()
        mq, mk = q2.shape[0], k2.shape[0]
        qo2 = torch.empty_like(q2)
        ko2 = torch.empty_like(k2)

        BLOCK_D = max(16, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        BLOCK_R = 8 if BLOCK_D <= 256 else 4
        q_blocks = (mq + BLOCK_R - 1) // BLOCK_R
        k_blocks = (mk + BLOCK_R - 1) // BLOCK_R
        with torch.cuda.device(q2.device):
            wrap_triton(_qk_rmsnorm_fwd_kernel)[(q_blocks + k_blocks,)](
                q2, k2, qw, kw, qo2, ko2,
                mq, mk, q_blocks, float(eps),
                D=D, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D,
                num_warps=4,
            )
        return qo2.view_as(q), ko2.view_as(k)

    def _qk_rmsnorm_setup_context(ctx, inputs, output):
        q, k, q_weight, k_weight, eps = inputs
        ctx.save_for_backward(q, k, q_weight, k_weight)
        ctx.eps = eps

    def _qk_rmsnorm_backward(ctx, dq_out, dk_out):
        q, k, q_weight, k_weight = ctx.saved_tensors
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dqw = ctx.needs_input_grad[2]
        need_dkw = ctx.needs_input_grad[3]
        if not (need_dq or need_dk or need_dqw or need_dkw):
            return (None,) * 5
        if dq_out is None:
            dq_out = torch.zeros_like(q)
        if dk_out is None:
            dk_out = torch.zeros_like(k)
        dq, dk, dqw, dkw = _qk_rmsnorm_bwd_op(
            q, k, q_weight, k_weight, dq_out, dk_out,
            ctx.eps, need_dq, need_dk, need_dqw, need_dkw,
        )
        return (
            dq if need_dq else None,
            dk if need_dk else None,
            dqw if need_dqw else None,
            dkw if need_dkw else None,
            None,
        )

    _qk_rmsnorm_fwd_op.register_autograd(
        _qk_rmsnorm_backward,
        setup_context=_qk_rmsnorm_setup_context,
    )


def _qk_rmsnorm_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    qo = F.rms_norm(q.float(), (D,), q_weight.float(), eps).to(q.dtype)
    ko = F.rms_norm(k.float(), (D,), k_weight.float(), eps).to(k.dtype)
    return qo, ko


def anima_qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused QK head-wise RMSNorm (supports ``L_q != L_kv`` for cross-attn)."""
    D = q.shape[-1]
    if k.shape[-1] != D:
        raise ValueError(f"anima_qk_rmsnorm requires matching head_dim, got {D} vs {k.shape[-1]}")
    if (
        _kernel_enabled(q.device, _ENABLE_QK_RMSNORM)
        and D <= 512
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.dtype == k.dtype
    ):
        return _qk_rmsnorm_fwd_op(q, k, q_weight, k_weight, float(eps))
    return _qk_rmsnorm_pytorch(q, k, q_weight, k_weight, float(eps))


# ============================================================================
# 3. Fused LayerNorm(affine=False) + AdaLN: (1 + scale) * LN(x) + shift
# ============================================================================

@_triton_jit
def _adaln_ln_fwd_batched_kernel(
    x_ptr,
    sh_ptr,
    sc_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    L,
    stride_xb,
    stride_xl,
    stride_shb,
    stride_scb,
    stride_yb,
    stride_yl,
    eps,
    rows_per_cta,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid_l = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    if EVEN_D:
        sh = tl.load(sh_ptr + b * stride_shb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d).to(tl.float32)
    else:
        sh = tl.load(sh_ptr + b * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    sc1 = 1.0 + sc

    r_start = pid_l.to(tl.int64) * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, L)
    x_b = x_ptr + b * stride_xb
    y_b = y_ptr + b * stride_yb
    stat_b = b * L

    for r in range(r_start, r_end):
        if EVEN_D:
            x = tl.load(x_b + r * stride_xl + offs_d).to(tl.float32)
            mean = tl.sum(x, axis=0) * inv_d
            xc = x - mean
            var = tl.sum(xc * xc, axis=0) * inv_d
            rstd = 1.0 / tl.sqrt(var + eps)
            y = (xc * rstd) * sc1 + sh
            tl.store(y_b + r * stride_yl + offs_d, y.to(y_ptr.dtype.element_ty))
        else:
            x = tl.load(x_b + r * stride_xl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            mean = tl.sum(x, axis=0) * inv_d
            xc = tl.where(d_mask, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) * inv_d
            rstd = 1.0 / tl.sqrt(var + eps)
            y = (xc * rstd) * sc1 + sh
            tl.store(y_b + r * stride_yl + offs_d, y.to(y_ptr.dtype.element_ty), mask=d_mask)
        tl.store(mean_ptr + stat_b + r, mean)
        tl.store(rstd_ptr + stat_b + r, rstd)


@_triton_jit
def _adaln_ln_fwd_pertoken_kernel(
    x_ptr,
    sh_ptr,
    sc_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    stride_xm,
    stride_shm,
    stride_scm,
    stride_ym,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    if EVEN_D:
        x = tl.load(x_ptr + row * stride_xm + offs_d).to(tl.float32)
        sh = tl.load(sh_ptr + row * stride_shm + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + row * stride_scm + offs_d).to(tl.float32)
        mean = tl.sum(x, axis=0) * inv_d
        xc = x - mean
        var = tl.sum(xc * xc, axis=0) * inv_d
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (xc * rstd) * (1.0 + sc) + sh
        tl.store(y_ptr + row * stride_ym + offs_d, y.to(y_ptr.dtype.element_ty))
    else:
        x = tl.load(x_ptr + row * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + row * stride_shm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + row * stride_scm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) * inv_d
        xc = tl.where(d_mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) * inv_d
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (xc * rstd) * (1.0 + sc) + sh
        tl.store(y_ptr + row * stride_ym + offs_d, y.to(y_ptr.dtype.element_ty), mask=d_mask)

    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


@_triton_jit
def _adaln_ln_fwd_packed_kernel(
    x_ptr,
    sh_ptr,
    sc_ptr,
    sid_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    N,
    stride_xm,
    stride_shb,
    stride_scb,
    stride_ym,
    eps,
    rows_per_cta,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, N)
    if r_start >= r_end:
        return

    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    if EVEN_D:
        sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
    else:
        sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            cur_sid = sid
            if EVEN_D:
                sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
            else:
                sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if EVEN_D:
            x = tl.load(x_ptr + r * stride_xm + offs_d).to(tl.float32)
            mean = tl.sum(x, axis=0) * inv_d
            xc = x - mean
            var = tl.sum(xc * xc, axis=0) * inv_d
            rstd = 1.0 / tl.sqrt(var + eps)
            y = (xc * rstd) * (1.0 + sc) + sh
            tl.store(y_ptr + r * stride_ym + offs_d, y.to(y_ptr.dtype.element_ty))
        else:
            x = tl.load(x_ptr + r * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            mean = tl.sum(x, axis=0) * inv_d
            xc = tl.where(d_mask, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) * inv_d
            rstd = 1.0 / tl.sqrt(var + eps)
            y = (xc * rstd) * (1.0 + sc) + sh
            tl.store(y_ptr + r * stride_ym + offs_d, y.to(y_ptr.dtype.element_ty), mask=d_mask)
        tl.store(mean_ptr + r, mean)
        tl.store(rstd_ptr + r, rstd)


@_triton_jit
def _adaln_ln_bwd_batched_kernel(
    x_ptr,
    dy_ptr,
    sc_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    pdsh_ptr,
    pdsc_ptr,
    L,
    num_chunks,
    stride_xb,
    stride_xl,
    stride_dyb,
    stride_dyl,
    stride_scb,
    stride_dxb,
    stride_dxl,
    rows_per_cta,
    D: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSHIFT: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    chunk_id = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    if EVEN_D:
        sc = tl.load(sc_ptr + b * stride_scb + offs_d).to(tl.float32)
    else:
        sc = tl.load(sc_ptr + b * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    sc1 = 1.0 + sc

    acc_dsh = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_dsc = tl.zeros([BLOCK_D], dtype=tl.float32)

    r_start = chunk_id * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, L)
    x_b = x_ptr + b * stride_xb
    dy_b = dy_ptr + b * stride_dyb
    dx_b = dx_ptr + b * stride_dxb
    stat_b = b * L

    for r in range(r_start, r_end):
        mean = tl.load(mean_ptr + stat_b + r)
        rstd = tl.load(rstd_ptr + stat_b + r)
        if EVEN_D:
            dy = tl.load(dy_b + r * stride_dyl + offs_d).to(tl.float32)
            if NEED_DX or NEED_DSCALE:
                x = tl.load(x_b + r * stride_xl + offs_d).to(tl.float32)
                xhat = (x - mean) * rstd
            if NEED_DSHIFT:
                acc_dsh += dy
            if NEED_DSCALE:
                acc_dsc += dy * xhat
            if NEED_DX:
                g = dy * sc1
                c1 = tl.sum(g, axis=0) * inv_d
                c2 = tl.sum(g * xhat, axis=0) * inv_d
                dx = (g - c1 - xhat * c2) * rstd
                tl.store(dx_b + r * stride_dxl + offs_d, dx.to(dx_ptr.dtype.element_ty))
        else:
            dy = tl.load(dy_b + r * stride_dyl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if NEED_DX or NEED_DSCALE:
                x = tl.load(x_b + r * stride_xl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                xhat = tl.where(d_mask, (x - mean) * rstd, 0.0)
            if NEED_DSHIFT:
                acc_dsh += dy
            if NEED_DSCALE:
                acc_dsc += dy * xhat
            if NEED_DX:
                g = tl.where(d_mask, dy * sc1, 0.0)
                c1 = tl.sum(g, axis=0) * inv_d
                c2 = tl.sum(g * xhat, axis=0) * inv_d
                dx = (g - c1 - xhat * c2) * rstd
                tl.store(dx_b + r * stride_dxl + offs_d, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)

    p_off = (b * num_chunks + chunk_id) * D + offs_d
    if NEED_DSHIFT:
        tl.store(pdsh_ptr + p_off, acc_dsh, mask=d_mask)
    if NEED_DSCALE:
        tl.store(pdsc_ptr + p_off, acc_dsc, mask=d_mask)


@_triton_jit
def _adaln_ln_bwd_pertoken_kernel(
    x_ptr,
    dy_ptr,
    sc_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    dsh_ptr,
    dsc_ptr,
    stride_xm,
    stride_dym,
    stride_scm,
    stride_dxm,
    stride_dshm,
    stride_dscm,
    D: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSHIFT: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)
    if EVEN_D:
        dy = tl.load(dy_ptr + row * stride_dym + offs_d).to(tl.float32)
        if NEED_DX or NEED_DSCALE:
            x = tl.load(x_ptr + row * stride_xm + offs_d).to(tl.float32)
            xhat = (x - mean) * rstd
        if NEED_DSHIFT:
            tl.store(dsh_ptr + row * stride_dshm + offs_d, dy.to(dsh_ptr.dtype.element_ty))
        if NEED_DSCALE:
            tl.store(dsc_ptr + row * stride_dscm + offs_d, (dy * xhat).to(dsc_ptr.dtype.element_ty))
        if NEED_DX:
            sc = tl.load(sc_ptr + row * stride_scm + offs_d).to(tl.float32)
            g = dy * (1.0 + sc)
            c1 = tl.sum(g, axis=0) * inv_d
            c2 = tl.sum(g * xhat, axis=0) * inv_d
            dx = (g - c1 - xhat * c2) * rstd
            tl.store(dx_ptr + row * stride_dxm + offs_d, dx.to(dx_ptr.dtype.element_ty))
    else:
        dy = tl.load(dy_ptr + row * stride_dym + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if NEED_DX or NEED_DSCALE:
            x = tl.load(x_ptr + row * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            xhat = tl.where(d_mask, (x - mean) * rstd, 0.0)
        if NEED_DSHIFT:
            tl.store(dsh_ptr + row * stride_dshm + offs_d, dy.to(dsh_ptr.dtype.element_ty), mask=d_mask)
        if NEED_DSCALE:
            tl.store(dsc_ptr + row * stride_dscm + offs_d, (dy * xhat).to(dsc_ptr.dtype.element_ty), mask=d_mask)
        if NEED_DX:
            sc = tl.load(sc_ptr + row * stride_scm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            g = tl.where(d_mask, dy * (1.0 + sc), 0.0)
            c1 = tl.sum(g, axis=0) * inv_d
            c2 = tl.sum(g * xhat, axis=0) * inv_d
            dx = (g - c1 - xhat * c2) * rstd
            tl.store(dx_ptr + row * stride_dxm + offs_d, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)


@_triton_jit
def _adaln_ln_bwd_packed_kernel(
    x_ptr,
    dy_ptr,
    sc_ptr,
    sid_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    dsh_fp32_ptr,
    dsc_fp32_ptr,
    N,
    stride_xm,
    stride_dym,
    stride_scb,
    stride_dxm,
    rows_per_cta,
    D: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSHIFT: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, N)
    if r_start >= r_end:
        return

    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    if EVEN_D:
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
    else:
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_dsh = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_dsc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DSHIFT:
                tl.atomic_add(dsh_fp32_ptr + cur_sid * D + offs_d, acc_dsh, mask=d_mask)
                acc_dsh = tl.zeros([BLOCK_D], dtype=tl.float32)
            if NEED_DSCALE:
                tl.atomic_add(dsc_fp32_ptr + cur_sid * D + offs_d, acc_dsc, mask=d_mask)
                acc_dsc = tl.zeros([BLOCK_D], dtype=tl.float32)
            cur_sid = sid
            if EVEN_D:
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
            else:
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        mean = tl.load(mean_ptr + r)
        rstd = tl.load(rstd_ptr + r)
        if EVEN_D:
            dy = tl.load(dy_ptr + r * stride_dym + offs_d).to(tl.float32)
            if NEED_DX or NEED_DSCALE:
                x = tl.load(x_ptr + r * stride_xm + offs_d).to(tl.float32)
                xhat = (x - mean) * rstd
            if NEED_DSHIFT:
                acc_dsh += dy
            if NEED_DSCALE:
                acc_dsc += dy * xhat
            if NEED_DX:
                g = dy * (1.0 + sc)
                c1 = tl.sum(g, axis=0) * inv_d
                c2 = tl.sum(g * xhat, axis=0) * inv_d
                dx = (g - c1 - xhat * c2) * rstd
                tl.store(dx_ptr + r * stride_dxm + offs_d, dx.to(dx_ptr.dtype.element_ty))
        else:
            dy = tl.load(dy_ptr + r * stride_dym + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if NEED_DX or NEED_DSCALE:
                x = tl.load(x_ptr + r * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                xhat = tl.where(d_mask, (x - mean) * rstd, 0.0)
            if NEED_DSHIFT:
                acc_dsh += dy
            if NEED_DSCALE:
                acc_dsc += dy * xhat
            if NEED_DX:
                g = tl.where(d_mask, dy * (1.0 + sc), 0.0)
                c1 = tl.sum(g, axis=0) * inv_d
                c2 = tl.sum(g * xhat, axis=0) * inv_d
                dx = (g - c1 - xhat * c2) * rstd
                tl.store(dx_ptr + r * stride_dxm + offs_d, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)

    if NEED_DSHIFT:
        tl.atomic_add(dsh_fp32_ptr + cur_sid * D + offs_d, acc_dsh, mask=d_mask)
    if NEED_DSCALE:
        tl.atomic_add(dsc_fp32_ptr + cur_sid * D + offs_d, acc_dsc, mask=d_mask)


@_triton_jit
def _reduce_batch_chunks_kernel(
    p_ptr,
    o_ptr,
    num_chunks,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_b = b * num_chunks * D
    d64 = tl.full((), D, dtype=tl.int64)
    for c in range(0, num_chunks):
        acc += tl.load(p_ptr + base_b + c * d64 + offs_d, mask=mask, other=0.0)
    tl.store(o_ptr + b * D + offs_d, acc.to(o_ptr.dtype.element_ty), mask=mask)


def _classify_mod_mode(
    x: torch.Tensor,
    mod: torch.Tensor,
    sample_ids: Optional[torch.Tensor],
) -> int:
    """Classify AdaLN / res-gate broadcast mode without SymInt specialization:
    0 = batched (x viewed as (B, L, D), mod as (B, D))
    1 = per-token (x viewed as (M, D), mod as (M, D))
    2 = packed compact with sample_ids (x viewed as (N, D), mod as (B, D), sample_ids (N,))
    """
    if sample_ids is not None:
        return 2
    if x.ndim == 3:
        if mod.ndim == 2 or (mod.ndim == 3 and mod.shape[1] == 1):
            return 0
        if mod.ndim == 3:
            return 1
    if x.ndim == 2:
        if mod.ndim == 2 and mod.shape[0] == 1 and x.shape[0] != 1:
            return 0
        if mod.ndim == 2:
            return 1
    raise ValueError(
        f"Incompatible shapes for modulation broadcast: x={tuple(x.shape)}, mod={tuple(mod.shape)}"
    )


if _HAS_TRITON:

    @triton_op("bluflow_anima::adaln_layernorm_bwd", mutates_args=())
    def _adaln_layernorm_bwd_op(
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        dy: torch.Tensor,
        sample_ids: Optional[torch.Tensor],
        need_dx: bool,
        need_dshift: bool,
        need_dscale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        mode = _classify_mod_mode(x, scale, sample_ids)

        dx = torch.empty_like(x) if need_dx else x.new_empty((0,))
        dsh = torch.zeros_like(shift) if need_dshift else shift.new_empty((0,))
        dsc = torch.zeros_like(scale) if need_dscale else scale.new_empty((0,))

        BLOCK_D = max(64, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        nw = 8 if BLOCK_D >= 2048 else 4

        xc = x.contiguous()
        dyc = dy.contiguous()
        scc = scale.contiguous()

        with torch.cuda.device(x.device):
            if mode == 0:
                if x.ndim == 3:
                    B, L = x.shape[0], x.shape[1]
                else:
                    B, L = 1, x.shape[0]
                x3 = xc.reshape(B, L, D)
                dy3 = dyc.reshape(B, L, D)
                sc2 = scc.reshape(B, D)
                dx3 = dx.reshape(B, L, D) if need_dx else x3

                if need_dshift or need_dscale:
                    num_chunks = 128
                    rows_per_cta = (L + num_chunks - 1) // num_chunks
                else:
                    rows_per_cta = 4
                    num_chunks = (L + rows_per_cta - 1) // rows_per_cta

                pdsh = torch.empty((B, num_chunks, D), device=x.device, dtype=torch.float32) if need_dshift else x3
                pdsc = torch.empty((B, num_chunks, D), device=x.device, dtype=torch.float32) if need_dscale else x3

                wrap_triton(_adaln_ln_bwd_batched_kernel)[(num_chunks, B)](
                    x3, dy3, sc2, mean, rstd, dx3, pdsh, pdsc,
                    L, num_chunks,
                    x3.stride(0), x3.stride(1),
                    dy3.stride(0), dy3.stride(1),
                    sc2.stride(0),
                    dx3.stride(0), dx3.stride(1),
                    rows_per_cta,
                    D=D,
                    NEED_DX=need_dx, NEED_DSHIFT=need_dshift, NEED_DSCALE=need_dscale,
                    BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
                RED_BD = 256
                if need_dshift:
                    dsh2 = dsh.reshape(B, D)
                    wrap_triton(_reduce_batch_chunks_kernel)[(B, (D + RED_BD - 1) // RED_BD)](
                        pdsh, dsh2, num_chunks, D=D, BLOCK_D=RED_BD, num_warps=4,
                    )
                if need_dscale:
                    dsc2 = dsc.reshape(B, D)
                    wrap_triton(_reduce_batch_chunks_kernel)[(B, (D + RED_BD - 1) // RED_BD)](
                        pdsc, dsc2, num_chunks, D=D, BLOCK_D=RED_BD, num_warps=4,
                    )
            elif mode == 1:
                M = x.numel() // D
                x2 = xc.reshape(M, D)
                dy2 = dyc.reshape(M, D)
                sc2 = scc.reshape(M, D)
                dx2 = dx.reshape(M, D) if need_dx else x2
                dsh2 = dsh.reshape(M, D) if need_dshift else x2
                dsc2 = dsc.reshape(M, D) if need_dscale else x2
                wrap_triton(_adaln_ln_bwd_pertoken_kernel)[(M,)](
                    x2, dy2, sc2, mean, rstd, dx2, dsh2, dsc2,
                    x2.stride(0), dy2.stride(0), sc2.stride(0),
                    dx2.stride(0), dsh2.stride(0), dsc2.stride(0),
                    D=D,
                    NEED_DX=need_dx, NEED_DSHIFT=need_dshift, NEED_DSCALE=need_dscale,
                    BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
            else:
                N = x.numel() // D
                B = scale.numel() // D
                x2 = xc.reshape(N, D)
                dy2 = dyc.reshape(N, D)
                sc2 = scc.reshape(B, D)
                dx2 = dx.reshape(N, D) if need_dx else x2
                sid = sample_ids.to(torch.int32).contiguous().reshape(N)
                dsh_fp32 = torch.zeros((B, D), device=x.device, dtype=torch.float32) if need_dshift else x2
                dsc_fp32 = torch.zeros((B, D), device=x.device, dtype=torch.float32) if need_dscale else x2
                rows_per_cta = 32
                wrap_triton(_adaln_ln_bwd_packed_kernel)[((N + rows_per_cta - 1) // rows_per_cta,)](
                    x2, dy2, sc2, sid, mean, rstd, dx2, dsh_fp32, dsc_fp32,
                    N, x2.stride(0), dy2.stride(0), sc2.stride(0), dx2.stride(0),
                    rows_per_cta,
                    D=D,
                    NEED_DX=need_dx, NEED_DSHIFT=need_dshift, NEED_DSCALE=need_dscale,
                    BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
                if need_dshift:
                    dsh = dsh_fp32.to(shift.dtype).reshape_as(shift)
                if need_dscale:
                    dsc = dsc_fp32.to(scale.dtype).reshape_as(scale)

        return dx, dsh, dsc

    @triton_op("bluflow_anima::adaln_layernorm_fwd", mutates_args=())
    def _adaln_layernorm_fwd_op(
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        eps: float,
        sample_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        M_total = x.numel() // D
        mode = _classify_mod_mode(x, scale, sample_ids)

        y = torch.empty_like(x)
        mean = torch.empty((M_total,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((M_total,), device=x.device, dtype=torch.float32)

        BLOCK_D = max(64, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        nw = 8 if BLOCK_D >= 2048 else 4

        xc = x.contiguous()
        shc = shift.contiguous()
        scc = scale.contiguous()

        with torch.cuda.device(x.device):
            if mode == 0:
                if x.ndim == 3:
                    B, L = x.shape[0], x.shape[1]
                else:
                    B, L = 1, x.shape[0]
                x3 = xc.reshape(B, L, D)
                sh2 = shc.reshape(B, D)
                sc2 = scc.reshape(B, D)
                y3 = y.reshape(B, L, D)
                rows_per_cta = 4
                wrap_triton(_adaln_ln_fwd_batched_kernel)[((L + rows_per_cta - 1) // rows_per_cta, B)](
                    x3, sh2, sc2, y3, mean, rstd, L,
                    x3.stride(0), x3.stride(1),
                    sh2.stride(0), sc2.stride(0),
                    y3.stride(0), y3.stride(1),
                    float(eps), rows_per_cta,
                    D=D, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
            elif mode == 1:
                M = M_total
                x2 = xc.reshape(M, D)
                sh2 = shc.reshape(M, D)
                sc2 = scc.reshape(M, D)
                y2 = y.reshape(M, D)
                wrap_triton(_adaln_ln_fwd_pertoken_kernel)[(M,)](
                    x2, sh2, sc2, y2, mean, rstd,
                    x2.stride(0), sh2.stride(0), sc2.stride(0), y2.stride(0),
                    float(eps),
                    D=D, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
            else:
                N = M_total
                B = scale.numel() // D
                x2 = xc.reshape(N, D)
                sh2 = shc.reshape(B, D)
                sc2 = scc.reshape(B, D)
                y2 = y.reshape(N, D)
                sid = sample_ids.to(torch.int32).contiguous().reshape(N)
                rows_per_cta = 8
                wrap_triton(_adaln_ln_fwd_packed_kernel)[((N + rows_per_cta - 1) // rows_per_cta,)](
                    x2, sh2, sc2, sid, y2, mean, rstd, N,
                    x2.stride(0), sh2.stride(0), sc2.stride(0), y2.stride(0),
                    float(eps), rows_per_cta,
                    D=D, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
        return y, mean, rstd

    def _adaln_layernorm_setup_context(ctx, inputs, output):
        x, shift, scale, _eps, sample_ids = inputs
        _y, mean, rstd = output
        ctx.save_for_backward(x, shift, scale, mean, rstd, sample_ids)

    def _adaln_layernorm_backward(ctx, dy, _dmean, _drstd):
        x, shift, scale, mean, rstd, sample_ids = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dshift = ctx.needs_input_grad[1]
        need_dscale = ctx.needs_input_grad[2]
        if not (need_dx or need_dshift or need_dscale):
            return (None,) * 5
        dx, dsh, dsc = _adaln_layernorm_bwd_op(
            x, shift, scale, mean, rstd, dy, sample_ids,
            need_dx, need_dshift, need_dscale,
        )
        return (
            dx if need_dx else None,
            dsh if need_dshift else None,
            dsc if need_dscale else None,
            None,
            None,
        )

    _adaln_layernorm_fwd_op.register_autograd(
        _adaln_layernorm_backward,
        setup_context=_adaln_layernorm_setup_context,
    )


def _broadcast_mod_pytorch(
    x: torch.Tensor,
    mod: torch.Tensor,
    sample_ids: Optional[torch.Tensor],
) -> torch.Tensor:
    D = x.shape[-1]
    if sample_ids is not None:
        m2 = mod.float().reshape(-1, D)
        gathered = m2.index_select(0, sample_ids.long().reshape(-1))
        return gathered.reshape_as(x)
    if mod.shape == x.shape:
        return mod.float()
    if x.ndim == 3 and mod.ndim == 2 and mod.shape[0] == x.shape[0]:
        return mod.float().unsqueeze(1)
    return mod.float()


def _adaln_layernorm_pytorch(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
    sample_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    D = x.shape[-1]
    sh = _broadcast_mod_pytorch(x, shift, sample_ids)
    sc = _broadcast_mod_pytorch(x, scale, sample_ids)
    xn = F.layer_norm(x.float(), (D,), None, None, eps)
    return (xn * (1.0 + sc) + sh).to(x.dtype)


def anima_adaln_layernorm(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
    sample_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ``(1 + scale) * LayerNorm(x, elementwise_affine=False, eps) + shift``."""
    D = x.shape[-1]
    if (
        _kernel_enabled(x.device, _ENABLE_ADALN_LAYERNORM)
        and D <= 8192
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        y, _, _ = _adaln_layernorm_fwd_op(x, shift, scale, float(eps), sample_ids)
        return y
    return _adaln_layernorm_pytorch(x, shift, scale, float(eps), sample_ids)


# ============================================================================
# 4. Fused Residual + Gate * Out: x + gate * out
# ============================================================================

@_triton_jit
def _res_gate_fwd_batched_kernel(
    x_ptr,
    out_ptr,
    gate_ptr,
    y_ptr,
    stride_xb,
    stride_xl,
    stride_ob,
    stride_ol,
    stride_gb,
    stride_yb,
    stride_yl,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    if EVEN_D:
        xv = tl.load(x_ptr + b * stride_xb + r * stride_xl + offs_d).to(tl.float32)
        ov = tl.load(out_ptr + b * stride_ob + r * stride_ol + offs_d).to(tl.float32)
        gv = tl.load(gate_ptr + b * stride_gb + offs_d).to(tl.float32)
        tl.store(y_ptr + b * stride_yb + r * stride_yl + offs_d, (xv + gv * ov).to(y_ptr.dtype.element_ty))
    else:
        d_mask = offs_d < D
        xv = tl.load(x_ptr + b * stride_xb + r * stride_xl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        ov = tl.load(out_ptr + b * stride_ob + r * stride_ol + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        gv = tl.load(gate_ptr + b * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + b * stride_yb + r * stride_yl + offs_d, (xv + gv * ov).to(y_ptr.dtype.element_ty), mask=d_mask)


@_triton_jit
def _res_gate_fwd_pertoken_kernel(
    x_ptr,
    out_ptr,
    gate_ptr,
    y_ptr,
    numel,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ov = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, (xv + gv * ov).to(y_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _res_gate_fwd_packed_kernel(
    x_ptr,
    out_ptr,
    gate_ptr,
    sid_ptr,
    y_ptr,
    stride_xm,
    stride_om,
    stride_gb,
    stride_ym,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + r).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    if EVEN_D:
        xv = tl.load(x_ptr + r * stride_xm + offs_d).to(tl.float32)
        ov = tl.load(out_ptr + r * stride_om + offs_d).to(tl.float32)
        gv = tl.load(gate_ptr + sid * stride_gb + offs_d).to(tl.float32)
        tl.store(y_ptr + r * stride_ym + offs_d, (xv + gv * ov).to(y_ptr.dtype.element_ty))
    else:
        d_mask = offs_d < D
        xv = tl.load(x_ptr + r * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        ov = tl.load(out_ptr + r * stride_om + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        gv = tl.load(gate_ptr + sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + r * stride_ym + offs_d, (xv + gv * ov).to(y_ptr.dtype.element_ty), mask=d_mask)


@_triton_jit
def _res_gate_bwd_batched_kernel(
    dy_ptr,
    out_ptr,
    gate_ptr,
    dout_ptr,
    pdg_ptr,
    L,
    num_chunks,
    stride_dyb,
    stride_dyl,
    stride_ob,
    stride_ol,
    stride_gb,
    stride_dob,
    stride_dol,
    rows_per_cta,
    D: tl.constexpr,
    NEED_DOUT: tl.constexpr,
    NEED_DGATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    chunk_id = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    if NEED_DOUT:
        if EVEN_D:
            g = tl.load(gate_ptr + b * stride_gb + offs_d).to(tl.float32)
        else:
            g = tl.load(gate_ptr + b * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_dg = tl.zeros([BLOCK_D], dtype=tl.float32)
    r_start = chunk_id * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, L)
    dy_b = dy_ptr + b * stride_dyb
    o_b = out_ptr + b * stride_ob
    do_b = dout_ptr + b * stride_dob

    for r in range(r_start, r_end):
        if EVEN_D:
            dyv = tl.load(dy_b + r * stride_dyl + offs_d).to(tl.float32)
            if NEED_DOUT:
                tl.store(do_b + r * stride_dol + offs_d, (dyv * g).to(dout_ptr.dtype.element_ty))
            if NEED_DGATE:
                ov = tl.load(o_b + r * stride_ol + offs_d).to(tl.float32)
                acc_dg += dyv * ov
        else:
            dyv = tl.load(dy_b + r * stride_dyl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if NEED_DOUT:
                tl.store(do_b + r * stride_dol + offs_d, (dyv * g).to(dout_ptr.dtype.element_ty), mask=d_mask)
            if NEED_DGATE:
                ov = tl.load(o_b + r * stride_ol + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                acc_dg += dyv * ov

    if NEED_DGATE:
        tl.store(pdg_ptr + (b * num_chunks + chunk_id) * D + offs_d, acc_dg, mask=d_mask)


@_triton_jit
def _res_gate_bwd_pertoken_kernel(
    dy_ptr,
    out_ptr,
    gate_ptr,
    dout_ptr,
    dgate_ptr,
    numel,
    NEED_DOUT: tl.constexpr,
    NEED_DGATE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
    mask = offs < numel
    dyv = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_DOUT:
        gv = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dout_ptr + offs, (dyv * gv).to(dout_ptr.dtype.element_ty), mask=mask)
    if NEED_DGATE:
        ov = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dgate_ptr + offs, (dyv * ov).to(dgate_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _res_gate_bwd_packed_kernel(
    dy_ptr,
    out_ptr,
    gate_ptr,
    sid_ptr,
    dout_ptr,
    dg_fp32_ptr,
    N,
    stride_dym,
    stride_om,
    stride_gb,
    stride_dom,
    rows_per_cta,
    D: tl.constexpr,
    NEED_DOUT: tl.constexpr,
    NEED_DGATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    r_start = pid_r * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, N)
    if r_start >= r_end:
        return

    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    if NEED_DOUT:
        if EVEN_D:
            g = tl.load(gate_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
        else:
            g = tl.load(gate_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    acc_dg = tl.zeros([BLOCK_D], dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DGATE:
                tl.atomic_add(dg_fp32_ptr + cur_sid * D + offs_d, acc_dg, mask=d_mask)
                acc_dg = tl.zeros([BLOCK_D], dtype=tl.float32)
            cur_sid = sid
            if NEED_DOUT:
                if EVEN_D:
                    g = tl.load(gate_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
                else:
                    g = tl.load(gate_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if EVEN_D:
            dyv = tl.load(dy_ptr + r * stride_dym + offs_d).to(tl.float32)
            if NEED_DOUT:
                tl.store(dout_ptr + r * stride_dom + offs_d, (dyv * g).to(dout_ptr.dtype.element_ty))
            if NEED_DGATE:
                ov = tl.load(out_ptr + r * stride_om + offs_d).to(tl.float32)
                acc_dg += dyv * ov
        else:
            dyv = tl.load(dy_ptr + r * stride_dym + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if NEED_DOUT:
                tl.store(dout_ptr + r * stride_dom + offs_d, (dyv * g).to(dout_ptr.dtype.element_ty), mask=d_mask)
            if NEED_DGATE:
                ov = tl.load(out_ptr + r * stride_om + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                acc_dg += dyv * ov

    if NEED_DGATE:
        tl.atomic_add(dg_fp32_ptr + cur_sid * D + offs_d, acc_dg, mask=d_mask)


if _HAS_TRITON:

    @triton_op("bluflow_anima::res_gate_bwd", mutates_args=())
    def _res_gate_bwd_op(
        out: torch.Tensor,
        gate: torch.Tensor,
        dy: torch.Tensor,
        sample_ids: Optional[torch.Tensor],
        need_dout: bool,
        need_dgate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        D = out.shape[-1]
        mode = _classify_mod_mode(out, gate, sample_ids)

        dout = torch.empty_like(out) if need_dout else out.new_empty((0,))
        dgate = torch.zeros_like(gate) if need_dgate else gate.new_empty((0,))
        if not (need_dout or need_dgate):
            return dout, dgate

        BLOCK_D = max(64, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        nw = 8 if BLOCK_D >= 2048 else 4

        oc = out.contiguous()
        gc = gate.contiguous()
        dyc = dy.contiguous()

        with torch.cuda.device(out.device):
            if mode == 0:
                if out.ndim == 3:
                    B, L = out.shape[0], out.shape[1]
                else:
                    B, L = 1, out.shape[0]
                dy3 = dyc.reshape(B, L, D)
                o3 = oc.reshape(B, L, D)
                g2 = gc.reshape(B, D)
                do3 = dout.reshape(B, L, D) if need_dout else o3

                if need_dgate:
                    num_chunks = 128
                    rows_per_cta = (L + num_chunks - 1) // num_chunks
                else:
                    rows_per_cta = 4
                    num_chunks = (L + rows_per_cta - 1) // rows_per_cta

                pdg = torch.empty((B, num_chunks, D), device=out.device, dtype=torch.float32) if need_dgate else o3
                wrap_triton(_res_gate_bwd_batched_kernel)[(num_chunks, B)](
                    dy3, o3, g2, do3, pdg, L, num_chunks,
                    dy3.stride(0), dy3.stride(1),
                    o3.stride(0), o3.stride(1),
                    g2.stride(0),
                    do3.stride(0), do3.stride(1),
                    rows_per_cta,
                    D=D, NEED_DOUT=need_dout, NEED_DGATE=need_dgate,
                    BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
                if need_dgate:
                    RED_BD = 256
                    dg2 = dgate.reshape(B, D)
                    wrap_triton(_reduce_batch_chunks_kernel)[(B, (D + RED_BD - 1) // RED_BD)](
                        pdg, dg2, num_chunks, D=D, BLOCK_D=RED_BD, num_warps=4,
                    )
            elif mode == 1:
                numel = oc.numel()
                BLOCK_E = 1024
                wrap_triton(_res_gate_bwd_pertoken_kernel)[((numel + BLOCK_E - 1) // BLOCK_E,)](
                    dyc, oc, gc,
                    dout if need_dout else oc,
                    dgate if need_dgate else gc,
                    numel,
                    NEED_DOUT=need_dout, NEED_DGATE=need_dgate,
                    BLOCK_E=BLOCK_E, num_warps=4,
                )
            else:
                N = out.numel() // D
                B = gate.numel() // D
                dy2 = dyc.reshape(N, D)
                o2 = oc.reshape(N, D)
                g2 = gc.reshape(B, D)
                do2 = dout.reshape(N, D) if need_dout else o2
                sid = sample_ids.to(torch.int32).contiguous().reshape(N)
                dg_fp32 = torch.zeros((B, D), device=out.device, dtype=torch.float32) if need_dgate else o2
                rows_per_cta = 32
                wrap_triton(_res_gate_bwd_packed_kernel)[((N + rows_per_cta - 1) // rows_per_cta,)](
                    dy2, o2, g2, sid, do2, dg_fp32, N,
                    dy2.stride(0), o2.stride(0), g2.stride(0), do2.stride(0),
                    rows_per_cta,
                    D=D, NEED_DOUT=need_dout, NEED_DGATE=need_dgate,
                    BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
                if need_dgate:
                    dgate = dg_fp32.to(gate.dtype).reshape_as(gate)

        return dout, dgate

    @triton_op("bluflow_anima::res_gate_fwd", mutates_args=())
    def _res_gate_fwd_op(
        x: torch.Tensor,
        out: torch.Tensor,
        gate: torch.Tensor,
        sample_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        D = x.shape[-1]
        mode = _classify_mod_mode(x, gate, sample_ids)
        y = torch.empty_like(x)

        BLOCK_D = max(64, _next_pow2(D))
        EVEN_D = D == BLOCK_D
        nw = 8 if BLOCK_D >= 2048 else 4

        xc = x.contiguous()
        oc = out.contiguous()
        gc = gate.contiguous()

        with torch.cuda.device(x.device):
            if mode == 0:
                if x.ndim == 3:
                    B, L = x.shape[0], x.shape[1]
                else:
                    B, L = 1, x.shape[0]
                x3 = xc.reshape(B, L, D)
                o3 = oc.reshape(B, L, D)
                g2 = gc.reshape(B, D)
                y3 = y.reshape(B, L, D)
                wrap_triton(_res_gate_fwd_batched_kernel)[(L, B)](
                    x3, o3, g2, y3,
                    x3.stride(0), x3.stride(1),
                    o3.stride(0), o3.stride(1),
                    g2.stride(0),
                    y3.stride(0), y3.stride(1),
                    D=D, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
            elif mode == 1:
                numel = xc.numel()
                BLOCK_E = 1024
                wrap_triton(_res_gate_fwd_pertoken_kernel)[((numel + BLOCK_E - 1) // BLOCK_E,)](
                    xc, oc, gc, y, numel, BLOCK_E=BLOCK_E, num_warps=4,
                )
            else:
                N = x.numel() // D
                B = gate.numel() // D
                x2 = xc.reshape(N, D)
                o2 = oc.reshape(N, D)
                g2 = gc.reshape(B, D)
                y2 = y.reshape(N, D)
                sid = sample_ids.to(torch.int32).contiguous().reshape(N)
                wrap_triton(_res_gate_fwd_packed_kernel)[(N,)](
                    x2, o2, g2, sid, y2,
                    x2.stride(0), o2.stride(0), g2.stride(0), y2.stride(0),
                    D=D, BLOCK_D=BLOCK_D, EVEN_D=EVEN_D, num_warps=nw,
                )
        return y

    def _res_gate_setup_context(ctx, inputs, output):
        x, out, gate, sample_ids = inputs
        ctx.save_for_backward(out, gate, sample_ids)
        ctx.x_dtype = x.dtype

    def _res_gate_backward(ctx, dy):
        out, gate, sample_ids = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dout = ctx.needs_input_grad[1]
        need_dgate = ctx.needs_input_grad[2]
        dx = (dy if dy.dtype == ctx.x_dtype else dy.to(ctx.x_dtype)) if need_dx else None
        if not (need_dout or need_dgate):
            return dx, None, None, None
        dout, dgate = _res_gate_bwd_op(out, gate, dy, sample_ids, need_dout, need_dgate)
        return (
            dx,
            dout if need_dout else None,
            dgate if need_dgate else None,
            None,
        )

    _res_gate_fwd_op.register_autograd(
        _res_gate_backward,
        setup_context=_res_gate_setup_context,
    )


def _res_gate_pytorch(
    x: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor,
    sample_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    g = _broadcast_mod_pytorch(x, gate, sample_ids)
    return (x.float() + g * out.float()).to(x.dtype)


def anima_res_gate(
    x: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor,
    sample_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused residual + gated update: ``x + gate * out``."""
    if x.shape != out.shape:
        raise ValueError(f"anima_res_gate expects matching x/out shapes, got {tuple(x.shape)} vs {tuple(out.shape)}")
    D = x.shape[-1]
    default_flag = _ENABLE_RES_GATE_PACKED if sample_ids is not None else _ENABLE_RES_GATE_DENSE
    if (
        _kernel_enabled(x.device, default_flag)
        and D <= 8192
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _res_gate_fwd_op(x, out, gate, sample_ids)
    return _res_gate_pytorch(x, out, gate, sample_ids)


__all__ = [
    "anima_kernels_enabled",
    "warmup_anima_kernels_cache",
    "anima_flash_cross_attn",
    "anima_qk_rmsnorm_rope3d",
    "anima_qk_rmsnorm",
    "anima_adaln_layernorm",
    "anima_res_gate",
]
