"""Fused CUDA/Triton kernels for MND + SDNQTensor updates and Nexus trial shifts.

Eliminates ~30 eager HBM passes and per-tensor SDNQ Python dequant/requant
overhead on 2B+ full-finetune models (such as Anima with ``quant.mode="training"``
and ``optimizer.kind="mnd"`` + ``train.grad_align="nexus"``):

1. ``sm89_mnd_step_2d``: Fused single-sweep MND step supporting both
   row-wise INT8 ``SDNQTensor`` and dense BF16/FP32 parameters, with either
   group-32 UINT8 ``SDNQTensor`` or FP32 momentum buffers, including centered
   residuals, ``angular_ball`` geodesic updates, cautious masking, and unbiased
   Philox stochastic quantization directly in registers (zero ``.item()`` syncs
   and zero ``(m, n)`` FP32 intermediate allocations).
2. ``sm89_nexus_shift_sdnq`` / ``sm89_nexus_shift_dense``: Single-pass fused
   Nexus normalized direction accumulation + deterministic trial-weight shift
   for row-wise INT8 ``SDNQTensor`` and dense BF16/FP32 parameters.

Automatically active on CUDA with Triton unless disabled via
``BLUFLOW_SM89_KERNELS=0``. Falls back cleanly to eager PyTorch on CPU, FP64,
Hadamard/SVD-quantized tensors, Kahan buffers, or ``num_sweeps > 1``.
"""
from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _triton_jit(fn):
    if _HAS_TRITON:
        return triton.jit(fn)

    def _unavail(*_a, **_kw):
        raise RuntimeError("Triton is required for fused MND/Nexus kernels")

    return _unavail


_BF16_SM_CACHE: dict[int, bool] = {}


def _device_supports_bf16_triton(device: torch.device) -> bool:
    """Return True when ``device`` is SM 8.0+ (hardware BF16 supported by Triton PTX)."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _BF16_SM_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) >= (8, 0)
        _BF16_SM_CACHE[idx] = cached
    return cached


def _has_bf16_tensor(*tensors: Any) -> bool:
    """Return True if any non-None tensor or SDNQ backing buffer has dtype ``torch.bfloat16``."""
    for t in tensors:
        if t is None:
            continue
        if getattr(t, "dtype", None) == torch.bfloat16:
            return True
        if hasattr(t, "sdnq_dequantizer"):
            for attr in ("weight", "scale", "zero_point"):
                sub = getattr(t, attr, None)
                if sub is not None and getattr(sub, "dtype", None) == torch.bfloat16:
                    return True
    return False


def mnd_kernels_enabled(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    flag = os.environ.get("BLUFLOW_SM89_KERNELS", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    return True


def is_plain_int8_rowwise_sdnq(t: Any) -> bool:
    """Return True for contiguous row-wise INT8 SDNQTensor without Hadamard/SVD/zero_point."""
    if not hasattr(t, "sdnq_dequantizer"):
        return False
    deq = t.sdnq_dequantizer
    if getattr(deq, "weights_dtype", None) != "int8":
        return False
    if getattr(deq, "group_size", None) != -1:
        return False
    if getattr(deq, "use_hadamard", False) or getattr(deq, "use_svd", False):
        return False
    w = getattr(t, "weight", None)
    s = getattr(t, "scale", None)
    zp = getattr(t, "zero_point", None)
    if w is None or s is None or zp is not None:
        return False
    if w.ndim != 2 or w.dtype != torch.int8 or not w.is_contiguous():
        return False
    if s.dtype != torch.float32 or s.numel() != w.shape[0] or not s.is_contiguous():
        return False
    return True


def is_plain_uint8_g32_sdnq(t: Any, m: int, n: int) -> bool:
    """Return True for contiguous group-32 UINT8 SDNQTensor momentum buffer."""
    if not hasattr(t, "sdnq_dequantizer"):
        return False
    if n % 32 != 0:
        return False
    deq = t.sdnq_dequantizer
    if getattr(deq, "weights_dtype", None) != "uint8":
        return False
    if getattr(deq, "group_size", None) != 32:
        return False
    if getattr(deq, "use_hadamard", False) or getattr(deq, "use_svd", False):
        return False
    w = getattr(t, "weight", None)
    s = getattr(t, "scale", None)
    zp = getattr(t, "zero_point", None)
    if w is None or s is None or zp is None:
        return False
    g = n // 32
    if w.dtype != torch.uint8 or w.numel() != m * n or not w.is_contiguous():
        return False
    if s.dtype != torch.float32 or s.numel() != m * g or not s.is_contiguous():
        return False
    if zp.dtype != torch.float32 or zp.numel() != m * g or not zp.is_contiguous():
        return False
    return True


# ============================================================================
# 1. Fused Nexus Shift Kernels (SDNQ row-wise INT8 + dense BF16/FP32)
# ============================================================================


@_triton_jit
def _nexus_shift_sdnq_kernel(
    orig_w_ptr,
    orig_s_ptr,
    grad_ptr,
    u_sum_ptr,
    out_w_ptr,
    out_s_ptr,
    inv_norm_ptr,
    gamma,
    N,
    FIRST_STEP: tl.constexpr,
    NEED_SHIFT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    inv_norm = tl.load(inv_norm_ptr).to(tl.float32)
    orig_s = tl.load(orig_s_ptr + row).to(tl.float32)
    row_off = row * N

    if NEED_SHIFT:
        # Sub-pass 1: update u_sum and compute row amax of shifted weights.
        amax = 0.0
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            u = g * inv_norm
            if FIRST_STEP:
                u_tot = u
            else:
                u_prev = tl.load(u_sum_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                u_tot = u_prev + u
            tl.store(u_sum_ptr + row_off + offs, u_tot, mask=mask)
            ow = tl.load(orig_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            p_sh = ow * orig_s - gamma * u_tot
            blk_max = tl.max(tl.where(mask, tl.abs(p_sh), 0.0), axis=0)
            amax = tl.maximum(amax, blk_max)

        new_s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
        inv_new_s = 1.0 / new_s
        tl.store(out_s_ptr + row, new_s)

        # Sub-pass 2: deterministic INT8 quantization of shifted weights (DDP bit-identical).
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            ow = tl.load(orig_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            u_tot = tl.load(u_sum_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            p_sh = ow * orig_s - gamma * u_tot
            q = tl.clamp(tl.extra.cuda.libdevice.rint(p_sh * inv_new_s), -127.0, 127.0).to(tl.int8)
            tl.store(out_w_ptr + row_off + offs, q, mask=mask)
    else:
        # Final inner step: only accumulate u_sum; skip dead weight requantization.
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            u = g * inv_norm
            if FIRST_STEP:
                u_tot = u
            else:
                u_prev = tl.load(u_sum_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                u_tot = u_prev + u
            tl.store(u_sum_ptr + row_off + offs, u_tot, mask=mask)


@_triton_jit
def _nexus_shift_dense_kernel(
    orig_ptr,
    grad_ptr,
    u_sum_ptr,
    out_ptr,
    inv_norm_ptr,
    gamma,
    numel,
    FIRST_STEP: tl.constexpr,
    NEED_SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    inv_norm = tl.load(inv_norm_ptr).to(tl.float32)
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = g * inv_norm
    if FIRST_STEP:
        u_tot = u
    else:
        u_prev = tl.load(u_sum_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_tot = u_prev + u
    tl.store(u_sum_ptr + offs, u_tot, mask=mask)
    if NEED_SHIFT:
        orig = tl.load(orig_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, orig - gamma * u_tot, mask=mask)


def sm89_nexus_shift_sdnq(
    p: torch.Tensor,
    orig_w: torch.Tensor,
    orig_s: torch.Tensor,
    grad: torch.Tensor,
    u_sum: torch.Tensor,
    inv_norm_t: torch.Tensor,
    gamma: float,
    *,
    first_step: bool,
    need_shift: bool,
) -> None:
    """Single-launch fused Nexus u_sum update + deterministic INT8 SDNQTensor trial shift."""
    dev = p.weight.device
    M, N = p.weight.shape
    if not _device_supports_bf16_triton(dev) and _has_bf16_tensor(
        orig_w, orig_s, grad, u_sum, inv_norm_t, p.weight, p.scale
    ):
        u = grad.to(dtype=torch.float32) * inv_norm_t.to(dtype=torch.float32)
        u_tot = u if first_step else (u_sum.to(dtype=torch.float32) + u)
        u_sum.copy_(u_tot.to(dtype=u_sum.dtype))
        if need_shift:
            p_sh = (
                orig_w.to(dtype=torch.float32) * orig_s.to(dtype=torch.float32).view(M, 1)
                - float(gamma) * u_tot.view(M, N)
            )
            new_s = p_sh.abs().amax(dim=1).clamp_min(1e-12) * (1.0 / 127.0)
            q = torch.round(p_sh / new_s.view(M, 1)).clamp(-127.0, 127.0).to(torch.int8)
            p.scale.view(M).copy_(new_s)
            p.weight.copy_(q)
        return

    g2 = grad.contiguous().view(M, N)
    u2 = u_sum.view(M, N)
    BLOCK_N = min(2048, max(64, triton.next_power_of_2(N)))
    nw = 8 if BLOCK_N >= 1024 else 4
    with torch.cuda.device(dev):
        _nexus_shift_sdnq_kernel[(M,)](
            orig_w,
            orig_s.view(M),
            g2,
            u2,
            p.weight,
            p.scale.view(M),
            inv_norm_t,
            float(gamma),
            N,
            FIRST_STEP=first_step,
            NEED_SHIFT=need_shift,
            BLOCK_N=BLOCK_N,
            num_warps=nw,
            num_stages=2,
        )


def sm89_nexus_shift_dense(
    p: torch.Tensor,
    orig: torch.Tensor,
    grad: torch.Tensor,
    u_sum: torch.Tensor,
    inv_norm_t: torch.Tensor,
    gamma: float,
    *,
    first_step: bool,
    need_shift: bool,
) -> None:
    """Single-launch fused Nexus u_sum update + dense BF16/FP32 trial shift."""
    dev = p.device
    if not _device_supports_bf16_triton(dev) and _has_bf16_tensor(
        p, orig, grad, u_sum, inv_norm_t
    ):
        u = grad.to(dtype=torch.float32) * inv_norm_t.to(dtype=torch.float32)
        u_tot = u if first_step else (u_sum.to(dtype=torch.float32) + u)
        u_sum.copy_(u_tot.to(dtype=u_sum.dtype))
        if need_shift:
            p.data.copy_((orig.to(dtype=torch.float32) - float(gamma) * u_tot).to(dtype=p.dtype))
        return

    numel = p.numel()
    BLOCK = 1024
    grid = (triton.cdiv(numel, BLOCK),)
    with torch.cuda.device(dev):
        _nexus_shift_dense_kernel[grid](
            orig.contiguous(),
            grad.contiguous(),
            u_sum,
            p.data,
            inv_norm_t,
            float(gamma),
            numel,
            FIRST_STEP=first_step,
            NEED_SHIFT=need_shift,
            BLOCK=BLOCK,
            num_warps=4,
            num_stages=2,
        )


# ============================================================================
# 2. Fused MND Step Kernels (SDNQ row-wise INT8 / dense p + UINT8-g32 / FP32 m)
# ============================================================================


@_triton_jit
def _mnd_pass1_r_kernel(
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    r_anchor_ptr,
    c_anchor_ptr,
    r_plus_ptr,
    N,
    prior_w,
    sample_w_div_n,
    eps,
    CENTERED: tl.constexpr,
    M_QUANT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-wise pass 1: compute r_plus[row] without allocating x_sq."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    r_dot = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        if CENTERED:
            if M_QUANT:
                grp = (row_off + offs) // 32
                mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                m_old = mw * ms + mzp
            else:
                m_old = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            x = g - m_old
        else:
            x = g
        c_val = tl.load(c_anchor_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        inv_c = 1.0 / tl.maximum(c_val, eps)
        r_dot += tl.sum(tl.where(mask, x * x * inv_c, 0.0), axis=0)

    r_anc = tl.load(r_anchor_ptr + row).to(tl.float32)
    tl.store(r_plus_ptr + row, prior_w * r_anc + sample_w_div_n * r_dot)


@_triton_jit
def _mnd_pass2_c_and_m_kernel(
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    r_plus_ptr,
    c_part_ptr,
    M,
    N,
    beta,
    one_minus_beta,
    eps,
    seed,
    CENTERED: tl.constexpr,
    M_QUANT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """2D-tiled pass 2: compute column partial sums for c_plus AND update m_buf in-place."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    flat = offs_m[:, None] * N + offs_n[None, :]

    g = tl.load(grad_ptr + flat, mask=mask, other=0.0).to(tl.float32)
    if M_QUANT:
        grp = flat // 32
        mw = tl.load(m_w_ptr + flat, mask=mask, other=0).to(tl.float32)
        ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
        mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
        m_old = mw * ms + mzp
    else:
        m_old = tl.load(m_w_ptr + flat, mask=mask, other=0.0).to(tl.float32)

    x = (g - m_old) if CENTERED else g
    r_val = tl.load(r_plus_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
    inv_r = 1.0 / tl.maximum(r_val, eps)
    c_col = tl.sum(tl.where(mask, (x * x) * inv_r[:, None], 0.0), axis=0)
    tl.store(c_part_ptr + pid_m * N + offs_n, c_col, mask=mask_n)

    # Update momentum EMA: M_t = beta * M_{t-1} + (1 - beta) * G_t
    m_new = beta * m_old + one_minus_beta * g
    if M_QUANT:
        # BN is a multiple of 32 (e.g. 256 -> 8 groups of 32); quantize all groups in registers.
        G_TILE: tl.constexpr = BN // 32
        m_3d = tl.reshape(m_new, (BM, G_TILE, 32))
        vmin = tl.min(m_3d, axis=2)  # (BM, G_TILE)
        vmax = tl.max(m_3d, axis=2)  # (BM, G_TILE)
        sc = (vmax - vmin) * (1.0 / 255.0)
        safe_inv_sc = tl.where(sc > 0.0, 1.0 / tl.where(sc > 0.0, sc, 1.0), 0.0)
        vals_3d = (m_3d - vmin[:, :, None]) * safe_inv_sc[:, :, None]
        vals_2d = tl.reshape(vals_3d, (BM, BN))
        # Unbiased Philox stochastic rounding to uint8 [0, 255].
        rnd = tl.rand(seed, flat.to(tl.int32))
        q = tl.clamp(tl.floor(vals_2d + rnd), 0.0, 255.0).to(tl.uint8)
        tl.store(m_w_ptr + flat, q, mask=mask)

        n_groups = N // 32
        offs_g = pid_n * G_TILE + tl.arange(0, G_TILE).to(tl.int64)
        mask_g = mask_m[:, None] & (offs_g[None, :] < n_groups)
        g_flat = offs_m[:, None] * n_groups + offs_g[None, :]
        tl.store(m_s_ptr + g_flat, sc, mask=mask_g)
        tl.store(m_zp_ptr + g_flat, vmin, mask=mask_g)
    else:
        tl.store(m_w_ptr + flat, m_new, mask=mask)


@_triton_jit
def _mnd_pass3a_ball_stats_kernel(
    p_w_ptr,
    p_s_ptr,
    kahan_ptr,
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    isqrt_r_ptr,
    isqrt_c_ptr,
    u_sq_out,
    p_sq_out,
    u_dot_p_out,
    g_dot_p_out,
    N,
    P_SDNQ: tl.constexpr,
    HAS_KAHAN: tl.constexpr,
    M_QUANT: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-wise reduction for angular_ball: sum(u^2), sum(p^2), sum(u*p), sum(g*p)."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    ir = tl.load(isqrt_r_ptr + row).to(tl.float32)
    ps = tl.load(p_s_ptr + row).to(tl.float32) if P_SDNQ else 1.0

    u_sq = 0.0
    p_sq = 0.0
    u_dp = 0.0
    g_dp = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if M_QUANT:
            grp = (row_off + offs) // 32
            mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            m_val = mw * ms + mzp
        else:
            m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        u = (m_val * ir) * ic

        if P_SDNQ:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
        else:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_KAHAN:
                pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)

        u_sq += tl.sum(tl.where(mask, u * u, 0.0), axis=0)
        p_sq += tl.sum(tl.where(mask, pw * pw, 0.0), axis=0)
        u_dp += tl.sum(tl.where(mask, u * pw, 0.0), axis=0)
        if CAUTIOUS:
            g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            g_dp += tl.sum(tl.where(mask, g * pw, 0.0), axis=0)

    tl.store(u_sq_out + row, u_sq)
    tl.store(p_sq_out + row, p_sq)
    tl.store(u_dot_p_out + row, u_dp)
    if CAUTIOUS:
        tl.store(g_dot_p_out + row, g_dp)


@_triton_jit
def _mnd_pass3b_cautious_perp_kernel(
    p_w_ptr,
    p_s_ptr,
    kahan_ptr,
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    isqrt_r_ptr,
    isqrt_c_ptr,
    scalars_ptr,  # [u_scale, inv_r, u_par_scaled, g_par]
    c_dot_p_out,
    c_sq_out,
    N,
    P_SDNQ: tl.constexpr,
    HAS_KAHAN: tl.constexpr,
    M_QUANT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-wise reduction for cautious tangent u_perp: sum(u_perp_m * p_hat), sum(u_perp_m^2)."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    u_scale = tl.load(scalars_ptr + 0).to(tl.float32)
    inv_r = tl.load(scalars_ptr + 1).to(tl.float32)
    u_par = tl.load(scalars_ptr + 2).to(tl.float32)
    g_par = tl.load(scalars_ptr + 3).to(tl.float32)

    ir = tl.load(isqrt_r_ptr + row).to(tl.float32) * u_scale
    ps = tl.load(p_s_ptr + row).to(tl.float32) if P_SDNQ else 1.0

    c_dp = 0.0
    c_sq = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if M_QUANT:
            grp = (row_off + offs) // 32
            mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            m_val = mw * ms + mzp
        else:
            m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        u = (m_val * ir) * ic

        if P_SDNQ:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
        else:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_KAHAN:
                pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        p_hat = pw * inv_r

        g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        u_perp = u - u_par * p_hat
        g_perp = g - g_par * p_hat
        u_perp_m = tl.where((u_perp * g_perp) > 0.0, u_perp, 0.0)
        c_dp += tl.sum(tl.where(mask, u_perp_m * p_hat, 0.0), axis=0)
        c_sq += tl.sum(tl.where(mask, u_perp_m * u_perp_m, 0.0), axis=0)

    tl.store(c_dot_p_out + row, c_dp)
    tl.store(c_sq_out + row, c_sq)


@_triton_jit
def _mnd_pass4_ball_update_kernel(
    p_w_ptr,
    p_s_ptr,
    kahan_ptr,
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    isqrt_r_ptr,
    isqrt_c_ptr,
    # [u_scale, inv_r, u_par, g_par, c_reorth, coef_p, coef_u]
    params_ptr,
    N,
    seed,
    P_SDNQ: tl.constexpr,
    USE_SR: tl.constexpr,
    HAS_KAHAN: tl.constexpr,
    P_BF16_SR: tl.constexpr,
    M_QUANT: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused geodesic angular_ball update + INT8 SR / BF16 Kahan / BF16 SR in registers."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    u_scale = tl.load(params_ptr + 0).to(tl.float32)
    inv_r = tl.load(params_ptr + 1).to(tl.float32)
    u_par = tl.load(params_ptr + 2).to(tl.float32)
    g_par = tl.load(params_ptr + 3).to(tl.float32)
    c_reorth = tl.load(params_ptr + 4).to(tl.float32)
    coef_p = tl.load(params_ptr + 5).to(tl.float32)
    coef_u = tl.load(params_ptr + 6).to(tl.float32)

    ir = tl.load(isqrt_r_ptr + row).to(tl.float32) * u_scale
    ps = tl.load(p_s_ptr + row).to(tl.float32) if P_SDNQ else 1.0

    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if M_QUANT:
            grp = (row_off + offs) // 32
            mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            m_val = mw * ms + mzp
        else:
            m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        u = (m_val * ir) * ic

        if P_SDNQ:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
        else:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_KAHAN:
                pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        p_hat = pw * inv_r

        u_perp = u - u_par * p_hat
        if CAUTIOUS:
            g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            g_perp = g - g_par * p_hat
            u_perp = tl.where((u_perp * g_perp) > 0.0, u_perp, 0.0) - c_reorth * p_hat

        p_new = coef_p * p_hat - coef_u * u_perp

        if P_SDNQ:
            amax = tl.max(tl.where(mask, tl.abs(p_new), 0.0), axis=0)
            new_s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
            vals = p_new * (1.0 / new_s)
            if USE_SR:
                rnd = tl.rand(seed, (row_off + offs).to(tl.int32))
                q = tl.clamp(tl.floor(vals + rnd), -127.0, 127.0).to(tl.int8)
            else:
                q = tl.clamp(tl.extra.cuda.libdevice.rint(vals), -127.0, 127.0).to(tl.int8)
            tl.store(p_s_ptr + row, new_s)
            tl.store(p_w_ptr + row_off + offs, q, mask=mask)
        elif HAS_KAHAN:
            p_low = p_new.to(tl.bfloat16)
            tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
            tl.store(kahan_ptr + row_off + offs, p_new - p_low.to(tl.float32), mask=mask)
        elif P_BF16_SR:
            bits = p_new.to(tl.uint32, bitcast=True)
            u16 = tl.randint(seed, (row_off + offs).to(tl.int32)).to(tl.uint32) & 0xFFFF
            can_sr = ((bits & 0x7F800000) != 0x7F800000) & ((bits & 0x7FFF0000) != 0x7F7F0000)
            p_low = tl.where(can_sr, (bits + u16) & 0xFFFF0000, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)
            tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
        else:
            tl.store(p_w_ptr + row_off + offs, p_new, mask=mask)
    else:
        # Multi-tile row (e.g. N = 8192): compute amax first when P_SDNQ, then quantize/store.
        if P_SDNQ:
            amax = 0.0
            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                u = (m_val * ir) * ic
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
                p_hat = pw * inv_r
                u_perp = u - u_par * p_hat
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    g_perp = g - g_par * p_hat
                    u_perp = tl.where((u_perp * g_perp) > 0.0, u_perp, 0.0) - c_reorth * p_hat
                p_new = coef_p * p_hat - coef_u * u_perp
                blk_max = tl.max(tl.where(mask, tl.abs(p_new), 0.0), axis=0)
                amax = tl.maximum(amax, blk_max)

            new_s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
            inv_new_s = 1.0 / new_s
            tl.store(p_s_ptr + row, new_s)

            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                u = (m_val * ir) * ic
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
                p_hat = pw * inv_r
                u_perp = u - u_par * p_hat
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    g_perp = g - g_par * p_hat
                    u_perp = tl.where((u_perp * g_perp) > 0.0, u_perp, 0.0) - c_reorth * p_hat
                p_new = coef_p * p_hat - coef_u * u_perp
                vals = p_new * inv_new_s
                if USE_SR:
                    rnd = tl.rand(seed, (row_off + offs).to(tl.int32))
                    q = tl.clamp(tl.floor(vals + rnd), -127.0, 127.0).to(tl.int8)
                else:
                    q = tl.clamp(tl.extra.cuda.libdevice.rint(vals), -127.0, 127.0).to(tl.int8)
                tl.store(p_w_ptr + row_off + offs, q, mask=mask)
        else:
            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                u = (m_val * ir) * ic
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_KAHAN:
                    pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                p_hat = pw * inv_r
                u_perp = u - u_par * p_hat
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    g_perp = g - g_par * p_hat
                    u_perp = tl.where((u_perp * g_perp) > 0.0, u_perp, 0.0) - c_reorth * p_hat
                p_new = coef_p * p_hat - coef_u * u_perp
                if HAS_KAHAN:
                    p_low = p_new.to(tl.bfloat16)
                    tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
                    tl.store(kahan_ptr + row_off + offs, p_new - p_low.to(tl.float32), mask=mask)
                elif P_BF16_SR:
                    bits = p_new.to(tl.uint32, bitcast=True)
                    u16 = tl.randint(seed, (row_off + offs).to(tl.int32)).to(tl.uint32) & 0xFFFF
                    can_sr = ((bits & 0x7F800000) != 0x7F800000) & ((bits & 0x7FFF0000) != 0x7F7F0000)
                    p_low = tl.where(can_sr, (bits + u16) & 0xFFFF0000, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)
                    tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
                else:
                    tl.store(p_w_ptr + row_off + offs, p_new, mask=mask)


@_triton_jit
def _mnd_pass4_euc_update_kernel(
    p_w_ptr,
    p_s_ptr,
    kahan_ptr,
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    isqrt_r_ptr,
    isqrt_c_ptr,
    caut_scale_ptr,
    lr,
    wd_mul,
    N,
    seed,
    P_SDNQ: tl.constexpr,
    USE_SR: tl.constexpr,
    HAS_KAHAN: tl.constexpr,
    P_BF16_SR: tl.constexpr,
    M_QUANT: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused Euclidean MND update (+ cautious + weight decay + INT8 SR / BF16 Kahan / BF16 SR)."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    c_scale = tl.load(caut_scale_ptr).to(tl.float32) if CAUTIOUS else 1.0
    ir = tl.load(isqrt_r_ptr + row).to(tl.float32) * (lr * c_scale)
    ps = tl.load(p_s_ptr + row).to(tl.float32) if P_SDNQ else 1.0

    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if M_QUANT:
            grp = (row_off + offs) // 32
            mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            m_val = mw * ms + mzp
        else:
            m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        du = (m_val * ir) * ic
        if CAUTIOUS:
            g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            du = tl.where((du * g) > 0.0, du, 0.0)
        if P_SDNQ:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
        else:
            pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_KAHAN:
                pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        p_new = pw * wd_mul - du
        if P_SDNQ:
            amax = tl.max(tl.where(mask, tl.abs(p_new), 0.0), axis=0)
            new_s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
            vals = p_new * (1.0 / new_s)
            if USE_SR:
                rnd = tl.rand(seed, (row_off + offs).to(tl.int32))
                q = tl.clamp(tl.floor(vals + rnd), -127.0, 127.0).to(tl.int8)
            else:
                q = tl.clamp(tl.extra.cuda.libdevice.rint(vals), -127.0, 127.0).to(tl.int8)
            tl.store(p_s_ptr + row, new_s)
            tl.store(p_w_ptr + row_off + offs, q, mask=mask)
        elif HAS_KAHAN:
            p_low = p_new.to(tl.bfloat16)
            tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
            tl.store(kahan_ptr + row_off + offs, p_new - p_low.to(tl.float32), mask=mask)
        elif P_BF16_SR:
            bits = p_new.to(tl.uint32, bitcast=True)
            u16 = tl.randint(seed, (row_off + offs).to(tl.int32)).to(tl.uint32) & 0xFFFF
            can_sr = ((bits & 0x7F800000) != 0x7F800000) & ((bits & 0x7FFF0000) != 0x7F7F0000)
            p_low = tl.where(can_sr, (bits + u16) & 0xFFFF0000, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)
            tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
        else:
            tl.store(p_w_ptr + row_off + offs, p_new, mask=mask)
    else:
        if P_SDNQ:
            amax = 0.0
            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                du = (m_val * ir) * ic
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    du = tl.where((du * g) > 0.0, du, 0.0)
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
                p_new = pw * wd_mul - du
                amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(p_new), 0.0), axis=0))
            new_s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
            inv_new_s = 1.0 / new_s
            tl.store(p_s_ptr + row, new_s)
            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                du = (m_val * ir) * ic
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    du = tl.where((du * g) > 0.0, du, 0.0)
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32) * ps
                p_new = pw * wd_mul - du
                vals = p_new * inv_new_s
                if USE_SR:
                    rnd = tl.rand(seed, (row_off + offs).to(tl.int32))
                    q = tl.clamp(tl.floor(vals + rnd), -127.0, 127.0).to(tl.int8)
                else:
                    q = tl.clamp(tl.extra.cuda.libdevice.rint(vals), -127.0, 127.0).to(tl.int8)
                tl.store(p_w_ptr + row_off + offs, q, mask=mask)
        else:
            for start in range(0, N, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < N
                ic = tl.load(isqrt_c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M_QUANT:
                    grp = (row_off + offs) // 32
                    mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
                    ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
                    m_val = mw * ms + mzp
                else:
                    m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                du = (m_val * ir) * ic
                if CAUTIOUS:
                    g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                    du = tl.where((du * g) > 0.0, du, 0.0)
                pw = tl.load(p_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_KAHAN:
                    pw = pw + tl.load(kahan_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
                p_new = pw * wd_mul - du
                if HAS_KAHAN:
                    p_low = p_new.to(tl.bfloat16)
                    tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
                    tl.store(kahan_ptr + row_off + offs, p_new - p_low.to(tl.float32), mask=mask)
                elif P_BF16_SR:
                    bits = p_new.to(tl.uint32, bitcast=True)
                    u16 = tl.randint(seed, (row_off + offs).to(tl.int32)).to(tl.uint32) & 0xFFFF
                    can_sr = ((bits & 0x7F800000) != 0x7F800000) & ((bits & 0x7FFF0000) != 0x7F7F0000)
                    p_low = tl.where(can_sr, (bits + u16) & 0xFFFF0000, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)
                    tl.store(p_w_ptr + row_off + offs, p_low, mask=mask)
                else:
                    tl.store(p_w_ptr + row_off + offs, p_new, mask=mask)


@_triton_jit
def _mnd_euc_cautious_mean_kernel(
    grad_ptr,
    m_w_ptr,
    m_s_ptr,
    m_zp_ptr,
    agree_out,
    N,
    M_QUANT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Count sign agreement between M_t (same sign as u since r,c > 0) and g."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * N
    cnt = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        g = tl.load(grad_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        if M_QUANT:
            grp = (row_off + offs) // 32
            mw = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(m_s_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            mzp = tl.load(m_zp_ptr + grp, mask=mask, other=0.0).to(tl.float32)
            m_val = mw * ms + mzp
        else:
            m_val = tl.load(m_w_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        cnt += tl.sum(tl.where(mask & ((m_val * g) > 0.0), 1.0, 0.0), axis=0)
    tl.store(agree_out + row, cnt)


def can_use_fused_mnd_2d(
    p: torch.Tensor,
    m_state: Any,
    *,
    num_sweeps: int,
    needs_kahan: bool,
    m_offloaded: bool,
    use_angular_ball: bool,
    grad: Optional[torch.Tensor] = None,
) -> bool:
    if not mnd_kernels_enabled(p.device):
        return False
    if num_sweeps != 1 or m_offloaded:
        return False
    g_check = grad if grad is not None else p.grad
    if not _device_supports_bf16_triton(p.device):
        # Guard against compiling tl.bfloat16 PTX on SM < 8.0 (e.g. Turing / Tesla T4).
        if _has_bf16_tensor(p, g_check, m_state):
            return False
    if needs_kahan and (hasattr(p, "sdnq_dequantizer") or p.dtype != torch.bfloat16):
        return False
    if p.ndim < 2 or p.dtype == torch.float64:
        return False
    m = p.shape[0]
    n = p.numel() // m
    if m < 32 or n < 32:
        return False
    p_ok = is_plain_int8_rowwise_sdnq(p) or (
        not hasattr(p, "sdnq_dequantizer")
        and p.dtype in (torch.bfloat16, torch.float32)
        and p.is_contiguous()
    )
    if not p_ok:
        return False
    if hasattr(m_state, "sdnq_dequantizer"):
        if not is_plain_uint8_g32_sdnq(m_state, m, n):
            return False
    else:
        if m_state.dtype != torch.float32 or not m_state.is_contiguous():
            return False
    return True


@_triton_jit
def _mnd_finalize_rc_kernel(
    r_plus_ptr,
    r_buf_ptr,
    c_part_ptr,
    c_buf_ptr,
    isqrt_r_ptr,
    isqrt_c_ptr,
    M,
    N,
    NUM_M,
    prior_w,
    sample_w_div_m,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-block kernel: reduce c_part, trace-balance (r, c), and write isqrt_r/isqrt_c."""
    # Pass A: compute c_trace_w = dot(1/max(r_plus, eps), r_buf) / M, and r_sum = sum(r_plus)
    r_dot = 0.0
    r_sum = 0.0
    for start_m in range(0, M, BLOCK_M):
        om = start_m + tl.arange(0, BLOCK_M)
        mm = om < M
        rp = tl.load(r_plus_ptr + om, mask=mm, other=0.0).to(tl.float32)
        rb = tl.load(r_buf_ptr + om, mask=mm, other=0.0).to(tl.float32)
        inv_rp = tl.where(mm, 1.0 / tl.maximum(rp, eps), 0.0)
        r_dot += tl.sum(inv_rp * rb, axis=0)
        r_sum += tl.sum(tl.where(mm, rp, 0.0), axis=0)
    prior_c_scale = prior_w * (r_dot / M)

    # Pass B: compute c_plus[j] and c_sum = sum(c_plus) (store c_plus temporarily into c_part[0, j])
    c_sum = 0.0
    for start_n in range(0, N, BLOCK_N):
        on = start_n + tl.arange(0, BLOCK_N)
        mn = on < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for pm in range(0, NUM_M):
            acc += tl.load(c_part_ptr + pm * N + on, mask=mn, other=0.0).to(tl.float32)
        cb = tl.load(c_buf_ptr + on, mask=mn, other=0.0).to(tl.float32)
        cp = prior_c_scale * cb + sample_w_div_m * acc
        tl.store(c_part_ptr + on, cp, mask=mn)
        c_sum += tl.sum(tl.where(mn, cp, 0.0), axis=0)

    alpha = tl.sqrt(tl.maximum(c_sum, eps) / tl.maximum(r_sum, eps))
    inv_alpha = 1.0 / alpha

    # Pass C: write balanced r_buf, isqrt_r, c_buf, isqrt_c
    for start_m in range(0, M, BLOCK_M):
        om = start_m + tl.arange(0, BLOCK_M)
        mm = om < M
        rp = tl.load(r_plus_ptr + om, mask=mm, other=0.0).to(tl.float32)
        r_new = rp * alpha
        tl.store(r_buf_ptr + om, r_new, mask=mm)
        tl.store(isqrt_r_ptr + om, tl.rsqrt(tl.maximum(r_new, eps)), mask=mm)

    for start_n in range(0, N, BLOCK_N):
        on = start_n + tl.arange(0, BLOCK_N)
        mn = on < N
        cp = tl.load(c_part_ptr + on, mask=mn, other=0.0).to(tl.float32)
        c_new = cp * inv_alpha
        tl.store(c_buf_ptr + on, c_new, mask=mn)
        tl.store(isqrt_c_ptr + on, tl.rsqrt(tl.maximum(c_new, eps)), mask=mn)


@_triton_jit
def _mnd_ball_scalars_a_kernel(
    u_sq_ptr,
    p_sq_ptr,
    u_dp_ptr,
    g_dp_ptr,
    scalars_out,  # [u_scale, inv_r, u_par, g_par, u_sq_total, r]
    M,
    numel,
    clip,
    norm_eps,
    HAS_CLIP: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    u_sq = 0.0
    p_sq = 0.0
    u_dp = 0.0
    g_dp = 0.0
    for start_m in range(0, M, BLOCK_M):
        om = start_m + tl.arange(0, BLOCK_M)
        mm = om < M
        u_sq += tl.sum(tl.load(u_sq_ptr + om, mask=mm, other=0.0), axis=0)
        p_sq += tl.sum(tl.load(p_sq_ptr + om, mask=mm, other=0.0), axis=0)
        u_dp += tl.sum(tl.load(u_dp_ptr + om, mask=mm, other=0.0), axis=0)
        if CAUTIOUS:
            g_dp += tl.sum(tl.load(g_dp_ptr + om, mask=mm, other=0.0), axis=0)

    r = tl.sqrt(p_sq)
    inv_r = 1.0 / tl.maximum(r, norm_eps)
    if HAS_CLIP:
        u_rms = tl.sqrt(u_sq / numel + norm_eps * norm_eps)
        u_scale = 1.0 / tl.maximum(u_rms / clip, 1.0)
    else:
        u_scale = 1.0
    u_par = u_dp * u_scale * inv_r
    g_par = (g_dp * inv_r) if CAUTIOUS else 0.0

    tl.store(scalars_out + 0, u_scale)
    tl.store(scalars_out + 1, inv_r)
    tl.store(scalars_out + 2, u_par)
    tl.store(scalars_out + 3, g_par)
    tl.store(scalars_out + 4, u_sq)
    tl.store(scalars_out + 5, r)


@_triton_jit
def _mnd_ball_scalars_b_kernel(
    scalars_a_ptr,  # [u_scale, inv_r, u_par, g_par, u_sq_total, r]
    c_dp_ptr,
    c_sq_ptr,
    r_ref_ptr,
    lr_ptr,
    params_out,  # [u_scale, inv_r, u_par, g_par, c_reorth, coef_p, coef_u]
    M,
    sqrt_numel,
    weight_decay,
    clip_ref,
    norm_eps,
    CAUTIOUS: tl.constexpr,
    HAS_WD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    u_scale = tl.load(scalars_a_ptr + 0).to(tl.float32)
    inv_r = tl.load(scalars_a_ptr + 1).to(tl.float32)
    u_par = tl.load(scalars_a_ptr + 2).to(tl.float32)
    g_par = tl.load(scalars_a_ptr + 3).to(tl.float32)
    u_sq = tl.load(scalars_a_ptr + 4).to(tl.float32)
    r = tl.load(scalars_a_ptr + 5).to(tl.float32)
    r_ref = tl.load(r_ref_ptr).to(tl.float32)
    lr = tl.load(lr_ptr).to(tl.float32)

    if CAUTIOUS:
        c_dp = 0.0
        c_sq = 0.0
        for start_m in range(0, M, BLOCK_M):
            om = start_m + tl.arange(0, BLOCK_M)
            mm = om < M
            c_dp += tl.sum(tl.load(c_dp_ptr + om, mask=mm, other=0.0), axis=0)
            c_sq += tl.sum(tl.load(c_sq_ptr + om, mask=mm, other=0.0), axis=0)
        c_reorth = c_dp
        u_perp_norm = tl.sqrt(tl.maximum(c_sq - c_reorth * c_reorth, 0.0))
        u_par_eff = tl.where((u_par * g_par) > 0.0, u_par, 0.0)
    else:
        c_reorth = 0.0
        u_perp_norm = tl.sqrt(tl.maximum(u_sq * u_scale * u_scale - u_par * u_par, 0.0))
        u_par_eff = u_par

    radius_ref = r_ref * sqrt_numel
    if HAS_WD:
        radius_max = radius_ref / weight_decay
        radius_cap = tl.minimum(radius_ref, radius_max)
    else:
        radius_max = 1e38
        radius_cap = radius_ref

    s_perp = tl.minimum(u_perp_norm / (sqrt_numel * clip_ref), 1.0)
    y_atan = lr * s_perp * tl.maximum(r, radius_cap)
    x_atan = tl.maximum(r, norm_eps)
    theta = tl.extra.cuda.libdevice.atan2(y_atan, x_atan)

    r_new = tl.maximum(r - lr * u_par_eff, 0.0)
    if HAS_WD:
        r_new = tl.minimum(r_new, radius_max)

    active = u_perp_norm > norm_eps
    coef_p = tl.where(active, r_new * tl.cos(theta), r_new)
    coef_u = tl.where(active, r_new * tl.sin(theta) / tl.maximum(u_perp_norm, norm_eps), 0.0)

    tl.store(params_out + 0, u_scale)
    tl.store(params_out + 1, inv_r)
    tl.store(params_out + 2, u_par)
    tl.store(params_out + 3, g_par)
    tl.store(params_out + 4, c_reorth)
    tl.store(params_out + 5, coef_p)
    tl.store(params_out + 6, coef_u)


_SCRATCH_CACHE: dict[int, dict[str, torch.Tensor]] = {}


def _get_scratch(device: torch.device, m: int, n: int, num_m: int) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _SCRATCH_CACHE.get(idx)
    if buf is None:
        buf = {}
        _SCRATCH_CACHE[idx] = buf
    need_rows = max(m, 8192)
    need_cols = max(n, 8192)
    need_cp = max(num_m * n, 256 * 8192)
    if "rows" not in buf or buf["rows"].shape[1] < need_rows:
        # 8 row vectors: r_plus, isqrt_r, u_sq, p_sq, u_dp, g_dp, c_dp, c_sq
        buf["rows"] = torch.empty((8, need_rows), device=device, dtype=torch.float32)
    if "isqrt_c" not in buf or buf["isqrt_c"].numel() < need_cols:
        buf["isqrt_c"] = torch.empty((need_cols,), device=device, dtype=torch.float32)
    if "c_part" not in buf or buf["c_part"].numel() < need_cp:
        buf["c_part"] = torch.empty((need_cp,), device=device, dtype=torch.float32)
    if "scalars" not in buf:
        buf["scalars"] = torch.empty((16,), device=device, dtype=torch.float32)
    return buf


def sm89_mnd_step_2d(
    p: torch.Tensor,
    grad_2d: torch.Tensor,
    m_state: Any,
    r_buf: torch.Tensor,
    c_buf: torch.Tensor,
    r_ref: Optional[torch.Tensor],
    lr_t: torch.Tensor,
    beta: float,
    prior_w: float,
    sample_w: float,
    eps: float,
    weight_decay: float,
    centered: bool,
    use_angular_ball: bool,
    angular_ball_clip: Optional[float],
    cautious: bool,
    seed_m: int,
    seed_p: int,
    kahan_comp: Optional[torch.Tensor] = None,
    bf16_sr: bool = False,
) -> None:
    """Execute one fused GPU MND update step on a 2D+ parameter (zero CPU-GPU syncs, zero allocs)."""
    m, n = grad_2d.shape
    device = grad_2d.device
    p_sdnq = hasattr(p, "sdnq_dequantizer")
    m_quant = hasattr(m_state, "sdnq_dequantizer")
    if not _device_supports_bf16_triton(device) and _has_bf16_tensor(
        p, grad_2d, m_state, r_buf, c_buf, r_ref, lr_t, kahan_comp
    ):
        from .mnd import _mnd_step_param

        state_dtype = r_buf.dtype
        m_work = m_state.dequantize(dtype=state_dtype) if m_quant else m_state
        if p_sdnq:
            p_work = p.dequantize(dtype=state_dtype).contiguous().view(m, n)
            _mnd_step_param(
                p_work, grad_2d, m_work, r_buf, c_buf, r_ref, None,
                lr_t, beta, prior_w, sample_w, eps, weight_decay,
                centered, 1, use_angular_ball, angular_ball_clip, cautious,
            )
            p.copy_(p_work.view(p.shape))
        else:
            p_data = p.detach()
            p_contig = p_data.is_contiguous()
            p_2d = p_data.view(m, n) if p_contig else p_data.contiguous().view(m, n)
            _mnd_step_param(
                p_2d, grad_2d, m_work, r_buf, c_buf, r_ref, kahan_comp,
                lr_t, beta, prior_w, sample_w, eps, weight_decay,
                centered, 1, use_angular_ball, angular_ball_clip, cautious,
            )
            if not p_contig:
                p.copy_(p_2d.view(p.shape))
        if m_quant:
            m_state.copy_(m_work)
        return

    use_sr = bool(getattr(p.sdnq_dequantizer, "use_stochastic_rounding", True)) if p_sdnq else False
    has_kahan = (not p_sdnq) and (kahan_comp is not None) and (p.dtype == torch.bfloat16)
    p_bf16_sr = (not p_sdnq) and (not has_kahan) and bf16_sr and (p.dtype == torch.bfloat16)

    p_w = p.weight if p_sdnq else p.detach().view(m, n)
    p_s = p.scale.view(m) if p_sdnq else r_buf
    kahan_buf = kahan_comp.view(m, n) if has_kahan else r_buf
    m_w = m_state.weight.view(m, n) if m_quant else m_state
    m_s = m_state.scale.view(m, n // 32) if m_quant else r_buf
    m_zp = m_state.zero_point.view(m, n // 32) if m_quant else r_buf

    BLOCK_N = min(2048, max(64, triton.next_power_of_2(n)))
    nw_row = 8 if BLOCK_N >= 1024 else 4

    BM = 32
    BN = 256 if (n % 256 == 0 or not m_quant) else 32
    num_m = triton.cdiv(m, BM)
    num_n = triton.cdiv(n, BN)

    with torch.cuda.device(device):
        scratch = _get_scratch(device, m, n, num_m)
        rows = scratch["rows"]
        r_plus = rows[0]
        isqrt_r = rows[1]
        u_sq_row = rows[2]
        p_sq_row = rows[3]
        u_dp_row = rows[4]
        g_dp_row = rows[5]
        c_dp_row = rows[6]
        c_sq_row = rows[7]
        isqrt_c = scratch["isqrt_c"]
        c_part = scratch["c_part"]
        scalars_a = scratch["scalars"][:8]
        params_vec = scratch["scalars"][8:]

        # Pass 1: r_plus
        _mnd_pass1_r_kernel[(m,)](
            grad_2d,
            m_w,
            m_s,
            m_zp,
            r_buf,
            c_buf,
            r_plus,
            n,
            float(prior_w),
            float(sample_w) / float(n),
            float(eps),
            CENTERED=centered,
            M_QUANT=m_quant,
            BLOCK_N=BLOCK_N,
            num_warps=nw_row,
            num_stages=2,
        )

        # Pass 2: c_plus partial sums + in-place m_state EMA update (+ stochastic uint8 quant if M_QUANT)
        _mnd_pass2_c_and_m_kernel[(num_m, num_n)](
            grad_2d,
            m_w,
            m_s,
            m_zp,
            r_plus,
            c_part,
            m,
            n,
            float(beta),
            float(1.0 - beta),
            float(eps),
            int(seed_m) & 0x7FFFFFFF,
            CENTERED=centered,
            M_QUANT=m_quant,
            BM=BM,
            BN=BN,
            num_warps=4,
            num_stages=2,
        )

        # Single-block finalize (r_buf, c_buf, isqrt_r, isqrt_c) on GPU
        _mnd_finalize_rc_kernel[(1,)](
            r_plus,
            r_buf,
            c_part,
            c_buf,
            isqrt_r,
            isqrt_c,
            m,
            n,
            num_m,
            float(prior_w),
            float(sample_w) / float(m),
            float(eps),
            BLOCK_M=1024,
            BLOCK_N=1024,
            num_warps=4,
            num_stages=2,
        )

        single_tile = n <= BLOCK_N

        if use_angular_ball:
            numel = float(m * n)
            norm_eps = max(float(eps), 1e-12)

            _mnd_pass3a_ball_stats_kernel[(m,)](
                p_w,
                p_s,
                kahan_buf,
                grad_2d,
                m_w,
                m_s,
                m_zp,
                isqrt_r,
                isqrt_c,
                u_sq_row,
                p_sq_row,
                u_dp_row,
                g_dp_row,
                n,
                P_SDNQ=p_sdnq,
                HAS_KAHAN=has_kahan,
                M_QUANT=m_quant,
                CAUTIOUS=cautious,
                BLOCK_N=BLOCK_N,
                num_warps=nw_row,
                num_stages=2,
            )

            _mnd_ball_scalars_a_kernel[(1,)](
                u_sq_row,
                p_sq_row,
                u_dp_row,
                g_dp_row,
                scalars_a,
                m,
                numel,
                float(angular_ball_clip) if angular_ball_clip is not None else 1.0,
                norm_eps,
                HAS_CLIP=(angular_ball_clip is not None),
                CAUTIOUS=cautious,
                BLOCK_M=1024,
                num_warps=4,
                num_stages=2,
            )

            if cautious:
                _mnd_pass3b_cautious_perp_kernel[(m,)](
                    p_w,
                    p_s,
                    kahan_buf,
                    grad_2d,
                    m_w,
                    m_s,
                    m_zp,
                    isqrt_r,
                    isqrt_c,
                    scalars_a,
                    c_dp_row,
                    c_sq_row,
                    n,
                    P_SDNQ=p_sdnq,
                    HAS_KAHAN=has_kahan,
                    M_QUANT=m_quant,
                    BLOCK_N=BLOCK_N,
                    num_warps=nw_row,
                    num_stages=2,
                )

            _mnd_ball_scalars_b_kernel[(1,)](
                scalars_a,
                c_dp_row,
                c_sq_row,
                r_ref,
                lr_t,
                params_vec,
                m,
                math.sqrt(numel),
                float(weight_decay),
                float(angular_ball_clip) if angular_ball_clip is not None else 1.0,
                norm_eps,
                CAUTIOUS=cautious,
                HAS_WD=(weight_decay > 0.0),
                BLOCK_M=1024,
                num_warps=4,
                num_stages=2,
            )

            _mnd_pass4_ball_update_kernel[(m,)](
                p_w,
                p_s,
                kahan_buf,
                grad_2d,
                m_w,
                m_s,
                m_zp,
                isqrt_r,
                isqrt_c,
                params_vec,
                n,
                int(seed_p) & 0x7FFFFFFF,
                P_SDNQ=p_sdnq,
                USE_SR=use_sr,
                HAS_KAHAN=has_kahan,
                P_BF16_SR=p_bf16_sr,
                M_QUANT=m_quant,
                CAUTIOUS=cautious,
                SINGLE_TILE=single_tile,
                BLOCK_N=BLOCK_N,
                num_warps=nw_row,
                num_stages=2,
            )
        else:
            if cautious:
                _mnd_euc_cautious_mean_kernel[(m,)](
                    grad_2d,
                    m_w,
                    m_s,
                    m_zp,
                    u_sq_row,
                    n,
                    M_QUANT=m_quant,
                    BLOCK_N=BLOCK_N,
                    num_warps=nw_row,
                    num_stages=2,
                )
                caut_scale = (u_sq_row[:m].sum() / float(m * n)).clamp_min(1e-3).reciprocal()
            else:
                caut_scale = torch.ones((), device=device, dtype=torch.float32)

            lr_f = float(lr_t.item()) if lr_t.ndim == 0 else float(lr_t)
            wd_mul = 1.0 - lr_f * float(weight_decay) if weight_decay != 0.0 else 1.0
            _mnd_pass4_euc_update_kernel[(m,)](
                p_w,
                p_s,
                kahan_buf,
                grad_2d,
                m_w,
                m_s,
                m_zp,
                isqrt_r,
                isqrt_c,
                caut_scale,
                lr_f,
                wd_mul,
                n,
                int(seed_p) & 0x7FFFFFFF,
                P_SDNQ=p_sdnq,
                USE_SR=use_sr,
                HAS_KAHAN=has_kahan,
                P_BF16_SR=p_bf16_sr,
                M_QUANT=m_quant,
                CAUTIOUS=cautious,
                SINGLE_TILE=single_tile,
                BLOCK_N=BLOCK_N,
                num_warps=nw_row,
                num_stages=2,
            )
