"""Universal SM 7.5+ memory-bound fusion layer for Anima and MOSS-Image training.

Targets ALL CUDA GPUs from Turing (SM 7.5: T4, RTX 20xx) through Ampere
(SM 8.0/8.6: A100, RTX 30xx), Ada Lovelace (SM 8.9: RTX 40xx, L40S), Hopper
(SM 9.0: H100), and Blackwell (SM 10.0/12.0: B200, RTX 5090) on both Linux and
Windows — including stock / locked GPUs where unlocked GEMM plugins skip.

Design principles
-----------------
- **Zero approximation**: FP32 accumulation in all norms, RoPE, SiTU, SDNQ
  dequantization, and FP16 LoRA backward (`g_h` / `dA` / `dB`, protecting T4 /
  RTX 2080 from FP16 subnormal underflow).
- **Base GEMMs stay on stock cuBLAS** (``F.linear``, ``torch.mm``, ``addmm_``)
  or transparently defer to an active generic linear plugin
  (``rtx4090_unlocked_fp32`` / built-in ``unlocked_fp32_linear``). Never
  replaces base GEMMs with Triton GEMMs.
- **Universal SM 7.5+ Triton portability**: ``num_stages=2`` on every launch,
  ``with torch.cuda.device(dev):`` on every launcher, dynamic SM-count grid
  sizing via ``torch.cuda.get_device_properties(dev).multi_processor_count``
  (zero hardcoded 4090 SM counts), portable ``2*sigmoid(2x)-1`` tanh identity,
  and graceful pure-PyTorch fallback when Triton is missing or on CPU / SM < 7.5.
- **100% conflict-free layering**: higher-priority unlocked turbo plugins
  (``PRIORITY=200``: ``rtx4090_anima_turbo``, ``rtx4090_moss_turbo``,
  ``rtx3090_unlocked_turbo``) cleanly supersede model hooks with zero
  double-patching, while locked GPUs and generic linear-only plugins activate
  universal fusions automatically.
- **Zero graph breaks** under regional ``torch.compile(..., dynamic=True)``,
  automatic child ``_forward_hooks`` passthrough for ``apply_riemann_loi``
  (``skipped=0``), full ``FrozenINT8Linear`` guard across all layers, CPU-side
  ``on_model_ready`` support (``require_cuda=False``), and clean ``cleanup()``
  restoration across repeated register -> uninstall -> re-register cycles.

Opt-out controls
----------------
- Environment variable ``BLUFLOW_UNIVERSAL_FUSIONS=0`` (or ``false``/``off``/``no``/``none``).
- Plugin API ``ctx.disable_builtin("universal_fusions")``.
"""

from __future__ import annotations

import os
from types import MethodType
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

from .custom_kernels import (
    ORIG_F_LINEAR,
    ORIG_TORCH_MM,
    get_custom_linear,
    get_custom_mm_nn,
    is_builtin_disabled,
    is_quantized_tensor,
)
from .unlocked_fp32_linear import unlocked_mm_nn

_MIN_CAPABILITY: tuple[int, int] = (7, 5)
_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}

# Dynamo-safe module-level scalar flags
_UNIVERSAL_ACTIVE: bool = False
_SDNQ_DEQUANT_PATCHED: bool = False
_STOCK_CUBLAS_BASE: bool = True


def _triton_jit(fn):
    if _HAS_TRITON:
        return triton.jit(fn)

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("Universal Triton fusions require Triton to be installed")

    return _unavailable


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _device_index(device: torch.device | int) -> int:
    if isinstance(device, int):
        return device
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _get_capability(device_index: int) -> tuple[int, int]:
    cap = _CAP_CACHE.get(device_index)
    if cap is None:
        props = torch.cuda.get_device_properties(device_index)
        cap = (int(props.major), int(props.minor))
        _CAP_CACHE[device_index] = cap
        _SM_COUNT_CACHE[device_index] = int(props.multi_processor_count)
    return cap


def _sm_count(device_index: int) -> int:
    count = _SM_COUNT_CACHE.get(device_index)
    if count is None:
        props = torch.cuda.get_device_properties(device_index)
        count = int(props.multi_processor_count)
        _SM_COUNT_CACHE[device_index] = count
        _CAP_CACHE[device_index] = (int(props.major), int(props.minor))
    return count


def _persistent_row_grid(num_rows: int, device_index: int, mult: int = 4) -> tuple[int, int]:
    """Return ``(n_ctas, rows_per_cta)`` dynamically scaled to the active GPU's SM count."""
    if num_rows <= 0:
        return 0, 1
    target = max(_sm_count(device_index) * mult, 32)
    n_ctas = min(num_rows, target)
    rows_per_cta = (num_rows + n_ctas - 1) // n_ctas
    return n_ctas, rows_per_cta


def _env_disabled() -> bool:
    flag = os.environ.get("BLUFLOW_UNIVERSAL_FUSIONS", "").strip().lower()
    return flag in ("0", "false", "off", "no", "none", "disabled")


def universal_fusions_enabled(device: Optional[torch.device | int] = None) -> bool:
    """Return True if universal SM 7.5+ Triton fusions are available and enabled."""
    if not _HAS_TRITON:
        return False
    if _env_disabled() or is_builtin_disabled("universal_fusions"):
        return False
    if not torch.cuda.is_available():
        return False
    if device is None:
        dev_idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        if device < 0:
            return False
        dev_idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        dev_idx = _device_index(dev)
    return _get_capability(dev_idx) >= _MIN_CAPABILITY


def _use_stock_cublas_base_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Return True when large base NN matmuls run on stock cuBLAS (so addmm_ saves alloc+add)."""
    if get_custom_mm_nn() is not None or get_custom_linear() is not None:
        return False
    # Check if built-in unlocked_fp32_linear is active on this device/dtype.
    from . import unlocked_fp32_linear as _ufl

    if F.linear is not ORIG_F_LINEAR:
        return False
    dev_idx = _device_index(device)
    if getattr(_ufl, "_ENABLED_DEV", -1) == dev_idx:
        if (dtype == torch.bfloat16 and getattr(_ufl, "_ALLOW_BF16", False)) or (
            dtype == torch.float16 and getattr(_ufl, "_ALLOW_FP16", False)
        ):
            return False
    return True


def _base_linear_2d(x_2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Run 2D base linear via active F.linear (stock cuBLAS or generic unlocked linear)."""
    out = F.linear(x_2d, w, None)
    return out if out.is_contiguous() else out.contiguous()


def _base_mm_nn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Run 2D NN base matmul via stock cuBLAS or active generic unlocked mm_nn."""
    out = unlocked_mm_nn(a, b)
    return out if out.is_contiguous() else out.contiguous()


def _base_mm_tn(a_t: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Run 2D TN weight-gradient matmul via stock cuBLAS (or F.linear)."""
    return ORIG_TORCH_MM(a_t, b)


# ============================================================================
# 1. Universal SM 7.5+ Triton Kernels (num_stages=2 everywhere)
# ============================================================================

@_triton_jit
def _uf_sdnq_dequant_1pass_kernel(
    w_ptr, sc_ptr, zp_ptr, out_ptr,
    N, K, G, GS: tl.constexpr,
    HAS_ZP: tl.constexpr,
    ONE_GROUP_PER_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass FP32-math SDNQ uint8/int8 -> BF16/FP16 dequantizer (zero FP32 temp buffer)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask = mask_n[:, None] & mask_k[None, :]

    if ONE_GROUP_PER_TILE:
        g = (pid_k * BLOCK_K) // GS
        sc = tl.load(sc_ptr + offs_n * G + g, mask=mask_n, other=0.0).to(tl.float32)[:, None]
        if HAS_ZP:
            zp = tl.load(zp_ptr + offs_n * G + g, mask=mask_n, other=0.0).to(tl.float32)[:, None]
    else:
        g = offs_k // GS
        sc = tl.load(sc_ptr + offs_n[:, None] * G + g[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_ZP:
            zp = tl.load(zp_ptr + offs_n[:, None] * G + g[None, :], mask=mask, other=0.0).to(tl.float32)

    w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=0).to(tl.float32)
    val = w * sc + zp if HAS_ZP else w * sc
    tl.store(out_ptr + offs_n[:, None] * K + offs_k[None, :], val.to(out_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_situ_fwd_kernel(
    ug_ptr, s_ptr,
    H,
    stride_ug, stride_s,
    BLOCK_H: tl.constexpr,
):
    """Exact MOSS _situ forward using portable 2*sigmoid(2x) - 1 tanh identity."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(ug_ptr + row * stride_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(ug_ptr + row * stride_ug + H + offs, mask=mask, other=0.0).to(tl.float32)
    th = 2.0 * tl.sigmoid(h * 0.08) - 1.0
    tg = 2.0 * tl.sigmoid(g * 0.5) - 1.0
    sg = tl.sigmoid(g)
    out = (4.0 * tg * sg) * (25.0 * th)
    tl.store(s_ptr + row * stride_s + offs, out.to(s_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_situ_bwd_kernel(
    ug_ptr, ds_ptr, dug_ptr,
    H,
    stride_ug, stride_ds, stride_dug,
    BLOCK_H: tl.constexpr,
):
    """Exact MOSS _situ backward in FP32 using portable 2*sigmoid(2x) - 1 tanh identity."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(ug_ptr + row * stride_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(ug_ptr + row * stride_ug + H + offs, mask=mask, other=0.0).to(tl.float32)
    ds = tl.load(ds_ptr + row * stride_ds + offs, mask=mask, other=0.0).to(tl.float32)

    th = 2.0 * tl.sigmoid(h * 0.08) - 1.0
    tg = 2.0 * tl.sigmoid(g * 0.5) - 1.0
    sg = tl.sigmoid(g)
    u = 4.0 * tg * sg
    v = 25.0 * th
    dh = ds * u * (1.0 - th * th)
    dg = ds * v * ((1.0 - tg * tg) * sg + u * (1.0 - sg))
    tl.store(dug_ptr + row * stride_dug + offs, dh.to(dug_ptr.dtype.element_ty), mask=mask)
    tl.store(dug_ptr + row * stride_dug + H + offs, dg.to(dug_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_qk_rmsnorm_rope_fwd_kernel(
    q_ptr, k_ptr, rope_ptr, qw_ptr, kw_ptr,
    qout_ptr, kout_ptr, rq_ptr, rk_ptr,
    stride_qm, stride_km, stride_rm, stride_qom, stride_kom,
    HEADS: tl.constexpr, HALF: tl.constexpr,
):
    """2D-parallel MOSS QK-RMSNorm + 4D split-half RoPE -> contiguous (M, HEADS, 2*HALF)."""
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, HALF)
    h_off = h * (2 * HALF)
    inv_d = 1.0 / (2.0 * HALF)

    sin = tl.load(rope_ptr + m * stride_rm + offs).to(tl.float32)
    cos = tl.load(rope_ptr + m * stride_rm + HALF + offs).to(tl.float32)

    # Q: RMSNorm (matching MOSS _RMSNorm dtype round before weight mul) + split-half RoPE
    qa = tl.load(q_ptr + m * stride_qm + h_off + offs).to(tl.float32)
    qb = tl.load(q_ptr + m * stride_qm + h_off + HALF + offs).to(tl.float32)
    rq = tl.rsqrt((tl.sum(qa * qa, axis=0) + tl.sum(qb * qb, axis=0)) * inv_d + 1e-6)
    tl.store(rq_ptr + m * HEADS + h, rq)
    qwa = tl.load(qw_ptr + offs).to(tl.float32)
    qwb = tl.load(qw_ptr + HALF + offs).to(tl.float32)
    qa_n = (qa * rq).to(qout_ptr.dtype.element_ty).to(tl.float32) * qwa
    qb_n = (qb * rq).to(qout_ptr.dtype.element_ty).to(tl.float32) * qwb
    tl.store(qout_ptr + m * stride_qom + h_off + offs, (qa_n * cos - qb_n * sin).to(qout_ptr.dtype.element_ty))
    tl.store(qout_ptr + m * stride_qom + h_off + HALF + offs, (qb_n * cos + qa_n * sin).to(qout_ptr.dtype.element_ty))

    # K: RMSNorm + split-half RoPE
    ka = tl.load(k_ptr + m * stride_km + h_off + offs).to(tl.float32)
    kb = tl.load(k_ptr + m * stride_km + h_off + HALF + offs).to(tl.float32)
    rk = tl.rsqrt((tl.sum(ka * ka, axis=0) + tl.sum(kb * kb, axis=0)) * inv_d + 1e-6)
    tl.store(rk_ptr + m * HEADS + h, rk)
    kwa = tl.load(kw_ptr + offs).to(tl.float32)
    kwb = tl.load(kw_ptr + HALF + offs).to(tl.float32)
    ka_n = (ka * rk).to(kout_ptr.dtype.element_ty).to(tl.float32) * kwa
    kb_n = (kb * rk).to(kout_ptr.dtype.element_ty).to(tl.float32) * kwb
    tl.store(kout_ptr + m * stride_kom + h_off + offs, (ka_n * cos - kb_n * sin).to(kout_ptr.dtype.element_ty))
    tl.store(kout_ptr + m * stride_kom + h_off + HALF + offs, (kb_n * cos + ka_n * sin).to(kout_ptr.dtype.element_ty))


@_triton_jit
def _uf_moss_qk_rmsnorm_rope_bwd_kernel(
    dqo_ptr, dko_ptr, q_ptr, k_ptr, rope_ptr, qw_ptr, kw_ptr, rq_ptr, rk_ptr,
    dq_ptr, dk_ptr, dqw_ptr, dkw_ptr,
    M, rows_per_cta,
    stride_qm, stride_km, stride_rm, stride_qom, stride_kom,
    NEED_DQW: tl.constexpr,
    NEED_DKW: tl.constexpr,
    HEADS: tl.constexpr, HALF: tl.constexpr,
):
    """Backward for MOSS QK-RMSNorm + 4D split-half RoPE (LoRA 1-row/CTA & Full-FT persistent)."""
    pid_m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, HALF)
    h_off = h * (2 * HALF)
    inv_d = 1.0 / (2.0 * HALF)

    r_start = pid_m * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    qwa = tl.load(qw_ptr + offs).to(tl.float32)
    qwb = tl.load(qw_ptr + HALF + offs).to(tl.float32)
    kwa = tl.load(kw_ptr + offs).to(tl.float32)
    kwb = tl.load(kw_ptr + HALF + offs).to(tl.float32)

    acc_dqwa = tl.zeros((HALF,), dtype=tl.float32)
    acc_dqwb = tl.zeros((HALF,), dtype=tl.float32)
    acc_dkwa = tl.zeros((HALF,), dtype=tl.float32)
    acc_dkwb = tl.zeros((HALF,), dtype=tl.float32)

    for m in range(r_start, r_end):
        sin = tl.load(rope_ptr + m * stride_rm + offs).to(tl.float32)
        cos = tl.load(rope_ptr + m * stride_rm + HALF + offs).to(tl.float32)

        # Q backward
        dqoa = tl.load(dqo_ptr + m * stride_qom + h_off + offs).to(tl.float32)
        dqob = tl.load(dqo_ptr + m * stride_qom + h_off + HALF + offs).to(tl.float32)
        dqa_rot = dqoa * cos + dqob * sin
        dqb_rot = dqob * cos - dqoa * sin
        qa = tl.load(q_ptr + m * stride_qm + h_off + offs).to(tl.float32)
        qb = tl.load(q_ptr + m * stride_qm + h_off + HALF + offs).to(tl.float32)
        rq = tl.load(rq_ptr + m * HEADS + h).to(tl.float32)
        if NEED_DQW:
            acc_dqwa += dqa_rot * (qa * rq).to(q_ptr.dtype.element_ty).to(tl.float32)
            acc_dqwb += dqb_rot * (qb * rq).to(q_ptr.dtype.element_ty).to(tl.float32)
        dqa_n = dqa_rot * qwa
        dqb_n = dqb_rot * qwb
        cq = (tl.sum(dqa_n * qa, axis=0) + tl.sum(dqb_n * qb, axis=0)) * (rq * rq * inv_d)
        tl.store(dq_ptr + m * stride_qm + h_off + offs, ((dqa_n - qa * cq) * rq).to(dq_ptr.dtype.element_ty))
        tl.store(dq_ptr + m * stride_qm + h_off + HALF + offs, ((dqb_n - qb * cq) * rq).to(dq_ptr.dtype.element_ty))

        # K backward
        dkoa = tl.load(dko_ptr + m * stride_kom + h_off + offs).to(tl.float32)
        dkob = tl.load(dko_ptr + m * stride_kom + h_off + HALF + offs).to(tl.float32)
        dka_rot = dkoa * cos + dkob * sin
        dkb_rot = dkob * cos - dkoa * sin
        ka = tl.load(k_ptr + m * stride_km + h_off + offs).to(tl.float32)
        kb = tl.load(k_ptr + m * stride_km + h_off + HALF + offs).to(tl.float32)
        rk = tl.load(rk_ptr + m * HEADS + h).to(tl.float32)
        if NEED_DKW:
            acc_dkwa += dka_rot * (ka * rk).to(k_ptr.dtype.element_ty).to(tl.float32)
            acc_dkwb += dkb_rot * (kb * rk).to(k_ptr.dtype.element_ty).to(tl.float32)
        dka_n = dka_rot * kwa
        dkb_n = dkb_rot * kwb
        ck = (tl.sum(dka_n * ka, axis=0) + tl.sum(dkb_n * kb, axis=0)) * (rk * rk * inv_d)
        tl.store(dk_ptr + m * stride_km + h_off + offs, ((dka_n - ka * ck) * rk).to(dk_ptr.dtype.element_ty))
        tl.store(dk_ptr + m * stride_km + h_off + HALF + offs, ((dkb_n - kb * ck) * rk).to(dk_ptr.dtype.element_ty))

    if NEED_DQW:
        tl.atomic_add(dqw_ptr + offs, acc_dqwa)
        tl.atomic_add(dqw_ptr + HALF + offs, acc_dqwb)
    if NEED_DKW:
        tl.atomic_add(dkw_ptr + offs, acc_dkwa)
        tl.atomic_add(dkw_ptr + HALF + offs, acc_dkwb)


@_triton_jit
def _uf_moss_rmsnorm_adaln_fwd_kernel(
    x_ptr, nw_ptr, mod_ptr, sid_ptr,
    y_ptr, rstd_ptr,
    M, rows_per_cta,
    stride_xm, stride_mod_b, stride_mod_slot, stride_ym,
    MOD_SHIFT_IDX: tl.constexpr,
    MOD_SCALE_IDX: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    sh = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SHIFT_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            cur_sid = sid
            sh = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SHIFT_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + r * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + 1e-6)
        tl.store(rstd_ptr + r, rstd)
        xn = (x * rstd).to(x_ptr.dtype.element_ty).to(tl.float32) * nw
        tl.store(y_ptr + r * stride_ym + offs, (xn * (1.0 + sc) + sh).to(y_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_rmsnorm_adaln_bwd_kernel(
    x_ptr, dy_ptr, nw_ptr, mod_ptr, sid_ptr, rstd_ptr,
    dx_ptr, dnw_ptr, dmod_ptr,
    M, rows_per_cta,
    stride_xm, stride_dym, stride_mod_b, stride_mod_slot, stride_dxm,
    MOD_SHIFT_IDX: tl.constexpr,
    MOD_SCALE_IDX: tl.constexpr,
    NEED_DNW: tl.constexpr,
    NEED_DMOD: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    sc = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    acc_dnw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DMOD:
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_SHIFT_IDX * D + offs, acc_dsh, mask=mask)
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_SCALE_IDX * D + offs, acc_dsc, mask=mask)
                acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
                acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cur_sid = sid
            sc = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

        x = tl.load(x_ptr + r * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + r * stride_dym + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r).to(tl.float32)

        dy_s = dy * (1.0 + sc)
        if NEED_DNW or NEED_DMOD:
            xhat_q = (x * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
            if NEED_DNW:
                acc_dnw += dy_s * xhat_q
            if NEED_DMOD:
                acc_dsh += dy
                acc_dsc += dy * (xhat_q * nw)

        g = dy_s * nw
        c = tl.sum(g * x, axis=0) * (rstd * rstd * inv_d)
        tl.store(dx_ptr + r * stride_dxm + offs, ((g - x * c) * rstd).to(dx_ptr.dtype.element_ty), mask=mask)

    if NEED_DNW:
        tl.atomic_add(dnw_ptr + offs, acc_dnw, mask=mask)
    if NEED_DMOD:
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_SHIFT_IDX * D + offs, acc_dsh, mask=mask)
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_SCALE_IDX * D + offs, acc_dsc, mask=mask)


@_triton_jit
def _uf_moss_res_gate_rmsnorm_adaln_fwd_kernel(
    x_ptr, o_ptr, nw_ptr, mod_ptr, sid_ptr,
    x2_ptr, y_ptr, rstd_ptr,
    M, rows_per_cta,
    stride_xm, stride_om, stride_mod_b, stride_mod_slot, stride_x2m, stride_ym,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Fused MOSS x2 = x + o*gate_a -> y2 = norm2(x2)*(1+scale_f) + shift_f."""
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    ga = tl.load(mod_ptr + cur_sid * stride_mod_b + 2 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(mod_ptr + cur_sid * stride_mod_b + 3 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + cur_sid * stride_mod_b + 4 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            cur_sid = sid
            ga = tl.load(mod_ptr + cur_sid * stride_mod_b + 2 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(mod_ptr + cur_sid * stride_mod_b + 3 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(mod_ptr + cur_sid * stride_mod_b + 4 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

        x = tl.load(x_ptr + r * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(o_ptr + r * stride_om + offs, mask=mask, other=0.0).to(tl.float32)
        x2_q = (x + o * ga).to(x2_ptr.dtype.element_ty)
        tl.store(x2_ptr + r * stride_x2m + offs, x2_q, mask=mask)
        x2 = tl.where(mask, x2_q.to(tl.float32), 0.0)
        rstd = tl.rsqrt(tl.sum(x2 * x2, axis=0) * inv_d + 1e-6)
        tl.store(rstd_ptr + r, rstd)
        xn = (x2 * rstd).to(x2_ptr.dtype.element_ty).to(tl.float32) * nw
        tl.store(y_ptr + r * stride_ym + offs, (xn * (1.0 + sc) + sh).to(y_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_res_gate_rmsnorm_adaln_bwd_kernel(
    x2_ptr, o_ptr, nw_ptr, mod_ptr, sid_ptr, rstd_ptr,
    dx2_ptr, dy2_ptr,
    dx_ptr, do_ptr, dnw_ptr, dmod_ptr,
    M, rows_per_cta,
    stride_x2m, stride_om, stride_mod_b, stride_mod_slot,
    stride_dx2m, stride_dy2m, stride_dxm, stride_dom,
    NEED_DNW: tl.constexpr,
    NEED_DMOD: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    inv_d = 1.0 / D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    ga = tl.load(mod_ptr + cur_sid * stride_mod_b + 2 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + cur_sid * stride_mod_b + 4 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    acc_dnw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dga = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DMOD:
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 2 * D + offs, acc_dga, mask=mask)
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 3 * D + offs, acc_dsh, mask=mask)
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 4 * D + offs, acc_dsc, mask=mask)
                acc_dga = tl.zeros((BLOCK_D,), dtype=tl.float32)
                acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
                acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cur_sid = sid
            ga = tl.load(mod_ptr + cur_sid * stride_mod_b + 2 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(mod_ptr + cur_sid * stride_mod_b + 4 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

        x2 = tl.load(x2_ptr + r * stride_x2m + offs, mask=mask, other=0.0).to(tl.float32)
        dx2 = tl.load(dx2_ptr + r * stride_dx2m + offs, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy2_ptr + r * stride_dy2m + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r).to(tl.float32)

        dy_s = dy2 * (1.0 + sc)
        if NEED_DNW or NEED_DMOD:
            xhat_q = (x2 * rstd).to(x2_ptr.dtype.element_ty).to(tl.float32)
            if NEED_DNW:
                acc_dnw += dy_s * xhat_q
            if NEED_DMOD:
                acc_dsh += dy2
                acc_dsc += dy2 * (xhat_q * nw)

        g = dy_s * nw
        c = tl.sum(g * x2, axis=0) * (rstd * rstd * inv_d)
        dx_tot = dx2 + (g - x2 * c) * rstd
        tl.store(dx_ptr + r * stride_dxm + offs, dx_tot.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(do_ptr + r * stride_dom + offs, (dx_tot * ga).to(do_ptr.dtype.element_ty), mask=mask)
        if NEED_DMOD:
            ov = tl.load(o_ptr + r * stride_om + offs, mask=mask, other=0.0).to(tl.float32)
            acc_dga += dx_tot * ov

    if NEED_DNW:
        tl.atomic_add(dnw_ptr + offs, acc_dnw, mask=mask)
    if NEED_DMOD:
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 2 * D + offs, acc_dga, mask=mask)
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 3 * D + offs, acc_dsh, mask=mask)
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + 4 * D + offs, acc_dsc, mask=mask)


@_triton_jit
def _uf_moss_res_gate_fwd_kernel(
    x_ptr, d_ptr, mod_ptr, sid_ptr, out_ptr,
    M, rows_per_cta,
    stride_xm, stride_dm, stride_mod_b, stride_mod_slot, stride_om,
    MOD_GATE_IDX: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    gv = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            cur_sid = sid
            gv = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + r * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        dv = tl.load(d_ptr + r * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + r * stride_om + offs, (xv + dv * gv).to(out_ptr.dtype.element_ty), mask=mask)


@_triton_jit
def _uf_moss_res_gate_bwd_kernel(
    dout_ptr, d_ptr, mod_ptr, sid_ptr,
    dd_ptr, dmod_ptr,
    M, rows_per_cta,
    stride_dom, stride_dm, stride_mod_b, stride_mod_slot, stride_ddm,
    MOD_GATE_IDX: tl.constexpr,
    NEED_DMOD: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_start = pid * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    cur_sid = tl.load(sid_ptr + r_start).to(tl.int64)
    gv = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DMOD:
                tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_GATE_IDX * D + offs, acc_dg, mask=mask)
                acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cur_sid = sid
            gv = tl.load(mod_ptr + cur_sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(dout_ptr + r * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dd_ptr + r * stride_ddm + offs, (do * gv).to(dd_ptr.dtype.element_ty), mask=mask)
        if NEED_DMOD:
            dv = tl.load(d_ptr + r * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)
            acc_dg += do * dv

    if NEED_DMOD:
        tl.atomic_add(dmod_ptr + cur_sid * 6 * D + MOD_GATE_IDX * D + offs, acc_dg, mask=mask)


# --- Anima Universal SM 7.5+ Fused ResGate + AdaLN LayerNorm (Packed AND Batched, BF16 + FP16) ---

@_triton_jit
def _uf_anima_res_adaln_fwd_packed_kernel(
    x_ptr, res_ptr, g_ptr, sh_ptr, sc_ptr, sid_ptr,
    x_out_ptr, y_out_ptr, mean_ptr, rstd_ptr,
    N,
    stride_xm, stride_rm, stride_gb, stride_shb, stride_scb, stride_xom, stride_yom,
    eps, rows_per_cta,
    D: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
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
        gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
        sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
    else:
        gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            cur_sid = sid
            if EVEN_D:
                gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
                sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
            else:
                gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                sh = tl.load(sh_ptr + cur_sid * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if EVEN_D:
            xv = tl.load(x_ptr + r * stride_xm + offs_d).to(tl.float32)
            rv = tl.load(res_ptr + r * stride_rm + offs_d).to(tl.float32)
            x_next_q = (xv + gv * rv).to(x_out_ptr.dtype.element_ty)
            tl.store(x_out_ptr + r * stride_xom + offs_d, x_next_q)
            xf = x_next_q.to(tl.float32)
            mean = tl.sum(xf, axis=0) * inv_d
            xc = xf - mean
            rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) * inv_d + eps)
            yv = (xc * rstd) * (1.0 + sc) + sh
            tl.store(y_out_ptr + r * stride_yom + offs_d, yv.to(y_out_ptr.dtype.element_ty))
        else:
            xv = tl.load(x_ptr + r * stride_xm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            rv = tl.load(res_ptr + r * stride_rm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            x_next_q = (xv + gv * rv).to(x_out_ptr.dtype.element_ty)
            tl.store(x_out_ptr + r * stride_xom + offs_d, x_next_q, mask=d_mask)
            xf = tl.where(d_mask, x_next_q.to(tl.float32), 0.0)
            mean = tl.sum(xf, axis=0) * inv_d
            xc = tl.where(d_mask, xf - mean, 0.0)
            rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) * inv_d + eps)
            yv = (xc * rstd) * (1.0 + sc) + sh
            tl.store(y_out_ptr + r * stride_yom + offs_d, yv.to(y_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(mean_ptr + r, mean)
        tl.store(rstd_ptr + r, rstd)


@_triton_jit
def _uf_anima_res_adaln_bwd_packed_kernel(
    x_next_ptr, res_ptr, g_ptr, sc_ptr, mean_ptr, rstd_ptr, sid_ptr,
    dx_next_ptr, dy_ptr,
    dx_ptr, dres_ptr, pdg_ptr, pdsh_ptr, pdsc_ptr,
    N,
    stride_xnm, stride_rm, stride_gb, stride_scb, stride_dxnm, stride_dym,
    stride_dxm, stride_drm,
    rows_per_cta,
    NEED_DG: tl.constexpr,
    NEED_MOD: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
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
        gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
    else:
        gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(r_start, r_end):
        sid = tl.load(sid_ptr + r).to(tl.int64)
        if sid != cur_sid:
            if NEED_DG:
                tl.atomic_add(pdg_ptr + cur_sid * D + offs_d, acc_dg, mask=d_mask)
                acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if NEED_MOD:
                tl.atomic_add(pdsh_ptr + cur_sid * D + offs_d, acc_dsh, mask=d_mask)
                tl.atomic_add(pdsc_ptr + cur_sid * D + offs_d, acc_dsc, mask=d_mask)
                acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
                acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            cur_sid = sid
            if EVEN_D:
                gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d).to(tl.float32)
            else:
                gv = tl.load(g_ptr + cur_sid * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                sc = tl.load(sc_ptr + cur_sid * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        mean = tl.load(mean_ptr + r).to(tl.float32)
        rstd = tl.load(rstd_ptr + r).to(tl.float32)
        if EVEN_D:
            xn = tl.load(x_next_ptr + r * stride_xnm + offs_d).to(tl.float32)
            dxn = tl.load(dx_next_ptr + r * stride_dxnm + offs_d).to(tl.float32)
            dy = tl.load(dy_ptr + r * stride_dym + offs_d).to(tl.float32)
            xhat = (xn - mean) * rstd
            dxhat = dy * (1.0 + sc)
            c1 = tl.sum(dxhat, axis=0) * inv_d
            c2 = tl.sum(dxhat * xhat, axis=0) * inv_d
            dx_tot = dxn + (dxhat - c1 - xhat * c2) * rstd
            tl.store(dx_ptr + r * stride_dxm + offs_d, dx_tot.to(dx_ptr.dtype.element_ty))
            tl.store(dres_ptr + r * stride_drm + offs_d, (dx_tot * gv).to(dres_ptr.dtype.element_ty))
            if NEED_DG:
                rv = tl.load(res_ptr + r * stride_rm + offs_d).to(tl.float32)
                acc_dg += dx_tot * rv
        else:
            xn = tl.load(x_next_ptr + r * stride_xnm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            dxn = tl.load(dx_next_ptr + r * stride_dxnm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + r * stride_dym + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            xhat = tl.where(d_mask, (xn - mean) * rstd, 0.0)
            dxhat = tl.where(d_mask, dy * (1.0 + sc), 0.0)
            c1 = tl.sum(dxhat, axis=0) * inv_d
            c2 = tl.sum(dxhat * xhat, axis=0) * inv_d
            dx_tot = dxn + (dxhat - c1 - xhat * c2) * rstd
            tl.store(dx_ptr + r * stride_dxm + offs_d, dx_tot.to(dx_ptr.dtype.element_ty), mask=d_mask)
            tl.store(dres_ptr + r * stride_drm + offs_d, (dx_tot * gv).to(dres_ptr.dtype.element_ty), mask=d_mask)
            if NEED_DG:
                rv = tl.load(res_ptr + r * stride_rm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                acc_dg += dx_tot * rv

        if NEED_MOD:
            acc_dsh += dy
            acc_dsc += dy * xhat

    if NEED_DG:
        tl.atomic_add(pdg_ptr + cur_sid * D + offs_d, acc_dg, mask=d_mask)
    if NEED_MOD:
        tl.atomic_add(pdsh_ptr + cur_sid * D + offs_d, acc_dsh, mask=d_mask)
        tl.atomic_add(pdsc_ptr + cur_sid * D + offs_d, acc_dsc, mask=d_mask)


@_triton_jit
def _uf_anima_res_adaln_fwd_batched_kernel(
    x_ptr, res_ptr, g_ptr, sh_ptr, sc_ptr,
    x_out_ptr, y_out_ptr, mean_ptr, rstd_ptr,
    L, rows_per_cta,
    stride_xb, stride_xl, stride_rb, stride_rl,
    stride_gb, stride_shb, stride_scb,
    stride_xob, stride_xol, stride_yob, stride_yol,
    eps,
    D: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    r_start = pid_r * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, L)
    if r_start >= r_end:
        return

    if EVEN_D:
        gv = tl.load(g_ptr + b * stride_gb + offs_d).to(tl.float32)
        sh = tl.load(sh_ptr + b * stride_shb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d).to(tl.float32)
    else:
        gv = tl.load(g_ptr + b * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + b * stride_shb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    xb = x_ptr + b * stride_xb
    rb = res_ptr + b * stride_rb
    xob = x_out_ptr + b * stride_xob
    yob = y_out_ptr + b * stride_yob
    m_base = b * L

    for r in range(r_start, r_end):
        if EVEN_D:
            xv = tl.load(xb + r * stride_xl + offs_d).to(tl.float32)
            rv = tl.load(rb + r * stride_rl + offs_d).to(tl.float32)
            x_next_q = (xv + gv * rv).to(x_out_ptr.dtype.element_ty)
            tl.store(xob + r * stride_xol + offs_d, x_next_q)
            xf = x_next_q.to(tl.float32)
            mean = tl.sum(xf, axis=0) * inv_d
            xc = xf - mean
            rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) * inv_d + eps)
            yv = (xc * rstd) * (1.0 + sc) + sh
            tl.store(yob + r * stride_yol + offs_d, yv.to(y_out_ptr.dtype.element_ty))
        else:
            xv = tl.load(xb + r * stride_xl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            rv = tl.load(rb + r * stride_rl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            x_next_q = (xv + gv * rv).to(x_out_ptr.dtype.element_ty)
            tl.store(xob + r * stride_xol + offs_d, x_next_q, mask=d_mask)
            xf = tl.where(d_mask, x_next_q.to(tl.float32), 0.0)
            mean = tl.sum(xf, axis=0) * inv_d
            xc = tl.where(d_mask, xf - mean, 0.0)
            rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) * inv_d + eps)
            yv = (xc * rstd) * (1.0 + sc) + sh
            tl.store(yob + r * stride_yol + offs_d, yv.to(y_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(mean_ptr + m_base + r, mean)
        tl.store(rstd_ptr + m_base + r, rstd)


@_triton_jit
def _uf_anima_res_adaln_bwd_batched_kernel(
    x_next_ptr, res_ptr, g_ptr, sc_ptr, mean_ptr, rstd_ptr,
    dx_next_ptr, dy_ptr,
    dx_ptr, dres_ptr, pdg_ptr, pdsh_ptr, pdsc_ptr,
    L, rows_per_cta,
    stride_xnb, stride_xnl, stride_rb, stride_rl,
    stride_gb, stride_scb,
    stride_dxnb, stride_dxnl, stride_dyb, stride_dyl,
    stride_dxb, stride_dxl, stride_drb, stride_drl,
    NEED_DG: tl.constexpr,
    NEED_MOD: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D

    r_start = pid_r * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, L)
    if r_start >= r_end:
        return

    if EVEN_D:
        gv = tl.load(g_ptr + b * stride_gb + offs_d).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d).to(tl.float32)
    else:
        gv = tl.load(g_ptr + b * stride_gb + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + b * stride_scb + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    xnb = x_next_ptr + b * stride_xnb
    rb = res_ptr + b * stride_rb
    dxnb = dx_next_ptr + b * stride_dxnb
    dyb = dy_ptr + b * stride_dyb
    dxb = dx_ptr + b * stride_dxb
    drb = dres_ptr + b * stride_drb
    m_base = b * L

    for r in range(r_start, r_end):
        mean = tl.load(mean_ptr + m_base + r).to(tl.float32)
        rstd = tl.load(rstd_ptr + m_base + r).to(tl.float32)
        if EVEN_D:
            xn = tl.load(xnb + r * stride_xnl + offs_d).to(tl.float32)
            dxn = tl.load(dxnb + r * stride_dxnl + offs_d).to(tl.float32)
            dy = tl.load(dyb + r * stride_dyl + offs_d).to(tl.float32)
            xhat = (xn - mean) * rstd
            dxhat = dy * (1.0 + sc)
            c1 = tl.sum(dxhat, axis=0) * inv_d
            c2 = tl.sum(dxhat * xhat, axis=0) * inv_d
            dx_tot = dxn + (dxhat - c1 - xhat * c2) * rstd
            tl.store(dxb + r * stride_dxl + offs_d, dx_tot.to(dx_ptr.dtype.element_ty))
            tl.store(drb + r * stride_drl + offs_d, (dx_tot * gv).to(dres_ptr.dtype.element_ty))
            if NEED_DG:
                rv = tl.load(rb + r * stride_rl + offs_d).to(tl.float32)
                acc_dg += dx_tot * rv
        else:
            xn = tl.load(xnb + r * stride_xnl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            dxn = tl.load(dxnb + r * stride_dxnl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            dy = tl.load(dyb + r * stride_dyl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            xhat = tl.where(d_mask, (xn - mean) * rstd, 0.0)
            dxhat = tl.where(d_mask, dy * (1.0 + sc), 0.0)
            c1 = tl.sum(dxhat, axis=0) * inv_d
            c2 = tl.sum(dxhat * xhat, axis=0) * inv_d
            dx_tot = dxn + (dxhat - c1 - xhat * c2) * rstd
            tl.store(dxb + r * stride_dxl + offs_d, dx_tot.to(dx_ptr.dtype.element_ty), mask=d_mask)
            tl.store(drb + r * stride_drl + offs_d, (dx_tot * gv).to(dres_ptr.dtype.element_ty), mask=d_mask)
            if NEED_DG:
                rv = tl.load(rb + r * stride_rl + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                acc_dg += dx_tot * rv

        if NEED_MOD:
            acc_dsh += dy
            acc_dsc += dy * xhat

    if NEED_DG:
        tl.atomic_add(pdg_ptr + b * D + offs_d, acc_dg, mask=d_mask)
    if NEED_MOD:
        tl.atomic_add(pdsh_ptr + b * D + offs_d, acc_dsh, mask=d_mask)
        tl.atomic_add(pdsc_ptr + b * D + offs_d, acc_dsc, mask=d_mask)


# --- Anima Universal SM 7.5+ QK-RMSNorm + 3D Split-Half VideoRoPE (for SM < 8.9 & FP16) ---

@_triton_jit
def _uf_anima_qk_rmsnorm_rope3d_fwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qw_ptr, kw_ptr,
    qo_ptr, ko_ptr, rq_ptr, rk_ptr,
    stride_qm, stride_qh, stride_km, stride_kh,
    stride_cm, stride_sm, stride_qom, stride_qoh, stride_kom, stride_koh,
    cos_seq_len, eps,
    HAS_COS_MOD: tl.constexpr,
    HEADS: tl.constexpr, HALF: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, HALF)
    inv_d = 1.0 / (2.0 * HALF)
    cm = (m % cos_seq_len) if HAS_COS_MOD else m

    cos = tl.load(cos_ptr + cm * stride_cm + offs).to(tl.float32)
    sin = tl.load(sin_ptr + cm * stride_sm + offs).to(tl.float32)

    q_base = q_ptr + m * stride_qm + h * stride_qh
    qa = tl.load(q_base + offs).to(tl.float32)
    qb = tl.load(q_base + HALF + offs).to(tl.float32)
    rq = tl.rsqrt((tl.sum(qa * qa, axis=0) + tl.sum(qb * qb, axis=0)) * inv_d + eps)
    tl.store(rq_ptr + m * HEADS + h, rq)
    qwa = tl.load(qw_ptr + offs).to(tl.float32)
    qwb = tl.load(qw_ptr + HALF + offs).to(tl.float32)
    qa_n = (qa * rq) * qwa
    qb_n = (qb * rq) * qwb
    qo_base = qo_ptr + m * stride_qom + h * stride_qoh
    tl.store(qo_base + offs, (qa_n * cos - qb_n * sin).to(qo_ptr.dtype.element_ty))
    tl.store(qo_base + HALF + offs, (qb_n * cos + qa_n * sin).to(qo_ptr.dtype.element_ty))

    k_base = k_ptr + m * stride_km + h * stride_kh
    ka = tl.load(k_base + offs).to(tl.float32)
    kb = tl.load(k_base + HALF + offs).to(tl.float32)
    rk = tl.rsqrt((tl.sum(ka * ka, axis=0) + tl.sum(kb * kb, axis=0)) * inv_d + eps)
    tl.store(rk_ptr + m * HEADS + h, rk)
    kwa = tl.load(kw_ptr + offs).to(tl.float32)
    kwb = tl.load(kw_ptr + HALF + offs).to(tl.float32)
    ka_n = (ka * rk) * kwa
    kb_n = (kb * rk) * kwb
    ko_base = ko_ptr + m * stride_kom + h * stride_koh
    tl.store(ko_base + offs, (ka_n * cos - kb_n * sin).to(ko_ptr.dtype.element_ty))
    tl.store(ko_base + HALF + offs, (kb_n * cos + ka_n * sin).to(ko_ptr.dtype.element_ty))


@_triton_jit
def _uf_anima_qk_rmsnorm_rope3d_bwd_kernel(
    dqo_ptr, dko_ptr, q_ptr, k_ptr, cos_ptr, sin_ptr, qw_ptr, kw_ptr, rq_ptr, rk_ptr,
    dq_ptr, dk_ptr, dqw_ptr, dkw_ptr,
    M, cos_seq_len, rows_per_cta,
    stride_qm, stride_qh, stride_km, stride_kh,
    stride_cm, stride_sm, stride_dqom, stride_dqoh, stride_dkom, stride_dkoh,
    stride_dqm, stride_dqh, stride_dkm, stride_dkh,
    HAS_COS_MOD: tl.constexpr,
    NEED_DQW: tl.constexpr,
    NEED_DKW: tl.constexpr,
    HEADS: tl.constexpr, HALF: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, HALF)
    inv_d = 1.0 / (2.0 * HALF)

    r_start = pid_m * rows_per_cta
    r_end = tl.minimum(r_start + rows_per_cta, M)
    if r_start >= r_end:
        return

    qwa = tl.load(qw_ptr + offs).to(tl.float32)
    qwb = tl.load(qw_ptr + HALF + offs).to(tl.float32)
    kwa = tl.load(kw_ptr + offs).to(tl.float32)
    kwb = tl.load(kw_ptr + HALF + offs).to(tl.float32)

    acc_dqwa = tl.zeros((HALF,), dtype=tl.float32)
    acc_dqwb = tl.zeros((HALF,), dtype=tl.float32)
    acc_dkwa = tl.zeros((HALF,), dtype=tl.float32)
    acc_dkwb = tl.zeros((HALF,), dtype=tl.float32)

    for m in range(r_start, r_end):
        cm = (m % cos_seq_len) if HAS_COS_MOD else m
        cos = tl.load(cos_ptr + cm * stride_cm + offs).to(tl.float32)
        sin = tl.load(sin_ptr + cm * stride_sm + offs).to(tl.float32)

        dqo_base = dqo_ptr + m * stride_dqom + h * stride_dqoh
        dqoa = tl.load(dqo_base + offs).to(tl.float32)
        dqob = tl.load(dqo_base + HALF + offs).to(tl.float32)
        dqa_rot = dqoa * cos + dqob * sin
        dqb_rot = dqob * cos - dqoa * sin
        q_base = q_ptr + m * stride_qm + h * stride_qh
        qa = tl.load(q_base + offs).to(tl.float32)
        qb = tl.load(q_base + HALF + offs).to(tl.float32)
        rq = tl.load(rq_ptr + m * HEADS + h).to(tl.float32)
        if NEED_DQW:
            acc_dqwa += dqa_rot * (qa * rq)
            acc_dqwb += dqb_rot * (qb * rq)
        dqa_n = dqa_rot * qwa
        dqb_n = dqb_rot * qwb
        cq = (tl.sum(dqa_n * qa, axis=0) + tl.sum(dqb_n * qb, axis=0)) * (rq * rq * inv_d)
        dq_base = dq_ptr + m * stride_dqm + h * stride_dqh
        tl.store(dq_base + offs, ((dqa_n - qa * cq) * rq).to(dq_ptr.dtype.element_ty))
        tl.store(dq_base + HALF + offs, ((dqb_n - qb * cq) * rq).to(dq_ptr.dtype.element_ty))

        dko_base = dko_ptr + m * stride_dkom + h * stride_dkoh
        dkoa = tl.load(dko_base + offs).to(tl.float32)
        dkob = tl.load(dko_base + HALF + offs).to(tl.float32)
        dka_rot = dkoa * cos + dkob * sin
        dkb_rot = dkob * cos - dkoa * sin
        k_base = k_ptr + m * stride_km + h * stride_kh
        ka = tl.load(k_base + offs).to(tl.float32)
        kb = tl.load(k_base + HALF + offs).to(tl.float32)
        rk = tl.load(rk_ptr + m * HEADS + h).to(tl.float32)
        if NEED_DKW:
            acc_dkwa += dka_rot * (ka * rk)
            acc_dkwb += dkb_rot * (kb * rk)
        dka_n = dka_rot * kwa
        dkb_n = dkb_rot * kwb
        ck = (tl.sum(dka_n * ka, axis=0) + tl.sum(dkb_n * kb, axis=0)) * (rk * rk * inv_d)
        dk_base = dk_ptr + m * stride_dkm + h * stride_dkh
        tl.store(dk_base + offs, ((dka_n - ka * ck) * rk).to(dk_ptr.dtype.element_ty))
        tl.store(dk_base + HALF + offs, ((dkb_n - kb * ck) * rk).to(dk_ptr.dtype.element_ty))

    if NEED_DQW:
        tl.atomic_add(dqw_ptr + offs, acc_dqwa)
        tl.atomic_add(dqw_ptr + HALF + offs, acc_dqwb)
    if NEED_DKW:
        tl.atomic_add(dkw_ptr + offs, acc_dkwa)
        tl.atomic_add(dkw_ptr + HALF + offs, acc_dkwb)


# ============================================================================
# 2. Launchers & Pure-PyTorch Fallbacks
# ============================================================================

def _pytorch_sdnq_dequant(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    zp: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N = int(w_q.shape[0])
    w2 = w_q.reshape(N, -1)
    K = int(w2.shape[1])
    if N == 0 or K == 0:
        return torch.empty((N, K), device=w_q.device, dtype=out_dtype)
    if scale.ndim >= 2 and scale.shape[0] == N and (scale.numel() % N) == 0:
        G = int(scale.numel() // N)
        if G > 0 and (K % G) == 0:
            GS = K // G
            wf = w2.reshape(N, G, GS).to(scale.dtype)
            sf = scale.reshape(N, G, 1)
            if zp is not None:
                zf = zp.reshape(N, G, 1).to(scale.dtype)
                res = torch.addcmul(zf, wf, sf)
            else:
                res = wf * sf
            return res.reshape(N, K).to(out_dtype)
    wf = w_q.to(scale.dtype)
    res = torch.addcmul(zp.to(scale.dtype), wf, scale) if zp is not None else wf * scale
    return res.reshape(N, K).to(out_dtype)


def _launch_sdnq_dequant(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    zp: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N = int(w_q.shape[0])
    w2 = w_q.reshape(N, -1)
    if not w2.is_contiguous():
        w2 = w2.contiguous()
    K = int(w2.shape[1])
    if N == 0 or K == 0:
        return torch.empty((N, K), device=w2.device, dtype=out_dtype)
    if (
        not _HAS_TRITON
        or not w2.is_cuda
        or not universal_fusions_enabled(w2.device)
        or out_dtype not in (torch.bfloat16, torch.float16)
        or w2.dtype not in (torch.uint8, torch.int8)
        or scale.ndim < 2
        or scale.shape[0] != N
        or (scale.numel() % N) != 0
        or (zp is not None and zp.shape != scale.shape)
    ):
        return _pytorch_sdnq_dequant(w_q, scale, zp, out_dtype)

    sc2 = scale.reshape(N, -1)
    if not sc2.is_contiguous():
        sc2 = sc2.contiguous()
    G = int(sc2.shape[1])
    if G <= 0 or (K % G) != 0:
        return _pytorch_sdnq_dequant(w_q, scale, zp, out_dtype)
    GS = K // G

    zp2 = zp.reshape(N, G).contiguous() if zp is not None else sc2
    out = torch.empty((N, K), device=w2.device, dtype=out_dtype)
    BN = 32
    BK = min(256, GS) if (GS >= 32 and (GS & (GS - 1)) == 0) else 256
    one_group_per_tile = (G == 1) or ((GS % BK) == 0)
    grid = (triton.cdiv(N, BN), triton.cdiv(K, BK))
    with torch.cuda.device(w2.device):
        _uf_sdnq_dequant_1pass_kernel[grid](
            w2, sc2, zp2, out,
            N, K, G, GS=GS, HAS_ZP=(zp is not None),
            ONE_GROUP_PER_TILE=one_group_per_tile,
            BLOCK_N=BN, BLOCK_K=BK, num_warps=4, num_stages=2,
        )
    return out


# ============================================================================
# 3. torch.library.custom_op Registrations (universal_fusions::*, 0 graph breaks!)
# ============================================================================

# --- 3a. Single-Pass SDNQ uint8/int8 Dequantizer ---

@torch.library.custom_op("universal_fusions::sdnq_dequant", mutates_args=())
def _op_sdnq_dequant(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    zp: Optional[torch.Tensor],
    out_dtype_code: int,  # 0=bfloat16, 1=float16
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_dtype_code == 0 else torch.float16
    return _launch_sdnq_dequant(w_q, scale, zp, out_dtype)


@_op_sdnq_dequant.register_fake
def _op_sdnq_dequant_fake(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    zp: Optional[torch.Tensor],
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_dtype_code == 0 else torch.float16
    N = w_q.shape[0]
    K = w_q.numel() // N
    return w_q.new_empty((N, K), dtype=out_dtype)


def universal_sdnq_dequant(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    zp: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Single-pass SDNQ uint8/int8 dequantizer (Triton on CUDA SM 7.5+, PyTorch fallback elsewhere)."""
    if (
        out_dtype in (torch.bfloat16, torch.float16)
        and w_q.is_cuda
        and w_q.dtype in (torch.uint8, torch.int8)
        and w_q.ndim >= 2
        and w_q.shape[0] > 0
        and scale.ndim >= 2
        and scale.shape[0] == w_q.shape[0]
        and (scale.numel() % w_q.shape[0]) == 0
        and (zp is None or zp.shape == scale.shape)
        and universal_fusions_enabled(w_q.device)
    ):
        N = int(w_q.shape[0])
        K = int(w_q.numel() // N)
        G = int(scale.numel() // N)
        if K > 0 and G > 0 and (K % G) == 0:
            return _op_sdnq_dequant(w_q, scale, zp, 0 if out_dtype == torch.bfloat16 else 1)
    return _pytorch_sdnq_dequant(w_q, scale, zp, out_dtype)


# --- 3b. MOSS SiTU Forward + Backward ---

@torch.library.custom_op("universal_fusions::moss_situ_fwd", mutates_args=())
def _op_moss_situ_fwd(ug: torch.Tensor) -> torch.Tensor:
    ug_c = ug if ug.is_contiguous() else ug.contiguous()
    prefix = ug_c.shape[:-1]
    H = ug_c.shape[-1] // 2
    ug_2d = ug_c.reshape(-1, 2 * H)
    M = ug_2d.shape[0]
    if not _HAS_TRITON or not ug_c.is_cuda:
        h, g = ug_2d.float().chunk(2, -1)
        out = (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
        return out.to(ug_c.dtype).reshape(*prefix, H)
    s = torch.empty((M, H), device=ug_c.device, dtype=ug_c.dtype)
    if M > 0 and H > 0:
        bh = 1024 if H >= 1024 else max(64, _next_pow2(H))
        with torch.cuda.device(ug_c.device):
            _uf_moss_situ_fwd_kernel[(M, triton.cdiv(H, bh))](
                ug_2d, s, H, ug_2d.stride(0), s.stride(0),
                BLOCK_H=bh, num_warps=4, num_stages=2,
            )
    return s.reshape(*prefix, H)


@_op_moss_situ_fwd.register_fake
def _op_moss_situ_fwd_fake(ug: torch.Tensor) -> torch.Tensor:
    return ug.new_empty((*ug.shape[:-1], ug.shape[-1] // 2))


@torch.library.custom_op("universal_fusions::moss_situ_bwd", mutates_args=())
def _op_moss_situ_bwd(ug: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
    ug_c = ug if ug.is_contiguous() else ug.contiguous()
    ds_c = ds if ds.is_contiguous() else ds.contiguous()
    H = ds_c.shape[-1]
    ug_2d = ug_c.reshape(-1, 2 * H)
    ds_2d = ds_c.reshape(-1, H)
    M = ds_2d.shape[0]
    if not _HAS_TRITON or not ug_c.is_cuda:
        h, g = ug_2d.float().chunk(2, -1)
        dsf = ds_2d.float()
        th = torch.tanh(h * 0.04)
        tg = torch.tanh(g * 0.25)
        sg = torch.sigmoid(g)
        u = 4.0 * tg * sg
        v = 25.0 * th
        dh = dsf * u * (1.0 - th * th)
        dg = dsf * v * ((1.0 - tg * tg) * sg + u * (1.0 - sg))
        return torch.cat((dh, dg), dim=-1).to(ug_c.dtype).reshape(ug_c.shape)
    dug = torch.empty_like(ug_2d)
    if M > 0 and H > 0:
        bh = 512 if H >= 512 else max(64, _next_pow2(H))
        with torch.cuda.device(ug_c.device):
            _uf_moss_situ_bwd_kernel[(M, triton.cdiv(H, bh))](
                ug_2d, ds_2d, dug, H,
                ug_2d.stride(0), ds_2d.stride(0), dug.stride(0),
                BLOCK_H=bh, num_warps=4, num_stages=2,
            )
    return dug.reshape(ug_c.shape)


@_op_moss_situ_bwd.register_fake
def _op_moss_situ_bwd_fake(ug: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(ug)


def _moss_situ_setup(ctx, inputs, output):
    (ug,) = inputs
    ctx.save_for_backward(ug)


def _moss_situ_bwd(ctx, grad_s: torch.Tensor):
    (ug,) = ctx.saved_tensors
    return (_op_moss_situ_bwd(ug, grad_s),) if ctx.needs_input_grad[0] else (None,)


_op_moss_situ_fwd.register_autograd(_moss_situ_bwd, setup_context=_moss_situ_setup)


def universal_moss_situ(ug: torch.Tensor) -> torch.Tensor:
    if ug.is_cuda and ug.dtype in (torch.bfloat16, torch.float16) and universal_fusions_enabled(ug.device):
        return _op_moss_situ_fwd(ug)
    h, g = ug.chunk(2, -1)
    if ug.dtype == torch.float16:
        hf, gf = h.float(), g.float()
        return (
            (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf))
            * (25.0 * torch.tanh(hf / 25.0))
        ).to(ug.dtype)
    return (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))


# --- 3c. MOSS 2D-Parallel Fused QK-RMSNorm + 4D Split-Half RoPE ---

@torch.library.custom_op("universal_fusions::moss_qk_rmsnorm_rope_fwd", mutates_args=())
def _op_moss_qk_rmsnorm_rope_fwd(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    rope: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = q_raw.shape[1]
    D = q_raw.shape[2]
    head_dim = D // heads
    half = head_dim // 2
    q_2d = q_raw.reshape(M, D)
    k_2d = k_raw.reshape(M, D)
    r_2d = rope.reshape(M, head_dim)
    if not q_2d.is_contiguous():
        q_2d = q_2d.contiguous()
    if not k_2d.is_contiguous():
        k_2d = k_2d.contiguous()
    if not r_2d.is_contiguous():
        r_2d = r_2d.contiguous()
    qw_c = qw if qw.is_contiguous() else qw.contiguous()
    kw_c = kw if kw.is_contiguous() else kw.contiguous()

    q_out = torch.empty((M, heads, head_dim), device=q_2d.device, dtype=q_2d.dtype)
    k_out = torch.empty((M, heads, head_dim), device=k_2d.device, dtype=k_2d.dtype)
    rq = torch.empty((M, heads), device=q_2d.device, dtype=torch.float32)
    rk = torch.empty((M, heads), device=k_2d.device, dtype=torch.float32)
    if M > 0:
        with torch.cuda.device(q_2d.device):
            _uf_moss_qk_rmsnorm_rope_fwd_kernel[(M, heads)](
                q_2d, k_2d, r_2d, qw_c, kw_c,
                q_out, k_out, rq, rk,
                q_2d.stride(0), k_2d.stride(0), r_2d.stride(0),
                D, D,
                HEADS=heads, HALF=half, num_warps=2, num_stages=2,
            )
    return q_out, k_out, rq, rk


@_op_moss_qk_rmsnorm_rope_fwd.register_fake
def _op_moss_qk_rmsnorm_rope_fwd_fake(
    q_raw: torch.Tensor, k_raw: torch.Tensor, rope: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = q_raw.shape[1]
    head_dim = q_raw.shape[2] // heads
    return (
        q_raw.new_empty((M, heads, head_dim)),
        k_raw.new_empty((M, heads, head_dim)),
        q_raw.new_empty((M, heads), dtype=torch.float32),
        k_raw.new_empty((M, heads), dtype=torch.float32),
    )


@torch.library.custom_op("universal_fusions::moss_qk_rmsnorm_rope_bwd", mutates_args=())
def _op_moss_qk_rmsnorm_rope_bwd(
    dq_out: torch.Tensor, dk_out: torch.Tensor,
    q_raw: torch.Tensor, k_raw: torch.Tensor, rope: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, rq: torch.Tensor, rk: torch.Tensor,
    heads: int, need_dqw: bool, need_dkw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = q_raw.shape[1]
    D = q_raw.shape[2]
    head_dim = D // heads
    half = head_dim // 2
    dqo_2d = dq_out.reshape(M, D).contiguous()
    dko_2d = dk_out.reshape(M, D).contiguous()
    q_2d = q_raw.reshape(M, D).contiguous()
    k_2d = k_raw.reshape(M, D).contiguous()
    r_2d = rope.reshape(M, head_dim).contiguous()
    qw_c = qw if qw.is_contiguous() else qw.contiguous()
    kw_c = kw if kw.is_contiguous() else kw.contiguous()

    dq = torch.empty((M, D), device=q_2d.device, dtype=q_2d.dtype)
    dk = torch.empty((M, D), device=k_2d.device, dtype=k_2d.dtype)
    dqw_f32 = torch.zeros((head_dim,), device=q_2d.device, dtype=torch.float32) if need_dqw else q_2d.new_empty((1,), dtype=torch.float32)
    dkw_f32 = torch.zeros((head_dim,), device=k_2d.device, dtype=torch.float32) if need_dkw else k_2d.new_empty((1,), dtype=torch.float32)

    if M > 0:
        dev_idx = _device_index(q_2d.device)
        if need_dqw or need_dkw:
            # Dynamic SM-scaled grid so low-SM GPUs (24-40 SMs) hit full occupancy with low atomic contention.
            target_m = max(1, (_sm_count(dev_idx) * 2 + heads - 1) // heads)
            n_m_ctas = min(M, target_m)
            rows_per_cta = (M + n_m_ctas - 1) // n_m_ctas
        else:
            n_m_ctas = M
            rows_per_cta = 1
        with torch.cuda.device(q_2d.device):
            _uf_moss_qk_rmsnorm_rope_bwd_kernel[(n_m_ctas, heads)](
                dqo_2d, dko_2d, q_2d, k_2d, r_2d, qw_c, kw_c, rq, rk,
                dq, dk, dqw_f32, dkw_f32,
                M, rows_per_cta,
                q_2d.stride(0), k_2d.stride(0), r_2d.stride(0),
                dqo_2d.stride(0), dko_2d.stride(0),
                NEED_DQW=need_dqw, NEED_DKW=need_dkw,
                HEADS=heads, HALF=half, num_warps=2, num_stages=2,
            )
    return (
        dq.reshape(q_raw.shape),
        dk.reshape(k_raw.shape),
        dqw_f32.to(qw.dtype) if need_dqw else qw.new_empty((0,)),
        dkw_f32.to(kw.dtype) if need_dkw else kw.new_empty((0,)),
    )


@_op_moss_qk_rmsnorm_rope_bwd.register_fake
def _op_moss_qk_rmsnorm_rope_bwd_fake(
    dq_out: torch.Tensor, dk_out: torch.Tensor,
    q_raw: torch.Tensor, k_raw: torch.Tensor, rope: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, rq: torch.Tensor, rk: torch.Tensor,
    heads: int, need_dqw: bool, need_dkw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q_raw),
        torch.empty_like(k_raw),
        torch.empty_like(qw) if need_dqw else qw.new_empty((0,)),
        torch.empty_like(kw) if need_dkw else kw.new_empty((0,)),
    )


def _moss_qk_rope_setup(ctx, inputs, output):
    q_raw, k_raw, rope, qw, kw, heads = inputs
    _, _, rq, rk = output
    ctx.save_for_backward(q_raw, k_raw, rope, qw, kw, rq, rk)
    ctx.heads = int(heads)


def _moss_qk_rope_bwd(ctx, dq_out, dk_out, _grq, _grk):
    q_raw, k_raw, rope, qw, kw, rq, rk = ctx.saved_tensors
    if dq_out is None:
        dq_out = torch.zeros((q_raw.shape[1], ctx.heads, q_raw.shape[2] // ctx.heads), device=q_raw.device, dtype=q_raw.dtype)
    if dk_out is None:
        dk_out = torch.zeros((k_raw.shape[1], ctx.heads, k_raw.shape[2] // ctx.heads), device=k_raw.device, dtype=k_raw.dtype)
    need_dqw = bool(ctx.needs_input_grad[3])
    need_dkw = bool(ctx.needs_input_grad[4])
    dq, dk, dqw, dkw = _op_moss_qk_rmsnorm_rope_bwd(
        dq_out, dk_out, q_raw, k_raw, rope, qw, kw, rq, rk,
        ctx.heads, need_dqw, need_dkw,
    )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        None,
        dqw if need_dqw else None,
        dkw if need_dkw else None,
        None,
    )


_op_moss_qk_rmsnorm_rope_fwd.register_autograd(_moss_qk_rope_bwd, setup_context=_moss_qk_rope_setup)


def universal_moss_qk_rmsnorm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MOSS QK-RMSNorm + 4D split-half RoPE returning contiguous ``(M, heads, head_dim)``."""
    head_dim = q_raw.shape[-1] // heads
    is_pow2_hd = head_dim >= 16 and head_dim <= 256 and (head_dim & (head_dim - 1)) == 0
    if (
        q_raw.is_cuda
        and q_raw.ndim == 3
        and q_raw.shape[0] == 1
        and is_pow2_hd
        and q_raw.dtype in (torch.bfloat16, torch.float16)
        and rope.dtype == q_raw.dtype
        and universal_fusions_enabled(q_raw.device)
    ):
        q_rot, k_rot, _, _ = _op_moss_qk_rmsnorm_rope_fwd(q_raw, k_raw, rope, q_weight, k_weight, heads)
        return q_rot, k_rot
    # Exact PyTorch fallback
    from trainer.modeling.moss_image import _rotate

    def _rmsnorm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        y = tf * torch.rsqrt(tf.square().mean(-1, keepdim=True) + 1e-6)
        return y.to(t.dtype) * w

    shape = (*q_raw.shape[:2], heads, head_dim)
    qn = _rmsnorm(q_raw.reshape(shape), q_weight)
    kn = _rmsnorm(k_raw.reshape(shape), k_weight)
    return _rotate(qn, rope)[0].contiguous(), _rotate(kn, rope)[0].contiguous()


# --- 3d. MOSS Persistent Compact (mod_c, sid) RMSNorm + AdaLN + ResGate (LoRA & Full-FT) ---

@torch.library.custom_op("universal_fusions::moss_rmsnorm_adaln_fwd", mutates_args=())
def _op_moss_rmsnorm_adaln_fwd(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    mod_c: torch.Tensor,
    sid: torch.Tensor,
    shift_idx: int,
    scale_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    nw_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = x2.shape
    y = torch.empty(x2.shape, device=x2.device, dtype=mod_c_c.dtype)
    rstd = torch.empty((M,), device=x2.device, dtype=torch.float32)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(x2.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(x2.device):
            _uf_moss_rmsnorm_adaln_fwd_kernel[(n_ctas,)](
                x2, nw_c, mod_c_c, sid_c, y, rstd,
                M, rows_per_cta,
                x2.stride(0), mod_c_c.stride(0), mod_c_c.stride(1), y.stride(0),
                MOD_SHIFT_IDX=shift_idx, MOD_SCALE_IDX=scale_idx,
                D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return y.reshape(x.shape), rstd


@_op_moss_rmsnorm_adaln_fwd.register_fake
def _op_moss_rmsnorm_adaln_fwd_fake(
    x: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    shift_idx: int, scale_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.numel() // x.shape[-1]
    return x.new_empty(x.shape, dtype=mod_c.dtype), x.new_empty((M,), dtype=torch.float32)


@torch.library.custom_op("universal_fusions::moss_rmsnorm_adaln_bwd", mutates_args=())
def _op_moss_rmsnorm_adaln_bwd(
    x: torch.Tensor, dy: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor,
    sid: torch.Tensor, rstd: torch.Tensor,
    shift_idx: int, scale_idx: int,
    need_dnw: bool, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    dy2 = dy.reshape(-1, dy.shape[-1]).contiguous()
    nw_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = x2.shape
    B = mod_c_c.shape[0]
    dx = torch.empty_like(x2)
    dnw_f32 = torch.zeros((D,), device=x2.device, dtype=torch.float32) if need_dnw else x2.new_empty((1,), dtype=torch.float32)
    dmod_f32 = torch.zeros((B, 6, D), device=x2.device, dtype=torch.float32) if need_dmod else x2.new_empty((1,), dtype=torch.float32)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(x2.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(x2.device):
            _uf_moss_rmsnorm_adaln_bwd_kernel[(n_ctas,)](
                x2, dy2, nw_c, mod_c_c, sid_c, rstd,
                dx, dnw_f32, dmod_f32,
                M, rows_per_cta,
                x2.stride(0), dy2.stride(0), mod_c_c.stride(0), mod_c_c.stride(1), dx.stride(0),
                MOD_SHIFT_IDX=shift_idx, MOD_SCALE_IDX=scale_idx,
                NEED_DNW=need_dnw, NEED_DMOD=need_dmod,
                D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return (
        dx.reshape(x.shape),
        dnw_f32.to(norm_w.dtype) if need_dnw else norm_w.new_empty((0,)),
        dmod_f32.to(mod_c.dtype) if need_dmod else mod_c.new_empty((0,)),
    )


@_op_moss_rmsnorm_adaln_bwd.register_fake
def _op_moss_rmsnorm_adaln_bwd_fake(
    x: torch.Tensor, dy: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor,
    sid: torch.Tensor, rstd: torch.Tensor,
    shift_idx: int, scale_idx: int,
    need_dnw: bool, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x),
        torch.empty_like(norm_w) if need_dnw else norm_w.new_empty((0,)),
        torch.empty_like(mod_c) if need_dmod else mod_c.new_empty((0,)),
    )


def _moss_rmsnorm_adaln_setup(ctx, inputs, output):
    x, norm_w, mod_c, sid, shift_idx, scale_idx = inputs
    _, rstd = output
    ctx.save_for_backward(x, norm_w, mod_c, sid, rstd)
    ctx.indices = (int(shift_idx), int(scale_idx))


def _moss_rmsnorm_adaln_bwd(ctx, grad_y, _gr):
    x, norm_w, mod_c, sid, rstd = ctx.saved_tensors
    shift_idx, scale_idx = ctx.indices
    need_dnw = bool(ctx.needs_input_grad[1])
    need_dmod = bool(ctx.needs_input_grad[2])
    dx, dnw, dmod = _op_moss_rmsnorm_adaln_bwd(
        x, grad_y, norm_w, mod_c, sid, rstd, shift_idx, scale_idx, need_dnw, need_dmod
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dnw if need_dnw else None,
        dmod if need_dmod else None,
        None, None, None,
    )


_op_moss_rmsnorm_adaln_fwd.register_autograd(_moss_rmsnorm_adaln_bwd, setup_context=_moss_rmsnorm_adaln_setup)


@torch.library.custom_op("universal_fusions::moss_res_gate_rmsnorm_adaln_fwd", mutates_args=())
def _op_moss_res_gate_rmsnorm_adaln_fwd(
    x: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor,
    mod_c: torch.Tensor, sid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2_in = x.reshape(-1, x.shape[-1]).contiguous()
    o2 = o_out.reshape(-1, o_out.shape[-1]).contiguous()
    nw_c = norm2_w if norm2_w.is_contiguous() else norm2_w.contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = x2_in.shape
    x2 = torch.empty_like(x2_in)
    y2 = torch.empty(x2_in.shape, device=x2_in.device, dtype=mod_c_c.dtype)
    rstd = torch.empty((M,), device=x2_in.device, dtype=torch.float32)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(x2_in.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(x2_in.device):
            _uf_moss_res_gate_rmsnorm_adaln_fwd_kernel[(n_ctas,)](
                x2_in, o2, nw_c, mod_c_c, sid_c,
                x2, y2, rstd,
                M, rows_per_cta,
                x2_in.stride(0), o2.stride(0), mod_c_c.stride(0), mod_c_c.stride(1),
                x2.stride(0), y2.stride(0),
                D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return x2.reshape(x.shape), y2.reshape(x.shape), rstd


@_op_moss_res_gate_rmsnorm_adaln_fwd.register_fake
def _op_moss_res_gate_rmsnorm_adaln_fwd_fake(
    x: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor,
    mod_c: torch.Tensor, sid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = x.numel() // x.shape[-1]
    return (
        torch.empty_like(x),
        x.new_empty(x.shape, dtype=mod_c.dtype),
        x.new_empty((M,), dtype=torch.float32),
    )


@torch.library.custom_op("universal_fusions::moss_res_gate_rmsnorm_adaln_bwd", mutates_args=())
def _op_moss_res_gate_rmsnorm_adaln_bwd(
    x2: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor,
    mod_c: torch.Tensor, sid: torch.Tensor, rstd: torch.Tensor,
    dx2: torch.Tensor, dy2: torch.Tensor,
    need_dnw: bool, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x2_c = x2.reshape(-1, x2.shape[-1]).contiguous()
    dx2_c = dx2.reshape(-1, dx2.shape[-1]).contiguous()
    dy2_c = dy2.reshape(-1, dy2.shape[-1]).contiguous()
    o_c = o_out.reshape(-1, o_out.shape[-1]).contiguous() if need_dmod else dy2_c
    nw_c = norm2_w if norm2_w.is_contiguous() else norm2_w.contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = x2_c.shape
    B = mod_c_c.shape[0]
    dx = torch.empty_like(x2_c)
    do = torch.empty(x2_c.shape, device=x2_c.device, dtype=mod_c_c.dtype)
    dnw_f32 = torch.zeros((D,), device=x2_c.device, dtype=torch.float32) if need_dnw else x2_c.new_empty((1,), dtype=torch.float32)
    dmod_f32 = torch.zeros((B, 6, D), device=x2_c.device, dtype=torch.float32) if need_dmod else x2_c.new_empty((1,), dtype=torch.float32)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(x2_c.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(x2_c.device):
            _uf_moss_res_gate_rmsnorm_adaln_bwd_kernel[(n_ctas,)](
                x2_c, o_c, nw_c, mod_c_c, sid_c, rstd,
                dx2_c, dy2_c,
                dx, do, dnw_f32, dmod_f32,
                M, rows_per_cta,
                x2_c.stride(0), o_c.stride(0), mod_c_c.stride(0), mod_c_c.stride(1),
                dx2_c.stride(0), dy2_c.stride(0), dx.stride(0), do.stride(0),
                NEED_DNW=need_dnw, NEED_DMOD=need_dmod,
                D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return (
        dx.reshape(x2.shape),
        do.reshape(x2.shape),
        dnw_f32.to(norm2_w.dtype) if need_dnw else norm2_w.new_empty((0,)),
        dmod_f32.to(mod_c.dtype) if need_dmod else mod_c.new_empty((0,)),
    )


@_op_moss_res_gate_rmsnorm_adaln_bwd.register_fake
def _op_moss_res_gate_rmsnorm_adaln_bwd_fake(
    x2: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor,
    mod_c: torch.Tensor, sid: torch.Tensor, rstd: torch.Tensor,
    dx2: torch.Tensor, dy2: torch.Tensor,
    need_dnw: bool, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x2),
        x2.new_empty(x2.shape, dtype=mod_c.dtype),
        torch.empty_like(norm2_w) if need_dnw else norm2_w.new_empty((0,)),
        torch.empty_like(mod_c) if need_dmod else mod_c.new_empty((0,)),
    )


def _moss_res_gate_rmsnorm_adaln_setup(ctx, inputs, output):
    _x, o_out, norm2_w, mod_c, sid = inputs
    x2, _y2, rstd = output
    save_o = bool(mod_c.requires_grad)
    ctx.save_for_backward(x2, o_out if save_o else mod_c.new_empty((0,)), norm2_w, mod_c, sid, rstd)


def _moss_res_gate_rmsnorm_adaln_bwd(ctx, grad_x2, grad_y2, _gr):
    x2, o_out, norm2_w, mod_c, sid, rstd = ctx.saved_tensors
    dx2 = grad_x2 if grad_x2 is not None else torch.zeros_like(x2)
    dy2 = grad_y2 if grad_y2 is not None else torch.zeros(x2.shape, device=x2.device, dtype=mod_c.dtype)
    need_dnw = bool(ctx.needs_input_grad[2])
    need_dmod = bool(ctx.needs_input_grad[3])
    dx, do, dnw, dmod = _op_moss_res_gate_rmsnorm_adaln_bwd(
        x2, o_out, norm2_w, mod_c, sid, rstd, dx2, dy2, need_dnw, need_dmod
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        do if ctx.needs_input_grad[1] else None,
        dnw if need_dnw else None,
        dmod if need_dmod else None,
        None,
    )


_op_moss_res_gate_rmsnorm_adaln_fwd.register_autograd(
    _moss_res_gate_rmsnorm_adaln_bwd, setup_context=_moss_res_gate_rmsnorm_adaln_setup
)


@torch.library.custom_op("universal_fusions::moss_res_gate_fwd", mutates_args=())
def _op_moss_res_gate_fwd(
    x: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int,
) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    d2 = delta.reshape(-1, delta.shape[-1]).contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = x2.shape
    out = torch.empty_like(x2)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(x2.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(x2.device):
            _uf_moss_res_gate_fwd_kernel[(n_ctas,)](
                x2, d2, mod_c_c, sid_c, out,
                M, rows_per_cta,
                x2.stride(0), d2.stride(0), mod_c_c.stride(0), mod_c_c.stride(1), out.stride(0),
                MOD_GATE_IDX=gate_idx, D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return out.reshape(x.shape)


@_op_moss_res_gate_fwd.register_fake
def _op_moss_res_gate_fwd_fake(
    x: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int,
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("universal_fusions::moss_res_gate_bwd", mutates_args=())
def _op_moss_res_gate_bwd(
    dout: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    gate_idx: int, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    do2 = dout.reshape(-1, dout.shape[-1]).contiguous()
    mod_c_c = mod_c if mod_c.is_contiguous() else mod_c.contiguous()
    sid_c = sid if sid.is_contiguous() else sid.contiguous()
    M, D = do2.shape
    B = mod_c_c.shape[0]
    dd = torch.empty(do2.shape, device=do2.device, dtype=mod_c_c.dtype)
    d2 = delta.reshape(-1, delta.shape[-1]).contiguous() if need_dmod else dd
    dmod_f32 = torch.zeros((B, 6, D), device=do2.device, dtype=torch.float32) if need_dmod else do2.new_empty((1,), dtype=torch.float32)
    if M > 0:
        block_d = _next_pow2(D)
        n_ctas, rows_per_cta = _persistent_row_grid(M, _device_index(do2.device), mult=4)
        nw = 8 if block_d >= 2048 else 4
        with torch.cuda.device(do2.device):
            _uf_moss_res_gate_bwd_kernel[(n_ctas,)](
                do2, d2, mod_c_c, sid_c, dd, dmod_f32,
                M, rows_per_cta,
                do2.stride(0), d2.stride(0), mod_c_c.stride(0), mod_c_c.stride(1), dd.stride(0),
                MOD_GATE_IDX=gate_idx, NEED_DMOD=need_dmod,
                D=D, BLOCK_D=block_d, num_warps=nw, num_stages=2,
            )
    return dd.reshape(dout.shape), (dmod_f32.to(mod_c.dtype) if need_dmod else mod_c.new_empty((0,)))


@_op_moss_res_gate_bwd.register_fake
def _op_moss_res_gate_bwd_fake(
    dout: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    gate_idx: int, need_dmod: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        dout.new_empty(dout.shape, dtype=mod_c.dtype),
        (torch.empty_like(mod_c) if need_dmod else mod_c.new_empty((0,))),
    )


def _moss_res_gate_setup(ctx, inputs, output):
    _x, delta, mod_c, sid, gate_idx = inputs
    save_d = bool(mod_c.requires_grad)
    ctx.save_for_backward(delta if save_d else mod_c.new_empty((0,)), mod_c, sid)
    ctx.gate_idx = int(gate_idx)


def _moss_res_gate_bwd(ctx, grad_out):
    delta, mod_c, sid = ctx.saved_tensors
    need_dd = bool(ctx.needs_input_grad[1])
    need_dmod = bool(ctx.needs_input_grad[2])
    if need_dd or need_dmod:
        dd, dmod = _op_moss_res_gate_bwd(grad_out, delta, mod_c, sid, ctx.gate_idx, need_dmod)
    else:
        dd = dmod = None
    return (
        grad_out if ctx.needs_input_grad[0] else None,
        dd if need_dd else None,
        dmod if need_dmod else None,
        None,
        None,
    )


_op_moss_res_gate_fwd.register_autograd(_moss_res_gate_bwd, setup_context=_moss_res_gate_setup)


def universal_moss_rmsnorm_adaln(
    x: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    shift_idx: int, scale_idx: int,
) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and mod_c.dtype in (torch.bfloat16, torch.float16)
        and universal_fusions_enabled(x.device)
    ):
        y, _ = _op_moss_rmsnorm_adaln_fwd(x, norm_w, mod_c, sid, shift_idx, scale_idx)
        return y
    xf = x.float()
    xn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * norm_w
    sid_l = sid.long()
    sh = mod_c[sid_l, shift_idx].view_as(x)
    sc = mod_c[sid_l, scale_idx].view_as(x)
    if x.dtype == torch.float32 and mod_c.dtype != torch.float32:
        return (xn * (1.0 + sc.float()) + sh.float()).to(mod_c.dtype)
    return (xn * (1.0 + sc) + sh).to(mod_c.dtype)


def universal_moss_res_gate_rmsnorm_adaln(
    x: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and mod_c.dtype in (torch.bfloat16, torch.float16)
        and universal_fusions_enabled(x.device)
    ):
        x2, y2, _ = _op_moss_res_gate_rmsnorm_adaln_fwd(x, o_out, norm2_w, mod_c, sid)
        return x2, y2
    sid_l = sid.long()
    ga = mod_c[sid_l, 2].view_as(x)
    if x.dtype == torch.float32 and mod_c.dtype != torch.float32:
        x2 = x + o_out.float() * ga.float()
    else:
        x2 = (x + o_out * ga).to(x.dtype)
    y2 = universal_moss_rmsnorm_adaln(x2, norm2_w, mod_c, sid, 3, 4)
    return x2, y2


def universal_moss_res_gate(
    x: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int,
) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and mod_c.dtype in (torch.bfloat16, torch.float16)
        and universal_fusions_enabled(x.device)
    ):
        return _op_moss_res_gate_fwd(x, delta, mod_c, sid, gate_idx)
    gv = mod_c[sid.long(), gate_idx].view_as(x)
    if x.dtype == torch.float32 and mod_c.dtype != torch.float32:
        return x + delta.float() * gv.float()
    return (x + delta * gv).to(x.dtype)


# --- 3e. Anima Universal SM 7.5+ Fused ResGate + AdaLN LayerNorm (Packed & Batched) ---

@torch.library.custom_op("universal_fusions::anima_res_adaln_fwd", mutates_args=())
def _op_anima_res_adaln_fwd(
    x: torch.Tensor,
    res: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    sample_ids: Optional[torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x if x.is_contiguous() else x.contiguous()
    r_c = res if res.is_contiguous() else res.contiguous()
    D = x_c.shape[-1]
    M_total = x_c.numel() // D
    x_out = torch.empty_like(x_c)
    y_out = torch.empty(x_c.shape, device=x_c.device, dtype=shift.dtype)
    mean = torch.empty((M_total,), device=x_c.device, dtype=torch.float32)
    rstd = torch.empty((M_total,), device=x_c.device, dtype=torch.float32)
    if M_total == 0:
        return x_out, y_out, mean, rstd

    block_d = _next_pow2(D)
    even_d = D == block_d
    nw = 8 if block_d >= 2048 else 4
    dev_idx = _device_index(x_c.device)

    g_2d = gate.reshape(-1, D).contiguous()
    sh_2d = shift.reshape(-1, D).contiguous()
    sc_2d = scale.reshape(-1, D).contiguous()

    with torch.cuda.device(x_c.device):
        if sample_ids is not None:
            sid = sample_ids.contiguous()
            n_ctas, rows_per_cta = _persistent_row_grid(M_total, dev_idx, mult=4)
            _uf_anima_res_adaln_fwd_packed_kernel[(n_ctas,)](
                x_c, r_c, g_2d, sh_2d, sc_2d, sid,
                x_out, y_out, mean, rstd,
                M_total,
                x_c.stride(0), r_c.stride(0), g_2d.stride(0), sh_2d.stride(0), sc_2d.stride(0),
                x_out.stride(0), y_out.stride(0),
                float(eps), rows_per_cta,
                D=D, BLOCK_D=block_d, EVEN_D=even_d, num_warps=nw, num_stages=2,
            )
        else:
            B, L = x_c.shape[0], x_c.shape[1]
            target_total = max(_sm_count(dev_idx) * 4, 32)
            ctas_per_b = max(1, min(L, (target_total + B - 1) // B))
            rows_per_cta = (L + ctas_per_b - 1) // ctas_per_b
            n_r = (L + rows_per_cta - 1) // rows_per_cta
            _uf_anima_res_adaln_fwd_batched_kernel[(n_r, B)](
                x_c, r_c, g_2d, sh_2d, sc_2d,
                x_out, y_out, mean, rstd,
                L, rows_per_cta,
                x_c.stride(0), x_c.stride(1), r_c.stride(0), r_c.stride(1),
                g_2d.stride(0), sh_2d.stride(0), sc_2d.stride(0),
                x_out.stride(0), x_out.stride(1), y_out.stride(0), y_out.stride(1),
                float(eps),
                D=D, BLOCK_D=block_d, EVEN_D=even_d, num_warps=nw, num_stages=2,
            )
    return x_out, y_out, mean, rstd


@_op_anima_res_adaln_fwd.register_fake
def _op_anima_res_adaln_fwd_fake(
    x: torch.Tensor, res: torch.Tensor, gate: torch.Tensor,
    shift: torch.Tensor, scale: torch.Tensor, sample_ids: Optional[torch.Tensor], eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M_total = x.numel() // x.shape[-1]
    return (
        torch.empty_like(x),
        x.new_empty(x.shape, dtype=shift.dtype),
        x.new_empty((M_total,), dtype=torch.float32),
        x.new_empty((M_total,), dtype=torch.float32),
    )


@torch.library.custom_op("universal_fusions::anima_res_adaln_bwd", mutates_args=())
def _op_anima_res_adaln_bwd(
    x_next: torch.Tensor,
    res: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    sample_ids: Optional[torch.Tensor],
    dx_next: torch.Tensor,
    dy: torch.Tensor,
    need_dg: bool,
    need_mod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x_next.shape[-1]
    M_total = x_next.numel() // D
    g_2d = gate.reshape(-1, D).contiguous()
    sc_2d = scale.reshape(-1, D).contiguous()
    B = g_2d.shape[0]

    xn_c = x_next if x_next.is_contiguous() else x_next.contiguous()
    r_c = res if res.is_contiguous() else res.contiguous()
    dxn_c = dx_next if dx_next.is_contiguous() else dx_next.contiguous()
    dy_c = dy if dy.is_contiguous() else dy.contiguous()

    dx = torch.empty_like(xn_c)
    dres = torch.empty_like(r_c)
    dg_f32 = torch.zeros((B, D), device=xn_c.device, dtype=torch.float32) if need_dg else xn_c.new_empty((1,), dtype=torch.float32)
    dsh_f32 = torch.zeros((B, D), device=xn_c.device, dtype=torch.float32) if need_mod else xn_c.new_empty((1,), dtype=torch.float32)
    dsc_f32 = torch.zeros((B, D), device=xn_c.device, dtype=torch.float32) if need_mod else xn_c.new_empty((1,), dtype=torch.float32)

    if M_total > 0:
        block_d = _next_pow2(D)
        even_d = D == block_d
        nw = 8 if block_d >= 2048 else 4
        dev_idx = _device_index(xn_c.device)
        with torch.cuda.device(xn_c.device):
            if sample_ids is not None:
                sid = sample_ids.contiguous()
                n_ctas, rows_per_cta = _persistent_row_grid(M_total, dev_idx, mult=4)
                _uf_anima_res_adaln_bwd_packed_kernel[(n_ctas,)](
                    xn_c, r_c, g_2d, sc_2d, mean, rstd, sid,
                    dxn_c, dy_c,
                    dx, dres, dg_f32, dsh_f32, dsc_f32,
                    M_total,
                    xn_c.stride(0), r_c.stride(0), g_2d.stride(0), sc_2d.stride(0),
                    dxn_c.stride(0), dy_c.stride(0), dx.stride(0), dres.stride(0),
                    rows_per_cta,
                    NEED_DG=need_dg, NEED_MOD=need_mod,
                    D=D, BLOCK_D=block_d, EVEN_D=even_d, num_warps=nw, num_stages=2,
                )
            else:
                B_in, L = xn_c.shape[0], xn_c.shape[1]
                target_total = max(_sm_count(dev_idx) * 4, 32)
                ctas_per_b = max(1, min(L, (target_total + B_in - 1) // B_in))
                rows_per_cta = (L + ctas_per_b - 1) // ctas_per_b
                n_r = (L + rows_per_cta - 1) // rows_per_cta
                _uf_anima_res_adaln_bwd_batched_kernel[(n_r, B_in)](
                    xn_c, r_c, g_2d, sc_2d, mean, rstd,
                    dxn_c, dy_c,
                    dx, dres, dg_f32, dsh_f32, dsc_f32,
                    L, rows_per_cta,
                    xn_c.stride(0), xn_c.stride(1), r_c.stride(0), r_c.stride(1),
                    g_2d.stride(0), sc_2d.stride(0),
                    dxn_c.stride(0), dxn_c.stride(1), dy_c.stride(0), dy_c.stride(1),
                    dx.stride(0), dx.stride(1), dres.stride(0), dres.stride(1),
                    NEED_DG=need_dg, NEED_MOD=need_mod,
                    D=D, BLOCK_D=block_d, EVEN_D=even_d, num_warps=nw, num_stages=2,
                )

    dg_out = dg_f32.to(gate.dtype).reshape(gate.shape) if need_dg else gate.new_empty((0,))
    dsh_out = dsh_f32.to(scale.dtype).reshape(scale.shape) if need_mod else scale.new_empty((0,))
    dsc_out = dsc_f32.to(scale.dtype).reshape(scale.shape) if need_mod else scale.new_empty((0,))
    return dx, dres, dg_out, dsh_out, dsc_out


@_op_anima_res_adaln_bwd.register_fake
def _op_anima_res_adaln_bwd_fake(
    x_next: torch.Tensor, res: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor,
    mean: torch.Tensor, rstd: torch.Tensor, sample_ids: Optional[torch.Tensor],
    dx_next: torch.Tensor, dy: torch.Tensor, need_dg: bool, need_mod: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x_next),
        torch.empty_like(res),
        torch.empty_like(gate) if need_dg else gate.new_empty((0,)),
        torch.empty_like(scale) if need_mod else scale.new_empty((0,)),
        torch.empty_like(scale) if need_mod else scale.new_empty((0,)),
    )


def _anima_res_adaln_setup(ctx, inputs, output):
    _x, res, gate, _shift, scale, sample_ids, _eps = inputs
    x_out, _y_out, mean, rstd = output
    ctx.save_for_backward(x_out, res, gate, scale, mean, rstd, sample_ids)


def _anima_res_adaln_bwd(ctx, grad_x_out, grad_y_out, _gm, _gr):
    x_out, res, gate, scale, mean, rstd, sample_ids = ctx.saved_tensors
    dxn = grad_x_out if grad_x_out is not None else torch.zeros_like(x_out)
    dy = grad_y_out if grad_y_out is not None else torch.zeros(x_out.shape, device=x_out.device, dtype=scale.dtype)
    need_dg = bool(ctx.needs_input_grad[2])
    need_mod = bool(ctx.needs_input_grad[3] or ctx.needs_input_grad[4])
    dx, dres, dg, dsh, dsc = _op_anima_res_adaln_bwd(
        x_out, res, gate, scale, mean, rstd, sample_ids, dxn, dy, need_dg, need_mod
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dres if ctx.needs_input_grad[1] else None,
        dg if ctx.needs_input_grad[2] else None,
        dsh if ctx.needs_input_grad[3] else None,
        dsc if ctx.needs_input_grad[4] else None,
        None,
        None,
    )


_op_anima_res_adaln_fwd.register_autograd(_anima_res_adaln_bwd, setup_context=_anima_res_adaln_setup)


def universal_anima_res_adaln(
    x: torch.Tensor,
    res: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    sample_ids: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``x_next = x + gate * res`` -> ``y = (1 + scale) * LN(x_next) + shift``."""
    can_triton = (
        x.is_cuda
        and universal_fusions_enabled(x.device)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and shift.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] <= 8192
        and (
            (sample_ids is not None and x.ndim == 2)
            or (
                sample_ids is None
                and x.ndim == 3
                and gate.ndim == 3
                and gate.shape[0] == x.shape[0]
                and gate.shape[1] == 1
                and shift.shape == gate.shape
                and scale.shape == gate.shape
            )
        )
    )
    if can_triton:
        x_out, y_out, _, _ = _op_anima_res_adaln_fwd(x, res, gate, shift, scale, sample_ids, float(eps))
        return x_out, y_out
    # Exact PyTorch fallback
    D = x.shape[-1]
    if sample_ids is not None:
        sid_l = sample_ids.long()
        g = gate.reshape(-1, D).index_select(0, sid_l)
        sh = shift.reshape(-1, D).index_select(0, sid_l)
        sc = scale.reshape(-1, D).index_select(0, sid_l)
    else:
        g, sh, sc = gate, shift, scale
    x_next = torch.addcmul(x, g.to(x.dtype), res.to(x.dtype))
    normed = F.layer_norm(x_next.float(), (D,), None, None, float(eps))
    y = (normed * (1.0 + sc.float()) + sh.float()).to(shift.dtype)
    return x_next, y


# --- 3f. Anima Universal SM 7.5+ QK-RMSNorm + 3D Split-Half VideoRoPE ---

def _normalize_anima_cos_sin(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool, int]:
    half = q.shape[-1] // 2
    c = cos.contiguous()
    s = sin.contiguous()
    if q.ndim == 4 and c.ndim == 2:
        S = q.shape[1]
        return c.reshape(S, half), s.reshape(S, half), True, S
    if q.ndim == 4 and c.ndim == 3 and c.shape[0] == 1:
        S = q.shape[1]
        return c.reshape(S, half), s.reshape(S, half), True, S
    M = q.shape[0] * q.shape[1] if q.ndim == 4 else q.shape[0]
    return c.reshape(M, half), s.reshape(M, half), False, 0


@torch.library.custom_op("universal_fusions::anima_qk_rmsnorm_rope3d_fwd", mutates_args=())
def _op_anima_qk_rmsnorm_rope3d_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    q3 = q_c.reshape(-1, q_c.shape[-2], q_c.shape[-1])
    k3 = k_c.reshape(-1, k_c.shape[-2], k_c.shape[-1])
    c2, s2, has_mod, cos_seq_len = _normalize_anima_cos_sin(q_c, cos, sin)
    qw_c = qw if qw.is_contiguous() else qw.contiguous()
    kw_c = kw if kw.is_contiguous() else kw.contiguous()

    M, H, D = q3.shape
    half = D // 2
    qo3 = torch.empty_like(q3)
    ko3 = torch.empty_like(k3)
    rq = torch.empty((M, H), device=q3.device, dtype=torch.float32)
    rk = torch.empty((M, H), device=k3.device, dtype=torch.float32)
    if M > 0:
        with torch.cuda.device(q3.device):
            _uf_anima_qk_rmsnorm_rope3d_fwd_kernel[(M, H)](
                q3, k3, c2, s2, qw_c, kw_c,
                qo3, ko3, rq, rk,
                q3.stride(0), q3.stride(1), k3.stride(0), k3.stride(1),
                c2.stride(0), s2.stride(0),
                qo3.stride(0), qo3.stride(1), ko3.stride(0), ko3.stride(1),
                cos_seq_len, float(eps),
                HAS_COS_MOD=has_mod, HEADS=H, HALF=half, num_warps=2, num_stages=2,
            )
    return qo3.reshape(q.shape), ko3.reshape(k.shape), rq, rk


@_op_anima_qk_rmsnorm_rope3d_fwd.register_fake
def _op_anima_qk_rmsnorm_rope3d_fwd_fake(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = q.numel() // (q.shape[-2] * q.shape[-1])
    H = q.shape[-2]
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        q.new_empty((M, H), dtype=torch.float32),
        k.new_empty((M, H), dtype=torch.float32),
    )


@torch.library.custom_op("universal_fusions::anima_qk_rmsnorm_rope3d_bwd", mutates_args=())
def _op_anima_qk_rmsnorm_rope3d_bwd(
    dqo: torch.Tensor, dko: torch.Tensor,
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, rq: torch.Tensor, rk: torch.Tensor,
    need_dqw: bool, need_dkw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    dqo_c = dqo if dqo.is_contiguous() else dqo.contiguous()
    dko_c = dko if dko.is_contiguous() else dko.contiguous()
    q3 = q_c.reshape(-1, q_c.shape[-2], q_c.shape[-1])
    k3 = k_c.reshape(-1, k_c.shape[-2], k_c.shape[-1])
    dqo3 = dqo_c.reshape(-1, dqo_c.shape[-2], dqo_c.shape[-1])
    dko3 = dko_c.reshape(-1, dko_c.shape[-2], dko_c.shape[-1])
    c2, s2, has_mod, cos_seq_len = _normalize_anima_cos_sin(q_c, cos, sin)
    qw_c = qw if qw.is_contiguous() else qw.contiguous()
    kw_c = kw if kw.is_contiguous() else kw.contiguous()

    M, H, D = q3.shape
    half = D // 2
    dq3 = torch.empty_like(q3)
    dk3 = torch.empty_like(k3)
    dqw_f32 = torch.zeros((D,), device=q3.device, dtype=torch.float32) if need_dqw else q3.new_empty((1,), dtype=torch.float32)
    dkw_f32 = torch.zeros((D,), device=k3.device, dtype=torch.float32) if need_dkw else k3.new_empty((1,), dtype=torch.float32)

    if M > 0:
        dev_idx = _device_index(q3.device)
        if need_dqw or need_dkw:
            target_m = max(1, (_sm_count(dev_idx) * 2 + H - 1) // H)
            n_m_ctas = min(M, target_m)
            rows_per_cta = (M + n_m_ctas - 1) // n_m_ctas
        else:
            n_m_ctas = M
            rows_per_cta = 1
        with torch.cuda.device(q3.device):
            _uf_anima_qk_rmsnorm_rope3d_bwd_kernel[(n_m_ctas, H)](
                dqo3, dko3, q3, k3, c2, s2, qw_c, kw_c, rq, rk,
                dq3, dk3, dqw_f32, dkw_f32,
                M, cos_seq_len, rows_per_cta,
                q3.stride(0), q3.stride(1), k3.stride(0), k3.stride(1),
                c2.stride(0), s2.stride(0),
                dqo3.stride(0), dqo3.stride(1), dko3.stride(0), dko3.stride(1),
                dq3.stride(0), dq3.stride(1), dk3.stride(0), dk3.stride(1),
                HAS_COS_MOD=has_mod, NEED_DQW=need_dqw, NEED_DKW=need_dkw,
                HEADS=H, HALF=half, num_warps=2, num_stages=2,
            )
    return (
        dq3.reshape(q.shape),
        dk3.reshape(k.shape),
        dqw_f32.to(qw.dtype) if need_dqw else qw.new_empty((0,)),
        dkw_f32.to(kw.dtype) if need_dkw else kw.new_empty((0,)),
    )


@_op_anima_qk_rmsnorm_rope3d_bwd.register_fake
def _op_anima_qk_rmsnorm_rope3d_bwd_fake(
    dqo: torch.Tensor, dko: torch.Tensor,
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, rq: torch.Tensor, rk: torch.Tensor,
    need_dqw: bool, need_dkw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(qw) if need_dqw else qw.new_empty((0,)),
        torch.empty_like(kw) if need_dkw else kw.new_empty((0,)),
    )


def _anima_qk_rope_setup(ctx, inputs, output):
    q, k, cos, sin, qw, kw, _eps = inputs
    _, _, rq, rk = output
    ctx.save_for_backward(q, k, cos, sin, qw, kw, rq, rk)


def _anima_qk_rope_bwd(ctx, dqo, dko, _grq, _grk):
    q, k, cos, sin, qw, kw, rq, rk = ctx.saved_tensors
    if dqo is None:
        dqo = torch.zeros_like(q)
    if dko is None:
        dko = torch.zeros_like(k)
    need_dqw = bool(ctx.needs_input_grad[4])
    need_dkw = bool(ctx.needs_input_grad[5])
    dq, dk, dqw, dkw = _op_anima_qk_rmsnorm_rope3d_bwd(
        dqo, dko, q, k, cos, sin, qw, kw, rq, rk, need_dqw, need_dkw
    )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        None, None,
        dqw if need_dqw else None,
        dkw if need_dkw else None,
        None,
    )


_op_anima_qk_rmsnorm_rope3d_fwd.register_autograd(_anima_qk_rope_bwd, setup_context=_anima_qk_rope_setup)


def universal_anima_qk_rmsnorm_rope3d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    is_pow2_hd = D >= 16 and D <= 256 and (D & (D - 1)) == 0
    if (
        q.is_cuda
        and is_pow2_hd
        and q.dtype in (torch.bfloat16, torch.float16)
        and universal_fusions_enabled(q.device)
    ):
        qo, ko, _, _ = _op_anima_qk_rmsnorm_rope3d_fwd(q, k, cos, sin, q_weight, k_weight, float(eps))
        return qo, ko
    from trainer.modeling.anima import _apply_split_half_rope

    qn = F.rms_norm(q.float(), (D,), q_weight.float(), eps).to(q.dtype)
    kn = F.rms_norm(k.float(), (D,), k_weight.float(), eps).to(k.dtype)
    return _apply_split_half_rope(qn, cos, sin), _apply_split_half_rope(kn, cos, sin)


# --- 3g. Stock-cuBLAS In-Place LoRA Accumulation (Dense BF16/FP16 & Frozen SDNQ uint8/int8) ---

@torch.library.custom_op("universal_fusions::lora_linear_fwd", mutates_args=())
def _op_lora_linear_fwd(
    x_2d: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_zp: Optional[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, _K = x_2d.shape
    N = w_data.shape[0]
    w = _launch_sdnq_dequant(w_data, w_scale, w_zp, x_2d.dtype) if w_scale is not None else w_data
    a_c = lora_a.to(x_2d.dtype) if lora_a.dtype != x_2d.dtype else lora_a
    b_c = lora_b.to(x_2d.dtype) if lora_b.dtype != x_2d.dtype else lora_b
    h = ORIG_F_LINEAR(x_2d, a_c)
    out = _base_linear_2d(x_2d, w)
    if M > 0 and N > 0 and scaling != 0.0:
        out.addmm_(h, b_c.t(), beta=1.0, alpha=float(scaling))
    return out, h


@_op_lora_linear_fwd.register_fake
def _op_lora_linear_fwd_fake(
    x_2d: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_zp: Optional[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        x_2d.new_empty((x_2d.shape[0], w_data.shape[0])),
        x_2d.new_empty((x_2d.shape[0], lora_a.shape[0])),
    )


@torch.library.custom_op("universal_fusions::lora_dx", mutates_args=())
def _op_lora_dx(
    dy_2d: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_zp: Optional[torch.Tensor],
    g_h: torch.Tensor,
    lora_a: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    M = dy_2d.shape[0]
    w = _launch_sdnq_dequant(w_data, w_scale, w_zp, dy_2d.dtype) if w_scale is not None else w_data
    N = w.shape[1]
    a_c = lora_a.to(dy_2d.dtype) if lora_a.dtype != dy_2d.dtype else lora_a
    dx = _base_mm_nn(dy_2d, w)
    if M > 0 and N > 0 and scaling != 0.0:
        dx.addmm_(g_h, a_c, beta=1.0, alpha=float(scaling))
    return dx


@_op_lora_dx.register_fake
def _op_lora_dx_fake(
    dy_2d: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_zp: Optional[torch.Tensor],
    g_h: torch.Tensor,
    lora_a: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    k_in = w_data.numel() // w_data.shape[0]
    return dy_2d.new_empty((dy_2d.shape[0], k_in))


def _lora_linear_setup(ctx, inputs, output):
    x_2d, w_data, w_scale, w_zp, lora_a, lora_b, scaling = inputs
    _, h = output
    ctx.save_for_backward(x_2d, h, w_data, w_scale, w_zp, lora_a, lora_b)
    ctx.scaling = float(scaling)


def _lora_linear_bwd(ctx, grad_out: torch.Tensor, _grad_h: Optional[torch.Tensor]):
    x_2d, h, w_data, w_scale, w_zp, lora_a, lora_b = ctx.saved_tensors
    s = ctx.scaling
    go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
    if go.dtype == torch.float16:
        # FP32 LoRA backward prevents FP16 subnormal underflow on T4 / RTX 2080.
        go_f = go.float()
        g_h_f = ORIG_TORCH_MM(go_f, lora_b.float())
        grad_b = (s * ORIG_TORCH_MM(go_f.t(), h.float())).to(lora_b.dtype) if ctx.needs_input_grad[5] else None
        grad_a = (s * ORIG_TORCH_MM(g_h_f.t(), x_2d.float())).to(lora_a.dtype) if ctx.needs_input_grad[4] else None
        g_h = g_h_f.to(go.dtype)
    else:
        b_c = lora_b.to(go.dtype) if lora_b.dtype != go.dtype else lora_b
        g_h = ORIG_TORCH_MM(go, b_c)
        grad_b = (s * ORIG_TORCH_MM(go.t(), h)).to(lora_b.dtype) if ctx.needs_input_grad[5] else None
        grad_a = (s * ORIG_TORCH_MM(g_h.t(), x_2d)).to(lora_a.dtype) if ctx.needs_input_grad[4] else None
    grad_x = _op_lora_dx(go, w_data, w_scale, w_zp, g_h, lora_a, s) if ctx.needs_input_grad[0] else None
    grad_w = _base_mm_tn(go.t(), x_2d) if (ctx.needs_input_grad[1] and w_scale is None) else None
    return grad_x, grad_w, None, None, grad_a, grad_b, None


_op_lora_linear_fwd.register_autograd(_lora_linear_bwd, setup_context=_lora_linear_setup)


def universal_lora_linear(
    x: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_zp: Optional[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """In-place cuBLAS ``addmm_`` LoRA linear (Dense BF16/FP16 or Frozen SDNQ uint8/int8)."""
    in_shape = x.shape
    x_2d = x.reshape(-1, in_shape[-1])
    out_2d, _ = _op_lora_linear_fwd(x_2d, w_data, w_scale, w_zp, lora_a, lora_b, float(scaling))
    return out_2d.reshape(*in_shape[:-1], w_data.shape[0])


# --- 3h. Stock-cuBLAS Fused In-Place QKV (LoRA & Full-FT, Dense & Frozen SDNQ) ---

@torch.library.custom_op("universal_fusions::qkv_dx", mutates_args=())
def _op_qkv_dx(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    wq_d: torch.Tensor, wq_s: Optional[torch.Tensor], wq_z: Optional[torch.Tensor],
    wk_d: torch.Tensor, wk_s: Optional[torch.Tensor], wk_z: Optional[torch.Tensor],
    wv_d: torch.Tensor, wv_s: Optional[torch.Tensor], wv_z: Optional[torch.Tensor],
    gh_scaled: Optional[torch.Tensor], a_qkv: Optional[torch.Tensor],
) -> torch.Tensor:
    M = dq.shape[0]
    stock_base = _use_stock_cublas_base_mm(dq.device, dq.dtype) if dq.is_cuda else True

    wq = _launch_sdnq_dequant(wq_d, wq_s, wq_z, dq.dtype) if wq_s is not None else wq_d
    dx = _base_mm_nn(dq, wq)
    del wq

    wk = _launch_sdnq_dequant(wk_d, wk_s, wk_z, dq.dtype) if wk_s is not None else wk_d
    if M > 0 and stock_base:
        dx.addmm_(dk, wk, beta=1.0, alpha=1.0)
    else:
        dx = dx + _base_mm_nn(dk, wk)
    del wk

    wv = _launch_sdnq_dequant(wv_d, wv_s, wv_z, dq.dtype) if wv_s is not None else wv_d
    if M > 0 and stock_base:
        dx.addmm_(dv, wv, beta=1.0, alpha=1.0)
    else:
        dx = dx + _base_mm_nn(dv, wv)
    del wv

    if gh_scaled is not None and a_qkv is not None and M > 0:
        dx.addmm_(gh_scaled, a_qkv, beta=1.0, alpha=1.0)
    return dx


@_op_qkv_dx.register_fake
def _op_qkv_dx_fake(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    wq_d: torch.Tensor, wq_s: Optional[torch.Tensor], wq_z: Optional[torch.Tensor],
    wk_d: torch.Tensor, wk_s: Optional[torch.Tensor], wk_z: Optional[torch.Tensor],
    wv_d: torch.Tensor, wv_s: Optional[torch.Tensor], wv_z: Optional[torch.Tensor],
    gh_scaled: Optional[torch.Tensor], a_qkv: Optional[torch.Tensor],
) -> torch.Tensor:
    k_in = wq_d.numel() // wq_d.shape[0]
    return dq.new_empty((dq.shape[0], k_in))


@torch.library.custom_op("universal_fusions::lora_qkv_fwd", mutates_args=())
def _op_lora_qkv_fwd(
    x_2d: torch.Tensor,
    wq_d: torch.Tensor, wq_s: Optional[torch.Tensor], wq_z: Optional[torch.Tensor],
    wk_d: torch.Tensor, wk_s: Optional[torch.Tensor], wk_z: Optional[torch.Tensor],
    wv_d: torch.Tensor, wv_s: Optional[torch.Tensor], wv_z: Optional[torch.Tensor],
    aq: torch.Tensor, bq: torch.Tensor, sq: float,
    ak: torch.Tensor, bk: torch.Tensor, sk: float,
    av: torch.Tensor, bv: torch.Tensor, sv: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = x_2d.shape[0]
    r = int(aq.shape[0])
    a_qkv = torch.cat((aq, ak, av), dim=0)
    if a_qkv.dtype != x_2d.dtype:
        a_qkv = a_qkv.to(x_2d.dtype)
    h_qkv = ORIG_F_LINEAR(x_2d, a_qkv)
    hq, hk, hv = h_qkv.split(r, dim=-1)

    bq_c = bq.to(x_2d.dtype) if bq.dtype != x_2d.dtype else bq
    bk_c = bk.to(x_2d.dtype) if bk.dtype != x_2d.dtype else bk
    bv_c = bv.to(x_2d.dtype) if bv.dtype != x_2d.dtype else bv

    # Dequantize one weight at a time to keep peak VRAM minimal on Frozen SDNQ!
    wq = _launch_sdnq_dequant(wq_d, wq_s, wq_z, x_2d.dtype) if wq_s is not None else wq_d
    q = _base_linear_2d(x_2d, wq)
    del wq
    if M > 0 and sq != 0.0:
        q.addmm_(hq, bq_c.t(), beta=1.0, alpha=float(sq))

    wk = _launch_sdnq_dequant(wk_d, wk_s, wk_z, x_2d.dtype) if wk_s is not None else wk_d
    k = _base_linear_2d(x_2d, wk)
    del wk
    if M > 0 and sk != 0.0:
        k.addmm_(hk, bk_c.t(), beta=1.0, alpha=float(sk))

    wv = _launch_sdnq_dequant(wv_d, wv_s, wv_z, x_2d.dtype) if wv_s is not None else wv_d
    v = _base_linear_2d(x_2d, wv)
    del wv
    if M > 0 and sv != 0.0:
        v.addmm_(hv, bv_c.t(), beta=1.0, alpha=float(sv))

    return q, k, v, h_qkv


@_op_lora_qkv_fwd.register_fake
def _op_lora_qkv_fwd_fake(
    x_2d: torch.Tensor,
    wq_d: torch.Tensor, wq_s: Optional[torch.Tensor], wq_z: Optional[torch.Tensor],
    wk_d: torch.Tensor, wk_s: Optional[torch.Tensor], wk_z: Optional[torch.Tensor],
    wv_d: torch.Tensor, wv_s: Optional[torch.Tensor], wv_z: Optional[torch.Tensor],
    aq: torch.Tensor, bq: torch.Tensor, sq: float,
    ak: torch.Tensor, bk: torch.Tensor, sk: float,
    av: torch.Tensor, bv: torch.Tensor, sv: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = x_2d.shape[0]
    return (
        x_2d.new_empty((M, bq.shape[0])),
        x_2d.new_empty((M, bk.shape[0])),
        x_2d.new_empty((M, bv.shape[0])),
        x_2d.new_empty((M, aq.shape[0] + ak.shape[0] + av.shape[0])),
    )


def _lora_qkv_setup(ctx, inputs, output):
    x_2d, wq_d, wq_s, wq_z, wk_d, wk_s, wk_z, wv_d, wv_s, wv_z, aq, bq, sq, ak, bk, sk, av, bv, sv = inputs
    _, _, _, h_qkv = output
    ctx.save_for_backward(x_2d, h_qkv, wq_d, wq_s, wq_z, wk_d, wk_s, wk_z, wv_d, wv_s, wv_z, aq, bq, ak, bk, av, bv)
    ctx.scales = (float(sq), float(sk), float(sv))


def _lora_qkv_bwd(
    ctx,
    grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor,
    _grad_h: Optional[torch.Tensor],
):
    x_2d, h_qkv, wq_d, wq_s, wq_z, wk_d, wk_s, wk_z, wv_d, wv_s, wv_z, aq, bq, ak, bk, av, bv = ctx.saved_tensors
    sq, sk, sv = ctx.scales
    dq = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
    dk = grad_k if grad_k.is_contiguous() else grad_k.contiguous()
    dv = grad_v if grad_v.is_contiguous() else grad_v.contiguous()
    r = aq.shape[0]
    hq, hk, hv = h_qkv.split((r, r, r), dim=-1)
    need_da = ctx.needs_input_grad[10] or ctx.needs_input_grad[13] or ctx.needs_input_grad[16]

    if dq.dtype == torch.float16:
        dq_f, dk_f, dv_f = dq.float(), dk.float(), dv.float()
        gh_q_f = ORIG_TORCH_MM(dq_f, bq.float())
        gh_k_f = ORIG_TORCH_MM(dk_f, bk.float())
        gh_v_f = ORIG_TORCH_MM(dv_f, bv.float())
        dbq = (sq * ORIG_TORCH_MM(dq_f.t(), hq.float())).to(bq.dtype) if ctx.needs_input_grad[11] else None
        dbk = (sk * ORIG_TORCH_MM(dk_f.t(), hk.float())).to(bk.dtype) if ctx.needs_input_grad[14] else None
        dbv = (sv * ORIG_TORCH_MM(dv_f.t(), hv.float())).to(bv.dtype) if ctx.needs_input_grad[17] else None
        gh_scaled_f = (
            torch.cat((gh_q_f * sq, gh_k_f * sk, gh_v_f * sv), dim=-1)
            if (need_da or ctx.needs_input_grad[0])
            else None
        )
        if need_da and gh_scaled_f is not None:
            da_qkv = ORIG_TORCH_MM(gh_scaled_f.t(), x_2d.float())
            daq_r, dak_r, dav_r = da_qkv.split((r, r, r), dim=0)
            daq = daq_r.to(aq.dtype) if ctx.needs_input_grad[10] else None
            dak = dak_r.to(ak.dtype) if ctx.needs_input_grad[13] else None
            dav = dav_r.to(av.dtype) if ctx.needs_input_grad[16] else None
        else:
            daq = dak = dav = None
        gh_scaled = gh_scaled_f.to(dq.dtype) if gh_scaled_f is not None else None
    else:
        bq_c = bq.to(dq.dtype) if bq.dtype != dq.dtype else bq
        bk_c = bk.to(dk.dtype) if bk.dtype != dk.dtype else bk
        bv_c = bv.to(dv.dtype) if bv.dtype != dv.dtype else bv
        gh_q = ORIG_TORCH_MM(dq, bq_c)
        gh_k = ORIG_TORCH_MM(dk, bk_c)
        gh_v = ORIG_TORCH_MM(dv, bv_c)
        dbq = (sq * ORIG_TORCH_MM(dq.t(), hq)).to(bq.dtype) if ctx.needs_input_grad[11] else None
        dbk = (sk * ORIG_TORCH_MM(dk.t(), hk)).to(bk.dtype) if ctx.needs_input_grad[14] else None
        dbv = (sv * ORIG_TORCH_MM(dv.t(), hv)).to(bv.dtype) if ctx.needs_input_grad[17] else None
        gh_scaled = (
            torch.cat((gh_q * sq, gh_k * sk, gh_v * sv), dim=-1)
            if (need_da or ctx.needs_input_grad[0])
            else None
        )
        if need_da and gh_scaled is not None:
            da_qkv = ORIG_TORCH_MM(gh_scaled.t(), x_2d)
            daq_r, dak_r, dav_r = da_qkv.split((r, r, r), dim=0)
            daq = daq_r.to(aq.dtype) if ctx.needs_input_grad[10] else None
            dak = dak_r.to(ak.dtype) if ctx.needs_input_grad[13] else None
            dav = dav_r.to(av.dtype) if ctx.needs_input_grad[16] else None
        else:
            daq = dak = dav = None

    grad_x = None
    if ctx.needs_input_grad[0] and gh_scaled is not None:
        a_qkv = torch.cat((aq, ak, av), dim=0)
        if a_qkv.dtype != dq.dtype:
            a_qkv = a_qkv.to(dq.dtype)
        grad_x = _op_qkv_dx(
            dq, dk, dv,
            wq_d, wq_s, wq_z, wk_d, wk_s, wk_z, wv_d, wv_s, wv_z,
            gh_scaled, a_qkv,
        )
    return (
        grad_x,
        None, None, None, None, None, None, None, None, None,
        daq, dbq, None, dak, dbk, None, dav, dbv, None,
    )


_op_lora_qkv_fwd.register_autograd(_lora_qkv_bwd, setup_context=_lora_qkv_setup)


def _is_quantized_weight(w: Any) -> bool:
    """Dynamo-safe quantized tensor check (never misclassifies FakeTensor / ProxyTensor)."""
    if hasattr(w, "sdnq_dequantizer"):
        return True
    if not isinstance(w, torch.Tensor):
        return False
    mod = type(w).__module__
    if mod.startswith(("torch._", "torch.fx")):
        return False
    return is_quantized_tensor(w)


def _extract_simple_sdnq_tensor(w: torch.Tensor):
    """Extract plain ``(w_q, scale, zp_or_None)`` from a simple 8-bit training ``SDNQTensor``."""
    deq = getattr(w, "sdnq_dequantizer", None)
    if deq is None:
        return None
    if (
        deq.is_packed
        or deq.use_codebook
        or deq.use_hadamard
        or deq.use_quantized_matmul
        or (deq.scale_dtype is not None and deq.scale_dtype != "none")
        or (deq.zero_point_dtype is not None and deq.zero_point_dtype != "none")
        or getattr(w, "svd_up", None) is not None
        or getattr(w, "svd_down", None) is not None
    ):
        return None
    wq = getattr(w, "weight", None)
    sc = getattr(w, "scale", None)
    zp = getattr(w, "zero_point", None)
    if wq is None or sc is None or wq.dtype not in (torch.uint8, torch.int8):
        return None
    if deq.is_unsigned and zp is None:
        return None
    out_dim = int(wq.shape[0])
    in_dim = int(wq.numel() // out_dim)
    g_count = int(sc.numel() // out_dim)
    if g_count <= 0 or (in_dim % g_count) != 0:
        return None
    return wq, sc, (zp if deq.is_unsigned else None)


class _FusedDenseFullFTQKVFn(torch.autograd.Function):
    """Stock-cuBLAS Dense BF16/FP16 Full-FT QKV with in-place addmm_ dX."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor):
        save_x = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3])
        save_w = bool(ctx.needs_input_grad[0])
        q = _base_linear_2d(x_2d, wq)
        k = _base_linear_2d(x_2d, wk)
        v = _base_linear_2d(x_2d, wv)
        ctx.save_for_backward(
            x_2d if save_x else None,
            wq if save_w else None,
            wk if save_w else None,
            wv if save_w else None,
        )
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        x_2d, wq, wk, wv = ctx.saved_tensors
        dq = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
        dk = grad_k if grad_k.is_contiguous() else grad_k.contiguous()
        dv = grad_v if grad_v.is_contiguous() else grad_v.contiguous()
        grad_x = (
            _op_qkv_dx(dq, dk, dv, wq, None, None, wk, None, None, wv, None, None, None, None)
            if (ctx.needs_input_grad[0] and wq is not None)
            else None
        )
        dwq = _base_mm_tn(dq.t(), x_2d) if (ctx.needs_input_grad[1] and x_2d is not None) else None
        dwk = _base_mm_tn(dk.t(), x_2d) if (ctx.needs_input_grad[2] and x_2d is not None) else None
        dwv = _base_mm_tn(dv.t(), x_2d) if (ctx.needs_input_grad[3] and x_2d is not None) else None
        return grad_x, dwq, dwk, dwv


class _FusedSDNQFullFTQKVFn(torch.autograd.Function):
    """Stock-cuBLAS SDNQTensor Storage Full-FT QKV with fast 1-pass dequant & in-place addmm_ dX."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor):
        save_x = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3])
        save_w = bool(ctx.needs_input_grad[0])
        wq_d = wq.dequantize()
        q = _base_linear_2d(x_2d, wq_d)
        if not save_w:
            del wq_d
            wq_d = None
        wk_d = wk.dequantize()
        k = _base_linear_2d(x_2d, wk_d)
        if not save_w:
            del wk_d
            wk_d = None
        wv_d = wv.dequantize()
        v = _base_linear_2d(x_2d, wv_d)
        if not save_w:
            del wv_d
            wv_d = None
        ctx.save_for_backward(
            x_2d if save_x else None,
            wq_d if save_w else None,
            wk_d if save_w else None,
            wv_d if save_w else None,
        )
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        x_2d, wq_d, wk_d, wv_d = ctx.saved_tensors
        dq = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
        dk = grad_k if grad_k.is_contiguous() else grad_k.contiguous()
        dv = grad_v if grad_v.is_contiguous() else grad_v.contiguous()
        grad_x = (
            _op_qkv_dx(dq, dk, dv, wq_d, None, None, wk_d, None, None, wv_d, None, None, None, None)
            if (ctx.needs_input_grad[0] and wq_d is not None)
            else None
        )
        dwq = _base_mm_tn(dq.t(), x_2d) if (ctx.needs_input_grad[1] and x_2d is not None) else None
        dwk = _base_mm_tn(dk.t(), x_2d) if (ctx.needs_input_grad[2] and x_2d is not None) else None
        dwv = _base_mm_tn(dv.t(), x_2d) if (ctx.needs_input_grad[3] and x_2d is not None) else None
        return grad_x, dwq, dwk, dwv


# ============================================================================
# 4. Module Inspection Helpers & Hook / FrozenINT8 Guards
# ============================================================================

def _has_module_hooks(mod: nn.Module) -> bool:
    """Return True if any forward/backward PyTorch hook (e.g. Riemannion LOI) is attached."""
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
    )


def _uses_frozen_int8_matmul(mod: nn.Module) -> bool:
    base = getattr(mod, "base_layer", mod)
    return bool(getattr(base, "_trainer_sdnq_matmul", False))


def _extract_frozen_sdnq_base(base: nn.Module, *, require_cuda: bool = True):
    """Extract ``(w_q, scale, zp_or_None, result_dtype, out_dim, in_dim)`` from a frozen 8-bit SDNQLinear."""
    deq = getattr(base, "sdnq_dequantizer", None)
    if deq is None or getattr(base, "bias", None) is not None:
        return None
    if (
        deq.is_packed
        or deq.use_codebook
        or deq.use_hadamard
        or deq.use_quantized_matmul
        or (deq.scale_dtype is not None and deq.scale_dtype != "none")
        or (deq.zero_point_dtype is not None and deq.zero_point_dtype != "none")
        or getattr(base, "scale_2", None) is not None
        or getattr(base, "scale_zero_point", None) is not None
        or getattr(base, "zero_point_scale", None) is not None
        or getattr(base, "zero_point_2", None) is not None
        or getattr(base, "svd_up", None) is not None
        or getattr(base, "svd_down", None) is not None
    ):
        return None
    w = getattr(base, "weight", None)
    sc = getattr(base, "scale", None)
    if w is None or sc is None or w.dtype not in (torch.uint8, torch.int8):
        return None
    if w.ndim < 2 or w.shape[0] <= 0 or sc.ndim < 2 or sc.shape[0] != w.shape[0]:
        return None
    if require_cuda and (not w.is_cuda or not sc.is_cuda):
        return None
    zp = getattr(base, "zero_point", None)
    if deq.is_unsigned:
        if zp is None or zp.shape != sc.shape:
            return None
        if require_cuda and not zp.is_cuda:
            return None
    elif zp is not None:
        return None
    out_dim = int(w.shape[0])
    in_dim = int(w.numel() // out_dim)
    if in_dim <= 0 or (sc.numel() % out_dim) != 0:
        return None
    g_count = int(sc.numel() // out_dim)
    if g_count <= 0 or (in_dim % g_count) != 0:
        return None
    if deq.result_shape is not None and (
        len(deq.result_shape) != 2
        or int(deq.result_shape[0]) != out_dim
        or int(deq.result_shape[1]) != in_dim
    ):
        return None
    return w, sc, zp, deq.result_dtype, out_dim, in_dim


def _extract_peft_lora_any(mod: nn.Module, *, require_cuda: bool = True):
    """Extract ``(w_data, w_scale_or_None, w_zp_or_None, lora_A_w, lora_B_w, scaling, base_dtype, out_dim)``
    for a PEFT LoRA Linear wrapping EITHER a dense BF16/FP16 ``nn.Linear`` OR a frozen 8-bit ``SDNQLinear``.
    Supports arbitrary LoRA ranks (no rank cap!).
    """
    if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
        return None
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    name = active[0]
    if getattr(mod, "use_dora", {}).get(name, False):
        return None
    if getattr(mod, "lora_variant", {}):
        return None
    drop = mod.lora_dropout[name] if hasattr(mod, "lora_dropout") and name in mod.lora_dropout else None
    if drop is not None and not isinstance(drop, nn.Identity) and getattr(drop, "p", 0.0) > 0.0:
        return None
    la = mod.lora_A[name]
    lb = mod.lora_B[name]
    if type(la) is not nn.Linear or type(lb) is not nn.Linear:
        return None
    if la.bias is not None or lb.bias is not None:
        return None
    if _has_module_hooks(mod.base_layer) or _has_module_hooks(la) or _has_module_hooks(lb):
        return None
    scaling = float(mod.scaling[name])

    base = mod.base_layer
    if _uses_frozen_int8_matmul(base):
        return None
    if type(base) is nn.Linear:
        if base.bias is not None:
            return None
        w = base.weight
        if (require_cuda and not w.is_cuda) or w.dtype not in (torch.bfloat16, torch.float16) or _is_quantized_weight(w):
            return None
        return w, None, None, la.weight, lb.weight, scaling, w.dtype, int(w.shape[0])

    sdnq_spec = _extract_frozen_sdnq_base(base, require_cuda=require_cuda)
    if sdnq_spec is not None:
        w_q, sc, zp, res_dt, out_dim, _in_dim = sdnq_spec
        if res_dt not in (torch.bfloat16, torch.float16):
            return None
        return w_q, sc, zp, la.weight, lb.weight, scaling, res_dt, out_dim
    return None


def _is_ft_qkv_linear(mod: nn.Module, *, require_cuda: bool = True) -> bool:
    """Return True if ``mod`` is a plain dense 16-bit Linear OR storage-only training SDNQLinear."""
    if _uses_frozen_int8_matmul(mod):
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    if type(mod) is nn.Linear:
        w = mod.weight
        return (not require_cuda or w.is_cuda) and w.dtype in (torch.bfloat16, torch.float16) and not _is_quantized_weight(w)
    # Storage-only SDNQ training linear (`quant.mode="training"`, `use_quantized_matmul=False`)
    w = getattr(mod, "weight", None)
    if w is not None and _is_quantized_weight(w) and hasattr(w, "sdnq_dequantizer"):
        deq = w.sdnq_dequantizer
        if deq.use_quantized_matmul or deq.use_hadamard or deq.use_codebook:
            return False
        if deq.result_dtype not in (torch.bfloat16, torch.float16):
            return False
        if require_cuda and not w.is_cuda:
            return False
        return True
    return False


# ============================================================================
# 5. Patch Tracking, SDNQDequantizer Fast Path, and Model-Level Fusions
# ============================================================================

_PATCHED_ATTRS: list[tuple[Any, str, Any]] = []
_ADDED_ATTRS: list[tuple[Any, str]] = []
_ORIG_MOSS_BLOCK_FORWARD: Optional[Any] = None
_ORIG_MOSS_IMAGE_FORWARD: Optional[Any] = None
_ORIG_ANIMA_BLOCK_FORWARD: Optional[Any] = None
_ORIG_SDNQ_DEQUANT_CALL: Optional[Any] = None
_MOSS_HELPERS: dict[str, Any] = {}
_ANIMA_HELPERS: dict[str, Any] = {}


def _record_patch(obj: Any, attr: str, new_val: Any) -> None:
    if attr in obj.__dict__:
        _PATCHED_ATTRS.append((obj, attr, obj.__dict__[attr]))
    else:
        _ADDED_ATTRS.append((obj, attr))
    setattr(obj, attr, new_val)


def _mark_obj(obj: Any, attr: str, val: Any) -> None:
    if attr not in obj.__dict__:
        _ADDED_ATTRS.append((obj, attr))
    setattr(obj, attr, val)


def _fast_sdnq_dequant_call(
    self,
    weight=None,
    scale=None,
    scale_2=None,
    scale_zero_point=None,
    zero_point=None,
    zero_point_scale=None,
    zero_point_2=None,
    svd_up=None,
    svd_down=None,
    hadamard=None,
    skip_quantized_matmul=False,
    non_hadamard=False,
    non_svd=False,
    skip_compile=False,
    dtype=None,
):
    target_dtype = self.result_dtype if dtype is None else dtype
    if (
        _SDNQ_DEQUANT_PATCHED
        and weight is not None
        and scale is not None
        and scale_2 is None
        and scale_zero_point is None
        and zero_point_scale is None
        and zero_point_2 is None
        and weight.is_cuda
        and scale.is_cuda
        and weight.dtype in (torch.uint8, torch.int8)
        and target_dtype in (torch.bfloat16, torch.float16)
        and not self.is_packed
        and not self.use_codebook
        and not self.use_hadamard
        and svd_up is None
        and svd_down is None
        and hadamard is None
        and (self.scale_dtype is None or self.scale_dtype == "none")
        and (self.zero_point_dtype is None or self.zero_point_dtype == "none")
        and not (skip_quantized_matmul and not (self.re_quantize_for_matmul or self.is_packed))
        and weight.ndim >= 2
        and weight.shape[0] > 0
        and scale.ndim >= 2
        and scale.shape[0] == weight.shape[0]
        and (
            (self.is_unsigned and zero_point is not None and zero_point.is_cuda and zero_point.shape == scale.shape)
            or (not self.is_unsigned and zero_point is None)
        )
    ):
        N = weight.shape[0]
        K = weight.numel() // N
        G = scale.numel() // N
        if (
            K > 0
            and G > 0
            and (scale.numel() % N) == 0
            and (K % G) == 0
            and (
                self.result_shape is None
                or (len(self.result_shape) == 2 and self.result_shape[0] == N and self.result_shape[1] == K)
            )
        ):
            zp_arg = zero_point if self.is_unsigned else None
            return _op_sdnq_dequant(weight, scale, zp_arg, 0 if target_dtype == torch.bfloat16 else 1)
    return _ORIG_SDNQ_DEQUANT_CALL(
        self,
        weight=weight,
        scale=scale,
        scale_2=scale_2,
        scale_zero_point=scale_zero_point,
        zero_point=zero_point,
        zero_point_scale=zero_point_scale,
        zero_point_2=zero_point_2,
        svd_up=svd_up,
        svd_down=svd_down,
        hadamard=hadamard,
        skip_quantized_matmul=skip_quantized_matmul,
        non_hadamard=non_hadamard,
        non_svd=non_svd,
        skip_compile=skip_compile,
        dtype=dtype,
    )


def _install_sdnq_dequant_hook() -> bool:
    global _ORIG_SDNQ_DEQUANT_CALL, _SDNQ_DEQUANT_PATCHED
    if not _HAS_TRITON:
        return False
    try:
        from sdnq.dequantizer import SDNQDequantizer
    except Exception:
        return False
    if _ORIG_SDNQ_DEQUANT_CALL is None:
        if SDNQDequantizer.__call__.__module__ not in ("sdnq.dequantizer", __name__):
            return False
        _ORIG_SDNQ_DEQUANT_CALL = SDNQDequantizer.__call__
        SDNQDequantizer.__call__ = _fast_sdnq_dequant_call
    _SDNQ_DEQUANT_PATCHED = True
    return True


def _uf_lora_linear_forward(self, x: torch.Tensor, *args, **kwargs):
    """Single module-level patched forward for PEFT LoRA (Dense BF16/FP16 & Frozen SDNQ uint8/int8)."""
    if (
        not _UNIVERSAL_ACTIVE
        or args
        or kwargs
        or getattr(self, "disable_adapters", False)
        or getattr(self, "merged", False)
    ):
        return self._uf_orig_forward(x, *args, **kwargs)
    p = _extract_peft_lora_any(self, require_cuda=True)
    if p is None or not x.is_cuda or x.dtype != p[6]:
        return self._uf_orig_forward(x)
    w_d, w_s, w_z, la_w, lb_w, s, _dt, out_dim = p
    in_shape = x.shape
    x_2d = x.reshape(-1, in_shape[-1])
    out_2d, _ = _op_lora_linear_fwd(x_2d, w_d, w_s, w_z, la_w, lb_w, s)
    return out_2d.reshape(*in_shape[:-1], out_dim)


def _patch_lora_linear_module(mod: nn.Module) -> bool:
    if _extract_peft_lora_any(mod, require_cuda=False) is None:
        return False
    if hasattr(mod, "_uf_orig_forward"):
        return True
    # Yield if another plugin already instance-patched mod.forward!
    if "forward" in mod.__dict__:
        return False
    _mark_obj(mod, "_uf_orig_forward", mod.forward)
    _record_patch(mod, "forward", MethodType(_uf_lora_linear_forward, mod))
    return True


# --- MOSS-Image Patched Methods ---

def _ensure_moss_helpers() -> dict[str, Any]:
    if not _MOSS_HELPERS:
        from trainer.modeling.moss_image import _attend_rotated, _attention, _situ

        _MOSS_HELPERS["attention"] = _attention
        _MOSS_HELPERS["attend_rotated"] = _attend_rotated
        _MOSS_HELPERS["situ"] = _situ
        try:
            from torch.nn.attention.varlen import varlen_attn

            _MOSS_HELPERS["varlen_attn"] = varlen_attn
        except Exception:
            _MOSS_HELPERS["varlen_attn"] = None
        try:
            from flash_attn import flash_attn_varlen_func

            _MOSS_HELPERS["flash_attn_varlen"] = flash_attn_varlen_func
        except Exception:
            _MOSS_HELPERS["flash_attn_varlen"] = None
    return _MOSS_HELPERS


def _run_moss_varlen_attn(
    q_rot: torch.Tensor, k_rot: torch.Tensor, v_varlen: torch.Tensor,
    cu: torch.Tensor, longest: int, backend: str,
) -> torch.Tensor:
    if backend == "flash_attn_2":
        fn = _MOSS_HELPERS["flash_attn_varlen"]
        return fn(
            q_rot, k_rot, v_varlen, cu, cu, longest, longest, dropout_p=0.0, causal=False,
        ).flatten(1).unsqueeze(0)
    fn = _MOSS_HELPERS["varlen_attn"]
    return fn(q_rot, k_rot, v_varlen, cu, cu, longest, longest).flatten(1).unsqueeze(0)


def _uf_moss_block_forward(self, x, rope, modulation, packed, keymask=None):
    """Class-level patched MOSS `_Block.forward` for single-graph regional torch.compile(dynamic=True)."""
    compact_mod = isinstance(modulation, tuple)
    compute_dtype = modulation[0].dtype if compact_mod else modulation.dtype
    if (
        not _UNIVERSAL_ACTIVE
        or not getattr(self, "_uf_moss_fused", False)
        or not x.is_cuda
        or compute_dtype not in (torch.bfloat16, torch.float16)
        or (
            x.dtype != compute_dtype
            and not (x.dtype == torch.float32 and compute_dtype == torch.float16)
        )
    ):
        return _ORIG_MOSS_BLOCK_FORWARD(self, x, rope, modulation, packed, keymask=keymask)

    pq_m = self.proj["q"]
    pk_m = self.proj["k"]
    pv_m = self.proj["v"]
    po_m = self.proj["o"]
    pug_m = self.proj["ffn_up_gate"]
    pdn_m = self.proj["ffn_down"]

    # Never interfere with FrozenINT8Linear (balanced/fast presets).
    if (
        _uses_frozen_int8_matmul(pq_m)
        or _uses_frozen_int8_matmul(pk_m)
        or _uses_frozen_int8_matmul(pv_m)
        or _uses_frozen_int8_matmul(po_m)
        or _uses_frozen_int8_matmul(pug_m)
        or _uses_frozen_int8_matmul(pdn_m)
    ):
        return _ORIG_MOSS_BLOCK_FORWARD(self, x, rope, modulation, packed, keymask=keymask)

    dtype = compute_dtype
    fp32_res = x.dtype == torch.float32 and dtype == torch.float16

    # 1. Pre-Attention RMSNorm + AdaLN
    if compact_mod:
        mod_c, sid = modulation
        y, _ = _op_moss_rmsnorm_adaln_fwd(x, self.norm1.weight, mod_c, sid, 0, 1)
    else:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        if fp32_res:
            y = (self.norm1(x) * (1 + scale_a.float()) + shift_a.float()).to(dtype)
        else:
            y = (self.norm1(x) * (1 + scale_a) + shift_a).to(dtype)

    # 2. QKV Projection (Stock-cuBLAS Fused LoRA or Full-FT, with LOI hook passthrough!)
    qkv_hooks = _has_module_hooks(pq_m) or _has_module_hooks(pk_m) or _has_module_hooks(pv_m)
    q_raw = k_raw = v_raw = None
    if not qkv_hooks:
        lq = _extract_peft_lora_any(pq_m, require_cuda=True)
        lk = _extract_peft_lora_any(pk_m, require_cuda=True)
        lv = _extract_peft_lora_any(pv_m, require_cuda=True)
        if (
            lq is not None and lk is not None and lv is not None
            and lq[6] == dtype and lk[6] == dtype and lv[6] == dtype
            and lq[7] == lk[7] == lv[7]
            and lq[3].shape[0] == lk[3].shape[0] == lv[3].shape[0]
            and not (lq[0].requires_grad or lk[0].requires_grad or lv[0].requires_grad)
        ):
            prefix = y.shape[:-1]
            y_2d = y.reshape(-1, y.shape[-1])
            q2, k2, v2, _ = _op_lora_qkv_fwd(
                y_2d,
                lq[0], lq[1], lq[2],
                lk[0], lk[1], lk[2],
                lv[0], lv[1], lv[2],
                lq[3], lq[4], lq[5],
                lk[3], lk[4], lk[5],
                lv[3], lv[4], lv[5],
            )
            q_raw = q2.reshape(*prefix, lq[7])
            k_raw = k2.reshape(*prefix, lk[7])
            v_raw = v2.reshape(*prefix, lv[7])
        elif (
            _STOCK_CUBLAS_BASE
            and type(pq_m) is type(pk_m) is type(pv_m)
            and _is_ft_qkv_linear(pq_m, require_cuda=True)
            and _is_ft_qkv_linear(pk_m, require_cuda=True)
            and _is_ft_qkv_linear(pv_m, require_cuda=True)
            and pq_m.weight.dtype == dtype
            and pk_m.weight.dtype == dtype
            and pv_m.weight.dtype == dtype
            and pq_m.weight.shape == pk_m.weight.shape == pv_m.weight.shape
        ):
            prefix = y.shape[:-1]
            y_2d = y.reshape(-1, y.shape[-1])
            qkv_fn = _FusedSDNQFullFTQKVFn if type(pq_m) is not nn.Linear else _FusedDenseFullFTQKVFn
            q2, k2, v2 = qkv_fn.apply(y_2d, pq_m.weight, pk_m.weight, pv_m.weight)
            q_raw = q2.reshape(*prefix, pq_m.weight.shape[0])
            k_raw = k2.reshape(*prefix, pk_m.weight.shape[0])
            v_raw = v2.reshape(*prefix, pv_m.weight.shape[0])

    if q_raw is None:
        q_raw, k_raw, v_raw = pq_m(y), pk_m(y), pv_m(y)

    # 3. 2D-Parallel Fused MOSS QK-RMSNorm + 4D Split-Half RoPE + Attention
    lengths, cu, longest, backend = packed
    head_dim = q_raw.shape[-1] // self.heads
    is_pow2_hd = head_dim >= 16 and head_dim <= 256 and (head_dim & (head_dim - 1)) == 0
    if (
        keymask is None
        and q_raw.ndim == 3
        and q_raw.shape[0] == 1
        and is_pow2_hd
        and rope.dtype == dtype
    ):
        q_rot, k_rot, _, _ = _op_moss_qk_rmsnorm_rope_fwd(
            q_raw, k_raw, rope, self.q_norm.weight, self.k_norm.weight, self.heads
        )
        if cu is not None:
            v_varlen = v_raw[0].reshape(q_raw.shape[1], self.heads, head_dim)
            if not v_varlen.is_contiguous():
                v_varlen = v_varlen.contiguous()
            attn_out = _run_moss_varlen_attn(q_rot, k_rot, v_varlen, cu, longest, backend)
        else:
            q_bhsd = q_rot.unsqueeze(0).transpose(1, 2)
            k_bhsd = k_rot.unsqueeze(0).transpose(1, 2)
            v_bhsd = v_raw.reshape(1, q_raw.shape[1], self.heads, head_dim).transpose(1, 2)
            attn_out = _MOSS_HELPERS["attend_rotated"](q_bhsd, k_bhsd, v_bhsd, packed)
        aux = None
    else:
        q = self.q_norm(q_raw.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k_raw.unflatten(-1, (self.heads, -1))).flatten(2)
        attn_out, aux = _MOSS_HELPERS["attention"](q, k, v_raw, rope, self.heads, packed, keymask)

    # 4. Output Projection (patched PEFT LoRA uses in-place addmm_ AND triggers LOI hooks!)
    o_out = po_m(attn_out)

    # 5. Fused Post-Attention Residual Gate + Norm2 + AdaLN
    if compact_mod:
        x, y, _ = _op_moss_res_gate_rmsnorm_adaln_fwd(x, o_out, self.norm2.weight, mod_c, sid)
    elif fp32_res:
        x = x + o_out.float() * gate_a.float()
        y = (self.norm2(x) * (1 + scale_f.float()) + shift_f.float()).to(dtype)
    else:
        x = x + o_out * gate_a
        y = (self.norm2(x) * (1 + scale_f) + shift_f).to(dtype)

    # 6. FFN (in-place LoRA addmm_ on up_gate & down + vectorized Triton SiTU fwd/bwd)
    ug_out = pug_m(y)
    s_out = _op_moss_situ_fwd(ug_out)
    ffn_out = pdn_m(s_out)

    # 7. Final Post-FFN Residual Gate
    if compact_mod:
        x = _op_moss_res_gate_fwd(x, ffn_out, mod_c, sid, 5)
    elif fp32_res:
        x = x + ffn_out.float() * gate_f.float()
    else:
        x = x + ffn_out * gate_f
    return x if aux is None else (x, aux)


def _uf_moss_image_forward(
    self,
    hidden_states,
    timestep,
    encoder_hidden_states,
    return_dict=False,
    keymask=None,
    keymask_blocks=(),
    **kwargs,
):
    """Class-level patched MOSSImage.forward enabling compact (mod_c, sid) for LoRA & Full-FT on SM 7.5+."""
    if not _UNIVERSAL_ACTIVE or not getattr(self, "_uf_moss_compact_mod", False) or kwargs:
        return _ORIG_MOSS_IMAGE_FORWARD(
            self, hidden_states, timestep, encoder_hidden_states,
            return_dict=return_dict, keymask=keymask, keymask_blocks=keymask_blocks, **kwargs,
        )
    xs = hidden_states if isinstance(hidden_states, list) else list(hidden_states.split(1))
    if not xs or not xs[0].is_cuda or xs[0].dtype not in (torch.bfloat16, torch.float16):
        return _ORIG_MOSS_IMAGE_FORWARD(
            self, hidden_states, timestep, encoder_hidden_states,
            return_dict=return_dict, keymask=keymask, keymask_blocks=keymask_blocks, **kwargs,
        )

    context, mask = encoder_hidden_states
    shapes = [x.shape for x in xs]
    if any(len(s) != 5 or s[0] != 1 or s[2] != 1 for s in shapes):
        raise ValueError("MOSS expects [1,C,1,H,W] image latents")
    contexts = [context[i : i + 1, mask[i].bool()] for i in range(len(xs))]
    ilens = [s[-2] * s[-1] for s in shapes]
    tlens = [x.shape[1] for x in contexts]
    if not all(tlens):
        raise ValueError("Each MOSS example needs at least one text token")
    lengths = [a + b for a, b in zip(ilens, tlens)]

    def packed(lens):
        cu = None
        if self.attention_backend in ("torch_varlen", "flash_attn_2"):
            cu = F.pad(
                torch.tensor(lens, device=xs[0].device, dtype=torch.int32).cumsum(0, dtype=torch.int32),
                (1, 0),
            )
        return lens, cu, max(lens), self.attention_backend

    times = timestep.float() * 1000
    half = self.params.freq_dim // 2
    freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
    phase = times.double()[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float()
    time_emb = self.time_embedding(emb.to(xs[0].dtype))
    mod = self.shared_block_modulation(time_emb).view(len(xs), 6, -1)
    head = self.video_head_modulation(time_emb).view(len(xs), 2, -1)
    video = self.video_embedder(
        torch.cat([x.squeeze(2).flatten(2).transpose(1, 2) for x in xs], 1)
    )
    compute_dtype = video.dtype
    fp16_res = compute_dtype is torch.float16
    ropes = [
        self.rope(s[-2], s[-1], nt, video.device).to(compute_dtype)
        for s, nt in zip(shapes, tlens)
    ]
    text = self.text_embedder.proj(torch.cat(contexts, 1).to(compute_dtype))
    text_rope = torch.cat([r[:, ni:] for r, ni in zip(ropes, ilens)], 1)
    tp = packed(tlens)
    if fp16_res:
        text = text.float()
    for block in self.text_embedder.blocks:
        text = self._run(self.text_forward, block, text, text_rope, tp)
    if fp16_res:
        video = video.float()
    x = torch.cat(
        [torch.cat((a, b), 1) for a, b in zip(video.split(ilens, 1), text.split(tlens, 1))],
        1,
    )

    # Compact (mod_c, sid) eliminates the 300-900 MB [1, 6, M, D] expanded modulation tensor for BOTH LoRA & Full-FT!
    mod_c = mod.to(compute_dtype).contiguous()
    sid = torch.repeat_interleave(
        torch.arange(len(lengths), device=x.device, dtype=torch.int32),
        torch.tensor(lengths, device=x.device, dtype=torch.int64),
    )
    modulation = (mod_c, sid)

    rope = torch.cat(ropes, 1)
    jp = packed(lengths)
    auxiliary = []
    for i, block in enumerate(self.layers):
        supervised = keymask is not None and i in keymask_blocks
        x = self._run(
            self.block_forward, block, x, rope, modulation, jp,
            *((keymask,) if supervised else ()),
            use_checkpoint=(i in self.checkpoint_blocks),
        )
        if supervised:
            x, term = x
            auxiliary.append(term)
    outputs = []
    for i, (part, ni, shape) in enumerate(zip(x.split(lengths, 1), ilens, shapes)):
        y = self.final_norm_video(part[:, :ni])
        if fp16_res:
            y = (
                y * (1 + head[i : i + 1, 1, None].float())
                + head[i : i + 1, 0, None].float()
            ).to(compute_dtype)
        else:
            y = y * (1 + head[i : i + 1, 1, None]) + head[i : i + 1, 0, None]
        outputs.append(self.final_linear_video(y).transpose(1, 2).reshape(shape))
    prediction = outputs if isinstance(hidden_states, list) else torch.cat(outputs)
    if keymask is not None:
        if not auxiliary:
            raise ValueError("No keymask block in this MOSS transformer")
        return prediction, torch.stack(auxiliary).mean(0)
    return (prediction,)


# --- Anima Patched Methods ---

def _ensure_anima_helpers() -> dict[str, Any]:
    if not _ANIMA_HELPERS:
        from trainer.modeling.anima import (
            _apply_split_half_rope,
            _run_self_attention,
            _torch_adaln_layernorm,
            _torch_res_gate,
            anima_adaln_layernorm,
            anima_qk_rmsnorm_rope3d,
            anima_res_gate,
        )

        _ANIMA_HELPERS.update(
            {
                "rope": _apply_split_half_rope,
                "self_attn": _run_self_attention,
                "qk_rope": anima_qk_rmsnorm_rope3d,
                "t_adaln": _torch_adaln_layernorm,
                "t_res_gate": _torch_res_gate,
                "adaln": anima_adaln_layernorm,
                "res_gate": anima_res_gate,
            }
        )
    return _ANIMA_HELPERS


def _uf_anima_forward_self(
    self, x, cos, sin, *, q_packed, backend, q_lengths, cu_q, max_q, use_kernels
):
    """Single module-level patched Anima SelfCrossAttention.forward_self (LoRA & Full-FT QKV + universal QK-RoPE)."""
    if not _UNIVERSAL_ACTIVE or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return self._uf_orig_forward_self(
            x, cos, sin, q_packed=q_packed, backend=backend,
            q_lengths=q_lengths, cu_q=cu_q, max_q=max_q, use_kernels=use_kernels,
        )

    qp, kp, vp = self.q_proj, self.k_proj, self.v_proj
    if _uses_frozen_int8_matmul(qp) or _uses_frozen_int8_matmul(kp) or _uses_frozen_int8_matmul(vp):
        return self._uf_orig_forward_self(
            x, cos, sin, q_packed=q_packed, backend=backend,
            q_lengths=q_lengths, cu_q=cu_q, max_q=max_q, use_kernels=use_kernels,
        )

    dtype = x.dtype
    prefix = x.shape[:-1]
    qkv_hooks = _has_module_hooks(qp) or _has_module_hooks(kp) or _has_module_hooks(vp)
    q_2d = k_2d = v_2d = None
    if not qkv_hooks:
        lq = _extract_peft_lora_any(qp, require_cuda=True)
        lk = _extract_peft_lora_any(kp, require_cuda=True)
        lv = _extract_peft_lora_any(vp, require_cuda=True)
        if (
            lq is not None and lk is not None and lv is not None
            and lq[6] == dtype and lk[6] == dtype and lv[6] == dtype
            and lq[7] == lk[7] == lv[7]
            and lq[3].shape[0] == lk[3].shape[0] == lv[3].shape[0]
            and not (lq[0].requires_grad or lk[0].requires_grad or lv[0].requires_grad)
        ):
            x_2d = x.reshape(-1, x.shape[-1])
            q_2d, k_2d, v_2d, _ = _op_lora_qkv_fwd(
                x_2d,
                lq[0], lq[1], lq[2],
                lk[0], lk[1], lk[2],
                lv[0], lv[1], lv[2],
                lq[3], lq[4], lq[5],
                lk[3], lk[4], lk[5],
                lv[3], lv[4], lv[5],
            )
        elif (
            _STOCK_CUBLAS_BASE
            and type(qp) is type(kp) is type(vp)
            and _is_ft_qkv_linear(qp, require_cuda=True)
            and _is_ft_qkv_linear(kp, require_cuda=True)
            and _is_ft_qkv_linear(vp, require_cuda=True)
            and qp.weight.dtype == dtype
            and kp.weight.dtype == dtype
            and vp.weight.dtype == dtype
            and qp.weight.shape == kp.weight.shape == vp.weight.shape
        ):
            x_2d = x.reshape(-1, x.shape[-1])
            qkv_fn = _FusedSDNQFullFTQKVFn if type(qp) is not nn.Linear else _FusedDenseFullFTQKVFn
            q_2d, k_2d, v_2d = qkv_fn.apply(x_2d, qp.weight, kp.weight, vp.weight)

    if q_2d is not None:
        q = q_2d.reshape(*prefix, self.n_heads, self.head_dim)
        k = k_2d.reshape(*prefix, self.n_heads, self.head_dim)
        v = v_2d.reshape(*prefix, self.n_heads, self.head_dim)
    else:
        q = qp(x).reshape(*prefix, self.n_heads, self.head_dim)
        k = kp(x).reshape(*prefix, self.n_heads, self.head_dim)
        v = vp(x).reshape(*prefix, self.n_heads, self.head_dim)

    is_pow2_hd = self.head_dim >= 16 and self.head_dim <= 256 and (self.head_dim & (self.head_dim - 1)) == 0
    if use_kernels:
        q, k = _ANIMA_HELPERS["qk_rope"](
            q, k, cos, sin, self.q_norm.weight, self.k_norm.weight, eps=self.q_norm.eps
        )
    elif is_pow2_hd:
        q, k, _, _ = _op_anima_qk_rmsnorm_rope3d_fwd(
            q, k, cos, sin, self.q_norm.weight, self.k_norm.weight, float(self.q_norm.eps)
        )
    else:
        q = _ANIMA_HELPERS["rope"](self.q_norm(q), cos, sin)
        k = _ANIMA_HELPERS["rope"](self.k_norm(k), cos, sin)

    v = self.v_norm(v)
    attn_out = _ANIMA_HELPERS["self_attn"](
        q, k, v, q_packed=q_packed, backend=backend,
        q_lengths=q_lengths, cu_q=cu_q, max_q=max_q,
    )
    return self.output_dropout(self.output_proj(attn_out))


def _uf_anima_block_forward(
    self,
    x, t_emb, adaln_lora, context, cos, sin,
    sample_ids, cu_q, cu_kv, pad_counts, meta,
):
    """Class-level patched AnimaBlock.forward fusing res_gate + adaln_layernorm on SM 7.5+ (BF16 & FP16)."""
    if not _UNIVERSAL_ACTIVE or not getattr(self, "_uf_anima_res_adaln", False) or not x.is_cuda:
        return _ORIG_ANIMA_BLOCK_FORWARD(
            self, x, t_emb, adaln_lora, context, cos, sin,
            sample_ids, cu_q, cu_kv, pad_counts, meta,
        )

    (
        q_packed, kv_packed, backend, q_lengths, kv_lengths,
        max_q, max_kv, pad_counts_tuple, use_kernels, spatial_tokens,
    ) = meta

    residual_dtype = x.dtype
    compute_dtype = t_emb.dtype

    (s_self, sc_self, g_self), (s_cross, sc_cross, g_cross), (s_mlp, sc_mlp, g_mlp) = (
        self._compute_modulations(t_emb, adaln_lora, spatial_tokens)
    )

    can_fuse_packed = (
        sample_ids is not None
        and x.ndim == 2
        and compute_dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] <= 8192
    )
    can_fuse_batched = (
        sample_ids is None
        and x.ndim == 3
        and g_self.ndim == 3
        and g_self.shape[0] == x.shape[0]
        and g_self.shape[1] == 1
        and compute_dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] <= 8192
    )
    can_fuse = can_fuse_packed or can_fuse_batched

    # 1. Self-Attention
    if use_kernels and residual_dtype == compute_dtype:
        norm_x = _ANIMA_HELPERS["adaln"](
            x, s_self, sc_self, eps=self.layer_norm_self_attn.eps, sample_ids=sample_ids
        )
    else:
        norm_x = _ANIMA_HELPERS["t_adaln"](
            x, self.layer_norm_self_attn, s_self, sc_self, sample_ids=sample_ids
        ).to(compute_dtype)

    res = self.self_attn.forward_self(
        norm_x, cos, sin,
        q_packed=q_packed, backend=backend, q_lengths=q_lengths,
        cu_q=cu_q, max_q=max_q, use_kernels=use_kernels,
    )

    # 2. Fused res_gate(self) + adaln_layernorm(cross)
    if can_fuse and g_self.shape == s_cross.shape and s_cross.shape == sc_cross.shape:
        x, norm_x, _, _ = _op_anima_res_adaln_fwd(
            x, res, g_self, s_cross, sc_cross, sample_ids, float(self.layer_norm_cross_attn.eps)
        )
    elif use_kernels and residual_dtype == compute_dtype:
        x = _ANIMA_HELPERS["res_gate"](x, res, g_self, sample_ids=sample_ids)
        norm_x = _ANIMA_HELPERS["adaln"](
            x, s_cross, sc_cross, eps=self.layer_norm_cross_attn.eps, sample_ids=sample_ids
        )
    else:
        x = _ANIMA_HELPERS["t_res_gate"](
            x, res.to(residual_dtype), g_self.to(residual_dtype), sample_ids=sample_ids
        )
        norm_x = _ANIMA_HELPERS["t_adaln"](
            x, self.layer_norm_cross_attn, s_cross, sc_cross, sample_ids=sample_ids
        ).to(compute_dtype)

    res = self.cross_attn.forward_cross(
        norm_x, context,
        q_packed=q_packed, kv_packed=kv_packed,
        q_lengths=q_lengths, kv_lengths=kv_lengths,
        cu_q=cu_q, max_q=max_q, cu_kv=cu_kv, max_kv=max_kv,
        pad_counts=pad_counts, pad_counts_tuple=pad_counts_tuple,
        use_kernels=use_kernels,
    )

    # 3. Fused res_gate(cross) + adaln_layernorm(mlp)
    if can_fuse and g_cross.shape == s_mlp.shape and s_mlp.shape == sc_mlp.shape:
        x, norm_x, _, _ = _op_anima_res_adaln_fwd(
            x, res, g_cross, s_mlp, sc_mlp, sample_ids, float(self.layer_norm_mlp.eps)
        )
    elif use_kernels and residual_dtype == compute_dtype:
        x = _ANIMA_HELPERS["res_gate"](x, res, g_cross, sample_ids=sample_ids)
        norm_x = _ANIMA_HELPERS["adaln"](
            x, s_mlp, sc_mlp, eps=self.layer_norm_mlp.eps, sample_ids=sample_ids
        )
    else:
        x = _ANIMA_HELPERS["t_res_gate"](
            x, res.to(residual_dtype), g_cross.to(residual_dtype), sample_ids=sample_ids
        )
        norm_x = _ANIMA_HELPERS["t_adaln"](
            x, self.layer_norm_mlp, s_mlp, sc_mlp, sample_ids=sample_ids
        ).to(compute_dtype)

    res = self.mlp(norm_x)
    if use_kernels and residual_dtype == compute_dtype:
        x = _ANIMA_HELPERS["res_gate"](x, res, g_mlp, sample_ids=sample_ids)
    else:
        x = _ANIMA_HELPERS["t_res_gate"](
            x, res.to(residual_dtype), g_mlp.to(residual_dtype), sample_ids=sample_ids
        )
    return x


# ============================================================================
# 6. Higher-Priority Plugin Detection, Installation & Clean Teardown
# ============================================================================

def _moss_owned_by_higher_priority_plugin(transformer: nn.Module) -> bool:
    """Return True if a higher-priority plugin (e.g. rtx4090_moss_turbo) already patched MOSS."""
    from trainer.modeling.moss_image import MOSSImage, _Block

    if _Block.forward.__module__ not in ("trainer.modeling.moss_image", __name__):
        return True
    if MOSSImage.forward.__module__ not in ("trainer.modeling.moss_image", __name__):
        return True
    if getattr(transformer, "_rtx4090_moss_compact_mod", False):
        return True
    layers = getattr(transformer, "layers", None) or ()
    for b in layers:
        if getattr(b, "_rtx4090_moss_fused", False):
            return True
    return False


def _anima_owned_by_higher_priority_plugin(transformer: nn.Module) -> bool:
    """Return True if a higher-priority plugin (e.g. rtx4090_anima_turbo / rtx3090_unlocked_turbo) patched Anima."""
    from trainer.modeling.anima import AnimaBlock

    if AnimaBlock.forward.__module__ not in ("trainer.modeling.anima", __name__):
        return True
    blocks = getattr(transformer, "blocks", None) or ()
    for b in blocks:
        if getattr(b, "_rtx4090_res_adaln", False) or getattr(b, "_rtx3090_res_adaln", False):
            return True
        if "forward_self" in b.self_attn.__dict__ and not hasattr(b.self_attn, "_uf_orig_forward_self"):
            return True
        if "forward" in b.mlp.__dict__ and not hasattr(b.mlp, "_uf_orig_forward"):
            return True
    return False


def _infer_target_device(transformer: Any, device: Optional[torch.device | int]) -> Optional[torch.device]:
    if device is not None:
        return torch.device(device) if not isinstance(device, torch.device) else device
    if isinstance(transformer, nn.Module):
        for t in transformer.parameters():
            if t.is_cuda:
                return t.device
        for b in transformer.buffers():
            if b.is_cuda:
                return b.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _apply_moss_fusions(transformer: nn.Module, emit: Callable[[str], None]) -> dict[str, int]:
    global _ORIG_MOSS_BLOCK_FORWARD, _ORIG_MOSS_IMAGE_FORWARD
    if _moss_owned_by_higher_priority_plugin(transformer):
        return {}
    layers = getattr(transformer, "layers", None)
    if not layers:
        return {}

    # Check ALL layers for FrozenINT8Linear (balanced/fast presets) before touching MOSSImage/Block!
    has_frozen_int8 = any(
        _uses_frozen_int8_matmul(m)
        for b in layers
        for m in b.proj.values()
    )
    if has_frozen_int8:
        return {}

    _ensure_moss_helpers()
    sdnq_ok = _install_sdnq_dequant_hook()

    from trainer.modeling.moss_image import MOSSImage, _Block

    if _ORIG_MOSS_BLOCK_FORWARD is None:
        _ORIG_MOSS_BLOCK_FORWARD = _Block.forward
        _Block.forward = _uf_moss_block_forward
    if getattr(transformer, "block_forward", None) is _ORIG_MOSS_BLOCK_FORWARD:
        _record_patch(transformer, "block_forward", _uf_moss_block_forward)

    if _ORIG_MOSS_IMAGE_FORWARD is None:
        _ORIG_MOSS_IMAGE_FORWARD = MOSSImage.forward
        MOSSImage.forward = _uf_moss_image_forward
    _mark_obj(transformer, "_uf_moss_compact_mod", True)

    counts: dict[str, int] = {
        "blocks": 0,
        "lora_qkv_dense": 0,
        "lora_qkv_sdnq": 0,
        "ft_qkv": 0,
        "lora_linear": 0,
        "sdnq_dequant": 1 if sdnq_ok else 0,
    }
    for block in layers:
        _mark_obj(block, "_uf_moss_fused", True)
        counts["blocks"] += 1

        # Classify QKV with require_cuda=False (model may still be on CPU at train.py:960!)
        lq = _extract_peft_lora_any(block.proj["q"], require_cuda=False)
        lk = _extract_peft_lora_any(block.proj["k"], require_cuda=False)
        lv = _extract_peft_lora_any(block.proj["v"], require_cuda=False)
        if lq is not None and lk is not None and lv is not None:
            counts["lora_qkv_sdnq" if (lq[1] is not None or lk[1] is not None or lv[1] is not None) else "lora_qkv_dense"] += 1
        elif (
            type(block.proj["q"]) is type(block.proj["k"]) is type(block.proj["v"])
            and _is_ft_qkv_linear(block.proj["q"], require_cuda=False)
            and _is_ft_qkv_linear(block.proj["k"], require_cuda=False)
            and _is_ft_qkv_linear(block.proj["v"], require_cuda=False)
            and block.proj["q"].weight.dtype == block.proj["k"].weight.dtype == block.proj["v"].weight.dtype
            and block.proj["q"].weight.shape == block.proj["k"].weight.shape == block.proj["v"].weight.shape
        ):
            counts["ft_qkv"] += 1

        for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
            if _patch_lora_linear_module(block.proj[name]):
                counts["lora_linear"] += 1

    active = ", ".join(f"{k}={v}" for k, v in counts.items() if v > 0)
    if active:
        emit(
            f"[universal_fusions] MOSS SM 7.5+ fusions active: {active} "
            "(compact_adaln_resgate + qk_rope + situ + inplace_lora)"
        )
    return counts


def _apply_anima_fusions(transformer: nn.Module, emit: Callable[[str], None]) -> dict[str, int]:
    global _ORIG_ANIMA_BLOCK_FORWARD
    if _anima_owned_by_higher_priority_plugin(transformer):
        return {}
    blocks = getattr(transformer, "blocks", None)
    if not blocks:
        return {}

    _ensure_anima_helpers()
    sdnq_ok = _install_sdnq_dequant_hook()

    from trainer.modeling.anima import AnimaBlock

    if _ORIG_ANIMA_BLOCK_FORWARD is None:
        _ORIG_ANIMA_BLOCK_FORWARD = AnimaBlock.forward
        AnimaBlock.forward = _uf_anima_block_forward
    if getattr(transformer, "block_forward", None) is _ORIG_ANIMA_BLOCK_FORWARD:
        _record_patch(transformer, "block_forward", _uf_anima_block_forward)

    counts: dict[str, int] = {
        "blocks": 0,
        "lora_qkv": 0,
        "ft_qkv": 0,
        "lora_linear": 0,
        "res_adaln": 0,
        "sdnq_dequant": 1 if sdnq_ok else 0,
    }
    for block in blocks:
        _mark_obj(block, "_uf_anima_res_adaln", True)
        counts["blocks"] += 1
        counts["res_adaln"] += 1

        sa = block.self_attn
        if not (
            _uses_frozen_int8_matmul(sa.q_proj)
            or _uses_frozen_int8_matmul(sa.k_proj)
            or _uses_frozen_int8_matmul(sa.v_proj)
        ):
            lq = _extract_peft_lora_any(sa.q_proj, require_cuda=False)
            lk = _extract_peft_lora_any(sa.k_proj, require_cuda=False)
            lv = _extract_peft_lora_any(sa.v_proj, require_cuda=False)
            has_qkv = False
            if (
                lq is not None and lk is not None and lv is not None
                and lq[7] == lk[7] == lv[7]
                and lq[3].shape[0] == lk[3].shape[0] == lv[3].shape[0]
                and not (lq[0].requires_grad or lk[0].requires_grad or lv[0].requires_grad)
            ):
                counts["lora_qkv"] += 1
                has_qkv = True
            elif (
                type(sa.q_proj) is type(sa.k_proj) is type(sa.v_proj)
                and _is_ft_qkv_linear(sa.q_proj, require_cuda=False)
                and _is_ft_qkv_linear(sa.k_proj, require_cuda=False)
                and _is_ft_qkv_linear(sa.v_proj, require_cuda=False)
                and sa.q_proj.weight.dtype == sa.k_proj.weight.dtype == sa.v_proj.weight.dtype
                and sa.q_proj.weight.shape == sa.k_proj.weight.shape == sa.v_proj.weight.shape
            ):
                counts["ft_qkv"] += 1
                has_qkv = True

            if not hasattr(sa, "_uf_orig_forward_self") and "forward_self" not in sa.__dict__:
                _mark_obj(sa, "_uf_orig_forward_self", sa.forward_self)
                _record_patch(sa, "forward_self", MethodType(_uf_anima_forward_self, sa))

        # Patch ALL PEFT LoRA projections (including q/k/v for LOI hook fallback!)
        for mod in (
            block.self_attn.q_proj,
            block.self_attn.k_proj,
            block.self_attn.v_proj,
            block.self_attn.output_proj,
            block.cross_attn.q_proj,
            block.cross_attn.k_proj,
            block.cross_attn.v_proj,
            block.cross_attn.output_proj,
            block.mlp.layer1,
            block.mlp.layer2,
        ):
            if _patch_lora_linear_module(mod):
                counts["lora_linear"] += 1

    active = ", ".join(f"{k}={v}" for k, v in counts.items() if v > 0)
    if active:
        emit(
            f"[universal_fusions] Anima SM 7.5+ fusions active: {active} "
            "(res_adaln + qk_rope_fallback + inplace_lora)"
        )
    return counts


def apply_universal_fusions(
    transformer: Any,
    text_encoder: Any = None,
    *,
    device: Optional[torch.device | int] = None,
    printer: Optional[Callable[[str], None]] = None,
) -> dict[str, int]:
    """Activate universal SM 7.5+ memory-bound fusions on Anima or MOSS-Image if eligible.

    Cleanly yields if disabled via ``BLUFLOW_UNIVERSAL_FUSIONS=0`` or
    ``is_builtin_disabled("universal_fusions")``, if running on CPU / SM < 7.5 /
    missing Triton, or if a higher-priority plugin already patched the model.
    """
    global _UNIVERSAL_ACTIVE, _STOCK_CUBLAS_BASE
    del text_encoder
    if transformer is None or not isinstance(transformer, nn.Module):
        return {}
    family = getattr(transformer, "model_family", None)
    if family not in ("moss_image", "anima"):
        return {}

    target_dev = _infer_target_device(transformer, device)
    if not universal_fusions_enabled(target_dev):
        return {}

    emit = printer or (lambda msg: print(msg, flush=True))
    # Populate capability & SM count cache outside torch.compile tracing.
    if target_dev is not None and target_dev.type == "cuda":
        _get_capability(_device_index(target_dev))
        _STOCK_CUBLAS_BASE = (
            _use_stock_cublas_base_mm(target_dev, torch.bfloat16)
            and _use_stock_cublas_base_mm(target_dev, torch.float16)
        )
    else:
        _STOCK_CUBLAS_BASE = True

    if family == "moss_image":
        counts = _apply_moss_fusions(transformer, emit)
    else:
        counts = _apply_anima_fusions(transformer, emit)

    if counts:
        _UNIVERSAL_ACTIVE = True
    return counts


def uninstall_universal_fusions() -> None:
    """Restore EVERY patched class method, instance attribute, and marker cleanly."""
    global _UNIVERSAL_ACTIVE, _SDNQ_DEQUANT_PATCHED, _STOCK_CUBLAS_BASE
    global _ORIG_MOSS_BLOCK_FORWARD, _ORIG_MOSS_IMAGE_FORWARD
    global _ORIG_ANIMA_BLOCK_FORWARD, _ORIG_SDNQ_DEQUANT_CALL

    _UNIVERSAL_ACTIVE = False
    _SDNQ_DEQUANT_PATCHED = False
    _STOCK_CUBLAS_BASE = True

    if _ORIG_SDNQ_DEQUANT_CALL is not None:
        try:
            from sdnq.dequantizer import SDNQDequantizer

            SDNQDequantizer.__call__ = _ORIG_SDNQ_DEQUANT_CALL
        except Exception:
            pass
        _ORIG_SDNQ_DEQUANT_CALL = None

    for obj, attr, orig_val in reversed(_PATCHED_ATTRS):
        try:
            setattr(obj, attr, orig_val)
        except Exception:
            pass
    _PATCHED_ATTRS.clear()

    for obj, attr in reversed(_ADDED_ATTRS):
        try:
            if attr in obj.__dict__:
                delattr(obj, attr)
        except Exception:
            pass
    _ADDED_ATTRS.clear()

    if _ORIG_MOSS_BLOCK_FORWARD is not None:
        try:
            from trainer.modeling.moss_image import _Block

            _Block.forward = _ORIG_MOSS_BLOCK_FORWARD
        except Exception:
            pass
        _ORIG_MOSS_BLOCK_FORWARD = None

    if _ORIG_MOSS_IMAGE_FORWARD is not None:
        try:
            from trainer.modeling.moss_image import MOSSImage

            MOSSImage.forward = _ORIG_MOSS_IMAGE_FORWARD
        except Exception:
            pass
        _ORIG_MOSS_IMAGE_FORWARD = None

    if _ORIG_ANIMA_BLOCK_FORWARD is not None:
        try:
            from trainer.modeling.anima import AnimaBlock

            AnimaBlock.forward = _ORIG_ANIMA_BLOCK_FORWARD
        except Exception:
            pass
        _ORIG_ANIMA_BLOCK_FORWARD = None


cleanup = uninstall_universal_fusions


__all__ = [
    "apply_universal_fusions",
    "cleanup",
    "uninstall_universal_fusions",
    "universal_anima_qk_rmsnorm_rope3d",
    "universal_anima_res_adaln",
    "universal_fusions_enabled",
    "universal_lora_linear",
    "universal_moss_qk_rmsnorm_rope",
    "universal_moss_res_gate",
    "universal_moss_res_gate_rmsnorm_adaln",
    "universal_moss_rmsnorm_adaln",
    "universal_moss_situ",
    "universal_sdnq_dequant",
]
