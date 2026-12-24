"""Custom RTX 4090 (SM89 / Ada Lovelace) Triton kernels for MOSS-Image training.

Provides zero-autotune, deterministic SM89 kernels that fuse:
  - Row-wise INT8 activation/gradient quantization (single-pass in registers)
  - Fast tiled INT8 transpose for backward weight layout
  - INT8 Tensor Core GEMM + LoRA epilogue (+ scaling * (H @ B^T) / (dH @ A) in FP32
    registers before BF16 store, eliminating large intermediate delta buffers)
  - Single-launch pointer-switched QKV forward and fused 3-GEMM QKV backward
  - Fused MOSS _situ activation + INT8 quantization (forward & backward)

Automatically active on SM89 GPUs unless disabled via ``BLUFLOW_SM89_KERNELS=0``
or explicit ``SDNQ_TRITON_MM_*`` overrides. Falls back cleanly on non-SM89 GPUs
or unsupported adapter configurations (DoRA, LoKr, dropout > 0, bias, multi-adapter).
"""
from __future__ import annotations

from functools import lru_cache
import os
import torch
from torch import nn

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _require_triton() -> None:
    if not _HAS_TRITON:
        raise RuntimeError("SM89 Triton kernels require Triton to be installed")


def _triton_jit(fn):
    if _HAS_TRITON:
        return triton.jit(fn)

    def _unavailable(*_args, **_kwargs):
        _require_triton()

    return _unavailable


_SM89_CACHE: dict[int, bool] = {}


def _is_sm89(device_index: int) -> bool:
    cached = _SM89_CACHE.get(device_index)
    if cached is None:
        cached = torch.cuda.get_device_capability(device_index) == (8, 9)
        _SM89_CACHE[device_index] = cached
    return cached


def warmup_sm89_cache(device: torch.device) -> None:
    """Populate SM89 device capability outside torch.compile tracing."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        _is_sm89(idx)


def sm89_kernels_enabled(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    from .custom_kernels import is_builtin_disabled

    if is_builtin_disabled("sm89_kernels"):
        return False
    flag = os.environ.get("BLUFLOW_SM89_KERNELS", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    if any(k.startswith("SDNQ_TRITON_MM_") for k in os.environ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _is_sm89(idx)


@lru_cache(maxsize=None)
def _unit_scale(device: torch.device) -> torch.Tensor:
    return torch.ones((1,), device=device, dtype=torch.float32)


def _select_gemm_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int, int, int]:
    """Deterministic SM89 (BM, BN, BK, GM, num_warps, num_stages) without autotuning."""
    if M <= 512 or N < 128 or K < 128:
        return (64, 64, 64, 8, 4, 4)
    if M <= 1024:
        return (64, 128, 64, 8, 4, 4)
    if K >= 8192 and N <= 4096 and M > 4096:
        return (128, 256, 64, 8, 8, 3) if K <= 8192 else (128, 256, 64, 8, 8, 4)
    return (128, 128, 64, 8, 4, 4)


# ============================================================================
# Low-level Triton Kernels
# ============================================================================

@_triton_jit
def _max_nan_combine(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@_triton_jit
def _amax_propagate_nan(x, axis: tl.constexpr = 0):
    return tl.reduce(tl.abs(x), axis, _max_nan_combine)


@_triton_jit
def _quant_rowwise_i8_kernel(
    x_ptr, out_ptr, scale_ptr,
    K,
    stride_xm, stride_om,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    amax = _amax_propagate_nan(x, axis=0)
    scale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    inv_scale = 1.0 / scale
    q = tl.extra.cuda.libdevice.rint(x * inv_scale)
    q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
    tl.store(out_ptr + row * stride_om + offs, q, mask=mask)
    tl.store(scale_ptr + row, scale)


def sm89_quant_rowwise_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass row-wise symmetric INT8 quantization (bit-exact with SDNQ)."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, K = x2.shape
    if K > 16384 or M == 0:
        xf = x2.float()
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        q = (xf / scale).round().clamp(-127, 127).to(torch.int8)
        return q, scale
    _require_triton()
    out = torch.empty((M, K), device=x2.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=x2.device, dtype=torch.float32)
    BLOCK_K = max(64, triton.next_power_of_2(K))
    nw = 4 if BLOCK_K <= 4096 else 8
    _quant_rowwise_i8_kernel[(M,)](
        x2, out, scale, K, x2.stride(0), out.stride(0),
        BLOCK_K=BLOCK_K, num_warps=nw,
    )
    return out, scale


@_triton_jit
def _quant_scaled_grad_i8_kernel(
    g_ptr, wscale_ptr, out_ptr, rscale_ptr,
    K,
    stride_gm, stride_om,
    WSCALE_SCALAR: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    g = tl.load(g_ptr + row * stride_gm + offs, mask=mask, other=0.0).to(tl.float32)
    if WSCALE_SCALAR:
        ws = tl.load(wscale_ptr).to(tl.float32)
    else:
        ws = tl.load(wscale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gs = g * ws
    amax = _amax_propagate_nan(gs, axis=0)
    rscale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    inv_rscale = 1.0 / rscale
    q = tl.extra.cuda.libdevice.rint(gs * inv_rscale)
    q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
    tl.store(out_ptr + row * stride_om + offs, q, mask=mask)
    tl.store(rscale_ptr + row, rscale)


def sm89_quant_scaled_grad_int8(grad: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused `(grad.float() * scale)` + row-wise INT8 quantization."""
    g2 = grad.reshape(-1, grad.shape[-1])
    if not g2.is_contiguous():
        g2 = g2.contiguous()
    M, K = g2.shape
    s1 = scale.reshape(-1).contiguous()
    if s1.numel() not in (1, K):
        raise ValueError(
            f"sm89_quant_scaled_grad_int8 expects scale.numel() in (1, {K}), "
            f"got {s1.numel()} (shape {tuple(scale.shape)})"
        )
    if K > 16384 or M == 0:
        gs = g2.float() * s1.view(1, -1)
        rscale = gs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        q = (gs / rscale).round().clamp(-127, 127).to(torch.int8)
        return q, rscale
    _require_triton()
    out = torch.empty((M, K), device=g2.device, dtype=torch.int8)
    rscale = torch.empty((M, 1), device=g2.device, dtype=torch.float32)
    BLOCK_K = max(64, triton.next_power_of_2(K))
    nw = 4 if BLOCK_K <= 4096 else 8
    _quant_scaled_grad_i8_kernel[(M,)](
        g2, s1, out, rscale, K, g2.stride(0), out.stride(0),
        WSCALE_SCALAR=(s1.numel() == 1),
        BLOCK_K=BLOCK_K, num_warps=nw,
    )
    return out, rscale


@_triton_jit
def _transpose_i8_kernel(
    src_ptr, dst_ptr,
    R, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    src_bp = tl.make_block_ptr(
        base=src_ptr, shape=(R, C), strides=(C, 1),
        offsets=(pid_r * BLOCK_R, pid_c * BLOCK_C),
        block_shape=(BLOCK_R, BLOCK_C), order=(1, 0),
    )
    dst_bp = tl.make_block_ptr(
        base=dst_ptr, shape=(C, R), strides=(R, 1),
        offsets=(pid_c * BLOCK_C, pid_r * BLOCK_R),
        block_shape=(BLOCK_C, BLOCK_R), order=(1, 0),
    )
    tile = tl.load(src_bp, boundary_check=(0, 1))
    tl.store(dst_bp, tl.trans(tile), boundary_check=(0, 1))


def sm89_transpose_i8(weight: torch.Tensor) -> torch.Tensor:
    """Fast tiled INT8 transpose returning (R, C) with col-major stride (1, R)."""
    w = weight if weight.is_contiguous() else weight.contiguous()
    R, C = w.shape
    buf = torch.empty((C, R), device=w.device, dtype=torch.int8)
    if R == 0 or C == 0:
        return buf.t()
    _require_triton()
    BR, BC = (64, 128) if C >= R else (128, 64)
    grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
    _transpose_i8_kernel[grid](w, buf, R, C, BLOCK_R=BR, BLOCK_C=BC, num_warps=8)
    return buf.t()


@_triton_jit
def _sm89_int8_mm_lora_kernel(
    a_ptr, b_ptr, c_ptr,
    sa_ptr, sb_ptr,
    u_ptr, v_ptr,
    M, N, K,
    R: tl.constexpr,
    stride_um, stride_ur,
    stride_vr, stride_vn,
    lora_scale,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
    HAS_LORA: tl.constexpr,
    LORA_FP32: tl.constexpr,
    K_EVEN: tl.constexpr,
    N_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    a_bp = tl.make_block_ptr(
        base=a_ptr, shape=(M, K), strides=(K, 1),
        offsets=(pid_m * BM, 0), block_shape=(BM, BK), order=(1, 0),
    )
    b_bp = tl.make_block_ptr(
        base=b_ptr, shape=(K, N), strides=(1, K),
        offsets=(0, pid_n * BN), block_shape=(BK, BN), order=(0, 1),
    )

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    if K_EVEN:
        for _ in tl.range(0, K // BK):
            a = tl.load(a_bp, boundary_check=(0,))
            if N_EVEN:
                b = tl.load(b_bp)
            else:
                b = tl.load(b_bp, boundary_check=(1,))
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            a_bp = tl.advance(a_bp, (0, BK))
            b_bp = tl.advance(b_bp, (BK, 0))
    else:
        for _ in tl.range(0, tl.cdiv(K, BK)):
            a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
            b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            a_bp = tl.advance(a_bp, (0, BK))
            b_bp = tl.advance(b_bp, (BK, 0))

    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N

    out = acc.to(tl.float32)
    if SA_SCALAR:
        sa = tl.load(sa_ptr).to(tl.float32)
    else:
        sa = tl.load(sa_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    out = out * sa
    if SB_SCALAR:
        sb = tl.load(sb_ptr).to(tl.float32)
    else:
        if N_EVEN:
            sb = tl.load(sb_ptr + offs_n).to(tl.float32)[None, :]
        else:
            sb = tl.load(sb_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    out = out * sb

    if HAS_LORA:
        lora_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for rk in tl.range(0, R, BR):
            offs_r = (rk + tl.arange(0, BR)).to(tl.int64)
            r_mask = offs_r < R
            u = tl.load(
                u_ptr + offs_m[:, None] * stride_um + offs_r[None, :] * stride_ur,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                v_ptr + offs_r[:, None] * stride_vr + offs_n[None, :] * stride_vn,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if LORA_FP32:
                lora_acc = tl.dot(
                    u.to(tl.float32), v.to(tl.float32), lora_acc,
                    input_precision="ieee", out_dtype=tl.float32,
                )
            else:
                lora_acc = tl.dot(u, v, lora_acc, out_dtype=tl.float32)
        out = out + lora_acc * lora_scale

    c_bp = tl.make_block_ptr(
        base=c_ptr, shape=(M, N), strides=(N, 1),
        offsets=(pid_m * BM, pid_n * BN), block_shape=(BM, BN), order=(1, 0),
    )
    if N_EVEN:
        tl.store(c_bp, out.to(c_ptr.type.element_ty), boundary_check=(0,))
    else:
        tl.store(c_bp, out.to(c_ptr.type.element_ty), boundary_check=(0, 1))


def sm89_int8_mm(
    a: torch.Tensor,
    b_col: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Zero-autotune SM89 INT8 GEMM for col-major `b_col` (stride=(1, K))."""
    return sm89_int8_mm_lora(a, b_col, sa, sb, None, None, 1.0, out_dtype=out_dtype)


def sm89_int8_mm_lora(
    a: torch.Tensor,
    b_col: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    u: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """SM89 INT8 GEMM with optional fused FP32-accumulated LoRA epilogue `+ lora_scale * (u @ v)`."""
    if not a.is_contiguous():
        a = a.contiguous()
    M, K = a.shape
    N = b_col.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    if M == 0 or N == 0:
        return c
    has_lora = u is not None and v is not None and lora_scale != 0.0
    if K == 0:
        if has_lora:
            return (torch.mm(u.float(), v.float()) * float(lora_scale)).to(out_dtype)
        return c.zero_()
    assert b_col.stride(0) == 1 and b_col.stride(1) == K, (
        f"sm89_int8_mm_lora requires col-major b (stride=(1, {K})), got {b_col.stride()}"
    )
    _require_triton()
    BM, BN, BK, GM, nw, ns = _select_gemm_cfg(M, N, K)
    R = int(u.shape[1]) if has_lora else 16
    lora_fp32 = has_lora and (u.dtype == torch.float32 or v.dtype == torch.float32)
    BR = 16 if (lora_fp32 or R <= 16) else 32
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _sm89_int8_mm_lora_kernel[grid](
        a, b_col, c, sa, sb,
        u if has_lora else a,
        v if has_lora else a,
        M, N, K,
        R=R,
        stride_um=u.stride(0) if has_lora else 0,
        stride_ur=u.stride(1) if has_lora else 0,
        stride_vr=v.stride(0) if has_lora else 0,
        stride_vn=v.stride(1) if has_lora else 0,
        lora_scale=float(lora_scale),
        SA_SCALAR=(sa.numel() == 1),
        SB_SCALAR=(sb.numel() == 1),
        HAS_LORA=has_lora,
        LORA_FP32=lora_fp32,
        K_EVEN=(K % BK == 0),
        N_EVEN=(N % BN == 0),
        BM=BM, BN=BN, BK=BK, BR=BR, GM=GM,
        num_warps=nw, num_stages=ns,
    )
    return c


@_triton_jit
def _sm89_qkv_fwd_lora_kernel(
    a_ptr, sa_ptr,
    wq_ptr, wk_ptr, wv_ptr,
    sq_ptr, sk_ptr, sv_ptr,
    hq_ptr, hk_ptr, hv_ptr,
    bq_ptr, bk_ptr, bv_ptr,
    oq_ptr, ok_ptr, ov_ptr,
    M,
    N_EACH: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    stride_hm,
    scale_q, scale_k, scale_v,
    HAS_LORA: tl.constexpr,
    LORA_FP32: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n_each = tl.cdiv(N_EACH, BN)
    num_pid_n = 3 * num_pid_n_each
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n_global = (pid % num_pid_in_group) // group_size_m

    which = pid_n_global // num_pid_n_each
    pid_n = pid_n_global % num_pid_n_each

    w_ptr = tl.where(which == 0, wq_ptr, tl.where(which == 1, wk_ptr, wv_ptr))
    sb_ptr = tl.where(which == 0, sq_ptr, tl.where(which == 1, sk_ptr, sv_ptr))
    o_ptr = tl.where(which == 0, oq_ptr, tl.where(which == 1, ok_ptr, ov_ptr))

    a_bp = tl.make_block_ptr(
        base=a_ptr, shape=(M, K), strides=(K, 1),
        offsets=(pid_m * BM, 0), block_shape=(BM, BK), order=(1, 0),
    )
    b_bp = tl.make_block_ptr(
        base=w_ptr, shape=(K, N_EACH), strides=(1, K),
        offsets=(0, pid_n * BN), block_shape=(BK, BN), order=(0, 1),
    )

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in tl.range(0, K // BK):
        a = tl.load(a_bp, boundary_check=(0,))
        b = tl.load(b_bp, boundary_check=(1,))
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))

    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N_EACH

    sa = tl.load(sa_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    sb = tl.load(sb_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    out = (acc.to(tl.float32) * sa) * sb

    if HAS_LORA:
        h_ptr = tl.where(which == 0, hq_ptr, tl.where(which == 1, hk_ptr, hv_ptr))
        lb_ptr = tl.where(which == 0, bq_ptr, tl.where(which == 1, bk_ptr, bv_ptr))
        lscale = tl.where(which == 0, scale_q, tl.where(which == 1, scale_k, scale_v))
        lora_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for rk in tl.range(0, R, BR):
            offs_r = (rk + tl.arange(0, BR)).to(tl.int64)
            r_mask = offs_r < R
            h = tl.load(
                h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            bt = tl.load(
                lb_ptr + offs_n[None, :] * R + offs_r[:, None],
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if LORA_FP32:
                lora_acc = tl.dot(
                    h.to(tl.float32), bt.to(tl.float32), lora_acc,
                    input_precision="ieee", out_dtype=tl.float32,
                )
            else:
                lora_acc = tl.dot(h, bt, lora_acc, out_dtype=tl.float32)
        out = out + lora_acc * lscale

    o_bp = tl.make_block_ptr(
        base=o_ptr, shape=(M, N_EACH), strides=(N_EACH, 1),
        offsets=(pid_m * BM, pid_n * BN), block_shape=(BM, BN), order=(1, 0),
    )
    tl.store(o_bp, out.to(o_ptr.type.element_ty), boundary_check=(0, 1))


def sm89_qkv_fwd_lora(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    wq: torch.Tensor, sq: torch.Tensor,
    wk: torch.Tensor, sk: torch.Tensor,
    wv: torch.Tensor, sv: torch.Tensor,
    hq: torch.Tensor | None = None, bq: torch.Tensor | None = None, scale_q: float = 0.0,
    hk: torch.Tensor | None = None, bk: torch.Tensor | None = None, scale_k: float = 0.0,
    hv: torch.Tensor | None = None, bv: torch.Tensor | None = None, scale_v: float = 0.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch pointer-switched QKV INT8 GEMM (+ optional LoRA epilogue)."""
    if x_q.ndim != 2:
        raise ValueError(f"sm89_qkv_fwd_lora expects 2D x_q, got shape {tuple(x_q.shape)}")
    if not x_q.is_contiguous():
        x_q = x_q.contiguous()
    M, K = x_q.shape
    if K <= 0 or K % 64 != 0:
        raise ValueError(f"sm89_qkv_fwd_lora requires positive K divisible by 64, got {K}")
    if wq.ndim != 2 or wq.shape != wk.shape or wq.shape != wv.shape or wq.shape[1] != K:
        raise ValueError(
            f"sm89_qkv_fwd_lora requires matching 2D Q/K/V weights with in_features={K}, "
            f"got {tuple(wq.shape)}, {tuple(wk.shape)}, {tuple(wv.shape)}"
        )
    if not wq.is_contiguous():
        wq = wq.contiguous()
    if not wk.is_contiguous():
        wk = wk.contiguous()
    if not wv.is_contiguous():
        wv = wv.contiguous()
    N_EACH = wq.shape[0]
    x_s = x_s.reshape(-1).contiguous()
    sq = sq.reshape(-1).contiguous()
    sk = sk.reshape(-1).contiguous()
    sv = sv.reshape(-1).contiguous()
    if x_s.numel() != M:
        raise ValueError(f"sm89_qkv_fwd_lora expects x_s.numel()=={M}, got {x_s.numel()}")
    if sq.numel() != N_EACH or sk.numel() != N_EACH or sv.numel() != N_EACH:
        raise ValueError(
            f"sm89_qkv_fwd_lora expects per-channel scales of length {N_EACH}, "
            f"got {sq.numel()}, {sk.numel()}, {sv.numel()}"
        )
    lora_tensors = (hq, bq, hk, bk, hv, bv)
    has_lora = any(t is not None for t in lora_tensors)
    if has_lora and not all(t is not None for t in lora_tensors):
        raise ValueError("sm89_qkv_fwd_lora requires all 6 LoRA tensors (hq, bq, hk, bk, hv, bv) or none")
    if has_lora:
        if hq.ndim != 2 or hq.shape != hk.shape or hq.shape != hv.shape or hq.shape[0] != M:
            raise ValueError(
                f"sm89_qkv_fwd_lora expects matching 2D hq/hk/hv with M={M}, "
                f"got {tuple(hq.shape)}, {tuple(hk.shape)}, {tuple(hv.shape)}"
            )
        R = int(hq.shape[1])
        if bq.ndim != 2 or bq.shape != bk.shape or bq.shape != bv.shape or bq.shape != (N_EACH, R):
            raise ValueError(
                f"sm89_qkv_fwd_lora expects matching 2D bq/bk/bv of shape ({N_EACH}, {R}), "
                f"got {tuple(bq.shape)}, {tuple(bk.shape)}, {tuple(bv.shape)}"
            )
        if not (hq.dtype == hk.dtype == hv.dtype and bq.dtype == bk.dtype == bv.dtype):
            raise ValueError("sm89_qkv_fwd_lora requires matching LoRA dtypes across Q/K/V")
        if not (hq.stride(1) == hk.stride(1) == hv.stride(1) == 1 and hq.stride(0) == hk.stride(0) == hv.stride(0)):
            hq, hk, hv = hq.contiguous(), hk.contiguous(), hv.contiguous()
        if not bq.is_contiguous():
            bq = bq.contiguous()
        if not bk.is_contiguous():
            bk = bk.contiguous()
        if not bv.is_contiguous():
            bv = bv.contiguous()
    else:
        R = 16
    oq = torch.empty((M, N_EACH), device=x_q.device, dtype=out_dtype)
    ok = torch.empty((M, N_EACH), device=x_q.device, dtype=out_dtype)
    ov = torch.empty((M, N_EACH), device=x_q.device, dtype=out_dtype)
    if M == 0 or N_EACH == 0:
        return oq, ok, ov
    _require_triton()
    lora_fp32 = has_lora and (hq.dtype == torch.float32 or bq.dtype == torch.float32)
    BR = 16 if (lora_fp32 or R <= 16) else 32
    if M <= 512 or N_EACH < 128 or K < 128:
        BM, BN, BK, GM, nw, ns = 64, 64, 64, 8, 4, 4
    else:
        BM, BN, BK, GM, nw, ns = 128, 128, 64, 8, 4, 4
    grid = (triton.cdiv(M, BM) * 3 * triton.cdiv(N_EACH, BN),)
    _sm89_qkv_fwd_lora_kernel[grid](
        x_q, x_s,
        wq, wk, wv,
        sq, sk, sv,
        hq if has_lora else x_q,
        hk if has_lora else x_q,
        hv if has_lora else x_q,
        bq if has_lora else x_q,
        bk if has_lora else x_q,
        bv if has_lora else x_q,
        oq, ok, ov,
        M, N_EACH=N_EACH, K=K, R=R,
        stride_hm=hq.stride(0) if has_lora else 0,
        scale_q=float(scale_q), scale_k=float(scale_k), scale_v=float(scale_v),
        HAS_LORA=has_lora, LORA_FP32=lora_fp32,
        BM=BM, BN=BN, BK=BK, BR=BR, GM=GM,
        num_warps=nw, num_stages=ns,
    )
    return oq, ok, ov


@_triton_jit
def _sm89_qkv_bwd_lora_kernel(
    gq_ptr, rsq_ptr, wqt_ptr,
    gk_ptr, rsk_ptr, wkt_ptr,
    gv_ptr, rsv_ptr, wvt_ptr,
    dh_ptr, a_ptr,
    dx_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    R3: tl.constexpr,
    HAS_LORA: tl.constexpr,
    LORA_FP32: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # Q
    a_bp = tl.make_block_ptr(gq_ptr, (M, K), (K, 1), (pid_m * BM, 0), (BM, BK), (1, 0))
    b_bp = tl.make_block_ptr(wqt_ptr, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in tl.range(0, K // BK):
        acc = tl.dot(tl.load(a_bp, boundary_check=(0,)), tl.load(b_bp, boundary_check=(1,)), acc, out_dtype=tl.int32)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rs = tl.load(rsq_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    out = acc.to(tl.float32) * rs

    # K
    a_bp = tl.make_block_ptr(gk_ptr, (M, K), (K, 1), (pid_m * BM, 0), (BM, BK), (1, 0))
    b_bp = tl.make_block_ptr(wkt_ptr, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in tl.range(0, K // BK):
        acc = tl.dot(tl.load(a_bp, boundary_check=(0,)), tl.load(b_bp, boundary_check=(1,)), acc, out_dtype=tl.int32)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rs = tl.load(rsk_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    out = out + acc.to(tl.float32) * rs

    # V
    a_bp = tl.make_block_ptr(gv_ptr, (M, K), (K, 1), (pid_m * BM, 0), (BM, BK), (1, 0))
    b_bp = tl.make_block_ptr(wvt_ptr, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in tl.range(0, K // BK):
        acc = tl.dot(tl.load(a_bp, boundary_check=(0,)), tl.load(b_bp, boundary_check=(1,)), acc, out_dtype=tl.int32)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rs = tl.load(rsv_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]
    out = out + acc.to(tl.float32) * rs

    if HAS_LORA:
        for rk in tl.range(0, R3, BR):
            offs_r = (rk + tl.arange(0, BR)).to(tl.int64)
            r_mask = offs_r < R3
            h = tl.load(
                dh_ptr + offs_m[:, None] * R3 + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            a = tl.load(
                a_ptr + offs_r[:, None] * N + offs_n[None, :],
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if LORA_FP32:
                out = tl.dot(
                    h.to(tl.float32), a.to(tl.float32), out,
                    input_precision="ieee", out_dtype=tl.float32,
                )
            else:
                out = tl.dot(h, a, out, out_dtype=tl.float32)

    dx_bp = tl.make_block_ptr(dx_ptr, (M, N), (N, 1), (pid_m * BM, pid_n * BN), (BM, BN), (1, 0))
    tl.store(dx_bp, out.to(dx_ptr.type.element_ty), boundary_check=(0, 1))


def sm89_qkv_bwd_lora(
    gq: torch.Tensor, rsq: torch.Tensor, wqt: torch.Tensor,
    gk: torch.Tensor, rsk: torch.Tensor, wkt: torch.Tensor,
    gv: torch.Tensor, rsv: torch.Tensor, wvt: torch.Tensor,
    dh_qkv: torch.Tensor | None = None,
    a_qkv: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Single-launch 3-GEMM + 3-LoRA QKV backward accumulating dX in FP32 registers."""
    if gq.ndim != 2 or gq.shape != gk.shape or gq.shape != gv.shape:
        raise ValueError(
            f"sm89_qkv_bwd_lora expects matching 2D gq/gk/gv, "
            f"got {tuple(gq.shape)}, {tuple(gk.shape)}, {tuple(gv.shape)}"
        )
    if not gq.is_contiguous():
        gq = gq.contiguous()
    if not gk.is_contiguous():
        gk = gk.contiguous()
    if not gv.is_contiguous():
        gv = gv.contiguous()
    M, K = gq.shape
    if K <= 0 or K % 64 != 0:
        raise ValueError(f"sm89_qkv_bwd_lora requires positive K divisible by 64, got {K}")
    if wqt.ndim != 2 or wqt.shape != wkt.shape or wqt.shape != wvt.shape or wqt.shape[0] != K:
        raise ValueError(
            f"sm89_qkv_bwd_lora expects matching 2D col-major weights ({K}, N), "
            f"got {tuple(wqt.shape)}, {tuple(wkt.shape)}, {tuple(wvt.shape)}"
        )
    N = wqt.shape[1]
    for name, wt in (("wqt", wqt), ("wkt", wkt), ("wvt", wvt)):
        if wt.stride(0) != 1 or wt.stride(1) != K:
            raise ValueError(
                f"sm89_qkv_bwd_lora requires col-major {name} with stride (1, {K}), got {wt.stride()}"
            )
    rsq = rsq.reshape(-1).contiguous()
    rsk = rsk.reshape(-1).contiguous()
    rsv = rsv.reshape(-1).contiguous()
    if rsq.numel() != M or rsk.numel() != M or rsv.numel() != M:
        raise ValueError(
            f"sm89_qkv_bwd_lora expects row scales of length {M}, "
            f"got {rsq.numel()}, {rsk.numel()}, {rsv.numel()}"
        )
    if (dh_qkv is None) != (a_qkv is None):
        raise ValueError("sm89_qkv_bwd_lora requires both dh_qkv and a_qkv or neither")
    has_lora = dh_qkv is not None and a_qkv is not None
    if has_lora:
        if not dh_qkv.is_contiguous():
            dh_qkv = dh_qkv.contiguous()
        if not a_qkv.is_contiguous():
            a_qkv = a_qkv.contiguous()
        if dh_qkv.ndim != 2 or a_qkv.ndim != 2 or dh_qkv.shape[0] != M or a_qkv.shape != (dh_qkv.shape[1], N):
            raise ValueError(
                f"sm89_qkv_bwd_lora expects dh_qkv ({M}, R3) and a_qkv (R3, {N}), "
                f"got {tuple(dh_qkv.shape)} and {tuple(a_qkv.shape)}"
            )
        R3 = int(dh_qkv.shape[1])
    else:
        R3 = 16
    dx = torch.empty((M, N), device=gq.device, dtype=out_dtype)
    if M == 0 or N == 0:
        return dx
    _require_triton()
    lora_fp32 = has_lora and (dh_qkv.dtype == torch.float32 or a_qkv.dtype == torch.float32)
    BR = 16
    if M <= 512 or N < 128 or K < 128:
        BM, BN, BK, GM, nw, ns = 64, 64, 64, 8, 4, 4
    else:
        BM, BN, BK, GM, nw, ns = 128, 128, 64, 8, 8, 4
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _sm89_qkv_bwd_lora_kernel[grid](
        gq, rsq, wqt,
        gk, rsk, wkt,
        gv, rsv, wvt,
        dh_qkv if has_lora else gq,
        a_qkv if has_lora else gq,
        dx,
        M, N=N, K=K, R3=R3,
        HAS_LORA=has_lora, LORA_FP32=lora_fp32,
        BM=BM, BN=BN, BK=BK, BR=BR, GM=GM,
        num_warps=nw, num_stages=ns,
    )
    return dx


@_triton_jit
def _situ_fwd_quant_kernel(
    ug_ptr, s_ptr, sq_ptr, sc_ptr,
    H,
    stride_ug, stride_s, stride_sq,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(ug_ptr + row * stride_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(ug_ptr + row * stride_ug + H + offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.sigmoid(g)
    u = 4.0 * tl.extra.cuda.libdevice.tanh(g * 0.25) * sg
    v = 25.0 * tl.extra.cuda.libdevice.tanh(h * 0.04)
    s_bf16 = (u * v).to(tl.bfloat16)
    tl.store(s_ptr + row * stride_s + offs, s_bf16, mask=mask)
    sf = s_bf16.to(tl.float32)
    amax = _amax_propagate_nan(sf, axis=0)
    scale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(sf * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
    tl.store(sq_ptr + row * stride_sq + offs, q, mask=mask)
    tl.store(sc_ptr + row, scale)


def sm89_situ_fwd_quant(up_gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass fused MOSS `_situ` forward (FP32 nonlinearities) + row-wise INT8 quantize."""
    if up_gate.ndim != 2:
        raise ValueError(f"sm89_situ_fwd_quant expects 2D tensor, got shape {tuple(up_gate.shape)}")
    M, K2 = up_gate.shape
    if K2 % 2 != 0:
        raise ValueError(f"sm89_situ_fwd_quant requires even last dimension, got {K2}")
    ug = up_gate if up_gate.is_contiguous() else up_gate.contiguous()
    H = K2 // 2
    if H > 16384:
        raise ValueError(f"sm89_situ_fwd_quant supports half-width <= 16384, got {H}")
    s = torch.empty((M, H), device=ug.device, dtype=ug.dtype)
    sq = torch.empty((M, H), device=ug.device, dtype=torch.int8)
    sc = torch.empty((M, 1), device=ug.device, dtype=torch.float32)
    if M == 0 or H == 0:
        if M > 0 and H == 0:
            sc.fill_(1e-12 / 127.0)
        return s, sq, sc
    _require_triton()
    BLOCK_H = max(64, triton.next_power_of_2(H))
    nw = 4 if BLOCK_H <= 4096 else 8
    _situ_fwd_quant_kernel[(M,)](
        ug, s, sq, sc, H,
        ug.stride(0), s.stride(0), sq.stride(0),
        BLOCK_H=BLOCK_H, num_warps=nw,
    )
    return s, sq, sc


@_triton_jit
def _situ_bwd_quant_kernel(
    ug_ptr, ds_ptr, ws_ptr,
    dug_ptr, gq_ptr, rsc_ptr,
    H,
    stride_ug, stride_ds, stride_dug, stride_gq,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(ug_ptr + row * stride_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(ug_ptr + row * stride_ug + H + offs, mask=mask, other=0.0).to(tl.float32)
    ds = tl.load(ds_ptr + row * stride_ds + offs, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * 0.25)
    sg = tl.sigmoid(g)
    u = 4.0 * tg * sg
    th = tl.extra.cuda.libdevice.tanh(h * 0.04)
    v = 25.0 * th

    dh = (ds * u * (1.0 - th * th)).to(tl.bfloat16)
    du_dg = (1.0 - tg * tg) * sg + u * (1.0 - sg)
    dg = (ds * v * du_dg).to(tl.bfloat16)

    tl.store(dug_ptr + row * stride_dug + offs, dh, mask=mask)
    tl.store(dug_ptr + row * stride_dug + H + offs, dg, mask=mask)

    ws_h = tl.load(ws_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ws_g = tl.load(ws_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
    sh = dh.to(tl.float32) * ws_h
    sg_scaled = dg.to(tl.float32) * ws_g
    amax = tl.maximum(
        _amax_propagate_nan(sh, axis=0),
        _amax_propagate_nan(sg_scaled, axis=0),
        propagate_nan=tl.PropagateNan.ALL,
    )
    rscale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    inv_r = 1.0 / rscale
    qh = tl.clamp(tl.extra.cuda.libdevice.rint(sh * inv_r), -127.0, 127.0).to(tl.int8)
    qg = tl.clamp(tl.extra.cuda.libdevice.rint(sg_scaled * inv_r), -127.0, 127.0).to(tl.int8)
    tl.store(gq_ptr + row * stride_gq + offs, qh, mask=mask)
    tl.store(gq_ptr + row * stride_gq + H + offs, qg, mask=mask)
    tl.store(rsc_ptr + row, rscale)


def sm89_situ_bwd_quant(
    up_gate: torch.Tensor,
    ds: torch.Tensor,
    w_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass fused MOSS `_situ` backward (FP32 intermediates) + scaled gradient INT8 quantize."""
    if up_gate.ndim != 2:
        raise ValueError(f"sm89_situ_bwd_quant expects 2D up_gate, got shape {tuple(up_gate.shape)}")
    M, K2 = up_gate.shape
    if K2 % 2 != 0:
        raise ValueError(f"sm89_situ_bwd_quant requires even last dimension, got {K2}")
    H = K2 // 2
    if H > 16384:
        raise ValueError(f"sm89_situ_bwd_quant supports half-width <= 16384, got {H}")
    if ds.shape != (M, H):
        raise ValueError(f"sm89_situ_bwd_quant expects ds shape ({M}, {H}), got {tuple(ds.shape)}")
    ug = up_gate if up_gate.is_contiguous() else up_gate.contiguous()
    ds_c = ds if ds.is_contiguous() else ds.contiguous()
    ws1 = w_scale.reshape(-1).contiguous()
    if ws1.numel() not in (1, K2):
        raise ValueError(
            f"sm89_situ_bwd_quant expects w_scale.numel() in (1, {K2}), "
            f"got {ws1.numel()} (shape {tuple(w_scale.shape)})"
        )
    if ws1.numel() == 1 and K2 > 0:
        ws1 = ws1.expand(K2).contiguous()
    dug = torch.empty((M, K2), device=ug.device, dtype=ug.dtype)
    gq = torch.empty((M, K2), device=ug.device, dtype=torch.int8)
    rsc = torch.empty((M, 1), device=ug.device, dtype=torch.float32)
    if M == 0 or H == 0:
        if M > 0 and H == 0:
            rsc.fill_(1e-12 / 127.0)
        return dug, gq, rsc
    _require_triton()
    BLOCK_H = max(64, triton.next_power_of_2(H))
    nw = 4 if BLOCK_H <= 4096 else 8
    _situ_bwd_quant_kernel[(M,)](
        ug, ds_c, ws1,
        dug, gq, rsc, H,
        ug.stride(0), ds_c.stride(0), dug.stride(0), gq.stride(0),
        BLOCK_H=BLOCK_H, num_warps=nw,
    )
    return dug, gq, rsc


# ============================================================================
# Compact AdaLN / RMSNorm / Residual-Gate Triton Kernels
# Avoids materializing [1, 6, M, D] (1.09 GiB at bs=7); indexes [B, 6, D] (258 KB) via sid[M].
# ============================================================================

@_triton_jit
def _rmsnorm_adaln_quant_fwd_kernel(
    x_ptr, nw_ptr, mod_ptr, sid_ptr,
    y_ptr, yq_ptr, ys_ptr, rstd_ptr,
    D: tl.constexpr,
    MOD_SHIFT_IDX: tl.constexpr,
    MOD_SCALE_IDX: tl.constexpr,
    stride_xm, stride_mod_b, stride_mod_slot,
    stride_ym, stride_yqm,
    DO_QUANT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + 1e-6)
    tl.store(rstd_ptr + row, rstd)

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(mod_ptr + sid * stride_mod_b + MOD_SHIFT_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    xn = (x * rstd).to(tl.bfloat16).to(tl.float32) * nw
    y_bf16 = (xn * (1.0 + sc) + sh).to(tl.bfloat16)
    tl.store(y_ptr + row * stride_ym + offs, y_bf16, mask=mask)

    if DO_QUANT:
        yf = y_bf16.to(tl.float32)
        amax = _amax_propagate_nan(yf, axis=0)
        scale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(yf * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(yq_ptr + row * stride_yqm + offs, q, mask=mask)
        tl.store(ys_ptr + row, scale)


@_triton_jit
def _res_gate_rmsnorm_adaln_quant_fwd_kernel(
    x_ptr, o_ptr, nw_ptr, mod_ptr, sid_ptr,
    x2_ptr, y_ptr, yq_ptr, ys_ptr, rstd_ptr,
    D: tl.constexpr,
    stride_xm, stride_om, stride_mod_b, stride_mod_slot,
    stride_x2m, stride_ym, stride_yqm,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(o_ptr + row * stride_om + offs, mask=mask, other=0.0).to(tl.float32)
    ga = tl.load(mod_ptr + sid * stride_mod_b + 2 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    x2_bf16 = (x + o * ga).to(tl.bfloat16)
    tl.store(x2_ptr + row * stride_x2m + offs, x2_bf16, mask=mask)

    x2 = x2_bf16.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x2 * x2, axis=0) * (1.0 / D) + 1e-6)
    tl.store(rstd_ptr + row, rstd)

    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(mod_ptr + sid * stride_mod_b + 3 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + sid * stride_mod_b + 4 * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    xn = (x2 * rstd).to(tl.bfloat16).to(tl.float32) * nw
    y_bf16 = (xn * (1.0 + sc) + sh).to(tl.bfloat16)
    tl.store(y_ptr + row * stride_ym + offs, y_bf16, mask=mask)

    yf = y_bf16.to(tl.float32)
    amax = _amax_propagate_nan(yf, axis=0)
    scale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(yf * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
    tl.store(yq_ptr + row * stride_yqm + offs, q, mask=mask)
    tl.store(ys_ptr + row, scale)


@_triton_jit
def _res_gate_fwd_kernel(
    x_ptr, d_ptr, mod_ptr, sid_ptr, out_ptr,
    D: tl.constexpr,
    MOD_GATE_IDX: tl.constexpr,
    stride_xm, stride_dm, stride_mod_b, stride_mod_slot, stride_om,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + row * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(mod_ptr + sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_om + offs, (x + d * g).to(tl.bfloat16), mask=mask)


@_triton_jit
def _gate_mul_quant_scaled_grad_kernel(
    dout_ptr, mod_ptr, sid_ptr, ws_ptr,
    dg_ptr, gq_ptr, rsc_ptr,
    D: tl.constexpr,
    MOD_GATE_IDX: tl.constexpr,
    stride_dm, stride_mod_b, stride_mod_slot, stride_dgm, stride_gqm,
    DO_QUANT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    dout = tl.load(dout_ptr + row * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(mod_ptr + sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
    dg_bf16 = (dout * gate).to(tl.bfloat16)
    tl.store(dg_ptr + row * stride_dgm + offs, dg_bf16, mask=mask)
    if DO_QUANT:
        ws = tl.load(ws_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gs = dg_bf16.to(tl.float32) * ws
        amax = _amax_propagate_nan(gs, axis=0)
        rscale = tl.maximum(amax, 1e-12, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(gs * (1.0 / rscale)), -127.0, 127.0).to(tl.int8)
        tl.store(gq_ptr + row * stride_gqm + offs, q, mask=mask)
        tl.store(rsc_ptr + row, rscale)


@_triton_jit
def _rmsnorm_adaln_bwd_kernel(
    x_ptr, dy_ptr, dx_res_ptr, nw_ptr, mod_ptr, sid_ptr, rstd_ptr,
    dx_out_ptr, do_out_ptr,
    D: tl.constexpr,
    MOD_SCALE_IDX: tl.constexpr,
    MOD_GATE_IDX: tl.constexpr,
    stride_xm, stride_dym, stride_dxrm, stride_mod_b, stride_mod_slot,
    stride_dxom, stride_dom,
    HAS_RES_GRAD: tl.constexpr,
    EMIT_GATED_DO: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sid = tl.load(sid_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dym + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(mod_ptr + sid * stride_mod_b + MOD_SCALE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)

    g = dy * (1.0 + sc) * nw
    c = tl.sum(g * x, axis=0) * (rstd * rstd * (1.0 / D))
    dx = (g - x * c) * rstd
    if HAS_RES_GRAD:
        dx_res = tl.load(dx_res_ptr + row * stride_dxrm + offs, mask=mask, other=0.0).to(tl.float32)
        dx = dx + dx_res
    dx_bf16 = dx.to(tl.bfloat16)
    tl.store(dx_out_ptr + row * stride_dxom + offs, dx_bf16, mask=mask)
    if EMIT_GATED_DO:
        ga = tl.load(mod_ptr + sid * stride_mod_b + MOD_GATE_IDX * stride_mod_slot + offs, mask=mask, other=0.0).to(tl.float32)
        do_bf16 = (dx_bf16.to(tl.float32) * ga).to(tl.bfloat16)
        tl.store(do_out_ptr + row * stride_dom + offs, do_bf16, mask=mask)


def sm89_rmsnorm_adaln_fwd(
    x: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    shift_idx: int, scale_idx: int, do_quant: bool = True,
):
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, D = x2.shape
    y = torch.empty((M, D), device=x2.device, dtype=x2.dtype)
    rstd = torch.empty((M,), device=x2.device, dtype=torch.float32)
    yq = torch.empty((M, D), device=x2.device, dtype=torch.int8) if do_quant else x2.new_empty((0,), dtype=torch.int8)
    ys = torch.empty((M, 1), device=x2.device, dtype=torch.float32) if do_quant else x2.new_empty((0,), dtype=torch.float32)
    if M == 0:
        return y, yq, ys, rstd
    _require_triton()
    BLOCK_D = max(64, triton.next_power_of_2(D))
    nw = 4 if BLOCK_D <= 4096 else 8
    _rmsnorm_adaln_quant_fwd_kernel[(M,)](
        x2, norm_w.contiguous(), mod_c, sid,
        y, yq if do_quant else y, ys if do_quant else rstd, rstd,
        D=D, MOD_SHIFT_IDX=shift_idx, MOD_SCALE_IDX=scale_idx,
        stride_xm=x2.stride(0), stride_mod_b=mod_c.stride(0), stride_mod_slot=mod_c.stride(1),
        stride_ym=y.stride(0), stride_yqm=yq.stride(0) if do_quant else 0,
        DO_QUANT=do_quant, BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return y, yq, ys, rstd


def sm89_res_gate_rmsnorm_adaln_quant_fwd(
    x: torch.Tensor, o_out: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
):
    x2_in = x.reshape(-1, x.shape[-1])
    o2 = o_out.reshape(-1, o_out.shape[-1])
    if not x2_in.is_contiguous():
        x2_in = x2_in.contiguous()
    if not o2.is_contiguous():
        o2 = o2.contiguous()
    M, D = x2_in.shape
    x2 = torch.empty((M, D), device=x2_in.device, dtype=x2_in.dtype)
    y = torch.empty((M, D), device=x2_in.device, dtype=x2_in.dtype)
    yq = torch.empty((M, D), device=x2_in.device, dtype=torch.int8)
    ys = torch.empty((M, 1), device=x2_in.device, dtype=torch.float32)
    rstd = torch.empty((M,), device=x2_in.device, dtype=torch.float32)
    if M == 0:
        return x2, y, yq, ys, rstd
    _require_triton()
    BLOCK_D = max(64, triton.next_power_of_2(D))
    nw = 4 if BLOCK_D <= 4096 else 8
    _res_gate_rmsnorm_adaln_quant_fwd_kernel[(M,)](
        x2_in, o2, norm_w.contiguous(), mod_c, sid,
        x2, y, yq, ys, rstd,
        D=D, stride_xm=x2_in.stride(0), stride_om=o2.stride(0),
        stride_mod_b=mod_c.stride(0), stride_mod_slot=mod_c.stride(1),
        stride_x2m=x2.stride(0), stride_ym=y.stride(0), stride_yqm=yq.stride(0),
        BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return x2, y, yq, ys, rstd


def sm89_res_gate_fwd(x: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int):
    x2 = x.reshape(-1, x.shape[-1])
    d2 = delta.reshape(-1, delta.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not d2.is_contiguous():
        d2 = d2.contiguous()
    M, D = x2.shape
    out = torch.empty((M, D), device=x2.device, dtype=x2.dtype)
    if M == 0:
        return out
    _require_triton()
    BLOCK_D = max(64, triton.next_power_of_2(D))
    nw = 4 if BLOCK_D <= 4096 else 8
    _res_gate_fwd_kernel[(M,)](
        x2, d2, mod_c, sid, out,
        D=D, MOD_GATE_IDX=gate_idx,
        stride_xm=x2.stride(0), stride_dm=d2.stride(0),
        stride_mod_b=mod_c.stride(0), stride_mod_slot=mod_c.stride(1),
        stride_om=out.stride(0),
        BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return out


def sm89_gate_mul_quant_scaled_grad(
    dout: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    w_scale: torch.Tensor | None, gate_idx: int,
):
    d2 = dout.reshape(-1, dout.shape[-1])
    if not d2.is_contiguous():
        d2 = d2.contiguous()
    M, D = d2.shape
    do_quant = w_scale is not None
    dg = torch.empty((M, D), device=d2.device, dtype=d2.dtype)
    gq = torch.empty((M, D), device=d2.device, dtype=torch.int8) if do_quant else d2.new_empty((0,), dtype=torch.int8)
    rsc = torch.empty((M, 1), device=d2.device, dtype=torch.float32) if do_quant else d2.new_empty((0,), dtype=torch.float32)
    if do_quant:
        ws1 = w_scale.reshape(-1).contiguous()
        if ws1.numel() not in (1, D):
            raise ValueError(
                f"sm89_gate_mul_quant_scaled_grad expects w_scale.numel() in (1, {D}), got {ws1.numel()}"
            )
        if ws1.numel() == 1 and D > 0:
            ws1 = ws1.expand(D).contiguous()
    else:
        ws1 = d2
    if M == 0:
        return dg, gq, rsc
    _require_triton()
    BLOCK_D = max(64, triton.next_power_of_2(D))
    nw = 4 if BLOCK_D <= 4096 else 8
    _gate_mul_quant_scaled_grad_kernel[(M,)](
        d2, mod_c, sid, ws1,
        dg, gq if do_quant else dg, rsc if do_quant else dg,
        D=D, MOD_GATE_IDX=gate_idx,
        stride_dm=d2.stride(0), stride_mod_b=mod_c.stride(0), stride_mod_slot=mod_c.stride(1),
        stride_dgm=dg.stride(0), stride_gqm=gq.stride(0) if do_quant else 0,
        DO_QUANT=do_quant, BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return dg, gq, rsc


def sm89_rmsnorm_adaln_bwd(
    x: torch.Tensor, dy: torch.Tensor, dx_res: torch.Tensor | None,
    norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, rstd: torch.Tensor,
    scale_idx: int, gate_idx: int = -1,
):
    x2 = x.reshape(-1, x.shape[-1])
    dy2 = dy.reshape(-1, dy.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not dy2.is_contiguous():
        dy2 = dy2.contiguous()
    has_res = dx_res is not None
    dxr2 = dx_res.reshape(-1, dx_res.shape[-1]).contiguous() if has_res else x2
    emit_do = gate_idx >= 0
    M, D = x2.shape
    dx_out = torch.empty((M, D), device=x2.device, dtype=x2.dtype)
    do_out = torch.empty((M, D), device=x2.device, dtype=x2.dtype) if emit_do else x2.new_empty((0,))
    if M == 0:
        return dx_out, do_out
    _require_triton()
    BLOCK_D = max(64, triton.next_power_of_2(D))
    nw = 4 if BLOCK_D <= 4096 else 8
    _rmsnorm_adaln_bwd_kernel[(M,)](
        x2, dy2, dxr2, norm_w.contiguous(), mod_c, sid, rstd,
        dx_out, do_out if emit_do else dx_out,
        D=D, MOD_SCALE_IDX=scale_idx, MOD_GATE_IDX=max(gate_idx, 0),
        stride_xm=x2.stride(0), stride_dym=dy2.stride(0),
        stride_dxrm=dxr2.stride(0) if has_res else 0,
        stride_mod_b=mod_c.stride(0), stride_mod_slot=mod_c.stride(1),
        stride_dxom=dx_out.stride(0), stride_dom=do_out.stride(0) if emit_do else 0,
        HAS_RES_GRAD=has_res, EMIT_GATED_DO=emit_do,
        BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return dx_out, do_out


# ============================================================================
# Compile-Safe Custom Operators + Autograd Functions
# ============================================================================

def _rotate_hadamard(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    from .frozen_matmul import _rotate
    return _rotate(x, hadamard=rotation)


# ---- 1. Single Fused FrozenINT8 + LoRA Linear ----

@torch.library.custom_op("bluflow::sm89_linear_lora_fwd", mutates_args=())
def _linear_lora_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.reshape(-1, x.shape[-1])
    x_lora = x2 if x2.dtype == lora_a.dtype else x2.to(lora_a.dtype)
    a_mat = lora_a if lora_a.is_contiguous() else lora_a.contiguous()
    b_mat = lora_b if lora_b.is_contiguous() else lora_b.contiguous()
    h = torch.mm(x_lora, a_mat.t())
    x_base = _rotate_hadamard(x2, rotation) if rotation is not None else x2
    x_q, x_s = sm89_quant_rowwise_int8(x_base)
    out = sm89_int8_mm_lora(
        x_q, weight.t(), x_s, scale.t(),
        h, b_mat.t(), scaling, out_dtype=x.dtype,
    )
    return out.view(*x.shape[:-1], weight.shape[0]), h


@_linear_lora_fwd_op.register_fake
def _linear_lora_fwd_fake(x, weight, scale, rotation, lora_a, lora_b, scaling):
    M = x.numel() // x.shape[-1]
    return (
        x.new_empty((*x.shape[:-1], weight.shape[0])),
        lora_a.new_empty((M, lora_a.shape[0])),
    )


@torch.library.custom_op("bluflow::sm89_linear_lora_bwd", mutates_args=())
def _linear_lora_bwd_op(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    need_dx: bool,
    need_da: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy2 = grad_out.reshape(-1, grad_out.shape[-1])
    dy_lora = dy2 if dy2.dtype == lora_b.dtype else dy2.to(lora_b.dtype)
    a_mat = lora_a if lora_a.is_contiguous() else lora_a.contiguous()
    b_mat = lora_b if lora_b.is_contiguous() else lora_b.contiguous()

    dh = None
    if need_dx or need_da:
        dh = torch.mm(dy_lora, b_mat)
        if scaling != 1.0:
            dh = dh * scaling

    if need_db:
        db = torch.mm(dy_lora.t(), h)
        if scaling != 1.0:
            db = db * scaling
    else:
        db = lora_b.new_empty((0,))

    if need_da:
        x2 = x.reshape(-1, x.shape[-1])
        x_lora = x2 if x2.dtype == lora_a.dtype else x2.to(lora_a.dtype)
        da = torch.mm(dh.t(), x_lora)
    else:
        da = lora_a.new_empty((0,))

    if need_dx:
        gq, rscale = sm89_quant_scaled_grad_int8(dy2, scale)
        wt = sm89_transpose_i8(weight)
        if rotation is None:
            dx = sm89_int8_mm_lora(
                gq, wt, rscale, _unit_scale(dy2.device),
                dh, a_mat, 1.0, out_dtype=grad_out.dtype,
            )
        else:
            dx_base = sm89_int8_mm(gq, wt, rscale, _unit_scale(dy2.device), out_dtype=grad_out.dtype)
            dx = _rotate_hadamard(dx_base, rotation) + torch.mm(dh, a_mat).to(grad_out.dtype)
        dx = dx.view(*grad_out.shape[:-1], weight.shape[1])
    else:
        dx = grad_out.new_empty((0,))

    return dx, da, db


@_linear_lora_bwd_op.register_fake
def _linear_lora_bwd_fake(
    grad_out, x, h, weight, scale, rotation, lora_a, lora_b, scaling, need_dx, need_da, need_db
):
    dx = grad_out.new_empty((*grad_out.shape[:-1], weight.shape[1])) if need_dx else grad_out.new_empty((0,))
    da = lora_a.new_empty(lora_a.shape) if need_da else lora_a.new_empty((0,))
    db = lora_b.new_empty(lora_b.shape) if need_db else lora_b.new_empty((0,))
    return dx, da, db


class _SM89FrozenLinearLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, lora_a, lora_b, scaling: float):
        out, h = _linear_lora_fwd_op(x, weight, scale, None, lora_a, lora_b, scaling)
        ctx.save_for_backward(x, h, weight, scale, lora_a, lora_b)
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, h, weight, scale, lora_a, lora_b = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]
        dx, da, db = _linear_lora_bwd_op(
            grad_out, x, h, weight, scale, None, lora_a, lora_b,
            ctx.scaling, need_dx, need_da, need_db,
        )
        return (
            dx if need_dx else None,
            None, None,
            da if need_da else None,
            db if need_db else None,
            None,
        )


class _SM89FrozenLinearLoraRotFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, rotation, lora_a, lora_b, scaling: float):
        out, h = _linear_lora_fwd_op(x, weight, scale, rotation, lora_a, lora_b, scaling)
        ctx.save_for_backward(x, h, weight, scale, rotation, lora_a, lora_b)
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, h, weight, scale, rotation, lora_a, lora_b = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[4]
        need_db = ctx.needs_input_grad[5]
        dx, da, db = _linear_lora_bwd_op(
            grad_out, x, h, weight, scale, rotation, lora_a, lora_b,
            ctx.scaling, need_dx, need_da, need_db,
        )
        return (
            dx if need_dx else None,
            None, None, None,
            da if need_da else None,
            db if need_db else None,
            None,
        )


# ---- 2. Single-Launch Fused QKV FrozenINT8 + LoRA ----

@torch.library.custom_op("bluflow::sm89_qkv_lora_fwd", mutates_args=())
def _qkv_lora_fwd_op(
    x: torch.Tensor,
    wq: torch.Tensor, sq: torch.Tensor,
    wk: torch.Tensor, sk: torch.Tensor,
    wv: torch.Tensor, sv: torch.Tensor,
    rotation: torch.Tensor | None,
    aq: torch.Tensor, bq: torch.Tensor, scale_q: float,
    ak: torch.Tensor, bk: torch.Tensor, scale_k: float,
    av: torch.Tensor, bv: torch.Tensor, scale_v: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x2 = x.reshape(-1, x.shape[-1])
    x_lora = x2 if x2.dtype == aq.dtype else x2.to(aq.dtype)
    a_qkv = torch.cat((aq, ak, av), dim=0)
    h_qkv = torch.mm(x_lora, a_qkv.t())
    R = aq.shape[0]
    hq, hk, hv = h_qkv.split(R, dim=-1)

    x_base = _rotate_hadamard(x2, rotation) if rotation is not None else x2
    x_q, x_s = sm89_quant_rowwise_int8(x_base)
    oq, ok, ov = sm89_qkv_fwd_lora(
        x_q, x_s,
        wq, sq, wk, sk, wv, sv,
        hq, bq if bq.is_contiguous() else bq.contiguous(), scale_q,
        hk, bk if bk.is_contiguous() else bk.contiguous(), scale_k,
        hv, bv if bv.is_contiguous() else bv.contiguous(), scale_v,
        out_dtype=x.dtype,
    )
    prefix = x.shape[:-1]
    return (
        oq.view(*prefix, wq.shape[0]),
        ok.view(*prefix, wk.shape[0]),
        ov.view(*prefix, wv.shape[0]),
        h_qkv,
    )


@_qkv_lora_fwd_op.register_fake
def _qkv_lora_fwd_fake(
    x, wq, sq, wk, sk, wv, sv, rotation,
    aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
):
    prefix = x.shape[:-1]
    M = x.numel() // x.shape[-1]
    return (
        x.new_empty((*prefix, wq.shape[0])),
        x.new_empty((*prefix, wk.shape[0])),
        x.new_empty((*prefix, wv.shape[0])),
        aq.new_empty((M, 3 * aq.shape[0])),
    )


@torch.library.custom_op("bluflow::sm89_qkv_lora_bwd", mutates_args=())
def _qkv_lora_bwd_op(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    x: torch.Tensor, h_qkv: torch.Tensor,
    wq: torch.Tensor, sq: torch.Tensor,
    wk: torch.Tensor, sk: torch.Tensor,
    wv: torch.Tensor, sv: torch.Tensor,
    rotation: torch.Tensor | None,
    aq: torch.Tensor, bq: torch.Tensor, scale_q: float,
    ak: torch.Tensor, bk: torch.Tensor, scale_k: float,
    av: torch.Tensor, bv: torch.Tensor, scale_v: float,
    need_dx: bool,
    need_daq: bool, need_dbq: bool,
    need_dak: bool, need_dbk: bool,
    need_dav: bool, need_dbv: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    gq2 = gq.reshape(-1, gq.shape[-1])
    gk2 = gk.reshape(-1, gk.shape[-1])
    gv2 = gv.reshape(-1, gv.shape[-1])
    R = aq.shape[0]
    hq, hk, hv = h_qkv.split(R, dim=-1)

    gq_l = gq2 if gq2.dtype == bq.dtype else gq2.to(bq.dtype)
    gk_l = gk2 if gk2.dtype == bk.dtype else gk2.to(bk.dtype)
    gv_l = gv2 if gv2.dtype == bv.dtype else gv2.to(bv.dtype)

    dhq = torch.mm(gq_l, bq) * scale_q if (need_dx or need_daq) else None
    dhk = torch.mm(gk_l, bk) * scale_k if (need_dx or need_dak) else None
    dhv = torch.mm(gv_l, bv) * scale_v if (need_dx or need_dav) else None

    dbq = torch.mm(gq_l.t(), hq) * scale_q if need_dbq else bq.new_empty((0,))
    dbk = torch.mm(gk_l.t(), hk) * scale_k if need_dbk else bk.new_empty((0,))
    dbv = torch.mm(gv_l.t(), hv) * scale_v if need_dbv else bv.new_empty((0,))

    if need_daq and need_dak and need_dav:
        x2 = x.reshape(-1, x.shape[-1])
        x_l = x2 if x2.dtype == aq.dtype else x2.to(aq.dtype)
        dh_qkv = torch.cat((dhq, dhk, dhv), dim=-1)
        da_qkv = torch.mm(dh_qkv.t(), x_l)
        daq, dak, dav = da_qkv.split(R, dim=0)
        daq, dak, dav = daq.clone(), dak.clone(), dav.clone()
    else:
        dh_qkv = torch.cat((dhq, dhk, dhv), dim=-1) if need_dx else None
        if need_daq or need_dak or need_dav:
            x2 = x.reshape(-1, x.shape[-1])
            x_l = x2 if x2.dtype == aq.dtype else x2.to(aq.dtype)
        daq = torch.mm(dhq.t(), x_l) if need_daq else aq.new_empty((0,))
        dak = torch.mm(dhk.t(), x_l) if need_dak else ak.new_empty((0,))
        dav = torch.mm(dhv.t(), x_l) if need_dav else av.new_empty((0,))

    if need_dx:
        gq_i, rsq = sm89_quant_scaled_grad_int8(gq2, sq)
        gk_i, rsk = sm89_quant_scaled_grad_int8(gk2, sk)
        gv_i, rsv = sm89_quant_scaled_grad_int8(gv2, sv)
        wqt = sm89_transpose_i8(wq)
        wkt = sm89_transpose_i8(wk)
        wvt = sm89_transpose_i8(wv)
        a_qkv = torch.cat((aq, ak, av), dim=0)
        if rotation is None:
            dx = sm89_qkv_bwd_lora(
                gq_i, rsq, wqt,
                gk_i, rsk, wkt,
                gv_i, rsv, wvt,
                dh_qkv, a_qkv, out_dtype=gq.dtype,
            )
        else:
            dx_base = sm89_qkv_bwd_lora(
                gq_i, rsq, wqt,
                gk_i, rsk, wkt,
                gv_i, rsv, wvt,
                None, None, out_dtype=gq.dtype,
            )
            dx = _rotate_hadamard(dx_base, rotation) + torch.mm(dh_qkv, a_qkv).to(gq.dtype)
        dx = dx.view(*gq.shape[:-1], wq.shape[1])
    else:
        dx = gq.new_empty((0,))

    return dx, daq, dbq, dak, dbk, dav, dbv


@_qkv_lora_bwd_op.register_fake
def _qkv_lora_bwd_fake(
    gq, gk, gv, x, h_qkv,
    wq, sq, wk, sk, wv, sv, rotation,
    aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
    need_dx, need_daq, need_dbq, need_dak, need_dbk, need_dav, need_dbv,
):
    return (
        gq.new_empty((*gq.shape[:-1], wq.shape[1])) if need_dx else gq.new_empty((0,)),
        aq.new_empty(aq.shape) if need_daq else aq.new_empty((0,)),
        bq.new_empty(bq.shape) if need_dbq else bq.new_empty((0,)),
        ak.new_empty(ak.shape) if need_dak else ak.new_empty((0,)),
        bk.new_empty(bk.shape) if need_dbk else bk.new_empty((0,)),
        av.new_empty(av.shape) if need_dav else av.new_empty((0,)),
        bv.new_empty(bv.shape) if need_dbv else bv.new_empty((0,)),
    )


class _SM89FrozenQKVLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x,
        wq, sq, wk, sk, wv, sv,
        aq, bq, scale_q: float,
        ak, bk, scale_k: float,
        av, bv, scale_v: float,
    ):
        oq, ok, ov, h_qkv = _qkv_lora_fwd_op(
            x, wq, sq, wk, sk, wv, sv, None,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
        )
        ctx.save_for_backward(x, h_qkv, wq, sq, wk, sk, wv, sv, aq, bq, ak, bk, av, bv)
        ctx.scales = (scale_q, scale_k, scale_v)
        return oq, ok, ov

    @staticmethod
    def backward(ctx, gq, gk, gv):
        x, h_qkv, wq, sq, wk, sk, wv, sv, aq, bq, ak, bk, av, bv = ctx.saved_tensors
        scale_q, scale_k, scale_v = ctx.scales
        ref = gq if gq is not None else (gk if gk is not None else gv)
        if ref is None:
            return (None,) * 16
        prefix = ref.shape[:-1]
        if gq is None:
            gq = ref.new_zeros((*prefix, wq.shape[0]))
        if gk is None:
            gk = ref.new_zeros((*prefix, wk.shape[0]))
        if gv is None:
            gv = ref.new_zeros((*prefix, wv.shape[0]))

        need = ctx.needs_input_grad
        dx, daq, dbq, dak, dbk, dav, dbv = _qkv_lora_bwd_op(
            gq, gk, gv, x, h_qkv,
            wq, sq, wk, sk, wv, sv, None,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
            need[0], need[7], need[8], need[10], need[11], need[13], need[14],
        )
        return (
            dx if need[0] else None,
            None, None, None, None, None, None,
            daq if need[7] else None, dbq if need[8] else None, None,
            dak if need[10] else None, dbk if need[11] else None, None,
            dav if need[13] else None, dbv if need[14] else None, None,
        )


class _SM89FrozenQKVLoraRotFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x,
        wq, sq, wk, sk, wv, sv, rotation,
        aq, bq, scale_q: float,
        ak, bk, scale_k: float,
        av, bv, scale_v: float,
    ):
        oq, ok, ov, h_qkv = _qkv_lora_fwd_op(
            x, wq, sq, wk, sk, wv, sv, rotation,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
        )
        ctx.save_for_backward(x, h_qkv, wq, sq, wk, sk, wv, sv, rotation, aq, bq, ak, bk, av, bv)
        ctx.scales = (scale_q, scale_k, scale_v)
        return oq, ok, ov

    @staticmethod
    def backward(ctx, gq, gk, gv):
        x, h_qkv, wq, sq, wk, sk, wv, sv, rotation, aq, bq, ak, bk, av, bv = ctx.saved_tensors
        scale_q, scale_k, scale_v = ctx.scales
        ref = gq if gq is not None else (gk if gk is not None else gv)
        if ref is None:
            return (None,) * 17
        prefix = ref.shape[:-1]
        if gq is None:
            gq = ref.new_zeros((*prefix, wq.shape[0]))
        if gk is None:
            gk = ref.new_zeros((*prefix, wk.shape[0]))
        if gv is None:
            gv = ref.new_zeros((*prefix, wv.shape[0]))

        need = ctx.needs_input_grad
        dx, daq, dbq, dak, dbk, dav, dbv = _qkv_lora_bwd_op(
            gq, gk, gv, x, h_qkv,
            wq, sq, wk, sk, wv, sv, rotation,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
            need[0], need[8], need[9], need[11], need[12], need[14], need[15],
        )
        return (
            dx if need[0] else None,
            None, None, None, None, None, None, None,
            daq if need[8] else None, dbq if need[9] else None, None,
            dak if need[11] else None, dbk if need[12] else None, None,
            dav if need[14] else None, dbv if need[15] else None, None,
        )


# ---- 3. Fused FFN (up_gate + _situ + down) FrozenINT8 + LoRA ----

@torch.library.custom_op("bluflow::sm89_ffn_lora_fwd", mutates_args=())
def _ffn_lora_fwd_op(
    y: torch.Tensor,
    w_ug: torch.Tensor, s_ug: torch.Tensor,
    a_ug: torch.Tensor, b_ug: torch.Tensor, scale_ug: float,
    w_dn: torch.Tensor, s_dn: torch.Tensor,
    a_dn: torch.Tensor, b_dn: torch.Tensor, scale_dn: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    y2 = y.reshape(-1, y.shape[-1])
    y_l = y2 if y2.dtype == a_ug.dtype else y2.to(a_ug.dtype)
    a_ug_c = a_ug if a_ug.is_contiguous() else a_ug.contiguous()
    b_ug_c = b_ug if b_ug.is_contiguous() else b_ug.contiguous()
    a_dn_c = a_dn if a_dn.is_contiguous() else a_dn.contiguous()
    b_dn_c = b_dn if b_dn.is_contiguous() else b_dn.contiguous()

    h_ug = torch.mm(y_l, a_ug_c.t())
    y_q, y_s = sm89_quant_rowwise_int8(y2)
    ug = sm89_int8_mm_lora(y_q, w_ug.t(), y_s, s_ug.t(), h_ug, b_ug_c.t(), scale_ug, out_dtype=y.dtype)

    s, s_q, s_s = sm89_situ_fwd_quant(ug)

    s_l = s if s.dtype == a_dn_c.dtype else s.to(a_dn_c.dtype)
    h_dn = torch.mm(s_l, a_dn_c.t())
    out = sm89_int8_mm_lora(s_q, w_dn.t(), s_s, s_dn.t(), h_dn, b_dn_c.t(), scale_dn, out_dtype=y.dtype)
    return out.view(*y.shape[:-1], w_dn.shape[0]), ug, s, h_ug, h_dn


@_ffn_lora_fwd_op.register_fake
def _ffn_lora_fwd_fake(y, w_ug, s_ug, a_ug, b_ug, scale_ug, w_dn, s_dn, a_dn, b_dn, scale_dn):
    M = y.numel() // y.shape[-1]
    return (
        y.new_empty((*y.shape[:-1], w_dn.shape[0])),
        y.new_empty((M, w_ug.shape[0])),
        y.new_empty((M, w_ug.shape[0] // 2)),
        a_ug.new_empty((M, a_ug.shape[0])),
        a_dn.new_empty((M, a_dn.shape[0])),
    )


@torch.library.custom_op("bluflow::sm89_ffn_lora_bwd", mutates_args=())
def _ffn_lora_bwd_op(
    grad_out: torch.Tensor,
    y: torch.Tensor,
    ug: torch.Tensor,
    s: torch.Tensor,
    h_ug: torch.Tensor,
    h_dn: torch.Tensor,
    w_ug: torch.Tensor, s_ug: torch.Tensor,
    a_ug: torch.Tensor, b_ug: torch.Tensor, scale_ug: float,
    w_dn: torch.Tensor, s_dn: torch.Tensor,
    a_dn: torch.Tensor, b_dn: torch.Tensor, scale_dn: float,
    need_dy: bool,
    need_da_ug: bool, need_db_ug: bool,
    need_da_dn: bool, need_db_dn: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dout2 = grad_out.reshape(-1, grad_out.shape[-1])
    a_ug_c = a_ug if a_ug.is_contiguous() else a_ug.contiguous()
    b_ug_c = b_ug if b_ug.is_contiguous() else b_ug.contiguous()
    a_dn_c = a_dn if a_dn.is_contiguous() else a_dn.contiguous()
    b_dn_c = b_dn if b_dn.is_contiguous() else b_dn.contiguous()

    # 1. ffn_down backward
    dout_l = dout2 if dout2.dtype == b_dn_c.dtype else dout2.to(b_dn_c.dtype)
    dh_dn = torch.mm(dout_l, b_dn_c)
    if scale_dn != 1.0:
        dh_dn = dh_dn * scale_dn
    if need_db_dn:
        db_dn = torch.mm(dout_l.t(), h_dn)
        if scale_dn != 1.0:
            db_dn = db_dn * scale_dn
    else:
        db_dn = b_dn.new_empty((0,))
    if need_da_dn:
        s_l = s if s.dtype == a_dn_c.dtype else s.to(a_dn_c.dtype)
        da_dn = torch.mm(dh_dn.t(), s_l)
    else:
        da_dn = a_dn.new_empty((0,))

    if not (need_dy or need_da_ug or need_db_ug):
        return (
            grad_out.new_empty((0,)),
            a_ug.new_empty((0,)), b_ug.new_empty((0,)),
            da_dn, db_dn,
        )

    dout_q, dout_rs = sm89_quant_scaled_grad_int8(dout2, s_dn)
    w_dn_t = sm89_transpose_i8(w_dn)
    ds = sm89_int8_mm_lora(
        dout_q, w_dn_t, dout_rs, _unit_scale(dout2.device),
        dh_dn, a_dn_c, 1.0, out_dtype=grad_out.dtype,
    )

    # 2. Fused _situ backward + scaled gradient quantize for up_gate
    d_ug, gq_ug, rsc_ug = sm89_situ_bwd_quant(ug, ds, s_ug)

    # 3. ffn_up_gate backward
    dug_l = d_ug if d_ug.dtype == b_ug_c.dtype else d_ug.to(b_ug_c.dtype)
    dh_ug = None
    if need_dy or need_da_ug:
        dh_ug = torch.mm(dug_l, b_ug_c)
        if scale_ug != 1.0:
            dh_ug = dh_ug * scale_ug
    if need_db_ug:
        db_ug = torch.mm(dug_l.t(), h_ug)
        if scale_ug != 1.0:
            db_ug = db_ug * scale_ug
    else:
        db_ug = b_ug.new_empty((0,))
    if need_da_ug:
        y2 = y.reshape(-1, y.shape[-1])
        y_l = y2 if y2.dtype == a_ug_c.dtype else y2.to(a_ug_c.dtype)
        da_ug = torch.mm(dh_ug.t(), y_l)
    else:
        da_ug = a_ug.new_empty((0,))
    if need_dy:
        w_ug_t = sm89_transpose_i8(w_ug)
        dy = sm89_int8_mm_lora(
            gq_ug, w_ug_t, rsc_ug, _unit_scale(dout2.device),
            dh_ug, a_ug_c, 1.0, out_dtype=grad_out.dtype,
        )
        dy = dy.view(*grad_out.shape[:-1], w_ug.shape[1])
    else:
        dy = grad_out.new_empty((0,))

    return dy, da_ug, db_ug, da_dn, db_dn


@_ffn_lora_bwd_op.register_fake
def _ffn_lora_bwd_fake(
    grad_out, y, ug, s, h_ug, h_dn,
    w_ug, s_ug, a_ug, b_ug, scale_ug,
    w_dn, s_dn, a_dn, b_dn, scale_dn,
    need_dy, need_da_ug, need_db_ug, need_da_dn, need_db_dn,
):
    return (
        grad_out.new_empty((*grad_out.shape[:-1], w_ug.shape[1])) if need_dy else grad_out.new_empty((0,)),
        a_ug.new_empty(a_ug.shape) if need_da_ug else a_ug.new_empty((0,)),
        b_ug.new_empty(b_ug.shape) if need_db_ug else b_ug.new_empty((0,)),
        a_dn.new_empty(a_dn.shape) if need_da_dn else a_dn.new_empty((0,)),
        b_dn.new_empty(b_dn.shape) if need_db_dn else b_dn.new_empty((0,)),
    )


class _SM89FrozenFFNLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, y,
        w_ug, s_ug, a_ug, b_ug, scale_ug: float,
        w_dn, s_dn, a_dn, b_dn, scale_dn: float,
    ):
        out, ug, s, h_ug, h_dn = _ffn_lora_fwd_op(
            y, w_ug, s_ug, a_ug, b_ug, scale_ug,
            w_dn, s_dn, a_dn, b_dn, scale_dn,
        )
        ctx.save_for_backward(y, ug, s, h_ug, h_dn, w_ug, s_ug, a_ug, b_ug, w_dn, s_dn, a_dn, b_dn)
        ctx.scales = (scale_ug, scale_dn)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        y, ug, s, h_ug, h_dn, w_ug, s_ug, a_ug, b_ug, w_dn, s_dn, a_dn, b_dn = ctx.saved_tensors
        scale_ug, scale_dn = ctx.scales
        need = ctx.needs_input_grad
        dy, da_ug, db_ug, da_dn, db_dn = _ffn_lora_bwd_op(
            grad_out, y, ug, s, h_ug, h_dn,
            w_ug, s_ug, a_ug, b_ug, scale_ug,
            w_dn, s_dn, a_dn, b_dn, scale_dn,
            need[0], need[3], need[4], need[8], need[9],
        )
        return (
            dy if need[0] else None,
            None, None,
            da_ug if need[3] else None, db_ug if need[4] else None, None,
            None, None,
            da_dn if need[8] else None, db_dn if need[9] else None, None,
        )


# ============================================================================
# High-Level PEFT + FrozenINT8Linear Dispatchers
# ============================================================================

def _extract_single_peft_lora(mod):
    """Return `(base, lora_a_w, lora_b_w, scaling)` if `mod` is an eligible PEFT LoRA over FrozenINT8Linear."""
    from .frozen_matmul import FrozenINT8Linear

    base = getattr(mod, "base_layer", None)
    if (
        not isinstance(base, FrozenINT8Linear)
        or base.bias is not None
        or getattr(mod, "merged", False)
        or getattr(mod, "disable_adapters", False)
        or getattr(mod, "lora_variant", {})
        or not hasattr(mod, "lora_A")
        or not hasattr(mod, "lora_B")
    ):
        return None
    active = getattr(mod, "active_adapters", ())
    if len(active) != 1:
        return None
    name = active[0]
    if name not in mod.lora_A or name not in mod.lora_B:
        return None
    use_dora = getattr(mod, "use_dora", None)
    if isinstance(use_dora, dict) and use_dora.get(name, False):
        return None
    drop = mod.lora_dropout[name] if hasattr(mod, "lora_dropout") and name in mod.lora_dropout else None
    if drop is not None and not isinstance(drop, nn.Identity):
        if getattr(drop, "p", 0.0) > 0.0 and mod.training:
            return None
    la = mod.lora_A[name]
    lb = mod.lora_B[name]
    if getattr(la, "bias", None) is not None or getattr(lb, "bias", None) is not None:
        return None
    if la.weight.dtype not in (torch.bfloat16, torch.float32) or lb.weight.dtype != la.weight.dtype:
        return None
    if base.weight.shape[0] % 64 != 0 or base.weight.shape[1] % 64 != 0:
        return None
    return base, la.weight, lb.weight, float(mod.scaling[name])


def apply_sm89_frozen_linear(mod, x: torch.Tensor) -> torch.Tensor | None:
    """Fused SM89 FrozenINT8 + PEFT LoRA projection, or `None` to fall back."""
    parts = _extract_single_peft_lora(mod)
    if parts is None or x.dtype != torch.bfloat16 or not sm89_kernels_enabled(x.device):
        return None
    base, la_w, lb_w, scaling = parts
    if base._sdnq_rotation is None:
        return _SM89FrozenLinearLoraFn.apply(
            x, base.weight, base._sdnq_scale, la_w, lb_w, scaling
        )
    return _SM89FrozenLinearLoraRotFn.apply(
        x, base.weight, base._sdnq_scale, base._sdnq_rotation, la_w, lb_w, scaling
    )


def apply_sm89_frozen_qkv(mod_q, mod_k, mod_v, x: torch.Tensor):
    """Single-launch SM89 fused QKV FrozenINT8 + PEFT LoRA projection, or `None` to fall back."""
    pq = _extract_single_peft_lora(mod_q)
    pk = _extract_single_peft_lora(mod_k)
    pv = _extract_single_peft_lora(mod_v)
    if pq is None or pk is None or pv is None:
        return None
    if x.dtype != torch.bfloat16 or not sm89_kernels_enabled(x.device):
        return None
    bq, aq_w, bq_w, sq = pq
    bk, ak_w, bk_w, sk = pk
    bv, av_w, bv_w, sv = pv
    if bq.weight.shape != bk.weight.shape or bq.weight.shape != bv.weight.shape:
        return None
    if aq_w.shape != ak_w.shape or aq_w.shape != av_w.shape:
        return None
    if aq_w.dtype != ak_w.dtype or aq_w.dtype != av_w.dtype:
        return None
    rq, rk, rv = bq._sdnq_rotation, bk._sdnq_rotation, bv._sdnq_rotation
    if (rq is None) != (rk is None) or (rq is None) != (rv is None):
        return None
    if rq is not None and (rq.shape != rk.shape or rq.shape != rv.shape):
        return None
    if rq is None:
        return _SM89FrozenQKVLoraFn.apply(
            x,
            bq.weight, bq._sdnq_scale,
            bk.weight, bk._sdnq_scale,
            bv.weight, bv._sdnq_scale,
            aq_w, bq_w, sq,
            ak_w, bk_w, sk,
            av_w, bv_w, sv,
        )
    return _SM89FrozenQKVLoraRotFn.apply(
        x,
        bq.weight, bq._sdnq_scale,
        bk.weight, bk._sdnq_scale,
        bv.weight, bv._sdnq_scale,
        rq,
        aq_w, bq_w, sq,
        ak_w, bk_w, sk,
        av_w, bv_w, sv,
    )


def apply_sm89_frozen_ffn(up_gate_mod, down_mod, y: torch.Tensor) -> torch.Tensor | None:
    """Fused SM89 FrozenINT8 + LoRA FFN (`up_gate` -> `_situ` -> `down`), or `None` to fall back."""
    pug = _extract_single_peft_lora(up_gate_mod)
    pdn = _extract_single_peft_lora(down_mod)
    if pug is None or pdn is None:
        return None
    if y.dtype != torch.bfloat16 or not sm89_kernels_enabled(y.device):
        return None
    b_ug, a_ug, b_ug_w, s_ug = pug
    b_dn, a_dn, b_dn_w, s_dn = pdn
    # Fused _situ+quant requires unrotated inputs (fast preset); balanced falls through to apply_sm89_frozen_linear.
    if b_ug._sdnq_rotation is not None or b_dn._sdnq_rotation is not None:
        return None
    if b_ug.weight.shape[0] != 2 * b_dn.weight.shape[1]:
        return None
    if b_dn.weight.shape[1] > 16384:
        return None
    return _SM89FrozenFFNLoraFn.apply(
        y,
        b_ug.weight, b_ug._sdnq_scale, a_ug, b_ug_w, s_ug,
        b_dn.weight, b_dn._sdnq_scale, a_dn, b_dn_w, s_dn,
    )


# ---- 4. Compact AdaLN Standalone Ops (for BF16 / balanced blocks) ----

@torch.library.custom_op("bluflow::sm89_rmsnorm_adaln_fwd", mutates_args=())
def _rmsnorm_adaln_fwd_op(
    x: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    shift_idx: int, scale_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    y, _, _, rstd = sm89_rmsnorm_adaln_fwd(x, norm_w, mod_c, sid, shift_idx, scale_idx, do_quant=False)
    return y.view_as(x), rstd


@_rmsnorm_adaln_fwd_op.register_fake
def _rmsnorm_adaln_fwd_fake(x, norm_w, mod_c, sid, shift_idx, scale_idx):
    M = x.numel() // x.shape[-1]
    return x.new_empty(x.shape), x.new_empty((M,), dtype=torch.float32)


@torch.library.custom_op("bluflow::sm89_rmsnorm_adaln_bwd", mutates_args=())
def _rmsnorm_adaln_bwd_op(
    x: torch.Tensor, dy: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor,
    sid: torch.Tensor, rstd: torch.Tensor, scale_idx: int,
) -> torch.Tensor:
    dx, _ = sm89_rmsnorm_adaln_bwd(x, dy, None, norm_w, mod_c, sid, rstd, scale_idx, gate_idx=-1)
    return dx.view_as(x)


@_rmsnorm_adaln_bwd_op.register_fake
def _rmsnorm_adaln_bwd_fake(x, dy, norm_w, mod_c, sid, rstd, scale_idx):
    return x.new_empty(x.shape)


class _SM89RMSNormAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm_w, mod_c, sid, shift_idx: int, scale_idx: int):
        y, rstd = _rmsnorm_adaln_fwd_op(x, norm_w, mod_c, sid, shift_idx, scale_idx)
        ctx.save_for_backward(x, norm_w, mod_c, sid, rstd)
        ctx.scale_idx = scale_idx
        return y

    @staticmethod
    def backward(ctx, dy):
        x, norm_w, mod_c, sid, rstd = ctx.saved_tensors
        dx = _rmsnorm_adaln_bwd_op(x, dy, norm_w, mod_c, sid, rstd, ctx.scale_idx) if ctx.needs_input_grad[0] else None
        return dx, None, None, None, None, None


@torch.library.custom_op("bluflow::sm89_res_gate_fwd", mutates_args=())
def _res_gate_fwd_op(
    x: torch.Tensor, delta: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int,
) -> torch.Tensor:
    return sm89_res_gate_fwd(x, delta, mod_c, sid, gate_idx).view_as(x)


@_res_gate_fwd_op.register_fake
def _res_gate_fwd_fake(x, delta, mod_c, sid, gate_idx):
    return x.new_empty(x.shape)


@torch.library.custom_op("bluflow::sm89_gate_mul", mutates_args=())
def _gate_mul_op(
    dout: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor, gate_idx: int,
) -> torch.Tensor:
    dg, _, _ = sm89_gate_mul_quant_scaled_grad(dout, mod_c, sid, None, gate_idx)
    return dg.view_as(dout)


@_gate_mul_op.register_fake
def _gate_mul_fake(dout, mod_c, sid, gate_idx):
    return dout.new_empty(dout.shape)


class _SM89ResGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, mod_c, sid, gate_idx: int):
        out = _res_gate_fwd_op(x, delta, mod_c, sid, gate_idx)
        ctx.save_for_backward(mod_c, sid)
        ctx.gate_idx = gate_idx
        return out

    @staticmethod
    def backward(ctx, dout):
        mod_c, sid = ctx.saved_tensors
        dx = dout if ctx.needs_input_grad[0] else None
        dd = _gate_mul_op(dout, mod_c, sid, ctx.gate_idx) if ctx.needs_input_grad[1] else None
        return dx, dd, None, None, None


def apply_sm89_rmsnorm_adaln(x, norm_w, mod_c, sid, shift_idx: int, scale_idx: int) -> torch.Tensor:
    return _SM89RMSNormAdaLNFn.apply(x, norm_w, mod_c, sid, shift_idx, scale_idx)


def apply_sm89_res_gate(x, delta, mod_c, sid, gate_idx: int) -> torch.Tensor:
    return _SM89ResGateFn.apply(x, delta, mod_c, sid, gate_idx)


# ---- 5. Fused Compact AdaLN + QKV (eliminates separate norm1 + quant_rowwise!) ----

@torch.library.custom_op("bluflow::sm89_adaln_qkv_lora_fwd", mutates_args=())
def _adaln_qkv_lora_fwd_op(
    x: torch.Tensor, norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    wq: torch.Tensor, sq: torch.Tensor,
    wk: torch.Tensor, sk: torch.Tensor,
    wv: torch.Tensor, sv: torch.Tensor,
    aq: torch.Tensor, bq: torch.Tensor, scale_q: float,
    ak: torch.Tensor, bk: torch.Tensor, scale_k: float,
    av: torch.Tensor, bv: torch.Tensor, scale_v: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    y, y_q, y_s, rstd = sm89_rmsnorm_adaln_fwd(x, norm_w, mod_c, sid, 0, 1, do_quant=True)
    y_l = y if y.dtype == aq.dtype else y.to(aq.dtype)
    a_qkv = torch.cat((aq, ak, av), dim=0)
    h_qkv = torch.mm(y_l, a_qkv.t())
    R = aq.shape[0]
    hq, hk, hv = h_qkv.split(R, dim=-1)
    oq, ok, ov = sm89_qkv_fwd_lora(
        y_q, y_s, wq, sq, wk, sk, wv, sv,
        hq, bq if bq.is_contiguous() else bq.contiguous(), scale_q,
        hk, bk if bk.is_contiguous() else bk.contiguous(), scale_k,
        hv, bv if bv.is_contiguous() else bv.contiguous(), scale_v,
        out_dtype=x.dtype,
    )
    prefix = x.shape[:-1]
    return (
        oq.view(*prefix, wq.shape[0]),
        ok.view(*prefix, wk.shape[0]),
        ov.view(*prefix, wv.shape[0]),
        y, rstd, h_qkv,
    )


@_adaln_qkv_lora_fwd_op.register_fake
def _adaln_qkv_lora_fwd_fake(
    x, norm_w, mod_c, sid,
    wq, sq, wk, sk, wv, sv,
    aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
):
    prefix = x.shape[:-1]
    M = x.numel() // x.shape[-1]
    return (
        x.new_empty((*prefix, wq.shape[0])),
        x.new_empty((*prefix, wk.shape[0])),
        x.new_empty((*prefix, wv.shape[0])),
        x.new_empty((M, x.shape[-1])),
        x.new_empty((M,), dtype=torch.float32),
        aq.new_empty((M, 3 * aq.shape[0])),
    )


@torch.library.custom_op("bluflow::sm89_adaln_qkv_lora_bwd", mutates_args=())
def _adaln_qkv_lora_bwd_op(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    x: torch.Tensor, y: torch.Tensor, rstd: torch.Tensor, h_qkv: torch.Tensor,
    norm_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    wq: torch.Tensor, sq: torch.Tensor,
    wk: torch.Tensor, sk: torch.Tensor,
    wv: torch.Tensor, sv: torch.Tensor,
    aq: torch.Tensor, bq: torch.Tensor, scale_q: float,
    ak: torch.Tensor, bk: torch.Tensor, scale_k: float,
    av: torch.Tensor, bv: torch.Tensor, scale_v: float,
    need_dx: bool,
    need_daq: bool, need_dbq: bool,
    need_dak: bool, need_dbk: bool,
    need_dav: bool, need_dbv: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    dy, daq, dbq, dak, dbk, dav, dbv = _qkv_lora_bwd_op(
        gq, gk, gv, y, h_qkv,
        wq, sq, wk, sk, wv, sv, None,
        aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
        need_dx, need_daq, need_dbq, need_dak, need_dbk, need_dav, need_dbv,
    )
    if need_dx:
        dx, _ = sm89_rmsnorm_adaln_bwd(x, dy, None, norm_w, mod_c, sid, rstd, scale_idx=1, gate_idx=-1)
        dx = dx.view_as(x)
    else:
        dx = x.new_empty((0,))
    return dx, daq, dbq, dak, dbk, dav, dbv


@_adaln_qkv_lora_bwd_op.register_fake
def _adaln_qkv_lora_bwd_fake(
    gq, gk, gv, x, y, rstd, h_qkv, norm_w, mod_c, sid,
    wq, sq, wk, sk, wv, sv,
    aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
    need_dx, need_daq, need_dbq, need_dak, need_dbk, need_dav, need_dbv,
):
    return (
        x.new_empty(x.shape) if need_dx else x.new_empty((0,)),
        aq.new_empty(aq.shape) if need_daq else aq.new_empty((0,)),
        bq.new_empty(bq.shape) if need_dbq else bq.new_empty((0,)),
        ak.new_empty(ak.shape) if need_dak else ak.new_empty((0,)),
        bk.new_empty(bk.shape) if need_dbk else bk.new_empty((0,)),
        av.new_empty(av.shape) if need_dav else av.new_empty((0,)),
        bv.new_empty(bv.shape) if need_dbv else bv.new_empty((0,)),
    )


class _SM89AdalnQKVLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, norm_w, mod_c, sid,
        wq, sq, wk, sk, wv, sv,
        aq, bq, scale_q: float,
        ak, bk, scale_k: float,
        av, bv, scale_v: float,
    ):
        oq, ok, ov, y, rstd, h_qkv = _adaln_qkv_lora_fwd_op(
            x, norm_w, mod_c, sid, wq, sq, wk, sk, wv, sv,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
        )
        ctx.save_for_backward(x, y, rstd, h_qkv, norm_w, mod_c, sid, wq, sq, wk, sk, wv, sv, aq, bq, ak, bk, av, bv)
        ctx.scales = (scale_q, scale_k, scale_v)
        return oq, ok, ov

    @staticmethod
    def backward(ctx, gq, gk, gv):
        x, y, rstd, h_qkv, norm_w, mod_c, sid, wq, sq, wk, sk, wv, sv, aq, bq, ak, bk, av, bv = ctx.saved_tensors
        scale_q, scale_k, scale_v = ctx.scales
        ref = gq if gq is not None else (gk if gk is not None else gv)
        if ref is None:
            return (None,) * 19
        prefix = ref.shape[:-1]
        if gq is None:
            gq = ref.new_zeros((*prefix, wq.shape[0]))
        if gk is None:
            gk = ref.new_zeros((*prefix, wk.shape[0]))
        if gv is None:
            gv = ref.new_zeros((*prefix, wv.shape[0]))
        need = ctx.needs_input_grad
        dx, daq, dbq, dak, dbk, dav, dbv = _adaln_qkv_lora_bwd_op(
            gq, gk, gv, x, y, rstd, h_qkv, norm_w, mod_c, sid,
            wq, sq, wk, sk, wv, sv,
            aq, bq, scale_q, ak, bk, scale_k, av, bv, scale_v,
            need[0], need[10], need[11], need[13], need[14], need[16], need[17],
        )
        return (
            dx if need[0] else None,
            None, None, None,
            None, None, None, None, None, None,
            daq if need[10] else None, dbq if need[11] else None, None,
            dak if need[13] else None, dbk if need[14] else None, None,
            dav if need[16] else None, dbv if need[17] else None, None,
        )


# ---- 6. Fused Post-Attention Residual + AdaLN + FFN + Final Residual ----

@torch.library.custom_op("bluflow::sm89_post_attn_ffn_lora_fwd", mutates_args=())
def _post_attn_ffn_lora_fwd_op(
    x: torch.Tensor, o_out: torch.Tensor, norm2_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    w_ug: torch.Tensor, s_ug: torch.Tensor, a_ug: torch.Tensor, b_ug: torch.Tensor, scale_ug: float,
    w_dn: torch.Tensor, s_dn: torch.Tensor, a_dn: torch.Tensor, b_dn: torch.Tensor, scale_dn: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x2, y2, y2_q, y2_s, rstd2 = sm89_res_gate_rmsnorm_adaln_quant_fwd(x, o_out, norm2_w, mod_c, sid)
    a_ug_c = a_ug if a_ug.is_contiguous() else a_ug.contiguous()
    b_ug_c = b_ug if b_ug.is_contiguous() else b_ug.contiguous()
    a_dn_c = a_dn if a_dn.is_contiguous() else a_dn.contiguous()
    b_dn_c = b_dn if b_dn.is_contiguous() else b_dn.contiguous()

    y2_l = y2 if y2.dtype == a_ug_c.dtype else y2.to(a_ug_c.dtype)
    h_ug = torch.mm(y2_l, a_ug_c.t())
    ug = sm89_int8_mm_lora(y2_q, w_ug.t(), y2_s, s_ug.t(), h_ug, b_ug_c.t(), scale_ug, out_dtype=x.dtype)
    del y2_q, y2_s

    s, s_q, s_s = sm89_situ_fwd_quant(ug)

    s_l = s if s.dtype == a_dn_c.dtype else s.to(a_dn_c.dtype)
    h_dn = torch.mm(s_l, a_dn_c.t())
    ffn_out = sm89_int8_mm_lora(s_q, w_dn.t(), s_s, s_dn.t(), h_dn, b_dn_c.t(), scale_dn, out_dtype=x.dtype)
    del s_q, s_s

    x_out = sm89_res_gate_fwd(x2, ffn_out, mod_c, sid, gate_idx=5)
    return x_out.view_as(x), x2, y2, rstd2, ug, s, h_ug, h_dn


@_post_attn_ffn_lora_fwd_op.register_fake
def _post_attn_ffn_lora_fwd_fake(
    x, o_out, norm2_w, mod_c, sid,
    w_ug, s_ug, a_ug, b_ug, scale_ug,
    w_dn, s_dn, a_dn, b_dn, scale_dn,
):
    M = x.numel() // x.shape[-1]
    return (
        x.new_empty(x.shape),
        x.new_empty((M, x.shape[-1])),
        x.new_empty((M, x.shape[-1])),
        x.new_empty((M,), dtype=torch.float32),
        x.new_empty((M, w_ug.shape[0])),
        x.new_empty((M, w_ug.shape[0] // 2)),
        a_ug.new_empty((M, a_ug.shape[0])),
        a_dn.new_empty((M, a_dn.shape[0])),
    )


@torch.library.custom_op("bluflow::sm89_post_attn_ffn_lora_bwd", mutates_args=())
def _post_attn_ffn_lora_bwd_op(
    d_xout: torch.Tensor,
    x2: torch.Tensor, y2: torch.Tensor, rstd2: torch.Tensor,
    ug: torch.Tensor, s: torch.Tensor, h_ug: torch.Tensor, h_dn: torch.Tensor,
    norm2_w: torch.Tensor, mod_c: torch.Tensor, sid: torch.Tensor,
    w_ug: torch.Tensor, s_ug: torch.Tensor, a_ug: torch.Tensor, b_ug: torch.Tensor, scale_ug: float,
    w_dn: torch.Tensor, s_dn: torch.Tensor, a_dn: torch.Tensor, b_dn: torch.Tensor, scale_dn: float,
    need_dx: bool, need_do: bool,
    need_da_ug: bool, need_db_ug: bool,
    need_da_dn: bool, need_db_dn: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a_ug_c = a_ug if a_ug.is_contiguous() else a_ug.contiguous()
    b_ug_c = b_ug if b_ug.is_contiguous() else b_ug.contiguous()
    a_dn_c = a_dn if a_dn.is_contiguous() else a_dn.contiguous()
    b_dn_c = b_dn if b_dn.is_contiguous() else b_dn.contiguous()

    # 1. Fused d_ffn = d_xout * gate_f + scaled-grad INT8 quantize for ffn_down
    need_inner = need_dx or need_do or need_da_ug or need_db_ug
    d_ffn, d_ffn_q, d_ffn_rs = sm89_gate_mul_quant_scaled_grad(
        d_xout, mod_c, sid, s_dn if need_inner else None, gate_idx=5,
    )
    dffn_l = d_ffn if d_ffn.dtype == b_dn_c.dtype else d_ffn.to(b_dn_c.dtype)
    dh_dn = torch.mm(dffn_l, b_dn_c)
    if scale_dn != 1.0:
        dh_dn = dh_dn * scale_dn
    if need_db_dn:
        db_dn = torch.mm(dffn_l.t(), h_dn)
        if scale_dn != 1.0:
            db_dn = db_dn * scale_dn
    else:
        db_dn = b_dn.new_empty((0,))
    if need_da_dn:
        s_l = s if s.dtype == a_dn_c.dtype else s.to(a_dn_c.dtype)
        da_dn = torch.mm(dh_dn.t(), s_l)
    else:
        da_dn = a_dn.new_empty((0,))
    del d_ffn, dffn_l

    if not need_inner:
        return (
            d_xout.new_empty((0,)), d_xout.new_empty((0,)),
            a_ug.new_empty((0,)), b_ug.new_empty((0,)),
            da_dn, db_dn,
        )

    w_dn_t = sm89_transpose_i8(w_dn)
    ds = sm89_int8_mm_lora(
        d_ffn_q, w_dn_t, d_ffn_rs, _unit_scale(d_xout.device),
        dh_dn, a_dn_c, 1.0, out_dtype=d_xout.dtype,
    )
    del d_ffn_q, d_ffn_rs, w_dn_t, dh_dn

    # 2. Fused _situ backward + scaled-grad INT8 quantize for ffn_up_gate
    d_ug, gq_ug, rsc_ug = sm89_situ_bwd_quant(ug, ds, s_ug)
    del ds

    # 3. ffn_up_gate backward
    dug_l = d_ug if d_ug.dtype == b_ug_c.dtype else d_ug.to(b_ug_c.dtype)
    dh_ug = None
    if need_dx or need_do or need_da_ug:
        dh_ug = torch.mm(dug_l, b_ug_c)
        if scale_ug != 1.0:
            dh_ug = dh_ug * scale_ug
    if need_db_ug:
        db_ug = torch.mm(dug_l.t(), h_ug)
        if scale_ug != 1.0:
            db_ug = db_ug * scale_ug
    else:
        db_ug = b_ug.new_empty((0,))
    del d_ug, dug_l

    if need_da_ug:
        y2_l = y2 if y2.dtype == a_ug_c.dtype else y2.to(a_ug_c.dtype)
        da_ug = torch.mm(dh_ug.t(), y2_l)
    else:
        da_ug = a_ug.new_empty((0,))

    if need_dx or need_do:
        w_ug_t = sm89_transpose_i8(w_ug)
        dy2 = sm89_int8_mm_lora(
            gq_ug, w_ug_t, rsc_ug, _unit_scale(d_xout.device),
            dh_ug, a_ug_c, 1.0, out_dtype=d_xout.dtype,
        )
        del gq_ug, rsc_ug, w_ug_t, dh_ug
        # 4. Fused norm2_adaln_bwd + residual add + split d_o = dx2 * gate_a
        dx2, do_out = sm89_rmsnorm_adaln_bwd(
            x2, dy2, d_xout, norm2_w, mod_c, sid, rstd2,
            scale_idx=4, gate_idx=2 if need_do else -1,
        )
        dx = dx2.view_as(d_xout) if need_dx else d_xout.new_empty((0,))
        d_o = do_out.view_as(d_xout) if need_do else d_xout.new_empty((0,))
    else:
        dx = d_xout.new_empty((0,))
        d_o = d_xout.new_empty((0,))

    return dx, d_o, da_ug, db_ug, da_dn, db_dn


@_post_attn_ffn_lora_bwd_op.register_fake
def _post_attn_ffn_lora_bwd_fake(
    d_xout, x2, y2, rstd2, ug, s, h_ug, h_dn, norm2_w, mod_c, sid,
    w_ug, s_ug, a_ug, b_ug, scale_ug, w_dn, s_dn, a_dn, b_dn, scale_dn,
    need_dx, need_do, need_da_ug, need_db_ug, need_da_dn, need_db_dn,
):
    return (
        d_xout.new_empty(d_xout.shape) if need_dx else d_xout.new_empty((0,)),
        d_xout.new_empty(d_xout.shape) if need_do else d_xout.new_empty((0,)),
        a_ug.new_empty(a_ug.shape) if need_da_ug else a_ug.new_empty((0,)),
        b_ug.new_empty(b_ug.shape) if need_db_ug else b_ug.new_empty((0,)),
        a_dn.new_empty(a_dn.shape) if need_da_dn else a_dn.new_empty((0,)),
        b_dn.new_empty(b_dn.shape) if need_db_dn else b_dn.new_empty((0,)),
    )


class _SM89PostAttnFFNLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, o_out, norm2_w, mod_c, sid,
        w_ug, s_ug, a_ug, b_ug, scale_ug: float,
        w_dn, s_dn, a_dn, b_dn, scale_dn: float,
    ):
        x_out, x2, y2, rstd2, ug, s, h_ug, h_dn = _post_attn_ffn_lora_fwd_op(
            x, o_out, norm2_w, mod_c, sid,
            w_ug, s_ug, a_ug, b_ug, scale_ug,
            w_dn, s_dn, a_dn, b_dn, scale_dn,
        )
        ctx.save_for_backward(
            x2, y2, rstd2, ug, s, h_ug, h_dn, norm2_w, mod_c, sid,
            w_ug, s_ug, a_ug, b_ug, w_dn, s_dn, a_dn, b_dn,
        )
        ctx.scales = (scale_ug, scale_dn)
        return x_out

    @staticmethod
    def backward(ctx, d_xout):
        (
            x2, y2, rstd2, ug, s, h_ug, h_dn, norm2_w, mod_c, sid,
            w_ug, s_ug, a_ug, b_ug, w_dn, s_dn, a_dn, b_dn,
        ) = ctx.saved_tensors
        scale_ug, scale_dn = ctx.scales
        need = ctx.needs_input_grad
        dx, d_o, da_ug, db_ug, da_dn, db_dn = _post_attn_ffn_lora_bwd_op(
            d_xout, x2, y2, rstd2, ug, s, h_ug, h_dn, norm2_w, mod_c, sid,
            w_ug, s_ug, a_ug, b_ug, scale_ug,
            w_dn, s_dn, a_dn, b_dn, scale_dn,
            need[0], need[1], need[7], need[8], need[12], need[13],
        )
        return (
            dx if need[0] else None,
            d_o if need[1] else None,
            None, None, None,
            None, None,
            da_ug if need[7] else None, db_ug if need[8] else None, None,
            None, None,
            da_dn if need[12] else None, db_dn if need[13] else None, None,
        )


def apply_sm89_adaln_qkv(norm1_w, mod_q, mod_k, mod_v, x, mod_c, sid):
    """Fused compact norm1+adaln+quant + single-launch QKV LoRA, or `None` to fall back."""
    pq = _extract_single_peft_lora(mod_q)
    pk = _extract_single_peft_lora(mod_k)
    pv = _extract_single_peft_lora(mod_v)
    if pq is None or pk is None or pv is None:
        return None
    if x.dtype != torch.bfloat16 or not sm89_kernels_enabled(x.device):
        return None
    bq, aq_w, bq_w, sq = pq
    bk, ak_w, bk_w, sk = pk
    bv, av_w, bv_w, sv = pv
    if bq._sdnq_rotation is not None or bk._sdnq_rotation is not None or bv._sdnq_rotation is not None:
        return None
    if bq.weight.shape != bk.weight.shape or bq.weight.shape != bv.weight.shape:
        return None
    if aq_w.shape != ak_w.shape or aq_w.shape != av_w.shape:
        return None
    if aq_w.dtype != ak_w.dtype or aq_w.dtype != av_w.dtype:
        return None
    return _SM89AdalnQKVLoraFn.apply(
        x, norm1_w, mod_c, sid,
        bq.weight, bq._sdnq_scale,
        bk.weight, bk._sdnq_scale,
        bv.weight, bv._sdnq_scale,
        aq_w, bq_w, sq,
        ak_w, bk_w, sk,
        av_w, bv_w, sv,
    )


def apply_sm89_post_attn_ffn(norm2_w, up_gate_mod, down_mod, x, o_out, mod_c, sid) -> torch.Tensor | None:
    """Fused `x + o_out*gate_a -> norm2+adaln+quant -> FFN -> x2 + ffn_out*gate_f`, or `None`."""
    pug = _extract_single_peft_lora(up_gate_mod)
    pdn = _extract_single_peft_lora(down_mod)
    if pug is None or pdn is None:
        return None
    if x.dtype != torch.bfloat16 or not sm89_kernels_enabled(x.device):
        return None
    b_ug, a_ug, b_ug_w, s_ug = pug
    b_dn, a_dn, b_dn_w, s_dn = pdn
    if b_ug._sdnq_rotation is not None or b_dn._sdnq_rotation is not None:
        return None
    if b_ug.weight.shape[0] != 2 * b_dn.weight.shape[1]:
        return None
    if b_dn.weight.shape[1] > 16384:
        return None
    return _SM89PostAttnFFNLoraFn.apply(
        x, o_out, norm2_w, mod_c, sid,
        b_ug.weight, b_ug._sdnq_scale, a_ug, b_ug_w, s_ug,
        b_dn.weight, b_dn._sdnq_scale, a_dn, b_dn_w, s_dn,
    )


# ============================================================================
# Full Finetuning (`quant.mode="training"`, `use_quantized_matmul=True`)
# Zero-autotune dynamic-M/K SM89 INT8 forward, dX (no W dequant!), and dW.
# ============================================================================

@_triton_jit
def _colwise_amax_kernel(
    x_ptr, part_max_ptr,
    M, C,
    stride_xm,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_c = pid_c * BC + tl.arange(0, BC).to(tl.int64)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    mval = _amax_propagate_nan(x, axis=0)
    tl.store(part_max_ptr + pid_m * C + offs_c, mval, mask=offs_c < C)


@_triton_jit
def _colwise_quant_transpose_kernel(
    x_ptr, scale_ptr, qt_ptr,
    M, C,
    stride_xm, stride_qtc,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_c = pid_c * BC + tl.arange(0, BC).to(tl.int64)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + offs_c, mask=offs_c < C, other=1.0).to(tl.float32)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(x * (1.0 / sc[None, :])), -127.0, 127.0).to(tl.int8)
    qt_mask = (offs_c[:, None] < C) & (offs_m[None, :] < M)
    tl.store(qt_ptr + offs_c[:, None] * stride_qtc + offs_m[None, :], tl.trans(q), mask=qt_mask)


def sm89_colwise_quant_transpose_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(M, C)` along `M` and write transposed `(C, M)` contiguous INT8 + `(C, 1)` scale."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, C = x2.shape
    if M == 0 or C == 0:
        qt = torch.empty((C, M), device=x2.device, dtype=torch.int8)
        scale = torch.full((C, 1), 1e-12 / 127.0, device=x2.device, dtype=torch.float32)
        return qt, scale
    _require_triton()
    BM, BC = 128, 64
    num_m = triton.cdiv(M, BM)
    num_c = triton.cdiv(C, BC)
    part_max = torch.empty((num_m, C), device=x2.device, dtype=torch.float32)
    _colwise_amax_kernel[(num_m, num_c)](x2, part_max, M, C, x2.stride(0), BM=BM, BC=BC, num_warps=4)
    scale = (part_max.amax(dim=0).clamp(min=1e-12) * (1.0 / 127.0)).contiguous()
    qt = torch.empty((C, M), device=x2.device, dtype=torch.int8)
    _colwise_quant_transpose_kernel[(num_m, num_c)](
        x2, scale, qt, M, C, x2.stride(0), qt.stride(0), BM=BM, BC=BC, num_warps=4
    )
    return qt, scale.view(C, 1)


def sm89_dw_int8(grad: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute `dW = grad.T @ x` in INT8 with zero autotuning across dynamic token count `M`."""
    g2 = grad.reshape(-1, grad.shape[-1])
    x2 = x.reshape(-1, x.shape[-1])
    if g2.shape[0] != x2.shape[0]:
        raise ValueError(f"sm89_dw_int8 token count mismatch: {g2.shape[0]} vs {x2.shape[0]}")
    if g2.shape[0] == 0:
        return torch.zeros((g2.shape[1], x2.shape[1]), device=g2.device, dtype=grad.dtype)
    gq_t, gs = sm89_colwise_quant_transpose_int8(g2)
    xq_t, xs = sm89_colwise_quant_transpose_int8(x2)
    return sm89_int8_mm(gq_t, xq_t.t(), gs, xs.t(), out_dtype=grad.dtype)


@torch.library.custom_op("bluflow::sm89_train_int8_fwd", mutates_args=())
def _train_int8_fwd_op(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, hadamard: torch.Tensor | None,
) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    if hadamard is not None:
        x2 = _rotate_hadamard(x2, hadamard)
    x_q, x_s = sm89_quant_rowwise_int8(x2)
    return sm89_int8_mm(x_q, weight.t(), x_s, scale.t(), out_dtype=x.dtype).view(*x.shape[:-1], weight.shape[0])


@_train_int8_fwd_op.register_fake
def _train_int8_fwd_fake(x, weight, scale, hadamard):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("bluflow::sm89_train_int8_dx", mutates_args=())
def _train_int8_dx_op(
    grad: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, hadamard: torch.Tensor | None,
) -> torch.Tensor:
    g2 = grad.reshape(-1, grad.shape[-1])
    gq, rscale = sm89_quant_scaled_grad_int8(g2, scale)
    wt = sm89_transpose_i8(weight)
    dx = sm89_int8_mm(gq, wt, rscale, _unit_scale(g2.device), out_dtype=grad.dtype)
    if hadamard is not None:
        dx = _rotate_hadamard(dx, hadamard)
    return dx.view(*grad.shape[:-1], weight.shape[1])


@_train_int8_dx_op.register_fake
def _train_int8_dx_fake(grad, weight, scale, hadamard):
    return grad.new_empty((*grad.shape[:-1], weight.shape[1]))


@torch.library.custom_op("bluflow::sm89_train_int8_dw", mutates_args=())
def _train_int8_dw_op(
    grad: torch.Tensor, x: torch.Tensor, hadamard: torch.Tensor | None,
) -> torch.Tensor:
    g2 = grad.reshape(-1, grad.shape[-1])
    x2 = x.reshape(-1, x.shape[-1])
    if hadamard is not None:
        x2 = _rotate_hadamard(x2, hadamard)
    dw = sm89_dw_int8(g2, x2)
    if hadamard is not None:
        dw = _rotate_hadamard(dw, hadamard)
    return dw


@_train_int8_dw_op.register_fake
def _train_int8_dw_fake(grad, x, hadamard):
    return grad.new_empty((grad.shape[-1], x.shape[-1]))


def install_sm89_training_matmul() -> bool:
    """Install zero-autotune SM89 INT8 kernels into SDNQ's trainable INT8 linear path.

    Idempotent. At runtime checks `sm89_kernels_enabled(device)` so non-SM89 GPUs
    or `BLUFLOW_SM89_KERNELS=0` cleanly execute SDNQ's original implementation.
    """
    if not _HAS_TRITON:
        return False
    from sdnq.training.layers.linear.linear_int8 import linear_int8 as sdnq_l8

    if getattr(sdnq_l8.int8_matmul, "_bluflow_sm89_training", False):
        return True

    orig_fwd = sdnq_l8.int8_matmul
    orig_bwd = sdnq_l8.int8_matmul_backward

    def sm89_int8_matmul(
        input, weight, scale,
        bias=None, svd_up=None, svd_down=None, zero_point=None,
        hadamard=None, output_shape=None, do_input_reshape=True,
        do_transpose=True, use_sr=False,
    ):
        if (
            bias is None
            and svd_up is None
            and svd_down is None
            and zero_point is None
            and do_transpose
            and not use_sr
            and input.dtype == torch.bfloat16
            and weight.dtype == torch.int8
            and scale is not None
            and scale.numel() in (1, weight.shape[0])
            and weight.shape[0] % 64 == 0
            and weight.shape[1] % 64 == 0
            and sm89_kernels_enabled(input.device)
        ):
            out = _train_int8_fwd_op(input, weight, scale, hadamard)
            return out.view(output_shape) if output_shape is not None else out
        return orig_fwd(
            input, weight, scale,
            bias=bias, svd_up=svd_up, svd_down=svd_down, zero_point=zero_point,
            hadamard=hadamard, output_shape=output_shape, do_input_reshape=do_input_reshape,
            do_transpose=do_transpose, use_sr=use_sr,
        )

    def sm89_int8_matmul_backward(
        grad_output, input, weight, scale,
        svd_up=None, svd_down=None, zero_point=None, hadamard=None,
        input_shape=None, do_grad_input=True, do_grad_weight=True, do_grad_bias=True,
    ):
        if (
            svd_up is None
            and svd_down is None
            and zero_point is None
            and grad_output.dtype == torch.bfloat16
            and sm89_kernels_enabled(grad_output.device)
        ):
            can_dx = (
                not do_grad_input
                or (
                    weight is not None
                    and scale is not None
                    and weight.dtype == torch.int8
                    and weight.shape[0] % 64 == 0
                    and weight.shape[1] % 64 == 0
                    and scale.numel() == weight.shape[0]
                )
            )
            can_dw = (
                not do_grad_weight
                or (
                    input is not None
                    and input.dtype == torch.bfloat16
                    and grad_output.shape[-1] % 64 == 0
                    and input.shape[-1] % 64 == 0
                )
            )
            if can_dx and can_dw:
                grad_input = grad_weight = grad_bias = None
                if do_grad_input:
                    dx = _train_int8_dx_op(grad_output, weight, scale, hadamard)
                    target_shape = input_shape if input_shape is not None else input.shape
                    grad_input = dx.view(target_shape)
                if do_grad_weight:
                    grad_weight = _train_int8_dw_op(grad_output, input, hadamard)
                if do_grad_bias:
                    grad_bias = grad_output.flatten(0, -2).sum(dim=0)
                return grad_input, grad_weight, grad_bias
        return orig_bwd(
            grad_output, input, weight, scale,
            svd_up=svd_up, svd_down=svd_down, zero_point=zero_point, hadamard=hadamard,
            input_shape=input_shape, do_grad_input=do_grad_input,
            do_grad_weight=do_grad_weight, do_grad_bias=do_grad_bias,
        )

    sm89_int8_matmul._bluflow_sm89_training = True
    sm89_int8_matmul_backward._bluflow_sm89_training = True
    sdnq_l8.int8_matmul = sm89_int8_matmul
    sdnq_l8.int8_matmul_backward = sm89_int8_matmul_backward
    return True
