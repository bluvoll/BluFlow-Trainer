"""Universal CUDA/Triton kernels for exact zero-approximation Riemannion steps.

Designed for any CUDA GPU (SM 7.5+ T4/RTX 20xx/30xx/40xx/50xx, Linux & Windows)
with graceful fallback to pure-PyTorch batched execution on CPU or when Triton is
unavailable (or disabled via ``BLUFLOW_RIEMANNION_KERNELS=0``).

All arithmetic uses strict IEEE FP32 (``input_precision="ieee"``, ``sqrt_rn``,
``div_rn``) to preserve exact mathematical equivalence to reference ``Riemannion``.

Kernels provided:
1. ``triton_gather_grad_and_proj``: Single-pass pointer-array grad gather +
   gauge rescaling (``g_b -> Z_R`` or ``g_a^T -> Z_L``) fused with split-K
   inner products ``A_L^T @ Z_R`` and ``A_L^T @ mom_P``.
2. ``triton_transport_gs1``: Single-pass fused momentum vector transport +
   first Gram-Schmidt projection + split-K second-pass dot product.
3. ``triton_gs2_save_mom_gram``: Single-pass fused second Gram-Schmidt pass +
   in-place momentum factor update (``mom_P`` / ``mom_Q``) + raw Gram matrix
   ``U^T @ U`` + ``amax`` scale guard.
4. ``triton_cholqr_pass1_reorth_dot``: Single-pass ``Q1 = U @ inv_L1_scaled^T``
   fused with split-K basis inner product ``A_L^T @ Q1``.
5. ``triton_cholqr_reorth_gram2``: Single-pass ``Q1' = Q1 - A_L @ C_A`` fused
   with split-K second-pass Gram matrix ``(Q1')^T @ Q1'``.
6. ``triton_jacobi_svd``: Single-CTA-per-matrix one-sided Hestenes-Jacobi SVD
   on ``[B, N, N]`` (``N <= 128``) with zero CPU-GPU syncs and exact handling
   of ill-conditioned, rank-deficient, and zero matrices.
7. ``triton_update_basis_and_argmax``: Single-pass ``A_L_new = A_L @ U1 + Q1' @ U2``
   fused with exact tie-breaking column ``abs().argmax`` tracking.
8. ``triton_apply_sign_and_writeback``: Single-pass sign canonicalization +
   FP32 bucket state update + pointer-array balanced cast/writeback directly
   into ``lora_B`` / ``lora_A`` parameters.
9. ``triton_ts_xt_y`` / ``triton_ts_x_c``: General tall-skinny split-K inner
   product and right-multiply helpers (used by Nesterov and Step-1 init).
"""

from __future__ import annotations

import os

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
        raise RuntimeError("Triton is required for fused Riemannion CUDA kernels")

    return _unavail


def riemannion_kernels_enabled(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    flag = os.environ.get("BLUFLOW_RIEMANNION_KERNELS", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    return True


def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise ValueError(f"Unsupported Triton param dtype: {dtype}")


def _choose_split_m(B: int, M: int, RP: int) -> tuple[int, int]:
    BM = 64 if RP <= 32 else 32
    max_splits = max(1, (M + BM - 1) // BM)
    if M >= 8192:
        split_m = 16 if B < 128 else 8
    elif M >= 2048:
        split_m = 8 if B < 256 else 4
    elif M >= 512:
        split_m = 4
    else:
        split_m = 1
    return BM, min(split_m, max_splits)


# ============================================================================
# 1. Fused Grad Gather + Gauge Rescaling + Basis Projections (M_lr / T_L)
# ============================================================================


@_triton_jit
def _gather_grad_and_proj_kernel(
    ptrs_ptr,       # [B] int64 device pointers (0 -> zero grad)
    sigma_ptr,      # [B, R] fp32
    lscale_ptr,     # [B] fp32
    eps_ptr,        # [B] fp32
    basis_ptr,      # [B, M, R] fp32 (A_L or B_R)
    mom_ptr,        # [B, M, 2R] fp32 (mom_P or mom_Q; unused if not HAS_MOM)
    z_out_ptr,      # [B, M, R] fp32 (Z_R or Z_L)
    m_part_ptr,     # [B, SPLIT_M, R, R] fp32 partial basis^T @ Z
    t0_part_ptr,    # [B, SPLIT_M, R, R] fp32 partial basis^T @ mom[:, :, :R]
    t1_part_ptr,    # [B, SPLIT_M, R, R] fp32 partial basis^T @ mom[:, :, R:]
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
    DTYPE_CODE: tl.constexpr,     # 0=fp32, 1=bf16, 2=fp16
    TRANSPOSE_SRC: tl.constexpr,  # False: src [M, R] (g_b); True: src [R, M] (g_a)
    HAS_MOM: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R

    p_i64 = tl.load(ptrs_ptr + b)
    sig = tl.load(sigma_ptr + b * R + offs_r, mask=mr, other=0.0)
    lscale = tl.load(lscale_ptr + b)
    eps = tl.load(eps_ptr + b)
    denom = tl.sqrt_rn(tl.maximum(lscale * sig, 0.0))
    inv_tol = tl.maximum(eps, 1e-12)
    inv_s = tl.where(denom > inv_tol, tl.div_rn(1.0, tl.maximum(denom, inv_tol)), 0.0)

    basis_base = basis_ptr + b * (M * R)
    z_base = z_out_ptr + b * (M * R)
    mom_base = mom_ptr + b * (M * (2 * R))

    acc_m = tl.zeros((RP, RP), dtype=tl.float32)
    acc_t0 = tl.zeros((RP, RP), dtype=tl.float32)
    acc_t1 = tl.zeros((RP, RP), dtype=tl.float32)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        if p_i64 == 0:
            z = tl.zeros((BM, RP), dtype=tl.float32)
        else:
            if DTYPE_CODE == 0:
                src = p_i64.to(tl.pointer_type(tl.float32))
            elif DTYPE_CODE == 1:
                src = p_i64.to(tl.pointer_type(tl.bfloat16))
            else:
                src = p_i64.to(tl.pointer_type(tl.float16))

            if TRANSPOSE_SRC:
                raw = tl.load(
                    src + offs_r[:, None] * M + offs_m[None, :],
                    mask=mr[:, None] & mm[None, :],
                    other=0.0,
                ).to(tl.float32)
                z = tl.trans(raw) * inv_s[None, :]
            else:
                raw = tl.load(
                    src + offs_m[:, None] * R + offs_r[None, :],
                    mask=mask_mr,
                    other=0.0,
                ).to(tl.float32)
                z = raw * inv_s[None, :]

        tl.store(z_base + offs_m[:, None] * R + offs_r[None, :], z, mask=mask_mr)

        bas = tl.load(basis_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        bas_t = tl.trans(bas)
        acc_m = tl.dot(bas_t, z, acc_m, input_precision="ieee", out_dtype=tl.float32)

        if HAS_MOM:
            mp0 = tl.load(mom_base + offs_m[:, None] * (2 * R) + offs_r[None, :], mask=mask_mr, other=0.0)
            mp1 = tl.load(mom_base + offs_m[:, None] * (2 * R) + R + offs_r[None, :], mask=mask_mr, other=0.0)
            acc_t0 = tl.dot(bas_t, mp0, acc_t0, input_precision="ieee", out_dtype=tl.float32)
            acc_t1 = tl.dot(bas_t, mp1, acc_t1, input_precision="ieee", out_dtype=tl.float32)

    part_off = (b * SPLIT_M + sp) * (R * R)
    mask_rr = mr[:, None] & mr[None, :]
    tl.store(m_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_m, mask=mask_rr)
    if HAS_MOM:
        tl.store(t0_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_t0, mask=mask_rr)
        tl.store(t1_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_t1, mask=mask_rr)


def triton_gather_grad_and_proj(
    grad_ptrs: torch.Tensor,
    grad_dtype: torch.dtype,
    sigma: torch.Tensor,
    lora_scale: torch.Tensor,
    eps: torch.Tensor,
    basis: torch.Tensor,
    mom: torch.Tensor | None,
    z_out: torch.Tensor,
    *,
    transpose_src: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gather grads -> Z_R/Z_L and simultaneously compute basis^T @ Z and basis^T @ mom."""
    device = basis.device
    B, M, R = basis.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    has_mom = mom is not None
    with torch.cuda.device(device):
        if has_mom:
            # Pack M, T0, T1 into ONE tensor so we do ONE empty + ONE sum instead of 3!
            packed = torch.empty((3, B, SPLIT_M, R, R), device=device, dtype=torch.float32)
            m_part, t0_part, t1_part = packed[0], packed[1], packed[2]
        else:
            packed = torch.empty((1, B, SPLIT_M, R, R), device=device, dtype=torch.float32)
            m_part = t0_part = t1_part = packed[0]

        _gather_grad_and_proj_kernel[(B, SPLIT_M)](
            grad_ptrs,
            sigma,
            lora_scale,
            eps,
            basis,
            mom if has_mom else basis,
            z_out,
            m_part,
            t0_part,
            t1_part,
            M,
            R=R,
            RP=RP,
            BM=BM,
            SPLIT_M=SPLIT_M,
            DTYPE_CODE=_dtype_code(grad_dtype),
            TRANSPOSE_SRC=transpose_src,
            HAS_MOM=has_mom,
            num_warps=4,
            num_stages=2,
        )
        red = packed.sum(dim=2)
    if has_mom:
        return red[0], red[1], red[2]
    return red[0], None, None


# ============================================================================
# 2. Fused Momentum Transport + GS Pass 1 + GS Pass 2 Dot Product
# ============================================================================


@_triton_jit
def _transport_gs1_kernel(
    z_ptr,          # [B, M, R] fp32 (in-place: Z -> u)
    basis_ptr,      # [B, M, R] fp32
    mom_ptr,        # [B, M, 2R] fp32 (unused if not HAS_MOM)
    tr0_ptr,        # [B, R, R] fp32 (T_other0, loaded transposed!)
    tr1_ptr,        # [B, R, R] fp32 (T_other1, loaded transposed!)
    msub_ptr,       # [B, R, R] fp32 (beta*M_tr + M_lr, or M_lr if no mom)
    beta_ptr,       # [B] fp32
    c_part_ptr,     # [B, SPLIT_M, R, R] fp32 partial basis^T @ u
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
    HAS_MOM: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_rr = mr[:, None] & mr[None, :]
    rr_off = b * (R * R) + offs_r[:, None] * R + offs_r[None, :]
    rr_off_t = b * (R * R) + offs_r[None, :] * R + offs_r[:, None]

    msub = tl.load(msub_ptr + rr_off, mask=mask_rr, other=0.0)
    if HAS_MOM:
        beta = tl.load(beta_ptr + b)
        tr0 = tl.load(tr0_ptr + rr_off_t, mask=mask_rr, other=0.0)
        tr1 = tl.load(tr1_ptr + rr_off_t, mask=mask_rr, other=0.0)

    z_base = z_ptr + b * (M * R)
    basis_base = basis_ptr + b * (M * R)
    mom_base = mom_ptr + b * (M * (2 * R))

    acc_c = tl.zeros((RP, RP), dtype=tl.float32)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        z = tl.load(z_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        bas = tl.load(basis_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)

        if HAS_MOM:
            mp0 = tl.load(mom_base + offs_m[:, None] * (2 * R) + offs_r[None, :], mask=mask_mr, other=0.0)
            mp1 = tl.load(mom_base + offs_m[:, None] * (2 * R) + R + offs_r[None, :], mask=mask_mr, other=0.0)
            z_tr = tl.dot(mp0, tr0, input_precision="ieee", out_dtype=tl.float32)
            z_tr = tl.dot(mp1, tr1, z_tr, input_precision="ieee", out_dtype=tl.float32)
            u = z + beta * z_tr - tl.dot(bas, msub, input_precision="ieee", out_dtype=tl.float32)
        else:
            u = z - tl.dot(bas, msub, input_precision="ieee", out_dtype=tl.float32)

        tl.store(z_base + offs_m[:, None] * R + offs_r[None, :], u, mask=mask_mr)
        acc_c = tl.dot(tl.trans(bas), u, acc_c, input_precision="ieee", out_dtype=tl.float32)

    part_off = (b * SPLIT_M + sp) * (R * R)
    tl.store(c_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_c, mask=mask_rr)


def triton_transport_gs1(
    z_io: torch.Tensor,
    basis: torch.Tensor,
    mom: torch.Tensor | None,
    tr0: torch.Tensor | None,
    tr1: torch.Tensor | None,
    m_sub: torch.Tensor,
    beta_vec: torch.Tensor,
) -> torch.Tensor:
    """In-place ``z_io = z_io + beta*(mom @ [tr0,tr1]^T) - basis @ m_sub`` and return ``basis^T @ z_io``."""
    device = basis.device
    B, M, R = basis.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    has_mom = mom is not None
    with torch.cuda.device(device):
        c_part = torch.empty((B, SPLIT_M, R, R), device=device, dtype=torch.float32)
        _transport_gs1_kernel[(B, SPLIT_M)](
            z_io,
            basis,
            mom if has_mom else basis,
            (tr0 if tr0.is_contiguous() else tr0.contiguous()) if has_mom else m_sub,
            (tr1 if tr1.is_contiguous() else tr1.contiguous()) if has_mom else m_sub,
            m_sub if m_sub.is_contiguous() else m_sub.contiguous(),
            beta_vec,
            c_part,
            M,
            R=R,
            RP=RP,
            BM=BM,
            SPLIT_M=SPLIT_M,
            HAS_MOM=has_mom,
            num_warps=4,
            num_stages=2,
        )
        return c_part.sum(dim=1)


# ============================================================================
# 3. Fused GS Pass 2 + Save Momentum Factors + Raw Gram G1 + amax Guard
# ============================================================================


@_triton_jit
def _gs2_save_mom_gram_kernel(
    u_ptr,          # [B, M, R] fp32 (in-place: u -> U_pm / V_pm)
    basis_ptr,      # [B, M, R] fp32 (A_L or B_R)
    c_ptr,          # [B, R, R] fp32 (GS2 correction)
    mm_t_ptr,       # [B, R, R] fp32 (M_m^T, used only when IS_V_SIDE)
    mom_out_ptr,    # [B, M, 2R] fp32 (mom_P or mom_Q)
    g_part_ptr,     # [B, SPLIT_M, R, R] fp32 partial U^T @ U
    amax_part_ptr,  # [B, SPLIT_M] fp32 partial max(|U|)
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
    IS_V_SIDE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_rr = mr[:, None] & mr[None, :]
    rr_off = b * (R * R) + offs_r[:, None] * R + offs_r[None, :]

    c_mat = tl.load(c_ptr + rr_off, mask=mask_rr, other=0.0)
    if IS_V_SIDE:
        rr_off_t = b * (R * R) + offs_r[None, :] * R + offs_r[:, None]
        mm_t = tl.load(mm_t_ptr + rr_off_t, mask=mask_rr, other=0.0)

    u_base = u_ptr + b * (M * R)
    basis_base = basis_ptr + b * (M * R)
    mom_base = mom_out_ptr + b * (M * (2 * R))

    acc_g = tl.zeros((RP, RP), dtype=tl.float32)
    max_abs = 0.0

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        u = tl.load(u_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        bas = tl.load(basis_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        u_clean = u - tl.dot(bas, c_mat, input_precision="ieee", out_dtype=tl.float32)
        u_clean = tl.where(mask_mr, u_clean, 0.0)

        tl.store(u_base + offs_m[:, None] * R + offs_r[None, :], u_clean, mask=mask_mr)

        if IS_V_SIDE:
            q_left = tl.dot(bas, mm_t, input_precision="ieee", out_dtype=tl.float32) + u_clean
            tl.store(mom_base + offs_m[:, None] * (2 * R) + offs_r[None, :], q_left, mask=mask_mr)
            tl.store(mom_base + offs_m[:, None] * (2 * R) + R + offs_r[None, :], bas, mask=mask_mr)
        else:
            tl.store(mom_base + offs_m[:, None] * (2 * R) + offs_r[None, :], bas, mask=mask_mr)
            tl.store(mom_base + offs_m[:, None] * (2 * R) + R + offs_r[None, :], u_clean, mask=mask_mr)

        acc_g = tl.dot(tl.trans(u_clean), u_clean, acc_g, input_precision="ieee", out_dtype=tl.float32)
        tile_amax = tl.max(tl.abs(u_clean))
        max_abs = tl.maximum(max_abs, tile_amax)

    part_off = (b * SPLIT_M + sp) * (R * R)
    tl.store(g_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_g, mask=mask_rr)
    tl.store(amax_part_ptr + b * SPLIT_M + sp, max_abs)


def triton_gs2_save_mom_gram(
    u_io: torch.Tensor,
    basis: torch.Tensor,
    c_mat: torch.Tensor,
    mom_out: torch.Tensor,
    *,
    is_v_side: bool,
    m_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place GS2, persist ``mom_P``/``mom_Q``, and return ``(G1_raw, amax)``."""
    device = basis.device
    B, M, R = basis.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    with torch.cuda.device(device):
        g_part = torch.empty((B, SPLIT_M, R, R), device=device, dtype=torch.float32)
        amax_part = torch.empty((B, SPLIT_M), device=device, dtype=torch.float32)
        c_c = c_mat if c_mat.is_contiguous() else c_mat.contiguous()
        m_c = (m_m if m_m.is_contiguous() else m_m.contiguous()) if (is_v_side and m_m is not None) else c_c
        _gs2_save_mom_gram_kernel[(B, SPLIT_M)](
            u_io,
            basis,
            c_c,
            m_c,
            mom_out,
            g_part,
            amax_part,
            M,
            R=R,
            RP=RP,
            BM=BM,
            SPLIT_M=SPLIT_M,
            IS_V_SIDE=is_v_side,
            num_warps=4,
            num_stages=2,
        )
        return g_part.sum(dim=1), amax_part.amax(dim=1)


# ============================================================================
# 4. Fused CholQR Pass 1 (Q1 = U @ inv_L1_scaled^T) + Basis Re-orth Dot
# ============================================================================


@_triton_jit
def _cholqr_pass1_reorth_dot_kernel(
    u_ptr,          # [B, M, R] fp32 (read-only so fallback keeps U intact!)
    basis_ptr,      # [B, M, R] fp32
    mat_ptr,        # [B, R, R] fp32 (inv_L1_scaled^T)
    q1_out_ptr,     # [B, M, R] fp32
    ca_part_ptr,    # [B, SPLIT_M, R, R] fp32 partial basis^T @ Q1
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_rr = mr[:, None] & mr[None, :]
    mat = tl.load(mat_ptr + b * (R * R) + offs_r[:, None] * R + offs_r[None, :], mask=mask_rr, other=0.0)

    u_base = u_ptr + b * (M * R)
    basis_base = basis_ptr + b * (M * R)
    q1_base = q1_out_ptr + b * (M * R)
    acc_ca = tl.zeros((RP, RP), dtype=tl.float32)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        u = tl.load(u_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        q1 = tl.dot(u, mat, input_precision="ieee", out_dtype=tl.float32)
        tl.store(q1_base + offs_m[:, None] * R + offs_r[None, :], q1, mask=mask_mr)

        bas = tl.load(basis_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        acc_ca = tl.dot(tl.trans(bas), q1, acc_ca, input_precision="ieee", out_dtype=tl.float32)

    part_off = (b * SPLIT_M + sp) * (R * R)
    tl.store(ca_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_ca, mask=mask_rr)


def triton_cholqr_pass1_reorth_dot(
    u: torch.Tensor,
    basis: torch.Tensor,
    inv_l1_scaled_t: torch.Tensor,
    q1_out: torch.Tensor,
) -> torch.Tensor:
    device = u.device
    B, M, R = u.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    with torch.cuda.device(device):
        ca_part = torch.empty((B, SPLIT_M, R, R), device=device, dtype=torch.float32)
        _cholqr_pass1_reorth_dot_kernel[(B, SPLIT_M)](
            u, basis, inv_l1_scaled_t.contiguous(), q1_out, ca_part,
            M, R=R, RP=RP, BM=BM, SPLIT_M=SPLIT_M, num_warps=4, num_stages=2,
        )
        return ca_part.sum(dim=1)


# ============================================================================
# 5. Fused CholQR Re-orth (Q1' = Q1 - basis @ C_A) + Second-Pass Gram G2
# ============================================================================


@_triton_jit
def _cholqr_reorth_gram2_kernel(
    q1_ptr,         # [B, M, R] fp32 (in-place: Q1 -> Q1')
    basis_ptr,      # [B, M, R] fp32
    ca_ptr,         # [B, R, R] fp32
    g2_part_ptr,    # [B, SPLIT_M, R, R] fp32 partial (Q1')^T @ Q1'
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_rr = mr[:, None] & mr[None, :]
    ca = tl.load(ca_ptr + b * (R * R) + offs_r[:, None] * R + offs_r[None, :], mask=mask_rr, other=0.0)

    q1_base = q1_ptr + b * (M * R)
    basis_base = basis_ptr + b * (M * R)
    acc_g2 = tl.zeros((RP, RP), dtype=tl.float32)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        q1 = tl.load(q1_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        bas = tl.load(basis_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        q1_p = q1 - tl.dot(bas, ca, input_precision="ieee", out_dtype=tl.float32)
        q1_p = tl.where(mask_mr, q1_p, 0.0)
        tl.store(q1_base + offs_m[:, None] * R + offs_r[None, :], q1_p, mask=mask_mr)
        acc_g2 = tl.dot(tl.trans(q1_p), q1_p, acc_g2, input_precision="ieee", out_dtype=tl.float32)

    part_off = (b * SPLIT_M + sp) * (R * R)
    tl.store(g2_part_ptr + part_off + offs_r[:, None] * R + offs_r[None, :], acc_g2, mask=mask_rr)


def triton_cholqr_reorth_gram2(
    q1_io: torch.Tensor,
    basis: torch.Tensor,
    ca: torch.Tensor,
) -> torch.Tensor:
    device = q1_io.device
    B, M, R = q1_io.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    with torch.cuda.device(device):
        g2_part = torch.empty((B, SPLIT_M, R, R), device=device, dtype=torch.float32)
        _cholqr_reorth_gram2_kernel[(B, SPLIT_M)](
            q1_io, basis, ca.contiguous(), g2_part,
            M, R=R, RP=RP, BM=BM, SPLIT_M=SPLIT_M, num_warps=4, num_stages=2,
        )
        return g2_part.sum(dim=1)


# ============================================================================
# 5b. Fused In-Register Small Core Kernels (R <= 32):
#     - _chol_inv_reg: exact IEEE Cholesky + lower-triangular inverse in registers
#     - triton_chol1_inv_pair: Pass-1 Gram normalization + Cholesky + invL1_sc_t (U & V in 1 launch!)
#     - triton_chol2_assemble_k1: Pass-2 Cholesky + invL2 + R_U/R_V + ok_qr + K_1 (1 launch!)
#     - triton_polar_assemble_k2: Polar core P_K = (U_1*active)@Vh_1 + K_2 (1 launch!)
#     - triton_extract_retract_factors: Top-R select + U21/U22_eff/V21/V22_eff/root/ok_all (1 launch!)
# ============================================================================


@_triton_jit
def _chol_inv_in_reg(G, R: tl.constexpr, RP: tl.constexpr):
    """Compute exact IEEE lower Cholesky ``L`` and inverse ``invL = L^{-1}`` of symmetric
    ``G: (RP, RP)`` (padded with identity on ``>= R``) purely in registers.
    Returns ``(L, invL, chol_ok)``.
    """
    r = tl.arange(0, RP)
    c = tl.arange(0, RP)
    A = G
    L = tl.zeros((RP, RP), dtype=tl.float32)
    ok = 1
    min_lkk = 1e30
    max_lkk = 0.0

    for k in range(R):
        col_k = tl.sum(tl.where(c[None, :] == k, A, 0.0), axis=1)
        diag_k = tl.sum(tl.where(r == k, col_k, 0.0), axis=0)
        piv_ok = diag_k > 0.0
        ok = tl.where(piv_ok, ok, 0)
        l_kk = tl.sqrt_rn(tl.where(piv_ok, diag_k, 1.0))
        min_lkk = tl.minimum(min_lkk, l_kk)
        max_lkk = tl.maximum(max_lkk, l_kk)
        l_col = tl.where(r >= k, tl.div_rn(col_k, l_kk), 0.0)
        L = tl.where(c[None, :] == k, l_col[:, None], L)
        A = tl.where((r[:, None] > k) & (c[None, :] > k), A - l_col[:, None] * l_col[None, :], A)

    # Reject rank-deficient / severely ill-conditioned matrices even when FP32 roundoff makes G1 tiny-positive.
    ok = tl.where((max_lkk > 0.0) & (min_lkk > 1e-3 * max_lkk), ok, 0)

    # Set padded diagonal of L to 1.0 so L is cleanly invertible on RP x RP.
    in_r = (r[:, None] < R) & (c[None, :] < R)
    eye = tl.where(r[:, None] == c[None, :], 1.0, 0.0).to(tl.float32)
    L = tl.where(in_r, L, eye)

    invL = eye
    for k in range(R):
        l_row = tl.sum(tl.where(r[:, None] == k, L, 0.0), axis=0)
        l_kk = tl.sum(tl.where(c == k, l_row, 0.0), axis=0)
        prod = tl.sum(tl.where(r[:, None] < k, l_row[:, None] * invL, 0.0), axis=0)
        rhs = tl.where(c == k, 1.0, 0.0) - prod
        inv_row = tl.div_rn(rhs, tl.where(l_kk > 0.0, l_kk, 1.0))
        invL = tl.where(r[:, None] == k, inv_row[None, :], invL)

    return L, invL, ok


@_triton_jit
def _chol1_inv_pair_kernel(
    g1u_ptr,        # [B, R, R] fp32 raw U^T U
    g1v_ptr,        # [B, R, R] fp32 raw V^T V
    u_amax_ptr,     # [B] fp32
    v_amax_ptr,     # [B] fp32
    eps_ptr,        # [B] fp32
    l1u_ptr,        # [B, R, R] fp32 output
    l1v_ptr,        # [B, R, R] fp32 output
    inv1u_sc_t_ptr, # [B, R, R] fp32 output ((invL1_u / u_norm)^T)
    inv1v_sc_t_ptr, # [B, R, R] fp32 output ((invL1_v / v_norm)^T)
    unorm_ptr,      # [B] fp32 output
    vnorm_ptr,      # [B] fp32 output
    ok1u_ptr,       # [B] int32 output
    ok1v_ptr,       # [B] int32 output
    B,
    R: tl.constexpr,
    RP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    is_v = pid >= B
    b = tl.where(is_v, pid - B, pid)

    r = tl.arange(0, RP)
    c = tl.arange(0, RP)
    in_r = (r[:, None] < R) & (c[None, :] < R)
    off_mat = b * (R * R) + r[:, None] * R + c[None, :]
    eye = tl.where(r[:, None] == c[None, :], 1.0, 0.0).to(tl.float32)

    if is_v:
        g_raw = tl.load(g1v_ptr + off_mat, mask=in_r, other=0.0)
        amax = tl.load(v_amax_ptr + b)
    else:
        g_raw = tl.load(g1u_ptr + off_mat, mask=in_r, other=0.0)
        amax = tl.load(u_amax_ptr + b)
    eps = tl.load(eps_ptr + b)

    norm_sq = tl.sum(tl.where((r[:, None] == c[None, :]) & in_r, g_raw, 0.0))
    norm = tl.sqrt_rn(tl.maximum(norm_sq, 0.0))
    safe_nsq = tl.maximum(norm_sq, 1e-30)
    g_norm = tl.where(in_r, tl.div_rn(g_raw, safe_nsq), eye)

    L1, invL1, chol_ok = _chol_inv_in_reg(g_norm, R=R, RP=RP)
    ok = (chol_ok == 1) & (norm > eps) & (amax > 1e-12) & (amax < 1e12)

    L1_safe = tl.where(ok, L1, eye)
    invL1_safe = tl.where(ok, invL1, eye)
    inv_norm = tl.div_rn(1.0, tl.maximum(norm, 1e-30))
    inv_sc_t = tl.trans(invL1_safe) * inv_norm

    if is_v:
        tl.store(l1v_ptr + off_mat, L1_safe, mask=in_r)
        tl.store(inv1v_sc_t_ptr + off_mat, inv_sc_t, mask=in_r)
        tl.store(vnorm_ptr + b, norm)
        tl.store(ok1v_ptr + b, ok.to(tl.int32))
    else:
        tl.store(l1u_ptr + off_mat, L1_safe, mask=in_r)
        tl.store(inv1u_sc_t_ptr + off_mat, inv_sc_t, mask=in_r)
        tl.store(unorm_ptr + b, norm)
        tl.store(ok1u_ptr + b, ok.to(tl.int32))


def triton_chol1_inv_pair(
    g1u_raw: torch.Tensor,
    g1v_raw: torch.Tensor,
    u_amax: torch.Tensor,
    v_amax: torch.Tensor,
    eps: torch.Tensor,
    out_bufs: tuple[torch.Tensor, ...],
) -> None:
    """Single-launch Pass-1 Cholesky + scaled inverse for both U and V sides (R <= 32)."""
    B, R, _ = g1u_raw.shape
    RP = max(16, triton.next_power_of_2(R))
    l1u, l1v, inv1u_sc_t, inv1v_sc_t, unorm, vnorm, ok1u, ok1v = out_bufs
    with torch.cuda.device(g1u_raw.device):
        _chol1_inv_pair_kernel[(2 * B,)](
            g1u_raw, g1v_raw, u_amax, v_amax, eps,
            l1u, l1v, inv1u_sc_t, inv1v_sc_t, unorm, vnorm, ok1u, ok1v,
            B, R=R, RP=RP, num_warps=4,
        )


@_triton_jit
def _chol2_assemble_k1_kernel(
    g2u_ptr, g2v_ptr,       # [B, R, R] fp32
    l1u_ptr, l1v_ptr,       # [B, R, R] fp32
    unorm_ptr, vnorm_ptr,   # [B] fp32
    ok1u_ptr, ok1v_ptr,     # [B] int32
    mdir_ptr,               # [B, R, R] fp32
    inv2u_ptr, inv2v_ptr,   # [B, R, R] fp32 output
    k1_ptr,                 # [B, 2R, 2R] fp32 output
    ok_qr_ptr,              # [B] int32 output
    R: tl.constexpr,
    RP: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, RP)
    c = tl.arange(0, RP)
    in_r = (r[:, None] < R) & (c[None, :] < R)
    off_mat = b * (R * R) + r[:, None] * R + c[None, :]
    eye = tl.where(r[:, None] == c[None, :], 1.0, 0.0).to(tl.float32)

    g2u = tl.load(g2u_ptr + off_mat, mask=in_r, other=0.0)
    g2v = tl.load(g2v_ptr + off_mat, mask=in_r, other=0.0)
    g2u_pad = tl.where(in_r, g2u, eye)
    g2v_pad = tl.where(in_r, g2v, eye)

    err2u = tl.max(tl.where(in_r, tl.abs(g2u_pad - eye), 0.0))
    err2v = tl.max(tl.where(in_r, tl.abs(g2v_pad - eye), 0.0))

    L2u, inv2u, ok2u = _chol_inv_in_reg(g2u_pad, R=R, RP=RP)
    L2v, inv2v, ok2v = _chol_inv_in_reg(g2v_pad, R=R, RP=RP)

    ok1u = tl.load(ok1u_ptr + b)
    ok1v = tl.load(ok1v_ptr + b)
    ok_qr = (ok1u == 1) & (ok1v == 1) & (ok2u == 1) & (ok2v == 1) & (err2u < 0.05) & (err2v < 0.05)

    L2u_s = tl.where(ok_qr, L2u, eye)
    L2v_s = tl.where(ok_qr, L2v, eye)
    inv2u_s = tl.where(ok_qr, inv2u, eye)
    inv2v_s = tl.where(ok_qr, inv2v, eye)

    tl.store(inv2u_ptr + off_mat, inv2u_s, mask=in_r)
    tl.store(inv2v_ptr + off_mat, inv2v_s, mask=in_r)
    tl.store(ok_qr_ptr + b, ok_qr.to(tl.int32))

    # Compute R_U = u_norm * (L2u^T @ L1u^T), R_V = v_norm * (L2v^T @ L1v^T)
    l1u = tl.load(l1u_ptr + off_mat, mask=in_r, other=0.0)
    l1v = tl.load(l1v_ptr + off_mat, mask=in_r, other=0.0)
    unorm = tl.load(unorm_ptr + b)
    vnorm = tl.load(vnorm_ptr + b)
    mdir = tl.load(mdir_ptr + off_mat, mask=in_r, other=0.0)

    # Mask L2^T to in_r before dot so padded 1s on diagonal don't leak (they're in >=R, zero in l1 anyway).
    l2u_t = tl.where(in_r, tl.trans(L2u_s), 0.0)
    l2v_t = tl.where(in_r, tl.trans(L2v_s), 0.0)
    r_u = tl.dot(l2u_t, tl.trans(l1u), input_precision="ieee", out_dtype=tl.float32) * unorm
    r_v = tl.dot(l2v_t, tl.trans(l1v), input_precision="ieee", out_dtype=tl.float32) * vnorm

    # Write K_1 = [[M_dir, R_V^T], [R_U, 0]] (zeroed when ~ok_qr)
    k1_base = k1_ptr + b * (4 * R * R)
    R2 = 2 * R
    zeros = tl.zeros((RP, RP), dtype=tl.float32)
    b11 = tl.where(ok_qr, mdir, zeros)
    b12 = tl.where(ok_qr, tl.trans(r_v), zeros)
    b21 = tl.where(ok_qr, r_u, zeros)
    tl.store(k1_base + r[:, None] * R2 + c[None, :], b11, mask=in_r)
    tl.store(k1_base + r[:, None] * R2 + (c[None, :] + R), b12, mask=in_r)
    tl.store(k1_base + (r[:, None] + R) * R2 + c[None, :], b21, mask=in_r)
    tl.store(k1_base + (r[:, None] + R) * R2 + (c[None, :] + R), zeros, mask=in_r)


def triton_chol2_assemble_k1(
    g2u: torch.Tensor,
    g2v: torch.Tensor,
    l1u: torch.Tensor,
    l1v: torch.Tensor,
    unorm: torch.Tensor,
    vnorm: torch.Tensor,
    ok1u: torch.Tensor,
    ok1v: torch.Tensor,
    m_dir: torch.Tensor,
    inv2u_out: torch.Tensor,
    inv2v_out: torch.Tensor,
    k1_out: torch.Tensor,
    ok_qr_out: torch.Tensor,
) -> None:
    B, R, _ = g2u.shape
    RP = max(16, triton.next_power_of_2(R))
    with torch.cuda.device(g2u.device):
        _chol2_assemble_k1_kernel[(B,)](
            g2u, g2v, l1u, l1v, unorm, vnorm, ok1u, ok1v, m_dir.contiguous(),
            inv2u_out, inv2v_out, k1_out, ok_qr_out,
            R=R, RP=RP, num_warps=4,
        )


@_triton_jit
def _polar_assemble_k2_kernel(
    u1_ptr,         # [B, 2R, 2R] fp32
    s1_ptr,         # [B, 2R] fp32
    vh1_ptr,        # [B, 2R, 2R] fp32
    sigma_ptr,      # [B, R] fp32
    decay_ptr,      # [B] fp32
    eff_lr_ptr,     # [B] fp32
    eps_ptr,        # [B] fp32
    k2_ptr,         # [B, 2R, 2R] fp32 output
    R: tl.constexpr,
    N2: tl.constexpr,
    P2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, P2)
    c = tl.arange(0, P2)
    in_n = (r[:, None] < N2) & (c[None, :] < N2)
    off = b * (N2 * N2) + r[:, None] * N2 + c[None, :]

    s1 = tl.load(s1_ptr + b * N2 + c, mask=(c < N2), other=0.0)
    eps = tl.load(eps_ptr + b)
    s_max = tl.max(s1)
    tol = tl.maximum(eps, s_max * 1e-6)
    active = tl.where((c < N2) & (s1 > tol), 1.0, 0.0).to(tl.float32)

    u1 = tl.load(u1_ptr + off, mask=in_n, other=0.0)
    vh1 = tl.load(vh1_ptr + off, mask=in_n, other=0.0)
    pk = tl.dot(u1 * active[None, :], vh1, input_precision="ieee", out_dtype=tl.float32)

    eff_lr = tl.load(eff_lr_ptr + b)
    decay = tl.load(decay_ptr + b)
    sig_row = tl.load(sigma_ptr + b * R + r, mask=(r < R), other=0.0)

    # K_2 = [[diag(decay*sigma) - eff_lr*P11, -eff_lr*P12], [-eff_lr*P21, 0]]
    is_br = (r[:, None] >= R) & (c[None, :] >= R)
    is_diag_tl = (r[:, None] == c[None, :]) & (r[:, None] < R)
    k2 = tl.where(is_br, 0.0, (-eff_lr) * pk)
    k2 = tl.where(is_diag_tl, k2 + decay * sig_row[:, None], k2)
    tl.store(k2_ptr + off, k2, mask=in_n)


def triton_polar_assemble_k2(
    u1: torch.Tensor,
    s1: torch.Tensor,
    vh1: torch.Tensor,
    sigma: torch.Tensor,
    decay: torch.Tensor,
    eff_lr: torch.Tensor,
    eps: torch.Tensor,
    k2_out: torch.Tensor,
) -> None:
    B, R = sigma.shape
    N2 = 2 * R
    P2 = max(16, triton.next_power_of_2(N2))
    nw = 4 if P2 <= 32 else 8
    with torch.cuda.device(sigma.device):
        _polar_assemble_k2_kernel[(B,)](
            u1, s1, vh1, sigma, decay, eff_lr, eps, k2_out,
            R=R, N2=N2, P2=P2, num_warps=nw,
        )


@_triton_jit
def _extract_retract_factors_kernel(
    u2_ptr,         # [B, 2R, 2R] fp32
    s2_ptr,         # [B, 2R] fp32 (unsorted from Jacobi)
    vh2_ptr,        # [B, 2R, 2R] fp32
    conv1_ptr,      # [B] int32
    conv2_ptr,      # [B] int32
    ok_qr_ptr,      # [B] int32
    inv2u_ptr,      # [B, R, R] fp32
    inv2v_ptr,      # [B, R, R] fp32
    lscale_ptr,     # [B] fp32
    u21_ptr,        # [B, R, R] fp32 output
    u22_eff_ptr,    # [B, R, R] fp32 output (= inv2u^T @ U_22)
    v21_ptr,        # [B, R, R] fp32 output
    v22_eff_ptr,    # [B, R, R] fp32 output (= inv2v^T @ V_22)
    sig_next_ptr,   # [B, R] fp32 output
    root_ptr,       # [B, R] fp32 output (= sqrt(sig_next / lscale))
    ok_all_ptr,     # [B] int32 output
    R: tl.constexpr,
    RP: tl.constexpr,
    N2: tl.constexpr,
    P2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    idx2 = tl.arange(0, P2)
    in2 = idx2 < N2
    s_rem = tl.load(s2_ptr + b * N2 + idx2, mask=in2, other=-1.0)
    s_rem = tl.where(in2, s_rem, -1.0)

    r_idx = tl.arange(0, RP)
    c_idx = tl.arange(0, RP)
    in_r = (r_idx[:, None] < R) & (c_idx[None, :] < R)

    # Select top-R singular values and indices in descending order
    top_idx = tl.zeros((RP,), dtype=tl.int32)
    top_s = tl.zeros((RP,), dtype=tl.float32)
    for j in range(R):
        best_i = tl.argmax(s_rem, axis=0).to(tl.int32)
        best_v = tl.max(s_rem, axis=0)
        s_rem = tl.where(idx2 == best_i, -2.0, s_rem)
        top_idx = tl.where(c_idx == j, best_i, top_idx)
        top_s = tl.where(c_idx == j, best_v, top_s)

    sig_next = tl.maximum(top_s, 0.0)
    s_max = tl.sum(tl.where(c_idx == 0, sig_next, 0.0), axis=0)
    s_min = tl.sum(tl.where(c_idx == (R - 1), sig_next, 0.0), axis=0)

    c1 = tl.load(conv1_ptr + b)
    c2 = tl.load(conv2_ptr + b)
    oq = tl.load(ok_qr_ptr + b)
    ok_all = (oq == 1) & (c1 == 1) & (c2 == 1) & (s_max > 0.0) & (s_min > tl.maximum(s_max * 1e-6, 1e-30))
    tl.store(ok_all_ptr + b, ok_all.to(tl.int32))

    lscale = tl.load(lscale_ptr + b)
    root = tl.sqrt_rn(tl.div_rn(sig_next, lscale))
    tl.store(sig_next_ptr + b * R + c_idx, sig_next, mask=(c_idx < R))
    tl.store(root_ptr + b * R + c_idx, root, mask=(c_idx < R))

    # Gather U_21 = U_2[:R, top_idx], U_22 = U_2[R:, top_idx]
    # and    V_21 = Vh_2[top_idx, :R]^T, V_22 = Vh_2[top_idx, R:]^T
    u2_base = u2_ptr + b * (N2 * N2)
    vh2_base = vh2_ptr + b * (N2 * N2)
    safe_ti = tl.where(c_idx < R, top_idx, 0)

    u21 = tl.load(u2_base + r_idx[:, None] * N2 + safe_ti[None, :], mask=in_r, other=0.0)
    u22 = tl.load(u2_base + (r_idx[:, None] + R) * N2 + safe_ti[None, :], mask=in_r, other=0.0)
    # V_21[row=r_idx, col=c_idx] = Vh_2[top_idx[c_idx], r_idx]
    v21 = tl.load(vh2_base + safe_ti[None, :] * N2 + r_idx[:, None], mask=in_r, other=0.0)
    v22 = tl.load(vh2_base + safe_ti[None, :] * N2 + (r_idx[:, None] + R), mask=in_r, other=0.0)

    off_rr = b * (R * R) + r_idx[:, None] * R + c_idx[None, :]
    inv2u = tl.load(inv2u_ptr + off_rr, mask=in_r, other=0.0)
    inv2v = tl.load(inv2v_ptr + off_rr, mask=in_r, other=0.0)

    u22_eff = tl.dot(tl.trans(inv2u), u22, input_precision="ieee", out_dtype=tl.float32)
    v22_eff = tl.dot(tl.trans(inv2v), v22, input_precision="ieee", out_dtype=tl.float32)

    tl.store(u21_ptr + off_rr, u21, mask=in_r)
    tl.store(u22_eff_ptr + off_rr, u22_eff, mask=in_r)
    tl.store(v21_ptr + off_rr, v21, mask=in_r)
    tl.store(v22_eff_ptr + off_rr, v22_eff, mask=in_r)


def triton_extract_retract_factors(
    u2: torch.Tensor,
    s2: torch.Tensor,
    vh2: torch.Tensor,
    conv1: torch.Tensor,
    conv2: torch.Tensor,
    ok_qr: torch.Tensor,
    inv2u: torch.Tensor,
    inv2v: torch.Tensor,
    lscale: torch.Tensor,
    out_bufs: tuple[torch.Tensor, ...],
) -> None:
    B, R, _ = inv2u.shape
    RP = max(16, triton.next_power_of_2(R))
    N2 = 2 * R
    P2 = max(16, triton.next_power_of_2(N2))
    u21, u22_eff, v21, v22_eff, sig_next, root, ok_all = out_bufs
    with torch.cuda.device(inv2u.device):
        _extract_retract_factors_kernel[(B,)](
            u2, s2, vh2, conv1, conv2, ok_qr, inv2u, inv2v, lscale,
            u21, u22_eff, v21, v22_eff, sig_next, root, ok_all,
            R=R, RP=RP, N2=N2, P2=P2, num_warps=4,
        )


# ============================================================================
# 6. Batched Single-CTA One-Sided Hestenes-Jacobi SVD ([B, N, N], N <= 128)
# ============================================================================


@_triton_jit
def _jacobi_svd_kernel(
    A_ptr,       # [B, N, N] fp32
    WT_ptr,      # [B, P, P] fp32 L1-resident scratch
    VT_ptr,      # [B, P, P] fp32 L1-resident scratch
    U_ptr,       # [B, N, N] fp32 output (columns = left singular vectors)
    S_ptr,       # [B, N] fp32 output (unsorted singular values)
    Vh_ptr,      # [B, N, N] fp32 output (rows = right singular vectors)
    conv_ptr,    # [B] int32 output (1 = converged, 0 = not converged)
    N: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    TOL: tl.constexpr,
    MAX_SWEEPS: tl.constexpr,
    NEED_BARRIER: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    a_base = A_ptr + b * (N * N)
    wt_base = WT_ptr + b * (P * P)
    vt_base = VT_ptr + b * (P * P)

    r_idx = tl.arange(0, P)
    c_idx = tl.arange(0, P)
    in_n_r = r_idx < N
    in_n_c = c_idx < N
    mask_nn = in_n_r[:, None] & in_n_c[None, :]

    # Store A transposed into WT so each column of W is a contiguous row of WT.
    a_t = tl.load(a_base + c_idx[None, :] * N + r_idx[:, None], mask=mask_nn, other=0.0).to(tl.float32)
    scale = tl.max(tl.abs(a_t))
    inv_scale = tl.where(scale > 0.0, tl.div_rn(1.0, tl.where(scale > 0.0, scale, 1.0)), 0.0)
    tl.store(wt_base + r_idx[:, None] * P + c_idx[None, :], a_t * inv_scale)
    tl.store(
        vt_base + r_idx[:, None] * P + c_idx[None, :],
        tl.where(r_idx[:, None] == c_idx[None, :], 1.0, 0.0).to(tl.float32),
    )
    if NEED_BARRIER:
        tl.debug_barrier()

    k_idx = tl.arange(0, H)
    P_EFF: tl.constexpr = N if (N % 2 == 0) else (N + 1)
    H_EFF: tl.constexpr = P_EFF // 2
    pm1: tl.constexpr = P_EFF - 1
    k_valid = k_idx < H_EFF
    c_mask = c_idx[None, :] < N

    converged = 1
    if scale > 0.0:
        converged = 0
        for _sweep in range(MAX_SWEEPS):
            if converged == 0:
                any_rot = 0
                for rnd in range(pm1):
                    p_raw = tl.where(k_idx == 0, 0, 1 + ((rnd + k_idx) % pm1))
                    q_raw = tl.where(k_idx == 0, 1 + rnd, 1 + ((rnd - k_idx + pm1) % pm1))
                    pair_ok = k_valid & (p_raw < N) & (q_raw < N)
                    p_safe = tl.where(pair_ok, p_raw, 0)
                    q_safe = tl.where(pair_ok, q_raw, 0)

                    wp = tl.load(wt_base + p_safe[:, None] * P + c_idx[None, :], mask=pair_ok[:, None] & c_mask, other=0.0)
                    wq = tl.load(wt_base + q_safe[:, None] * P + c_idx[None, :], mask=pair_ok[:, None] & c_mask, other=0.0)

                    alpha = tl.sum(wp * wp, axis=1)
                    beta = tl.sum(wq * wq, axis=1)
                    gamma = tl.sum(wp * wq, axis=1)

                    # Skip sub-eps null-space noise columns (||w|| <= 1e-7 relative to max(|A|)=1);
                    # alpha > 1e-14 & beta > 1e-14 also guarantees alpha * beta > 1e-28 >> FP32 underflow.
                    ab = tl.sqrt_rn(alpha * beta)
                    do_rot = pair_ok & (alpha > 1e-14) & (beta > 1e-14) & (tl.abs(gamma) > TOL * ab)
                    rot_count = tl.sum(do_rot.to(tl.int32), axis=0)
                    if rot_count > 0:
                        any_rot = 1
                        safe_g = tl.where(do_rot, gamma, 1.0)
                        tau = (beta - alpha) / (2.0 * safe_g)
                        abs_tau = tl.abs(tau)
                        sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                        t = tl.where(
                            abs_tau > 1e7,
                            0.5 / tl.where(abs_tau > 1e7, tau, 1.0),
                            sign_tau / (abs_tau + tl.sqrt_rn(1.0 + abs_tau * abs_tau)),
                        )
                        c = tl.where(do_rot, tl.div_rn(1.0, tl.sqrt_rn(1.0 + t * t)), 1.0)
                        s = tl.where(do_rot, c * t, 0.0)

                        wp_new = wp * c[:, None] - wq * s[:, None]
                        wq_new = wp * s[:, None] + wq * c[:, None]
                        tl.store(wt_base + p_safe[:, None] * P + c_idx[None, :], wp_new, mask=do_rot[:, None] & c_mask)
                        tl.store(wt_base + q_safe[:, None] * P + c_idx[None, :], wq_new, mask=do_rot[:, None] & c_mask)

                        vp = tl.load(vt_base + p_safe[:, None] * P + c_idx[None, :], mask=do_rot[:, None] & c_mask, other=0.0)
                        vq = tl.load(vt_base + q_safe[:, None] * P + c_idx[None, :], mask=do_rot[:, None] & c_mask, other=0.0)
                        vp_new = vp * c[:, None] - vq * s[:, None]
                        vq_new = vp * s[:, None] + vq * c[:, None]
                        tl.store(vt_base + p_safe[:, None] * P + c_idx[None, :], vp_new, mask=do_rot[:, None] & c_mask)
                        tl.store(vt_base + q_safe[:, None] * P + c_idx[None, :], vq_new, mask=do_rot[:, None] & c_mask)
                        if NEED_BARRIER:
                            tl.debug_barrier()
                if any_rot == 0:
                    converged = 1

    wt_final = tl.load(wt_base + r_idx[:, None] * P + c_idx[None, :], mask=mask_nn, other=0.0)
    vt_final = tl.load(vt_base + r_idx[:, None] * P + c_idx[None, :], mask=mask_nn, other=0.0)

    norms = tl.sqrt_rn(tl.sum(wt_final * wt_final, axis=1))
    s_vals = norms * scale
    inv_norms = tl.where(norms > 0.0, tl.div_rn(1.0, tl.where(norms > 0.0, norms, 1.0)), 0.0)
    ut_final = wt_final * inv_norms[:, None]

    # Re-normalize V rows to eliminate accumulated multi-sweep ULP drift.
    v_norms = tl.sqrt_rn(tl.sum(vt_final * vt_final, axis=1))
    inv_v = tl.where(v_norms > 0.0, tl.div_rn(1.0, tl.where(v_norms > 0.0, v_norms, 1.0)), 0.0)
    vt_final = vt_final * inv_v[:, None]

    tl.store(S_ptr + b * N + r_idx, s_vals, mask=in_n_r)
    tl.store(U_ptr + b * (N * N) + c_idx[None, :] * N + r_idx[:, None], ut_final, mask=mask_nn)
    tl.store(Vh_ptr + b * (N * N) + r_idx[:, None] * N + c_idx[None, :], vt_final, mask=mask_nn)
    tl.store(conv_ptr + b, converged)


def triton_jacobi_svd(
    A: torch.Tensor,
    *,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    max_sweeps: int = 25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unsorted exact FP32 SVD ``A = U @ diag(S) @ Vh`` for ``[B, N, N]`` (``N <= 128``)."""
    device = A.device
    with torch.cuda.device(device):
        A_c = A if A.is_contiguous() else A.contiguous()
        B, N, _ = A_c.shape
        P = max(16, triton.next_power_of_2(N))
        H = P // 2
        if scratch is not None and scratch[0].shape == (B, P, P):
            WT, VT = scratch
        else:
            WT = torch.empty((B, P, P), device=device, dtype=torch.float32)
            VT = torch.empty((B, P, P), device=device, dtype=torch.float32)
        if out_bufs is not None:
            U, S, Vh, conv = out_bufs
        else:
            U = torch.empty((B, N, N), device=device, dtype=torch.float32)
            S = torch.empty((B, N), device=device, dtype=torch.float32)
            Vh = torch.empty((B, N, N), device=device, dtype=torch.float32)
            conv = torch.empty((B,), device=device, dtype=torch.int32)

        if N <= 32:
            tol, nw = 2.0e-7, 4
        elif N <= 64:
            tol, nw = 3.0e-7, 8
        else:
            tol, nw = 5.0e-7, 8

        _jacobi_svd_kernel[(B,)](
            A_c, WT, VT, U, S, Vh, conv,
            N=N, P=P, H=H, TOL=tol, MAX_SWEEPS=max_sweeps,
            NEED_BARRIER=(nw > 1), num_warps=nw, num_stages=2,
        )
    return U, S, Vh, conv


# ============================================================================
# 7. Fused Basis Update (X_new = B_old @ C1 + Q1' @ C2) + Canonical Argmax
# ============================================================================


@_triton_jit
def _update_basis_argmax_kernel(
    b_old_ptr,      # [B, M, R] fp32
    q1_ptr,         # [B, M, R] fp32
    c1_ptr,         # [B, R, R] fp32
    c2_ptr,         # [B, R, R] fp32
    out_ptr,        # [B, M, R] fp32
    p_abs_ptr,      # [B, SPLIT_M, R] fp32 (only used when FIND_ARGMAX)
    p_val_ptr,      # [B, SPLIT_M, R] fp32 (only used when FIND_ARGMAX)
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    SPLIT_M: tl.constexpr,
    FIND_ARGMAX: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_rr = mr[:, None] & mr[None, :]
    rr_off = b * (R * R) + offs_r[:, None] * R + offs_r[None, :]

    c1 = tl.load(c1_ptr + rr_off, mask=mask_rr, other=0.0)
    c2 = tl.load(c2_ptr + rr_off, mask=mask_rr, other=0.0)

    b_base = b_old_ptr + b * (M * R)
    q_base = q1_ptr + b * (M * R)
    o_base = out_ptr + b * (M * R)

    best_abs = tl.full((RP,), -1.0, dtype=tl.float32)
    best_val = tl.zeros((RP,), dtype=tl.float32)
    local_rows = tl.arange(0, BM)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + local_rows
        mm = offs_m < m_end
        mask_mr = mm[:, None] & mr[None, :]

        bo = tl.load(b_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        q1 = tl.load(q_base + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
        acc = tl.dot(bo, c1, input_precision="ieee", out_dtype=tl.float32)
        acc = tl.dot(q1, c2, acc, input_precision="ieee", out_dtype=tl.float32)
        tl.store(o_base + offs_m[:, None] * R + offs_r[None, :], acc, mask=mask_mr)

        if FIND_ARGMAX:
            abs_acc = tl.where(mask_mr, tl.abs(acc), -1.0)
            tile_idx = tl.argmax(abs_acc, axis=0)  # (RP,), lowest local index on tie
            tile_max = tl.max(abs_acc, axis=0)     # (RP,)
            tile_val = tl.sum(tl.where(local_rows[:, None] == tile_idx[None, :], acc, 0.0), axis=0)
            better = tile_max > best_abs
            best_abs = tl.where(better, tile_max, best_abs)
            best_val = tl.where(better, tile_val, best_val)

    if FIND_ARGMAX:
        po = (b * SPLIT_M + sp) * R + offs_r
        tl.store(p_abs_ptr + po, best_abs, mask=mr)
        tl.store(p_val_ptr + po, best_val, mask=mr)


def triton_update_basis_and_argmax(
    b_old: torch.Tensor,
    q1: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    out: torch.Tensor,
    *,
    find_argmax: bool,
) -> torch.Tensor | None:
    """Compute ``out = b_old @ c1 + q1 @ c2`` and optionally return exact canonical signs ``[B, R]``."""
    device = b_old.device
    B, M, R = b_old.shape
    RP = max(16, triton.next_power_of_2(R))
    BM, SPLIT_M = _choose_split_m(B, M, RP)
    with torch.cuda.device(device):
        if find_argmax:
            p_abs = torch.empty((B, SPLIT_M, R), device=device, dtype=torch.float32)
            p_val = torch.empty((B, SPLIT_M, R), device=device, dtype=torch.float32)
        else:
            p_abs = out
            p_val = out

        _update_basis_argmax_kernel[(B, SPLIT_M)](
            b_old, q1, c1.contiguous(), c2.contiguous(), out, p_abs, p_val,
            M, R=R, RP=RP, BM=BM, SPLIT_M=SPLIT_M, FIND_ARGMAX=find_argmax, num_warps=4, num_stages=2,
        )
        if not find_argmax:
            return None
        best_sp = p_abs.argmax(dim=1, keepdim=True)
        best_val = p_val.gather(1, best_sp).squeeze(1)
        return torch.where(best_val < 0.0, -1.0, 1.0)


# ============================================================================
# 8. Fused Sign Canonicalization + FP32 State Store + Balanced Param Writeback
# ============================================================================


@_triton_jit
def _apply_sign_and_writeback_kernel(
    src_ptr,        # [B, M, R] fp32 (A_L_new or B_R_new)
    signs_ptr,      # [B, R] fp32 (+1 or -1)
    root_ptr,       # [B, R] fp32 (sqrt(clamp_min(sigma, 0) / lora_scale))
    state_out_ptr,  # [B, M, R] fp32 (bucket.A_L or bucket.B_R)
    param_ptrs_ptr, # [B] int64 device pointers to p_b or p_a
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    DTYPE_CODE: tl.constexpr,     # 0=fp32, 1=bf16, 2=fp16
    TRANSPOSE_DST: tl.constexpr,  # False: dst [M, R] (p_b); True: dst [R, M] (p_a)
):
    b = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mm = offs_m < M
    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_mr = mm[:, None] & mr[None, :]

    sgn = tl.load(signs_ptr + b * R + offs_r, mask=mr, other=1.0)
    rt = tl.load(root_ptr + b * R + offs_r, mask=mr, other=0.0)
    val = tl.load(src_ptr + b * (M * R) + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0)
    signed = val * sgn[None, :]
    tl.store(state_out_ptr + b * (M * R) + offs_m[:, None] * R + offs_r[None, :], signed, mask=mask_mr)

    scaled = signed * rt[None, :]
    p_i64 = tl.load(param_ptrs_ptr + b)
    if DTYPE_CODE == 0:
        dst = p_i64.to(tl.pointer_type(tl.float32))
        out_p = scaled
    elif DTYPE_CODE == 1:
        dst = p_i64.to(tl.pointer_type(tl.bfloat16))
        out_p = scaled.to(tl.bfloat16)
    else:
        dst = p_i64.to(tl.pointer_type(tl.float16))
        out_p = scaled.to(tl.float16)

    if TRANSPOSE_DST:
        tl.store(dst + offs_r[:, None] * M + offs_m[None, :], tl.trans(out_p), mask=mr[:, None] & mm[None, :])
    else:
        tl.store(dst + offs_m[:, None] * R + offs_r[None, :], out_p, mask=mask_mr)


def triton_apply_sign_and_writeback(
    src: torch.Tensor,
    signs: torch.Tensor,
    root: torch.Tensor,
    state_out: torch.Tensor,
    param_ptrs: torch.Tensor,
    param_dtype: torch.dtype,
    *,
    transpose_dst: bool,
) -> None:
    B, M, R = src.shape
    RP = max(16, triton.next_power_of_2(R))
    BM = 64 if RP <= 32 else 32
    grid = (B, triton.cdiv(M, BM))
    with torch.cuda.device(src.device):
        _apply_sign_and_writeback_kernel[grid](
            src, signs, root, state_out, param_ptrs,
            M, R=R, RP=RP, BM=BM,
            DTYPE_CODE=_dtype_code(param_dtype),
            TRANSPOSE_DST=transpose_dst,
            num_warps=4,
        )


# ============================================================================
# 9. General Tall-Skinny Helpers (Nesterov / Step-1 / General Use)
# ============================================================================


@_triton_jit
def _ts_xt_y_splitk_kernel(
    X_ptr, Y_ptr, P_ptr,
    M,
    R1: tl.constexpr, R2: tl.constexpr,
    RP1: tl.constexpr, RP2: tl.constexpr,
    BM: tl.constexpr, SPLIT_M: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = sp * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    offs_r1 = tl.arange(0, RP1)
    offs_r2 = tl.arange(0, RP2)
    m_r1 = offs_r1 < R1
    m_r2 = offs_r2 < R2

    x_base = X_ptr + b * (M * R1)
    y_base = Y_ptr + b * (M * R2)
    acc = tl.zeros((RP1, RP2), dtype=tl.float32)

    for m0 in range(m_start, m_end, BM):
        offs_m = m0 + tl.arange(0, BM)
        mm = offs_m < m_end
        x = tl.load(x_base + offs_m[:, None] * R1 + offs_r1[None, :], mask=mm[:, None] & m_r1[None, :], other=0.0)
        y = tl.load(y_base + offs_m[:, None] * R2 + offs_r2[None, :], mask=mm[:, None] & m_r2[None, :], other=0.0)
        acc = tl.dot(tl.trans(x), y, acc, input_precision="ieee", out_dtype=tl.float32)

    p_base = P_ptr + (b * SPLIT_M + sp) * (R1 * R2)
    tl.store(p_base + offs_r1[:, None] * R2 + offs_r2[None, :], acc, mask=m_r1[:, None] & m_r2[None, :])


def triton_ts_xt_y(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Fast IEEE FP32 tall-skinny batched ``X^T @ Y`` for ``X: [B, M, R1]``, ``Y: [B, M, R2]``."""
    device = X.device
    with torch.cuda.device(device):
        X_c = X.contiguous()
        Y_c = Y.contiguous()
        B, M, R1 = X_c.shape
        R2 = Y_c.shape[2]
        RP1 = max(16, triton.next_power_of_2(R1))
        RP2 = max(16, triton.next_power_of_2(R2))
        BM, SPLIT_M = _choose_split_m(B, M, max(RP1, RP2))
        part = torch.empty((B, SPLIT_M, R1, R2), device=device, dtype=torch.float32)
        _ts_xt_y_splitk_kernel[(B, SPLIT_M)](
            X_c, Y_c, part, M, R1=R1, R2=R2, RP1=RP1, RP2=RP2, BM=BM, SPLIT_M=SPLIT_M, num_warps=4, num_stages=2,
        )
        return part.sum(dim=1)


@_triton_jit
def _ts_x_c_kernel(
    X_ptr, C_ptr, Y_ptr, Out_ptr,
    M,
    K: tl.constexpr, N: tl.constexpr,
    KP: tl.constexpr, NP: tl.constexpr,
    BM: tl.constexpr,
    HAS_Y: tl.constexpr,
    ALPHA_Y: tl.constexpr,
    ALPHA_XC: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mm = offs_m < M
    offs_k = tl.arange(0, KP)
    offs_n = tl.arange(0, NP)
    mk = offs_k < K
    mn = offs_n < N

    c = tl.load(C_ptr + b * (K * N) + offs_k[:, None] * N + offs_n[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
    x = tl.load(X_ptr + b * (M * K) + offs_m[:, None] * K + offs_k[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
    out = tl.dot(x, c, input_precision="ieee", out_dtype=tl.float32) * ALPHA_XC
    if HAS_Y:
        y = tl.load(Y_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :], mask=mm[:, None] & mn[None, :], other=0.0)
        out = y * ALPHA_Y + out
    tl.store(Out_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :], out, mask=mm[:, None] & mn[None, :])


def triton_ts_x_c(
    X: torch.Tensor,
    C: torch.Tensor,
    *,
    Y: torch.Tensor | None = None,
    alpha_y: float = 1.0,
    alpha_xc: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast IEEE FP32 tall-skinny ``alpha_y * Y + alpha_xc * (X @ C)``."""
    device = X.device
    with torch.cuda.device(device):
        X_c = X.contiguous()
        C_c = C.contiguous()
        B, M, K = X_c.shape
        N = C_c.shape[2]
        if out is None:
            out = torch.empty((B, M, N), device=device, dtype=torch.float32)
        KP = max(16, triton.next_power_of_2(K))
        NP = max(16, triton.next_power_of_2(N))
        BM = 64 if max(KP, NP) <= 32 else 32
        grid = (B, triton.cdiv(M, BM))
        _ts_x_c_kernel[grid](
            X_c, C_c, Y.contiguous() if Y is not None else X_c, out,
            M, K=K, N=N, KP=KP, NP=NP, BM=BM,
            HAS_Y=(Y is not None), ALPHA_Y=float(alpha_y), ALPHA_XC=float(alpha_xc),
            num_warps=4,
        )
    return out


@_triton_jit
def _gather_bf_fp_kernel(
    ptrs_ptr,
    out_ptr,
    M,
    R: tl.constexpr,
    RP: tl.constexpr,
    BM: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    TRANSPOSE_SRC: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mm = offs_m < M
    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    mask_mr = mm[:, None] & mr[None, :]

    p_i64 = tl.load(ptrs_ptr + b)
    if p_i64 == 0:
        val = tl.zeros((BM, RP), dtype=tl.float32)
    else:
        if DTYPE_CODE == 0:
            src = p_i64.to(tl.pointer_type(tl.float32))
        elif DTYPE_CODE == 1:
            src = p_i64.to(tl.pointer_type(tl.bfloat16))
        else:
            src = p_i64.to(tl.pointer_type(tl.float16))
        if TRANSPOSE_SRC:
            raw = tl.load(src + offs_r[:, None] * M + offs_m[None, :], mask=mr[:, None] & mm[None, :], other=0.0).to(tl.float32)
            val = tl.trans(raw)
        else:
            val = tl.load(src + offs_m[:, None] * R + offs_r[None, :], mask=mask_mr, other=0.0).to(tl.float32)
    tl.store(out_ptr + b * (M * R) + offs_m[:, None] * R + offs_r[None, :], val, mask=mask_mr)


def triton_gather_raw(
    ptrs: torch.Tensor,
    src_dtype: torch.dtype,
    B: int,
    M: int,
    R: int,
    *,
    transpose_src: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``B`` contiguous 2D tensors (pointer array) into ``[B, M, R]`` FP32."""
    device = ptrs.device
    with torch.cuda.device(device):
        if out is None:
            out = torch.empty((B, M, R), device=device, dtype=torch.float32)
        RP = max(16, triton.next_power_of_2(R))
        BM = 64 if RP <= 32 else 32
        _gather_bf_fp_kernel[(B, triton.cdiv(M, BM))](
            ptrs, out, M, R=R, RP=RP, BM=BM,
            DTYPE_CODE=_dtype_code(src_dtype),
            TRANSPOSE_SRC=transpose_src,
            num_warps=4,
        )
    return out
