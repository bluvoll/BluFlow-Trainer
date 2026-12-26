"""RiemannLoRA / Riemannion optimizer and Locally Optimal Initialization (LOI).

Implements the fixed-rank Riemannian manifold optimization framework from:
    Bogachev, Aletov, Molozhavenko, Bobkov, Soboleva, Alanov, & Rakhuba,
    "LoRA meets Riemannion: Muon Optimizer for Parametrization-independent
    Low-Rank Adapters" (RiemannLoRA), arXiv:2507.12142v2.

Key components:
- Canonical gauge ``X = s * B @ A = A_L @ diag(sigma) @ B_R.T`` maintained in FP32
  (or FP64 for FP64 params) and written back in balanced form to standard PEFT
  ``(lora_B, lora_A)`` parameters so exported safetensors remain 100% standard LoRA.
- Exact ``O((m + n) r^2 + r^3)`` manifold updates without ever materializing dense
  ``m x n`` matrices:
    1. Exact Riemannian gradient ``G_t^{Riem} = P_{T_X M_r}(G_euc)`` extracted directly
       from PEFT factor gradients ``(grad_B, grad_A)`` with exact ``scale = alpha / r``
       scaling invariance.
    2. Vector transport of momentum ``M_{t-1}`` via ``ProjectLR``, updated as
       ``M_t = beta * P_T(M_{t-1}) + G_t^{Riem}``.
    3. Algorithm 1 ``OrthoLR`` (two thin QRs + ``2r x 2r`` SVD with rank-deficiency
       masking and deterministic sign canonicalization) followed by Algorithm 2
       ``ProjectLR``: ``M_tilde_t = P_T(Ortho_r(M_t))``.
    4. Exact rank-``r`` SVD retraction ``SVD_r((1 - lr * wd) X_t - eff_lr * M_tilde_t)``
       back onto the fixed-rank manifold ``M_r``.
- Clean step-1 cold start from standard zero-``lora_B`` initialization.
- Internal FP32/Kahan AdamW fallback for unpaired / 1D / norm / bias parameters.
- Section 5 Locally Optimal Initialization (``apply_riemann_loi``) using Theorem 5.1's
  disjoint top-``2r`` gradient singular subspaces with base-weight compensation or
  zero-offset initialization and DDP broadcast.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import math
import re
from typing import Any, Callable, Iterable, Optional
import warnings

import torch
import torch.distributed as dist
from torch import nn
from torch.optim.optimizer import Optimizer

from .mnd import _is_low_precision, _state_dtype_for, load_state_dict_preserve_fp32
from .riemannion_kernels import (
    riemannion_kernels_enabled,
    triton_apply_sign_and_writeback,
    triton_chol1_inv_pair,
    triton_chol2_assemble_k1,
    triton_cholqr_pass1_reorth_dot,
    triton_cholqr_reorth_gram2,
    triton_extract_retract_factors,
    triton_gather_grad_and_proj,
    triton_gather_raw,
    triton_gs2_save_mom_gram,
    triton_jacobi_svd,
    triton_polar_assemble_k2,
    triton_transport_gs1,
    triton_ts_x_c,
    triton_ts_xt_y,
    triton_update_basis_and_argmax,
)


# ---------------------------------------------------------------------------
# Batched low-rank manifold helpers (exact zero-approximation acceleration)
# ---------------------------------------------------------------------------


def _batched_svd_canonical_sign(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched deterministic SVD sign canonicalization along dim=1 of ``U [B, m, k]``."""
    if U.numel() == 0 or S.numel() == 0:
        return U, S, Vh
    idx = U.abs().argmax(dim=1, keepdim=True)  # [B, 1, k]
    col_vals = U.gather(1, idx)  # [B, 1, k]
    signs = torch.where(col_vals < 0, -1.0, 1.0).to(dtype=U.dtype)
    return U * signs, S, Vh * signs.transpose(1, 2)


def _batched_canonicalize_pair(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched deterministic orientation of paired bases ``(A_L [B, m, k], B_R [B, n, k])``."""
    if A_L.numel() == 0:
        return A_L, B_R
    idx = A_L.abs().argmax(dim=1, keepdim=True)
    col_vals = A_L.gather(1, idx)
    signs = torch.where(col_vals < 0, -1.0, 1.0).to(dtype=A_L.dtype)
    return A_L * signs, B_R * signs


def _batched_svd_small(
    K: torch.Tensor,
    *,
    use_triton_jacobi: bool = False,
    svd_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact batched SVD on ``K: [B, N, N]`` selecting the fastest exact backend per size.

    Returns ``(U, S, Vh, conv_mask)`` where ``conv_mask`` is ``None`` for cuSOLVER/LAPACK
    (always sorted descending & converged) or an ``int32[B]`` convergence tensor for
    Triton Jacobi (unsorted).
    """
    N = K.shape[-1]
    if K.device.type == "cuda" and K.dtype == torch.float32:
        if use_triton_jacobi and N <= 64 and riemannion_kernels_enabled(K.device):
            return triton_jacobi_svd(K, scratch=svd_scratch)
        if N <= 32:
            # cuSOLVER cusolverDnSgesvdjBatched (driver=None) is truly GPU-batched for <= 32x32.
            U, S, Vh = torch.linalg.svd(K, full_matrices=False)
            return U, S, Vh, None
        # For N > 32 without Triton (or N > 128), gesvda is 10-35x faster than sequential gesvd,
        # but raises RuntimeError (code 17) on rank-deficient/zero matrices -> exact fallback.
        try:
            U, S, Vh = torch.linalg.svd(K, full_matrices=False, driver="gesvda")
            return U, S, Vh, None
        except RuntimeError:
            pass
    U, S, Vh = torch.linalg.svd(K, full_matrices=False)
    return U, S, Vh, None


def _batched_qr_thin(
    X: torch.Tensor,
    *,
    eps: float = 1e-12,
    use_triton: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched thin QR of ``X: [B, M, R]`` (``M >= R``) via CholeskyQR2 with exact
    per-item Householder ``linalg.qr`` fallback on ill-conditioned/rank-deficient items.
    """
    B, M, R = X.shape
    dtype = X.dtype
    device = X.device
    if M < R or B == 0 or R == 0:
        return torch.linalg.qr(X, mode="reduced")

    can_tri = use_triton and device.type == "cuda" and dtype == torch.float32 and R <= 32
    x_norm = X.flatten(1).norm(dim=1)
    x_active = x_norm > eps
    safe_norm = x_norm.clamp_min(eps)
    X_hat = torch.where(x_active[:, None, None], X / safe_norm[:, None, None], torch.zeros_like(X))

    eye_r = torch.eye(R, device=device, dtype=dtype).unsqueeze(0).expand(B, R, R)
    G1 = triton_ts_xt_y(X_hat, X_hat) if can_tri else torch.bmm(X_hat.transpose(1, 2), X_hat)
    L1, info1 = torch.linalg.cholesky_ex(G1, upper=False)
    d1 = L1.diagonal(dim1=1, dim2=2)
    cond_tol = 1e-6 if dtype == torch.float64 else 1e-3
    ok1 = (info1 == 0) & (d1.amax(dim=1) > 0.0) & (d1.amin(dim=1) > cond_tol * d1.amax(dim=1))
    L1_s = torch.where(ok1[:, None, None], L1, eye_r)
    invL1 = torch.linalg.solve_triangular(L1_s, eye_r, upper=False)
    Q1 = triton_ts_x_c(X_hat, invL1.transpose(1, 2)) if can_tri else torch.bmm(X_hat, invL1.transpose(1, 2))

    G2 = triton_ts_xt_y(Q1, Q1) if can_tri else torch.bmm(Q1.transpose(1, 2), Q1)
    L2, info2 = torch.linalg.cholesky_ex(G2, upper=False)
    ok2 = info2 == 0
    L2_s = torch.where(ok2[:, None, None], L2, eye_r)
    invL2 = torch.linalg.solve_triangular(L2_s, eye_r, upper=False)
    err2 = (G2 - eye_r).abs().amax(dim=(1, 2))
    err2_tol = 1e-4 if dtype == torch.float64 else 0.05

    Q = triton_ts_x_c(Q1, invL2.transpose(1, 2)) if can_tri else torch.bmm(Q1, invL2.transpose(1, 2))
    R_mat = safe_norm[:, None, None] * torch.bmm(L2_s.transpose(1, 2), L1_s.transpose(1, 2))

    ok = x_active & ok1 & ok2 & (err2 < err2_tol)
    if not bool(ok.all().item()):
        bad_idx = (~ok).nonzero(as_tuple=False).flatten()
        Q_bad, R_bad = torch.linalg.qr(X.index_select(0, bad_idx), mode="reduced")
        Q.index_copy_(0, bad_idx, Q_bad)
        R_mat.index_copy_(0, bad_idx, R_bad)
    return Q, R_mat


def _fallback_ortho_retract_single(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
    sigma: torch.Tensor,
    M_dir: torch.Tensor,
    U_pdir: torch.Tensor,
    V_pdir: torch.Tensor,
    *,
    decay_factor: float,
    eff_lr: float,
    eps: float,
    r_eff: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reference Steps 3-4 for a single ill-conditioned/rank-deficient item."""
    U_orth, V_orth = ortho_lr(A_L, B_R, M_dir, U_pdir, V_pdir, eps=eps)
    M_tilde, U_ptilde, V_ptilde = project_lr(U_orth, V_orth, A_L, B_R)
    M_step = torch.diag(decay_factor * sigma) - eff_lr * M_tilde
    U_step = -eff_lr * U_ptilde
    V_step = -eff_lr * V_ptilde
    return retract_svd_lr(A_L, B_R, M_step, U_step, V_step, r_eff, eps=eps)


class _ShapeBucket:
    """Persistent contiguous FP32/FP64 state buffers for a cross-group LoRA shape bucket.

    Individual entries in ``optimizer.state[p_b]`` point to slice views of these
    contiguous buffers so steady-state steps incur zero state gather/scatter copies
    and zero duplicate memory overhead.
    """

    __slots__ = (
        "key",
        "pair_ids",
        "p_as",
        "p_bs",
        "scales",
        "groups",
        "unique_groups",
        "states",
        "A_L",
        "sigma",
        "B_R",
        "mom_P",
        "mom_Q",
        "views_A_L",
        "views_sigma",
        "views_B_R",
        "views_mom_P",
        "views_mom_Q",
        "eye_k",
        "diag_k",
        "pb_ptrs_tuple",
        "pa_ptrs_tuple",
        "pb_ptrs_gpu",
        "pa_ptrs_gpu",
        "svd_scratch",
        "scalars_pin",
        "scalars_gpu",
        "gptrs_pin",
        "gptrs_gpu",
        "last_group_sig",
        "last_eff_lrs",
        "last_decays",
        "last_epses",
        "core_bufs",
    )

    def __init__(
        self,
        key: tuple,
        items: list[tuple[nn.Parameter, nn.Parameter, float, dict[str, Any], dict[str, Any]]],
    ):
        self.key = key
        device, _pa_dt, _pb_dt, state_dtype, m, n, _r, k, _nesterov, _has_mom = key
        B = len(items)
        self.pair_ids = tuple(id(it[1]) for it in items)
        self.p_as = tuple(it[0] for it in items)
        self.p_bs = tuple(it[1] for it in items)
        self.scales = tuple(it[2] for it in items)
        self.groups = tuple(it[3] for it in items)
        seen_g: dict[int, dict[str, Any]] = {}
        for g in self.groups:
            seen_g.setdefault(id(g), g)
        self.unique_groups = tuple(seen_g.values())
        self.states = tuple(it[4] for it in items)

        dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with dev_ctx:
            self.A_L = torch.stack([st["A_L"] for st in self.states], dim=0).contiguous()
            self.sigma = torch.stack([st["sigma"] for st in self.states], dim=0).contiguous()
            self.B_R = torch.stack([st["B_R"] for st in self.states], dim=0).contiguous()

            has_all_mom = all(st.get("mom_P") is not None and st.get("mom_Q") is not None for st in self.states)
            if has_all_mom:
                self.mom_P = torch.stack([st["mom_P"] for st in self.states], dim=0).contiguous()
                self.mom_Q = torch.stack([st["mom_Q"] for st in self.states], dim=0).contiguous()
            else:
                self.mom_P = torch.zeros((B, m, 2 * k), device=device, dtype=state_dtype)
                self.mom_Q = torch.zeros((B, n, 2 * k), device=device, dtype=state_dtype)
                for i, st in enumerate(self.states):
                    if st.get("mom_P") is not None:
                        self.mom_P[i].copy_(st["mom_P"])
                    if st.get("mom_Q") is not None:
                        self.mom_Q[i].copy_(st["mom_Q"])

            self.eye_k = torch.eye(k, device=device, dtype=state_dtype).unsqueeze(0).expand(B, k, k)
            self.diag_k = torch.arange(k, device=device)

        # Rebind optimizer.state[p_b] entries to slice views (0 extra memory, 0 copy).
        v_al, v_sg, v_br, v_mp, v_mq = [], [], [], [], []
        for i, st in enumerate(self.states):
            al_i = self.A_L[i]
            sg_i = self.sigma[i]
            br_i = self.B_R[i]
            mp_i = self.mom_P[i]
            mq_i = self.mom_Q[i]
            st["A_L"] = al_i
            st["sigma"] = sg_i
            st["B_R"] = br_i
            st["mom_P"] = mp_i
            st["mom_Q"] = mq_i
            v_al.append(al_i)
            v_sg.append(sg_i)
            v_br.append(br_i)
            v_mp.append(mp_i)
            v_mq.append(mq_i)
        self.views_A_L = tuple(v_al)
        self.views_sigma = tuple(v_sg)
        self.views_B_R = tuple(v_br)
        self.views_mom_P = tuple(v_mp)
        self.views_mom_Q = tuple(v_mq)

        self.pb_ptrs_tuple: tuple[int, ...] = ()
        self.pa_ptrs_tuple: tuple[int, ...] = ()
        self.pb_ptrs_gpu: Optional[torch.Tensor] = None
        self.pa_ptrs_gpu: Optional[torch.Tensor] = None
        self.svd_scratch: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.scalars_pin: Optional[torch.Tensor] = None
        self.scalars_gpu: Optional[torch.Tensor] = None
        self.gptrs_pin: Optional[torch.Tensor] = None
        self.gptrs_gpu: Optional[torch.Tensor] = None
        self.last_group_sig: Optional[tuple] = None
        self.last_eff_lrs: list[float] = []
        self.last_decays: list[float] = []
        self.last_epses: list[float] = []
        self.core_bufs: Optional[dict[str, Any]] = None

        if device.type == "cuda":
            with torch.cuda.device(device):
                self.scalars_pin = torch.empty((5, B), dtype=state_dtype, pin_memory=True)
                self.scalars_gpu = torch.empty((5, B), device=device, dtype=state_dtype)
                self.gptrs_pin = torch.empty((2, B), dtype=torch.int64, pin_memory=True)
                self.gptrs_gpu = torch.empty((2, B), device=device, dtype=torch.int64)

        if device.type == "cuda" and state_dtype == torch.float32 and 2 * k <= 64 and riemannion_kernels_enabled(device):
            with torch.cuda.device(device):
                p2 = 16
                while p2 < 2 * k:
                    p2 *= 2
                self.svd_scratch = (
                    torch.empty((B, p2, p2), device=device, dtype=torch.float32),
                    torch.empty((B, p2, p2), device=device, dtype=torch.float32),
                )
                # Tiny persistent core workspace (< 3 MB even for B=168, k=32) eliminates ~60 empty() calls/step.
                self.core_bufs = {
                    "chol1": (
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # l1u
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # l1v
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # inv1u_sc_t
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # inv1v_sc_t
                        torch.empty((B,), device=device, dtype=torch.float32),       # unorm
                        torch.empty((B,), device=device, dtype=torch.float32),       # vnorm
                        torch.empty((B,), device=device, dtype=torch.int32),         # ok1u
                        torch.empty((B,), device=device, dtype=torch.int32),         # ok1v
                    ),
                    "inv2u": torch.empty((B, k, k), device=device, dtype=torch.float32),
                    "inv2v": torch.empty((B, k, k), device=device, dtype=torch.float32),
                    "ok_qr": torch.empty((B,), device=device, dtype=torch.int32),
                    "K1": torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                    "K2": torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                    "svd1": (
                        torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B,), device=device, dtype=torch.int32),
                    ),
                    "svd2": (
                        torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B, 2 * k, 2 * k), device=device, dtype=torch.float32),
                        torch.empty((B,), device=device, dtype=torch.int32),
                    ),
                    "retract": (
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # u21
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # u22_eff
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # v21
                        torch.empty((B, k, k), device=device, dtype=torch.float32),  # v22_eff
                        torch.empty((B, k), device=device, dtype=torch.float32),     # sig_next
                        torch.empty((B, k), device=device, dtype=torch.float32),     # root
                        torch.empty((B,), device=device, dtype=torch.int32),         # ok_all
                    ),
                }

    def views_intact(self) -> bool:
        for st, al, sg, br, mp, mq in zip(
            self.states,
            self.views_A_L,
            self.views_sigma,
            self.views_B_R,
            self.views_mom_P,
            self.views_mom_Q,
        ):
            if (
                st.get("A_L") is not al
                or st.get("sigma") is not sg
                or st.get("B_R") is not br
                or st.get("mom_P") is not mp
                or st.get("mom_Q") is not mq
            ):
                return False
        return True

    def param_ptrs_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        cur_b = tuple(p.data_ptr() for p in self.p_bs)
        cur_a = tuple(p.data_ptr() for p in self.p_as)
        if cur_b != self.pb_ptrs_tuple or cur_a != self.pa_ptrs_tuple:
            device = self.A_L.device
            self.pb_ptrs_tuple = cur_b
            self.pa_ptrs_tuple = cur_a
            ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
            with ctx:
                ptrs = torch.tensor([cur_b, cur_a], dtype=torch.int64, pin_memory=(device.type == "cuda"))
                ptrs_gpu = ptrs.to(device, non_blocking=(device.type == "cuda"))
            self.pb_ptrs_gpu = ptrs_gpu[0]
            self.pa_ptrs_gpu = ptrs_gpu[1]
        return self.pb_ptrs_gpu, self.pa_ptrs_gpu

    def upload_grad_ptrs(self, gb_ptrs_list: list[int], ga_ptrs_list: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        self.gptrs_pin[0].copy_(torch.tensor(gb_ptrs_list, dtype=torch.int64))
        self.gptrs_pin[1].copy_(torch.tensor(ga_ptrs_list, dtype=torch.int64))
        self.gptrs_gpu.copy_(self.gptrs_pin, non_blocking=True)
        return self.gptrs_gpu[0], self.gptrs_gpu[1]

    def get_scalars_gpu(
        self,
        m: int,
        n: int,
        eff_scale_fn: Callable[[int, int, str], float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[float], list[float], list[float]]:
        sig = tuple(
            (float(g["lr"]), float(g["weight_decay"]), float(g["beta"]), float(g["eps"]), g["scale_mode"])
            for g in self.unique_groups
        )
        if sig != self.last_group_sig:
            eff_lrs: list[float] = []
            decays: list[float] = []
            betas: list[float] = []
            epses: list[float] = []
            lscales: list[float] = []
            for g, s in zip(self.groups, self.scales):
                lr = float(g["lr"])
                wd = float(g["weight_decay"])
                eff_lrs.append(lr * eff_scale_fn(m, n, g["scale_mode"]))
                decays.append(max(0.0, 1.0 - lr * wd))
                betas.append(float(g["beta"]))
                epses.append(float(g["eps"]))
                lscales.append(float(s))
            self.last_group_sig = sig
            self.last_eff_lrs = eff_lrs
            self.last_decays = decays
            self.last_epses = epses
            pin = self.scalars_pin
            pin[0].copy_(torch.tensor(eff_lrs, dtype=pin.dtype))
            pin[1].copy_(torch.tensor(decays, dtype=pin.dtype))
            pin[2].copy_(torch.tensor(betas, dtype=pin.dtype))
            pin[3].copy_(torch.tensor(epses, dtype=pin.dtype))
            pin[4].copy_(torch.tensor(lscales, dtype=pin.dtype))
            self.scalars_gpu.copy_(pin, non_blocking=True)
        sg = self.scalars_gpu
        return sg[0], sg[1], sg[2], sg[3], sg[4], self.last_eff_lrs, self.last_decays, self.last_epses


# ---------------------------------------------------------------------------
# Low-rank manifold primitives (never materialize m x n matrices)
# ---------------------------------------------------------------------------


def svd_canonical_sign(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fix SVD sign ambiguity deterministically so the largest-magnitude entry in
    each column of ``U`` is nonnegative. Preserves ``U @ diag(S) @ Vh`` exactly and
    keeps factors sign-consistent across DDP ranks and devices.
    """
    if U.numel() == 0 or S.numel() == 0:
        return U, S, Vh
    idx = U.abs().argmax(dim=0)
    col_vals = U.gather(0, idx.unsqueeze(0)).squeeze(0)
    signs = torch.where(col_vals < 0, -1.0, 1.0).to(dtype=U.dtype)
    return U * signs.unsqueeze(0), S, Vh * signs.unsqueeze(1)


def _canonicalize_orthonormal_pair(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically orient paired basis columns ``(A_L, B_R)`` without changing
    ``A_L @ diag(sigma) @ B_R.T``.
    """
    if A_L.numel() == 0:
        return A_L, B_R
    idx = A_L.abs().argmax(dim=0)
    col_vals = A_L.gather(0, idx.unsqueeze(0)).squeeze(0)
    signs = torch.where(col_vals < 0, -1.0, 1.0).to(dtype=A_L.dtype)
    return A_L * signs.unsqueeze(0), B_R * signs.unsqueeze(0)


def tangent_to_factors(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
    M: torch.Tensor,
    U_p: torch.Tensor,
    V_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert tangent vector ``A_L M B_R^T + U_p B_R^T + A_L V_p^T`` to rank-``2r``
    factors ``(P, Q)`` of shapes ``(m, 2r)`` and ``(n, 2r)`` such that ``P @ Q.T``
    equals the tangent vector.
    """
    P = torch.cat([A_L, U_p], dim=1)
    Q = torch.cat([B_R @ M.T + V_p, B_R], dim=1)
    return P, Q


def _tangent_qr_svd(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
    M: torch.Tensor,
    U_p: torch.Tensor,
    V_p: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact thin SVD of a tangent-space matrix ``A_L M B_R^T + U_p B_R^T + A_L V_p^T``
    in ``O((m + n) r^2 + r^3)`` time using two thin QRs and a ``2r x 2r`` SVD.

    Returns ``(Q_L, U_K, S_K, Vh_K, Q_R)`` such that
    ``(Q_L @ U_K) @ diag(S_K) @ (Q_R @ Vh_K.T).T`` equals the tangent matrix.
    """
    r = A_L.shape[1]
    dtype = M.dtype
    device = M.device

    # Re-orthogonalize tangent complements for numerical hygiene.
    U_p = U_p - A_L @ (A_L.T @ U_p)
    V_p = V_p - B_R @ (B_R.T @ V_p)

    # Normalize U_p / V_p before QR so Householder QR stays well-conditioned across
    # arbitrary gradient scales (1e-10 to 1e+5).
    zero_t = torch.zeros((), device=device, dtype=dtype)
    u_norm = U_p.norm()
    v_norm = V_p.norm()
    u_active = u_norm > eps
    v_active = v_norm > eps
    U_hat = torch.where(u_active, U_p / u_norm.clamp_min(eps), torch.zeros_like(U_p))
    V_hat = torch.where(v_active, V_p / v_norm.clamp_min(eps), torch.zeros_like(V_p))
    alpha_u = torch.where(u_active, u_norm, zero_t)
    alpha_v = torch.where(v_active, v_norm, zero_t)

    L_basis = torch.cat([A_L, U_hat], dim=1)  # (m, 2r)
    R_basis = torch.cat([B_R, V_hat], dim=1)  # (n, 2r)
    Q_L, R_L = torch.linalg.qr(L_basis, mode="reduced")
    Q_R, R_R = torch.linalg.qr(R_basis, mode="reduced")

    eye_r = torch.eye(r, device=device, dtype=dtype)
    zero_r = torch.zeros((r, r), device=device, dtype=dtype)
    C = torch.cat(
        [
            torch.cat([M, alpha_v * eye_r], dim=1),
            torch.cat([alpha_u * eye_r, zero_r], dim=1),
        ],
        dim=0,
    )
    K = (R_L @ C) @ R_R.T  # (k_L, k_R) with k_L, k_R <= 2r
    U_K, S_K, Vh_K = torch.linalg.svd(K, full_matrices=False)
    U_K, S_K, Vh_K = svd_canonical_sign(U_K, S_K, Vh_K)
    return Q_L, U_K, S_K, Vh_K, Q_R


def ortho_lr(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
    M: torch.Tensor,
    U_p: torch.Tensor,
    V_p: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 1 (``OrthoLR``) of arXiv:2507.12142v2.

    Computes the low-rank spectral orthogonalization (polar factor)
    ``Ortho_r(xi) = U_orth @ V_orth.T`` of a tangent vector
    ``xi = A_L M B_R^T + U_p B_R^T + A_L V_p^T`` in ``O((m + n) r^2 + r^3)`` time.

    Active singular values of ``U_orth @ V_orth.T`` are ``1.0`` and null singular
    values remain ``0.0`` (preventing noise amplification on rank-deficient steps).
    """
    Q_L, U_K, S_K, Vh_K, Q_R = _tangent_qr_svd(A_L, B_R, M, U_p, V_p, eps=eps)
    dtype = M.dtype
    device = M.device
    if S_K.numel() == 0:
        return Q_L[:, :0], Q_R[:, :0]

    s_max = S_K.max()
    rel_tol = 1e-12 if dtype == torch.float64 else 1e-6
    tol = torch.maximum(torch.tensor(eps, device=device, dtype=dtype), s_max * rel_tol)
    active = (S_K > tol).to(dtype=dtype)

    U_orth = Q_L @ (U_K * active.unsqueeze(0))
    V_orth = Q_R @ Vh_K.T
    return U_orth, V_orth


def ortho_lr_factors(
    L: torch.Tensor,
    R: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """General low-rank polar orthogonalization ``Ortho(L @ R.T) = U_orth @ V_orth.T``
    via two thin QRs and a small ``k x k`` SVD.
    """
    dtype = L.dtype
    device = L.device
    Q_L, R_L = torch.linalg.qr(L, mode="reduced")
    Q_R, R_R = torch.linalg.qr(R, mode="reduced")
    K = R_L @ R_R.T
    U_K, S_K, Vh_K = torch.linalg.svd(K, full_matrices=False)
    U_K, S_K, Vh_K = svd_canonical_sign(U_K, S_K, Vh_K)
    if S_K.numel() == 0:
        return Q_L[:, :0], Q_R[:, :0]
    s_max = S_K.max()
    rel_tol = 1e-12 if dtype == torch.float64 else 1e-6
    tol = torch.maximum(torch.tensor(eps, device=device, dtype=dtype), s_max * rel_tol)
    active = (S_K > tol).to(dtype=dtype)
    return Q_L @ (U_K * active.unsqueeze(0)), Q_R @ Vh_K.T


def project_lr(
    P: torch.Tensor,
    Q: torch.Tensor,
    A_L: torch.Tensor,
    B_R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algorithm 2 (``ProjectLR``) of arXiv:2507.12142v2.

    Computes the exact orthogonal projection ``P_{T_X M_r}(P @ Q.T)`` onto the
    tangent space at ``X = A_L S B_R^T`` in ``O((m + n) r k + r^2 k)`` time without
    materializing ``m x n`` matrices.

    Returns ``(M, U_p, V_p)`` with ``A_L.T @ U_p == 0`` and ``B_R.T @ V_p == 0`` such
    that ``P_{T_X M_r}(P @ Q.T) = A_L M B_R^T + U_p B_R^T + A_L V_p^T``.
    """
    T_L = A_L.T @ P  # (r, k)
    T_R = B_R.T @ Q  # (r, k)
    Z_R = P @ T_R.T  # (m, r) = (P Q^T) B_R
    Z_L = Q @ T_L.T  # (n, r) = (P Q^T)^T A_L
    M = T_L @ T_R.T  # (r, r) = A_L^T (P Q^T) B_R
    U_p = Z_R - A_L @ M
    V_p = Z_L - B_R @ M.T
    # Second Gram-Schmidt pass enforces strict tangent orthogonality to machine precision.
    U_p = U_p - A_L @ (A_L.T @ U_p)
    V_p = V_p - B_R @ (B_R.T @ V_p)
    return M, U_p, V_p


def retract_svd_lr(
    A_L: torch.Tensor,
    B_R: torch.Tensor,
    M: torch.Tensor,
    U_p: torch.Tensor,
    V_p: torch.Tensor,
    rank: int,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact rank-``r`` SVD retraction ``SVD_r(A_L M B_R^T + U_p B_R^T + A_L V_p^T)``
    in ``O((m + n) r^2 + r^3)`` time.

    Returns ``(A_L_next, sigma_next, B_R_next)`` with orthonormal columns in
    ``A_L_next`` and ``B_R_next`` and nonnegative singular values ``sigma_next``.
    """
    Q_L, U_K, S_K, Vh_K, Q_R = _tangent_qr_svd(A_L, B_R, M, U_p, V_p, eps=eps)
    r_eff = min(rank, S_K.shape[0])
    A_L_next = Q_L @ U_K[:, :r_eff]
    sigma_next = S_K[:r_eff].clamp_min(0.0)
    B_R_next = Q_R @ Vh_K[:r_eff, :].T
    A_L_next, B_R_next = _canonicalize_orthonormal_pair(A_L_next, B_R_next)
    return A_L_next, sigma_next, B_R_next


# ---------------------------------------------------------------------------
# LoRA pair discovery and PEFT / LyCORIS interop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoRAPair:
    """Descriptor for one adapted linear layer's ``(lora_A, lora_B)`` parameters."""

    name: str
    param_a: nn.Parameter
    param_b: nn.Parameter
    scale: float
    module: Optional[nn.Module] = None
    base_layer: Optional[nn.Module] = None


def _is_unquantized_dense_linear(layer: Optional[nn.Module]) -> bool:
    """Return True when ``layer`` has a mutable floating-point dense 2D ``weight``."""
    if layer is None or not hasattr(layer, "weight"):
        return False
    if getattr(layer, "_trainer_sdnq_matmul", False):
        return False
    if hasattr(layer, "sdnq_dequantizer"):
        return False
    w = layer.weight
    if w is None or not isinstance(w, torch.Tensor):
        return False
    if hasattr(w, "sdnq_dequantizer") or type(w).__module__.startswith("comfy_kitchen.tensor"):
        return False
    if not w.is_floating_point() or w.ndim != 2:
        return False
    return True


def _extract_scale(module: nn.Module, adapter_name: str, default_scale: float = 1.0) -> float:
    scaling = getattr(module, "scaling", None)
    if isinstance(scaling, dict) and adapter_name in scaling:
        return float(scaling[adapter_name])
    if isinstance(scaling, (int, float)):
        return float(scaling)
    scale = getattr(module, "scale", None)
    if isinstance(scale, (int, float)):
        return float(scale)
    lora_alpha = getattr(module, "lora_alpha", None)
    r_attr = getattr(module, "r", None)
    if isinstance(lora_alpha, dict) and adapter_name in lora_alpha:
        alpha_val = float(lora_alpha[adapter_name])
        r_val = float(r_attr[adapter_name]) if isinstance(r_attr, dict) and adapter_name in r_attr else None
        if r_val and r_val > 0:
            return alpha_val / r_val
    elif isinstance(lora_alpha, (int, float)) and isinstance(r_attr, (int, float)) and r_attr > 0:
        return float(lora_alpha) / float(r_attr)
    return float(default_scale)


def discover_lora_pairs(
    model: nn.Module,
    *,
    adapter_name: str = "default",
    default_scale: float = 1.0,
) -> list[LoRAPair]:
    """Discover all ``(lora_A, lora_B)`` pairs on a PEFT, LyCORIS, or custom LoRA model.

    Handles:
    - PEFT ``LoraLayer`` (``module.lora_A[adapter_name].weight``, ``module.lora_B[adapter_name].weight``)
    - Custom LoRA modules exposing ``module.lora_A`` / ``module.lora_B`` (``nn.Linear`` or ``nn.Parameter``)
    - 2D LyCORIS LoRA modules exposing ``module.lora_down.weight`` / ``module.lora_up.weight``
    """
    unwrapped = model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model
    pairs: list[LoRAPair] = []
    seen_ids: set[tuple[int, int]] = set()

    for name, mod in unwrapped.named_modules():
        p_a: Optional[nn.Parameter] = None
        p_b: Optional[nn.Parameter] = None
        base_layer: Optional[nn.Module] = getattr(mod, "base_layer", None)
        scale = default_scale

        lora_a = getattr(mod, "lora_A", None)
        lora_b = getattr(mod, "lora_B", None)
        if lora_a is not None and lora_b is not None:
            if isinstance(lora_a, nn.ModuleDict) and isinstance(lora_b, nn.ModuleDict):
                if adapter_name in lora_a and adapter_name in lora_b:
                    mod_a = lora_a[adapter_name]
                    mod_b = lora_b[adapter_name]
                    if hasattr(mod_a, "weight") and hasattr(mod_b, "weight"):
                        p_a = mod_a.weight
                        p_b = mod_b.weight
                        scale = _extract_scale(mod, adapter_name, default_scale)
            else:
                cand_a = lora_a.weight if isinstance(lora_a, nn.Module) and hasattr(lora_a, "weight") else lora_a
                cand_b = lora_b.weight if isinstance(lora_b, nn.Module) and hasattr(lora_b, "weight") else lora_b
                if isinstance(cand_a, nn.Parameter) and isinstance(cand_b, nn.Parameter):
                    p_a = cand_a
                    p_b = cand_b
                    scale = _extract_scale(mod, adapter_name, default_scale)
        elif hasattr(mod, "lora_down") and hasattr(mod, "lora_up"):
            mod_a = getattr(mod, "lora_down", None)
            mod_b = getattr(mod, "lora_up", None)
            if (
                isinstance(mod_a, nn.Module)
                and isinstance(mod_b, nn.Module)
                and hasattr(mod_a, "weight")
                and hasattr(mod_b, "weight")
            ):
                p_a = mod_a.weight
                p_b = mod_b.weight
                scale = _extract_scale(mod, adapter_name, default_scale)
                org = getattr(mod, "org_module", None)
                if isinstance(org, (list, tuple)) and org:
                    base_layer = org[0]
                elif isinstance(org, nn.Module):
                    base_layer = org

        if p_a is None or p_b is None:
            continue
        if p_a.ndim != 2 or p_b.ndim != 2:
            continue
        if p_a.shape[0] != p_b.shape[1]:
            continue
        key = (id(p_a), id(p_b))
        if key in seen_ids:
            continue
        seen_ids.add(key)
        pairs.append(
            LoRAPair(
                name=name,
                param_a=p_a,
                param_b=p_b,
                scale=float(scale),
                module=mod,
                base_layer=base_layer,
            )
        )
    return pairs


def _write_balanced_factors(
    p_a: torch.Tensor,
    p_b: torch.Tensor,
    A_L: torch.Tensor,
    sigma: torch.Tensor,
    B_R: torch.Tensor,
    scale: float,
) -> None:
    """Write canonical gauge ``X = A_L @ diag(sigma) @ B_R.T`` back to PEFT weights
    ``(lora_A, lora_B)`` in balanced form such that ``scale * B @ A == X``.
    """
    r_full = p_a.shape[0]
    r_eff = sigma.shape[0]
    root = torch.sqrt((sigma.clamp_min(0.0)) / float(scale))
    B_fp = A_L * root.unsqueeze(0)  # (m, r_eff)
    A_fp = root.unsqueeze(1) * B_R.T  # (r_eff, n)
    if r_eff == r_full:
        p_b.data.copy_(B_fp.to(dtype=p_b.dtype))
        p_a.data.copy_(A_fp.to(dtype=p_a.dtype))
    else:
        p_b.data.zero_()
        p_a.data.zero_()
        p_b.data[:, :r_eff].copy_(B_fp.to(dtype=p_b.dtype))
        p_a.data[:r_eff, :].copy_(A_fp.to(dtype=p_a.dtype))


def _adamw_fallback_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    use_kahan: bool,
) -> None:
    """Internal FP32-state / Kahan-compensated AdamW fallback for unpaired parameters."""
    state_dtype = _state_dtype_for(p)
    needs_kahan = use_kahan and _is_low_precision(p.dtype)
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=state_dtype)
        state["exp_avg_sq"] = torch.zeros(p.shape, device=p.device, dtype=state_dtype)
    if needs_kahan and "kahan_comp" not in state:
        state["kahan_comp"] = torch.zeros(p.shape, device=p.device, dtype=state_dtype)

    state["step"] += 1
    step = int(state["step"])
    beta1, beta2 = betas
    g = grad.detach().to(dtype=state_dtype)

    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

    bias_c1 = 1.0 - beta1 ** step
    bias_c2 = 1.0 - beta2 ** step
    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
    step_size = lr / bias_c1

    if p.dtype == state_dtype:
        if weight_decay != 0.0:
            p.data.mul_(1.0 - lr * weight_decay)
        p.data.addcdiv_(exp_avg, denom, value=-step_size)
    else:
        p_fp = p.data.to(dtype=state_dtype)
        if needs_kahan:
            p_fp.add_(state["kahan_comp"])
        if weight_decay != 0.0:
            p_fp.mul_(1.0 - lr * weight_decay)
        p_fp.addcdiv_(exp_avg, denom, value=-step_size)
        p_low = p_fp.to(dtype=p.dtype)
        if needs_kahan:
            state["kahan_comp"].copy_(p_fp - p_low.to(dtype=state_dtype))
        p.data.copy_(p_low)


# ---------------------------------------------------------------------------
# Riemannion Optimizer
# ---------------------------------------------------------------------------


_LORA_PAIR_NAME_RE = re.compile(r"^(.*)\.(lora_A|lora_B)\.([^.]+)\.weight$")
_LYCORIS_PAIR_NAME_RE = re.compile(r"^(.*)\.(lora_down|lora_up)\.weight$")


class Riemannion(Optimizer):
    """RiemannLoRA / Riemannion optimizer on the fixed-rank matrix manifold ``M_r``.

    Generalizes Muon directly onto ``M_r = {X in R^{m x n} : rank(X) = r}`` for
    paired LoRA factors ``(lora_A, lora_B)`` with ``Delta W = scale * B @ A``,
    while automatically stepping any unpaired / 1D / norm / bias parameters using
    an internal FP32/Kahan AdamW fallback.

    Args:
        params: Iterable of parameters or parameter-group dicts.
        lr: Learning rate (default: ``1e-3``).
        beta: Riemannian momentum decay in ``[0, 1)`` (default: ``0.95``).
        betas: Optional ``(beta_riemann, beta2_adamw)`` tuple (takes precedence over
            ``beta`` / ``adamw_betas[1]`` when passed, e.g. from ``OptimizerConfig``).
        eps: Numerical tolerance floor (default: ``1e-8``).
        weight_decay: Decoupled weight decay coefficient (default: ``0.01``).
        nesterov: Use Nesterov lookahead ``G_t + beta * M_t`` before orthogonalization
            (default: ``False``).
        scale_mode: Optional aspect-ratio update scale: ``"none"`` (default, ``1.0``),
            ``"muon"`` (``sqrt(max(1, m/n))``), or ``"rms"`` (``0.2 * sqrt(max(m, n))``).
        adamw_lr: Optional separate LR for unpaired fallback parameters (scales with
            LR schedules relative to the group's initial ``lr``).
        adamw_betas: ``(beta1, beta2)`` for the internal AdamW fallback (default: ``(0.9, 0.999)``).
        use_kahan: Maintain FP32 Kahan residuals for low-precision unpaired parameters
            (default: ``True``; LoRA pairs always keep FP32 master manifold factors).
        model: Optional model from which to auto-discover ``(lora_A, lora_B, scale)`` pairs.
        lora_pairs: Optional explicit iterable of ``(param_a, param_b)`` or
            ``(param_a, param_b, scale)`` tuples (or ``LoRAPair`` instances).
        adapter_name: PEFT adapter name when discovering from ``model`` (default: ``"default"``).
        default_lora_scale: Fallback PEFT scaling if omitted on explicit pairs (default: ``1.0``).
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        beta: float = 0.95,
        betas: Optional[tuple[float, float]] = None,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        nesterov: bool = False,
        scale_mode: str = "none",
        adamw_lr: Optional[float] = None,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        use_kahan: bool = True,
        model: Optional[nn.Module] = None,
        lora_pairs: Optional[Iterable[Any]] = None,
        adapter_name: str = "default",
        default_lora_scale: float = 1.0,
    ):
        if betas is not None:
            if len(betas) != 2:
                raise ValueError(f"Riemannion betas must be a 2-tuple, got {betas!r}")
            beta = float(betas[0])
            adamw_betas = (min(float(betas[0]), 0.95), float(betas[1]))

        if lr < 0.0 or not math.isfinite(lr):
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta: {beta}; expected 0 <= beta < 1")
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0 or not math.isfinite(weight_decay):
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if scale_mode not in ("none", "muon", "rms"):
            raise ValueError(f"Invalid scale_mode: {scale_mode!r}; expected 'none', 'muon', or 'rms'")
        if adamw_lr is not None and (adamw_lr < 0.0 or not math.isfinite(adamw_lr)):
            raise ValueError(f"Invalid adamw_lr: {adamw_lr}")
        if len(adamw_betas) != 2 or not (0.0 <= adamw_betas[0] < 1.0 and 0.0 <= adamw_betas[1] < 1.0):
            raise ValueError(f"Invalid adamw_betas: {adamw_betas!r}")
        if default_lora_scale <= 0.0 or not math.isfinite(default_lora_scale):
            raise ValueError(f"Invalid default_lora_scale: {default_lora_scale}")

        defaults = dict(
            lr=lr,
            beta=beta,
            eps=eps,
            weight_decay=weight_decay,
            nesterov=bool(nesterov),
            scale_mode=scale_mode,
            adamw_lr=adamw_lr,
            adamw_betas=(float(adamw_betas[0]), float(adamw_betas[1])),
            use_kahan=bool(use_kahan),
        )
        self._bucket_cache: dict[tuple, _ShapeBucket] = {}
        self._fast_plan: Optional[tuple[list[_ShapeBucket], list[tuple[nn.Parameter, dict[str, Any]]]]] = None
        super().__init__(params, defaults)
        for group in self.param_groups:
            group.setdefault("_base_lr", group["lr"])

        self._default_lora_scale = float(default_lora_scale)
        # Maps id(param_b) -> (param_a, param_b, scale) and tracks all paired param ids.
        self._pairs_by_b: dict[int, tuple[nn.Parameter, nn.Parameter, float]] = {}
        self._paired_param_ids: set[int] = set()

        # Bind any explicit pairs from param_groups, constructor args, param_names, or model.
        for group in self.param_groups:
            group_pairs = group.pop("lora_pairs", None)
            if group_pairs:
                self.register_lora_pairs(group_pairs)
        if lora_pairs is not None:
            self.register_lora_pairs(lora_pairs)
        if model is not None:
            self.bind_model(model, adapter_name=adapter_name)
        else:
            self._auto_discover_from_param_names()

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        lr: float = 1e-3,
        *,
        adapter_name: str = "default",
        **kwargs: Any,
    ) -> "Riemannion":
        """Construct a ``Riemannion`` optimizer directly from a model's trainable parameters."""
        trainable = [p for p in model.parameters() if p.requires_grad]
        return cls(trainable, lr=lr, model=model, adapter_name=adapter_name, **kwargs)

    def _param_set(self) -> set[int]:
        return {id(p) for g in self.param_groups for p in g["params"]}

    def register_lora_pairs(self, pairs: Iterable[Any]) -> int:
        """Register explicit ``(lora_A, lora_B[, scale])`` pairs or ``LoRAPair`` objects.

        Only pairs where BOTH parameters belong to this optimizer's ``param_groups``
        are bound as manifold pairs (if one half is missing, e.g. in a partitioned
        sub-optimizer, the present parameter cleanly uses the AdamW fallback).
        """
        owned = self._param_set()
        added = 0
        for item in pairs:
            if isinstance(item, LoRAPair):
                p_a, p_b, scale = item.param_a, item.param_b, item.scale
            elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
                p_a, p_b = item[0], item[1]
                scale = float(item[2]) if len(item) == 3 else self._default_lora_scale
            else:
                raise ValueError(
                    "Each lora_pair must be a LoRAPair or (param_a, param_b[, scale]) tuple"
                )
            if scale <= 0.0 or not math.isfinite(scale):
                raise ValueError(f"Invalid LoRA scale: {scale}")
            if id(p_a) not in owned or id(p_b) not in owned:
                continue
            if p_a.ndim != 2 or p_b.ndim != 2 or p_a.shape[0] != p_b.shape[1]:
                raise ValueError(
                    f"Incompatible LoRA pair shapes: lora_A={tuple(p_a.shape)}, lora_B={tuple(p_b.shape)}"
                )
            if id(p_a) == id(p_b):
                raise ValueError("lora_A and lora_B must be distinct parameters")
            self._pairs_by_b[id(p_b)] = (p_a, p_b, float(scale))
            self._paired_param_ids.add(id(p_a))
            self._paired_param_ids.add(id(p_b))
            added += 1
        if added:
            self._invalidate_bucket_cache()
        return added

    def _invalidate_bucket_cache(self) -> None:
        self._bucket_cache.clear()
        self._fast_plan = None

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self.param_groups[-1].setdefault("_base_lr", self.param_groups[-1]["lr"])
        self._invalidate_bucket_cache()

    def bind_model(self, model: nn.Module, *, adapter_name: str = "default") -> int:
        """Discover and bind all PEFT / LyCORIS / custom LoRA pairs from ``model``."""
        pairs = discover_lora_pairs(
            model, adapter_name=adapter_name, default_scale=self._default_lora_scale
        )
        return self.register_lora_pairs(pairs)

    def _auto_discover_from_param_names(self) -> None:
        """If param_groups carry standard ``param_names``, bind unambiguous PEFT/LyCORIS pairs."""
        by_key: dict[tuple[str, str], dict[str, nn.Parameter]] = {}
        for group in self.param_groups:
            names = group.get("param_names")
            if not names or len(names) != len(group["params"]):
                continue
            for name, p in zip(names, group["params"]):
                m = _LORA_PAIR_NAME_RE.match(name)
                if m:
                    prefix, side, adapter = m.groups()
                    by_key.setdefault((prefix, adapter), {})[side] = p
                    continue
                m2 = _LYCORIS_PAIR_NAME_RE.match(name)
                if m2:
                    prefix, side = m2.groups()
                    mapped = "lora_A" if side == "lora_down" else "lora_B"
                    by_key.setdefault((prefix, "lycoris"), {})[mapped] = p
        pairs = []
        for entry in by_key.values():
            if "lora_A" in entry and "lora_B" in entry:
                p_a, p_b = entry["lora_A"], entry["lora_B"]
                scale = float(getattr(p_b, "_lora_scale", self._default_lora_scale))
                pairs.append((p_a, p_b, scale))
        if pairs:
            self.register_lora_pairs(pairs)

    @property
    def num_lora_pairs(self) -> int:
        return len(self._pairs_by_b)

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        # Detach any bucket slice views into standalone storages so saved checkpoints
        # match reference Riemannion's exact per-parameter storage layout.
        for entry in sd["state"].values():
            if not isinstance(entry, dict):
                continue
            for k, v in list(entry.items()):
                if isinstance(v, torch.Tensor) and v.untyped_storage().nbytes() > v.numel() * v.element_size():
                    entry[k] = v.detach().clone()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_state_dict_preserve_fp32(self, state_dict)
        for group in self.param_groups:
            group.setdefault("_base_lr", group["lr"])
        self._invalidate_bucket_cache()

    @staticmethod
    def _effective_scale(m: int, n: int, scale_mode: str) -> float:
        if scale_mode == "muon":
            return math.sqrt(max(1.0, float(m) / float(n)))
        if scale_mode == "rms":
            return 0.2 * math.sqrt(float(max(m, n)))
        return 1.0

    def _step_lora_pair(
        self,
        p_a: nn.Parameter,
        p_b: nn.Parameter,
        lora_scale: float,
        group: dict[str, Any],
    ) -> None:
        g_a_raw = p_a.grad
        g_b_raw = p_b.grad
        if g_a_raw is None and g_b_raw is None:
            return
        if (g_a_raw is not None and g_a_raw.is_sparse) or (g_b_raw is not None and g_b_raw.is_sparse):
            raise RuntimeError("Riemannion does not support sparse gradients")
        if p_a.is_complex() or p_b.is_complex():
            raise RuntimeError("Riemannion does not support complex parameters")

        state_dtype = _state_dtype_for(p_b)
        device = p_b.device
        m, r = p_b.shape
        n = p_a.shape[1]
        r_eff = min(r, m, n)

        g_b = (
            g_b_raw.detach().to(device=device, dtype=state_dtype)
            if g_b_raw is not None
            else torch.zeros((m, r), device=device, dtype=state_dtype)
        )
        g_a = (
            g_a_raw.detach().to(device=device, dtype=state_dtype)
            if g_a_raw is not None
            else torch.zeros((r, n), device=device, dtype=state_dtype)
        )

        lr = float(group["lr"])
        beta = float(group["beta"])
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        nesterov = bool(group["nesterov"])
        eff_lr = lr * self._effective_scale(m, n, group["scale_mode"])
        rcond = 1e-12 if state_dtype == torch.float64 else 1e-6

        state = self.state[p_b]
        initialized = bool(state.get("is_initialized", 0))

        # ------------------------------------------------------------------
        # Step 1 / uninitialized manifold entry (cold start or arbitrary init)
        # ------------------------------------------------------------------
        if not initialized:
            B_fp = p_b.detach().to(device=device, dtype=state_dtype)
            A_fp = p_a.detach().to(device=device, dtype=state_dtype)
            b_norm = float(B_fp.norm().item())
            a_norm = float(A_fp.norm().item())

            if b_norm <= eps and a_norm > eps:
                # Standard PEFT cold start: lora_B == 0, lora_A != 0.
                # g_B = s * G_euc @ A^T -> recover G_euc @ Q_A = (1/s) * g_B @ R_A^+
                Q_A, R_A = torch.linalg.qr(A_fp.T, mode="reduced")  # Q_A: (n, r_a), R_A: (r_a, r)
                Z_R = (g_b / lora_scale) @ torch.linalg.pinv(R_A, rcond=rcond)  # (m, r_a)
                if float(Z_R.norm().item()) <= eps:
                    return
                U_1, S_1, Vh_1 = torch.linalg.svd(Z_R, full_matrices=False)
                U_1, S_1, Vh_1 = svd_canonical_sign(U_1, S_1, Vh_1)
                k = min(r_eff, S_1.shape[0])
                U_1 = U_1[:, :k]
                S_1 = S_1[:k]
                V_1 = Vh_1[:k, :].T
                B_R_1 = Q_A @ V_1

                s_max = S_1.max()
                tol = torch.maximum(
                    torch.tensor(eps, device=device, dtype=state_dtype), s_max * rcond
                )
                active = (S_1 > tol).to(dtype=state_dtype)

                # X_1 = -eff_lr * U_1 diag(active) B_R_1^T = (-U_1) diag(eff_lr * active) B_R_1^T
                A_L_next, B_R_next = _canonicalize_orthonormal_pair(-U_1, B_R_1)
                sigma_next = eff_lr * active

                # Store initial momentum M_1 = +G_1^{cold} = U_1 diag(S_1) B_R_1^T
                mom_P = torch.cat([U_1 * S_1.unsqueeze(0), torch.zeros_like(U_1)], dim=1)
                mom_Q = torch.cat([B_R_1, torch.zeros_like(B_R_1)], dim=1)

                state["step"] = int(state.get("step", 0)) + 1
                state["is_initialized"] = 1
                state["A_L"] = A_L_next
                state["sigma"] = sigma_next
                state["B_R"] = B_R_next
                state["mom_P"] = mom_P
                state["mom_Q"] = mom_Q
                _write_balanced_factors(p_a, p_b, A_L_next, sigma_next, B_R_next, lora_scale)
                return

            if a_norm <= eps and b_norm > eps:
                # Reverse cold start: lora_A == 0, lora_B != 0.
                Q_B, R_B = torch.linalg.qr(B_fp, mode="reduced")  # Q_B: (m, r_b), R_B: (r_b, r)
                Z_L = (g_a.T / lora_scale) @ torch.linalg.pinv(R_B, rcond=rcond)  # (n, r_b)
                if float(Z_L.norm().item()) <= eps:
                    return
                # G_1^{cold} = Q_B @ Z_L.T
                U_1, S_1, Vh_1 = torch.linalg.svd(Z_L.T, full_matrices=False)
                U_1, S_1, Vh_1 = svd_canonical_sign(U_1, S_1, Vh_1)
                k = min(r_eff, S_1.shape[0])
                A_L_1 = Q_B @ U_1[:, :k]
                S_1 = S_1[:k]
                B_R_1 = Vh_1[:k, :].T

                s_max = S_1.max()
                tol = torch.maximum(
                    torch.tensor(eps, device=device, dtype=state_dtype), s_max * rcond
                )
                active = (S_1 > tol).to(dtype=state_dtype)

                A_L_next, B_R_next = _canonicalize_orthonormal_pair(-A_L_1, B_R_1)
                sigma_next = eff_lr * active

                mom_P = torch.cat([A_L_1 * S_1.unsqueeze(0), torch.zeros_like(A_L_1)], dim=1)
                mom_Q = torch.cat([B_R_1, torch.zeros_like(B_R_1)], dim=1)

                state["step"] = int(state.get("step", 0)) + 1
                state["is_initialized"] = 1
                state["A_L"] = A_L_next
                state["sigma"] = sigma_next
                state["B_R"] = B_R_next
                state["mom_P"] = mom_P
                state["mom_Q"] = mom_Q
                _write_balanced_factors(p_a, p_b, A_L_next, sigma_next, B_R_next, lora_scale)
                return

            if a_norm <= eps and b_norm <= eps:
                # Both factors identically zero -> zero gradients; cannot pick subspace yet.
                return

            # Both A and B nonzero (e.g. LOI or arbitrary rank-r init):
            # Factorize X_0 = s * B @ A into canonical SVD gauge A_L @ diag(sigma) @ B_R^T
            # and recover exact Z_R = G_euc @ B_R and Z_L = G_euc^T @ A_L.
            Q_B, R_B = torch.linalg.qr(B_fp, mode="reduced")  # Q_B: (m, r_b), R_B: (r_b, r)
            Q_A, R_A = torch.linalg.qr(A_fp.T, mode="reduced")  # Q_A: (n, r_a), R_A: (r_a, r)
            S_core = lora_scale * (R_B @ R_A.T)
            U_S, S_vals, Vh_S = torch.linalg.svd(S_core, full_matrices=False)
            U_S, S_vals, Vh_S = svd_canonical_sign(U_S, S_vals, Vh_S)
            k = min(r_eff, S_vals.shape[0])
            U_S = U_S[:, :k]
            S_vals = S_vals[:k]
            V_S = Vh_S[:k, :].T

            A_L = Q_B @ U_S  # (m, k)
            B_R = Q_A @ V_S  # (n, k)
            sigma = S_vals  # (k,)

            if float(sigma.max().item()) <= eps:
                # Degenerate B @ A == 0 even though A, B != 0 -> fallback to column space of A.
                Z_R = (g_b / lora_scale) @ torch.linalg.pinv(R_A, rcond=rcond)
                if float(Z_R.norm().item()) <= eps:
                    return
                U_1, S_1, Vh_1 = torch.linalg.svd(Z_R, full_matrices=False)
                U_1, S_1, Vh_1 = svd_canonical_sign(U_1, S_1, Vh_1)
                k1 = min(r_eff, S_1.shape[0])
                U_1, S_1, B_R_1 = U_1[:, :k1], S_1[:k1], Q_A @ Vh_1[:k1, :].T
                s_max = S_1.max()
                tol = torch.maximum(
                    torch.tensor(eps, device=device, dtype=state_dtype), s_max * rcond
                )
                active = (S_1 > tol).to(dtype=state_dtype)
                A_L_next, B_R_next = _canonicalize_orthonormal_pair(-U_1, B_R_1)
                sigma_next = eff_lr * active
                state["step"] = int(state.get("step", 0)) + 1
                state["is_initialized"] = 1
                state["A_L"] = A_L_next
                state["sigma"] = sigma_next
                state["B_R"] = B_R_next
                state["mom_P"] = torch.cat([U_1 * S_1.unsqueeze(0), torch.zeros_like(U_1)], dim=1)
                state["mom_Q"] = torch.cat([B_R_1, torch.zeros_like(B_R_1)], dim=1)
                _write_balanced_factors(p_a, p_b, A_L_next, sigma_next, B_R_next, lora_scale)
                return

            # B = A_L @ C_B, A^T = B_R @ C_A^T where C_B = U_S^T R_B, C_A^T = V_S^T R_A.
            C_B = U_S.T @ R_B  # (k, r)
            C_A_T = V_S.T @ R_A  # (k, r)
            Z_R = (g_b / lora_scale) @ torch.linalg.pinv(C_A_T, rcond=rcond)  # (m, k)
            Z_L = (g_a.T / lora_scale) @ torch.linalg.pinv(C_B, rcond=rcond)  # (n, k)
            prev_mom_P: Optional[torch.Tensor] = None
            prev_mom_Q: Optional[torch.Tensor] = None
        else:
            # ------------------------------------------------------------------
            # Step 2+: master canonical gauge A_L @ diag(sigma) @ B_R^T in FP32
            # ------------------------------------------------------------------
            A_L = state["A_L"]
            sigma = state["sigma"]
            B_R = state["B_R"]
            k = sigma.shape[0]

            # Balanced gauge writeback wrote:
            #   B[:, :k] = A_L diag(sqrt(sigma / s))
            #   A[:k, :] = diag(sqrt(sigma / s)) B_R^T
            # So g_B[:, :k] = G_euc B_R diag(sqrt(s * sigma))
            #    g_A[:k, :] = diag(sqrt(s * sigma)) A_L^T G_euc
            denom = torch.sqrt((lora_scale * sigma).clamp_min(0.0))
            inv_tol = max(eps, 1e-12)
            inv_scale = torch.where(
                denom > inv_tol,
                1.0 / denom.clamp_min(inv_tol),
                torch.zeros_like(denom),
            )
            Z_R = g_b[:, :k] * inv_scale.unsqueeze(0)  # (m, k) = G_euc @ B_R
            Z_L = g_a[:k, :].T * inv_scale.unsqueeze(0)  # (n, k) = G_euc^T @ A_L
            prev_mom_P = state.get("mom_P")
            prev_mom_Q = state.get("mom_Q")

        # ------------------------------------------------------------------
        # 1. Exact Riemannian gradient G_t^{Riem} = P_{T_X M_r}(G_euc)
        # ------------------------------------------------------------------
        M_lr = A_L.T @ Z_R  # (k, k)
        M_rl = Z_L.T @ B_R  # (k, k)
        M_g = 0.5 * (M_lr + M_rl)
        U_pg = Z_R - A_L @ M_lr
        V_pg = Z_L - B_R @ M_rl.T
        U_pg = U_pg - A_L @ (A_L.T @ U_pg)
        V_pg = V_pg - B_R @ (B_R.T @ V_pg)

        # ------------------------------------------------------------------
        # 2. Vector transport momentum M_{t-1} via ProjectLR & accumulate
        # ------------------------------------------------------------------
        if prev_mom_P is not None and prev_mom_Q is not None and beta > 0.0:
            M_tr, U_ptr, V_ptr = project_lr(prev_mom_P, prev_mom_Q, A_L, B_R)
            M_m = beta * M_tr + M_g
            U_pm = beta * U_ptr + U_pg
            V_pm = beta * V_ptr + V_pg
        else:
            M_m, U_pm, V_pm = M_g, U_pg, V_pg

        mom_P_next, mom_Q_next = tangent_to_factors(A_L, B_R, M_m, U_pm, V_pm)

        if nesterov and beta > 0.0:
            M_dir = M_g + beta * M_m
            U_pdir = U_pg + beta * U_pm
            V_pdir = V_pg + beta * V_pm
        else:
            M_dir, U_pdir, V_pdir = M_m, U_pm, V_pm

        # ------------------------------------------------------------------
        # 3. Algorithm 1 OrthoLR -> Algorithm 2 ProjectLR
        # ------------------------------------------------------------------
        U_orth, V_orth = ortho_lr(A_L, B_R, M_dir, U_pdir, V_pdir, eps=eps)
        M_tilde, U_ptilde, V_ptilde = project_lr(U_orth, V_orth, A_L, B_R)

        # ------------------------------------------------------------------
        # 4. Exact rank-r SVD retraction with optional decoupled weight decay
        # ------------------------------------------------------------------
        decay_factor = max(0.0, 1.0 - lr * weight_decay)
        M_step = torch.diag(decay_factor * sigma) - eff_lr * M_tilde
        U_step = -eff_lr * U_ptilde
        V_step = -eff_lr * V_ptilde

        A_L_next, sigma_next, B_R_next = retract_svd_lr(
            A_L, B_R, M_step, U_step, V_step, r_eff, eps=eps
        )

        state["step"] = int(state.get("step", 0)) + 1
        state["is_initialized"] = 1
        state["A_L"] = A_L_next
        state["sigma"] = sigma_next
        state["B_R"] = B_R_next
        state["mom_P"] = mom_P_next
        state["mom_Q"] = mom_Q_next

        _write_balanced_factors(p_a, p_b, A_L_next, sigma_next, B_R_next, lora_scale)

    def _collect_bucket_scalars(
        self,
        groups: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        scales: tuple[float, ...] | list[float],
        m: int,
        n: int,
        device: torch.device,
        state_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[float], list[float], list[float]]:
        eff_lrs: list[float] = []
        decays: list[float] = []
        betas: list[float] = []
        epses: list[float] = []
        lscales: list[float] = []
        for g, s in zip(groups, scales):
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            eff_lrs.append(lr * self._effective_scale(m, n, g["scale_mode"]))
            decays.append(max(0.0, 1.0 - lr * wd))
            betas.append(float(g["beta"]))
            epses.append(float(g["eps"]))
            lscales.append(float(s))
        packed = torch.tensor(
            [eff_lrs, decays, betas, epses, lscales],
            dtype=state_dtype,
        ).to(device=device, non_blocking=(device.type == "cuda"))
        return packed[0], packed[1], packed[2], packed[3], packed[4], eff_lrs, decays, epses

    def _step_bucket_triton(
        self,
        bucket: _ShapeBucket,
        has_prev_mom: bool,
        nesterov: bool,
        eff_lr: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        eps: torch.Tensor,
        lora_scale: torch.Tensor,
        eff_lrs_py: list[float],
        decays_py: list[float],
        epses_py: list[float],
        gb_ptrs: torch.Tensor,
        ga_ptrs: torch.Tensor,
        grad_b_dtype: torch.dtype,
        grad_a_dtype: torch.dtype,
    ) -> None:
        """Exact fused Triton + In-Register CholeskyQR2 + Batched Jacobi SVD path (CUDA FP32, r <= 32)."""
        device, p_a_dtype, p_b_dtype, _st_dt, m, n, _r, k, _nest, _hm = bucket.key
        B = len(bucket.p_bs)
        A_L = bucket.A_L
        sigma = bucket.sigma
        B_R = bucket.B_R
        mom_P = bucket.mom_P
        mom_Q = bucket.mom_Q
        cb = bucket.core_bufs

        # 0 + 1 + 2a. Fused gauge rescale + grad gather -> Z_R, Z_L AND A_L^T @ (Z_R, mom_P), B_R^T @ (Z_L, mom_Q)
        Z_R = torch.empty((B, m, k), device=device, dtype=torch.float32)
        Z_L = torch.empty((B, n, k), device=device, dtype=torch.float32)
        M_lr, T_L0, T_L1 = triton_gather_grad_and_proj(
            gb_ptrs, grad_b_dtype, sigma, lora_scale, eps, A_L, mom_P if has_prev_mom else None, Z_R, transpose_src=False
        )
        M_rl_t, T_R0, T_R1 = triton_gather_grad_and_proj(
            ga_ptrs, grad_a_dtype, sigma, lora_scale, eps, B_R, mom_Q if has_prev_mom else None, Z_L, transpose_src=True
        )
        M_rl = M_rl_t.transpose(1, 2)
        M_g = 0.5 * (M_lr + M_rl)

        if has_prev_mom:
            M_tr = torch.bmm(T_L0, T_R0.transpose(1, 2)) + torch.bmm(T_L1, T_R1.transpose(1, 2))
            M_m = beta[:, None, None] * M_tr + M_g
        else:
            M_tr = None
            M_m = M_g

        # 2b. Vector transport + 2-pass GS + save mom_P/mom_Q + raw Gram G1 & amax
        if not nesterov:
            M_sub_u = (beta[:, None, None] * M_tr + M_lr) if has_prev_mom else M_lr
            M_sub_v = (beta[:, None, None] * M_tr.transpose(1, 2) + M_rl_t) if has_prev_mom else M_rl_t
            C_u = triton_transport_gs1(
                Z_R, A_L,
                mom_P if has_prev_mom else None,
                T_R0 if has_prev_mom else None,
                T_R1 if has_prev_mom else None,
                M_sub_u, beta,
            )
            C_v = triton_transport_gs1(
                Z_L, B_R,
                mom_Q if has_prev_mom else None,
                T_L0 if has_prev_mom else None,
                T_L1 if has_prev_mom else None,
                M_sub_v, beta,
            )
            G1_u_raw, u_amax = triton_gs2_save_mom_gram(Z_R, A_L, C_u, mom_P, is_v_side=False)
            G1_v_raw, v_amax = triton_gs2_save_mom_gram(
                Z_L, B_R, C_v, mom_Q, is_v_side=True, m_m=M_m
            )
            M_dir = M_m
            U_pdir = Z_R
            V_pdir = Z_L
        else:
            U_pg = triton_ts_x_c(A_L, M_lr, Y=Z_R, alpha_y=1.0, alpha_xc=-1.0)
            U_pg = triton_ts_x_c(A_L, triton_ts_xt_y(A_L, U_pg), Y=U_pg, alpha_y=1.0, alpha_xc=-1.0, out=U_pg)
            V_pg = triton_ts_x_c(B_R, M_rl_t, Y=Z_L, alpha_y=1.0, alpha_xc=-1.0)
            V_pg = triton_ts_x_c(B_R, triton_ts_xt_y(B_R, V_pg), Y=V_pg, alpha_y=1.0, alpha_xc=-1.0, out=V_pg)
            if has_prev_mom:
                T_R_t = torch.cat([T_R0, T_R1], dim=2).transpose(1, 2).contiguous()
                T_L_t = torch.cat([T_L0, T_L1], dim=2).transpose(1, 2).contiguous()
                Z_R_tr = triton_ts_x_c(mom_P, T_R_t)
                Z_L_tr = triton_ts_x_c(mom_Q, T_L_t)
                U_ptr = triton_ts_x_c(A_L, M_tr, Y=Z_R_tr, alpha_y=1.0, alpha_xc=-1.0, out=Z_R_tr)
                U_ptr = triton_ts_x_c(A_L, triton_ts_xt_y(A_L, U_ptr), Y=U_ptr, alpha_y=1.0, alpha_xc=-1.0, out=U_ptr)
                V_ptr = triton_ts_x_c(B_R, M_tr.transpose(1, 2), Y=Z_L_tr, alpha_y=1.0, alpha_xc=-1.0, out=Z_L_tr)
                V_ptr = triton_ts_x_c(B_R, triton_ts_xt_y(B_R, V_ptr), Y=V_ptr, alpha_y=1.0, alpha_xc=-1.0, out=V_ptr)
                b3 = beta[:, None, None]
                U_pm = b3 * U_ptr + U_pg
                V_pm = b3 * V_ptr + V_pg
                M_dir = M_g + b3 * M_m
                U_pdir = U_pg + b3 * U_pm
                V_pdir = V_pg + b3 * V_pm
            else:
                U_pm, V_pm = U_pg, V_pg
                M_dir, U_pdir, V_pdir = M_m, U_pm, V_pm
            mom_P[:, :, :k].copy_(A_L)
            mom_P[:, :, k:].copy_(U_pm)
            mom_Q[:, :, :k].copy_(triton_ts_x_c(B_R, M_m.transpose(1, 2), Y=V_pm, alpha_y=1.0, alpha_xc=1.0))
            mom_Q[:, :, k:].copy_(B_R)
            U_pdir = triton_ts_x_c(A_L, triton_ts_xt_y(A_L, U_pdir), Y=U_pdir, alpha_y=1.0, alpha_xc=-1.0, out=Z_R)
            V_pdir = triton_ts_x_c(B_R, triton_ts_xt_y(B_R, V_pdir), Y=V_pdir, alpha_y=1.0, alpha_xc=-1.0, out=Z_L)
            G1_u_raw = triton_ts_xt_y(U_pdir, U_pdir)
            G1_v_raw = triton_ts_xt_y(V_pdir, V_pdir)
            u_amax = U_pdir.abs().amax(dim=(1, 2))
            v_amax = V_pdir.abs().amax(dim=(1, 2))

        # 3a. Single-launch in-register Pass-1 Cholesky + scaled inverse for U & V
        chol1 = cb["chol1"]
        triton_chol1_inv_pair(G1_u_raw, G1_v_raw, u_amax, v_amax, eps, chol1)
        l1u, l1v, inv1u_sc_t, inv1v_sc_t, unorm, vnorm, ok1u, ok1v = chol1

        Q1_u = torch.empty((B, m, k), device=device, dtype=torch.float32)
        Q1_v = torch.empty((B, n, k), device=device, dtype=torch.float32)
        C_A = triton_cholqr_pass1_reorth_dot(U_pdir, A_L, inv1u_sc_t, Q1_u)
        C_B = triton_cholqr_pass1_reorth_dot(V_pdir, B_R, inv1v_sc_t, Q1_v)
        G2_u = triton_cholqr_reorth_gram2(Q1_u, A_L, C_A)
        G2_v = triton_cholqr_reorth_gram2(Q1_v, B_R, C_B)

        # 3b. Single-launch in-register Pass-2 Cholesky + invL2 + R_U/R_V + ok_qr + K_1
        inv2u, inv2v, ok_qr, K_1, K_2 = cb["inv2u"], cb["inv2v"], cb["ok_qr"], cb["K1"], cb["K2"]
        triton_chol2_assemble_k1(
            G2_u, G2_v, l1u, l1v, unorm, vnorm, ok1u, ok1v, M_dir,
            inv2u, inv2v, K_1, ok_qr,
        )

        # 3c + 4a. Batched Jacobi SVD #1 -> fused Polar + K_2 -> Batched Jacobi SVD #2 -> fused Top-k Extract
        U_1, S_1, Vh_1, conv1 = triton_jacobi_svd(K_1, scratch=bucket.svd_scratch, out_bufs=cb["svd1"])
        triton_polar_assemble_k2(U_1, S_1, Vh_1, sigma, decay, eff_lr, eps, K_2)
        U_2, S_2, Vh_2, conv2 = triton_jacobi_svd(K_2, scratch=bucket.svd_scratch, out_bufs=cb["svd2"])

        retract = cb["retract"]
        triton_extract_retract_factors(U_2, S_2, Vh_2, conv1, conv2, ok_qr, inv2u, inv2v, lora_scale, retract)
        U_21, U_22_eff, V_21, V_22_eff, sigma_next, root, ok_all = retract

        # Single per-bucket fallback check (zero extra memory when all_ok == True!)
        all_ok = bool(ok_all.all().item())
        bad_saved: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if not all_ok:
            bad_indices = (ok_all == 0).nonzero(as_tuple=False).flatten().tolist()
            for bi in bad_indices:
                bad_saved.append(
                    (
                        bi,
                        A_L[bi].clone(),
                        B_R[bi].clone(),
                        sigma[bi].clone(),
                        M_dir[bi].clone(),
                        U_pdir[bi].clone(),
                        V_pdir[bi].clone(),
                    )
                )

        # 4b + 5. Fused basis update + canonical sign + FP32 state store + balanced param writeback
        pb_ptrs, pa_ptrs = bucket.param_ptrs_gpu()
        signs = triton_update_basis_and_argmax(A_L, Q1_u, U_21, U_22_eff, Z_R, find_argmax=True)
        triton_update_basis_and_argmax(B_R, Q1_v, V_21, V_22_eff, Z_L, find_argmax=False)
        sigma.copy_(sigma_next)
        triton_apply_sign_and_writeback(Z_R, signs, root, A_L, pb_ptrs, p_b_dtype, transpose_dst=False)
        triton_apply_sign_and_writeback(Z_L, signs, root, B_R, pa_ptrs, p_a_dtype, transpose_dst=True)

        # Exact per-item reference fallback ONLY for any ill-conditioned/rank-deficient items
        if bad_saved:
            for bi, al_b, br_b, sg_b, md_b, up_b, vp_b in bad_saved:
                al_n, sg_n, br_n = _fallback_ortho_retract_single(
                    al_b, br_b, sg_b, md_b, up_b, vp_b,
                    decay_factor=decays_py[bi],
                    eff_lr=eff_lrs_py[bi],
                    eps=epses_py[bi],
                    r_eff=k,
                )
                A_L[bi].copy_(al_n)
                sigma[bi].copy_(sg_n)
                B_R[bi].copy_(br_n)
                _write_balanced_factors(
                    bucket.p_as[bi], bucket.p_bs[bi], al_n, sg_n, br_n, bucket.scales[bi]
                )

        for st in bucket.states:
            st["step"] = int(st.get("step", 0)) + 1

    def _step_bucket_pytorch(
        self,
        p_as: tuple[nn.Parameter, ...] | list[nn.Parameter],
        p_bs: tuple[nn.Parameter, ...] | list[nn.Parameter],
        scales: tuple[float, ...] | list[float],
        groups: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        states: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        A_L: torch.Tensor,
        sigma: torch.Tensor,
        B_R: torch.Tensor,
        mom_P: torch.Tensor,
        mom_Q: torch.Tensor,
        *,
        m: int,
        n: int,
        r: int,
        k: int,
        state_dtype: torch.dtype,
        has_prev_mom: bool,
        nesterov: bool,
        in_place_state: bool,
        svd_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Exact algebraic-collapse batched PyTorch path (CPU, FP64, r>64, non-Triton CUDA)."""
        device = A_L.device
        B = len(p_bs)
        rel_tol = 1e-12 if state_dtype == torch.float64 else 1e-6

        eff_lr, decay, beta, eps, lora_scale, eff_lrs_py, decays_py, epses_py = self._collect_bucket_scalars(
            groups, scales, m, n, device, state_dtype
        )

        # Gather grads (substitute zeros for single-sided None grads)
        g_b = torch.stack(
            [
                p.grad.detach().to(device=device, dtype=state_dtype)
                if p.grad is not None
                else torch.zeros((m, r), device=device, dtype=state_dtype)
                for p in p_bs
            ],
            dim=0,
        )
        g_a = torch.stack(
            [
                p.grad.detach().to(device=device, dtype=state_dtype)
                if p.grad is not None
                else torch.zeros((r, n), device=device, dtype=state_dtype)
                for p in p_as
            ],
            dim=0,
        )

        # 0. Gauge rescaling
        denom = torch.sqrt((lora_scale[:, None] * sigma).clamp_min(0.0))
        inv_tol = eps.clamp_min(1e-12)[:, None]
        inv_scale = torch.where(denom > inv_tol, torch.reciprocal(torch.maximum(denom, inv_tol)), 0.0)
        Z_R = g_b[:, :, :k] * inv_scale[:, None, :]
        Z_L = g_a[:, :k, :].transpose(1, 2) * inv_scale[:, None, :]

        # 1. Exact Riemannian gradient
        M_lr = torch.bmm(A_L.transpose(1, 2), Z_R)
        M_rl = torch.bmm(Z_L.transpose(1, 2), B_R)
        M_g = 0.5 * (M_lr + M_rl)

        # 2. Vector transport momentum & update
        b3 = beta[:, None, None]
        if has_prev_mom:
            T_L = torch.bmm(A_L.transpose(1, 2), mom_P)
            T_R = torch.bmm(B_R.transpose(1, 2), mom_Q)
            Z_R_tr = torch.bmm(mom_P, T_R.transpose(1, 2))
            Z_L_tr = torch.bmm(mom_Q, T_L.transpose(1, 2))
            M_tr = torch.bmm(T_L, T_R.transpose(1, 2))
            M_m = b3 * M_tr + M_g
            if not nesterov:
                U_pm = (b3 * Z_R_tr + Z_R) - torch.bmm(A_L, b3 * M_tr + M_lr)
                U_pm = U_pm - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_pm))
                V_pm = (b3 * Z_L_tr + Z_L) - torch.bmm(B_R, b3 * M_tr.transpose(1, 2) + M_rl.transpose(1, 2))
                V_pm = V_pm - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_pm))
                M_dir, U_pdir, V_pdir = M_m, U_pm, V_pm
            else:
                U_pg = Z_R - torch.bmm(A_L, M_lr)
                U_pg = U_pg - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_pg))
                V_pg = Z_L - torch.bmm(B_R, M_rl.transpose(1, 2))
                V_pg = V_pg - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_pg))
                U_ptr = Z_R_tr - torch.bmm(A_L, M_tr)
                U_ptr = U_ptr - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_ptr))
                V_ptr = Z_L_tr - torch.bmm(B_R, M_tr.transpose(1, 2))
                V_ptr = V_ptr - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_ptr))
                U_pm = b3 * U_ptr + U_pg
                V_pm = b3 * V_ptr + V_pg
                M_dir = M_g + b3 * M_m
                U_pdir = U_pg + b3 * U_pm
                V_pdir = V_pg + b3 * V_pm
        else:
            U_pg = Z_R - torch.bmm(A_L, M_lr)
            U_pg = U_pg - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_pg))
            V_pg = Z_L - torch.bmm(B_R, M_rl.transpose(1, 2))
            V_pg = V_pg - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_pg))
            M_m, U_pm, V_pm = M_g, U_pg, V_pg
            M_dir, U_pdir, V_pdir = M_m, U_pm, V_pm

        mom_P[:, :, :k].copy_(A_L)
        mom_P[:, :, k:].copy_(U_pm)
        mom_Q[:, :, :k].copy_(torch.bmm(B_R, M_m.transpose(1, 2)) + V_pm)
        mom_Q[:, :, k:].copy_(B_R)

        # Re-orthogonalize U_pdir/V_pdir for numerical hygiene
        U_pdir = U_pdir - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_pdir))
        V_pdir = V_pdir - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_pdir))

        # 3 + 4. Collapsed OrthoLR -> ProjectLR -> RetractSVD via Batched CholeskyQR2
        u_norm = U_pdir.flatten(1).norm(dim=1)
        v_norm = V_pdir.flatten(1).norm(dim=1)
        u_active = u_norm > eps
        v_active = v_norm > eps
        safe_u = u_norm.clamp_min(1e-30)
        safe_v = v_norm.clamp_min(1e-30)
        U_hat = torch.where(u_active[:, None, None], U_pdir / safe_u[:, None, None], torch.zeros_like(U_pdir))
        V_hat = torch.where(v_active[:, None, None], V_pdir / safe_v[:, None, None], torch.zeros_like(V_pdir))

        eye_k = torch.eye(k, device=device, dtype=state_dtype).unsqueeze(0).expand(B, k, k)
        diag_k = torch.arange(k, device=device)

        G1_u = torch.bmm(U_hat.transpose(1, 2), U_hat)
        G1_v = torch.bmm(V_hat.transpose(1, 2), V_hat)
        L1_u, info1_u = torch.linalg.cholesky_ex(G1_u, upper=False)
        L1_v, info1_v = torch.linalg.cholesky_ex(G1_v, upper=False)
        d1_u = L1_u.diagonal(dim1=1, dim2=2)
        d1_v = L1_v.diagonal(dim1=1, dim2=2)
        cond_tol = 1e-6 if state_dtype == torch.float64 else 1e-3
        ok1_u = (info1_u == 0) & (d1_u.amax(dim=1) > 0.0) & (d1_u.amin(dim=1) > cond_tol * d1_u.amax(dim=1))
        ok1_v = (info1_v == 0) & (d1_v.amax(dim=1) > 0.0) & (d1_v.amin(dim=1) > cond_tol * d1_v.amax(dim=1))
        L1_u_s = torch.where(ok1_u[:, None, None], L1_u, eye_k)
        L1_v_s = torch.where(ok1_v[:, None, None], L1_v, eye_k)
        invL1_u = torch.linalg.solve_triangular(L1_u_s, eye_k, upper=False)
        invL1_v = torch.linalg.solve_triangular(L1_v_s, eye_k, upper=False)

        Q1_u = torch.bmm(U_hat, invL1_u.transpose(1, 2))
        Q1_v = torch.bmm(V_hat, invL1_v.transpose(1, 2))
        Q1_u = Q1_u - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), Q1_u))
        Q1_v = Q1_v - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), Q1_v))

        G2_u = torch.bmm(Q1_u.transpose(1, 2), Q1_u)
        G2_v = torch.bmm(Q1_v.transpose(1, 2), Q1_v)
        L2_u, info2_u = torch.linalg.cholesky_ex(G2_u, upper=False)
        L2_v, info2_v = torch.linalg.cholesky_ex(G2_v, upper=False)
        ok2_u = info2_u == 0
        ok2_v = info2_v == 0
        L2_u_s = torch.where(ok2_u[:, None, None], L2_u, eye_k)
        L2_v_s = torch.where(ok2_v[:, None, None], L2_v, eye_k)
        invL2_u = torch.linalg.solve_triangular(L2_u_s, eye_k, upper=False)
        invL2_v = torch.linalg.solve_triangular(L2_v_s, eye_k, upper=False)
        err2_u = (G2_u - eye_k).abs().amax(dim=(1, 2))
        err2_v = (G2_v - eye_k).abs().amax(dim=(1, 2))
        err2_tol = 1e-4 if state_dtype == torch.float64 else 0.05

        ok_qr = u_active & v_active & ok1_u & ok2_u & ok1_v & ok2_v & (err2_u < err2_tol) & (err2_v < err2_tol)
        R_U = safe_u[:, None, None] * torch.bmm(L2_u_s.transpose(1, 2), L1_u_s.transpose(1, 2))
        R_V = safe_v[:, None, None] * torch.bmm(L2_v_s.transpose(1, 2), L1_v_s.transpose(1, 2))

        K_1 = torch.zeros((B, 2 * k, 2 * k), device=device, dtype=state_dtype)
        K_1[:, :k, :k] = M_dir
        K_1[:, :k, k:] = R_V.transpose(1, 2)
        K_1[:, k:, :k] = R_U
        K_1 = torch.where(ok_qr[:, None, None], K_1, torch.zeros_like(K_1))

        use_tri_svd = device.type == "cuda" and state_dtype == torch.float32 and 2 * k <= 64 and riemannion_kernels_enabled(device)
        U_1, S_1, Vh_1, conv1 = _batched_svd_small(K_1, use_triton_jacobi=use_tri_svd, svd_scratch=svd_scratch)
        s1_max = S_1.amax(dim=1, keepdim=True)
        tol1 = torch.maximum(eps[:, None], s1_max * rel_tol)
        active1 = (S_1 > tol1).to(dtype=state_dtype)
        P_K = torch.bmm(U_1 * active1[:, None, :], Vh_1)

        neg_lr = (-eff_lr)[:, None, None]
        K_2 = torch.zeros((B, 2 * k, 2 * k), device=device, dtype=state_dtype)
        K_2[:, :k, :k] = neg_lr * P_K[:, :k, :k]
        K_2[:, diag_k, diag_k] += decay[:, None] * sigma
        K_2[:, :k, k:] = neg_lr * P_K[:, :k, k:]
        K_2[:, k:, :k] = neg_lr * P_K[:, k:, :k]

        U_2, S_2, Vh_2, conv2 = _batched_svd_small(K_2, use_triton_jacobi=use_tri_svd, svd_scratch=svd_scratch)
        if conv2 is not None:
            top_s, top_idx = torch.topk(S_2, k, dim=1, largest=True, sorted=True)
            U_2_top = torch.gather(U_2, 2, top_idx.unsqueeze(1).expand(B, 2 * k, k))
            Vh_2_top = torch.gather(Vh_2, 1, top_idx.unsqueeze(2).expand(B, k, 2 * k))
            sigma_next = top_s.clamp_min(0.0)
            ok_svd = (
                (conv1 == 1)
                & (conv2 == 1)
                & (sigma_next[:, 0] > 0.0)
                & (sigma_next[:, -1] > (sigma_next[:, 0] * 1e-6).clamp_min(1e-30))
            )
        else:
            sigma_next = S_2[:, :k].clamp_min(0.0)
            U_2_top = U_2[:, :, :k]
            Vh_2_top = Vh_2[:, :k, :]
            ok_svd = torch.ones((B,), device=device, dtype=torch.bool)

        ok_all = ok_qr & ok_svd
        U_21 = U_2_top[:, :k, :]
        U_22_eff = torch.bmm(invL2_u.transpose(1, 2), U_2_top[:, k:, :])
        V_21 = Vh_2_top[:, :, :k].transpose(1, 2)
        V_22_eff = torch.bmm(invL2_v.transpose(1, 2), Vh_2_top[:, :, k:].transpose(1, 2))

        A_L_next = torch.bmm(A_L, U_21) + torch.bmm(Q1_u, U_22_eff)
        B_R_next = torch.bmm(B_R, V_21) + torch.bmm(Q1_v, V_22_eff)
        A_L_next, B_R_next = _batched_canonicalize_pair(A_L_next, B_R_next)

        if not bool(ok_all.all().item()):
            bad_indices = (~ok_all).nonzero(as_tuple=False).flatten().tolist()
            for bi in bad_indices:
                al_n, sg_n, br_n = _fallback_ortho_retract_single(
                    A_L[bi], B_R[bi], sigma[bi], M_dir[bi], U_pdir[bi], V_pdir[bi],
                    decay_factor=decays_py[bi],
                    eff_lr=eff_lrs_py[bi],
                    eps=epses_py[bi],
                    r_eff=k,
                )
                A_L_next[bi].copy_(al_n)
                sigma_next[bi].copy_(sg_n)
                B_R_next[bi].copy_(br_n)

        if in_place_state:
            A_L.copy_(A_L_next)
            sigma.copy_(sigma_next)
            B_R.copy_(B_R_next)
        else:
            for i, st in enumerate(states):
                st["A_L"].copy_(A_L_next[i])
                st["sigma"].copy_(sigma_next[i])
                st["B_R"].copy_(B_R_next[i])
                if st.get("mom_P") is not None:
                    st["mom_P"].copy_(mom_P[i])
                else:
                    st["mom_P"] = mom_P[i].clone()
                if st.get("mom_Q") is not None:
                    st["mom_Q"].copy_(mom_Q[i])
                else:
                    st["mom_Q"] = mom_Q[i].clone()

        for st in states:
            st["step"] = int(st.get("step", 0)) + 1

        # Balanced param writeback
        root = torch.sqrt(sigma_next.clamp_min(0.0) / lora_scale[:, None])
        B_fp = A_L_next * root[:, None, :]
        A_fp = root[:, :, None] * B_R_next.transpose(1, 2)
        if k == r:
            p_b_dtype = p_bs[0].dtype
            p_a_dtype = p_as[0].dtype
            B_cast = B_fp.to(dtype=p_b_dtype)
            A_cast = A_fp.to(dtype=p_a_dtype)
            if device.type == "cuda" and B > 1:
                torch._foreach_copy_(list(p_bs), list(B_cast.unbind(0)))
                torch._foreach_copy_(list(p_as), list(A_cast.unbind(0)))
            else:
                for i in range(B):
                    p_bs[i].data.copy_(B_cast[i])
                    p_as[i].data.copy_(A_cast[i])
        else:
            for i in range(B):
                _write_balanced_factors(p_as[i], p_bs[i], A_L_next[i], sigma_next[i], B_R_next[i], scales[i])

    def _step_uninitialized_bucket(
        self,
        items: list[tuple[nn.Parameter, nn.Parameter, float, dict[str, Any]]],
    ) -> None:
        """Batched Step 1 initialization for homogeneous uninitialized LoRA shape buckets."""
        if len(items) <= 1:
            for p_a, p_b, lora_scale, group in items:
                self._step_lora_pair(p_a, p_b, lora_scale, group)
            return

        p_a0, p_b0, _, _ = items[0]
        device = p_b0.device
        state_dtype = _state_dtype_for(p_b0)
        m, r = p_b0.shape
        n = p_a0.shape[1]
        if m < 2 * r or n < 2 * r:
            for p_a, p_b, lora_scale, group in items:
                self._step_lora_pair(p_a, p_b, lora_scale, group)
            return

        B = len(items)
        p_as = [it[0] for it in items]
        p_bs = [it[1] for it in items]
        scales = [it[2] for it in items]
        groups = [it[3] for it in items]
        rcond = 1e-12 if state_dtype == torch.float64 else 1e-6
        use_tri = device.type == "cuda" and state_dtype == torch.float32 and r <= 32 and riemannion_kernels_enabled(device)
        dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()

        with dev_ctx:
            eff_lr, decay, beta, eps, lora_scale, eff_lrs_py, decays_py, epses_py = self._collect_bucket_scalars(
                groups, scales, m, n, device, state_dtype
            )

            # Gather B_fp [B, m, r] and A_fp [B, r, n]
            B_fp = torch.stack([p.detach().to(device=device, dtype=state_dtype) for p in p_bs], dim=0)
            A_fp = torch.stack([p.detach().to(device=device, dtype=state_dtype) for p in p_as], dim=0)
            b_norm = B_fp.flatten(1).norm(dim=1)
            a_norm = A_fp.flatten(1).norm(dim=1)

            is_cold_b = (b_norm <= eps) & (a_norm > eps)
            is_both_nz = (b_norm > eps) & (a_norm > eps)

            # Fast-path Case 1: ALL pairs are standard PEFT cold-start (lora_B == 0, lora_A != 0)
            if bool(is_cold_b.all().item()):
                g_b = torch.stack(
                    [
                        p.grad.detach().to(device=device, dtype=state_dtype)
                        if p.grad is not None
                        else torch.zeros((m, r), device=device, dtype=state_dtype)
                        for p in p_bs
                    ],
                    dim=0,
                )
                Q_A, R_A = _batched_qr_thin(A_fp.transpose(1, 2), use_triton=use_tri)
                Z_R = torch.bmm(g_b / lora_scale[:, None, None], torch.linalg.pinv(R_A, rcond=rcond))
                z_norm = Z_R.flatten(1).norm(dim=1)
                z_ok = z_norm > eps
                if not bool(z_ok.all().item()):
                    for p_a, p_b, s, g in items:
                        self._step_lora_pair(p_a, p_b, s, g)
                    return

                Q_Z, R_Z = _batched_qr_thin(Z_R, use_triton=use_tri)
                U_r, S_1, Vh_1, conv = _batched_svd_small(R_Z, use_triton_jacobi=use_tri and r <= 128)
                if conv is not None:
                    # Jacobi leaves zero U columns for zero/sub-rcond singular values; fall back per-item
                    # to LAPACK/cuSOLVER SVD whenever rank-deficient or unconverged so A_L stays orthonormal.
                    s_max_chk = S_1.amax(dim=1)
                    s_min_chk = S_1.amin(dim=1)
                    ok_svd = (conv == 1) & (s_max_chk > 0.0) & (s_min_chk > (s_max_chk * 1e-6).clamp_min(1e-30))
                    S_1, s_idx = S_1.sort(dim=1, descending=True)
                    U_r = torch.gather(U_r, 2, s_idx.unsqueeze(1).expand(B, r, r))
                    Vh_1 = torch.gather(Vh_1, 1, s_idx.unsqueeze(2).expand(B, r, r))
                    if not bool(ok_svd.all().item()):
                        bad_idx = (~ok_svd).nonzero(as_tuple=False).flatten()
                        u_b, s_b, vh_b = torch.linalg.svd(R_Z.index_select(0, bad_idx), full_matrices=False)
                        U_r.index_copy_(0, bad_idx, u_b)
                        S_1.index_copy_(0, bad_idx, s_b)
                        Vh_1.index_copy_(0, bad_idx, vh_b)

                U_1 = triton_ts_x_c(Q_Z, U_r) if use_tri else torch.bmm(Q_Z, U_r)
                U_1, S_1, Vh_1 = _batched_svd_canonical_sign(U_1, S_1, Vh_1)
                B_R_1 = triton_ts_x_c(Q_A, Vh_1.transpose(1, 2)) if use_tri else torch.bmm(Q_A, Vh_1.transpose(1, 2))

                s_max = S_1.amax(dim=1, keepdim=True)
                tol = torch.maximum(eps[:, None], s_max * rcond)
                active = (S_1 > tol).to(dtype=state_dtype)

                A_L_next, B_R_next = _batched_canonicalize_pair(-U_1, B_R_1)
                sigma_next = eff_lr[:, None] * active

                mom_P = torch.zeros((B, m, 2 * r), device=device, dtype=state_dtype)
                mom_P[:, :, :r] = U_1 * S_1[:, None, :]
                mom_Q = torch.zeros((B, n, 2 * r), device=device, dtype=state_dtype)
                mom_Q[:, :, :r] = B_R_1

                for i, p_b in enumerate(p_bs):
                    st = self.state[p_b]
                    st["step"] = int(st.get("step", 0)) + 1
                    st["is_initialized"] = 1
                    st["A_L"] = A_L_next[i]
                    st["sigma"] = sigma_next[i]
                    st["B_R"] = B_R_next[i]
                    st["mom_P"] = mom_P[i]
                    st["mom_Q"] = mom_Q[i]

                root = torch.sqrt(sigma_next.clamp_min(0.0) / lora_scale[:, None])
                B_cast = (A_L_next * root[:, None, :]).to(dtype=p_b0.dtype)
                A_cast = (root[:, :, None] * B_R_next.transpose(1, 2)).to(dtype=p_a0.dtype)
                if device.type == "cuda":
                    torch._foreach_copy_(p_bs, list(B_cast.unbind(0)))
                    torch._foreach_copy_(p_as, list(A_cast.unbind(0)))
                else:
                    for i in range(B):
                        p_bs[i].data.copy_(B_cast[i])
                        p_as[i].data.copy_(A_cast[i])
                return

            # Fast-path Case 2: ALL pairs are nonzero (e.g. LOI init)
            if bool(is_both_nz.all().item()):
                g_b = torch.stack(
                    [
                        p.grad.detach().to(device=device, dtype=state_dtype)
                        if p.grad is not None
                        else torch.zeros((m, r), device=device, dtype=state_dtype)
                        for p in p_bs
                    ],
                    dim=0,
                )
                g_a = torch.stack(
                    [
                        p.grad.detach().to(device=device, dtype=state_dtype)
                        if p.grad is not None
                        else torch.zeros((r, n), device=device, dtype=state_dtype)
                        for p in p_as
                    ],
                    dim=0,
                )
                Q_B, R_B = _batched_qr_thin(B_fp, use_triton=use_tri)
                Q_A, R_A = _batched_qr_thin(A_fp.transpose(1, 2), use_triton=use_tri)
                S_core = lora_scale[:, None, None] * torch.bmm(R_B, R_A.transpose(1, 2))
                U_S, S_vals, Vh_S, conv = _batched_svd_small(S_core, use_triton_jacobi=use_tri and r <= 128)
                if conv is not None:
                    s_max_chk = S_vals.amax(dim=1)
                    s_min_chk = S_vals.amin(dim=1)
                    ok_svd = (conv == 1) & (s_max_chk > 0.0) & (s_min_chk > (s_max_chk * 1e-6).clamp_min(1e-30))
                    S_vals, s_idx = S_vals.sort(dim=1, descending=True)
                    U_S = torch.gather(U_S, 2, s_idx.unsqueeze(1).expand(B, r, r))
                    Vh_S = torch.gather(Vh_S, 1, s_idx.unsqueeze(2).expand(B, r, r))
                    if not bool(ok_svd.all().item()):
                        bad_idx = (~ok_svd).nonzero(as_tuple=False).flatten()
                        u_b, s_b, vh_b = torch.linalg.svd(S_core.index_select(0, bad_idx), full_matrices=False)
                        U_S.index_copy_(0, bad_idx, u_b)
                        S_vals.index_copy_(0, bad_idx, s_b)
                        Vh_S.index_copy_(0, bad_idx, vh_b)
                U_S, S_vals, Vh_S = _batched_svd_canonical_sign(U_S, S_vals, Vh_S)

                if not bool((S_vals[:, 0] > eps).all().item()):
                    for p_a, p_b, s, g in items:
                        self._step_lora_pair(p_a, p_b, s, g)
                    return

                A_L = triton_ts_x_c(Q_B, U_S) if use_tri else torch.bmm(Q_B, U_S)
                B_R = triton_ts_x_c(Q_A, Vh_S.transpose(1, 2)) if use_tri else torch.bmm(Q_A, Vh_S.transpose(1, 2))
                sigma = S_vals

                C_B = torch.bmm(U_S.transpose(1, 2), R_B)
                C_A_T = torch.bmm(Vh_S, R_A)
                Z_R = torch.bmm(g_b / lora_scale[:, None, None], torch.linalg.pinv(C_A_T, rcond=rcond))
                Z_L = torch.bmm(g_a.transpose(1, 2) / lora_scale[:, None, None], torch.linalg.pinv(C_B, rcond=rcond))

                # Step 1 Riemannian gradient + Steps 3-4 (no prior momentum!)
                M_lr = triton_ts_xt_y(A_L, Z_R) if use_tri else torch.bmm(A_L.transpose(1, 2), Z_R)
                M_rl = (triton_ts_xt_y(B_R, Z_L).transpose(1, 2)) if use_tri else torch.bmm(Z_L.transpose(1, 2), B_R)
                M_g = 0.5 * (M_lr + M_rl)
                if use_tri:
                    U_pg = triton_ts_x_c(A_L, M_lr, Y=Z_R, alpha_y=1.0, alpha_xc=-1.0)
                    U_pg = triton_ts_x_c(A_L, triton_ts_xt_y(A_L, U_pg), Y=U_pg, alpha_y=1.0, alpha_xc=-1.0, out=U_pg)
                    V_pg = triton_ts_x_c(B_R, M_rl.transpose(1, 2), Y=Z_L, alpha_y=1.0, alpha_xc=-1.0)
                    V_pg = triton_ts_x_c(B_R, triton_ts_xt_y(B_R, V_pg), Y=V_pg, alpha_y=1.0, alpha_xc=-1.0, out=V_pg)
                else:
                    U_pg = Z_R - torch.bmm(A_L, M_lr)
                    U_pg = U_pg - torch.bmm(A_L, torch.bmm(A_L.transpose(1, 2), U_pg))
                    V_pg = Z_L - torch.bmm(B_R, M_rl.transpose(1, 2))
                    V_pg = V_pg - torch.bmm(B_R, torch.bmm(B_R.transpose(1, 2), V_pg))

                mom_P = torch.empty((B, m, 2 * r), device=device, dtype=state_dtype)
                mom_P[:, :, :r] = A_L
                mom_P[:, :, r:] = U_pg
                mom_Q = torch.empty((B, n, 2 * r), device=device, dtype=state_dtype)
                mom_Q[:, :, :r] = (
                    triton_ts_x_c(B_R, M_g.transpose(1, 2), Y=V_pg, alpha_y=1.0, alpha_xc=1.0)
                    if use_tri
                    else (torch.bmm(B_R, M_g.transpose(1, 2)) + V_pg)
                )
                mom_Q[:, :, r:] = B_R

                # Run collapsed OrthoLR -> ProjectLR -> RetractSVD with exact fallback
                M_dir, U_pdir, V_pdir = M_g, U_pg, V_pg
                # Check per-group nesterov (note: with no prev mom, M_m == M_g so G + beta*M_m = (1+beta)*M_g!)
                nest_mul = torch.tensor(
                    [(1.0 + float(g["beta"])) if (bool(g["nesterov"]) and float(g["beta"]) > 0.0) else 1.0 for g in groups],
                    device=device,
                    dtype=state_dtype,
                )
                if bool((nest_mul != 1.0).any().item()):
                    M_dir = M_dir * nest_mul[:, None, None]
                    U_pdir = U_pdir * nest_mul[:, None, None]
                    V_pdir = V_pdir * nest_mul[:, None, None]

                Q_U, R_U = _batched_qr_thin(U_pdir, use_triton=use_tri)
                Q_V, R_V = _batched_qr_thin(V_pdir, use_triton=use_tri)
                # Re-orth Q_U against A_L and Q_V against B_R check:
                c_au = (triton_ts_xt_y(A_L, Q_U) if use_tri else torch.bmm(A_L.transpose(1, 2), Q_U)).abs().amax(dim=(1, 2))
                c_bv = (triton_ts_xt_y(B_R, Q_V) if use_tri else torch.bmm(B_R.transpose(1, 2), Q_V)).abs().amax(dim=(1, 2))
                u_norm = U_pdir.flatten(1).norm(dim=1)
                v_norm = V_pdir.flatten(1).norm(dim=1)
                ok_qr = (u_norm > eps) & (v_norm > eps) & (c_au < 1e-4) & (c_bv < 1e-4)

                diag_r = torch.arange(r, device=device)
                K_1 = torch.zeros((B, 2 * r, 2 * r), device=device, dtype=state_dtype)
                K_1[:, :r, :r] = M_dir
                K_1[:, :r, r:] = R_V.transpose(1, 2)
                K_1[:, r:, :r] = R_U
                K_1 = torch.where(ok_qr[:, None, None], K_1, torch.zeros_like(K_1))

                use_tri_2r = use_tri and 2 * r <= 64
                U_1, S_1, Vh_1, conv1 = _batched_svd_small(K_1, use_triton_jacobi=use_tri_2r)
                s1_max = S_1.amax(dim=1, keepdim=True)
                tol1 = torch.maximum(eps[:, None], s1_max * rcond)
                active1 = (S_1 > tol1).to(dtype=state_dtype)
                P_K = torch.bmm(U_1 * active1[:, None, :], Vh_1)

                neg_lr = (-eff_lr)[:, None, None]
                K_2 = torch.zeros((B, 2 * r, 2 * r), device=device, dtype=state_dtype)
                K_2[:, :r, :r] = neg_lr * P_K[:, :r, :r]
                K_2[:, diag_r, diag_r] += decay[:, None] * sigma
                K_2[:, :r, r:] = neg_lr * P_K[:, :r, r:]
                K_2[:, r:, :r] = neg_lr * P_K[:, r:, :r]

                U_2, S_2, Vh_2, conv2 = _batched_svd_small(K_2, use_triton_jacobi=use_tri_2r)
                if conv2 is not None:
                    top_s, top_idx = torch.topk(S_2, r, dim=1, largest=True, sorted=True)
                    U_2_top = torch.gather(U_2, 2, top_idx.unsqueeze(1).expand(B, 2 * r, r))
                    Vh_2_top = torch.gather(Vh_2, 1, top_idx.unsqueeze(2).expand(B, r, 2 * r))
                    sigma_next = top_s.clamp_min(0.0)
                    ok_svd = (
                        (conv1 == 1)
                        & (conv2 == 1)
                        & (sigma_next[:, 0] > 0.0)
                        & (sigma_next[:, -1] > (sigma_next[:, 0] * 1e-6).clamp_min(1e-30))
                    )
                else:
                    sigma_next = S_2[:, :r].clamp_min(0.0)
                    U_2_top = U_2[:, :, :r]
                    Vh_2_top = Vh_2[:, :r, :]
                    ok_svd = torch.ones((B,), device=device, dtype=torch.bool)

                if use_tri:
                    A_L_next = triton_ts_x_c(A_L, U_2_top[:, :r, :])
                    A_L_next = triton_ts_x_c(Q_U, U_2_top[:, r:, :], Y=A_L_next, alpha_y=1.0, alpha_xc=1.0, out=A_L_next)
                    B_R_next = triton_ts_x_c(B_R, Vh_2_top[:, :, :r].transpose(1, 2))
                    B_R_next = triton_ts_x_c(Q_V, Vh_2_top[:, :, r:].transpose(1, 2), Y=B_R_next, alpha_y=1.0, alpha_xc=1.0, out=B_R_next)
                else:
                    A_L_next = torch.bmm(A_L, U_2_top[:, :r, :]) + torch.bmm(Q_U, U_2_top[:, r:, :])
                    B_R_next = torch.bmm(B_R, Vh_2_top[:, :, :r].transpose(1, 2)) + torch.bmm(Q_V, Vh_2_top[:, :, r:].transpose(1, 2))
                A_L_next, B_R_next = _batched_canonicalize_pair(A_L_next, B_R_next)

                ok_all = ok_qr & ok_svd
                if not bool(ok_all.all().item()):
                    for bi in (~ok_all).nonzero(as_tuple=False).flatten().tolist():
                        al_n, sg_n, br_n = _fallback_ortho_retract_single(
                            A_L[bi], B_R[bi], sigma[bi], M_dir[bi], U_pdir[bi], V_pdir[bi],
                            decay_factor=decays_py[bi],
                            eff_lr=eff_lrs_py[bi],
                            eps=epses_py[bi],
                            r_eff=r,
                        )
                        A_L_next[bi].copy_(al_n)
                        sigma_next[bi].copy_(sg_n)
                        B_R_next[bi].copy_(br_n)

                for i, p_b in enumerate(p_bs):
                    st = self.state[p_b]
                    st["step"] = int(st.get("step", 0)) + 1
                    st["is_initialized"] = 1
                    st["A_L"] = A_L_next[i]
                    st["sigma"] = sigma_next[i]
                    st["B_R"] = B_R_next[i]
                    st["mom_P"] = mom_P[i]
                    st["mom_Q"] = mom_Q[i]

                root = torch.sqrt(sigma_next.clamp_min(0.0) / lora_scale[:, None])
                B_cast = (A_L_next * root[:, None, :]).to(dtype=p_b0.dtype)
                A_cast = (root[:, :, None] * B_R_next.transpose(1, 2)).to(dtype=p_a0.dtype)
                if device.type == "cuda":
                    torch._foreach_copy_(p_bs, list(B_cast.unbind(0)))
                    torch._foreach_copy_(p_as, list(A_cast.unbind(0)))
                else:
                    for i in range(B):
                        p_bs[i].data.copy_(B_cast[i])
                        p_as[i].data.copy_(A_cast[i])
                return

        # Mixed / reverse cold-start / zero-factor init: exact per-item reference path
        for p_a, p_b, lora_scale_i, group in items:
            self._step_lora_pair(p_a, p_b, lora_scale_i, group)

    def _run_shape_bucket(self, bucket: _ShapeBucket, *, _metadata_verified: bool = False) -> None:
        """Dispatch a persistent initialized shape bucket to Triton or PyTorch batched path."""
        device, p_a_dtype, p_b_dtype, state_dtype, m, n, r, k, nesterov, has_prev_mom = bucket.key
        exp_a_shape = (r, n)
        exp_b_shape = (m, r)

        can_triton = (
            device.type == "cuda"
            and state_dtype == torch.float32
            and k == r
            and r <= 32
            and m >= 2 * r
            and n >= 2 * r
            and p_a_dtype in (torch.bfloat16, torch.float16, torch.float32)
            and p_b_dtype in (torch.bfloat16, torch.float16, torch.float32)
            and bucket.core_bufs is not None
            and riemannion_kernels_enabled(device)
        )
        grad_b_dtype: Optional[torch.dtype] = None
        grad_a_dtype: Optional[torch.dtype] = None
        gb_ptrs_list: list[int] = []
        ga_ptrs_list: list[int] = []

        # Verify param metadata against bucket key (guards against external .data dtype/device/shape mutation)
        # and simultaneously validate contiguous grad pointers for Triton in a single pass.
        if not _metadata_verified or can_triton:
            for p_a, p_b in zip(bucket.p_as, bucket.p_bs):
                if not _metadata_verified and (
                    p_a.dtype != p_a_dtype
                    or p_b.dtype != p_b_dtype
                    or p_a.device != device
                    or p_b.device != device
                    or p_a.shape != exp_a_shape
                    or p_b.shape != exp_b_shape
                ):
                    self._invalidate_bucket_cache()
                    for pa_i, pb_i, s_i, g_i in zip(bucket.p_as, bucket.p_bs, bucket.scales, bucket.groups):
                        self._step_lora_pair(pa_i, pb_i, s_i, g_i)
                    return
                if can_triton:
                    if not (p_a.is_contiguous() and p_b.is_contiguous()):
                        can_triton = False
                        if _metadata_verified:
                            break
                        continue
                    gb = p_b.grad
                    ga = p_a.grad
                    if gb is not None:
                        if (
                            not gb.is_contiguous()
                            or gb.device != device
                            or gb.shape != exp_b_shape
                            or gb.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                        ):
                            can_triton = False
                            if _metadata_verified:
                                break
                            continue
                        if grad_b_dtype is None:
                            grad_b_dtype = gb.dtype
                        elif gb.dtype != grad_b_dtype:
                            can_triton = False
                            if _metadata_verified:
                                break
                            continue
                        gb_ptrs_list.append(gb.data_ptr())
                    else:
                        gb_ptrs_list.append(0)
                    if ga is not None:
                        if (
                            not ga.is_contiguous()
                            or ga.device != device
                            or ga.shape != exp_a_shape
                            or ga.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                        ):
                            can_triton = False
                            if _metadata_verified:
                                break
                            continue
                        if grad_a_dtype is None:
                            grad_a_dtype = ga.dtype
                        elif ga.dtype != grad_a_dtype:
                            can_triton = False
                            if _metadata_verified:
                                break
                            continue
                        ga_ptrs_list.append(ga.data_ptr())
                    else:
                        ga_ptrs_list.append(0)

        dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with dev_ctx:
            if can_triton:
                eff_lr, decay, beta, eps, lora_scale, eff_lrs_py, decays_py, epses_py = bucket.get_scalars_gpu(
                    m, n, self._effective_scale
                )
                gb_ptrs, ga_ptrs = bucket.upload_grad_ptrs(gb_ptrs_list, ga_ptrs_list)
                self._step_bucket_triton(
                    bucket,
                    has_prev_mom,
                    nesterov,
                    eff_lr,
                    decay,
                    beta,
                    eps,
                    lora_scale,
                    eff_lrs_py,
                    decays_py,
                    epses_py,
                    gb_ptrs,
                    ga_ptrs,
                    grad_b_dtype if grad_b_dtype is not None else p_b_dtype,
                    grad_a_dtype if grad_a_dtype is not None else p_a_dtype,
                )
                return

            if m < 2 * k or n < 2 * k:
                for p_a, p_b, s, g in zip(bucket.p_as, bucket.p_bs, bucket.scales, bucket.groups):
                    self._step_lora_pair(p_a, p_b, s, g)
                return

            self._step_bucket_pytorch(
                bucket.p_as,
                bucket.p_bs,
                bucket.scales,
                bucket.groups,
                bucket.states,
                bucket.A_L,
                bucket.sigma,
                bucket.B_R,
                bucket.mom_P,
                bucket.mom_Q,
                m=m,
                n=n,
                r=r,
                k=k,
                state_dtype=state_dtype,
                has_prev_mom=has_prev_mom,
                nesterov=nesterov,
                in_place_state=True,
                svd_scratch=bucket.svd_scratch,
            )

    def _step_unpaired_fallback(self, p: nn.Parameter, group: dict[str, Any]) -> None:
        if p.grad is None or p.numel() == 0:
            return
        if p.grad.is_sparse:
            raise RuntimeError("Riemannion does not support sparse gradients")
        if p.is_complex():
            raise RuntimeError("Riemannion does not support complex parameters")
        lr = float(group["lr"])
        adamw_lr = group.get("adamw_lr")
        if adamw_lr is not None:
            base_lr = float(group.get("_base_lr", lr))
            eff_adamw_lr = float(adamw_lr) * (lr / base_lr) if base_lr > 0.0 else float(adamw_lr)
        else:
            eff_adamw_lr = lr
        _adamw_fallback_step(
            p,
            p.grad,
            self.state[p],
            lr=eff_adamw_lr,
            betas=tuple(group["adamw_betas"]),
            eps=float(group["eps"]),
            weight_decay=float(group["weight_decay"]),
            use_kahan=bool(group.get("use_kahan", True)),
        )

    def _try_fast_plan_step(self) -> bool:
        """Ultra-low-overhead steady-state path when all pairs are initialized and active."""
        plan = self._fast_plan
        if plan is None:
            return False
        buckets, unpaired = plan
        # Validate every cached bucket (pure Python metadata, zero CUDA sync)
        for bkt in buckets:
            if not bkt.views_intact():
                self._invalidate_bucket_cache()
                return False
            device, p_a_dtype, p_b_dtype, _state_dtype, m, n, r, _k, nesterov_key, has_mom_key = bkt.key
            for g in bkt.unique_groups:
                if bool(g["nesterov"]) != nesterov_key or (float(g["beta"]) > 0.0) != has_mom_key:
                    self._invalidate_bucket_cache()
                    return False
            exp_a_shape = (r, n)
            exp_b_shape = (m, r)
            for p_a, p_b in zip(bkt.p_as, bkt.p_bs):
                if (
                    p_a.dtype != p_a_dtype
                    or p_b.dtype != p_b_dtype
                    or p_a.device != device
                    or p_b.device != device
                    or p_a.shape != exp_a_shape
                    or p_b.shape != exp_b_shape
                ):
                    self._invalidate_bucket_cache()
                    return False
                ga = p_a.grad
                gb = p_b.grad
                if ga is None and gb is None:
                    return False
                if (ga is not None and ga.is_sparse) or (gb is not None and gb.is_sparse):
                    raise RuntimeError("Riemannion does not support sparse gradients")
                if p_a.is_complex() or p_b.is_complex():
                    raise RuntimeError("Riemannion does not support complex parameters")

        for bkt in buckets:
            self._run_shape_bucket(bkt, _metadata_verified=True)
        for p, g in unpaired:
            self._step_unpaired_fallback(p, g)
        return True

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        """Perform a single optimization step over paired LoRA manifolds and fallback params."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if self._try_fast_plan_step():
                return loss

            stepped_pairs: set[int] = set()
            init_buckets: dict[tuple, list[tuple[nn.Parameter, nn.Parameter, float, dict[str, Any], dict[str, Any]]]] = {}
            uninit_buckets: dict[tuple, list[tuple[nn.Parameter, nn.Parameter, float, dict[str, Any]]]] = {}
            unpaired_params: list[tuple[nn.Parameter, dict[str, Any]]] = []
            any_skipped_or_uninit = False

            for group in self.param_groups:
                for p in group["params"]:
                    pid = id(p)
                    if pid in self._paired_param_ids:
                        if pid in self._pairs_by_b and pid not in stepped_pairs:
                            stepped_pairs.add(pid)
                            p_a, p_b, lora_scale = self._pairs_by_b[pid]
                            g_a_raw = p_a.grad
                            g_b_raw = p_b.grad
                            if g_a_raw is None and g_b_raw is None:
                                any_skipped_or_uninit = True
                                continue
                            if (g_a_raw is not None and g_a_raw.is_sparse) or (g_b_raw is not None and g_b_raw.is_sparse):
                                raise RuntimeError("Riemannion does not support sparse gradients")
                            if p_a.is_complex() or p_b.is_complex():
                                raise RuntimeError("Riemannion does not support complex parameters")

                            if p_a.ndim != 2 or p_b.ndim != 2 or p_a.shape[0] != p_b.shape[1] or p_a.device != p_b.device:
                                any_skipped_or_uninit = True
                                self._step_lora_pair(p_a, p_b, lora_scale, group)
                                continue

                            state = self.state[p_b]
                            state_dtype = _state_dtype_for(p_b)
                            m, r = p_b.shape
                            n = p_a.shape[1]
                            if not bool(state.get("is_initialized", 0)):
                                any_skipped_or_uninit = True
                                ukey = (p_b.device, p_a.dtype, p_b.dtype, state_dtype, m, n, r)
                                uninit_buckets.setdefault(ukey, []).append((p_a, p_b, lora_scale, group))
                            else:
                                st_al = state.get("A_L")
                                st_sg = state.get("sigma")
                                st_br = state.get("B_R")
                                st_mp = state.get("mom_P")
                                st_mq = state.get("mom_Q")
                                k = int(st_sg.shape[0]) if isinstance(st_sg, torch.Tensor) else -1
                                state_matches = (
                                    isinstance(st_al, torch.Tensor)
                                    and isinstance(st_sg, torch.Tensor)
                                    and isinstance(st_br, torch.Tensor)
                                    and st_al.device == p_b.device
                                    and st_sg.device == p_b.device
                                    and st_br.device == p_b.device
                                    and st_al.dtype == state_dtype
                                    and st_sg.dtype == state_dtype
                                    and st_br.dtype == state_dtype
                                    and st_al.shape == (m, k)
                                    and st_br.shape == (n, k)
                                    and (st_mp is None or (st_mp.device == p_b.device and st_mp.dtype == state_dtype and st_mp.shape == (m, 2 * k)))
                                    and (st_mq is None or (st_mq.device == p_b.device and st_mq.dtype == state_dtype and st_mq.shape == (n, 2 * k)))
                                )
                                if not state_matches:
                                    any_skipped_or_uninit = True
                                    self._step_lora_pair(p_a, p_b, lora_scale, group)
                                    continue
                                has_prev_mom = bool(
                                    st_mp is not None
                                    and st_mq is not None
                                    and float(group["beta"]) > 0.0
                                )
                                ikey = (
                                    p_b.device,
                                    p_a.dtype,
                                    p_b.dtype,
                                    state_dtype,
                                    m,
                                    n,
                                    r,
                                    k,
                                    bool(group["nesterov"]),
                                    has_prev_mom,
                                )
                                init_buckets.setdefault(ikey, []).append((p_a, p_b, lora_scale, group, state))
                        continue
                    unpaired_params.append((p, group))

            # Step 1: uninitialized pairs (batched per shape)
            for u_items in uninit_buckets.values():
                self._step_uninitialized_bucket(u_items)

            # Step 2+: initialized pairs (cross-param-group shape-bucketed!)
            active_persistent_buckets: list[_ShapeBucket] = []
            can_cache_fast_plan = (not any_skipped_or_uninit) and bool(init_buckets)
            for ikey, items in init_buckets.items():
                device, _pa_dt, _pb_dt, state_dtype, m, n, r, k, nesterov, has_prev_mom = ikey
                if m < 2 * k or n < 2 * k or len(items) == 1 and device.type == "cpu":
                    can_cache_fast_plan = False
                    for p_a, p_b, s, g, _st in items:
                        self._step_lora_pair(p_a, p_b, s, g)
                    continue

                if not any_skipped_or_uninit:
                    pair_ids = tuple(id(it[1]) for it in items)
                    cached = self._bucket_cache.get(ikey)
                    if cached is None or cached.pair_ids != pair_ids or not cached.views_intact():
                        cached = _ShapeBucket(ikey, items)
                        self._bucket_cache[ikey] = cached
                    self._run_shape_bucket(cached)
                    active_persistent_buckets.append(cached)
                else:
                    # Partial step (some pairs had grad=None or uninitialized): do NOT clobber cached bucket views
                    B = len(items)
                    p_as = [it[0] for it in items]
                    p_bs = [it[1] for it in items]
                    scales = [it[2] for it in items]
                    groups = [it[3] for it in items]
                    states = [it[4] for it in items]
                    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
                    with dev_ctx:
                        A_L = torch.stack([st["A_L"] for st in states], dim=0).contiguous()
                        sigma = torch.stack([st["sigma"] for st in states], dim=0).contiguous()
                        B_R = torch.stack([st["B_R"] for st in states], dim=0).contiguous()
                        if has_prev_mom:
                            mom_P = torch.stack([st["mom_P"] for st in states], dim=0).contiguous()
                            mom_Q = torch.stack([st["mom_Q"] for st in states], dim=0).contiguous()
                        else:
                            mom_P = torch.zeros((B, m, 2 * k), device=device, dtype=state_dtype)
                            mom_Q = torch.zeros((B, n, 2 * k), device=device, dtype=state_dtype)
                        self._step_bucket_pytorch(
                            p_as, p_bs, scales, groups, states,
                            A_L, sigma, B_R, mom_P, mom_Q,
                            m=m, n=n, r=r, k=k,
                            state_dtype=state_dtype,
                            has_prev_mom=has_prev_mom,
                            nesterov=nesterov,
                            in_place_state=False,
                        )

            if can_cache_fast_plan:
                self._fast_plan = (active_persistent_buckets, unpaired_params)

            for p, group in unpaired_params:
                self._step_unpaired_fallback(p, group)

            return loss
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True


# ---------------------------------------------------------------------------
# Section 5: Locally Optimal Initialization (LOI)
# ---------------------------------------------------------------------------


def _top_k_svd(
    G: torch.Tensor,
    k: int,
    *,
    use_randomized: bool = True,
    num_power_iters: int = 4,
    oversample: int = 8,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the top-``k`` SVD of ``G`` using exact SVD for small matrices or
    Halko-Martinsson-Tropp randomized SVD with power iterations for large ones.
    """
    m, n = G.shape
    max_k = min(m, n)
    k = min(k, max_k)
    if not use_randomized or (k + oversample >= max_k) or max_k <= 256:
        U, S, Vh = torch.linalg.svd(G, full_matrices=False)
        return svd_canonical_sign(U[:, :k], S[:k], Vh[:k, :])

    l = min(k + oversample, max_k)
    if generator is not None:
        Omega = torch.randn((n, l), device=G.device, dtype=G.dtype, generator=generator)
    else:
        Omega = torch.randn((n, l), device=G.device, dtype=G.dtype)

    Y = G @ Omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(max(0, int(num_power_iters))):
        Z = G.T @ Q
        Q_z, _ = torch.linalg.qr(Z, mode="reduced")
        Y = G @ Q_z
        Q, _ = torch.linalg.qr(Y, mode="reduced")

    B_small = Q.T @ G  # (l, n)
    U_b, S, Vh = torch.linalg.svd(B_small, full_matrices=False)
    U = Q @ U_b
    return svd_canonical_sign(U[:, :k], S[:k], Vh[:k, :])


def _ddp_broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> None:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    data = tensor.detach().contiguous()
    if dist.get_backend() == "nccl" and data.device.type != "cuda":
        data = data.to(torch.cuda.current_device())
    dist.broadcast(data, src=src)
    if data.data_ptr() != tensor.data_ptr():
        tensor.data.copy_(data.to(device=tensor.device, dtype=tensor.dtype))


def _ddp_all_reduce_avg(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return tensor
    ws = dist.get_world_size()
    buf = tensor.contiguous()
    if dist.get_backend() == "nccl" and buf.device.type != "cuda":
        buf = buf.to(torch.cuda.current_device())
    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    buf.div_(float(ws))
    if buf.data_ptr() != tensor.data_ptr():
        tensor.copy_(buf.to(device=tensor.device, dtype=tensor.dtype))
    return tensor


class _LOICaptureFn(torch.autograd.Function):
    """Checkpoint-safe passthrough that captures ``(grad_out, x)`` during backward.

    Unlike closing over ``x`` inside ``out.register_hook(...)``, saving ``x`` via
    ``ctx.save_for_backward(x)`` participates in ``torch.utils.checkpoint``
    ``saved_tensors_hooks`` so gradient checkpointing discards ``x`` during forward
    and recomputes it block-by-block during backward (0 extra activation VRAM).
    Cloning ``out`` guarantees safety if downstream code mutates the output in-place.
    """

    @staticmethod
    def forward(
        ctx: Any,
        out: torch.Tensor,
        x: torch.Tensor,
        callback: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> torch.Tensor:
        ctx.callback = callback
        ctx.save_for_backward(x)
        return out.clone()

    @staticmethod
    def backward(ctx: Any, grad_out: Optional[torch.Tensor]):
        (x,) = ctx.saved_tensors
        if grad_out is not None:
            ctx.callback(grad_out, x)
        return grad_out, None, None


def _available_host_ram_bytes() -> Optional[int]:
    """Return currently available host RAM in bytes, or ``None`` if unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _run_loi_calib_pass(model: nn.Module, calib_batches_fn: Callable) -> None:
    """Execute one calibration pass over ``calib_batches_fn`` with clean gradients."""
    model.zero_grad(set_to_none=True)
    sig = inspect.signature(calib_batches_fn)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    result = calib_batches_fn(model) if len(pos_params) >= 1 else calib_batches_fn()
    if isinstance(result, torch.Tensor):
        result.backward()
    elif result is not None and not isinstance(result, (int, float, str, bytes, dict)):
        for item in result:
            if isinstance(item, torch.Tensor):
                item.backward()


def _apply_loi_svd_to_pair(
    pair: LoRAPair,
    U: Optional[torch.Tensor],
    Vh: Optional[torch.Tensor],
    *,
    r_eff: int,
    lora_scale: float,
    scale_factor: float,
    compensate_base: bool,
    zero_offset: bool,
    ddp_broadcast: bool,
    is_dist: bool,
    is_rank0: bool,
) -> tuple[bool, bool]:
    """Write Theorem 5.1 / zero-offset LOI factors to ``pair`` and broadcast in DDP.

    Returns ``(did_compensate, did_zero_offset)``.
    """
    p_a = pair.param_a
    p_b = pair.param_b
    can_compensate = compensate_base and _is_unquantized_dense_linear(pair.base_layer)
    did_compensate = False
    did_zero_offset = False

    if is_rank0 or not ddp_broadcast:
        assert U is not None and Vh is not None
        if zero_offset:
            V_1 = Vh[:r_eff, :].T  # (n, r_eff)
            factor = math.sqrt(scale_factor / lora_scale)
            p_b.data.zero_()
            p_a.data.zero_()
            p_a.data[:r_eff, :].copy_((V_1.T * factor).to(device=p_a.device, dtype=p_a.dtype))
            did_zero_offset = True
        else:
            U_1 = U[:, :r_eff]  # (m, r_eff)
            if Vh.shape[0] >= 2 * r_eff:
                # Exact Theorem 5.1 disjoint top-2r subspace pairing.
                V_2 = Vh[r_eff : 2 * r_eff, :].T
            else:
                # Small-matrix fallback when min(m, n) < 2r: use all disjoint vectors
                # beyond r first, then pad cleanly from the remaining top vectors.
                tail = Vh[r_eff:, :].T
                need = r_eff - tail.shape[1]
                V_2 = torch.cat([tail, Vh[:need, :].T], dim=1)

            sigma_init = torch.full((r_eff,), float(scale_factor), device=U.device, dtype=U.dtype)
            _write_balanced_factors(p_a, p_b, U_1, sigma_init, V_2, lora_scale)

            if can_compensate and pair.base_layer is not None:
                delta_w = lora_scale * (
                    p_b.detach().to(dtype=torch.float32) @ p_a.detach().to(dtype=torch.float32)
                )
                w_base = pair.base_layer.weight
                w_new = (
                    w_base.detach().to(dtype=torch.float32)
                    - delta_w.to(device=w_base.device)
                ).to(dtype=w_base.dtype)
                w_base.data.copy_(w_new)
                did_compensate = True
            elif compensate_base and not can_compensate:
                warnings.warn(
                    f"apply_riemann_loi: base layer {pair.name!r} is quantized or non-dense; "
                    "skipping base weight compensation (set zero_offset=True for exact "
                    "zero perturbation on quantized bases).",
                    UserWarning,
                    stacklevel=3,
                )
    else:
        did_zero_offset = zero_offset
        did_compensate = (not zero_offset) and can_compensate

    if ddp_broadcast and is_dist:
        _ddp_broadcast_tensor(p_a, src=0)
        _ddp_broadcast_tensor(p_b, src=0)
        if did_compensate and pair.base_layer is not None:
            _ddp_broadcast_tensor(pair.base_layer.weight, src=0)

    return did_compensate, did_zero_offset


def apply_riemann_loi(
    model: nn.Module,
    calib_batches_fn: Callable,
    *,
    rank: Optional[int] = None,
    alpha: Optional[float] = None,
    scale_factor: float = 1e-3,
    compensate_base: bool = True,
    zero_offset: bool = False,
    num_power_iters: int = 4,
    oversample: int = 8,
    use_randomized_svd: bool = True,
    ddp_broadcast: bool = True,
    adapter_name: str = "default",
    seed: int = 0,
    low_ram: bool | str = "auto",
    loss_scale: float = 1.0,
) -> dict[str, Any]:
    """Apply Section 5 Locally Optimal Initialization (LOI) from arXiv:2507.12142v2.

    Accumulates the initial full-matrix Euclidean loss gradient ``G = dL/dW`` on a few
    calibration batches using lightweight forward/backward hooks (works for both dense
    and frozen-quantized bases!), syncs gradients across DDP ranks, extracts the top-``2r``
    singular subspace of ``G``, and initializes each LoRA layer according to Theorem 5.1:

    - Disjoint subspace pairing ``A_L = U_{1:r}``, ``B_R = V_{r+1:2r}`` so the initial
      tangent space ``T_{Delta W_0} M_r`` captures the ENTIRE top-``2r`` singular
      subspace of ``G`` (doubling captured gradient energy vs standard rank-``r`` init).
    - When ``zero_offset=False`` and ``compensate_base=True`` on unquantized dense bases,
      compensates ``W' = W - Delta W_0`` using the exact cast ``(lora_A, lora_B)`` so
      step-0 model outputs are preserved identically.
    - When ``zero_offset=True`` (useful for frozen quantized bases that cannot be mutated),
      sets ``lora_B = 0`` and aligns ``lora_A`` with ``V_{1:r}^T`` so ``Delta W_0 == 0``
      exactly while step 1 captures the top-``r`` gradient subspace.
    - Broadcasts rank-0 initialized tensors across DDP ranks when ``ddp_broadcast=True``
      so all ranks start bit-identical.
    - When ``low_ram`` is enabled (explicitly ``True``, or ``"auto"`` when dense FP32
      gradient storage would exceed 35% of available host RAM), runs a streaming 2-pass
      randomized sketch (``Y = G @ Omega``, ``Q = qr(Y)``, ``B = Q.T @ G``) that never
      materializes full ``(m, n)`` gradient matrices on CPU or GPU.

    Args:
        model: Adapted model (PEFT, LyCORIS, custom LoRA, or DDP-wrapped).
        calib_batches_fn: Callable ``()`` or ``(model)`` that runs forward/backward passes
            on calibration batches (may call ``.backward()`` internally or return/yield
            scalar loss tensors which this function differentiates). Must be deterministic
            across repeated calls when ``low_ram`` streaming 2-pass sketching is active.
        rank: Optional LoRA rank (validated/fallback against module's ``lora_A.shape[0]``).
        alpha: Optional LoRA alpha (fallback scaling ``alpha / rank`` if module has no
            ``.scaling`` attribute).
        scale_factor: Positive singular-value scale ``epsilon`` for ``Delta W_0``
            (default: ``1e-3``).
        compensate_base: Subtract ``Delta W_0`` from unquantized dense ``base_layer.weight``
            to preserve exact step-0 outputs (default: ``True``).
        zero_offset: Force exact zero initial adapter ``lora_B = 0`` with ``lora_A``
            aligned to ``V_{1:r}^T`` without modifying base weights (default: ``False``).
        num_power_iters: Power iterations for dense randomized SVD (default: ``4``).
        oversample: Oversampling columns for randomized SVD (default: ``8``).
        use_randomized_svd: Use Halko-Martinsson-Tropp randomized SVD on large layers
            (default: ``True``; small layers always use exact SVD).
        ddp_broadcast: Broadcast rank-0 initialized factors and compensated base weights
            to all DDP ranks (default: ``True``).
        adapter_name: PEFT adapter name (default: ``"default"``).
        seed: Deterministic RNG seed for randomized SVD sketching (default: ``0``).
        low_ram: ``"auto"`` (default), ``True``, or ``False``. Uses 2-pass streaming
            randomized sketching instead of dense ``(m, n)`` FP32 CPU accumulation when
            ``True`` or when ``"auto"`` detects dense storage exceeds 35% of available RAM.
        loss_scale: Positive gradient scale factor applied by caller during calibration
            backward (e.g., FP16 GradScaler scale). Gradients are unscaled by
            ``1 / loss_scale`` before norm checks and SVD (default: ``1.0``).

    Returns:
        Summary dict with ``layers_initialized``, ``compensated_layers``,
        ``zero_offset_layers``, ``skipped_layers``, and ``low_ram``.
    """
    if scale_factor <= 0.0 or not math.isfinite(scale_factor):
        raise ValueError(f"scale_factor must be finite and positive, got {scale_factor!r}")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError(f"rank must be a positive integer or None, got {rank!r}")
    if alpha is not None and (alpha <= 0.0 or not math.isfinite(alpha)):
        raise ValueError(f"alpha must be finite and positive or None, got {alpha!r}")
    if not (isinstance(low_ram, bool) or low_ram == "auto"):
        raise ValueError(f"low_ram must be True, False, or 'auto', got {low_ram!r}")
    if (
        isinstance(loss_scale, bool)
        or not isinstance(loss_scale, (int, float))
        or loss_scale <= 0.0
        or not math.isfinite(loss_scale)
    ):
        raise ValueError(f"loss_scale must be finite and positive, got {loss_scale!r}")

    fallback_scale = (float(alpha) / float(rank)) if (alpha is not None and rank is not None) else 1.0
    pairs = discover_lora_pairs(model, adapter_name=adapter_name, default_scale=fallback_scale)
    if not pairs:
        return {
            "layers_initialized": 0,
            "compensated_layers": 0,
            "zero_offset_layers": 0,
            "skipped_layers": 0,
            "low_ram": False,
        }

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    is_rank0 = (not is_dist) or (dist.get_rank() == 0)

    est_dense_bytes = sum(
        int(pair.param_b.shape[0]) * int(pair.param_a.shape[1]) * 4
        for pair in pairs
        if pair.module is not None
    )
    if low_ram is True:
        use_low_ram = True
    elif low_ram is False:
        use_low_ram = False
    else:
        avail_ram = _available_host_ram_bytes()
        use_low_ram = bool(
            use_randomized_svd
            and avail_ram is not None
            and est_dense_bytes > avail_ram * 0.35
        )
        if is_dist:
            flag_dev = (
                torch.cuda.current_device()
                if dist.get_backend() == "nccl"
                else torch.device("cpu")
            )
            flag = torch.tensor([1 if use_low_ram else 0], dtype=torch.int32, device=flag_dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            use_low_ram = bool(flag.item())

    inv_loss_scale = 1.0 / float(loss_scale)
    oversample_eff = max(0, int(oversample))

    def _pair_spec(pair: LoRAPair) -> tuple[int, int, int, int, float]:
        m_dim, r_full = pair.param_b.shape
        n_dim = pair.param_a.shape[1]
        r_target = min(rank if rank is not None else r_full, r_full)
        r_eff = min(r_target, m_dim, n_dim)
        k_sketch = min(2 * r_eff + oversample_eff, m_dim, n_dim)
        s = pair.scale
        if alpha is not None and pair.module is not None and not hasattr(pair.module, "scaling"):
            s = float(alpha) / float(r_target)
        return m_dim, n_dim, r_eff, k_sketch, s

    def _wrap_capture_hook(accumulate_fn: Callable[[torch.Tensor, torch.Tensor], None]):
        def _fwd_hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return None
            if isinstance(output, tuple):
                if not output or not isinstance(output[0], torch.Tensor) or not output[0].requires_grad:
                    return None
                wrapped = _LOICaptureFn.apply(output[0], inputs[0].detach(), accumulate_fn)
                return (wrapped, *output[1:])
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return None
            return _LOICaptureFn.apply(output, inputs[0].detach(), accumulate_fn)

        return _fwd_hook

    layers_initialized = 0
    compensated_layers = 0
    zero_offset_layers = 0
    skipped_layers = 0

    if use_low_ram:
        # 2-pass streaming randomized sketch: never materializes (m_i, n_i) matrices.
        y_accum: dict[str, torch.Tensor] = {}
        hit_counts_p1: dict[str, int] = {pair.name: 0 for pair in pairs}
        hooks: list[torch.utils.hooks.RemovableHandle] = []

        def _make_pass1_hook(layer_idx: int, layer_name: str, out_dim: int, in_dim: int, k_sketch: int):
            def _accumulate_p1(grad_out: torch.Tensor, x_bwd: torch.Tensor) -> None:
                with torch.no_grad():
                    go2d = grad_out.detach().reshape(-1, out_dim)
                    x2d = x_bwd.detach().reshape(-1, in_dim)
                    n_tokens = go2d.shape[0]
                    if x2d.shape[0] != n_tokens or n_tokens == 0:
                        return
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(int(seed) + layer_idx * 1009)
                    omega = torch.randn((in_dim, k_sketch), dtype=torch.float32, generator=gen)
                    if go2d.device.type != "cpu":
                        omega = omega.to(device=go2d.device)
                    chunk_size = 4096
                    y_mat = torch.zeros((out_dim, k_sketch), device=go2d.device, dtype=torch.float32)
                    for start in range(0, n_tokens, chunk_size):
                        end = min(start + chunk_size, n_tokens)
                        go_chunk = go2d[start:end].to(dtype=torch.float32)
                        x_chunk = x2d[start:end].to(device=go2d.device, dtype=torch.float32)
                        x_omega = x_chunk @ omega
                        y_mat.addmm_(go_chunk.T, x_omega, alpha=inv_loss_scale)
                    del omega
                    y_cpu = y_mat.to(device="cpu", dtype=torch.float32) if go2d.device.type != "cpu" else y_mat
                    del y_mat
                    if layer_name not in y_accum:
                        y_accum[layer_name] = y_cpu
                    else:
                        y_accum[layer_name].add_(y_cpu)
                    hit_counts_p1[layer_name] += 1

            return _wrap_capture_hook(_accumulate_p1)

        specs = [_pair_spec(pair) for pair in pairs]
        for idx, (pair, (m_dim, n_dim, _r_eff, k_sketch, _s)) in enumerate(zip(pairs, specs)):
            if pair.module is None or k_sketch <= 0:
                continue
            hooks.append(
                pair.module.register_forward_hook(
                    _make_pass1_hook(idx, pair.name, m_dim, n_dim, k_sketch)
                )
            )

        fork_devices = (
            sorted({p.param_b.device.index for p in pairs if p.param_b.device.type == "cuda"})
            if torch.cuda.is_available()
            else []
        )
        try:
            # Fork PyTorch RNG around Pass 1 so Pass 2 replays identical random draws
            # if calib_batches_fn samples noise/timesteps via PyTorch RNG.
            with torch.random.fork_rng(devices=fork_devices):
                _run_loi_calib_pass(model, calib_batches_fn)
        finally:
            for h in hooks:
                h.remove()
            hooks.clear()
            model.zero_grad(set_to_none=True)

        # Build thin orthonormal range bases Q_i (m_i, k_sketch) on CPU FP32 and free Y_i.
        q_map: dict[str, Optional[torch.Tensor]] = {}
        with torch.no_grad():
            for pair, (m_dim, _n_dim, _r_eff, k_sketch, _s) in zip(pairs, specs):
                if pair.module is None or k_sketch <= 0:
                    q_map[pair.name] = None
                    continue
                y_cpu = y_accum.pop(pair.name, None)
                if y_cpu is None:
                    if is_dist:
                        y_cpu = torch.zeros((m_dim, k_sketch), dtype=torch.float32)
                    else:
                        q_map[pair.name] = None
                        continue
                else:
                    if hit_counts_p1[pair.name] > 1:
                        y_cpu.div_(float(hit_counts_p1[pair.name]))
                if is_dist:
                    _ddp_all_reduce_avg(y_cpu)
                y_norm = float(y_cpu.norm().item())
                if y_norm <= 1e-12 or not math.isfinite(y_norm):
                    del y_cpu
                    q_map[pair.name] = None
                    continue
                q_cpu, _ = torch.linalg.qr(y_cpu, mode="reduced")
                q_map[pair.name] = q_cpu.contiguous()
                del y_cpu
        y_accum.clear()

        # Pass 2: accumulate projected sketches B_i = Q_i^T G_i of shape (k_sketch, n_i).
        b_accum: dict[str, torch.Tensor] = {}
        hit_counts_p2: dict[str, int] = {pair.name: 0 for pair in pairs}

        def _make_pass2_hook(layer_name: str, out_dim: int, in_dim: int, k_sketch: int):
            def _accumulate_p2(grad_out: torch.Tensor, x_bwd: torch.Tensor) -> None:
                q_cpu = q_map.get(layer_name)
                if q_cpu is None:
                    return
                with torch.no_grad():
                    go2d = grad_out.detach().reshape(-1, out_dim)
                    x2d = x_bwd.detach().reshape(-1, in_dim)
                    n_tokens = go2d.shape[0]
                    if x2d.shape[0] != n_tokens or n_tokens == 0:
                        return
                    q_dev = q_cpu.to(device=go2d.device, dtype=torch.float32) if go2d.device.type != "cpu" else q_cpu
                    chunk_size = 4096
                    b_mat = torch.zeros((k_sketch, in_dim), device=go2d.device, dtype=torch.float32)
                    for start in range(0, n_tokens, chunk_size):
                        end = min(start + chunk_size, n_tokens)
                        go_chunk = go2d[start:end].to(dtype=torch.float32)
                        x_chunk = x2d[start:end].to(device=go2d.device, dtype=torch.float32)
                        qt_go = (go_chunk @ q_dev).T
                        b_mat.addmm_(qt_go, x_chunk, alpha=inv_loss_scale)
                    del q_dev
                    b_cpu = b_mat.to(device="cpu", dtype=torch.float32) if go2d.device.type != "cpu" else b_mat
                    del b_mat
                    if layer_name not in b_accum:
                        b_accum[layer_name] = b_cpu
                    else:
                        b_accum[layer_name].add_(b_cpu)
                    hit_counts_p2[layer_name] += 1

            return _wrap_capture_hook(_accumulate_p2)

        any_active_p2 = any(q is not None for q in q_map.values())
        if any_active_p2:
            for pair, (m_dim, n_dim, _r_eff, k_sketch, _s) in zip(pairs, specs):
                if pair.module is None or q_map.get(pair.name) is None:
                    continue
                hooks.append(
                    pair.module.register_forward_hook(
                        _make_pass2_hook(pair.name, m_dim, n_dim, k_sketch)
                    )
                )
            try:
                _run_loi_calib_pass(model, calib_batches_fn)
            finally:
                for h in hooks:
                    h.remove()
                hooks.clear()
                model.zero_grad(set_to_none=True)

        with torch.no_grad():
            for pair, (m_dim, n_dim, r_eff, k_sketch, s) in zip(pairs, specs):
                q_cpu = q_map.pop(pair.name, None)
                b_cpu = b_accum.pop(pair.name, None)
                if q_cpu is None:
                    skipped_layers += 1
                    continue
                if b_cpu is None:
                    if is_dist:
                        b_cpu = torch.zeros((k_sketch, n_dim), dtype=torch.float32)
                    else:
                        del q_cpu
                        skipped_layers += 1
                        continue
                else:
                    if hit_counts_p2[pair.name] > 1:
                        b_cpu.div_(float(hit_counts_p2[pair.name]))

                if is_dist:
                    _ddp_all_reduce_avg(b_cpu)

                b_norm = float(b_cpu.norm().item())
                if b_norm <= 1e-12 or not math.isfinite(b_norm):
                    del q_cpu, b_cpu
                    skipped_layers += 1
                    continue

                U_out: Optional[torch.Tensor] = None
                Vh_out: Optional[torch.Tensor] = None
                if is_rank0 or not ddp_broadcast:
                    q_dev = q_cpu.to(device=pair.param_b.device, dtype=torch.float32)
                    b_dev = b_cpu.to(device=pair.param_b.device, dtype=torch.float32)
                    u_b, s_vals, vh_full = torch.linalg.svd(b_dev, full_matrices=False)
                    u_full = q_dev @ u_b
                    k_req = min(2 * r_eff, min(m_dim, n_dim), s_vals.shape[0])
                    U_out, _S, Vh_out = svd_canonical_sign(
                        u_full[:, :k_req], s_vals[:k_req], vh_full[:k_req, :]
                    )
                    del q_dev, b_dev, u_b, s_vals, vh_full, u_full

                did_compensate, did_zero_offset = _apply_loi_svd_to_pair(
                    pair,
                    U_out,
                    Vh_out,
                    r_eff=r_eff,
                    lora_scale=s,
                    scale_factor=scale_factor,
                    compensate_base=compensate_base,
                    zero_offset=zero_offset,
                    ddp_broadcast=ddp_broadcast,
                    is_dist=is_dist,
                    is_rank0=is_rank0,
                )
                layers_initialized += 1
                if did_compensate:
                    compensated_layers += 1
                if did_zero_offset:
                    zero_offset_layers += 1
                del q_cpu, b_cpu, U_out, Vh_out

        q_map.clear()
        b_accum.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "layers_initialized": layers_initialized,
            "compensated_layers": compensated_layers,
            "zero_offset_layers": zero_offset_layers,
            "skipped_layers": skipped_layers,
            "low_ram": True,
        }

    grad_accum: dict[str, torch.Tensor] = {}
    hit_counts: dict[str, int] = {pair.name: 0 for pair in pairs}
    hooks = []

    def _make_forward_hook(layer_name: str, out_dim: int, in_dim: int):
        def _accumulate(grad_out: torch.Tensor, x_bwd: torch.Tensor) -> None:
            with torch.no_grad():
                go2d = grad_out.detach().reshape(-1, out_dim)
                x2d = x_bwd.detach().reshape(-1, in_dim)
                n_tokens = go2d.shape[0]
                if x2d.shape[0] != n_tokens:
                    return
                if go2d.device.type == "cpu":
                    g_cpu = go2d.to(dtype=torch.float32).T @ x2d.to(device=go2d.device, dtype=torch.float32)
                else:
                    # Chunk along the token dimension so temporary FP32 cast VRAM stays
                    # bounded (~64-134 MB) even on wide 8192-dim MLP layers, then accumulate
                    # on CPU RAM so 280+ full (m, n) gradient matrices consume 0 persistent GPU VRAM.
                    chunk_size = 4096
                    g_mat = torch.zeros((out_dim, in_dim), device=go2d.device, dtype=torch.float32)
                    for start in range(0, n_tokens, chunk_size):
                        end = min(start + chunk_size, n_tokens)
                        go_chunk = go2d[start:end].to(dtype=torch.float32)
                        x_chunk = x2d[start:end].to(device=go2d.device, dtype=torch.float32)
                        g_mat.addmm_(go_chunk.T, x_chunk)
                    g_cpu = g_mat.to(device="cpu", dtype=torch.float32)
                    del g_mat
                if layer_name not in grad_accum:
                    grad_accum[layer_name] = g_cpu
                else:
                    grad_accum[layer_name].add_(g_cpu)
                hit_counts[layer_name] += 1

        return _wrap_capture_hook(_accumulate)

    for pair in pairs:
        if pair.module is None:
            continue
        m_dim = pair.param_b.shape[0]
        n_dim = pair.param_a.shape[1]
        hooks.append(pair.module.register_forward_hook(_make_forward_hook(pair.name, m_dim, n_dim)))

    try:
        _run_loi_calib_pass(model, calib_batches_fn)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)

    with torch.no_grad():
        for idx, pair in enumerate(pairs):
            m_dim, n_dim, r_eff, _k_sketch, s = _pair_spec(pair)
            p_b = pair.param_b

            G_cpu = grad_accum.pop(pair.name, None)
            if G_cpu is None:
                if is_dist:
                    G = torch.zeros((m_dim, n_dim), device=p_b.device, dtype=torch.float32)
                else:
                    skipped_layers += 1
                    continue
            else:
                if hit_counts[pair.name] > 1:
                    G_cpu.div_(float(hit_counts[pair.name]))
                G = G_cpu.to(device=p_b.device, dtype=torch.float32)
                del G_cpu

            if loss_scale != 1.0:
                G.div_(float(loss_scale))

            if is_dist:
                _ddp_all_reduce_avg(G)

            g_norm = float(G.norm().item())
            if g_norm <= 1e-12 or not math.isfinite(g_norm):
                del G
                skipped_layers += 1
                continue

            U_out = None
            Vh_out = None
            if is_rank0 or not ddp_broadcast:
                gen = torch.Generator(device=G.device)
                gen.manual_seed(int(seed) + idx * 1009)
                k_req = min(2 * r_eff, min(m_dim, n_dim))
                U_out, _S, Vh_out = _top_k_svd(
                    G,
                    k_req,
                    use_randomized=use_randomized_svd,
                    num_power_iters=num_power_iters,
                    oversample=oversample,
                    generator=gen,
                )

            did_compensate, did_zero_offset = _apply_loi_svd_to_pair(
                pair,
                U_out,
                Vh_out,
                r_eff=r_eff,
                lora_scale=s,
                scale_factor=scale_factor,
                compensate_base=compensate_base,
                zero_offset=zero_offset,
                ddp_broadcast=ddp_broadcast,
                is_dist=is_dist,
                is_rank0=is_rank0,
            )

            layers_initialized += 1
            if did_compensate:
                compensated_layers += 1
            if did_zero_offset:
                zero_offset_layers += 1
            del G, U_out, Vh_out

    grad_accum.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "layers_initialized": layers_initialized,
        "compensated_layers": compensated_layers,
        "zero_offset_layers": zero_offset_layers,
        "skipped_layers": skipped_layers,
        "low_ram": False,
    }
