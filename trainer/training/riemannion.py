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
        return added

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

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_state_dict_preserve_fp32(self, state_dict)
        for group in self.param_groups:
            group.setdefault("_base_lr", group["lr"])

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

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        """Perform a single optimization step over paired LoRA manifolds and fallback params."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        stepped_pairs: set[int] = set()
        for group in self.param_groups:
            lr = float(group["lr"])
            adamw_lr = group.get("adamw_lr")
            if adamw_lr is not None:
                base_lr = float(group.get("_base_lr", lr))
                eff_adamw_lr = float(adamw_lr) * (lr / base_lr) if base_lr > 0.0 else float(adamw_lr)
            else:
                eff_adamw_lr = lr
            adamw_betas = tuple(group["adamw_betas"])
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            use_kahan = bool(group.get("use_kahan", True))

            for p in group["params"]:
                pid = id(p)
                if pid in self._paired_param_ids:
                    if pid in self._pairs_by_b and pid not in stepped_pairs:
                        stepped_pairs.add(pid)
                        p_a, p_b, lora_scale = self._pairs_by_b[pid]
                        self._step_lora_pair(p_a, p_b, lora_scale, group)
                    continue

                if p.grad is None or p.numel() == 0:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Riemannion does not support sparse gradients")
                if p.is_complex():
                    raise RuntimeError("Riemannion does not support complex parameters")
                _adamw_fallback_step(
                    p,
                    p.grad,
                    self.state[p],
                    lr=eff_adamw_lr,
                    betas=adamw_betas,
                    eps=eps,
                    weight_decay=weight_decay,
                    use_kahan=use_kahan,
                )

        return loss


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

    Args:
        model: Adapted model (PEFT, LyCORIS, custom LoRA, or DDP-wrapped).
        calib_batches_fn: Callable ``()`` or ``(model)`` that runs forward/backward passes
            on calibration batches (may call ``.backward()`` internally or return/yield
            scalar loss tensors which this function differentiates).
        rank: Optional LoRA rank (validated/fallback against module's ``lora_A.shape[0]``).
        alpha: Optional LoRA alpha (fallback scaling ``alpha / rank`` if module has no
            ``.scaling`` attribute).
        scale_factor: Positive singular-value scale ``epsilon`` for ``Delta W_0``
            (default: ``1e-3``).
        compensate_base: Subtract ``Delta W_0`` from unquantized dense ``base_layer.weight``
            to preserve exact step-0 outputs (default: ``True``).
        zero_offset: Force exact zero initial adapter ``lora_B = 0`` with ``lora_A``
            aligned to ``V_{1:r}^T`` without modifying base weights (default: ``False``).
        num_power_iters: Power iterations for randomized SVD (default: ``4``).
        oversample: Oversampling columns for randomized SVD (default: ``8``).
        use_randomized_svd: Use Halko-Martinsson-Tropp randomized SVD on large layers
            (default: ``True``; small layers always use exact SVD).
        ddp_broadcast: Broadcast rank-0 initialized factors and compensated base weights
            to all DDP ranks (default: ``True``).
        adapter_name: PEFT adapter name (default: ``"default"``).
        seed: Deterministic RNG seed for randomized SVD sketching (default: ``0``).

    Returns:
        Summary dict with ``layers_initialized``, ``compensated_layers``,
        ``zero_offset_layers``, and ``skipped_layers``.
    """
    if scale_factor <= 0.0 or not math.isfinite(scale_factor):
        raise ValueError(f"scale_factor must be finite and positive, got {scale_factor!r}")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError(f"rank must be a positive integer or None, got {rank!r}")
    if alpha is not None and (alpha <= 0.0 or not math.isfinite(alpha)):
        raise ValueError(f"alpha must be finite and positive or None, got {alpha!r}")

    fallback_scale = (float(alpha) / float(rank)) if (alpha is not None and rank is not None) else 1.0
    pairs = discover_lora_pairs(model, adapter_name=adapter_name, default_scale=fallback_scale)
    if not pairs:
        return {
            "layers_initialized": 0,
            "compensated_layers": 0,
            "zero_offset_layers": 0,
            "skipped_layers": 0,
        }

    pair_by_name = {pair.name: pair for pair in pairs}
    grad_accum: dict[str, torch.Tensor] = {}
    hit_counts: dict[str, int] = {pair.name: 0 for pair in pairs}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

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

        def _fwd_hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return None
            if isinstance(output, tuple):
                if not output or not isinstance(output[0], torch.Tensor) or not output[0].requires_grad:
                    return None
                wrapped = _LOICaptureFn.apply(output[0], inputs[0].detach(), _accumulate)
                return (wrapped, *output[1:])
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return None
            return _LOICaptureFn.apply(output, inputs[0].detach(), _accumulate)

        return _fwd_hook

    for pair in pairs:
        if pair.module is None:
            continue
        m_dim = pair.param_b.shape[0]
        n_dim = pair.param_a.shape[1]
        hooks.append(pair.module.register_forward_hook(_make_forward_hook(pair.name, m_dim, n_dim)))

    try:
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
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    is_rank0 = (not is_dist) or (dist.get_rank() == 0)

    layers_initialized = 0
    compensated_layers = 0
    zero_offset_layers = 0
    skipped_layers = 0

    with torch.no_grad():
        for idx, pair in enumerate(pairs):
            p_a = pair.param_a
            p_b = pair.param_b
            m_dim, r_full = p_b.shape
            n_dim = p_a.shape[1]
            r_target = min(rank if rank is not None else r_full, r_full)
            r_eff = min(r_target, m_dim, n_dim)

            # Resolve PEFT scale: prefer explicit module scaling; fall back to alpha / rank.
            s = pair.scale
            if alpha is not None and pair.module is not None and not hasattr(pair.module, "scaling"):
                s = float(alpha) / float(r_target)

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

            if is_dist:
                _ddp_all_reduce_avg(G)

            g_norm = float(G.norm().item())
            if g_norm <= 1e-12 or not math.isfinite(g_norm):
                del G
                skipped_layers += 1
                continue

            can_compensate = compensate_base and _is_unquantized_dense_linear(pair.base_layer)
            did_compensate = False
            did_zero_offset = False

            if is_rank0 or not ddp_broadcast:
                gen = torch.Generator(device=G.device)
                gen.manual_seed(int(seed) + idx * 1009)
                k_req = min(2 * r_eff, min(m_dim, n_dim))
                U, _S, Vh = _top_k_svd(
                    G,
                    k_req,
                    use_randomized=use_randomized_svd,
                    num_power_iters=num_power_iters,
                    oversample=oversample,
                    generator=gen,
                )

                if zero_offset:
                    V_1 = Vh[:r_eff, :].T  # (n, r_eff)
                    factor = math.sqrt(scale_factor / s)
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

                    sigma_init = torch.full((r_eff,), float(scale_factor), device=G.device, dtype=G.dtype)
                    _write_balanced_factors(p_a, p_b, U_1, sigma_init, V_2, s)

                    if can_compensate and pair.base_layer is not None:
                        delta_w = s * (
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
                            stacklevel=2,
                        )
            else:
                did_zero_offset = zero_offset
                did_compensate = (not zero_offset) and can_compensate

            if ddp_broadcast and is_dist:
                _ddp_broadcast_tensor(p_a, src=0)
                _ddp_broadcast_tensor(p_b, src=0)
                if did_compensate and pair.base_layer is not None:
                    _ddp_broadcast_tensor(pair.base_layer.weight, src=0)

            layers_initialized += 1
            if did_compensate:
                compensated_layers += 1
            if did_zero_offset:
                zero_offset_layers += 1
            del G

    grad_accum.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "layers_initialized": layers_initialized,
        "compensated_layers": compensated_layers,
        "zero_offset_layers": zero_offset_layers,
        "skipped_layers": skipped_layers,
    }
