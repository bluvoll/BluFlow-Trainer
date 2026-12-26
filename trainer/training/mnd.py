"""Production PyTorch implementation of the MND (Matrix Normal Diagonal) optimizer.

Implements Algorithm 1 (and the Section 6 / Appendix E.3 / Appendix H.1 variants) from:
    Parshakova, Gower, & Orenstein,
    "Stochastic optimization methods through statistical whitening",
    arXiv:2610.24839v2.

Preserves exact mathematical parity with the reference implementation while adding:
- FP32 Kahan residual compensation (``use_kahan=True`` by default) for BF16/FP16
  parameters so small learning rates (e.g. ``2e-5`` on BF16 LoRA adapters) never stall
  on low-precision ULP rounding, for both Euclidean and ``angular_ball`` updates.
- FP32/FP64-preserving ``load_state_dict`` so PyTorch's default optimizer state casting
  never silently truncates FP32 moments, Kronecker factors, or Kahan buffers to BF16
  on checkpoint resume.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import chain
import math
from typing import Any, Callable, Iterable, Optional, Tuple, Union
import warnings

import torch
from torch.optim.optimizer import Optimizer


def _as_2d_shape(tensor: torch.Tensor) -> Tuple[int, int]:
    """Return ``(m, n)`` matrix dimensions for tensors of arbitrary rank."""
    if tensor.ndim == 2:
        return tensor.shape[0], tensor.shape[1]
    if tensor.ndim > 2:
        return tensor.shape[0], tensor.numel() // tensor.shape[0]
    return tensor.numel(), 1


def _is_low_precision(dtype: torch.dtype) -> bool:
    return dtype in (torch.bfloat16, torch.float16)


def _is_sdnq_tensor(tensor: Any) -> bool:
    return hasattr(tensor, "sdnq_dequantizer")


def _state_dtype_for(param: torch.Tensor) -> torch.dtype:
    return torch.float64 if param.dtype == torch.float64 else torch.float32


def _init_r_ref(p: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Compute fixed reference RMS scale on a 2D+ parameter's first step."""
    p_fp = p.dequantize(dtype=dtype) if _is_sdnq_tensor(p) else p.detach().to(dtype=dtype)
    r0 = float(torch.sqrt(p_fp.square().mean()).item())
    if r0 > 1e-4:
        return torch.tensor(r0, dtype=dtype, device=p.device)
    fan_out = p.shape[0]
    fan_in = p.numel() // fan_out
    scale = math.sqrt(2.0 / float(fan_in + fan_out))
    return torch.tensor(scale, dtype=dtype, device=p.device)


def _cautious_mask(u: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Mask coordinates where ``u`` and ``g`` disagree in sign, rescaled by agreement mean."""
    mask = (u * g > 0).to(u.dtype)
    return u * mask / mask.mean().clamp_min(1e-3)


def _angular_ball_step(
    p_work: torch.Tensor,
    u: torch.Tensor,
    r_ref: torch.Tensor,
    lr: Union[float, torch.Tensor],
    weight_decay: float,
    clip: Optional[float],
    eps: float,
    g_work: Optional[torch.Tensor] = None,
    cautious: bool = False,
) -> torch.Tensor:
    """Apply pre-ball RMS-clipped, SNR-damped ``angular_ball`` update to a 2D+ tensor."""
    numel = p_work.numel()
    norm_eps = max(float(eps), 1e-12)

    if clip is not None:
        u_rms = torch.sqrt(u.square().mean() + norm_eps * norm_eps)
        u = u / torch.clamp(u_rms / clip, min=1.0)

    radius_ref = r_ref * math.sqrt(float(numel))
    if weight_decay > 0.0:
        radius_max = radius_ref / weight_decay
        radius_cap = torch.minimum(radius_ref, radius_max)
    else:
        radius_max = None
        radius_cap = radius_ref

    r = p_work.norm()

    # Origin fallback (for example, zero-initialized adapters): smooth Euclidean step clamped to R_max.
    if cautious and g_work is not None:
        u_orig = _cautious_mask(u, g_work)
        if clip is not None:
            u_orig_rms = torch.sqrt(u_orig.square().mean() + norm_eps * norm_eps)
            u_orig = u_orig / torch.clamp(u_orig_rms / clip, min=1.0)
    else:
        u_orig = u
    p_orig = p_work - lr * u_orig
    if radius_max is not None:
        r_orig = p_orig.norm()
        p_orig = torch.where(
            r_orig > radius_max,
            p_orig * (radius_max / r_orig.clamp_min(norm_eps)),
            p_orig,
        )

    # Nonzero branch: SNR-damped tangent geodesic rotation + clamped radial evolution.
    p_hat = p_work / r.clamp_min(norm_eps)
    u_par = torch.sum(u * p_hat)
    u_perp = u - u_par * p_hat
    if cautious and g_work is not None:
        g_par = torch.sum(g_work * p_hat)
        g_perp = g_work - g_par * p_hat
        u_par = torch.where(u_par * g_par > 0, u_par, torch.zeros_like(u_par))
        # Mask in tangent space without 1/p L2 inflation, then re-orthogonalize against p_hat.
        u_perp = u_perp * (u_perp * g_perp > 0).to(u.dtype)
        u_perp = u_perp - torch.sum(u_perp * p_hat) * p_hat
    u_perp_norm = u_perp.norm()

    clip_ref = clip if clip is not None else 1.0
    s_perp = (u_perp_norm / (math.sqrt(float(numel)) * clip_ref)).clamp_max(1.0)
    theta = torch.atan2(lr * s_perp * torch.maximum(r, radius_cap), r.clamp_min(norm_eps))

    u_perp_hat = u_perp / u_perp_norm.clamp_min(norm_eps)
    p_rot = p_hat * torch.cos(theta) - u_perp_hat * torch.sin(theta)
    p_dir = torch.where(
        u_perp_norm > norm_eps,
        p_rot / p_rot.norm().clamp_min(norm_eps),
        p_hat,
    )

    r_new = (r - lr * u_par).clamp_min(0.0)
    if radius_max is not None:
        r_new = torch.minimum(r_new, radius_max)

    return torch.where(r <= norm_eps, p_orig, p_dir * r_new)


def _mnd_step_param(
    p: torch.Tensor,
    grad: torch.Tensor,
    m_buf: torch.Tensor,
    r_buf: torch.Tensor,
    c_buf: torch.Tensor,
    r_ref: Optional[torch.Tensor],
    kahan_comp: Optional[torch.Tensor],
    lr_t: torch.Tensor,
    beta: float,
    prior_w: float,
    sample_w: float,
    eps: float,
    weight_decay: float,
    centered: bool,
    num_sweeps: int,
    use_angular_ball: bool,
    angular_ball_clip: Optional[float],
    cautious: bool,
) -> None:
    """Execute one MND update step for a single parameter tensor."""
    m, n = m_buf.shape
    state_dtype = m_buf.dtype
    g = grad.to(dtype=state_dtype)
    # Compute centered residual before updating M_t in-place.
    x = g - m_buf if centered else g
    x_sq = x.square()

    # Momentum update: M_t = beta * M_{t-1} + (1 - beta) * G_t.
    m_buf.mul_(beta).add_(g, alpha=1.0 - beta)

    # Alternating KL projection sweeps keeping (r_{t-1}, c_{t-1}) fixed.
    r_anchor = r_buf
    c_anchor = c_buf
    c_cur = c_anchor
    r_cur = r_anchor
    for sweep in range(num_sweeps):
        inv_c = c_cur.clamp(min=eps).reciprocal()
        if sweep == 0:
            r_prior_scale = prior_w
        else:
            r_prior_scale = prior_w * (torch.dot(inv_c, c_anchor) / n)
        r_plus = r_prior_scale * r_anchor + (sample_w / n) * torch.mv(x_sq, inv_c)

        inv_r = r_plus.clamp(min=eps).reciprocal()
        c_trace_w = torch.dot(inv_r, r_anchor) / m
        c_plus = (prior_w * c_trace_w) * c_anchor + (sample_w / m) * torch.mv(
            x_sq.t(), inv_r
        )

        # Trace balancing: tr(r_t) == tr(c_t) while preserving c_t (x) r_t.
        alpha = torch.sqrt(c_plus.sum().clamp(min=eps) / r_plus.sum().clamp(min=eps))
        r_cur = r_plus * alpha
        c_cur = c_plus / alpha

    r_buf.copy_(r_cur)
    c_buf.copy_(c_cur)

    # Whitened update: M_t / (sqrt(r_t) * sqrt(c_t)^T).
    isqrt_r = r_buf.clamp(min=eps).rsqrt()
    isqrt_c = c_buf.clamp(min=eps).rsqrt()
    update = (m_buf * isqrt_r.unsqueeze(1)) * isqrt_c.unsqueeze(0)

    if use_angular_ball:
        if p.dtype == state_dtype:
            p_work = p
        elif kahan_comp is not None:
            p_work = p.to(dtype=state_dtype).add_(kahan_comp)
        else:
            p_work = p.to(dtype=state_dtype)
        p_new = _angular_ball_step(
            p_work,
            update,
            r_ref,
            lr=lr_t,
            weight_decay=weight_decay,
            clip=angular_ball_clip,
            eps=eps,
            g_work=g if cautious else None,
            cautious=cautious,
        )
        if p.dtype == state_dtype:
            p.copy_(p_new)
        else:
            p_low = p_new.to(dtype=p.dtype)
            if kahan_comp is not None:
                # p_low + kahan_comp == p_new exactly in FP32 (Sterbenz's lemma).
                kahan_comp.copy_(p_new - p_low.to(dtype=state_dtype))
            p.copy_(p_low)
    else:
        if cautious:
            update = _cautious_mask(update, g)
        if p.dtype == state_dtype:
            if weight_decay != 0.0:
                p.mul_(1.0 - lr_t * weight_decay)
            p.sub_(update * lr_t)
        else:
            p_fp32 = p.to(dtype=state_dtype)
            if kahan_comp is not None:
                p_fp32.add_(kahan_comp)
            if weight_decay != 0.0:
                p_fp32.mul_(1.0 - lr_t * weight_decay)
            p_fp32.sub_(update * lr_t)
            p_low = p_fp32.to(dtype=p.dtype)
            if kahan_comp is not None:
                kahan_comp.copy_(p_fp32 - p_low.to(dtype=state_dtype))
            p.copy_(p_low)


def load_state_dict_preserve_fp32(optimizer: Optimizer, state_dict: dict[str, Any]) -> None:
    """Load an optimizer ``state_dict`` without downcasting FP32/FP64 state to BF16/FP16.

    PyTorch's base ``Optimizer.load_state_dict`` casts all floating-point state tensors
    (other than ``"step"``) to ``param.dtype``, which silently truncates FP32 moments and
    Kahan residuals to BF16 on resume. This helper preserves ``float64`` for FP64 params
    and ``float32`` for all other floating-point params while honoring all PyTorch hooks.
    """
    state_dict = state_dict.copy()

    for pre_hook in optimizer._optimizer_load_state_dict_pre_hooks.values():
        hook_result = pre_hook(optimizer, state_dict)
        if hook_result is not None:
            state_dict = hook_result

    groups = optimizer.param_groups
    saved_groups = deepcopy(state_dict["param_groups"])

    if len(groups) != len(saved_groups):
        raise ValueError("loaded state dict has a different number of parameter groups")
    param_lens = (len(g["params"]) for g in groups)
    saved_lens = (len(g["params"]) for g in saved_groups)
    if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens)):
        raise ValueError(
            "loaded state dict contains a parameter group "
            "that doesn't match the size of optimizer's group"
        )

    id_map = dict(
        zip(
            chain.from_iterable(g["params"] for g in saved_groups),
            chain.from_iterable(g["params"] for g in groups),
        )
    )

    def _cast(param: torch.Tensor, value: Any, key: Any = None) -> Any:
        if isinstance(value, torch.Tensor):
            if key == "step":
                return value.detach().clone()
            if _is_sdnq_tensor(value):
                return value.detach().to(device=param.device).clone()
            if value.is_floating_point():
                target_dtype = _state_dtype_for(param)
                return value.detach().to(device=param.device, dtype=target_dtype).clone()
            return value.detach().to(device=param.device).clone()
        if isinstance(value, dict):
            return {k: _cast(param, v, key=k) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(_cast(param, v) for v in value)
        return deepcopy(value)

    state: defaultdict[Any, dict[Any, Any]] = defaultdict(dict)
    for k, v in state_dict["state"].items():
        if k in id_map:
            param = id_map[k]
            state[param] = _cast(param, v)
        else:
            state[k] = deepcopy(v)

    def _update_group(group: dict[str, Any], new_group: dict[str, Any]) -> dict[str, Any]:
        new_group["params"] = group["params"]
        if "param_names" in group and "param_names" not in new_group:
            new_group["param_names"] = group["param_names"]
        return new_group

    param_groups = [_update_group(g, ng) for g, ng in zip(groups, saved_groups)]
    optimizer.__setstate__({"state": state, "param_groups": param_groups})

    for post_hook in optimizer._optimizer_load_state_dict_post_hooks.values():
        post_hook(optimizer)


class MND(Optimizer):
    """Matrix Normal Diagonal (MND) optimizer with Kronecker-factored diagonal whitening.

    Models parameter gradients as Matrix Normal with Kronecker-factored diagonal
    row/column covariance ``C ⊗ R = diag(c) ⊗ diag(r)`` and takes whitened
    momentum steps:

        W_{t+1} = W_t - lr * (M_t / (sqrt(r_t) * sqrt(c_t)^T))

    where ``M_t`` is the gradient EMA and ``(r_t, c_t)`` are updated via
    alternating closed-form KL-projection sweeps with trace balancing
    ``sum(r_t) == sum(c_t)`` (Algorithm 1 of arXiv:2610.24839v2).

    For BF16/FP16 parameters with ``use_kahan=True`` (the default), an FP32 Kahan
    compensation buffer ``kahan_comp`` stores ``p_exact - p_low`` every step so
    ``p_low + kahan_comp`` evolves identically to an FP32 master weight and tiny
    learning rates (such as ``2e-5`` on BF16 LoRA tensors) never stall.

    Args:
        params: Iterable of parameters or parameter-group dicts.
        lr: Learning rate (default: ``3e-3``).
        beta: Momentum and shared factor discount in ``(0, 1)`` (default: ``0.925``).
        beta2: Optional separate factor discount in ``(0, 1)`` for ``MND (beta_2)``.
            When ``None`` (default), uses Algorithm 1's shared ``beta`` rule with
            prior weight ``beta`` and sample weight ``beta * (1 - beta)``.
        eps: Numerical floor for clipped reciprocals, inverse square roots, and
            trace balancing (default: ``1e-9``).
        weight_decay: Decoupled weight decay coefficient (default: ``0.0``).
            When ``angular_ball=True`` on 2D+ tensors, sets the closed Frobenius
            ball ceiling ``R_max = R_ref / weight_decay``.
        centered: Use centered residuals ``X_t = G_t - M_{t-1}`` (default: ``True``).
        num_sweeps: Number of alternating row-then-column KL sweeps (default: ``1``).
        angular_ball: Enable pre-ball RMS-clipped, SNR-damped ``angular_ball``
            updates on 2D+ parameters (default: ``False``).
        angular_ball_clip: Pre-ball RMS clip threshold and SNR damping reference
            when ``angular_ball=True`` (default: ``1.0``).
        cautious: Enable cautious sign-agreement masking (default: ``False``).
        lr_1d: Optional separate learning rate for 0D/1D parameters (scales with
            LR schedules relative to the group's initial ``lr``).
        compile_step: Wrap the per-parameter update pipeline in ``torch.compile``
            (default: ``False``).
        use_kahan: Maintain an FP32 Kahan residual buffer for BF16/FP16 parameters
            (default: ``True``; no-op for FP32/FP64 parameters).
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 3e-3,
        beta: float = 0.925,
        beta2: Optional[float] = None,
        eps: float = 1e-9,
        weight_decay: float = 0.0,
        centered: bool = True,
        num_sweeps: int = 1,
        angular_ball: bool = False,
        angular_ball_clip: Optional[float] = 1.0,
        cautious: bool = False,
        lr_1d: Optional[float] = None,
        compile_step: bool = False,
        use_kahan: bool = True,
        quantize_state: bool = False,
        offload_state: bool = False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 < beta < 1.0:
            raise ValueError(f"Invalid beta: {beta}; expected 0 < beta < 1")
        if beta2 is not None and not 0.0 < beta2 < 1.0:
            raise ValueError(f"Invalid beta2: {beta2}; expected 0 < beta2 < 1")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not isinstance(num_sweeps, int) or isinstance(num_sweeps, bool) or num_sweeps < 1:
            raise ValueError(f"Invalid num_sweeps: {num_sweeps}; expected integer >= 1")
        if not isinstance(angular_ball, bool):
            raise ValueError(f"Invalid angular_ball: {angular_ball}; expected bool")
        if angular_ball_clip is not None and angular_ball_clip <= 0.0:
            raise ValueError(
                f"Invalid angular_ball_clip: {angular_ball_clip}; expected positive float or None"
            )
        if not isinstance(cautious, bool):
            raise ValueError(f"Invalid cautious: {cautious}; expected bool")
        if lr_1d is not None and lr_1d < 0.0:
            raise ValueError(f"Invalid lr_1d: {lr_1d}")
        if not isinstance(compile_step, bool):
            raise ValueError(f"Invalid compile_step: {compile_step}; expected bool")
        if not isinstance(use_kahan, bool):
            raise ValueError(f"Invalid use_kahan: {use_kahan}; expected bool")
        if not isinstance(quantize_state, bool):
            raise ValueError(f"Invalid quantize_state: {quantize_state}; expected bool")
        if not isinstance(offload_state, bool):
            raise ValueError(f"Invalid offload_state: {offload_state}; expected bool")

        defaults = dict(
            lr=lr,
            beta=beta,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            centered=centered,
            num_sweeps=num_sweeps,
            angular_ball=angular_ball,
            angular_ball_clip=angular_ball_clip,
            cautious=cautious,
            lr_1d=lr_1d,
            use_kahan=use_kahan,
            quantize_state=quantize_state,
            offload_state=offload_state,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            if "1d_lr" in group and group.get("lr_1d") is None:
                group["lr_1d"] = group["1d_lr"]
            if group.get("lr_1d") is not None and group["lr_1d"] < 0.0:
                raise ValueError(f"Invalid lr_1d: {group['lr_1d']}")
            group.setdefault("_base_lr", group["lr"])

        self._step_param_fn = _mnd_step_param
        if compile_step:
            try:
                torch._dynamo.config.recompile_limit = max(
                    torch._dynamo.config.recompile_limit, 64
                )
                self._step_param_fn = torch.compile(_mnd_step_param, dynamic=True)
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"torch.compile failed to initialize ({exc}); using eager.")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_state_dict_preserve_fp32(self, state_dict)
        for group in self.param_groups:
            group.setdefault("_base_lr", group["lr"])

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta: float = group["beta"]
            beta2: Optional[float] = group["beta2"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]
            centered: bool = group["centered"]
            num_sweeps: int = group["num_sweeps"]
            angular_ball: bool = group["angular_ball"]
            angular_ball_clip: Optional[float] = group["angular_ball_clip"]
            cautious: bool = group["cautious"]
            use_kahan: bool = group.get("use_kahan", True)
            quantize_state: bool = group.get("quantize_state", False)
            offload_state: bool = group.get("offload_state", False)
            lr_1d: Optional[float] = group.get("lr_1d")
            if lr_1d is not None:
                base_lr: float = group.get("_base_lr", lr)
                eff_lr_1d = lr_1d * (lr / base_lr) if base_lr > 0.0 else lr_1d
            else:
                eff_lr_1d = lr

            if beta2 is None:
                prior_w = beta
                sample_w = beta * (1.0 - beta)
            else:
                prior_w = beta2
                sample_w = 1.0 - beta2

            base_seed_cache: dict[torch.device, int] = {}
            param_idx = 0
            lr_cache: dict[tuple[torch.device, torch.dtype, bool], torch.Tensor] = {}
            from .mnd_kernels import can_use_fused_mnd_2d, sm89_mnd_step_2d

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MND does not support sparse gradients")
                if p.is_complex():
                    raise RuntimeError("MND does not support complex parameters")
                if p.numel() == 0:
                    continue

                param_idx += 1
                m, n = _as_2d_shape(p)
                is_sdnq = _is_sdnq_tensor(p)
                state_dtype = _state_dtype_for(p)
                use_angular_ball = angular_ball and p.ndim >= 2
                # SDNQTensor parameters use unbiased stochastic rounding directly on FP32 updates;
                # skip redundant FP32 Kahan buffers on SDNQTensor weights to preserve VRAM savings.
                # Always keep Kahan on tiny 0D/1D BF16/FP16 norms/biases (~0.4 MB total) and on
                # dense FP16 parameters (Philox stochastic rounding below only handles BF16, so
                # dense FP16 without Kahan would silently discard small updates); 2D+ BF16 weights
                # with use_kahan=False use unbiased Philox BF16 stochastic rounding when
                # quantize_state=True.
                needs_kahan = (
                    (use_kahan or p.ndim < 2 or p.dtype == torch.float16)
                    and _is_low_precision(p.dtype)
                    and not is_sdnq
                )
                use_bf16_sr = (not needs_kahan) and (not is_sdnq) and (p.dtype == torch.bfloat16) and quantize_state
                use_qstate = quantize_state and p.ndim >= 2 and (m * n >= 4096)
                buf_device = torch.device("cpu") if (offload_state and p.ndim >= 2 and m * n >= 4096) else p.device

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if use_qstate:
                        from sdnq.training import SDNQTensor

                        m_zero = torch.zeros((m, n), device=buf_device, dtype=state_dtype)
                        state["exp_avg"] = SDNQTensor.from_float(
                            m_zero,
                            weights_dtype="uint8",
                            group_size=32,
                            use_stochastic_rounding=True,
                            torch_dtype=state_dtype,
                        )
                    else:
                        state["exp_avg"] = torch.zeros((m, n), device=buf_device, dtype=state_dtype)
                        if buf_device.type == "cpu" and p.device.type == "cuda":
                            state["exp_avg"] = state["exp_avg"].pin_memory()
                    state["row_factor"] = torch.full(
                        (m,), 1.0 / m, device=p.device, dtype=state_dtype
                    )
                    state["col_factor"] = torch.full(
                        (n,), 1.0 / n, device=p.device, dtype=state_dtype
                    )
                if use_angular_ball and "r_ref" not in state:
                    state["r_ref"] = _init_r_ref(p, state_dtype)
                    p_check = p.dequantize(dtype=state_dtype) if is_sdnq else p.detach().to(dtype=state_dtype)
                    state["was_zero"] = bool(float(p_check.norm().item()) <= max(float(eps), 1e-12))
                if needs_kahan and "kahan_comp" not in state:
                    state["kahan_comp"] = torch.zeros(
                        (m, n), device=p.device, dtype=state_dtype
                    )

                state["step"] += 1
                step_lr = eff_lr_1d if p.ndim < 2 else lr
                lr_key = (p.device, state_dtype, p.ndim < 2)
                lr_t = lr_cache.get(lr_key)
                if lr_t is None:
                    lr_t = torch.tensor(step_lr, dtype=state_dtype, device=p.device)
                    lr_cache[lr_key] = lr_t

                grad_2d = grad.contiguous().view(m, n)

                m_state = state["exp_avg"]
                m_is_sdnq = _is_sdnq_tensor(m_state)
                m_offloaded = m_state.device != p.device

                # Fast fused GPU Triton path for 2D+ SDNQTensor / dense parameters (zero HBM bloat).
                if (
                    not state.get("was_zero", False)
                    and can_use_fused_mnd_2d(
                        p,
                        m_state,
                        num_sweeps=num_sweeps,
                        needs_kahan=needs_kahan,
                        m_offloaded=m_offloaded,
                        use_angular_ball=use_angular_ball,
                        grad=grad_2d,
                    )
                ):
                    bseed = base_seed_cache.get(p.device)
                    if bseed is None:
                        bseed = int(torch.randint(0, 2**31 - 1, (), device=p.device).item())
                        base_seed_cache[p.device] = bseed
                    seed_m = (bseed ^ (param_idx * 2654435761)) & 0x7FFFFFFF
                    seed_p = (bseed ^ (param_idx * 2246822519 + 17)) & 0x7FFFFFFF
                    sm89_mnd_step_2d(
                        p,
                        grad_2d,
                        m_state,
                        state["row_factor"],
                        state["col_factor"],
                        state.get("r_ref"),
                        lr_t,
                        beta,
                        prior_w,
                        sample_w,
                        eps,
                        weight_decay,
                        centered,
                        use_angular_ball,
                        angular_ball_clip,
                        cautious,
                        seed_m,
                        seed_p,
                        kahan_comp=state.get("kahan_comp") if needs_kahan else None,
                        bf16_sr=use_bf16_sr,
                    )
                    continue

                if state.get("was_zero", False):
                    state["was_zero"] = False
                if m_is_sdnq:
                    m_work = m_state.to(device=p.device).dequantize(dtype=state_dtype) if m_offloaded else m_state.dequantize(dtype=state_dtype)
                elif m_offloaded:
                    m_work = m_state.to(device=p.device, dtype=state_dtype, non_blocking=True)
                else:
                    m_work = m_state

                if is_sdnq:
                    p_work = p.dequantize(dtype=state_dtype).contiguous().view(m, n)
                    self._step_param_fn(
                        p_work,
                        grad_2d,
                        m_work,
                        state["row_factor"],
                        state["col_factor"],
                        state.get("r_ref"),
                        None,
                        lr_t,
                        beta,
                        prior_w,
                        sample_w,
                        eps,
                        weight_decay,
                        centered,
                        num_sweeps,
                        use_angular_ball,
                        angular_ball_clip,
                        cautious,
                    )
                    # Pass full FP32 p_work directly into SDNQTensor.copy_ so unbiased stochastic
                    # rounding sees small updates (e.g. 1e-5 / 1e-6) without BF16 pre-truncation.
                    p.copy_(p_work.view(p.shape))
                else:
                    p_data = p.detach()
                    p_is_contiguous = p_data.is_contiguous()
                    p_2d = p_data.view(m, n) if p_is_contiguous else p_data.contiguous().view(m, n)
                    self._step_param_fn(
                        p_2d,
                        grad_2d,
                        m_work,
                        state["row_factor"],
                        state["col_factor"],
                        state.get("r_ref"),
                        state.get("kahan_comp") if needs_kahan else None,
                        lr_t,
                        beta,
                        prior_w,
                        sample_w,
                        eps,
                        weight_decay,
                        centered,
                        num_sweeps,
                        use_angular_ball,
                        angular_ball_clip,
                        cautious,
                    )
                    if not p_is_contiguous:
                        p.copy_(p_2d.view(p.shape))

                if m_is_sdnq:
                    if m_offloaded:
                        from sdnq.training import SDNQTensor

                        m_q = SDNQTensor.from_float(
                            m_work,
                            weights_dtype="uint8",
                            group_size=32,
                            use_stochastic_rounding=True,
                            torch_dtype=state_dtype,
                        )
                        state["exp_avg"] = m_q.to(device=buf_device)
                    else:
                        m_state.copy_(m_work)
                elif m_offloaded:
                    m_state.copy_(m_work, non_blocking=True)

        return loss


KEY = "mnd"
LABEL = "MND"
DESCRIPTION = "Matrix Normal Diagonal optimizer with Kronecker-factored diagonal covariance whitening."

OPTIONS = (
    {
        "key": "beta",
        "label": "Beta",
        "type": "number",
        "default": 0.925,
        "min": 0.001,
        "max": 0.9999,
        "step": 0.001,
        "description": "Momentum EMA and shared Kronecker factor discount in (0, 1).",
    },
    {
        "key": "beta2",
        "label": "Beta 2",
        "type": "number",
        "default": 0.0,
        "min": 0.0,
        "max": 0.9999,
        "step": 0.001,
        "description": "Optional separate factor discount in (0, 1) for MND (beta_2); 0 uses the shared beta rule.",
    },
    {
        "key": "eps",
        "label": "Epsilon",
        "type": "number",
        "default": 1e-9,
        "min": 1e-16,
        "step": 1e-9,
        "description": "Numerical floor for clipped reciprocals, inverse square roots, and trace balancing.",
    },
    {
        "key": "centered",
        "label": "Centered residuals",
        "type": "checkbox",
        "default": True,
        "description": "Use centered gradient residuals (G_t - M_{t-1}) for factor updates.",
    },
    {
        "key": "num_sweeps",
        "label": "Num sweeps",
        "type": "number",
        "default": 1,
        "min": 1,
        "step": 1,
        "description": "Alternating row-then-column KL-projection sweeps per step.",
    },
    {
        "key": "angular_ball",
        "label": "Angular ball",
        "type": "checkbox",
        "default": False,
        "description": "Apply pre-ball RMS-clipped, SNR-damped angular ball updates on 2D+ tensors (weight_decay sets radial ceiling).",
    },
    {
        "key": "angular_ball_clip",
        "label": "Angular ball clip",
        "type": "number",
        "default": 1.0,
        "min": 0.0,
        "max": 100000.0,
        "step": 0.001,
        "description": "Pre-ball RMS clip threshold and SNR damping reference when angular_ball is enabled; 0 disables clipping.",
    },
    {
        "key": "cautious",
        "label": "Cautious update",
        "type": "checkbox",
        "default": False,
        "description": "Mask update entries that disagree in sign with the gradient.",
    },
    {
        "key": "1d_lr",
        "label": "1D/0D LR",
        "type": "number",
        "default": 0.0,
        "min": 0.0,
        "max": 100000.0,
        "step": 0.00001,
        "description": "Separate learning rate for 0D/1D parameters; 0 uses the main learning rate.",
    },
    {
        "key": "compile_step",
        "label": "Compile step",
        "type": "checkbox",
        "default": False,
        "description": "Wrap the optimizer step pipeline in torch.compile.",
    },
    {
        "key": "use_kahan",
        "label": "BF16/FP16 Kahan compensation",
        "type": "checkbox",
        "default": True,
        "description": "Keep FP32 Kahan residual buffers for BF16/FP16 parameters so small LRs never stall.",
    },
)


def create(parameters, config):
    options = config.get("optimizer_options") or {}
    beta2_opt = options.get("beta2", 0.0)
    beta2 = None if beta2_opt is None or float(beta2_opt) <= 0.0 else float(beta2_opt)
    clip_opt = options.get("angular_ball_clip", 1.0)
    angular_ball_clip = None if clip_opt is None or float(clip_opt) <= 0.0 else float(clip_opt)
    lr_1d_opt = options.get("1d_lr", 0.0)
    lr_1d = None if lr_1d_opt is None or float(lr_1d_opt) <= 0.0 else float(lr_1d_opt)
    return MND(
        parameters,
        lr=float(config["learning_rate"]),
        beta=float(options.get("beta", 0.925)),
        beta2=beta2,
        eps=float(options.get("eps", 1e-9)),
        weight_decay=float(config["weight_decay"]),
        centered=bool(options.get("centered", True)),
        num_sweeps=int(options.get("num_sweeps", 1)),
        angular_ball=bool(options.get("angular_ball", False)),
        angular_ball_clip=angular_ball_clip,
        cautious=bool(options.get("cautious", False)),
        lr_1d=lr_1d,
        compile_step=bool(options.get("compile_step", False)),
        use_kahan=bool(options.get("use_kahan", True)),
    )
