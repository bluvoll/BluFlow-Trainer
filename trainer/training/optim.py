"""Optimizer and LR schedule construction, including SDNQ state quantization/offload."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import torch

from .config import OptimizerConfig, ScheduleConfig
from .optimizer_specs import OPTIMIZERS
from .resolution_schedule import stage_warmup_steps

# SDNQ optimizers assert that a param group's keys match their schema exactly, so our bookkeeping
# key has to come off first. Stock torch optimizers tolerate it, but stripping unconditionally
# keeps the two paths from diverging.
_BOOKKEEPING_KEYS = ("component", "block_lr_mul")

_SDNQ_KINDS = {"adamw8bit", "adafactor", "came", "lion", "muon", "sinkgd"}


def _strip(groups: list[dict]) -> list[dict]:
    return [{k: v for k, v in g.items() if k not in _BOOKKEEPING_KEYS} for g in groups]


def _validate_optimizer_precision_and_options(groups: list[dict], cfg: OptimizerConfig) -> None:
    kind = cfg.kind.lower()
    spec = OPTIMIZERS.get(kind)
    if spec is not None and spec.eps is None and cfg.eps is not None:
        raise ValueError(
            f"optimizer.eps is not supported by {kind!r}; omit optimizer.eps for this optimizer"
        )

    params = [p for g in groups for p in g["params"]]
    has_dense_fp16 = any(
        p.dtype == torch.float16 and not hasattr(p, "sdnq_dequantizer") for p in params
    )
    has_bf16 = any(p.dtype == torch.bfloat16 for p in params)
    has_sdnq_tensor = any(hasattr(p, "sdnq_dequantizer") for p in params)

    if kind == "adamw":
        if has_dense_fp16:
            raise ValueError(
                "Plain torch.optim.AdamW does not support FP16 trainable parameters "
                "(eps=1e-8 rounds to 0 in FP16 and produces NaN/Inf on step 1). "
                "Use BF16/FP32 trainable parameters (e.g. adapter.dtype='float32' for FP16 LoRA) "
                "or MND with Kahan summation."
            )
        if has_sdnq_tensor:
            raise ValueError(
                "Plain torch.optim.AdamW does not support SDNQ training tensors; "
                "use an SDNQ optimizer such as 'adamw8bit' or 'adafactor'."
            )
        if has_bf16:
            warnings.warn(
                "Using stock torch.optim.AdamW with BF16 trainable parameters has no "
                "Kahan summation or stochastic rounding; small updates (e.g. low LR or "
                "block_lr multipliers) can silently round to zero. Consider 'optimi_adamw' "
                "(kahan_sum='auto') or an SDNQ optimizer (e.g. 'adamw8bit').",
                UserWarning,
                stacklevel=3,
            )
    elif kind == "riemannion":
        if has_sdnq_tensor:
            raise ValueError(
                f"{kind!r} does not support SDNQ training tensors; "
                "use quant.mode='frozen' for LoRA or an SDNQ optimizer such as 'adamw8bit'."
            )
        if cfg.fused_optimizer_groups > 0:
            raise ValueError(
                "optimizer.fused_optimizer_groups is not supported by 'riemannion' "
                "(backward-pass partitioning can split paired LoRA (lora_A, lora_B) factors "
                "across sub-optimizers); set optimizer.fused_optimizer_groups=0."
            )
    elif kind == "optimi_adan" and has_bf16 and cfg.kahan_sum is False:
        warnings.warn(
            "Using optimi_adan with BF16 trainable parameters and kahan_sum=False can "
            "silently discard small updates due to BF16 rounding. Set "
            "optimizer.kahan_sum=true or 'auto' for BF16 training.",
            UserWarning,
            stacklevel=3,
        )
    elif kind == "optimi_ranger" and has_bf16 and cfg.kahan_sum in (True, "auto", None):
        warnings.warn(
            "Using optimi_ranger with BF16 Kahan summation hits an upstream Lookahead "
            "Kahan residual bug that doubles slow-weight residual displacement. "
            "Prefer 'optimi_adamw' or FP32 trainable parameters.",
            UserWarning,
            stacklevel=3,
        )

    if (kind.startswith("optimi_") or kind in _SDNQ_KINDS) and has_dense_fp16:
        raise ValueError(
            f"Optimizer {kind!r} does not support dense FP16 trainable parameters "
            "(Optimi and SDNQ optimizers allocate FP16 moment/state buffers on dense FP16 "
            "parameters, causing gradient underflow or NaN/Inf). "
            "Use adapter.dtype = 'float32' for FP16 LoRA, or optimizer.kind = 'mnd' "
            "for FP16 full finetuning."
        )


def _build_single_optimizer(
    groups: list[dict],
    cfg: OptimizerConfig,
    *,
    model: torch.nn.Module | None = None,
) -> torch.optim.Optimizer:
    kind = cfg.kind.lower()
    clean = _strip(groups)

    if kind.startswith("optimi_"):
        import optimi
        spec = OPTIMIZERS[kind]
        kwargs = dict(lr=cfg.lr, weight_decay=cfg.weight_decay,
                      kahan_sum=None if cfg.kahan_sum == "auto" else cfg.kahan_sum,
                      gradient_release=cfg.gradient_release)
        params = [p for g in clean for p in g["params"]]
        if not cfg.gradient_release and params and all(p.is_cuda for p in params):
            # Multi-tensor foreach kernels outperform both Optimi's default per-tensor
            # loop and per-tensor Triton launches on CUDA adapters (measured on RTX 4090).
            kwargs["foreach"] = True
            kwargs["triton"] = False
        if spec.betas:
            kwargs["betas"] = tuple(cfg.betas)
        if spec.eps is not None:
            kwargs["eps"] = cfg.eps
        if kind == "optimi_sgd":
            kwargs["momentum"] = cfg.momentum
        optimizer = getattr(optimi, spec.name)(clean, **kwargs)
        if cfg.gradient_release:
            # Optimi stores live param-group dictionaries inside per-parameter state.
            # Do not serialize their parameter references; rebind after resume instead.
            optimizer.register_state_dict_post_hook(_release_state_dict)
            optimizer.register_load_state_dict_post_hook(_release_rebind_groups)
        return optimizer

    if kind == "adamw":
        if cfg.quantize_state or cfg.offload_state:
            raise ValueError(
                "quantize_state/offload_state need an sdnq optimizer; use kind='adamw8bit'"
            )
        return torch.optim.AdamW(clean, lr=cfg.lr, weight_decay=cfg.weight_decay,
                                 betas=tuple(cfg.betas), eps=cfg.eps)

    if kind == "mnd":
        from .mnd import MND
        return MND(
            clean,
            lr=cfg.lr,
            beta=float(cfg.betas[0]),
            beta2=getattr(cfg, "mnd_beta2", None),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            centered=bool(getattr(cfg, "mnd_centered", True)),
            num_sweeps=int(getattr(cfg, "mnd_num_sweeps", 1)),
            angular_ball=bool(getattr(cfg, "mnd_angular_ball", False)),
            angular_ball_clip=getattr(cfg, "mnd_angular_ball_clip", 1.0),
            cautious=bool(getattr(cfg, "mnd_cautious", False)),
            lr_1d=getattr(cfg, "mnd_lr_1d", None),
            compile_step=bool(getattr(cfg, "mnd_compile_step", False)),
            use_kahan=(bool(cfg.use_kahan) if cfg.quantize_state else True),
            quantize_state=bool(cfg.quantize_state),
            offload_state=bool(cfg.offload_state),
        )

    if kind == "riemannion":
        if cfg.quantize_state or cfg.offload_state:
            raise ValueError(
                "quantize_state/offload_state need an sdnq optimizer; use kind='adamw8bit'"
            )
        from .riemannion import Riemannion
        return Riemannion(
            clean,
            lr=cfg.lr,
            betas=tuple(cfg.betas),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            use_kahan=True,
            model=model,
        )

    if kind not in _SDNQ_KINDS:
        raise ValueError(
            f"unknown optimizer: {cfg.kind!r} "
            f"(expected 'adamw', 'mnd', 'riemannion', or one of {sorted(_SDNQ_KINDS)})"
        )

    from sdnq.optim import CAME, Adafactor, AdamW, Lion, Muon
    from .sinkgd import SinkGD

    if cfg.use_kahan:
        from .sdnq_compat import fix_kahan_weight_decay
        fix_kahan_weight_decay()

    factory = {"adamw8bit": AdamW, "adafactor": Adafactor, "came": CAME,
               "lion": Lion, "muon": Muon, "sinkgd": SinkGD}[kind]

    optimizer = factory(
        clean,
        lr=cfg.lr,
        betas=tuple(cfg.betas),
        weight_decay=cfg.weight_decay,
        use_quantized_buffers=cfg.quantize_state,
        offload_buffers=cfg.offload_state,
        # Stochastic rounding is what makes a bf16 master weight trainable at all: round-to-nearest
        # silently discards updates smaller than half an ulp, which at 1e-5 LRs is most of them.
        use_stochastic_rounding=True,
        # Kahan composes with SR rather than replacing it -- sdnq's kahan branch still routes the
        # cast through `copy_stochastic_`. SR makes the *expected* discarded update zero; Kahan
        # makes the *realised* one zero by carrying the remainder forward. Off by default because
        # it costs a buffer per parameter and SR alone is what every measurement here was taken on.
        use_kahan=cfg.use_kahan,
        **({"sinkhorn_iterations": cfg.sinkhorn_iterations} if kind == "sinkgd" else {}),
        **({"norm_mode": cfg.norm_mode} if cfg.norm_mode is not None else {}),
        **({"use_first_moment": cfg.use_first_moment} if kind == "adafactor" else {}),
    )
    # Older SDNQ releases read this stale name only when initializing a quantized
    # Kahan buffer. Supply the alias during step, after constructor validation,
    # and remove it afterward so checkpoints retain SDNQ's canonical schema.
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version('sdnq')) < Version('0.2.8'):
        optimizer.register_step_pre_hook(_sdnq_kahan_alias)
        optimizer.register_step_post_hook(_sdnq_remove_kahan_alias)
    else:
        from .sdnq_compat import migrate_optimizer_state
        optimizer.register_load_state_dict_pre_hook(migrate_optimizer_state)
    return optimizer


def build_optimizer(
    groups: list[dict],
    cfg: OptimizerConfig,
    param_order: list[torch.nn.Parameter] | None = None,
    *,
    model: torch.nn.Module | None = None,
) -> torch.optim.Optimizer:
    _validate_optimizer_precision_and_options(groups, cfg)
    if cfg.fused_optimizer_groups > 0:
        from .fused_optim import FusedOptimizerGroups
        opt = FusedOptimizerGroups(groups, cfg, param_order=param_order, _validated=True)
        if model is not None:
            for sub in opt.optimizers:
                if hasattr(sub, "bind_model"):
                    sub.bind_model(model)
        return opt
    return _build_single_optimizer(groups, cfg, model=model)


def _release_state_dict(optimizer, state_dict):
    return {**state_dict, "state": {
        key: {k: v for k, v in state.items() if k != "group"}
        for key, state in state_dict["state"].items()
    }}


def _release_rebind_groups(optimizer):
    for group in optimizer.param_groups:
        for param in group["params"]:
            optimizer.state[param]["group"] = group


def enable_gradient_release(optimizer, num_processes=1):
    """Attach Optimi hooks only to optimized parameters, after Accelerate preparation.

    Return the holder so callers can remove hooks with optimi.remove_gradient_release.
    DDP's reducer does not synchronize before these hooks update local parameters.
    """
    if num_processes != 1:
        raise ValueError("Optimi gradient release is single-GPU only: DDP synchronization "
                         "does not precede its parameter-update hooks")
    from optimi import prepare_for_gradient_release
    params = list(dict.fromkeys(p for g in optimizer.param_groups for p in g["params"]))
    holder = torch.nn.ParameterList(params)
    from .step_safety import guard_released_gradient
    if any(p.requires_grad and getattr(p, '_post_accumulate_grad_hooks', None) for p in params):
        raise ValueError("Model already has post_accumulate_grad_hooks")
    guards = [p.register_post_accumulate_grad_hook(guard_released_gradient)
              for p in params if p.requires_grad]
    try:
        # Only our guards precede the optimizer hooks. Preserve Optimi's cleanup API.
        prepare_for_gradient_release(holder, optimizer, ignore_existing_hooks=True)
    except BaseException:
        for handle in guards:
            handle.remove()
        raise
    holder._gradient_release_hooks.extend(guards)
    return holder


def _sdnq_kahan_alias(optimizer, args, kwargs):
    for group in optimizer.param_groups:
        if group.get("use_kahan") and group.get("use_quantized_buffers"):
            group["use_svd_quantization"] = group["quantized_buffers_use_svd"]


def _sdnq_remove_kahan_alias(optimizer, args, kwargs):
    for group in optimizer.param_groups:
        group.pop("use_svd_quantization", None)


def _rex_shape(progress: float, d: float) -> float:
    """REX's reflected-exponential decay, normalised to 1.0 at progress 0 and 0.0 at progress 1.

    https://arxiv.org/abs/2107.04197. `d` controls how much of the run is spent near the peak:
    d -> 0 degenerates to linear, and larger d holds the LR high for longer and then drops it
    sharply at the end. sd-scripts hardcodes d = 0.9; that is the default here, not a constant.
    """
    remaining = 1.0 - progress
    return remaining / ((1.0 - d) + d * remaining)


def _rerex_lambda(decay_steps: int, cfg: ScheduleConfig):
    """Recursive REX: a global REX curve sampled at segment boundaries, with a second REX decay
    run *within* each segment between those two endpoints.

    This is NOT a warm-restart schedule -- segment i ends exactly where segment i+1 begins, so the
    curve is continuous and monotone, same as REX. What the recursion buys is control over the
    *pacing* of the decay that a single `d` cannot express: `weight_power` skews the step budget
    toward early segments (0 = equal lengths), which stretches the high-LR region and then
    compresses the tail, and `local_d` reshapes the descent inside each segment. At the defaults
    the result tracks REX early and pulls below it after the midpoint (mean multiplier over a
    1000-step run: REX 0.83, ReREX 0.76, cosine 0.50).

    Ported from the sd-scripts fork's `lr_lambda_rerex` (numpy dropped; identical arithmetic --
    verified to 0.0 by trainer/parity/test_schedule_parity.py).
    """
    floor = cfg.min_lr_ratio
    n = cfg.num_segments

    def global_rex(step: int) -> float:
        return floor + (1.0 - floor) * _rex_shape(step / decay_steps, cfg.global_d)

    weights = [(n - i) ** cfg.weight_power for i in range(n)]
    total_w = sum(weights)
    steps = [int(decay_steps * w / total_w) for w in weights]
    # The floors lose a few steps; the reference gives the remainder to the final segment so the
    # boundaries land exactly on decay_steps.
    steps[-1] += decay_steps - sum(steps)

    bounds = [0]
    for s in steps:
        bounds.append(bounds[-1] + s)
    # Endpoints are read off the *global* curve, so the segment tops descend along REX.
    ends = [(global_rex(bounds[i]), global_rex(bounds[i + 1])) for i in range(n)]

    def lr_lambda(step: int) -> float:
        for i in range(n):
            if step < bounds[i + 1]:
                span = bounds[i + 1] - bounds[i]
                if span <= 0:                       # a segment rounded down to nothing
                    continue
                start_lr, end_lr = ends[i]
                p = (step - bounds[i]) / span
                return end_lr + (start_lr - end_lr) * _rex_shape(p, cfg.local_d)
        return floor

    return lr_lambda


def _schedule_curve(cfg: ScheduleConfig, total_steps: int, ticks_per_update: int = 1):
    ticks = max(1, int(ticks_per_update))
    warmup = max(0, cfg.warmup_steps)
    decay_steps = max(1, total_steps - warmup)
    floor = cfg.min_lr_ratio

    if cfg.kind == "rerex":
        decay = _rerex_lambda(decay_steps, cfg)
    else:
        def decay(step: int) -> float:
            progress = min(1.0, step / decay_steps)
            if cfg.kind == "constant":
                return 1.0
            if cfg.kind == "linear":
                return floor + (1 - floor) * (1 - progress)
            if cfg.kind == "cosine":
                return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
            if cfg.kind == "rex":
                return floor + (1 - floor) * _rex_shape(progress, cfg.d)
            raise ValueError(f"unknown schedule: {cfg.kind!r}")

    def lr_lambda(step: int) -> float:
        update = step // ticks
        if update < warmup:
            # (update+1)/warmup rather than update/warmup: the sd-scripts form makes the first
            # optimizer step a no-op at lr exactly 0. Using update=step//ticks keeps DDP warmup
            # identical to single-GPU when Accelerate advances the scheduler `num_processes` times.
            return (update + 1) / max(1, warmup)
        return decay(update - warmup)

    return lr_lambda


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: ScheduleConfig, total_steps: int,
                    ticks_per_update: int = 1):
    """Apply the curve to each group's own peak LR. Steps are in Accelerate scheduler ticks."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _schedule_curve(cfg, total_steps, ticks_per_update))


class StageLRScheduler(torch.optim.lr_scheduler.LambdaLR):
    """New warmup and decay at each resolution, sharing the optimizer and its group peaks."""

    def __init__(self, optimizer, cfg: ScheduleConfig, budgets: list[int], ticks_per_update: int):
        curves = []
        for updates in budgets:
            warmup = stage_warmup_steps(cfg.warmup_steps, updates)
            scaled_cfg = replace(cfg, warmup_steps=warmup)
            curves.append(_schedule_curve(scaled_cfg, updates, ticks_per_update))

        # LambdaLR saves the stage and origin with its clock. It recreates plain
        # functions from the config, so no closures are pickled in a checkpoint.
        self.stage = 0
        self.stage_start_tick = 0
        super().__init__(optimizer, lambda tick: curves[self.stage](tick - self.stage_start_tick))

    def begin_stage(self, stage: int):
        if stage == self.stage:
            return
        self.stage = stage
        # Epoch stages can end after skipped updates. Use the actual clock at
        # this boundary rather than assuming every planned update succeeded.
        self.stage_start_tick = self.last_epoch
        self._last_lr = [base * curve(self.last_epoch) for base, curve in zip(self.base_lrs, self.lr_lambdas)]
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group['lr'] = lr


def estimate_optimizer_bytes(num_trainable: int, cfg: OptimizerConfig) -> int:
    """Rough optimizer-state footprint, for the pre-flight report. Advisory, not a guarantee."""
    kind = cfg.kind.lower()
    if kind == "sinkgd":
        per_param = 0.0          # stateless; only the optional Kahan buffer below costs memory
    elif kind in ("adafactor",):
        per_param = 0.5         # factored second moment; first moment optional
    elif kind in ("lion",):
        per_param = 4.0          # one momentum buffer
    elif kind in ("came",):
        per_param = 6.0
    elif kind == "mnd":
        # fp32 exp_avg (~4B/param; ~1.125B when quantize_state=True) + optional Kahan; Kronecker factors O(m+n)
        per_param = 1.125 if cfg.quantize_state else 4.0
        if cfg.offload_state:
            return 0
    elif kind == "riemannion":
        per_param = 12.0         # fp32 canonical gauge + rank-2r momentum factors
    else:
        per_param = 8.0          # two fp32 moments

    if cfg.quantize_state and kind in _SDNQ_KINDS:
        per_param /= 4.0         # uint8 buffers + per-group scales
    if kind == "adafactor" and cfg.use_first_moment:
        # A full-size first moment in addition to factored variances. Quantized
        # buffers need scales/offsets too; unquantized uses the parameter dtype
        # (conservatively budget FP32 here, since this helper has no dtype input).
        per_param += 1.125 if cfg.quantize_state else 4.0
    if cfg.use_kahan and kind in _SDNQ_KINDS:
        # `zeros_like(param)` -- the residual buffer follows the parameter dtype (bf16 = 2 bytes),
        # not fp32, unless quantized buffers are on (`optim/optimizer.py:102-104`).
        per_param += 0.5 if cfg.quantize_state else 2.0
    if cfg.offload_state and kind in _SDNQ_KINDS:
        return 0                 # lives in host memory
    return int(num_trainable * per_param)
