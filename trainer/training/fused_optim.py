"""DDP-safe fused backward-pass optimizer groups.

Partitions trainable parameters into N roughly equal-sized (by numel) groups
in module execution order, giving each group its own optimizer instance. As a
group's gradients finish accumulating during backward, they are reduced across
DDP ranks in a deterministic descending group order, validated as finite,
stepped (with synchronized RNG for SDNQ stochastic rounding), and immediately
freed via ``zero_grad(set_to_none=True)``.

Peak gradient VRAM drops from ~total_trainable_bytes to ~1/N of it without
requiring DeepSpeed, at the cost of disabling gradient accumulation (>1) and
global gradient norm clipping.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import replace
import math

import torch
import torch.distributed as dist

from .config import OptimizerConfig
from .distributed import quantized_optimizer_rng


def _balanced_partition(
    items: list[tuple[torch.nn.Parameter, int, dict]],
    num_groups: int,
) -> list[list[tuple[torch.nn.Parameter, int, dict]]]:
    """Split ordered ``(param, source_group_idx, source_group_meta)`` items into
    at most ``num_groups`` contiguous buckets balanced by element count (numel).
    """
    if not items:
        return []
    target_groups = min(num_groups, len(items))
    if target_groups <= 1:
        return [items]

    total_numel = sum(p.numel() for p, _, _ in items)
    target_per_group = math.ceil(total_numel / target_groups)

    partitions: list[list[tuple[torch.nn.Parameter, int, dict]]] = []
    current: list[tuple[torch.nn.Parameter, int, dict]] = []
    current_numel = 0
    remaining_total = total_numel

    for idx, entry in enumerate(items):
        param = entry[0]
        numel = param.numel()
        current.append(entry)
        current_numel += numel
        remaining_total -= numel
        remaining_items = len(items) - idx - 1
        remaining_buckets = target_groups - len(partitions) - 1
        if remaining_buckets > 0 and (
            current_numel >= target_per_group or remaining_items == remaining_buckets
        ):
            partitions.append(current)
            current = []
            current_numel = 0
            target_per_group = math.ceil(remaining_total / remaining_buckets)

    if current:
        partitions.append(current)
    return partitions


def _rebuild_sub_groups(
    entries: list[tuple[torch.nn.Parameter, int, dict]],
) -> list[dict]:
    """Re-bundle partitioned parameters into sub-optimizer param_group dicts,
    preserving each parameter's original lr/weight_decay/bookkeeping keys.
    """
    by_source: dict[int, tuple[dict, list[torch.nn.Parameter]]] = {}
    for param, src_idx, meta in entries:
        if src_idx not in by_source:
            by_source[src_idx] = (meta, [])
        by_source[src_idx][1].append(param)

    sub_groups: list[dict] = []
    for src_idx in sorted(by_source):
        meta, params = by_source[src_idx]
        sub_groups.append({**meta, "params": params})
    return sub_groups


def _step_sub_optimizer(opt: torch.optim.Optimizer) -> None:
    """Step only source subgroups containing at least one populated gradient.

    Optimi's foreach path does not skip empty param_groups when a bucket has
    both used and unused source subgroups, which advances the empty subgroup's
    step counter and crashes inside ``torch._foreach_*([])``.
    """
    orig_groups = opt.param_groups
    active_groups = [
        g for g in orig_groups if any(p.grad is not None for p in g["params"])
    ]
    if not active_groups:
        return
    if len(active_groups) == len(orig_groups):
        opt.step()
        return
    opt.param_groups = active_groups
    try:
        opt.step()
    finally:
        opt.param_groups = orig_groups


class FusedOptimizerGroups(torch.optim.Optimizer):
    """Wrap N per-group optimizers under one ``torch.optim.Optimizer`` surface.

    - ``self.param_groups`` references the exact live dict objects held inside
      ``self.optimizers``, so LR schedulers, ``_apply_lr_mul()``, and reporting
      see and mutate every sub-optimizer's group settings directly.
    - ``state_dict()`` / ``load_state_dict()`` serialize all sub-optimizers cleanly
      so Accelerate's device placement and checkpoint resume preserve full state.
    - During training, calling ``enable_hooks()`` attaches PyTorch
      ``register_post_accumulate_grad_hook`` handlers that coalesce and
      ``all_reduce`` each completed group's gradients in deterministic
      descending order, step the sub-optimizer under shared SDNQ RNG, and
      release gradients immediately.
    """

    def __init__(
        self,
        groups: list[dict],
        cfg: OptimizerConfig,
        param_order: list[torch.nn.Parameter] | None = None,
        *,
        _validated: bool = False,
    ):
        if cfg.fused_optimizer_groups < 1:
            raise ValueError("fused_optimizer_groups must be >= 1")
        if not _validated:
            from .optim import _validate_optimizer_precision_and_options
            _validate_optimizer_precision_and_options(groups, cfg)

        # Initialize Optimizer base state cleanly without letting base class
        # mutate or duplicate the caller's param_group dicts.
        self.defaults = {}
        self.state = defaultdict(dict)
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()
        self._patch_step_function()

        order_map: dict[torch.nn.Parameter, int] = (
            {p: i for i, p in enumerate(param_order)} if param_order is not None else {}
        )
        items: list[tuple[torch.nn.Parameter, int, dict]] = []
        seen: set[torch.nn.Parameter] = set()
        for src_idx, group in enumerate(groups):
            meta = {k: v for k, v in group.items() if k != "params"}
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                if p in seen:
                    raise ValueError("duplicate trainable parameter across param groups")
                seen.add(p)
                items.append((p, src_idx, meta))

        if not items:
            raise ValueError("FusedOptimizerGroups received an empty trainable parameter list")

        if order_map:
            fallback = len(order_map)
            items.sort(key=lambda entry: order_map.get(entry[0], fallback))

        partitions = _balanced_partition(items, cfg.fused_optimizer_groups)
        sub_cfg = replace(cfg, fused_optimizer_groups=0)

        from .optim import _build_single_optimizer

        self.optimizers: list[torch.optim.Optimizer] = [
            _build_single_optimizer(_rebuild_sub_groups(part), sub_cfg) for part in partitions
        ]
        self._group_params: list[list[torch.nn.Parameter]] = [
            [p for p, _, _ in part] for part in partitions
        ]
        self.param_groups: list[dict] = []
        self._sync_param_groups()

        # Hook state populated by enable_hooks() / begin_step().
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._hooks_enabled = False
        self._world_size = 1
        self._device: torch.device | None = None
        self._seed = 0
        self._step_index = 0
        self._grad_scale = 1.0
        self._hooked_counts = [0] * len(self.optimizers)
        self._expected_counts = [len(ps) for ps in self._group_params]
        self._ready_groups: set[int] = set()
        self._stepped_groups: set[int] = set()
        self._next_group = len(self.optimizers) - 1
        self._step_active = False

    def _sync_param_groups(self) -> None:
        self.param_groups[:] = [
            group for opt in self.optimizers for group in opt.param_groups
        ]

    @property
    def num_groups(self) -> int:
        return len(self.optimizers)

    def state_dict(self) -> dict:
        return {
            "fused_optimizer_groups": len(self.optimizers),
            "optimizers": [opt.state_dict() for opt in self.optimizers],
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if "optimizers" not in state_dict:
            raise ValueError("Invalid fused optimizer checkpoint: missing 'optimizers' key")
        saved = state_dict["optimizers"]
        if len(saved) != len(self.optimizers):
            raise ValueError(
                f"Fused optimizer group count mismatch: checkpoint has {len(saved)} groups, "
                f"config has {len(self.optimizers)}. Resume with matching optimizer.fused_optimizer_groups "
                f"or use train.resume_mode = 'weights'."
            )
        for opt, sub_sd in zip(self.optimizers, saved):
            opt.load_state_dict(sub_sd)
        self._sync_param_groups()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def enable_hooks(self, world_size: int = 1, device=None, seed: int = 0) -> None:
        """Register post_accumulate_grad_hooks after Accelerate prepares optimizer/model."""
        if self._hooks_enabled:
            raise RuntimeError("FusedOptimizerGroups hooks are already attached")
        self._world_size = int(world_size)
        self._device = torch.device(device) if device is not None else self._group_params[0][0].device
        self._seed = int(seed)

        param_to_group = {
            p: gi for gi, params in enumerate(self._group_params) for p in params
        }
        expected = self._expected_counts
        if any(getattr(p, "_post_accumulate_grad_hooks", None) for p in param_to_group):
            raise ValueError("Model already has post_accumulate_grad_hooks")

        handles: list[torch.utils.hooks.RemovableHandle] = []
        try:
            for p, gi in param_to_group.items():
                def _hook(tensor: torch.Tensor, group_idx: int = gi) -> None:
                    self._on_param_grad(group_idx)

                handles.append(p.register_post_accumulate_grad_hook(_hook))
        except BaseException:
            for h in handles:
                h.remove()
            raise
        self._hooks = handles
        self._hooks_enabled = True

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._hooks_enabled = False

    def begin_step(self, step: int, grad_scale: float = 1.0) -> None:
        """Reset per-step counters before ``loss.backward()``."""
        if not self._hooks_enabled:
            raise RuntimeError("begin_step() called before enable_hooks()")
        self._step_index = int(step)
        self._grad_scale = float(grad_scale)
        self._hooked_counts = [0] * len(self.optimizers)
        self._ready_groups.clear()
        self._stepped_groups.clear()
        self._next_group = len(self.optimizers) - 1
        self._step_active = True

    def finish_step(self) -> None:
        """Drain any remaining groups (e.g., unused parameters) after ``backward()``."""
        if not self._step_active:
            return
        try:
            while self._next_group >= 0:
                cur = self._next_group
                self._next_group -= 1
                self._ready_groups.discard(cur)
                self._step_group(cur)
            self._opt_called = True
        finally:
            self._step_active = False

    def _on_param_grad(self, group_idx: int) -> None:
        if not self._step_active:
            raise RuntimeError(
                "Backward pass ran without FusedOptimizerGroups.begin_step()"
            )
        self._hooked_counts[group_idx] += 1
        if self._hooked_counts[group_idx] < self._expected_counts[group_idx]:
            return
        self._ready_groups.add(group_idx)
        while self._next_group in self._ready_groups:
            cur = self._next_group
            self._next_group -= 1
            self._ready_groups.remove(cur)
            self._step_group(cur)

    def _step_group(self, group_idx: int) -> None:
        if group_idx in self._stepped_groups:
            return
        self._stepped_groups.add(group_idx)

        params = self._group_params[group_idx]
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return

        if self._world_size > 1 and dist.is_available() and dist.is_initialized():
            by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
            for g in grads:
                by_dtype.setdefault(g.dtype, []).append(g)
            for dtype in sorted(by_dtype, key=str):
                bucket = by_dtype[dtype]
                flat = torch.cat([g.reshape(-1) for g in bucket])
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                if self._grad_scale != 1.0:
                    flat.mul_(self._grad_scale)
                if not bool(torch.isfinite(flat).all()):
                    raise FloatingPointError(
                        f"Nonfinite gradient in fused optimizer group {group_idx} after DDP reduction. "
                        "Earlier groups may already have updated, so this partial step cannot be skipped."
                    )
                offset = 0
                for g in bucket:
                    n = g.numel()
                    g.copy_(flat[offset : offset + n].view_as(g))
                    offset += n
                del flat
            with quantized_optimizer_rng(
                self._device,
                self._seed,
                self._step_index * len(self.optimizers) + group_idx,
            ):
                _step_sub_optimizer(self.optimizers[group_idx])
        else:
            for g in grads:
                if self._grad_scale != 1.0:
                    g.mul_(self._grad_scale)
                if not bool(torch.isfinite(g).all()):
                    raise FloatingPointError(
                        f"Nonfinite gradient in fused optimizer group {group_idx}. "
                        "Earlier groups may already have updated, so this partial step cannot be skipped."
                    )
            _step_sub_optimizer(self.optimizers[group_idx])

        self.optimizers[group_idx].zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, closure=None):
        """Fallback for callers invoking step() directly when hooks are not enabled."""
        if self._hooks_enabled:
            if self._step_active:
                self.finish_step()
            return None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            _step_sub_optimizer(opt)
        return loss
