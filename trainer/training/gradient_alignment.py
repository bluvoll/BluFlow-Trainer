"""DDP-safe, optimizer-agnostic gradient-alignment controllers: T³ and Nexus.

Implements:
1. **T³ (First-Order Training-Time Testing)** (Dang, ``dangxingyu.github.io/blog/t3.html``):
   Splits each step into support half ``A`` and query half ``Q``:
   - Compute synced support gradient ``g_A`` on ``A``.
   - Shift selected plastic parameters ``P`` by fixed L2 radius ``eta`` along the
     normalized support gradient: ``phi = theta - eta * (P g_A) / max(||P g_A||_2, eps)``.
   - Compute synced query gradient ``g_Q`` on ``Q`` at ``phi`` (first-order, no graph
     through the shift).
   - Restore exact bit-identical pre-shift parameters ``theta`` (zero rounding drift).
   - Assign ``p.grad = 0.5 * (g_A + g_Q)`` before any outer optimizer steps.

2. **Nexus** (Algorithm 1 of ``arXiv:2604.09258``):
   Maximizes cross-microbatch gradient alignment via ``K >= 2`` inner normalized-SGD
   steps without momentum:
   - Save exact ``theta_{t,0}`` (plus an FP32 inner trajectory copy for BF16 precision).
   - For ``m = 1 .. K``: compute synced gradient ``g_m`` on micro-batch ``m``, compute
     global L2 norm ``||P g_m||_2``, and step
     ``theta_{t,m} = theta_{t,m-1} - gamma * g_m / max(||P g_m||_2, eps)``.
   - Restore exact bit-identical ``theta_{t,0}`` (zero rounding drift).
   - Assign pseudo-gradient ``p.grad = (theta_{t,0} - theta_{t,K}) / (K * gamma)``
     before any outer optimizer steps.

Both controllers are completely optimizer-agnostic (compatible with AdamW, AdamW8bit,
MND, Riemannion, SinkGD, Optimi, etc.) and DDP-safe (all-reducing gradients when not
already reduced by DDP and synchronizing global L2 norms across ranks so every rank
applies the identical parameter shift).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
import re
from typing import Any, Callable, Iterable, Optional, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


_MLP_PATTERN = re.compile(
    r"(^|\.)(mlp|ffn|img_mlp|txt_mlp|fc1|fc2|w1|w2|w3|gate_proj|up_proj|down_proj)(\.|_|$)",
    re.IGNORECASE,
)
_ATTN_PATTERN = re.compile(
    r"(^|\.)(self_attn|cross_attn|attn|q_proj|k_proj|v_proj|o_proj|output_proj|"
    r"to_q|to_k|to_v|to_out|qkv|add_q_proj|add_k_proj|add_v_proj|to_add_out|"
    r"proj\.(?:q|k|v|o)|text_embedder\.blocks\.\d+\.proj)(\.|_|$)",
    re.IGNORECASE,
)


def _work_dtype(param: torch.Tensor) -> torch.dtype:
    return torch.float64 if param.dtype == torch.float64 else torch.float32


def _is_sdnq_tensor(tensor: Any) -> bool:
    return hasattr(tensor, "sdnq_dequantizer")


def _dequant_work(param: torch.Tensor, wdtype: torch.dtype) -> torch.Tensor:
    if _is_sdnq_tensor(param):
        return param.dequantize(dtype=wdtype)
    return param.detach().to(dtype=wdtype)


def _write_trial_param(param: nn.Parameter, shifted_work: torch.Tensor) -> None:
    """Write a trial-shifted weight into ``param`` without stochastic-rounding drift across DDP ranks."""
    if _is_sdnq_tensor(param):
        deq = param.sdnq_dequantizer
        prev_sr = getattr(deq, "use_stochastic_rounding", None)
        if prev_sr is not None:
            deq.use_stochastic_rounding = False
        try:
            param.data.copy_(shifted_work)
        finally:
            if prev_sr is not None:
                deq.use_stochastic_rounding = prev_sr
    else:
        param.data.copy_(shifted_work.to(dtype=param.dtype))


def _unwrap_model(model: nn.Module) -> nn.Module:
    while isinstance(model, DistributedDataParallel) or (
        hasattr(model, "module") and isinstance(model.module, nn.Module)
    ):
        model = model.module
    return model


def select_target_parameters(
    model: nn.Module,
    targets: str | Callable[[str, nn.Parameter], bool] = "all",
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return ``(all_trainable_params, selected_params)`` in canonical ``named_parameters`` order.

    Args:
        model: Raw or DDP-wrapped ``nn.Module``.
        targets: One of ``"all"``, ``"lora"``, ``"mlp"``, ``"attn"``, or a callable
            predicate ``(param_name, param) -> bool``.
    """
    unwrapped = _unwrap_model(model)
    trainable: list[tuple[str, nn.Parameter]] = [
        (name, p) for name, p in unwrapped.named_parameters() if p.requires_grad
    ]
    all_trainable = [p for _, p in trainable]

    if callable(targets):
        selected = [p for name, p in trainable if targets(name, p)]
        return all_trainable, selected

    target_key = str(targets).lower()
    if target_key == "all":
        selected = list(all_trainable)
    elif target_key == "lora":
        selected = [
            p
            for name, p in trainable
            if "lora_" in name.lower()
        ]
    elif target_key == "mlp":
        selected = [
            p
            for name, p in trainable
            if _MLP_PATTERN.search(name) is not None
        ]
    elif target_key == "attn":
        selected = [
            p
            for name, p in trainable
            if _ATTN_PATTERN.search(name) is not None
        ]
    else:
        raise ValueError(
            f"Unknown GradientAligner targets: {targets!r} "
            "(expected 'all', 'lora', 'mlp', 'attn', or a callable predicate)"
        )
    return all_trainable, selected


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _collective_device(params: Sequence[nn.Parameter]) -> torch.device:
    if _is_distributed() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    for p in params:
        if p.device.type == "cuda":
            return p.device
    return torch.device("cpu")


class GradientAligner:
    """DDP-safe, optimizer-agnostic controller for T³ and Nexus gradient alignment.

    Supports both:
    - **Step-by-step hooks** for integration into custom training loops with AMP /
      Accelerate / gradient accumulation:
        - T³: ``begin_t3_query(model)`` after support backward, ``finish_t3(model)``
          after query backward.
        - Nexus: ``begin_nexus(model)``, ``nexus_inner_step(model)`` after each of
          the ``K`` inner backwards, then ``finish_nexus(model)``.
    - **High-level single call**: ``compute_aligned_grads(model, backward_fns)`` with
      automatic exception-safe parameter restoration via ``abort(model)``.

    Args:
        mode: ``"t3"`` or ``"nexus"`` (default: ``"t3"``).
        eta: Trial shift L2 radius ``eta`` for T³ or inner step size ``gamma`` for
            Nexus (default: ``0.3``).
        inner_steps: Number of inner micro-steps ``K`` for Nexus (default: ``2``;
            must be ``>= 2`` for Nexus).
        targets: Parameter subset to shift: ``"all"``, ``"lora"``, ``"mlp"``,
            ``"attn"``, or a predicate ``(name, param) -> bool`` (default: ``"all"``).
        model: Optional default ``nn.Module`` bound to this controller.
        eps: Numerical floor for gradient norm normalization (default: ``1e-12``).
        sync_grads: Whether to all-reduce (average) gradients across DDP ranks before
            shifting/merging. ``"auto"`` (default) skips redundant reduction when
            ``model`` is a ``DistributedDataParallel`` with active backward sync and
            reduces automatically otherwise (e.g. under ``no_sync()`` or manual DDP).
        distributed_mode: ``"ddp"`` (default, replicated weights: averages local
            squared norms across ranks so all ranks share the exact bit-identical
            global norm without ``sqrt(world_size)`` inflation) or ``"sharded"``
            (disjoint parameter shards: sums squared norms across ranks).
    """

    def __init__(
        self,
        mode: str = "t3",
        eta: float = 0.3,
        inner_steps: int = 2,
        targets: str | Callable[[str, nn.Parameter], bool] = "all",
        *,
        model: Optional[nn.Module] = None,
        eps: float = 1e-12,
        sync_grads: bool | str = "auto",
        distributed_mode: str = "ddp",
    ) -> None:
        if isinstance(mode, nn.Module):
            # Support convenience call GradientAligner(model, mode=...) if passed positionally.
            if model is not None:
                raise ValueError("model was passed both positionally and as a keyword argument")
            model = mode
            mode = "t3"

        mode_norm = str(mode).lower()
        if mode_norm not in ("t3", "nexus"):
            raise ValueError(f"Unknown GradientAligner mode: {mode!r}; expected 't3' or 'nexus'")
        if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta < 0.0:
            raise ValueError(f"eta must be a finite nonnegative number, got {eta!r}")
        if type(inner_steps) is not int or inner_steps < 1:
            raise ValueError(f"inner_steps must be a positive integer, got {inner_steps!r}")
        if mode_norm == "nexus" and inner_steps < 2:
            raise ValueError(f"Nexus requires inner_steps >= 2, got {inner_steps}")
        if not callable(targets) and str(targets).lower() not in ("all", "lora", "mlp", "attn"):
            raise ValueError(
                f"Unknown GradientAligner targets: {targets!r}; "
                "expected 'all', 'lora', 'mlp', 'attn', or a callable"
            )
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and positive, got {eps!r}")
        if sync_grads not in ("auto", True, False):
            raise ValueError(f"sync_grads must be 'auto', True, or False, got {sync_grads!r}")
        if distributed_mode not in ("ddp", "sharded"):
            raise ValueError(
                f"distributed_mode must be 'ddp' or 'sharded', got {distributed_mode!r}"
            )

        self.mode = mode_norm
        self.eta = float(eta)
        self.inner_steps = int(inner_steps)
        self.targets = targets
        self.model = model
        self.eps = float(eps)
        self.sync_grads = sync_grads
        self.distributed_mode = distributed_mode

        # Active step state (populated between begin_* and finish_*; always cleared on finish/abort).
        self._active_phase: Optional[str] = None
        self._active_model: Optional[nn.Module] = None
        self._all_trainable: list[nn.Parameter] = []
        self._selected: list[nn.Parameter] = []
        self._non_selected: list[nn.Parameter] = []
        self._orig_params: dict[nn.Parameter, torch.Tensor] = {}
        self._orig_sdnq_raw: dict[nn.Parameter, tuple[torch.Tensor, torch.Tensor]] = {}
        # T³ buffers
        self._support_grads: dict[nn.Parameter, torch.Tensor] = {}
        self._support_norm: float = 0.0
        # Nexus buffers
        self._nexus_u_sum: dict[nn.Parameter, torch.Tensor] = {}
        self._non_selected_grad_sum: dict[nn.Parameter, torch.Tensor] = {}
        self._inner_step_count: int = 0
        # Non-finite gradient diagnostics (preserved across finish_* until next begin_*/abort/_clear_state).
        self.had_nonfinite: bool = False
        self.last_nonfinite_names: list[str] = []
        # Backward-overlapped async DDP gradient sync state
        self._grads_already_synced: bool = False
        self._overlap_active: bool = False
        self._overlap_model_id: int | None = None
        self._overlap_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._overlap_buckets: list[list[nn.Parameter]] = []
        self._overlap_expected: list[int] = []
        self._overlap_counts: list[int] = []
        self._overlap_ready: set[int] = set()
        self._overlap_next: int = 0
        self._overlap_inflight: deque[tuple[Any, list[torch.Tensor], torch.Tensor, float]] = deque()
        self._overlap_calibrating: bool = False
        self._overlap_order: list[int] = []
        self._overlap_params: list[nn.Parameter] = []

    def _resolve_model(self, model: Optional[nn.Module]) -> nn.Module:
        m = model if model is not None else self.model
        if m is None:
            raise ValueError("A model must be passed either to GradientAligner(..., model=...) or to this method")
        return m

    def _should_sync_grads(self, model: nn.Module) -> bool:
        if not _is_distributed():
            return False
        if self.sync_grads is True:
            return True
        if self.sync_grads is False:
            return False
        # "auto": skip redundant all-reduce when DDP's backward reducer already synced.
        if isinstance(model, DistributedDataParallel) and bool(
            getattr(model, "require_backward_grad_sync", False)
        ):
            return False
        return True

    def detach_overlap_hooks(self) -> None:
        """Remove any persistent post-accumulate grad hooks used for overlapped DDP sync."""
        for h in self._overlap_hooks:
            h.remove()
        self._overlap_hooks.clear()
        self._overlap_buckets = []
        self._overlap_expected = []
        self._overlap_counts = []
        self._overlap_ready.clear()
        self._overlap_next = 0
        self._overlap_inflight.clear()
        self._overlap_calibrating = False
        self._overlap_order = []
        self._overlap_params = []
        self._overlap_model_id = None
        self._overlap_active = False

    def _build_overlap_buckets(self, ordered_params: list[nn.Parameter]) -> None:
        # Partition parameters in exact backward completion order into ~64 MB (32M BF16 elements)
        # deterministic buckets so NCCL all_reduce overlaps cleanly with backward compute.
        max_elems = 32 * 1024 * 1024
        buckets: list[list[nn.Parameter]] = []
        cur: list[nn.Parameter] = []
        cur_elems = 0
        cur_key: tuple[torch.device, torch.dtype] | None = None
        for p in ordered_params:
            key = (p.device, p.dtype)
            n = p.numel()
            if cur and (key != cur_key or cur_elems + n > max_elems):
                buckets.append(cur)
                cur = []
                cur_elems = 0
            cur.append(p)
            cur_elems += n
            cur_key = key
        if cur:
            buckets.append(cur)

        for h in self._overlap_hooks:
            h.remove()
        handles: list[torch.utils.hooks.RemovableHandle] = []
        try:
            for bi, params in enumerate(buckets):
                for p in params:
                    def _hook(_tensor: torch.Tensor, bucket_idx: int = bi) -> None:
                        if not self._overlap_active:
                            return
                        self._on_overlap_param_grad(bucket_idx)

                    handles.append(p.register_post_accumulate_grad_hook(_hook))
        except BaseException:
            for h in handles:
                h.remove()
            raise
        self._overlap_hooks = handles
        self._overlap_buckets = buckets
        self._overlap_expected = [len(b) for b in buckets]

    def _ensure_overlap_hooks(self, model: nn.Module) -> None:
        unwrapped = _unwrap_model(model)
        mid = id(unwrapped)
        if self._overlap_model_id == mid and self._overlap_hooks:
            return
        self.detach_overlap_hooks()
        all_trainable, _ = select_target_parameters(unwrapped, self.targets)
        self._overlap_params = all_trainable
        self._overlap_order = []
        self._overlap_calibrating = True
        handles: list[torch.utils.hooks.RemovableHandle] = []
        try:
            for pi, p in enumerate(all_trainable):
                def _calib_hook(_tensor: torch.Tensor, param_idx: int = pi) -> None:
                    if self._overlap_active and self._overlap_calibrating:
                        self._overlap_order.append(param_idx)

                handles.append(p.register_post_accumulate_grad_hook(_calib_hook))
        except BaseException:
            for h in handles:
                h.remove()
            raise
        self._overlap_hooks = handles
        self._overlap_model_id = mid

    def _finalize_overlap_calibration(self) -> None:
        # Broadcast rank 0's measured backward completion order so every rank builds identical buckets.
        n = len(self._overlap_params)
        seen: set[int] = set()
        order: list[int] = []
        for idx in self._overlap_order:
            if idx not in seen:
                seen.add(idx)
                order.append(idx)
        for idx in range(n - 1, -1, -1):
            if idx not in seen:
                order.append(idx)
        payload = [order if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        ordered_params = [self._overlap_params[i] for i in payload[0]]
        self._overlap_calibrating = False
        self._overlap_order = []
        self._build_overlap_buckets(ordered_params)

    def _drain_one_inflight(self) -> None:
        work, grads, flat, inv_ws = self._overlap_inflight.popleft()
        if work is not None:
            work.wait()
        flat.mul_(inv_ws)
        if len(grads) == 1:
            g = grads[0]
            if flat.data_ptr() != g.data_ptr():
                g.copy_(flat.to(device=g.device, dtype=g.dtype))
            return
        offset = 0
        slices = []
        for g in grads:
            n = g.numel()
            slices.append(flat[offset : offset + n].view_as(g))
            offset += n
        torch._foreach_copy_(grads, slices)

    def _launch_overlap_bucket(self, bucket_idx: int) -> None:
        params = self._overlap_buckets[bucket_idx]
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return
        # Bound peak transient staging memory to <= 4 in-flight buckets (~256 MB).
        while len(self._overlap_inflight) >= 4:
            self._drain_one_inflight()
        inv_ws = 1.0 / float(dist.get_world_size())
        backend = dist.get_backend()
        if len(grads) == 1:
            g = grads[0]
            comm_buf = g if (backend != "nccl" or g.device.type == "cuda") else g.to(torch.cuda.current_device())
            work = dist.all_reduce(comm_buf, op=dist.ReduceOp.SUM, async_op=True)
            self._overlap_inflight.append((work, grads, comm_buf, inv_ws))
            return
        flat = torch.cat([g.reshape(-1) for g in grads])
        comm_buf = flat if (backend != "nccl" or flat.device.type == "cuda") else flat.to(torch.cuda.current_device())
        work = dist.all_reduce(comm_buf, op=dist.ReduceOp.SUM, async_op=True)
        self._overlap_inflight.append((work, grads, comm_buf, inv_ws))

    def _on_overlap_param_grad(self, bucket_idx: int) -> None:
        self._overlap_counts[bucket_idx] += 1
        if self._overlap_counts[bucket_idx] < self._overlap_expected[bucket_idx]:
            return
        self._overlap_ready.add(bucket_idx)
        while self._overlap_next in self._overlap_ready:
            cur = self._overlap_next
            self._overlap_next += 1
            self._overlap_ready.remove(cur)
            self._launch_overlap_bucket(cur)

    @contextmanager
    def overlap_backward_sync(self, model: Optional[nn.Module] = None):
        """Overlap async DDP gradient all-reduce with ``loss.backward()`` in bounded 64 MB buckets."""
        m = self._resolve_model(model)
        if not self._should_sync_grads(m):
            yield
            return
        self._ensure_overlap_hooks(m)
        if not self._overlap_calibrating:
            self._overlap_counts = [0] * len(self._overlap_buckets)
            self._overlap_ready.clear()
            self._overlap_next = 0
            self._overlap_inflight.clear()
        self._grads_already_synced = False
        self._overlap_active = True
        exc_raised = False
        try:
            yield
        except BaseException:
            exc_raised = True
            raise
        finally:
            self._overlap_active = False
            try:
                if not exc_raised:
                    with torch.no_grad():
                        if self._overlap_calibrating:
                            self._finalize_overlap_calibration()
                            self._sync_grads_ddp(self._overlap_params)
                        else:
                            n_buckets = len(self._overlap_buckets)
                            while self._overlap_next < n_buckets:
                                cur = self._overlap_next
                                self._overlap_next += 1
                                self._overlap_ready.discard(cur)
                                self._launch_overlap_bucket(cur)
                            while self._overlap_inflight:
                                self._drain_one_inflight()
                        self._grads_already_synced = True
                else:
                    while self._overlap_inflight:
                        work, _, _, _ = self._overlap_inflight.popleft()
                        if work is not None:
                            work.wait()
            finally:
                self._overlap_ready.clear()
                self._overlap_inflight.clear()

    def _consume_synced_flag(self) -> bool:
        synced = self._grads_already_synced
        self._grads_already_synced = False
        return synced

    @torch.no_grad()
    def _sync_grads_ddp(self, params: Sequence[nn.Parameter]) -> None:
        if not _is_distributed():
            return
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return
        ws = float(dist.get_world_size())
        backend = dist.get_backend()
        by_bucket: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
        for g in grads:
            by_bucket.setdefault((g.device, g.dtype), []).append(g)
        # Chunk into ~64M-element (~128MB BF16) buckets to avoid a 4GB+ torch.cat VRAM spike on 2B full-FT.
        max_elems = 64 * 1024 * 1024
        for (dev, dtype) in sorted(by_bucket, key=lambda k: (str(k[0]), str(k[1]))):
            bucket = by_bucket[(dev, dtype)]
            chunk: list[torch.Tensor] = []
            chunk_elems = 0

            def _flush(items: list[torch.Tensor]) -> None:
                if not items:
                    return
                if len(items) == 1:
                    g = items[0]
                    comm_buf = g if (backend != "nccl" or g.device.type == "cuda") else g.to(torch.cuda.current_device())
                    dist.all_reduce(comm_buf, op=dist.ReduceOp.SUM)
                    comm_buf.div_(ws)
                    if comm_buf.data_ptr() != g.data_ptr():
                        g.copy_(comm_buf.to(device=dev, dtype=dtype))
                    return
                flat = torch.cat([g.reshape(-1) for g in items])
                comm_buf = flat
                if backend == "nccl" and comm_buf.device.type != "cuda":
                    comm_buf = comm_buf.to(torch.cuda.current_device())
                dist.all_reduce(comm_buf, op=dist.ReduceOp.SUM)
                comm_buf.div_(ws)
                if comm_buf.data_ptr() != flat.data_ptr():
                    flat.copy_(comm_buf.to(device=dev, dtype=dtype))
                offset = 0
                slices = []
                for g in items:
                    n = g.numel()
                    slices.append(flat[offset : offset + n].view_as(g))
                    offset += n
                torch._foreach_copy_(items, slices)

            for g in bucket:
                n = g.numel()
                if chunk and chunk_elems + n > max_elems:
                    _flush(chunk)
                    chunk = []
                    chunk_elems = 0
                chunk.append(g)
                chunk_elems += n
            _flush(chunk)

    @torch.no_grad()
    def global_grad_norm(self, params: Sequence[nn.Parameter]) -> float:
        """Compute global L2 norm across ``params`` in FP64 with DDP synchronization (zero per-tensor syncs)."""
        by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
        for p in params:
            if p.grad is not None and p.grad.numel() > 0:
                g = p.grad.detach()
                by_dev_dtype.setdefault((g.device, g.dtype), []).append(g)

        sq_sum = 0.0
        for (dev, dtype), grads in by_dev_dtype.items():
            if dtype == torch.float64:
                norms = torch._foreach_norm(grads, 2.0)
                sq_sum += float(torch.stack(norms).square().sum().item())
            else:
                norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
                sq_sum += float(torch.stack(norms).to(dtype=torch.float64).square().sum().item())

        if _is_distributed():
            comm_dev = _collective_device(params)
            sq_t = torch.tensor(sq_sum, device=comm_dev, dtype=torch.float64)
            dist.all_reduce(sq_t, op=dist.ReduceOp.SUM)
            if self.distributed_mode == "ddp":
                sq_t.div_(float(dist.get_world_size()))
            sq_sum = float(sq_t.item())

        if not math.isfinite(sq_sum):
            return sq_sum
        return math.sqrt(max(0.0, sq_sum))

    @torch.no_grad()
    def _restore_original_params(self) -> None:
        if self._orig_sdnq_raw:
            w_dsts, w_srcs, s_dsts, s_srcs = [], [], [], []
            for p, (orig_w, orig_s) in self._orig_sdnq_raw.items():
                w_dsts.append(p.weight)
                w_srcs.append(orig_w)
                s_dsts.append(p.scale)
                s_srcs.append(orig_s)
            torch._foreach_copy_(w_dsts, w_srcs)
            torch._foreach_copy_(s_dsts, s_srcs)
        if self._orig_params:
            by_dt: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            for p, snap in self._orig_params.items():
                if _is_sdnq_tensor(p):
                    p.data.copy_(snap)
                else:
                    dsts, srcs = by_dt.setdefault((p.device, p.dtype), ([], []))
                    dsts.append(p.data)
                    srcs.append(snap)
            for dsts, srcs in by_dt.values():
                torch._foreach_copy_(dsts, srcs)

    def _record_nonfinite(self, model: Optional[nn.Module]) -> list[str]:
        from .step_safety import nonfinite_names

        bad = (
            nonfinite_names(_unwrap_model(model).named_parameters())
            if model is not None
            else []
        )
        if not self.had_nonfinite:
            self.had_nonfinite = True
            self.last_nonfinite_names = bad
        elif not self.last_nonfinite_names and bad:
            self.last_nonfinite_names = bad
        return bad

    def _clear_state(self, *, reset_nonfinite: bool = True) -> None:
        self._active_phase = None
        self._active_model = None
        self._all_trainable = []
        self._selected = []
        self._non_selected = []
        self._orig_params.clear()
        self._orig_sdnq_raw.clear()
        self._support_grads.clear()
        self._support_norm = 0.0
        self._nexus_u_sum.clear()
        self._non_selected_grad_sum.clear()
        self._inner_step_count = 0
        self._grads_already_synced = False
        if reset_nonfinite:
            self.had_nonfinite = False
            self.last_nonfinite_names = []

    @torch.no_grad()
    def abort(self, model: Optional[nn.Module] = None) -> None:
        """Restore exact pre-shift weights and discard temporary buffers after an error."""
        try:
            self._restore_original_params()
        finally:
            self._clear_state(reset_nonfinite=True)

    # ------------------------------------------------------------------
    # T³ (First-Order Training-Time Testing)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def begin_t3_query(self, model: Optional[nn.Module] = None) -> dict[str, Any]:
        """Call after running ``backward()`` on support half ``A``.

        Syncs support gradients across DDP (if needed), snapshots exact pre-shift
        weights for selected parameters ``P``, applies the normalized trial shift
        ``p -= eta * g_A / ||P g_A||_2`` to ``P``, and clears ``p.grad`` for the
        upcoming query backward on ``Q``.
        """
        if self._active_phase is not None:
            raise RuntimeError(
                f"GradientAligner already has an active {self._active_phase!r} phase; "
                "call finish_* or abort() first."
            )
        m = self._resolve_model(model)
        all_trainable, selected = select_target_parameters(m, self.targets)
        if not selected:
            raise ValueError(
                f"GradientAligner targets={self.targets!r} matched zero trainable parameters"
            )
        selected_ids = {id(p) for p in selected}
        non_selected = [p for p in all_trainable if id(p) not in selected_ids]

        self.had_nonfinite = False
        self.last_nonfinite_names = []

        if not self._consume_synced_flag() and self._should_sync_grads(m):
            self._sync_grads_ddp(all_trainable)

        g_norm = self.global_grad_norm(selected)
        is_finite = math.isfinite(g_norm)
        if not is_finite:
            self._record_nonfinite(m)

        orig_params: dict[nn.Parameter, torch.Tensor] = {}
        support_grads: dict[nn.Parameter, torch.Tensor] = {}
        if is_finite:
            for p in all_trainable:
                if p.grad is not None:
                    support_grads[p] = p.grad.detach().to(dtype=_work_dtype(p)).clone()

        for p in selected:
            orig_params[p] = p.detach().clone()

        shifted = False
        if is_finite and g_norm > self.eps and self.eta > 0.0:
            scale = self.eta / g_norm
            for p in selected:
                ga = support_grads.get(p)
                if ga is not None:
                    wdtype = _work_dtype(p)
                    p_shifted = _dequant_work(p, wdtype) - scale * ga
                    _write_trial_param(p, p_shifted)
            shifted = True

        # Clear grads so query backward accumulates pure g_Q.
        for p in all_trainable:
            p.grad = None

        self._active_phase = "t3"
        self._active_model = m
        self._all_trainable = all_trainable
        self._selected = selected
        self._non_selected = non_selected
        self._orig_params = orig_params
        self._support_grads = support_grads
        self._support_norm = g_norm

        return {
            "mode": "t3",
            "grad_norm_support": g_norm,
            "shifted": shifted,
            "shifted_params": len(selected),
            "had_nonfinite": self.had_nonfinite,
        }

    # Convenient alias
    t3_shift_after_support = begin_t3_query

    @torch.no_grad()
    def finish_t3(self, model: Optional[nn.Module] = None) -> dict[str, Any]:
        """Call after running ``backward()`` on query half ``Q`` at the trial weights.

        Restores exact bit-identical pre-shift weights, syncs ``g_Q`` across DDP
        (if needed), sets ``p.grad = 0.5 * (g_A + g_Q)``, and frees snapshots.
        """
        if self._active_phase != "t3":
            raise RuntimeError("finish_t3() called without an active begin_t3_query() phase")
        m = self._resolve_model(model)
        try:
            self._restore_original_params()

            if not self._consume_synced_flag() and self._should_sync_grads(m):
                self._sync_grads_ddp(self._all_trainable)

            q_norm = self.global_grad_norm(self._selected)
            if not math.isfinite(q_norm):
                self._record_nonfinite(m)

            if self.had_nonfinite:
                for p in self._all_trainable:
                    p.grad = None
                info = {
                    "mode": "t3",
                    "grad_norm_support": self._support_norm,
                    "grad_norm_query": q_norm,
                    "grad_dot": 0.0,
                    "grad_cosine": 0.0,
                    "had_nonfinite": True,
                }
            else:
                # Diagnostic inner product / cosine similarity between g_A and g_Q over selected P.
                dot = 0.0
                for p in self._selected:
                    ga = self._support_grads.get(p)
                    if ga is not None and p.grad is not None:
                        dot += float(
                            torch.sum(
                                ga.to(dtype=torch.float64) * p.grad.detach().to(dtype=torch.float64)
                            ).item()
                        )
                if _is_distributed():
                    comm_dev = _collective_device(self._selected)
                    dot_t = torch.tensor(dot, device=comm_dev, dtype=torch.float64)
                    dist.all_reduce(dot_t, op=dist.ReduceOp.SUM)
                    if self.distributed_mode == "ddp":
                        dot_t.div_(float(dist.get_world_size()))
                    dot = float(dot_t.item())

                denom = self._support_norm * q_norm
                cosine = (dot / denom) if denom > self.eps else 0.0

                for p in self._all_trainable:
                    wdtype = _work_dtype(p)
                    ga = self._support_grads.get(p)
                    gq = p.grad.detach().to(dtype=wdtype) if p.grad is not None else None
                    if ga is not None and gq is not None:
                        merged = 0.5 * (ga + gq)
                    elif ga is not None:
                        merged = 0.5 * ga
                    elif gq is not None:
                        merged = 0.5 * gq
                    else:
                        continue
                    p.grad = merged.to(device=p.device, dtype=p.dtype)

                info = {
                    "mode": "t3",
                    "grad_norm_support": self._support_norm,
                    "grad_norm_query": q_norm,
                    "grad_dot": dot,
                    "grad_cosine": cosine,
                    "had_nonfinite": False,
                }
        finally:
            self._restore_original_params()
            self._clear_state(reset_nonfinite=False)
        return info

    # Convenient alias
    t3_restore_and_merge = finish_t3

    # ------------------------------------------------------------------
    # Nexus (arXiv:2604.09258 Algorithm 1)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def begin_nexus(self, model: Optional[nn.Module] = None) -> dict[str, Any]:
        """Start a Nexus outer step: snapshot exact ``theta_{t,0}`` (zero redundant FP32 copy)."""
        if self._active_phase is not None:
            raise RuntimeError(
                f"GradientAligner already has an active {self._active_phase!r} phase; "
                "call finish_* or abort() first."
            )
        m = self._resolve_model(model)
        all_trainable, selected = select_target_parameters(m, self.targets)
        if not selected:
            raise ValueError(
                f"GradientAligner targets={self.targets!r} matched zero trainable parameters"
            )
        selected_ids = {id(p) for p in selected}
        non_selected = [p for p in all_trainable if id(p) not in selected_ids]

        from .mnd_kernels import is_plain_int8_rowwise_sdnq, mnd_kernels_enabled

        orig_params: dict[nn.Parameter, torch.Tensor] = {}
        orig_sdnq_raw: dict[nn.Parameter, tuple[torch.Tensor, torch.Tensor]] = {}
        for p in selected:
            if mnd_kernels_enabled(p.device) and is_plain_int8_rowwise_sdnq(p):
                orig_sdnq_raw[p] = (p.weight.detach().clone(), p.scale.detach().clone())
            else:
                orig_params[p] = p.detach().clone()

        self.had_nonfinite = False
        self.last_nonfinite_names = []

        self._active_phase = "nexus"
        self._active_model = m
        self._all_trainable = all_trainable
        self._selected = selected
        self._non_selected = non_selected
        self._orig_params = orig_params
        self._orig_sdnq_raw = orig_sdnq_raw
        self._nexus_u_sum = {}
        self._non_selected_grad_sum = {}
        self._inner_step_count = 0

        return {
            "mode": "nexus",
            "selected_params": len(selected),
        }

    @torch.no_grad()
    def nexus_inner_step(self, model: Optional[nn.Module] = None) -> dict[str, Any]:
        """Execute one Nexus inner normalized-SGD micro-step after micro-batch ``backward()``.

        Accumulates ``u_sum += g_m / max(||P g_m||_2, eps)`` and shifts ``p`` to
        ``theta_{t,0} - gamma * u_sum`` for the next inner micro-batch (skipping the
        unneeded final shift on micro-step ``K`` before ``finish_nexus`` restores ``theta_{t,0}``).
        """
        if self._active_phase != "nexus":
            raise RuntimeError("nexus_inner_step() called without an active begin_nexus() phase")
        m = self._resolve_model(model)

        if not self._consume_synced_flag() and self._should_sync_grads(m):
            self._sync_grads_ddp(self._all_trainable)

        from .mnd_kernels import (
            mnd_kernels_enabled,
            sm89_nexus_shift_dense,
            sm89_nexus_shift_sdnq,
        )

        g_norm = self.global_grad_norm(self._selected)
        is_finite = math.isfinite(g_norm)
        if not is_finite:
            self._record_nonfinite(m)
        need_shift = (self._inner_step_count + 1) < self.inner_steps
        if is_finite and not self.had_nonfinite and g_norm > self.eps and self.eta > 0.0:
            inv_norm = 1.0 / g_norm
            gamma = self.eta
            inv_norm_cache: dict[torch.device, torch.Tensor] = {}
            for p in self._selected:
                if p.grad is None:
                    continue
                is_sdnq = _is_sdnq_tensor(p)
                wdtype = _work_dtype(p)
                acc_dtype = (
                    p.dtype
                    if (
                        (is_sdnq and p.dtype != torch.float16)
                        or (p.dtype == torch.bfloat16 and p.numel() >= 65536)
                    )
                    else wdtype
                )
                first_step = p not in self._nexus_u_sum

                if p in self._orig_sdnq_raw:
                    inv_t = inv_norm_cache.get(p.device)
                    if inv_t is None:
                        inv_t = torch.tensor(inv_norm, device=p.device, dtype=torch.float32)
                        inv_norm_cache[p.device] = inv_t
                    if first_step:
                        self._nexus_u_sum[p] = torch.empty(p.shape, device=p.device, dtype=acc_dtype)
                    orig_w, orig_s = self._orig_sdnq_raw[p]
                    sm89_nexus_shift_sdnq(
                        p,
                        orig_w,
                        orig_s,
                        p.grad,
                        self._nexus_u_sum[p],
                        inv_t,
                        gamma,
                        first_step=first_step,
                        need_shift=need_shift,
                    )
                    continue

                if (
                    not is_sdnq
                    and mnd_kernels_enabled(p.device)
                    and p.dtype in (torch.bfloat16, torch.float32)
                    and p.is_contiguous()
                    and p.numel() >= 4096
                ):
                    inv_t = inv_norm_cache.get(p.device)
                    if inv_t is None:
                        inv_t = torch.tensor(inv_norm, device=p.device, dtype=torch.float32)
                        inv_norm_cache[p.device] = inv_t
                    if first_step:
                        self._nexus_u_sum[p] = torch.empty(p.shape, device=p.device, dtype=acc_dtype)
                    sm89_nexus_shift_dense(
                        p,
                        self._orig_params[p],
                        p.grad,
                        self._nexus_u_sum[p],
                        inv_t,
                        gamma,
                        first_step=first_step,
                        need_shift=need_shift,
                    )
                    continue

                u_m = p.grad.detach().to(dtype=wdtype) * inv_norm
                if first_step:
                    self._nexus_u_sum[p] = u_m.to(dtype=acc_dtype)
                else:
                    if acc_dtype == wdtype:
                        self._nexus_u_sum[p].add_(u_m)
                    else:
                        self._nexus_u_sum[p] = (self._nexus_u_sum[p].to(dtype=wdtype) + u_m).to(dtype=acc_dtype)
                if need_shift:
                    u_total = self._nexus_u_sum[p].to(dtype=wdtype)
                    p_shifted = _dequant_work(self._orig_params[p], wdtype) - gamma * u_total
                    _write_trial_param(p, p_shifted)

        if is_finite and not self.had_nonfinite:
            for p in self._non_selected:
                if p.grad is not None:
                    g_work = p.grad.detach().to(dtype=_work_dtype(p))
                    if p not in self._non_selected_grad_sum:
                        self._non_selected_grad_sum[p] = g_work.clone()
                    else:
                        self._non_selected_grad_sum[p].add_(g_work)

        for p in self._all_trainable:
            p.grad = None

        self._inner_step_count += 1
        return {
            "mode": "nexus",
            "inner_step": self._inner_step_count,
            "grad_norm": g_norm,
            "had_nonfinite": self.had_nonfinite,
        }

    @torch.no_grad()
    def finish_nexus(self, model: Optional[nn.Module] = None) -> dict[str, Any]:
        """Finish a Nexus outer step: restore exact ``theta_{t,0}`` and set pseudo-gradients
        ``p.grad = (theta_{t,0} - theta_{t,K}) / (K * gamma) = (1 / K) * sum(u_m)``.
        """
        if self._active_phase != "nexus":
            raise RuntimeError("finish_nexus() called without an active begin_nexus() phase")
        m = model if model is not None else (
            self._active_model if self._active_model is not None else self.model
        )
        try:
            self._restore_original_params()
            k_steps = self._inner_step_count
            if self.had_nonfinite:
                for p in self._all_trainable:
                    p.grad = None
                info = {
                    "mode": "nexus",
                    "inner_steps": k_steps,
                    "pseudo_grad_norm": float("nan"),
                    "had_nonfinite": True,
                }
            else:
                gamma = self.eta
                inv_k = (1.0 / float(k_steps)) if k_steps > 0 else 0.0

                inplace_by_dt: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
                for p in self._selected:
                    u_sum = self._nexus_u_sum.pop(p, None)
                    if k_steps > 0 and gamma > 0.0 and u_sum is not None:
                        if u_sum.dtype == p.dtype and u_sum.device == p.device:
                            inplace_by_dt.setdefault((p.device, p.dtype), []).append(u_sum)
                            p.grad = u_sum
                        else:
                            pseudo = u_sum.to(dtype=_work_dtype(p)) * inv_k
                            p.grad = pseudo.to(device=p.device, dtype=p.dtype)
                    else:
                        p.grad = torch.zeros(p.shape, device=p.device, dtype=p.dtype)
                for tensors in inplace_by_dt.values():
                    torch._foreach_mul_(tensors, inv_k)

                for p in self._non_selected:
                    g_sum = self._non_selected_grad_sum.get(p)
                    if g_sum is not None and k_steps > 0:
                        p.grad = (g_sum / float(k_steps)).to(device=p.device, dtype=p.dtype)

                pseudo_norm = self.global_grad_norm(self._selected)
                if not math.isfinite(pseudo_norm):
                    self._record_nonfinite(m)
                    for p in self._all_trainable:
                        p.grad = None
                info = {
                    "mode": "nexus",
                    "inner_steps": k_steps,
                    "pseudo_grad_norm": pseudo_norm,
                    "had_nonfinite": self.had_nonfinite,
                }
        finally:
            self._restore_original_params()
            self._clear_state(reset_nonfinite=False)
        return info

    # ------------------------------------------------------------------
    # Unified high-level convenience API
    # ------------------------------------------------------------------

    def compute_aligned_grads(
        self,
        model: nn.Module,
        backward_fns: Sequence[Callable[[], Any]],
    ) -> dict[str, Any]:
        """Run a complete T³ or Nexus step over ``backward_fns`` and leave aligned
        gradients in ``p.grad`` with exact pre-step weights restored.

        Each callable in ``backward_fns`` should perform forward + ``loss.backward()``
        for one split/micro-batch (or return a scalar loss tensor which is differentiated).
        """
        fns = list(backward_fns)
        if self.mode == "t3":
            if len(fns) != 2:
                raise ValueError(f"T³ requires exactly 2 backward splits (A, Q), got {len(fns)}")
            model.zero_grad(set_to_none=True)
            out_a = fns[0]()
            if isinstance(out_a, torch.Tensor):
                out_a.backward()
            try:
                self.begin_t3_query(model)
                out_q = fns[1]()
                if isinstance(out_q, torch.Tensor):
                    out_q.backward()
                return self.finish_t3(model)
            except BaseException:
                self.abort(model)
                raise

        # Nexus mode
        if len(fns) < 2:
            raise ValueError(f"Nexus requires at least 2 inner micro-steps, got {len(fns)}")
        self.begin_nexus(model)
        inner_norms: list[float] = []
        try:
            for fn in fns:
                model.zero_grad(set_to_none=True)
                out_m = fn()
                if isinstance(out_m, torch.Tensor):
                    out_m.backward()
                step_info = self.nexus_inner_step(model)
                inner_norms.append(step_info["grad_norm"])
            info = self.finish_nexus(model)
            info["inner_grad_norms"] = inner_norms
            return info
        except BaseException:
            self.abort(model)
            raise
