"""Update-safe user plugin API for custom Triton / CUDA kernels.

Users drop Python modules or packages into ``<repo_root>/custom_kernels/`` (gitignored
so ``git pull --ff-only`` and the GUI auto-updater never mark the checkout dirty or
conflict on updates), or point ``BLUFLOW_CUSTOM_KERNELS_DIR`` to one or more external
directories.

Plugin contract (API v1)
------------------------
A plugin file ``custom_kernels/my_kernel.py`` (or ``custom_kernels/my_pkg/__init__.py``)
exposes:

- ``KERNEL_API_VERSION = 1`` (optional; defaults to ``1``)
- ``PLUGIN_NAME = "my-4090-linear"`` (optional; defaults to file/folder stem)
- ``PRIORITY = 100`` (optional int; higher runs first, default ``100``)
- ``SUPPORTED_ARCHES = ((8, 9),)`` (optional tuple of ``(major, minor)`` SM pairs)
- ``SUPPORTED_FAMILIES = ("moss_image", "anima")`` (optional tuple of model families)
- ``register(ctx: KernelContext) -> bool | None`` (required entry point)
- ``on_model_ready(ctx: KernelContext, transformer, text_encoder) -> None`` (optional)
- ``cleanup(ctx: KernelContext) -> None`` (optional)

Environment controls
--------------------
- ``BLUFLOW_CUSTOM_KERNELS=0`` (or ``off``/``false``/``none``): disable all user plugins.
- ``BLUFLOW_CUSTOM_KERNELS=name1,name2``: load only the listed plugin names/stems.
- ``BLUFLOW_CUSTOM_KERNELS_DIR=/path/a:/path/b``: extra plugin search directories.
- ``BLUFLOW_CUSTOM_KERNELS_STRICT=1``: re-raise plugin errors instead of falling back
  to built-in kernels.

Developer CLI
-------------
Validate and benchmark your custom kernels without launching a full training run::

    python -m trainer.training.custom_kernels --list
    python -m trainer.training.custom_kernels --verify --dtype bf16
    python -m trainer.training.custom_kernels --bench --dtype bf16
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import sys
import traceback
from types import ModuleType
from typing import Any, Callable, Iterable, Optional

import torch
import torch.nn.functional as F

from . import unlocked_fp32_linear as _unlocked_linear_mod
from .unlocked_fp32_linear import (
    DEFAULT_MIN_SPEEDUP,
    EXPECTED_LOCKED_FP32_ACCUM_TFLOPS,
    SUPPORTED_CAPABILITIES,
    lookup_expected_locked_tflops,
)

KERNEL_API_VERSION = 1

BUILTIN_NAMES = frozenset(
    {
        "unlocked_fp32_linear",
        "sm89_kernels",
        "anima_kernels",
        "universal_fusions",
    }
)

# Capture untouched PyTorch references at import time (before any plugin or built-in
# patches F.linear / F.scaled_dot_product_attention).
ORIG_F_LINEAR = F.linear
ORIG_TORCH_MM = torch.mm
ORIG_SDPA = F.scaled_dot_product_attention

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CUSTOM_KERNELS_DIR = _REPO_ROOT / "custom_kernels"

_DISABLED_BUILTINS: set[str] = set()
_CUSTOM_LINEAR_FN: Optional[Callable[..., torch.Tensor]] = None
_CUSTOM_LINEAR_OWNER: Optional[str] = None
_CUSTOM_MM_NN_FN: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
_CUSTOM_MM_NN_OWNER: Optional[str] = None
_CUSTOM_SDPA_FN: Optional[Callable[..., torch.Tensor]] = None
_CUSTOM_SDPA_OWNER: Optional[str] = None
_MODEL_HOOKS: list[tuple[str, Callable[..., Any]]] = []
_CLEANUP_HOOKS: list[tuple[str, Callable[..., Any]]] = []
_LOADED_RECORDS: list["PluginLoadRecord"] = []
_ACTIVE_CONTEXT: Optional["KernelContext"] = None
_SDNQ_TENSOR_TYPES: tuple[type, ...] = ()


def _refresh_sdnq_tensor_types() -> tuple[type, ...]:
    global _SDNQ_TENSOR_TYPES
    types: list[type] = []
    try:
        from sdnq.training.tensor import SDNQTensor as _TrainSDNQTensor
        types.append(_TrainSDNQTensor)
    except Exception:
        pass
    try:
        from sdnq.dequantizer import SDNQTensor as _InferSDNQTensor
        if _InferSDNQTensor not in types:
            types.append(_InferSDNQTensor)
    except Exception:
        pass
    _SDNQ_TENSOR_TYPES = tuple(types)
    return _SDNQ_TENSOR_TYPES


def is_quantized_tensor(tensor: Any) -> bool:
    """Return True if ``tensor`` is an SDNQ/FP8/NF4/GGUF tensor subclass (not a plain Tensor)."""
    if not isinstance(tensor, torch.Tensor):
        return False
    if _SDNQ_TENSOR_TYPES and isinstance(tensor, _SDNQ_TENSOR_TYPES):
        return True
    # Plain torch.Tensor or nn.Parameter are standard dense tensors; anything else
    # (e.g. SDNQTensor, QuantizedTensor, AffineQuantizedTensor) is a subclass.
    t = type(tensor)
    return t is not torch.Tensor and t is not torch.nn.Parameter


def is_builtin_disabled(name: str) -> bool:
    """Return True if an active user kernel plugin disabled built-in ``name``."""
    return name in _DISABLED_BUILTINS


def get_custom_mm_nn() -> Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Return the active custom 2D NN matmul hook if one was registered."""
    return _CUSTOM_MM_NN_FN


def get_custom_linear() -> Optional[Callable[..., torch.Tensor]]:
    """Return the active custom ``F.linear`` hook if one was registered."""
    return _CUSTOM_LINEAR_FN


def active_plugins() -> list["PluginLoadRecord"]:
    """Return records for all plugins evaluated in the current session."""
    return list(_LOADED_RECORDS)


def _time_cuda_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 4,
    iters: int = 12,
    device_index: int = 0,
    repeats: int = 3,
) -> float:
    with torch.cuda.device(device_index):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device_index)
        samples: list[float] = []
        sub_iters = max(iters // max(repeats, 1), 2)
        for _ in range(max(repeats, 1)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(sub_iters):
                fn()
            end.record()
            torch.cuda.synchronize(device_index)
            samples.append(start.elapsed_time(end) / float(sub_iters))
        samples.sort()
        return samples[len(samples) // 2]


def verify_fp32_accum(
    linear_fn: Callable[..., torch.Tensor],
    device: torch.device | int,
    dtype: torch.dtype,
) -> bool:
    """Verify ``linear_fn`` accumulates 16-bit products in FP32 (not FP16/BF16).

    Uses ``(M=256, N=512, K=4096)`` (536M FLOP-scale so compute-bound dispatch
    thresholds trigger the custom kernel rather than falling back to cuBLAS).
    Constructs ``2048.0 + 4095 * 0.25 = 3071.75``: at ``2048.0``, both FP16
    (ULP=2.0) and BF16 (ULP=16.0) accumulation drop ``0.25`` completely and stall
    at ``2048.0``, while FP32 accumulation produces ``3071.75`` cleanly.
    """
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    k_dim = 4096
    expected = 2048.0 + (k_dim - 1) * 0.25
    with torch.no_grad():
        x = torch.full((256, k_dim), 0.25, device=dev, dtype=dtype)
        x[:, 0] = 2048.0
        w = torch.ones((512, k_dim), device=dev, dtype=dtype)
        out = linear_fn(x, w, None)
        if not torch.isfinite(out).all():
            return False
        err = (out.float() - expected).abs().max().item()
        return err <= 32.0


@dataclass(frozen=True)
class PluginCandidate:
    stem: str
    path: Path
    is_package: bool


@dataclass
class PluginLoadRecord:
    name: str
    path: Path
    status: str  # "active" | "skipped" | "error"
    priority: int = 100
    api_version: int = KERNEL_API_VERSION
    reason: str = ""
    hooks: list[str] = field(default_factory=list)


class KernelContext:
    """Context object passed to user custom kernel plugins during setup and model hooks."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        model_family: str = "unknown",
        config: Any = None,
        rank: int = 0,
        world_size: int = 1,
        printer: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            self.device_index = int(idx)
            self.gpu_name = str(props.name)
            self.capability = (int(props.major), int(props.minor))
            self.sm_count = int(props.multi_processor_count)
        else:
            self.device_index = -1
            self.gpu_name = "CPU"
            self.capability = (0, 0)
            self.sm_count = 0

        self.dtype = dtype
        self.model_family = str(model_family or "unknown")
        self.config = config
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.is_main_process = self.rank == 0
        self.api_version = KERNEL_API_VERSION

        self.orig_f_linear = ORIG_F_LINEAR
        self.orig_torch_mm = ORIG_TORCH_MM
        self.orig_sdpa = ORIG_SDPA

        self._printer = printer or (lambda msg: print(msg, flush=True))
        self._current_plugin: str = "unknown"
        self._plugin_hooks: list[str] = []
        self._txn_rollback: list[Callable[[], None]] = []

    @property
    def current_linear(self) -> Callable[..., torch.Tensor]:
        return _CUSTOM_LINEAR_FN if _CUSTOM_LINEAR_FN is not None else ORIG_F_LINEAR

    @property
    def current_mm_nn(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        return _CUSTOM_MM_NN_FN if _CUSTOM_MM_NN_FN is not None else ORIG_TORCH_MM

    @property
    def current_sdpa(self) -> Callable[..., torch.Tensor]:
        return _CUSTOM_SDPA_FN if _CUSTOM_SDPA_FN is not None else ORIG_SDPA

    def _begin_plugin(self, plugin_name: str) -> None:
        self._current_plugin = plugin_name
        self._plugin_hooks = []
        self._txn_rollback = []

    def _rollback_plugin(self) -> None:
        for undo in reversed(self._txn_rollback):
            try:
                undo()
            except Exception:
                pass
        self._txn_rollback.clear()
        self._plugin_hooks.clear()

    def _commit_plugin(self) -> list[str]:
        hooks = list(self._plugin_hooks)
        self._txn_rollback.clear()
        self._plugin_hooks.clear()
        return hooks

    def log(self, message: str) -> None:
        self._printer(f"[custom_kernels:{self._current_plugin}] {message}")

    def is_quantized_tensor(self, tensor: Any) -> bool:
        return is_quantized_tensor(tensor)

    def expected_locked_tflops(self) -> tuple[float, str]:
        if self.device.type != "cuda":
            return 0.0, "cpu"
        return lookup_expected_locked_tflops(
            self.gpu_name,
            self.sm_count,
            self.capability,
            device_index=self.device_index,
        )

    def disable_builtin(self, name: str) -> None:
        """Disable a built-in trainer kernel suite for this run.

        Valid names: ``"unlocked_fp32_linear"``, ``"sm89_kernels"``, ``"anima_kernels"``,
        ``"universal_fusions"``.
        """
        if name not in BUILTIN_NAMES:
            raise ValueError(
                f"Unknown built-in kernel name {name!r}; expected one of {sorted(BUILTIN_NAMES)}"
            )
        was_present = name in _DISABLED_BUILTINS
        _DISABLED_BUILTINS.add(name)
        self._plugin_hooks.append(f"disable:{name}")

        def _undo() -> None:
            if not was_present:
                _DISABLED_BUILTINS.discard(name)

        self._txn_rollback.append(_undo)

    def set_linear(
        self,
        fn: Callable[..., torch.Tensor],
        *,
        replace_builtin: bool = True,
    ) -> None:
        """Install a custom ``torch.nn.functional.linear`` implementation.

        ``fn`` must accept ``(input, weight, bias=None)`` and return a tensor with
        shape ``(*input.shape[:-1], weight.shape[0])``. Use ``ctx.is_quantized_tensor``
        to forward quantized tensors (such as ``SDNQTensor``) to ``ctx.orig_f_linear``.
        For full ``torch.compile(dynamic=True)`` compatibility, wrap Triton launches
        inside ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd``.
        """
        global _CUSTOM_LINEAR_FN, _CUSTOM_LINEAR_OWNER
        if not callable(fn):
            raise TypeError("set_linear expects a callable")
        prev_fn = _CUSTOM_LINEAR_FN
        prev_owner = _CUSTOM_LINEAR_OWNER
        prev_f_linear = F.linear

        _CUSTOM_LINEAR_FN = fn
        _CUSTOM_LINEAR_OWNER = self._current_plugin
        F.linear = fn
        self._plugin_hooks.append("F.linear")

        def _undo() -> None:
            global _CUSTOM_LINEAR_FN, _CUSTOM_LINEAR_OWNER
            _CUSTOM_LINEAR_FN = prev_fn
            _CUSTOM_LINEAR_OWNER = prev_owner
            F.linear = prev_f_linear

        self._txn_rollback.append(_undo)
        if replace_builtin:
            self.disable_builtin("unlocked_fp32_linear")

    def set_mm_nn(
        self,
        fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        """Install a custom 2D ``A @ B`` (NN) matmul used by ``unlocked_mm_nn`` / SDNQ backward."""
        global _CUSTOM_MM_NN_FN, _CUSTOM_MM_NN_OWNER
        if not callable(fn):
            raise TypeError("set_mm_nn expects a callable")
        prev_fn = _CUSTOM_MM_NN_FN
        prev_owner = _CUSTOM_MM_NN_OWNER
        _CUSTOM_MM_NN_FN = fn
        _CUSTOM_MM_NN_OWNER = self._current_plugin
        _unlocked_linear_mod._CUSTOM_MM_NN_OVERRIDE = fn
        self._plugin_hooks.append("mm_nn")

        def _undo() -> None:
            global _CUSTOM_MM_NN_FN, _CUSTOM_MM_NN_OWNER
            _CUSTOM_MM_NN_FN = prev_fn
            _CUSTOM_MM_NN_OWNER = prev_owner
            _unlocked_linear_mod._CUSTOM_MM_NN_OVERRIDE = prev_fn

        self._txn_rollback.append(_undo)

    def set_sdpa(self, fn: Callable[..., torch.Tensor]) -> None:
        """Install a custom ``torch.nn.functional.scaled_dot_product_attention`` hook."""
        global _CUSTOM_SDPA_FN, _CUSTOM_SDPA_OWNER
        if not callable(fn):
            raise TypeError("set_sdpa expects a callable")
        prev_fn = _CUSTOM_SDPA_FN
        prev_owner = _CUSTOM_SDPA_OWNER
        prev_sdpa = F.scaled_dot_product_attention

        _CUSTOM_SDPA_FN = fn
        _CUSTOM_SDPA_OWNER = self._current_plugin
        F.scaled_dot_product_attention = fn
        self._plugin_hooks.append("F.sdpa")

        def _undo() -> None:
            global _CUSTOM_SDPA_FN, _CUSTOM_SDPA_OWNER
            _CUSTOM_SDPA_FN = prev_fn
            _CUSTOM_SDPA_OWNER = prev_owner
            F.scaled_dot_product_attention = prev_sdpa

        self._txn_rollback.append(_undo)

    def register_model_hook(
        self,
        fn: Callable[["KernelContext", Any, Any], None],
    ) -> None:
        """Register a hook called as ``fn(ctx, transformer, text_encoder)`` before ``torch.compile``."""
        if not callable(fn):
            raise TypeError("register_model_hook expects a callable")
        entry = (self._current_plugin, fn)
        _MODEL_HOOKS.append(entry)
        self._plugin_hooks.append("model_hook")

        def _undo() -> None:
            if entry in _MODEL_HOOKS:
                _MODEL_HOOKS.remove(entry)

        self._txn_rollback.append(_undo)

    def register_cleanup(self, fn: Callable[..., None]) -> None:
        """Register a teardown callback executed when ``uninstall_custom_kernels()`` runs."""
        if not callable(fn):
            raise TypeError("register_cleanup expects a callable")
        entry = (self._current_plugin, fn)
        _CLEANUP_HOOKS.append(entry)

        def _undo() -> None:
            if entry in _CLEANUP_HOOKS:
                _CLEANUP_HOOKS.remove(entry)

        self._txn_rollback.append(_undo)

    def verify_fp32_accum(
        self,
        linear_fn: Callable[..., torch.Tensor],
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> bool:
        if self.device.type != "cuda":
            return False
        return verify_fp32_accum(linear_fn, self.device, dtype or self.dtype)

    def benchmark_linear(
        self,
        linear_fn: Callable[..., torch.Tensor],
        *,
        m: Optional[int] = None,
        n: int = 8192,
        k: int = 2048,
        dtype: Optional[torch.dtype] = None,
        warmup: int = 4,
        iters: int = 12,
    ) -> dict[str, float]:
        """Benchmark ``linear_fn(x, w, None)`` against untouched cuBLAS ``ORIG_F_LINEAR``."""
        if self.device.type != "cuda":
            raise RuntimeError("benchmark_linear requires a CUDA device")
        dt = dtype or self.dtype
        m_size = int(m if m is not None else (4096 if self.sm_count >= 48 else 2048))
        expected_tf, _ = self.expected_locked_tflops()
        # Probe both MLP up (K->N) and down (N->K) when called with default DiT dimensions so
        # desktop compositor jitter on a single shape never causes false skips on display GPUs.
        paired = (n == 8192 and k == 2048)
        flops = (4.0 if paired else 2.0) * m_size * n * k

        with torch.cuda.device(self.device_index), torch.no_grad():
            x = torch.randn((m_size, k), device=self.device, dtype=dt)
            w = torch.randn((n, k), device=self.device, dtype=dt)
            if paired:
                x2 = torch.randn((m_size, n), device=self.device, dtype=dt)
                w2 = torch.randn((k, n), device=self.device, dtype=dt)
            else:
                x2 = w2 = None
            prev_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = False
            try:
                if paired:
                    cb_fn = lambda: (ORIG_F_LINEAR(x, w, None), ORIG_F_LINEAR(x2, w2, None))
                    cu_fn = lambda: (linear_fn(x, w, None), linear_fn(x2, w2, None))
                else:
                    cb_fn = lambda: ORIG_F_LINEAR(x, w, None)
                    cu_fn = lambda: linear_fn(x, w, None)
                cb_ms = _time_cuda_ms(
                    cb_fn,
                    warmup=warmup,
                    iters=iters,
                    device_index=self.device_index,
                )
                custom_ms = _time_cuda_ms(
                    cu_fn,
                    warmup=warmup,
                    iters=iters,
                    device_index=self.device_index,
                )
            finally:
                if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                del x, w, x2, w2

        cb_tf = (flops / (cb_ms * 1e-3)) / 1e12
        custom_tf = (flops / (custom_ms * 1e-3)) / 1e12
        return {
            "custom_ms": custom_ms,
            "cublas_ms": cb_ms,
            "custom_tflops": custom_tf,
            "cublas_tflops": cb_tf,
            "expected_locked_tflops": expected_tf,
            "speedup_vs_cublas": custom_tf / max(cb_tf, 1e-6),
            "speedup_vs_expected": (custom_tf / expected_tf) if expected_tf > 0 else 0.0,
        }

    def probe_linear_speedup(
        self,
        linear_fn: Callable[..., torch.Tensor],
        *,
        min_speedup: float = DEFAULT_MIN_SPEEDUP,
        verify_fp32: bool = True,
        dtype: Optional[torch.dtype] = None,
    ) -> dict[str, Any]:
        """Verify FP32 accumulation (optional) and benchmark ``linear_fn`` vs cuBLAS."""
        dt = dtype or self.dtype
        fp32_ok = True
        if verify_fp32:
            fp32_ok = self.verify_fp32_accum(linear_fn, dtype=dt)
            if not fp32_ok:
                return {
                    "enabled": False,
                    "fp32_accum_verified": False,
                    "custom_tflops": 0.0,
                    "cublas_tflops": 0.0,
                    "expected_locked_tflops": self.expected_locked_tflops()[0],
                    "speedup_vs_cublas": 0.0,
                    "speedup_vs_expected": 0.0,
                    "reason": "FP32 accumulation verification failed",
                }
        stats = self.benchmark_linear(linear_fn, dtype=dt)
        speedup_cb = stats["speedup_vs_cublas"]
        speedup_exp = stats["speedup_vs_expected"]
        enabled = (speedup_cb >= min_speedup) or (
            speedup_exp >= min_speedup and speedup_cb >= 1.15
        )
        reason = (
            f"{stats['custom_tflops']:.1f} vs cuBLAS {stats['cublas_tflops']:.1f} TF "
            f"({speedup_cb:.2f}x, {speedup_exp:.2f}x stock)"
        )
        return {
            **stats,
            "enabled": enabled,
            "fp32_accum_verified": fp32_ok,
            "reason": reason,
        }


def custom_kernel_dirs(extra_dirs: Optional[Iterable[str | Path]] = None) -> list[Path]:
    """Return ordered deduplicated plugin directories to scan."""
    raw_dirs: list[Path] = [DEFAULT_CUSTOM_KERNELS_DIR]
    env_dirs = os.environ.get("BLUFLOW_CUSTOM_KERNELS_DIR", "").strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            cleaned = part.strip()
            if cleaned:
                raw_dirs.append(Path(os.path.expanduser(cleaned)))
    if extra_dirs:
        for item in extra_dirs:
            raw_dirs.append(Path(os.path.expanduser(str(item))))

    seen: set[str] = set()
    out: list[Path] = []
    for d in raw_dirs:
        try:
            key = os.path.normcase(str(d.resolve()))
        except OSError:
            key = os.path.normcase(str(d))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _parse_selector() -> tuple[bool, Optional[set[str]]]:
    """Parse ``BLUFLOW_CUSTOM_KERNELS`` env selector.

    Returns ``(enabled, allowlist_or_None)``.
    """
    raw = os.environ.get("BLUFLOW_CUSTOM_KERNELS", "").strip()
    if not raw:
        return True, None
    lowered = raw.lower()
    if lowered in ("0", "false", "off", "no", "none", "disabled"):
        return False, None
    if lowered in ("1", "true", "on", "yes", "all", "auto"):
        return True, None
    allow = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return (bool(allow), allow if allow else None)


def discover_kernel_plugins(
    dirs: Optional[Iterable[str | Path]] = None,
) -> list[PluginCandidate]:
    """Discover loadable user kernel plugins (``.py`` files and packages)."""
    search_dirs = [Path(d) for d in dirs] if dirs is not None else custom_kernel_dirs()
    candidates: list[PluginCandidate] = []
    seen_paths: set[str] = set()

    for root in search_dirs:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if not name or name.startswith(("_", ".")):
                continue
            if entry.is_file():
                if not name.endswith(".py"):
                    continue
                if name.endswith((".disabled.py", ".template.py")):
                    continue
                stem = entry.stem
                target = entry
                is_pkg = False
            elif entry.is_dir():
                if name.endswith((".disabled", ".template")) or name == "__pycache__":
                    continue
                init_py = entry / "__init__.py"
                if not init_py.is_file():
                    continue
                stem = name
                target = init_py
                is_pkg = True
            else:
                continue

            key = os.path.normcase(str(target.resolve()))
            if key in seen_paths:
                continue
            seen_paths.add(key)
            candidates.append(PluginCandidate(stem=stem, path=target, is_package=is_pkg))
    return candidates


def _import_candidate(candidate: PluginCandidate) -> ModuleType:
    mod_name = f"_bluflow_custom_kernel_{candidate.stem}_{abs(hash(str(candidate.path))) & 0xFFFFFFFF:08x}"
    submodule_locations = [str(candidate.path.parent)] if candidate.is_package else None
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(candidate.path),
        submodule_search_locations=submodule_locations,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {candidate.path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def _is_strict(strict: Optional[bool]) -> bool:
    if strict is not None:
        return bool(strict)
    flag = os.environ.get("BLUFLOW_CUSTOM_KERNELS_STRICT", "").strip().lower()
    return flag in ("1", "true", "on", "yes")


def uninstall_custom_kernels() -> None:
    """Tear down all active custom kernel hooks and restore original PyTorch ops."""
    global _CUSTOM_LINEAR_FN, _CUSTOM_LINEAR_OWNER
    global _CUSTOM_MM_NN_FN, _CUSTOM_MM_NN_OWNER
    global _CUSTOM_SDPA_FN, _CUSTOM_SDPA_OWNER
    global _ACTIVE_CONTEXT

    ctx = _ACTIVE_CONTEXT
    for plugin_name, fn in reversed(_CLEANUP_HOOKS):
        try:
            try:
                fn(ctx)
            except TypeError:
                fn()
        except Exception as exc:
            print(f"[custom_kernels:{plugin_name}] cleanup warning: {exc}", flush=True)

    _CLEANUP_HOOKS.clear()
    _MODEL_HOOKS.clear()
    _DISABLED_BUILTINS.clear()
    _LOADED_RECORDS.clear()
    _CUSTOM_LINEAR_FN = None
    _CUSTOM_LINEAR_OWNER = None
    _CUSTOM_MM_NN_FN = None
    _CUSTOM_MM_NN_OWNER = None
    _unlocked_linear_mod._CUSTOM_MM_NN_OVERRIDE = None
    _CUSTOM_SDPA_FN = None
    _CUSTOM_SDPA_OWNER = None
    _ACTIVE_CONTEXT = None
    F.linear = ORIG_F_LINEAR
    F.scaled_dot_product_attention = ORIG_SDPA

    uf_mod = sys.modules.get("trainer.training.universal_fusions")
    if uf_mod is not None:
        try:
            uf_mod.uninstall_universal_fusions()
        except Exception as exc:
            print(f"[custom_kernels:universal_fusions] cleanup warning: {exc}", flush=True)


def install_custom_kernels(
    device: torch.device | int,
    dtype: torch.dtype,
    *,
    model_family: str = "unknown",
    config: Any = None,
    rank: int = 0,
    world_size: int = 1,
    dirs: Optional[Iterable[str | Path]] = None,
    plugin_filter: Optional[Iterable[str]] = None,
    strict: Optional[bool] = None,
    printer: Optional[Callable[[str], None]] = None,
) -> list[PluginLoadRecord]:
    """Discover, validate, and activate user custom kernel plugins for this run.

    Safe to call once per rank sequentially during ``Trainer.__init__``.
    """
    global _ACTIVE_CONTEXT
    uninstall_custom_kernels()
    _refresh_sdnq_tensor_types()

    emit = printer or (lambda msg: print(msg, flush=True))
    strict_mode = _is_strict(strict)

    enabled, env_allow = _parse_selector()
    if plugin_filter is not None:
        allow = {p.strip().lower() for p in plugin_filter if p.strip()}
        enabled = True
    else:
        allow = env_allow

    if not enabled:
        return []

    candidates = discover_kernel_plugins(dirs=dirs)
    if not candidates:
        return []

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    ctx = KernelContext(
        device=dev,
        dtype=dtype,
        model_family=model_family,
        config=config,
        rank=rank,
        world_size=world_size,
        printer=emit,
    )
    _ACTIVE_CONTEXT = ctx

    # Phase 1: import candidate modules and inspect metadata so we can sort by PRIORITY.
    loaded_modules: list[tuple[int, str, PluginCandidate, ModuleType]] = []
    for cand in candidates:
        stem_norm = cand.stem.lower()
        if allow is not None and stem_norm not in allow and stem_norm.replace("_", "-") not in allow:
            continue
        try:
            mod = _import_candidate(cand)
        except Exception as exc:
            rec = PluginLoadRecord(
                name=cand.stem,
                path=cand.path,
                status="error",
                reason=f"import failed: {type(exc).__name__}: {exc}",
            )
            _LOADED_RECORDS.append(rec)
            emit(
                f"[custom_kernels] FAILED to import {cand.path}: {type(exc).__name__}: {exc} "
                "(skipping; set BLUFLOW_CUSTOM_KERNELS_STRICT=1 to fail fast)"
            )
            if strict_mode:
                raise
            traceback.print_exc()
            continue

        api_ver = getattr(mod, "KERNEL_API_VERSION", KERNEL_API_VERSION)
        name = str(getattr(mod, "PLUGIN_NAME", cand.stem) or cand.stem)
        try:
            priority = int(getattr(mod, "PRIORITY", 100))
        except (TypeError, ValueError):
            priority = 100

        if not isinstance(api_ver, int) or api_ver > KERNEL_API_VERSION or api_ver < 1:
            rec = PluginLoadRecord(
                name=name,
                path=cand.path,
                status="skipped",
                priority=priority,
                api_version=int(api_ver) if isinstance(api_ver, int) else -1,
                reason=f"unsupported KERNEL_API_VERSION={api_ver!r} (trainer supports v{KERNEL_API_VERSION})",
            )
            _LOADED_RECORDS.append(rec)
            emit(f"[custom_kernels] skipped {name}: {rec.reason}")
            continue

        loaded_modules.append((priority, cand.stem.casefold(), cand, mod))

    # Higher PRIORITY runs first; tie-break by filename stem ascending.
    loaded_modules.sort(key=lambda item: (-item[0], item[1]))

    # Phase 2: filter by arch / family and execute register(ctx).
    for priority, _sort_stem, cand, mod in loaded_modules:
        name = str(getattr(mod, "PLUGIN_NAME", cand.stem) or cand.stem)
        api_ver = int(getattr(mod, "KERNEL_API_VERSION", KERNEL_API_VERSION))

        supported_arches = getattr(mod, "SUPPORTED_ARCHES", None)
        if supported_arches is not None:
            normalized_arches = {tuple(int(v) for v in pair) for pair in supported_arches}
            if ctx.capability not in normalized_arches:
                rec = PluginLoadRecord(
                    name=name,
                    path=cand.path,
                    status="skipped",
                    priority=priority,
                    api_version=api_ver,
                    reason=f"SM {ctx.capability[0]}.{ctx.capability[1]} not in SUPPORTED_ARCHES",
                )
                _LOADED_RECORDS.append(rec)
                continue

        supported_families = getattr(mod, "SUPPORTED_FAMILIES", None)
        if supported_families is not None and ctx.model_family != "unknown":
            allowed_fams = {str(f).strip().lower() for f in supported_families}
            if ctx.model_family.lower() not in allowed_fams:
                rec = PluginLoadRecord(
                    name=name,
                    path=cand.path,
                    status="skipped",
                    priority=priority,
                    api_version=api_ver,
                    reason=f"model_family={ctx.model_family!r} not in SUPPORTED_FAMILIES",
                )
                _LOADED_RECORDS.append(rec)
                continue

        register_fn = getattr(mod, "register", None)
        model_hook = getattr(mod, "on_model_ready", None)
        cleanup_fn = getattr(mod, "cleanup", None)
        if register_fn is None and model_hook is None:
            rec = PluginLoadRecord(
                name=name,
                path=cand.path,
                status="skipped",
                priority=priority,
                api_version=api_ver,
                reason="missing register(ctx) or on_model_ready(ctx, transformer, text_encoder)",
            )
            _LOADED_RECORDS.append(rec)
            emit(f"[custom_kernels] skipped {name}: {rec.reason}")
            continue

        ctx._begin_plugin(name)
        try:
            if callable(register_fn):
                result = register_fn(ctx)
            else:
                result = True
            if result is False:
                ctx._rollback_plugin()
                rec = PluginLoadRecord(
                    name=name,
                    path=cand.path,
                    status="skipped",
                    priority=priority,
                    api_version=api_ver,
                    reason="register(ctx) returned False",
                )
                _LOADED_RECORDS.append(rec)
                continue
            if callable(model_hook):
                ctx.register_model_hook(model_hook)
            if callable(cleanup_fn):
                ctx.register_cleanup(cleanup_fn)
            hooks = ctx._commit_plugin()
            rec = PluginLoadRecord(
                name=name,
                path=cand.path,
                status="active",
                priority=priority,
                api_version=api_ver,
                reason="loaded",
                hooks=hooks,
            )
            _LOADED_RECORDS.append(rec)
            hook_str = ", ".join(hooks) if hooks else "custom"
            emit(
                f"[custom_kernels] active: {name} (priority={priority}, hooks={hook_str}) "
                f"from {cand.path.name}"
            )
        except Exception as exc:
            ctx._rollback_plugin()
            rec = PluginLoadRecord(
                name=name,
                path=cand.path,
                status="error",
                priority=priority,
                api_version=api_ver,
                reason=f"register failed: {type(exc).__name__}: {exc}",
            )
            _LOADED_RECORDS.append(rec)
            emit(
                f"[custom_kernels] FAILED in {name}.register(ctx): {type(exc).__name__}: {exc} "
                "(rolled back; set BLUFLOW_CUSTOM_KERNELS_STRICT=1 to fail fast)"
            )
            if strict_mode:
                raise
            traceback.print_exc()

    return list(_LOADED_RECORDS)


def apply_custom_kernel_model_hooks(
    transformer: Any,
    text_encoder: Any = None,
    *,
    device: Optional[torch.device | int] = None,
    strict: Optional[bool] = None,
    printer: Optional[Callable[[str], None]] = None,
) -> None:
    """Run all registered ``on_model_ready`` hooks before ``torch.compile``.

    Higher-priority user plugins execute first; afterwards, the built-in
    universal SM 7.5+ memory-bound fusion layer activates automatically unless
    superseded by a user plugin or disabled via ``BLUFLOW_UNIVERSAL_FUSIONS=0``
    / ``ctx.disable_builtin("universal_fusions")``.
    """
    emit = printer or (_ACTIVE_CONTEXT._printer if _ACTIVE_CONTEXT is not None else (lambda msg: print(msg, flush=True)))
    strict_mode = _is_strict(strict)
    if _MODEL_HOOKS and _ACTIVE_CONTEXT is not None:
        for plugin_name, hook_fn in list(_MODEL_HOOKS):
            _ACTIVE_CONTEXT._current_plugin = plugin_name
            try:
                hook_fn(_ACTIVE_CONTEXT, transformer, text_encoder)
            except Exception as exc:
                emit(
                    f"[custom_kernels] FAILED in {plugin_name}.on_model_ready: "
                    f"{type(exc).__name__}: {exc}"
                )
                if strict_mode:
                    raise
                traceback.print_exc()

    if not is_builtin_disabled("universal_fusions"):
        eff_device = device if device is not None else (_ACTIVE_CONTEXT.device if _ACTIVE_CONTEXT is not None else None)
        try:
            from .universal_fusions import apply_universal_fusions

            apply_universal_fusions(
                transformer,
                text_encoder,
                device=eff_device,
                printer=emit,
            )
        except Exception as exc:
            emit(
                f"[custom_kernels] FAILED in universal_fusions.apply_universal_fusions: "
                f"{type(exc).__name__}: {exc}"
            )
            if strict_mode:
                raise
            traceback.print_exc()


# ---------------------------------------------------------------------------
# Developer & AI-assistant CLI (`python -m trainer.training.custom_kernels`)
# ---------------------------------------------------------------------------

def _verify_active_linear(
    device: torch.device,
    dtype: torch.dtype,
    *,
    test_compile: bool = True,
) -> bool:
    """Run numerical FP32-accum, fwd+bwd parity, and torch.compile checks on active F.linear."""
    custom_linear = _CUSTOM_LINEAR_FN
    if custom_linear is None:
        print("[verify] No custom F.linear plugin is active; nothing to verify for F.linear.")
        return True

    print(f"[verify] Checking custom F.linear owned by {_CUSTOM_LINEAR_OWNER!r} ({dtype}) on {device}...")
    fp32_ok = verify_fp32_accum(custom_linear, device, dtype)
    print(f"  - FP32 accumulation check: {'PASS' if fp32_ok else 'FAIL'}")
    if not fp32_ok:
        return False

    tol = 3e-2 if dtype == torch.bfloat16 else 1.5e-2
    grad_tol = 6e-2 if dtype == torch.bfloat16 else 3e-2
    test_shapes = [
        ((512, 1024), 1024, False),
        ((512, 1024), 1024, True),
        ((2, 257, 1024), 2048, True),  # 3D odd packed sequence length
        ((1029, 2048), 2048, False),   # odd M > 1024
    ]

    for in_shape, n_out, use_bias in test_shapes:
        k_in = in_shape[-1]
        torch.manual_seed(42)
        x_base = torch.randn(in_shape, device=device, dtype=dtype) * 0.5
        w_base = torch.randn((n_out, k_in), device=device, dtype=dtype) * 0.5
        b_base = torch.randn((n_out,), device=device, dtype=dtype) * 0.25 if use_bias else None

        x_ref = x_base.detach().float().requires_grad_(True)
        w_ref = w_base.detach().float().requires_grad_(True)
        b_ref = b_base.detach().float().requires_grad_(True) if b_base is not None else None
        y_ref = ORIG_F_LINEAR(x_ref, w_ref, b_ref)
        grad_y = torch.randn_like(y_ref, dtype=dtype)
        y_ref.backward(grad_y.float())

        x_u = x_base.detach().clone().requires_grad_(True)
        w_u = w_base.detach().clone().requires_grad_(True)
        b_u = b_base.detach().clone().requires_grad_(True) if b_base is not None else None
        y_u = custom_linear(x_u, w_u, b_u)
        y_u.backward(grad_y)

        if not torch.isfinite(y_u).all():
            print(f"  - shape {in_shape} -> {n_out} (bias={use_bias}): FAIL (non-finite output)")
            return False

        # Compare relative RMS + max absolute error against FP32 reference.
        y_rel = (y_u.float() - y_ref).abs().mean().item() / (y_ref.abs().mean().item() + 1e-6)
        dx_rel = (x_u.grad.float() - x_ref.grad).abs().mean().item() / (x_ref.grad.abs().mean().item() + 1e-6)
        dw_rel = (w_u.grad.float() - w_ref.grad).abs().mean().item() / (w_ref.grad.abs().mean().item() + 1e-6)
        db_rel = (
            (b_u.grad.float() - b_ref.grad).abs().mean().item() / (b_ref.grad.abs().mean().item() + 1e-6)
            if use_bias
            else 0.0
        )
        ok = y_rel < tol and dx_rel < grad_tol and dw_rel < grad_tol and db_rel < grad_tol
        print(
            f"  - shape {in_shape} -> {n_out} (bias={use_bias}): "
            f"{'PASS' if ok else 'FAIL'} "
            f"(rel err: out={y_rel:.4f}, dX={dx_rel:.4f}, dW={dw_rel:.4f}"
            + (f", db={db_rel:.4f})" if use_bias else ")")
        )
        if not ok:
            return False

    if test_compile:
        try:
            class _TinyBlock(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc = torch.nn.Linear(1024, 2048, bias=True, device=device, dtype=dtype)

                def forward(self, inp):
                    return self.fc(inp)

            mod = _TinyBlock()
            compiled = torch.compile(mod, dynamic=True)
            for m_dyn in (512, 773):
                inp = torch.randn((m_dyn, 1024), device=device, dtype=dtype, requires_grad=True)
                out = compiled(inp)
                out.float().mean().backward()
                assert torch.isfinite(out).all() and torch.isfinite(inp.grad).all()
            print("  - torch.compile(dynamic=True) fwd+bwd check: PASS")
        except Exception as exc:
            print(f"  - torch.compile(dynamic=True) fwd+bwd check: FAIL ({type(exc).__name__}: {exc})")
            return False

    if _CUSTOM_MM_NN_FN is not None:
        torch.manual_seed(7)
        a = torch.randn((773, 1024), device=device, dtype=dtype) * 0.5
        b = torch.randn((1024, 2048), device=device, dtype=dtype) * 0.5
        ref = torch.mm(a.float(), b.float())
        got = _CUSTOM_MM_NN_FN(a, b)
        rel = (got.float() - ref).abs().mean().item() / (ref.abs().mean().item() + 1e-6)
        mm_ok = bool(torch.isfinite(got).all()) and rel < tol
        print(f"  - custom mm_nn parity ({_CUSTOM_MM_NN_OWNER}): {'PASS' if mm_ok else 'FAIL'} (rel err={rel:.4f})")
        if not mm_ok:
            return False
    return True


def _bench_active_linear(device: torch.device, dtype: torch.dtype) -> None:
    custom_linear = _CUSTOM_LINEAR_FN
    if custom_linear is None:
        print("[bench] No custom F.linear plugin is active.")
        return

    from .unlocked_fp32_linear import _launch_unlocked_mm, _HAS_TRITON

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    shapes = [
        ("DiT MLP up   (4096x2048 -> 8192)", 4096, 8192, 2048),
        ("DiT MLP down (4096x8192 -> 2048)", 4096, 2048, 8192),
        ("DiT Attn QKV (4096x4096 -> 4096)", 4096, 4096, 4096),
        ("Packed odd M (4731x2048 -> 8192)", 4731, 8192, 2048),
    ]
    print(f"\nBenchmarking custom F.linear ({_CUSTOM_LINEAR_OWNER}) [{dtype}] on {torch.cuda.get_device_name(dev_idx)}:")
    print(f"{'Shape':<35} {'cuBLAS TF':>10} {'Built-in TF':>12} {'Custom TF':>10} {'vs cuBLAS':>10}")
    print("-" * 82)
    with torch.cuda.device(dev_idx), torch.no_grad():
        for label, m, n, k in shapes:
            x = torch.randn((m, k), device=device, dtype=dtype)
            w = torch.randn((n, k), device=device, dtype=dtype)
            flops = 2.0 * m * n * k
            cb_ms = _time_cuda_ms(lambda: ORIG_F_LINEAR(x, w, None), device_index=dev_idx)
            cu_ms = _time_cuda_ms(lambda: custom_linear(x, w, None), device_index=dev_idx)
            cb_tf = (flops / (cb_ms * 1e-3)) / 1e12
            cu_tf = (flops / (cu_ms * 1e-3)) / 1e12
            if _HAS_TRITON:
                bi_ms = _time_cuda_ms(lambda: _launch_unlocked_mm(x, w.t(), 0), device_index=dev_idx)
                bi_tf = f"{(flops / (bi_ms * 1e-3)) / 1e12:10.1f}"
            else:
                bi_tf = "       n/a"
            print(f"{label:<35} {cb_tf:10.1f} {bi_tf:>12} {cu_tf:10.1f} {cu_tf / max(cb_tf, 1e-6):9.2f}x")


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m trainer.training.custom_kernels",
        description="Inspect, verify, and benchmark user custom Triton/CUDA kernel plugins.",
    )
    parser.add_argument("--list", action="store_true", help="List discovered plugins.")
    parser.add_argument("--verify", action="store_true", help="Run parity, FP32-accum, and compile checks.")
    parser.add_argument("--bench", action="store_true", help="Benchmark custom F.linear vs cuBLAS & built-in.")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16", help="Tensor dtype for verify/bench.")
    parser.add_argument("--device", default="cuda:0", help="Target torch device (default: cuda:0).")
    parser.add_argument("--plugin", action="append", help="Only load named plugin stem(s) (repeatable).")
    parser.add_argument("--dir", action="append", help="Override plugin directory (repeatable).")
    parser.add_argument("--no-compile", action="store_true", help="Skip torch.compile check in --verify.")
    args = parser.parse_args(argv)

    if not (args.list or args.verify or args.bench):
        args.list = True

    dirs = args.dir if args.dir else None
    candidates = discover_kernel_plugins(dirs=dirs)
    if args.list:
        search_roots = [str(p) for p in (dirs or custom_kernel_dirs())]
        print(f"Custom kernel API v{KERNEL_API_VERSION} | search dirs: {', '.join(search_roots)}")
        if not candidates:
            print("  (no user plugins found — copy custom_kernels/example_unlocked_linear.py.template to get started)")
        for cand in candidates:
            print(f"  - {cand.stem} ({'package' if cand.is_package else 'module'}): {cand.path}")

    if args.verify or args.bench:
        if not torch.cuda.is_available():
            print("Error: CUDA is required for --verify and --bench.", file=sys.stderr)
            return 2
        dev = torch.device(args.device)
        dt = torch.bfloat16 if args.dtype == "bf16" else torch.float16
        records = install_custom_kernels(
            dev,
            dt,
            dirs=dirs,
            plugin_filter=args.plugin,
            strict=True,
        )
        print(f"Evaluated {len(records)} plugin(s):")
        for rec in records:
            print(f"  - {rec.name}: {rec.status} ({rec.reason})")
        ok = True
        if args.verify:
            ok = _verify_active_linear(dev, dt, test_compile=not args.no_compile)
        if args.bench and ok:
            _bench_active_linear(dev, dt)
        uninstall_custom_kernels()
        return 0 if ok else 1

    return 0


__all__ = [
    "BUILTIN_NAMES",
    "DEFAULT_CUSTOM_KERNELS_DIR",
    "DEFAULT_MIN_SPEEDUP",
    "EXPECTED_LOCKED_FP32_ACCUM_TFLOPS",
    "KERNEL_API_VERSION",
    "KernelContext",
    "ORIG_F_LINEAR",
    "ORIG_SDPA",
    "ORIG_TORCH_MM",
    "PluginCandidate",
    "PluginLoadRecord",
    "SUPPORTED_CAPABILITIES",
    "active_plugins",
    "apply_custom_kernel_model_hooks",
    "custom_kernel_dirs",
    "discover_kernel_plugins",
    "get_custom_linear",
    "get_custom_mm_nn",
    "install_custom_kernels",
    "is_builtin_disabled",
    "is_quantized_tensor",
    "lookup_expected_locked_tflops",
    "uninstall_custom_kernels",
    "verify_fp32_accum",
]


if __name__ == "__main__":
    raise SystemExit(_cli())
