"""Universal Turing / Ampere / Ada unlocked FP32-accumulate Triton Linear backend.

Consumer GeForce Turing (SM 7.5), Ampere (SM 8.6), and Ada Lovelace (SM 8.9) GPUs
are factory-throttled to half rate (512 FLOPs/clock/SM) for 16-bit Tensor Core GEMMs
accumulating into FP32 (``FP16 -> FP32`` on Turing; ``BF16/FP16 -> FP32`` on Ampere/Ada).
When a GPU has its FP32-accumulate speed cap unlocked to full rate (1024 FLOPs/clock/SM),
NVIDIA's ``cuBLAS`` heuristics on GeForce device IDs still select legacy half-rate kernels
for most DiT / Transformer shapes (~130–175 TFLOPS on RTX 4090 instead of ~260–290 TFLOPS).

This module provides:
  1. ``EXPECTED_LOCKED_FP32_ACCUM_TFLOPS`` — reference table of stock (locked) dense
     16-bit-input / FP32-accumulate Tensor Core TFLOPS across GeForce Turing, Ampere,
     and Ada SKUs (plus an SM-count/clock fallback for unlisted/mobile SKUs).
  2. ``probe_fp32_accum_unlock(device, ...)`` — a fast (~30 ms) startup micro-benchmark
     measuring our Triton ``16-bit -> FP32`` GEMM against ``cuBLAS`` on the active GPU,
     verifying exact FP32 accumulation numerically, and activating only when Triton beats
     ``cuBLAS`` by at least ``+40%`` (``min_speedup=1.40``).
  3. Zero-autotune, ``cp.async``-vectorized Triton GEMM kernels registered as
     ``torch.library.custom_op`` ops (``bluflow::unlocked_fp32_linear_fwd`` and
     ``bluflow::unlocked_fp32_mm``), supporting ``torch.compile(dynamic=True)``,
     gradient checkpointing, PEFT LoRA, LyCORIS, Full-FT, SDNQ storage-mode backward,
     fused FP32 bias epilogue, and arbitrary unaligned packed sequence lengths.

Controls:
  - ``BLUFLOW_UNLOCKED_LINEAR=0`` disables probing and patching completely.
  - ``BLUFLOW_UNLOCKED_LINEAR=1`` forces activation on supported SM 7.5/8.6/8.9 GPUs.
  - Default (unset / ``auto``): probes once per GPU and activates when speedup >= 40%.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import subprocess
from typing import Callable, Optional

import torch
import torch.nn.functional as F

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

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("Unlocked FP32 linear kernels require Triton")

    return _unavailable


# ---------------------------------------------------------------------------
# Universal Stock (Locked) Dense FP16/BF16 -> FP32 Accumulate Reference Table
# ---------------------------------------------------------------------------
# Formula for locked consumer GeForce Turing (SM 7.5), Ampere (SM 8.6), and
# Ada Lovelace (SM 8.9):  dense_tflops = SMs * 512 FLOPs/clk/SM * boost_GHz / 1000.
# Unlocked full-rate hardware runs at 1024 FLOPs/clk/SM (2.0x theoretical peak).
# Keys are matched case-insensitively by longest substring against GPU name.
EXPECTED_LOCKED_FP32_ACCUM_TFLOPS: dict[str, float] = {
    # Ada Lovelace (SM 8.9 — BF16/FP16 -> FP32)
    "RTX 4090 D": 147.1,        # 114 SMs @ 2520 MHz
    "RTX 4090": 165.2,          # 128 SMs @ 2520 MHz
    "RTX 4080 SUPER": 104.4,    #  80 SMs @ 2550 MHz
    "RTX 4080": 97.5,           #  76 SMs @ 2505 MHz
    "RTX 4070 Ti SUPER": 88.2,  #  66 SMs @ 2610 MHz
    "RTX 4070 Ti": 80.2,        #  60 SMs @ 2610 MHz
    "RTX 4070 SUPER": 71.0,     #  56 SMs @ 2475 MHz
    "RTX 4070": 58.3,           #  46 SMs @ 2475 MHz
    "RTX 4060 Ti": 44.1,        #  34 SMs @ 2535 MHz
    "RTX 4060": 30.2,           #  24 SMs @ 2460 MHz
    # Ampere (SM 8.6 — BF16/FP16 -> FP32)
    "RTX 3090 Ti": 80.0,        #  84 SMs @ 1860 MHz
    "RTX 3090": 71.2,           #  82 SMs @ 1695 MHz
    "RTX 3080 Ti": 68.2,        #  80 SMs @ 1665 MHz
    "RTX 3080 12GB": 61.3,      #  70 SMs @ 1710 MHz
    "RTX 3080": 59.5,           #  68 SMs @ 1710 MHz
    "RTX 3070 Ti": 43.5,        #  48 SMs @ 1770 MHz
    "RTX 3070": 40.6,           #  46 SMs @ 1725 MHz
    "RTX 3060 Ti": 32.4,        #  38 SMs @ 1665 MHz
    "RTX 3060": 25.5,           #  28 SMs @ 1777 MHz
    "RTX 3050": 18.2,           #  20 SMs @ 1777 MHz
    # Turing (SM 7.5 — FP16 -> FP32 only; Turing lacks hardware BF16 Tensor Cores)
    "RTX 2080 Ti": 53.8,        #  68 SMs @ 1545 MHz
    "RTX 2080 SUPER": 44.6,     #  48 SMs @ 1815 MHz
    "RTX 2080": 40.3,           #  46 SMs @ 1710 MHz
    "RTX 2070 SUPER": 36.2,     #  40 SMs @ 1770 MHz
    "RTX 2070": 29.9,           #  36 SMs @ 1620 MHz
    "RTX 2060 SUPER": 28.7,     #  34 SMs @ 1650 MHz
    "RTX 2060": 25.8,           #  30 SMs @ 1680 MHz
}

# Consumer SM capabilities that have half-rate FP32-accum Tensor Core throttling
# (Turing SM 7.5, Ampere GA10x SM 8.6, Ada AD10x SM 8.9).
SUPPORTED_CAPABILITIES: dict[tuple[int, int], tuple[torch.dtype, ...]] = {
    (7, 5): (torch.float16,),
    (8, 6): (torch.bfloat16, torch.float16),
    (8, 9): (torch.bfloat16, torch.float16),
}

_ARCH_FALLBACK_BOOST_GHZ: dict[tuple[int, int], float] = {
    (7, 5): 1.65,
    (8, 6): 1.72,
    (8, 9): 2.50,
}

DEFAULT_MIN_SPEEDUP = 1.40  # +40% measured speedup over cuBLAS required to enable

# Compute-bound shape thresholds: smaller projections (e.g. rank-16 LoRA A/B,
# AdaLN, small-batch heads) stay on low-latency cuBLAS.
_MIN_M = 128
_MIN_N = 512
_MIN_K = 512
_MIN_MNK = 64_000_000


def lookup_expected_locked_tflops(
    gpu_name: str,
    sm_count: int,
    capability: tuple[int, int],
    *,
    device_index: Optional[int] = None,
) -> tuple[float, str]:
    """Return ``(expected_locked_tflops, source_tag)`` for a GPU.

    Checks ``EXPECTED_LOCKED_FP32_ACCUM_TFLOPS`` (longest match first, skipping
    laptop GPUs so mobile SKUs use their actual SM count & clock), falling back to
    ``sm_count * 512 * boost_ghz / 1000``.
    """
    norm = re.sub(r"\s+", " ", gpu_name).strip().upper()
    is_mobile = ("LAPTOP" in norm) or ("MOBILE" in norm) or ("MAX-Q" in norm)
    if not is_mobile:
        # Disambiguate RTX 3080 12GB (70 SMs) vs 10GB (68 SMs) before generic RTX 3080 match
        if "RTX 3080" in norm and "TI" not in norm and "10GB" not in norm and sm_count >= 70:
            return 61.3, "table:RTX 3080 12GB"
        for key in sorted(EXPECTED_LOCKED_FP32_ACCUM_TFLOPS, key=len, reverse=True):
            if key.upper() in norm:
                return EXPECTED_LOCKED_FP32_ACCUM_TFLOPS[key], f"table:{key}"

    boost_ghz = _ARCH_FALLBACK_BOOST_GHZ.get(capability, 2.0)
    if device_index is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(device_index),
                    "--query-gpu=clocks.default_applications.graphics,clocks.max.sm",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            vals = [float(x.strip()) for x in out.split(",") if x.strip().replace(".", "", 1).isdigit()]
            if vals:
                # Prefer default boost clock when available; cap max.sm (often OC ceiling)
                mhz = vals[0] if vals[0] <= 3000 else min(vals[0] * 0.80, 2600.0)
                if 800.0 <= mhz <= 3000.0:
                    boost_ghz = mhz / 1000.0
        except Exception:
            pass
    est = sm_count * 512.0 * boost_ghz / 1000.0
    return round(est, 1), f"formula:{sm_count}SM@{boost_ghz:.2f}GHz"


# ---------------------------------------------------------------------------
# Zero-Autotune Vectorized Triton 16-bit -> FP32 GEMM Kernel
# ---------------------------------------------------------------------------

@_triton_jit
def _unlocked_fp32_gemm_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    LAYOUT: tl.constexpr,   # 0=NT (A row, B col), 1=NN (A row, B row), 2=TN (A col, B row)
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Modulo-wrap M/N indices for safe unmasked GMEM loads; store masks rm < M & rn < N.
    offs_m = (pid_m * BM + tl.arange(0, BM)) % M
    offs_n = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.arange(0, BK)

    if LAYOUT == 0:  # NT: A(M,K) row-major, B(K,N) col-major (W stored as (N,K) row-major)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BK), BK)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] + offs_n[None, :] * stride_bn
        step_a = BK
        step_b = BK
    elif LAYOUT == 1:  # NN: A(M,K) row-major, B(K,N) row-major
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BK), BK)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BN), BN)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]
        step_a = BK
        step_b = BK * stride_bk
    else:  # TN: A(M,K) col-major (dY.T: N x M_tok), B(K,N) row-major (X: M_tok x K_in)
        offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BM), BM)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BN), BN)
        a_ptrs = a_ptr + offs_m[:, None] + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]
        step_a = BK * stride_ak
        step_b = BK * stride_bk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_full_k = K // BK
    for _ in range(0, num_full_k):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += step_a
        b_ptrs += step_b

    if not EVEN_K:
        rem = K - num_full_k * BK
        if rem > 0:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < rem, other=0.0)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


_DEV_META_CACHE: dict[int, tuple[tuple[int, int], int]] = {}


def _device_meta(device_index: int) -> tuple[tuple[int, int], int]:
    meta = _DEV_META_CACHE.get(device_index)
    if meta is None:
        props = torch.cuda.get_device_properties(device_index)
        meta = ((props.major, props.minor), props.multi_processor_count)
        _DEV_META_CACHE[device_index] = meta
    return meta


def _wave_efficiency(tiles: int, sm_count: int) -> float:
    waves = (tiles + sm_count - 1) // sm_count
    return tiles / float(waves * sm_count)


def _select_tile_cfg(
    M: int,
    N: int,
    K: int,
    layout: int,
    capability: tuple[int, int],
    sm_count: int,
) -> tuple[int, int, int, int, int]:
    """Deterministic zero-autotune (BM, BN, BK, num_warps, num_stages) selector."""
    if capability == (7, 5):
        # Turing has 64 KB max SMEM/SM and no cp.async.
        tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
        if tiles_128 >= sm_count:
            return (128, 128, 32, 4, 2)
        return (64, 128, 32, 4, 2)

    # Ampere (SM 8.6) & Ada Lovelace (SM 8.9): 100 KB SMEM/SM + cp.async.
    if layout == 0:  # NT (fwd)
        tiles_big = ((M + 127) // 128) * ((N + 255) // 256)
        if tiles_big >= sm_count and (M % 128 == 0 or _wave_efficiency(tiles_big, sm_count) >= 0.85):
            return (128, 256, 64, 8, 3)
        return (128, 128, 32, 4, 4) if M % 128 != 0 else (128, 128, 64, 4, 4)

    if layout == 1:  # NN (bwd dX)
        tiles_big = ((M + 255) // 256) * ((N + 127) // 128)
        if tiles_big >= sm_count and (M % 256 == 0 or _wave_efficiency(tiles_big, sm_count) >= 0.82):
            return (256, 128, 64, 8, 3)
        return (128, 128, 32, 4, 4) if M % 128 != 0 else (128, 128, 64, 4, 4)

    # TN (bwd dW): M=N_out, N=K_in are usually multiples of 64/128.
    tiles_128x256 = ((M + 127) // 128) * ((N + 255) // 256)
    tiles_256x128 = ((M + 255) // 256) * ((N + 127) // 128)
    if K % 64 != 0 and tiles_256x128 >= sm_count:
        return (256, 128, 64, 8, 3)
    if tiles_128x256 >= sm_count and _wave_efficiency(tiles_128x256, sm_count) >= _wave_efficiency(tiles_256x128, sm_count):
        return (128, 256, 64, 8, 3)
    if tiles_256x128 >= sm_count:
        return (256, 128, 64, 8, 3)
    return (128, 128, 64, 4, 4)


def _launch_unlocked_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    layout: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch vectorized Triton 16-bit -> FP32 GEMM.

    Layouts:
      - ``layout=0`` (NT): ``a`` (M, K) contiguous, ``b`` is ``weight.T`` where ``weight`` (N, K) contiguous
      - ``layout=1`` (NN): ``a`` (M, K) contiguous, ``b`` (K, N) contiguous
      - ``layout=2`` (TN): ``a`` is ``dy.T`` where ``dy`` (K, M) contiguous, ``b`` (K, N) contiguous
    """
    M, K = a.shape
    _, N = b.shape
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    capability, sm_count = _device_meta(dev_idx)
    BM, BN, BK, nw, ns = _select_tile_cfg(M, N, K, layout, capability, sm_count)

    with torch.cuda.device(dev_idx):
        # Ensure expected contiguity for the chosen layout so cp.async vectorizes cleanly.
        if layout == 0:
            if a.stride(1) != 1:
                a = a.contiguous()
            if b.stride(0) != 1:
                b = b.t().contiguous().t()
        elif layout == 1:
            if a.stride(1) != 1:
                a = a.contiguous()
            if b.stride(1) != 1:
                b = b.contiguous()
        else:  # layout == 2 (TN)
            if a.stride(0) != 1:
                a = a.t().contiguous().t()
            if b.stride(1) != 1:
                b = b.contiguous()

        # Alignment requirement for vectorized tl.max_contiguous loads:
        # NT: K % 8 == 0; NN: K % 8 == 0 and N % 8 == 0; TN: M % 8 == 0 and N % 8 == 0.
        aligned = (
            (layout == 0 and K % 8 == 0)
            or (layout == 1 and K % 8 == 0 and N % 8 == 0)
            or (layout == 2 and M % 8 == 0 and N % 8 == 0)
        )
        if not aligned:
            out = torch.mm(a, b)
            if bias is not None:
                out = out + bias
            return out

        has_bias = bias is not None
        if has_bias and not bias.is_contiguous():
            bias = bias.contiguous()

        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _unlocked_fp32_gemm_kernel[grid](
            a, b, bias if has_bias else c, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            LAYOUT=layout,
            HAS_BIAS=has_bias,
            EVEN_K=(K % BK == 0),
            BM=BM, BN=BN, BK=BK, GM=8,
            num_warps=nw,
            num_stages=ns,
        )
    return c


# ---------------------------------------------------------------------------
# torch.library.custom_op + Autograd (torch.compile dynamic=True safe!)
# ---------------------------------------------------------------------------

_ORIG_F_LINEAR: Callable = F.linear


@torch.library.custom_op("bluflow::unlocked_fp32_mm", mutates_args=())
def _unlocked_fp32_mm_op(a: torch.Tensor, b: torch.Tensor, layout: int) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape
    if M < _MIN_M or N < _MIN_N or K < _MIN_K or (M * N * K) < _MIN_MNK:
        return torch.mm(a, b)
    return _launch_unlocked_mm(a, b, layout, bias=None)


@_unlocked_fp32_mm_op.register_fake
def _unlocked_fp32_mm_fake(a: torch.Tensor, b: torch.Tensor, layout: int) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]))


@torch.library.custom_op("bluflow::unlocked_fp32_linear_fwd", mutates_args=())
def _unlocked_fp32_linear_fwd_op(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    M, K = x_2d.shape
    N = weight.shape[0]
    if M < _MIN_M or N < _MIN_N or K < _MIN_K or (M * N * K) < _MIN_MNK:
        return _ORIG_F_LINEAR(x_2d, weight, bias)
    return _launch_unlocked_mm(x_2d, weight.t(), 0, bias=bias)


@_unlocked_fp32_linear_fwd_op.register_fake
def _unlocked_fp32_linear_fwd_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.shape[0], weight.shape[0]))


def _setup_linear_ctx(ctx, inputs, output):
    x_2d, weight, bias = inputs
    ctx.save_x = bool(weight.requires_grad)
    ctx.save_w = bool(x_2d.requires_grad)
    ctx.has_bias = bias is not None
    # Only save x_2d when weight actually needs gradients (zero activation overhead on frozen LoRA bases!)
    ctx.save_for_backward(
        x_2d if ctx.save_x else None,
        weight if ctx.save_w else None,
    )


def _linear_backward(ctx, grad_output: torch.Tensor):
    x_2d, weight = ctx.saved_tensors
    go = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    grad_x = None
    grad_w = None
    grad_b = None
    if ctx.needs_input_grad[0] and weight is not None:
        grad_x = _unlocked_fp32_mm_op(go, weight, 1)
    if ctx.needs_input_grad[1] and x_2d is not None:
        grad_w = _unlocked_fp32_mm_op(go.t(), x_2d, 2)
    if ctx.has_bias and ctx.needs_input_grad[2]:
        grad_b = go.sum(dim=0, dtype=torch.float32).to(go.dtype)
    return grad_x, grad_w, grad_b


_unlocked_fp32_linear_fwd_op.register_autograd(
    _linear_backward, setup_context=_setup_linear_ctx
)


# ---------------------------------------------------------------------------
# Probe & Runtime Dispatch State
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnlockProbeResult:
    device_index: int
    gpu_name: str
    capability: tuple[int, int]
    sm_count: int
    dtype: torch.dtype
    triton_tflops: float
    cublas_tflops: float
    expected_locked_tflops: float
    expected_source: str
    speedup_vs_cublas: float
    speedup_vs_expected: float
    fp32_accum_verified: bool
    enabled: bool
    reason: str

    def summary_line(self) -> str:
        cc = f"sm{self.capability[0]}{self.capability[1]}"
        dt = "BF16" if self.dtype == torch.bfloat16 else "FP16"
        pct = (self.speedup_vs_cublas - 1.0) * 100.0
        sign = "+" if pct >= 0 else ""
        status = "UNLOCKED -> custom Triton linear enabled" if self.enabled else f"using cuBLAS ({self.reason})"
        return (
            f"tensor   {self.gpu_name} ({cc}, {dt}->FP32): "
            f"Triton {self.triton_tflops:.1f} vs cuBLAS {self.cublas_tflops:.1f} TFLOPS "
            f"({sign}{pct:.1f}%, stock {self.expected_locked_tflops:.1f} TF) — {status}"
        )


_PROBE_CACHE: dict[tuple[int, torch.dtype], UnlockProbeResult] = {}
_ENABLED_DTYPES_BY_DEVICE: dict[int, set[torch.dtype]] = {}
_PATCHED = False
_SDNQ_TENSOR_TYPES: tuple[type, ...] = ()
_CUSTOM_MM_NN_OVERRIDE: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None


def _refresh_sdnq_tensor_types() -> tuple[type, ...]:
    global _SDNQ_TENSOR_TYPES
    if _SDNQ_TENSOR_TYPES:
        return _SDNQ_TENSOR_TYPES
    types: list[type] = []
    try:
        from sdnq.training.tensor import SDNQTensor
        types.append(SDNQTensor)
    except Exception:
        pass
    try:
        from sdnq.dequantizer import SDNQTensor as _SDNQInferenceTensor
        if _SDNQInferenceTensor not in types:
            types.append(_SDNQInferenceTensor)
    except Exception:
        pass
    _SDNQ_TENSOR_TYPES = tuple(types)
    return _SDNQ_TENSOR_TYPES


def _verify_triton_fp32_accum(device: torch.device, dtype: torch.dtype) -> bool:
    """Numerically verify Triton kernel accumulates in FP32 (not 16-bit)."""
    K = 4096
    # Row 0: [2048.0, 0.25, 0.25, ...] -> exact FP32 sum = 3071.75; 16-bit accum stalls at 2048.0.
    a = torch.full((128, K), 0.25, device=device, dtype=dtype)
    a[:, 0] = 2048.0
    w = torch.ones((128, K), device=device, dtype=dtype)
    out = _launch_unlocked_mm(a, w.t(), 0, bias=None)
    got = float(out[0, 0].item())
    expected = 2048.0 + (K - 1) * 0.25
    return abs(got - expected) <= 32.0


def _time_cuda_ms(fn: Callable[[], object], warmup: int, iters: int, device_index: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device_index)
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize(device_index)
    return t0.elapsed_time(t1) / iters


def probe_fp32_accum_unlock(
    device: torch.device | int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    force_reprobe: bool = False,
) -> UnlockProbeResult:
    """Measure Triton vs cuBLAS 16-bit->FP32 TFLOPS on ``device`` and decide unlock status."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return UnlockProbeResult(
            device_index=-1, gpu_name="CPU", capability=(0, 0), sm_count=0,
            dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
            expected_locked_tflops=0.0, expected_source="none",
            speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
            fp32_accum_verified=False, enabled=False, reason="non-CUDA device",
        )

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (dev_idx, dtype)
    if not force_reprobe and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    props = torch.cuda.get_device_properties(dev_idx)
    cap = (props.major, props.minor)
    sm_count = props.multi_processor_count
    gpu_name = props.name
    _DEV_META_CACHE[dev_idx] = (cap, sm_count)

    flag = os.environ.get("BLUFLOW_UNLOCKED_LINEAR", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        res = UnlockProbeResult(
            device_index=dev_idx, gpu_name=gpu_name, capability=cap, sm_count=sm_count,
            dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
            expected_locked_tflops=0.0, expected_source="skipped",
            speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
            fp32_accum_verified=False, enabled=False,
            reason="disabled via BLUFLOW_UNLOCKED_LINEAR=0",
        )
        _PROBE_CACHE[cache_key] = res
        return res

    supported_dtypes = SUPPORTED_CAPABILITIES.get(cap, ())
    if not _HAS_TRITON or dtype not in supported_dtypes:
        reason = "Triton unavailable" if not _HAS_TRITON else f"unsupported arch sm{cap[0]}{cap[1]} for {dtype}"
        res = UnlockProbeResult(
            device_index=dev_idx, gpu_name=gpu_name, capability=cap, sm_count=sm_count,
            dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
            expected_locked_tflops=0.0, expected_source="skipped",
            speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
            fp32_accum_verified=False, enabled=False, reason=reason,
        )
        _PROBE_CACHE[cache_key] = res
        return res

    force_on = flag in ("1", "true", "on", "yes", "force")
    norm_gpu = gpu_name.upper()
    # Datacenter/workstation GPUs (e.g. Colab Tesla T4, L4, L40, Quadro, RTX A-series)
    # do not use the consumer GeForce unlock path; skip probing them unless forced so we
    # never waste startup time, nvidia-smi subprocesses, Triton compilation, or VRAM on e.g. Colab T4.
    is_non_geforce_server = (
        "GEFORCE" not in norm_gpu
        and any(tok in norm_gpu for tok in ("TESLA", "T4", "QUADRO", "RTX A", " L4", "L40", "A10", "A16", "A40", "A100", "H100"))
    )
    if is_non_geforce_server and not force_on:
        res = UnlockProbeResult(
            device_index=dev_idx, gpu_name=gpu_name, capability=cap, sm_count=sm_count,
            dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
            expected_locked_tflops=0.0, expected_source="skipped",
            speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
            fp32_accum_verified=False, enabled=False,
            reason="non-GeForce datacenter/workstation GPU (skipped)",
        )
        _PROBE_CACHE[cache_key] = res
        return res

    expected_tf, expected_src = lookup_expected_locked_tflops(
        gpu_name, sm_count, cap, device_index=dev_idx
    )

    try:
        with torch.cuda.device(dev_idx), torch.no_grad():
            fp32_ok = _verify_triton_fp32_accum(torch.device("cuda", dev_idx), dtype)
            if not fp32_ok:
                res = UnlockProbeResult(
                    device_index=dev_idx, gpu_name=gpu_name, capability=cap, sm_count=sm_count,
                    dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
                    expected_locked_tflops=expected_tf, expected_source=expected_src,
                    speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
                    fp32_accum_verified=False, enabled=False,
                    reason="FP32 accumulation verification failed",
                )
                _PROBE_CACHE[cache_key] = res
                return res

            # Probe representative DiT shapes: fwd (NT) + bwd dX (NN).
            # Size scales down gently on smaller GPUs so probe always finishes in ~30-60 ms.
            m_probe = 4096 if sm_count >= 48 else 2048
            probe_dev = torch.device("cuda", dev_idx)
            x = torch.randn((m_probe, 2048), device=probe_dev, dtype=dtype)
            w = torch.randn((8192, 2048), device=probe_dev, dtype=dtype)
            dy = torch.randn((m_probe, 8192), device=probe_dev, dtype=dtype)

            flops_one = 2.0 * m_probe * 8192 * 2048
            total_flops = 2.0 * flops_one

            iters = 12 if sm_count >= 64 else 8
            warmup = 4
            # Ensure cuBLAS runs standard FP32 accumulation (never reduced FP16 MMA accum)
            prev_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = False
            try:
                cb_ms = _time_cuda_ms(
                    lambda: (_ORIG_F_LINEAR(x, w), torch.mm(dy, w)),
                    warmup=warmup, iters=iters, device_index=dev_idx,
                )
                tr_ms = _time_cuda_ms(
                    lambda: (_launch_unlocked_mm(x, w.t(), 0), _launch_unlocked_mm(dy, w, 1)),
                    warmup=warmup, iters=iters, device_index=dev_idx,
                )
            finally:
                if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                del x, w, dy
                torch.cuda.empty_cache()
    except Exception as exc:
        torch.cuda.empty_cache()
        res = UnlockProbeResult(
            device_index=dev_idx, gpu_name=gpu_name, capability=cap, sm_count=sm_count,
            dtype=dtype, triton_tflops=0.0, cublas_tflops=0.0,
            expected_locked_tflops=expected_tf, expected_source=expected_src,
            speedup_vs_cublas=1.0, speedup_vs_expected=0.0,
            fp32_accum_verified=False, enabled=False,
            reason=f"probe failed ({type(exc).__name__}: {exc}); falling back to cuBLAS",
        )
        _PROBE_CACHE[cache_key] = res
        return res

    cublas_tf = (total_flops / (cb_ms * 1e-3)) / 1e12
    triton_tf = (total_flops / (tr_ms * 1e-3)) / 1e12
    speedup_cb = triton_tf / max(cublas_tf, 1e-6)
    speedup_exp = triton_tf / max(expected_tf, 1e-6) if expected_tf > 0 else 0.0

    if force_on:
        enabled = True
        reason = "forced via BLUFLOW_UNLOCKED_LINEAR=1"
    elif speedup_cb >= min_speedup:
        enabled = True
        reason = f"+{(speedup_cb - 1.0) * 100.0:.1f}% >= +{(min_speedup - 1.0) * 100.0:.0f}% threshold"
    else:
        enabled = False
        reason = f"speedup {speedup_cb:.2f}x < {min_speedup:.2f}x threshold"

    res = UnlockProbeResult(
        device_index=dev_idx,
        gpu_name=gpu_name,
        capability=cap,
        sm_count=sm_count,
        dtype=dtype,
        triton_tflops=triton_tf,
        cublas_tflops=cublas_tf,
        expected_locked_tflops=expected_tf,
        expected_source=expected_src,
        speedup_vs_cublas=speedup_cb,
        speedup_vs_expected=speedup_exp,
        fp32_accum_verified=True,
        enabled=enabled,
        reason=reason,
    )
    _PROBE_CACHE[cache_key] = res
    return res


def unlocked_linear_active(device: torch.device, dtype: torch.dtype) -> bool:
    if not _PATCHED or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return dtype in _ENABLED_DTYPES_BY_DEVICE.get(idx, ())


def unlocked_mm_nn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fast NN matmul helper (e.g. for SDNQ frozen storage-mode backward ``dX = dY @ W``)."""
    custom_mm = _CUSTOM_MM_NN_OVERRIDE
    if custom_mm is not None:
        return custom_mm(a, b)
    if (
        _PATCHED
        and a.is_cuda
        and b.is_cuda
        and a.dtype == b.dtype
        and a.ndim == 2
        and b.ndim == 2
        and unlocked_linear_active(a.device, a.dtype)
        and b.shape[0] >= _MIN_K
        and b.shape[1] >= _MIN_N
    ):
        sdnq_types = _SDNQ_TENSOR_TYPES
        if not (sdnq_types and (isinstance(a, sdnq_types) or isinstance(b, sdnq_types))):
            return _unlocked_fp32_mm_op(a, b, 1)
    return torch.mm(a, b)


def _unlocked_f_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        input.is_cuda
        and weight.is_cuda
        and input.dtype == weight.dtype
        and input.ndim >= 2
        and weight.ndim == 2
        and (bias is None or (bias.is_cuda and bias.dtype == input.dtype))
    ):
        dev_idx = input.device.index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        if input.dtype in _ENABLED_DTYPES_BY_DEVICE.get(dev_idx, ()):
            sdnq_types = _SDNQ_TENSOR_TYPES
            if not (sdnq_types and (isinstance(weight, sdnq_types) or isinstance(input, sdnq_types))):
                N, K = weight.shape
                if N >= _MIN_N and K >= _MIN_K:
                    in_shape = input.shape
                    x_2d = input.reshape(-1, K)
                    # Static check in eager mode; dynamic/symbolic M checks inside the custom op.
                    if not torch.compiler.is_compiling():
                        M = x_2d.shape[0]
                        if M < _MIN_M or (M * N * K) < _MIN_MNK:
                            return _ORIG_F_LINEAR(input, weight, bias)
                    out_2d = _unlocked_fp32_linear_fwd_op(x_2d, weight, bias)
                    return out_2d.reshape(*in_shape[:-1], N)
    return _ORIG_F_LINEAR(input, weight, bias)


def install_unlocked_fp32_linear(
    device: torch.device | int,
    dtypes: Optional[tuple[torch.dtype, ...]] = None,
    *,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    printer: Optional[Callable[[str], None]] = None,
) -> list[UnlockProbeResult]:
    """Probe ``device`` and install the custom Triton ``F.linear`` hook if unlocked (>= +40%)."""
    global _PATCHED
    from .custom_kernels import is_builtin_disabled

    if is_builtin_disabled("unlocked_fp32_linear"):
        return []
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return []
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cap, _ = _device_meta(dev_idx)
    supported = SUPPORTED_CAPABILITIES.get(cap, ())
    if not supported:
        return []
    target_dtypes = tuple(dt for dt in (dtypes or supported) if dt in supported)
    if not target_dtypes:
        return []

    _refresh_sdnq_tensor_types()
    results: list[UnlockProbeResult] = []
    enabled_set = _ENABLED_DTYPES_BY_DEVICE.setdefault(dev_idx, set())
    for dt in target_dtypes:
        res = probe_fp32_accum_unlock(dev_idx, dt, min_speedup=min_speedup)
        results.append(res)
        if res.enabled:
            enabled_set.add(dt)
        else:
            enabled_set.discard(dt)
        if printer is not None:
            printer(res.summary_line())

    if any(enabled_set for enabled_set in _ENABLED_DTYPES_BY_DEVICE.values()):
        if not _PATCHED:
            F.linear = _unlocked_f_linear
            _PATCHED = True
    return results


def uninstall_unlocked_fp32_linear() -> None:
    """Restore original ``torch.nn.functional.linear`` and clear per-device active sets."""
    global _PATCHED
    F.linear = _ORIG_F_LINEAR
    _PATCHED = False
    _ENABLED_DTYPES_BY_DEVICE.clear()
