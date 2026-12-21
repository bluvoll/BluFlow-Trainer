"""Tests for universal Turing/Ampere/Ada unlocked FP32-accumulate Triton Linear."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from trainer.training import unlocked_fp32_linear as ufl


# ---------------------------------------------------------------------------
# 1. Pure-CPU reference table, capability gating, and tile-selector tests
# ---------------------------------------------------------------------------

def test_expected_locked_tflops_table_lookup():
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090", 128, (8, 9)) == (165.2, "table:RTX 4090")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090 D", 114, (8, 9)) == (147.1, "table:RTX 4090 D")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4070 Ti SUPER", 66, (8, 9)) == (88.2, "table:RTX 4070 Ti SUPER")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4070 Ti", 60, (8, 9)) == (80.2, "table:RTX 4070 Ti")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4070", 46, (8, 9)) == (58.3, "table:RTX 4070")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3090 Ti", 84, (8, 6)) == (80.0, "table:RTX 3090 Ti")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3090", 82, (8, 6)) == (71.2, "table:RTX 3090")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3080", 70, (8, 6)) == (61.3, "table:RTX 3080 12GB")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3080", 68, (8, 6)) == (59.5, "table:RTX 3080")
    assert ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 2080 Ti", 68, (7, 5)) == (53.8, "table:RTX 2080 Ti")

    # Mobile / laptop GPU must bypass desktop table and use SM-count formula
    tf, src = ufl.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090 Laptop GPU", 76, (8, 9))
    assert src.startswith("formula:76SM@")
    assert tf < 130.0


def test_supported_capabilities_and_turing_smem_safety():
    assert ufl.SUPPORTED_CAPABILITIES[(7, 5)] == (torch.float16,)
    assert ufl.SUPPORTED_CAPABILITIES[(8, 6)] == (torch.bfloat16, torch.float16)
    assert ufl.SUPPORTED_CAPABILITIES[(8, 9)] == (torch.bfloat16, torch.float16)
    assert (8, 0) not in ufl.SUPPORTED_CAPABILITIES
    assert (9, 0) not in ufl.SUPPORTED_CAPABILITIES

    # Turing SM 7.5 must stay within 64 KB SMEM (num_stages <= 2, BK == 32)
    for layout in (0, 1, 2):
        bm, bn, bk, nw, ns = ufl._select_tile_cfg(4096, 4096, 2048, layout, (7, 5), 68)
        assert bk == 32 and ns <= 2
        assert (bm + bn) * bk * 2 * ns <= 65536


def test_probe_disabled_via_env_and_cpu(monkeypatch):
    res_cpu = ufl.probe_fp32_accum_unlock(torch.device("cpu"), torch.bfloat16)
    assert not res_cpu.enabled

    if torch.cuda.is_available():
        monkeypatch.setenv("BLUFLOW_UNLOCKED_LINEAR", "0")
        res = ufl.probe_fp32_accum_unlock(0, torch.bfloat16, force_reprobe=True)
        assert not res.enabled
        assert "BLUFLOW_UNLOCKED_LINEAR=0" in res.reason
        ufl._PROBE_CACHE.pop((0, torch.bfloat16), None)


# ---------------------------------------------------------------------------
# 2. CUDA Kernel Parity, Dynamic torch.compile, Checkpoint, LoRA, SDNQ tests
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def unlocked_hook():
    """Force-install custom Triton linear on current CUDA device for test isolation."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda")
    dev_idx = torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(dev_idx)
    if cap not in ufl.SUPPORTED_CAPABILITIES:
        pytest.skip(f"Unsupported arch {cap}")
    prev_env = os.environ.get("BLUFLOW_UNLOCKED_LINEAR")
    os.environ["BLUFLOW_UNLOCKED_LINEAR"] = "1"
    ufl._PROBE_CACHE.clear()
    ufl.uninstall_unlocked_fp32_linear()
    results = ufl.install_unlocked_fp32_linear(dev, dtypes=ufl.SUPPORTED_CAPABILITIES[cap])
    assert all(r.enabled and r.fp32_accum_verified for r in results)
    yield dev, cap
    ufl.uninstall_unlocked_fp32_linear()
    ufl._PROBE_CACHE.clear()
    if prev_env is None:
        os.environ.pop("BLUFLOW_UNLOCKED_LINEAR", None)
    else:
        os.environ["BLUFLOW_UNLOCKED_LINEAR"] = prev_env


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape,has_bias",
    [
        ((512, 1024), False),
        ((2048, 2048), True),
        ((4731, 2048), True),     # odd packed M (unaligned for both NT/NN M and TN K!)
        ((2, 317, 1024), False),  # 3D [B, S, K] odd token count
        ((32, 1024), True),       # small M -> falls back to cuBLAS cleanly
    ],
)
def test_unlocked_linear_fwd_bwd_parity(unlocked_hook, dtype, shape, has_bias):
    dev, cap = unlocked_hook
    if dtype not in ufl.SUPPORTED_CAPABILITIES[cap]:
        pytest.skip(f"{dtype} unsupported on {cap}")
    N = 2048
    K = shape[-1]
    torch.manual_seed(0)
    x_base = torch.randn(shape, device=dev, dtype=dtype) * 0.25
    w_base = torch.randn((N, K), device=dev, dtype=dtype) * 0.25
    b_base = torch.randn((N,), device=dev, dtype=dtype) * 0.25 if has_bias else None
    go = torch.randn((*shape[:-1], N), device=dev, dtype=dtype) * 0.25

    # Reference with original F.linear
    x_ref = x_base.clone().detach().requires_grad_(True)
    w_ref = w_base.clone().detach().requires_grad_(True)
    b_ref = b_base.clone().detach().requires_grad_(True) if has_bias else None
    y_ref = ufl._ORIG_F_LINEAR(x_ref, w_ref, b_ref)
    y_ref.backward(go)

    # Unlocked Triton F.linear
    x_u = x_base.clone().detach().requires_grad_(True)
    w_u = w_base.clone().detach().requires_grad_(True)
    b_u = b_base.clone().detach().requires_grad_(True) if has_bias else None
    y_u = F.linear(x_u, w_u, b_u)
    y_u.backward(go)

    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    for name, a, b in [("y", y_u, y_ref), ("dx", x_u.grad, x_ref.grad), ("dw", w_u.grad, w_ref.grad)]:
        rel = (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-6)
        assert rel < tol, f"{name} parity failed ({dtype}, {shape}): rel={rel:.4e}"
    if has_bias:
        rel_b = (b_u.grad.float() - b_ref.grad.float()).norm().item() / max(b_ref.grad.float().norm().item(), 1e-6)
        assert rel_b < tol, f"db parity failed: rel={rel_b:.4e}"


@requires_cuda
def test_unlocked_linear_frozen_weight_lora_pattern(unlocked_hook):
    """Frozen base weight + trainable LoRA A/B (rank 16) produces exact gradients."""
    dev, cap = unlocked_hook
    dtype = torch.bfloat16 if torch.bfloat16 in ufl.SUPPORTED_CAPABILITIES[cap] else torch.float16
    torch.manual_seed(1)
    M, K, N, R = 1024, 1024, 2048, 16
    base_w = torch.randn((N, K), device=dev, dtype=dtype) * 0.1
    lora_a = nn.Parameter(torch.randn((R, K), device=dev, dtype=dtype) * 0.1)
    lora_b = nn.Parameter(torch.randn((N, R), device=dev, dtype=dtype) * 0.1)
    x = torch.randn((M, K), device=dev, dtype=dtype, requires_grad=True)
    go = torch.randn((M, N), device=dev, dtype=dtype)

    y = F.linear(x, base_w) + F.linear(F.linear(x, lora_a), lora_b)
    y.backward(go)

    x_ref = x.detach().clone().requires_grad_(True)
    la_ref = lora_a.detach().clone().requires_grad_(True)
    lb_ref = lora_b.detach().clone().requires_grad_(True)
    y_ref = ufl._ORIG_F_LINEAR(x_ref, base_w) + ufl._ORIG_F_LINEAR(ufl._ORIG_F_LINEAR(x_ref, la_ref), lb_ref)
    y_ref.backward(go)

    for a, b in [(y, y_ref), (x.grad, x_ref.grad), (lora_a.grad, la_ref.grad), (lora_b.grad, lb_ref.grad)]:
        rel = (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-6)
        assert rel < 1e-2


@requires_cuda
def test_unlocked_linear_torch_compile_dynamic_and_checkpoint(unlocked_hook):
    """Verify zero-error tracing under torch.compile(dynamic=True) + gradient checkpointing."""
    dev, cap = unlocked_hook
    dtype = torch.bfloat16 if torch.bfloat16 in ufl.SUPPORTED_CAPABILITIES[cap] else torch.float16

    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(1024, 2048, bias=True, device=dev, dtype=dtype)
            self.fc2 = nn.Linear(2048, 1024, bias=False, device=dev, dtype=dtype)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    block = MiniBlock()
    compiled = torch.compile(block, mode="default", dynamic=True)

    # Multiple varying packed M sizes (aligned + odd + tiny fallback)
    for M in (1024, 1537, 64):
        x = torch.randn((M, 1024), device=dev, dtype=dtype, requires_grad=True)
        for p in block.parameters():
            p.grad = None
        y = checkpoint(compiled, x, use_reentrant=False)
        y.sum().backward()
        assert torch.isfinite(y).all()
        assert torch.isfinite(x.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())


@requires_cuda
def test_unlocked_linear_does_not_intercept_sdnq_tensor(unlocked_hook):
    """SDNQTensor weights must bypass _unlocked_f_linear cleanly."""
    dev, cap = unlocked_hook
    if torch.bfloat16 not in ufl.SUPPORTED_CAPABILITIES[cap]:
        pytest.skip("BF16 required")
    pytest.importorskip("sdnq")
    from trainer.training.quant import QuantConfig, quantize_module

    mod = nn.Sequential(nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16))
    qcfg = QuantConfig(preset="custom", backend="sdnq", mode="frozen", weights_dtype="uint8", use_quantized_matmul=False)
    mod = quantize_module(mod, qcfg, dev, torch.bfloat16, use_qmm=False)
    x = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = mod(x)
    y.sum().backward()
    assert torch.isfinite(y).all()
    assert torch.isfinite(x.grad).all()

    # Also verify SDNQ training-mode SDNQTensor weights bypass _unlocked_f_linear cleanly
    mod_tr = nn.Sequential(nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16))
    qcfg_tr = QuantConfig(preset="custom", backend="sdnq", mode="training", weights_dtype="int8", use_quantized_matmul=True, use_stochastic_rounding=True)
    mod_tr = quantize_module(mod_tr, qcfg_tr, dev, torch.bfloat16, use_qmm=True)
    x2 = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y2 = mod_tr(x2)
    y2.sum().backward()
    assert torch.isfinite(y2).all()
    assert torch.isfinite(x2.grad).all()


@requires_cuda
def test_unlocked_probe_threshold_behavior():
    """Verify probe returns valid telemetry and respects high min_speedup threshold."""
    dev_idx = torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(dev_idx)
    if cap not in ufl.SUPPORTED_CAPABILITIES:
        pytest.skip(f"Unsupported arch {cap}")
    dt = ufl.SUPPORTED_CAPABILITIES[cap][0]
    res_strict = ufl.probe_fp32_accum_unlock(dev_idx, dt, min_speedup=10.0, force_reprobe=True)
    assert res_strict.fp32_accum_verified
    assert res_strict.triton_tflops > 0
    assert res_strict.cublas_tflops > 0
    assert not res_strict.enabled
    ufl._PROBE_CACHE.pop((dev_idx, dt), None)
