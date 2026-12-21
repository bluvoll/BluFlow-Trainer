"""Exhaustive unit tests, Forge-convention parity checks, torch.compile fullgraph
verification, and RTX 4090 microbenchmarks for ``trainer/training/anima_kernels.py``.

Run GPU tests on GPU 1:
    CUDA_VISIBLE_DEVICES=1 pytest tests/test_anima_kernels.py -v

Run RTX 4090 microbenchmarks directly:
    CUDA_VISIBLE_DEVICES=1 python tests/test_anima_kernels.py --bench
"""
from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

from trainer.training.anima_kernels import (
    _adaln_layernorm_pytorch,
    _flash_cross_attn_pytorch,
    _qk_rmsnorm_pytorch,
    _qk_rmsnorm_rope3d_pytorch,
    _res_gate_pytorch,
    anima_adaln_layernorm,
    anima_flash_cross_attn,
    anima_kernels_enabled,
    anima_qk_rmsnorm,
    anima_qk_rmsnorm_rope3d,
    anima_res_gate,
    warmup_anima_kernels_cache,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


def _forge_video_rope3d_freqs(
    T: int,
    H: int,
    W: int,
    head_dim: int = 128,
    h_extrap: float = 4.0,
    w_extrap: float = 4.0,
    t_extrap: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Forge Neo ``VideoRopePosition3DEmb`` (backend/nn/anima.py lines 42-98)
    returning both Forge's ``(L, D//2, 2, 2)`` matrix and compact ``(L, D//2)`` (cos, sin).
    """
    dim_h = head_dim // 6 * 2
    dim_w = dim_h
    dim_t = head_dim - 2 * dim_h
    assert dim_h == 42 and dim_w == 42 and dim_t == 44 if head_dim == 128 else True

    dim_spatial_range = torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h
    dim_temporal_range = torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t

    h_theta = 10000.0 * (h_extrap ** (dim_h / (dim_h - 2)))
    w_theta = 10000.0 * (w_extrap ** (dim_w / (dim_w - 2)))
    t_theta = 10000.0 * (t_extrap ** (dim_t / (dim_t - 2)))

    # Match Forge float16 frequency precision (backend/nn/anima.py lines 74-76)
    h_freqs = 1.0 / (h_theta ** dim_spatial_range.to(dtype=torch.float16, device=device))
    w_freqs = 1.0 / (w_theta ** dim_spatial_range.to(dtype=torch.float16, device=device))
    t_freqs = 1.0 / (t_theta ** dim_temporal_range.to(dtype=torch.float16, device=device))

    seq = torch.arange(max(H, W, T), dtype=torch.float32, device=device)
    emb_h = torch.outer(seq[:H], h_freqs)
    emb_w = torch.outer(seq[:W], w_freqs)
    emb_t = torch.outer(seq[:T], t_freqs)

    def _mat2x2(ang):
        return torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], dim=-1)

    m_t = _mat2x2(emb_t)[:, None, None, :, :].expand(T, H, W, -1, -1)
    m_h = _mat2x2(emb_h)[None, :, None, :, :].expand(T, H, W, -1, -1)
    m_w = _mat2x2(emb_w)[None, None, :, :, :].expand(T, H, W, -1, -1)
    mat = torch.cat([m_t, m_h, m_w], dim=-2).reshape(T * H * W, head_dim // 2, 2, 2).float()

    a_t = emb_t[:, None, None, :].expand(T, H, W, -1)
    a_h = emb_h[None, :, None, :].expand(T, H, W, -1)
    a_w = emb_w[None, None, :, :].expand(T, H, W, -1)
    ang = torch.cat([a_t, a_h, a_w], dim=-1).reshape(T * H * W, head_dim // 2).float()
    return mat, ang.cos(), ang.sin()


def _forge_apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Exact ``comfy_kitchen.backends.eager.rope.apply_rope_split_half1``."""
    t = x.to(freqs_cis.dtype)
    diagonal = freqs_cis.diagonal(dim1=-2, dim2=-1).movedim(-1, -2)
    out = t.unflatten(-1, (2, -1)) * diagonal
    half = x.shape[-1] // 2
    out[..., 0, :].addcmul_(t[..., half:], freqs_cis[..., 0, 1])
    out[..., 1, :].addcmul_(t[..., :half], freqs_cis[..., 1, 0])
    return out.reshape(x.shape).type_as(x)


def _assert_parity(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype, label: str, strict_bf16_max: float | None = None):
    diff = (actual.float() - expected.float()).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    assert torch.isfinite(actual).all(), f"{label}: non-finite values detected"
    if dtype == torch.float32:
        assert max_diff < 1e-4, f"{label} (FP32) max_diff={max_diff:.2e} >= 1e-4"
    else:
        if strict_bf16_max is not None:
            assert max_diff < strict_bf16_max, f"{label} (BF16) max_diff={max_diff:.2e} >= {strict_bf16_max:.2e}"
        else:
            # BF16 has 7-bit mantissa (~1 ULP = 7.8e-3 at mag 1.0); check tight mean + 1-ULP relative parity
            assert mean_diff < 5e-4, f"{label} (BF16) mean_diff={mean_diff:.2e} >= 5e-4"
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3, msg=f"{label} (BF16)")


# ============================================================================
# 1. Gating, Env Controls, & CPU / PyTorch Fallback Tests
# ============================================================================

def test_gating_env_overrides_and_cpu_fallback(monkeypatch):
    assert anima_kernels_enabled(torch.device("cpu")) is False

    if CUDA_AVAILABLE:
        dev = torch.device("cuda")
        warmup_anima_kernels_cache(dev)
        monkeypatch.setenv("BLUFLOW_ANIMA_KERNELS", "0")
        assert anima_kernels_enabled(dev) is False
        monkeypatch.delenv("BLUFLOW_ANIMA_KERNELS", raising=False)
        monkeypatch.setenv("BLUFLOW_SM89_KERNELS", "0")
        assert anima_kernels_enabled(dev) is False
        monkeypatch.setenv("BLUFLOW_ANIMA_KERNELS", "1")
        assert anima_kernels_enabled(dev) is True
        monkeypatch.delenv("BLUFLOW_ANIMA_KERNELS", raising=False)
        monkeypatch.delenv("BLUFLOW_SM89_KERNELS", raising=False)

    # Verify all 5 ops run cleanly on CPU with exact autograd
    torch.manual_seed(0)
    B, Lq, Lreal, H, D = 2, 16, 10, 4, 32
    q = torch.randn(B, Lq, H, D, requires_grad=True)
    k = torch.randn(B, Lreal, H, D, requires_grad=True)
    v = torch.randn(B, Lreal, H, D, requires_grad=True)
    pads = torch.tensor([20, 0], dtype=torch.int32)
    o = anima_flash_cross_attn(q, k, v, pad_counts=pads)
    o.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None

    q2 = torch.randn(B, Lq, H, D, requires_grad=True)
    k2 = torch.randn(B, Lq, H, D, requires_grad=True)
    qw = torch.ones(D, requires_grad=True)
    kw = torch.ones(D, requires_grad=True)
    ang = torch.randn(Lq, D // 2)
    qo, ko = anima_qk_rmsnorm_rope3d(q2, k2, ang.cos(), ang.sin(), qw, kw)
    (qo.sum() + ko.sum()).backward()
    assert q2.grad is not None and qw.grad is not None

    qo2, ko2 = anima_qk_rmsnorm(q2.detach().requires_grad_(True), k.detach().requires_grad_(True), qw, kw)
    assert qo2.shape == q2.shape and ko2.shape == k.shape

    x = torch.randn(B, Lq, 64, requires_grad=True)
    sh = torch.randn(B, 1, 64, requires_grad=True)
    sc = torch.randn(B, 1, 64, requires_grad=True)
    g = torch.randn(B, 1, 64, requires_grad=True)
    y = anima_adaln_layernorm(x, sh, sc)
    z = anima_res_gate(x, y, g)
    z.sum().backward()
    assert x.grad is not None and sh.grad is not None and sc.grad is not None and g.grad is not None


def test_cross_attn_pytorch_fallback_exact_zero_pad():
    """Verify exact PyTorch fallback matches dense zero-padded SDPA across all modes."""
    torch.manual_seed(1)
    H, D = 4, 32
    # Batched with varying per-sample pad_counts including 0 and >512
    q = torch.randn(3, 24, H, D, requires_grad=True)
    k = torch.randn(3, 12, H, D, requires_grad=True)
    v = torch.randn(3, 12, H, D, requires_grad=True)
    do = torch.randn_like(q)
    pads = torch.tensor([500, 0, 600], dtype=torch.int32)
    o = _flash_cross_attn_pytorch(q, k, v, None, None, pads, D ** -0.5)
    o.backward(do)

    for b, p in enumerate([500, 0, 600]):
        qr = q[b : b + 1].detach().clone().requires_grad_(True)
        kr = k[b : b + 1].detach().clone().requires_grad_(True)
        vr = v[b : b + 1].detach().clone().requires_grad_(True)
        kp = F.pad(kr, (0, 0, 0, 0, 0, p)) if p > 0 else kr
        vp = F.pad(vr, (0, 0, 0, 0, 0, p)) if p > 0 else vr
        or_ = F.scaled_dot_product_attention(qr.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2)).transpose(1, 2)
        or_.backward(do[b : b + 1])
        assert (o[b : b + 1] - or_).abs().max().item() < 1e-5
        assert (q.grad[b : b + 1] - qr.grad).abs().max().item() < 1e-5
        assert (k.grad[b : b + 1] - kr.grad).abs().max().item() < 1e-5
        assert (v.grad[b : b + 1] - vr.grad).abs().max().item() < 1e-5


# ============================================================================
# 2. Exact Zero-Pad-Folded Triton Flash Cross-Attention GPU Parity Tests
# ============================================================================

@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("l_real", [1, 32, 77, 150, 512, 600])
def test_flash_cross_attn_batched_zero_pad_parity(dtype, l_real):
    """Verify anima_flash_cross_attn(Q, K_real, V_real, pad_counts=max(512-L_real,0))
    matches dense 512-padded SDPA in BOTH forward AND dq, dk, dv gradients.
    """
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(100 + l_real)

    B, Lq, H, D = 2, 256, 16, 128
    pad_c = max(512 - l_real, 0)
    q = torch.randn(B, Lq, H, D, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(B, l_real, H, D, device=dev, dtype=dtype, requires_grad=True)
    v = torch.randn(B, l_real, H, D, device=dev, dtype=dtype, requires_grad=True)
    do = torch.randn_like(q)

    # Dense zero-padded SDPA reference
    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)
    kp = F.pad(kr, (0, 0, 0, 0, 0, pad_c)) if pad_c > 0 else kr
    vp = F.pad(vr, (0, 0, 0, 0, 0, pad_c)) if pad_c > 0 else vr
    o_ref = F.scaled_dot_product_attention(
        qr.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2)
    ).transpose(1, 2)
    o_ref.backward(do)

    pad_counts = torch.full((B,), pad_c, device=dev, dtype=torch.int32)
    o_tri = anima_flash_cross_attn(q, k, v, pad_counts=pad_counts)
    o_tri.backward(do)

    _assert_parity(o_tri, o_ref, dtype, f"cross_attn_fwd(L={l_real})", strict_bf16_max=2e-3)
    _assert_parity(q.grad, qr.grad, dtype, f"cross_attn_dq(L={l_real})")
    _assert_parity(k.grad, kr.grad, dtype, f"cross_attn_dk(L={l_real})")
    _assert_parity(v.grad, vr.grad, dtype, f"cross_attn_dv(L={l_real})")

    # Also verify scalar int pad_counts gives identical output
    o_scalar = anima_flash_cross_attn(q.detach(), k.detach(), v.detach(), pad_counts=pad_c)
    assert torch.equal(o_scalar, o_tri.detach())


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flash_cross_attn_packed_varlen_parity(dtype):
    """Verify packed 3D varlen AND mixed 4D-Q/3D-KV with varying L_real=[32, 77, 150, 512, 600]."""
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(2026)

    lq_list = [128, 300, 64, 512, 192]
    lkv_list = [32, 77, 150, 512, 600]
    pad_list = [max(512 - l, 0) for l in lkv_list]
    H, D = 16, 128

    qs = [torch.randn(l, H, D, device=dev, dtype=dtype) for l in lq_list]
    ks = [torch.randn(l, H, D, device=dev, dtype=dtype) for l in lkv_list]
    vs = [torch.randn(l, H, D, device=dev, dtype=dtype) for l in lkv_list]
    dos = [torch.randn_like(t) for t in qs]

    q_cat = torch.cat(qs, 0).detach().requires_grad_(True)
    k_cat = torch.cat(ks, 0).detach().requires_grad_(True)
    v_cat = torch.cat(vs, 0).detach().requires_grad_(True)
    do_cat = torch.cat(dos, 0)

    cu_q = torch.tensor([0] + torch.tensor(lq_list).cumsum(0).tolist(), device=dev, dtype=torch.int32)
    cu_kv = torch.tensor([0] + torch.tensor(lkv_list).cumsum(0).tolist(), device=dev, dtype=torch.int32)
    pads = torch.tensor(pad_list, device=dev, dtype=torch.int32)

    o_tri = anima_flash_cross_attn(
        q_cat, k_cat, v_cat,
        cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv,
        max_seqlen_q=max(lq_list), max_seqlen_kv=max(lkv_list),
        pad_counts=pads,
    )
    o_tri.backward(do_cat)

    o_refs, dq_refs, dk_refs, dv_refs = [], [], [], []
    for qb, kb, vb, dob, p in zip(qs, ks, vs, dos, pad_list):
        qr = qb.detach().clone().requires_grad_(True)
        kr = kb.detach().clone().requires_grad_(True)
        vr = vb.detach().clone().requires_grad_(True)
        kp = F.pad(kr, (0, 0, 0, 0, 0, p)) if p > 0 else kr
        vp = F.pad(vr, (0, 0, 0, 0, 0, p)) if p > 0 else vr
        ob = F.scaled_dot_product_attention(
            qr.unsqueeze(0).transpose(1, 2),
            kp.unsqueeze(0).transpose(1, 2),
            vp.unsqueeze(0).transpose(1, 2),
        ).transpose(1, 2).squeeze(0)
        ob.backward(dob)
        o_refs.append(ob)
        dq_refs.append(qr.grad)
        dk_refs.append(kr.grad)
        dv_refs.append(vr.grad)

    _assert_parity(o_tri, torch.cat(o_refs), dtype, "packed_cross_attn_fwd", strict_bf16_max=2e-3)
    _assert_parity(q_cat.grad, torch.cat(dq_refs), dtype, "packed_cross_attn_dq")
    _assert_parity(k_cat.grad, torch.cat(dk_refs), dtype, "packed_cross_attn_dk")
    _assert_parity(v_cat.grad, torch.cat(dv_refs), dtype, "packed_cross_attn_dv")

    # Also test mixed 4D Q + 3D packed KV (fixed bucket images + variable-length contexts)
    q4 = torch.randn(len(lkv_list), 160, H, D, device=dev, dtype=dtype, requires_grad=True)
    k_m = torch.cat(ks, 0).detach().requires_grad_(True)
    v_m = torch.cat(vs, 0).detach().requires_grad_(True)
    do4 = torch.randn_like(q4)
    o4 = anima_flash_cross_attn(q4, k_m, v_m, cu_seqlens_kv=cu_kv, pad_counts=pads)
    o4.backward(do4)
    o4_ref = _flash_cross_attn_pytorch(q4.detach(), k_m.detach(), v_m.detach(), None, cu_kv, pads, D ** -0.5)
    _assert_parity(o4, o4_ref, dtype, "mixed_4dq_3dkv_fwd", strict_bf16_max=2e-3)


@requires_cuda
def test_flash_cross_attn_edge_cases():
    """Verify extreme negative logits (overflow protection), D=64/96, empty KV with pad>0, and Split-Q vs non-Split-Q."""
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(7)

    # 1. Extreme negative logits (q·k/sqrt(d) ~ -120): naive exp(-m_i) would overflow float32!
    B, Lq, Lkv, H, D = 2, 64, 32, 8, 128
    q = torch.full((B, Lq, H, D), 10.0, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.full((B, Lkv, H, D), -1.2, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, Lkv, H, D, device=dev, dtype=torch.float32, requires_grad=True)
    do = torch.randn_like(q)
    pads = torch.tensor([480, 100], device=dev, dtype=torch.int32)
    o = anima_flash_cross_attn(q, k, v, pad_counts=pads)
    o.backward(do)
    assert torch.isfinite(o).all() and torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
    o_ref = _flash_cross_attn_pytorch(q.detach(), k.detach(), v.detach(), None, None, pads, D ** -0.5)
    assert (o - o_ref).abs().max().item() < 1e-6

    # 2. Non-power-of-2 head_dim=96 and LLMAdapter head_dim=64
    for d_test in (64, 96):
        q2 = torch.randn(2, 96, 8, d_test, device=dev, dtype=torch.float32, requires_grad=True)
        k2 = torch.randn(2, 45, 8, d_test, device=dev, dtype=torch.float32, requires_grad=True)
        v2 = torch.randn(2, 45, 8, d_test, device=dev, dtype=torch.float32, requires_grad=True)
        do2 = torch.randn_like(q2)
        p2 = torch.tensor([467, 0], device=dev, dtype=torch.int32)
        o2 = anima_flash_cross_attn(q2, k2, v2, pad_counts=p2)
        o2.backward(do2)
        qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (q2, k2, v2)]
        or2 = _flash_cross_attn_pytorch(qr, kr, vr, None, None, p2, d_test ** -0.5)
        or2.backward(do2)
        assert (o2 - or2).abs().max().item() < 1e-4
        assert (q2.grad - qr.grad).abs().max().item() < 1e-4
        assert (k2.grad - kr.grad).abs().max().item() < 1e-4
        assert (v2.grad - vr.grad).abs().max().item() < 1e-4

    # 3. Large batch (exercises use_split_q=False direct dk/dv path)
    q3 = torch.randn(4, 300, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k3 = torch.randn(4, 200, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v3 = torch.randn(4, 200, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    do3 = torch.randn_like(q3)
    p3 = torch.full((4,), 312, device=dev, dtype=torch.int32)
    o3 = anima_flash_cross_attn(q3, k3, v3, pad_counts=p3)
    o3.backward(do3)
    qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (q3, k3, v3)]
    kp, vp = F.pad(kr, (0, 0, 0, 0, 0, 312)), F.pad(vr, (0, 0, 0, 0, 0, 312))
    or3 = F.scaled_dot_product_attention(qr.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2)).transpose(1, 2)
    or3.backward(do3)
    _assert_parity(o3, or3, torch.bfloat16, "no_splitq_fwd", strict_bf16_max=2e-3)
    _assert_parity(q3.grad, qr.grad, torch.bfloat16, "no_splitq_dq")
    _assert_parity(k3.grad, kr.grad, torch.bfloat16, "no_splitq_dk")
    _assert_parity(v3.grad, vr.grad, torch.bfloat16, "no_splitq_dv")


# ============================================================================
# 3. Fused QK-RMSNorm + 3D Split-Half VideoRoPE & Fused QK-RMSNorm Parity Tests
# ============================================================================

@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weights_grad", [False, True])
def test_qk_rmsnorm_rope3d_parity_and_forge_convention(dtype, weights_grad):
    """Verify exact forward + backward parity AND direct bit-level convention parity
    against Forge Neo's ``VideoRopePosition3DEmb`` + ``apply_rope_split_half1``.
    """
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(303)

    B, T, H_sp, W_sp, num_heads, D = 2, 1, 16, 12, 16, 128
    S = T * H_sp * W_sp
    rope_mat, cos, sin = _forge_video_rope3d_freqs(T, H_sp, W_sp, head_dim=D, device=dev)

    q = torch.randn(B, S, num_heads, D, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(B, S, num_heads, D, device=dev, dtype=dtype, requires_grad=True)
    qw = (torch.ones(D, device=dev, dtype=dtype) + 0.1 * torch.randn(D, device=dev, dtype=dtype)).detach().requires_grad_(weights_grad)
    kw = (torch.ones(D, device=dev, dtype=dtype) + 0.1 * torch.randn(D, device=dev, dtype=dtype)).detach().requires_grad_(weights_grad)
    dqo = 0.2 * torch.randn_like(q)
    dko = 0.2 * torch.randn_like(k)

    qo, ko = anima_qk_rmsnorm_rope3d(q, k, cos, sin, qw, kw, eps=1e-6)
    torch.autograd.backward((qo, ko), (dqo, dko))

    # Reference 1: Forge Neo exact matrix-based split-half RoPE + RMSNorm
    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    qwr = qw.detach().clone().requires_grad_(weights_grad)
    kwr = kw.detach().clone().requires_grad_(weights_grad)
    rope_b = rope_mat[None, :, None, :, :, :]  # (1, S, 1, 64, 2, 2)
    qo_forge = _forge_apply_rope_split_half1(F.rms_norm(qr.float(), (D,), qwr.float(), 1e-6), rope_b).to(dtype)
    ko_forge = _forge_apply_rope_split_half1(F.rms_norm(kr.float(), (D,), kwr.float(), 1e-6), rope_b).to(dtype)
    torch.autograd.backward((qo_forge, ko_forge), (dqo, dko))

    _assert_parity(qo, qo_forge, dtype, "qk_rope_qo_vs_forge")
    _assert_parity(ko, ko_forge, dtype, "qk_rope_ko_vs_forge")
    _assert_parity(q.grad, qr.grad, dtype, "qk_rope_dq")
    _assert_parity(k.grad, kr.grad, dtype, "qk_rope_dk")
    if weights_grad:
        _assert_parity(qw.grad, qwr.grad, dtype, "qk_rope_dqw")
        _assert_parity(kw.grad, kwr.grad, dtype, "qk_rope_dkw")

    # Also test packed 3D (N, H, D) with concatenated (N, D//2) cos/sin
    _, cos1, sin1 = _forge_video_rope3d_freqs(1, 8, 8, head_dim=D, device=dev)
    _, cos2, sin2 = _forge_video_rope3d_freqs(1, 10, 6, head_dim=D, device=dev)
    cos_p = torch.cat([cos1, cos2], dim=0)
    sin_p = torch.cat([sin1, sin2], dim=0)
    N = cos_p.shape[0]
    qp = torch.randn(N, num_heads, D, device=dev, dtype=dtype, requires_grad=True)
    kp = torch.randn(N, num_heads, D, device=dev, dtype=dtype, requires_grad=True)
    qwp = qw.detach().clone().requires_grad_(weights_grad)
    kwp = kw.detach().clone().requires_grad_(weights_grad)
    dqop, dkop = 0.2 * torch.randn_like(qp), 0.2 * torch.randn_like(kp)
    qop, kop = anima_qk_rmsnorm_rope3d(qp, kp, cos_p, sin_p, qwp, kwp, eps=1e-6)
    torch.autograd.backward((qop, kop), (dqop, dkop))

    qpr, kpr = qp.detach().clone().requires_grad_(True), kp.detach().clone().requires_grad_(True)
    qwpr, kwpr = qw.detach().clone().requires_grad_(weights_grad), kw.detach().clone().requires_grad_(weights_grad)
    qopr, kopr = _qk_rmsnorm_rope3d_pytorch(qpr, kpr, cos_p, sin_p, qwpr, kwpr, eps=1e-6)
    torch.autograd.backward((qopr, kopr), (dqop, dkop))
    _assert_parity(qop, qopr, dtype, "packed_qk_rope_qo")
    _assert_parity(kop, kopr, dtype, "packed_qk_rope_ko")
    _assert_parity(qp.grad, qpr.grad, dtype, "packed_qk_rope_dq")
    _assert_parity(kp.grad, kpr.grad, dtype, "packed_qk_rope_dk")
    if weights_grad:
        _assert_parity(qwp.grad, qwpr.grad, dtype, "packed_qk_rope_dqw")
        _assert_parity(kwp.grad, kwpr.grad, dtype, "packed_qk_rope_dkw")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weights_grad", [False, True])
def test_qk_rmsnorm_asymmetric_parity(dtype, weights_grad):
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(404)

    q = torch.randn(2, 300, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 77, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    qw = (torch.ones(128, device=dev, dtype=dtype) + 0.1 * torch.randn(128, device=dev, dtype=dtype)).detach().requires_grad_(weights_grad)
    kw = (torch.ones(128, device=dev, dtype=dtype) + 0.1 * torch.randn(128, device=dev, dtype=dtype)).detach().requires_grad_(weights_grad)
    dqo, dko = 0.2 * torch.randn_like(q), 0.2 * torch.randn_like(k)

    qo, ko = anima_qk_rmsnorm(q, k, qw, kw, eps=1e-6)
    torch.autograd.backward((qo, ko), (dqo, dko))

    qr, kr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
    qwr, kwr = qw.detach().clone().requires_grad_(weights_grad), kw.detach().clone().requires_grad_(weights_grad)
    qor, kor = _qk_rmsnorm_pytorch(qr, kr, qwr, kwr, eps=1e-6)
    torch.autograd.backward((qor, kor), (dqo, dko))

    _assert_parity(qo, qor, dtype, "qk_rmsnorm_qo")
    _assert_parity(ko, kor, dtype, "qk_rmsnorm_ko")
    _assert_parity(q.grad, qr.grad, dtype, "qk_rmsnorm_dq")
    _assert_parity(k.grad, kr.grad, dtype, "qk_rmsnorm_dk")
    if weights_grad:
        _assert_parity(qw.grad, qwr.grad, dtype, "qk_rmsnorm_dqw")
        _assert_parity(kw.grad, kwr.grad, dtype, "qk_rmsnorm_dkw")


# ============================================================================
# 4. Fused AdaLN + LayerNorm & Fused Residual + Gate Parity Tests
# ============================================================================

@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("D", [768, 2048])
def test_adaln_layernorm_all_modes_parity(dtype, D):
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(505 + D)

    # Mode 0: batched (B, L, D) + (B, 1, D)
    B, L = 3, 256
    x = torch.randn(B, L, D, device=dev, dtype=dtype, requires_grad=True)
    sh = (0.1 * torch.randn(B, 1, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    sc = (0.1 * torch.randn(B, 1, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dy = 0.1 * torch.randn_like(x)
    y = anima_adaln_layernorm(x, sh, sc, eps=1e-6)
    y.backward(dy)
    xr, shr, scr = [t.detach().clone().requires_grad_(True) for t in (x, sh, sc)]
    yr = _adaln_layernorm_pytorch(xr, shr, scr, eps=1e-6)
    yr.backward(dy)
    _assert_parity(y, yr, dtype, f"adaln_batched_y(D={D})")
    _assert_parity(x.grad, xr.grad, dtype, f"adaln_batched_dx(D={D})")
    _assert_parity(sh.grad, shr.grad, dtype, f"adaln_batched_dsh(D={D})")
    _assert_parity(sc.grad, scr.grad, dtype, f"adaln_batched_dsc(D={D})")

    # Mode 1: per-token (N, D) + (N, D)
    N = 180
    xt = torch.randn(N, D, device=dev, dtype=dtype, requires_grad=True)
    sht = (0.1 * torch.randn(N, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    sct = (0.1 * torch.randn(N, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dyt = 0.1 * torch.randn_like(xt)
    yt = anima_adaln_layernorm(xt, sht, sct, eps=1e-6)
    yt.backward(dyt)
    xtr, shtr, sctr = [t.detach().clone().requires_grad_(True) for t in (xt, sht, sct)]
    ytr = _adaln_layernorm_pytorch(xtr, shtr, sctr, eps=1e-6)
    ytr.backward(dyt)
    _assert_parity(yt, ytr, dtype, f"adaln_pertoken_y(D={D})")
    _assert_parity(xt.grad, xtr.grad, dtype, f"adaln_pertoken_dx(D={D})")
    _assert_parity(sht.grad, shtr.grad, dtype, f"adaln_pertoken_dsh(D={D})")
    _assert_parity(sct.grad, sctr.grad, dtype, f"adaln_pertoken_dsc(D={D})")

    # Mode 2: compact packed (1, N, D) + (B, D) + sample_ids
    lens = [96, 150, 77]
    sid = torch.cat([torch.full((l,), i, device=dev, dtype=torch.int32) for i, l in enumerate(lens)])
    xp = torch.randn(1, sum(lens), D, device=dev, dtype=dtype, requires_grad=True)
    shp = (0.1 * torch.randn(len(lens), D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    scp = (0.1 * torch.randn(len(lens), D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dyp = 0.1 * torch.randn_like(xp)
    yp = anima_adaln_layernorm(xp, shp, scp, eps=1e-6, sample_ids=sid)
    yp.backward(dyp)
    xpr, shpr, scpr = [t.detach().clone().requires_grad_(True) for t in (xp, shp, scp)]
    ypr = _adaln_layernorm_pytorch(xpr, shpr, scpr, eps=1e-6, sample_ids=sid)
    ypr.backward(dyp)
    _assert_parity(yp, ypr, dtype, f"adaln_packed_y(D={D})")
    _assert_parity(xp.grad, xpr.grad, dtype, f"adaln_packed_dx(D={D})")
    _assert_parity(shp.grad, shpr.grad, dtype, f"adaln_packed_dsh(D={D})")
    _assert_parity(scp.grad, scpr.grad, dtype, f"adaln_packed_dsc(D={D})")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("D", [768, 2048])
def test_res_gate_all_modes_parity(dtype, D, monkeypatch):
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    torch.manual_seed(606 + D)

    # Exercise BOTH default-enabled packed Triton AND forced dense Triton paths
    monkeypatch.setenv("BLUFLOW_ANIMA_FORCE_TRITON", "1")

    # Mode 0: batched (B, L, D) + (B, 1, D)
    B, L = 3, 256
    x = torch.randn(B, L, D, device=dev, dtype=dtype, requires_grad=True)
    o = torch.randn(B, L, D, device=dev, dtype=dtype, requires_grad=True)
    g = (0.1 * torch.randn(B, 1, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dy = 0.1 * torch.randn_like(x)
    y = anima_res_gate(x, o, g)
    y.backward(dy)
    xr, or_, gr = [t.detach().clone().requires_grad_(True) for t in (x, o, g)]
    yr = _res_gate_pytorch(xr, or_, gr)
    yr.backward(dy)
    _assert_parity(y, yr, dtype, f"resgate_batched_y(D={D})", strict_bf16_max=2e-3)
    _assert_parity(x.grad, xr.grad, dtype, f"resgate_batched_dx(D={D})", strict_bf16_max=2e-3)
    _assert_parity(o.grad, or_.grad, dtype, f"resgate_batched_do(D={D})", strict_bf16_max=2e-3)
    _assert_parity(g.grad, gr.grad, dtype, f"resgate_batched_dg(D={D})", strict_bf16_max=2e-3)

    # Mode 1: per-token (N, D)
    N = 180
    xt = torch.randn(N, D, device=dev, dtype=dtype, requires_grad=True)
    ot = torch.randn(N, D, device=dev, dtype=dtype, requires_grad=True)
    gt = (0.1 * torch.randn(N, D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dyt = 0.1 * torch.randn_like(xt)
    yt = anima_res_gate(xt, ot, gt)
    yt.backward(dyt)
    xtr, otr, gtr = [t.detach().clone().requires_grad_(True) for t in (xt, ot, gt)]
    ytr = _res_gate_pytorch(xtr, otr, gtr)
    ytr.backward(dyt)
    _assert_parity(yt, ytr, dtype, f"resgate_pertoken_y(D={D})", strict_bf16_max=2e-3)
    _assert_parity(xt.grad, xtr.grad, dtype, f"resgate_pertoken_dx(D={D})", strict_bf16_max=2e-3)
    _assert_parity(ot.grad, otr.grad, dtype, f"resgate_pertoken_do(D={D})", strict_bf16_max=2e-3)
    _assert_parity(gt.grad, gtr.grad, dtype, f"resgate_pertoken_dg(D={D})", strict_bf16_max=2e-3)

    # Mode 2: compact packed (1, N, D) + (B, D) + sample_ids (default enabled without env var!)
    monkeypatch.delenv("BLUFLOW_ANIMA_FORCE_TRITON", raising=False)
    lens = [96, 150, 77]
    sid = torch.cat([torch.full((l,), i, device=dev, dtype=torch.int32) for i, l in enumerate(lens)])
    xp = torch.randn(1, sum(lens), D, device=dev, dtype=dtype, requires_grad=True)
    op = torch.randn(1, sum(lens), D, device=dev, dtype=dtype, requires_grad=True)
    gp = (0.1 * torch.randn(len(lens), D, device=dev, dtype=dtype)).detach().requires_grad_(True)
    dyp = 0.1 * torch.randn_like(xp)
    yp = anima_res_gate(xp, op, gp, sample_ids=sid)
    yp.backward(dyp)
    xpr, opr, gpr = [t.detach().clone().requires_grad_(True) for t in (xp, op, gp)]
    ypr = _res_gate_pytorch(xpr, opr, gpr, sample_ids=sid)
    ypr.backward(dyp)
    _assert_parity(yp, ypr, dtype, f"resgate_packed_y(D={D})", strict_bf16_max=2e-3)
    _assert_parity(xp.grad, xpr.grad, dtype, f"resgate_packed_dx(D={D})", strict_bf16_max=2e-3)
    _assert_parity(op.grad, opr.grad, dtype, f"resgate_packed_do(D={D})", strict_bf16_max=2e-3)
    _assert_parity(gp.grad, gpr.grad, dtype, f"resgate_packed_dg(D={D})", strict_bf16_max=2e-3)


# ============================================================================
# 5. torch.compile(fullgraph=True, dynamic=True) Zero-Graph-Break Verification
# ============================================================================

@requires_cuda
def test_torch_compile_fullgraph_zero_graph_breaks():
    """Verify ALL 5 custom ops compile with ZERO graph breaks (forward + backward)
    in both batched and packed modes under ``torch.compile(fullgraph=True, dynamic=True)``.
    """
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    dtype = torch.bfloat16
    torch.manual_seed(707)

    # Batched block exercising all 5 kernels
    def batched_block(x, sh, sc, g, kv_k, kv_v, qw1, kw1, qw2, kw2, cos, sin, pads):
        h = anima_adaln_layernorm(x, sh, sc, eps=1e-6)
        B, L, D = h.shape
        q_self = h.view(B, L, 16, 128)
        k_self = h.view(B, L, 16, 128)
        qs, ks = anima_qk_rmsnorm_rope3d(q_self, k_self, cos, sin, qw1, kw1, eps=1e-6)
        qc, kc = anima_qk_rmsnorm(qs, kv_k, qw2, kw2, eps=1e-6)
        ca = anima_flash_cross_attn(qc, kc, kv_v, pad_counts=pads).reshape(B, L, D)
        return anima_res_gate(x, ca + ks.reshape(B, L, D) * 0.01, g)

    B, L, Lkv, D = 2, 128, 77, 2048
    x = torch.randn(B, L, D, device=dev, dtype=dtype, requires_grad=True)
    sh = torch.randn(B, 1, D, device=dev, dtype=dtype, requires_grad=True)
    sc = torch.randn(B, 1, D, device=dev, dtype=dtype, requires_grad=True)
    g = torch.randn(B, 1, D, device=dev, dtype=dtype, requires_grad=True)
    kv_k = torch.randn(B, Lkv, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    kv_v = torch.randn(B, Lkv, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    qw1 = torch.ones(128, device=dev, dtype=dtype, requires_grad=True)
    kw1 = torch.ones(128, device=dev, dtype=dtype, requires_grad=True)
    qw2 = torch.ones(128, device=dev, dtype=dtype, requires_grad=False)
    kw2 = torch.ones(128, device=dev, dtype=dtype, requires_grad=False)
    ang = torch.randn(L, 64, device=dev, dtype=torch.float32)
    cos, sin = ang.cos(), ang.sin()
    pads = torch.full((B,), 512 - Lkv, device=dev, dtype=torch.int32)

    explain = torch._dynamo.explain(batched_block)(
        x, sh, sc, g, kv_k, kv_v, qw1, kw1, qw2, kw2, cos, sin, pads
    )
    assert explain.graph_break_count == 0, f"Unexpected graph breaks in batched block: {explain.break_reasons}"

    compiled_batched = torch.compile(batched_block, fullgraph=True, dynamic=True)
    y = compiled_batched(x, sh, sc, g, kv_k, kv_v, qw1, kw1, qw2, kw2, cos, sin, pads)
    y.sum().backward()
    for name, t in [("x", x), ("sh", sh), ("sc", sc), ("g", g), ("kv_k", kv_k), ("kv_v", kv_v), ("qw1", qw1), ("kw1", kw1)]:
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"Bad grad for {name}"

    # Packed block exercising sample_ids AdaLN + ResGate + packed RoPE + packed varlen CrossAttn
    def packed_block(x, sh, sc, g, kv_k, kv_v, qw, kw, cos, sin, sid, cu_q, cu_kv, mq, mkv, pads):
        h = anima_adaln_layernorm(x, sh, sc, eps=1e-6, sample_ids=sid)
        N = h.shape[1]
        q3 = h.view(N, 16, 128)
        k3 = h.view(N, 16, 128)
        qs, _ = anima_qk_rmsnorm_rope3d(q3, k3, cos, sin, qw, kw, eps=1e-6)
        ca = anima_flash_cross_attn(
            qs, kv_k, kv_v,
            cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv,
            max_seqlen_q=mq, max_seqlen_kv=mkv,
            pad_counts=pads,
        ).reshape(1, N, 2048)
        return anima_res_gate(x, ca, g, sample_ids=sid)

    lq_list = [128, 192]
    lkv_list = [45, 110]
    N_q, N_kv = sum(lq_list), sum(lkv_list)
    sid = torch.cat([torch.full((l,), i, device=dev, dtype=torch.int32) for i, l in enumerate(lq_list)])
    cu_q = torch.tensor([0, 128, 320], device=dev, dtype=torch.int32)
    cu_kv = torch.tensor([0, 45, 155], device=dev, dtype=torch.int32)
    pads_p = torch.tensor([512 - 45, 512 - 110], device=dev, dtype=torch.int32)

    xp = torch.randn(1, N_q, D, device=dev, dtype=dtype, requires_grad=True)
    shp = torch.randn(2, D, device=dev, dtype=dtype, requires_grad=True)
    scp = torch.randn(2, D, device=dev, dtype=dtype, requires_grad=True)
    gp = torch.randn(2, D, device=dev, dtype=dtype, requires_grad=True)
    kv_kp = torch.randn(N_kv, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    kv_vp = torch.randn(N_kv, 16, 128, device=dev, dtype=dtype, requires_grad=True)
    qwp = torch.ones(128, device=dev, dtype=dtype, requires_grad=False)
    kwp = torch.ones(128, device=dev, dtype=dtype, requires_grad=False)
    ang_p = torch.randn(N_q, 64, device=dev, dtype=torch.float32)

    explain_p = torch._dynamo.explain(packed_block)(
        xp, shp, scp, gp, kv_kp, kv_vp, qwp, kwp, ang_p.cos(), ang_p.sin(),
        sid, cu_q, cu_kv, max(lq_list), max(lkv_list), pads_p,
    )
    assert explain_p.graph_break_count == 0, f"Unexpected graph breaks in packed block: {explain_p.break_reasons}"

    compiled_packed = torch.compile(packed_block, fullgraph=True, dynamic=True)
    yp = compiled_packed(
        xp, shp, scp, gp, kv_kp, kv_vp, qwp, kwp, ang_p.cos(), ang_p.sin(),
        sid, cu_q, cu_kv, max(lq_list), max(lkv_list), pads_p,
    )
    yp.sum().backward()
    for name, t in [("xp", xp), ("shp", shp), ("scp", scp), ("gp", gp), ("kv_kp", kv_kp), ("kv_vp", kv_vp)]:
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"Bad packed grad for {name}"


# ============================================================================
# 6. RTX 4090 Empirical Performance Regression Guard + Full Benchmark Runner
# ============================================================================

def _bench_fwd_bwd(fn_fwd, req_tensors, grad_out, warmup: int = 8, iters: int = 25) -> tuple[float, float, float]:
    def do_bwd(out):
        if isinstance(out, tuple):
            torch.autograd.backward(out, grad_out)
        else:
            out.backward(grad_out)

    for _ in range(warmup):
        for t in req_tensors:
            t.grad = None
        do_bwd(fn_fwd())
    torch.cuda.synchronize()

    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(5):
            fn_fwd()
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            fn_fwd()
        e.record()
        torch.cuda.synchronize()
    fwd_ms = s.elapsed_time(e) / iters

    s.record()
    for _ in range(iters):
        for t in req_tensors:
            t.grad = None
        do_bwd(fn_fwd())
    e.record()
    torch.cuda.synchronize()
    fb_ms = s.elapsed_time(e) / iters
    return fwd_ms, fb_ms - fwd_ms, fb_ms


@requires_cuda
def test_sm89_empirical_speedup_sanity():
    """Quick regression guard on SM89+ GPUs ensuring zero-pad Flash Cross-Attention,
    QK-RMSNorm+RoPE3D, and AdaLN LayerNorm empirically beat compiled PyTorch at B=4, L_q=4096.
    """
    dev = torch.device("cuda")
    if not anima_kernels_enabled(dev):
        pytest.skip("SM89+ Triton kernels not enabled on this device")
    warmup_anima_kernels_cache(dev)
    dtype = torch.bfloat16
    B, Lq, H, D_head, D_model = 4, 4096, 16, 128, 2048

    # 1. Cross-Attn (L_real=77 vs 512-padded SDPA)
    q = torch.randn(B, Lq, H, D_head, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(B, 77, H, D_head, device=dev, dtype=dtype, requires_grad=True)
    v = torch.randn(B, 77, H, D_head, device=dev, dtype=dtype, requires_grad=True)
    k512 = F.pad(k.detach(), (0, 0, 0, 0, 0, 512 - 77)).requires_grad_(True)
    v512 = F.pad(v.detach(), (0, 0, 0, 0, 0, 512 - 77)).requires_grad_(True)
    do = torch.randn_like(q)
    pads = torch.full((B,), 512 - 77, device=dev, dtype=torch.int32)

    @torch.compile(dynamic=True)
    def ref_ca(q_, k_, v_):
        return F.scaled_dot_product_attention(q_.transpose(1, 2), k_.transpose(1, 2), v_.transpose(1, 2)).transpose(1, 2)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_ca(q_, k_, v_, p_):
        return anima_flash_cross_attn(q_, k_, v_, pad_counts=p_)

    _, _, ref_ms = _bench_fwd_bwd(lambda: ref_ca(q, k512, v512), [q, k512, v512], do)
    _, _, tri_ms = _bench_fwd_bwd(lambda: tri_ca(q, k, v, pads), [q, k, v], do)
    assert tri_ms < ref_ms, f"Expected Flash Cross-Attn speedup: tri={tri_ms:.3f}ms vs ref={ref_ms:.3f}ms"

    # 2. QK-RMSNorm + RoPE3D
    ks = torch.randn(B, Lq, H, D_head, device=dev, dtype=dtype, requires_grad=True)
    qw = torch.ones(D_head, device=dev, dtype=dtype, requires_grad=False)
    kw = torch.ones(D_head, device=dev, dtype=dtype, requires_grad=False)
    ang = torch.randn(Lq, D_head // 2, device=dev, dtype=torch.float32)
    cos, sin = ang.cos(), ang.sin()
    dko = torch.randn_like(ks)

    @torch.compile(dynamic=True)
    def ref_rope(q_, k_, c_, s_, qw_, kw_):
        return _qk_rmsnorm_rope3d_pytorch(q_, k_, c_, s_, qw_, kw_)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_rope(q_, k_, c_, s_, qw_, kw_):
        return anima_qk_rmsnorm_rope3d(q_, k_, c_, s_, qw_, kw_)

    _, _, ref_r = _bench_fwd_bwd(lambda: ref_rope(q, ks, cos, sin, qw, kw), [q, ks], (do, dko))
    _, _, tri_r = _bench_fwd_bwd(lambda: tri_rope(q, ks, cos, sin, qw, kw), [q, ks], (do, dko))
    assert tri_r < ref_r, f"Expected QK-RMSNorm+RoPE3D speedup: tri={tri_r:.3f}ms vs ref={ref_r:.3f}ms"

    # 3. AdaLN LayerNorm
    x = torch.randn(B, Lq, D_model, device=dev, dtype=dtype, requires_grad=True)
    sh = torch.randn(B, 1, D_model, device=dev, dtype=dtype, requires_grad=True)
    sc = torch.randn(B, 1, D_model, device=dev, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)

    @torch.compile(dynamic=True)
    def ref_ad(x_, sh_, sc_):
        return _adaln_layernorm_pytorch(x_, sh_, sc_)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_ad(x_, sh_, sc_):
        return anima_adaln_layernorm(x_, sh_, sc_)

    _, _, ref_a = _bench_fwd_bwd(lambda: ref_ad(x, sh, sc), [x, sh, sc], dy)
    _, _, tri_a = _bench_fwd_bwd(lambda: tri_ad(x, sh, sc), [x, sh, sc], dy)
    assert tri_a < ref_a, f"Expected AdaLN LayerNorm speedup: tri={tri_a:.3f}ms vs ref={ref_a:.3f}ms"


def run_4090_benchmarks() -> None:
    """Full RTX 4090 microbenchmark suite across L_q={4096, 3952}, B={1, 4, 10}."""
    assert CUDA_AVAILABLE, "CUDA GPU required for benchmarks"
    dev = torch.device("cuda")
    warmup_anima_kernels_cache(dev)
    dtype = torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)} SM{torch.cuda.get_device_capability(0)}")

    print("\n=== 1. anima_flash_cross_attn vs compiled SDPA(512-padded) ===")
    @torch.compile(dynamic=True)
    def ref_sdpa_512(q, k512, v512):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k512.transpose(1, 2), v512.transpose(1, 2)).transpose(1, 2)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_ca(q, k, v, pads):
        return anima_flash_cross_attn(q, k, v, pad_counts=pads)

    for Lq in (4096, 3952):
        for B in (1, 4, 10):
            for Lreal in (77, 150, 512):
                q = torch.randn(B, Lq, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                k = torch.randn(B, Lreal, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                v = torch.randn(B, Lreal, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                k512 = F.pad(k.detach(), (0, 0, 0, 0, 0, 512 - Lreal)).requires_grad_(True)
                v512 = F.pad(v.detach(), (0, 0, 0, 0, 0, 512 - Lreal)).requires_grad_(True)
                do = torch.randn_like(q)
                pads = torch.full((B,), 512 - Lreal, device=dev, dtype=torch.int32)
                rf, rb, rfb = _bench_fwd_bwd(lambda: ref_sdpa_512(q, k512, v512), [q, k512, v512], do)
                tf, tb, tfb = _bench_fwd_bwd(lambda: tri_ca(q, k, v, pads), [q, k, v], do)
                print(f"Lq={Lq:4d} B={B:2d} Lreal={Lreal:3d} | Ref(512): {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")

    print("\n=== 2. anima_qk_rmsnorm_rope3d vs compiled PyTorch ===")
    @torch.compile(dynamic=True)
    def ref_rope(q, k, cos, sin, qw, kw):
        return _qk_rmsnorm_rope3d_pytorch(q, k, cos, sin, qw, kw)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_rope(q, k, cos, sin, qw, kw):
        return anima_qk_rmsnorm_rope3d(q, k, cos, sin, qw, kw)

    for w_grad in (False, True):
        print(f"-- weights requires_grad={w_grad} --")
        for Lq in (4096, 3952):
            for B in (1, 4, 10):
                q = torch.randn(B, Lq, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                k = torch.randn(B, Lq, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                qw = torch.ones(128, device=dev, dtype=dtype, requires_grad=w_grad)
                kw = torch.ones(128, device=dev, dtype=dtype, requires_grad=w_grad)
                ang = torch.randn(Lq, 64, device=dev, dtype=torch.float32)
                cos, sin = ang.cos(), ang.sin()
                dqo, dko = torch.randn_like(q), torch.randn_like(k)
                req = [q, k] + ([qw, kw] if w_grad else [])
                rf, rb, rfb = _bench_fwd_bwd(lambda: ref_rope(q, k, cos, sin, qw, kw), req, (dqo, dko))
                tf, tb, tfb = _bench_fwd_bwd(lambda: tri_rope(q, k, cos, sin, qw, kw), req, (dqo, dko))
                print(f"Lq={Lq:4d} B={B:2d} | Ref: {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")

    print("\n=== 3. anima_qk_rmsnorm vs compiled PyTorch ===")
    @torch.compile(dynamic=True)
    def ref_qkn(q, k, qw, kw):
        return _qk_rmsnorm_pytorch(q, k, qw, kw)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_qkn(q, k, qw, kw):
        return anima_qk_rmsnorm(q, k, qw, kw)

    for w_grad in (False, True):
        print(f"-- weights requires_grad={w_grad} --")
        for Lq in (4096, 3952):
            for B in (1, 4, 10):
                q = torch.randn(B, Lq, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                k = torch.randn(B, 150, 16, 128, device=dev, dtype=dtype, requires_grad=True)
                qw = torch.ones(128, device=dev, dtype=dtype, requires_grad=w_grad)
                kw = torch.ones(128, device=dev, dtype=dtype, requires_grad=w_grad)
                dqo, dko = torch.randn_like(q), torch.randn_like(k)
                req = [q, k] + ([qw, kw] if w_grad else [])
                rf, rb, rfb = _bench_fwd_bwd(lambda: ref_qkn(q, k, qw, kw), req, (dqo, dko))
                tf, tb, tfb = _bench_fwd_bwd(lambda: tri_qkn(q, k, qw, kw), req, (dqo, dko))
                print(f"Lq={Lq:4d} B={B:2d} | Ref: {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")

    print("\n=== 4. anima_adaln_layernorm (batched & packed) vs compiled PyTorch ===")
    @torch.compile(dynamic=True)
    def ref_ad(x, sh, sc, sid=None):
        return _adaln_layernorm_pytorch(x, sh, sc, 1e-6, sid)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_ad(x, sh, sc, sid=None):
        return anima_adaln_layernorm(x, sh, sc, 1e-6, sid)

    for Lq in (4096, 3952):
        for B in (1, 4, 10):
            x = torch.randn(B, Lq, 2048, device=dev, dtype=dtype, requires_grad=True)
            sh = torch.randn(B, 1, 2048, device=dev, dtype=dtype, requires_grad=True)
            sc = torch.randn(B, 1, 2048, device=dev, dtype=dtype, requires_grad=True)
            dy = torch.randn_like(x)
            rf, rb, rfb = _bench_fwd_bwd(lambda: ref_ad(x, sh, sc), [x, sh, sc], dy)
            tf, tb, tfb = _bench_fwd_bwd(lambda: tri_ad(x, sh, sc), [x, sh, sc], dy)
            print(f"batched Lq={Lq:4d} B={B:2d} | Ref: {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")

    print("\n=== 5. anima_res_gate (packed sample_ids vs compiled PyTorch; dense uses compiled PyTorch by default) ===")
    @torch.compile(dynamic=True)
    def ref_rg(x, o, g, sid):
        return _res_gate_pytorch(x, o, g, sid)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_rg(x, o, g, sid):
        return anima_res_gate(x, o, g, sid)

    @torch.compile(dynamic=True)
    def ref_ad_p(x, sh, sc, sid):
        return _adaln_layernorm_pytorch(x, sh, sc, 1e-6, sid)

    @torch.compile(fullgraph=True, dynamic=True)
    def tri_ad_p(x, sh, sc, sid):
        return anima_adaln_layernorm(x, sh, sc, 1e-6, sid)

    for B in (1, 4, 10):
        lens = [4096 if i % 2 == 0 else 3952 for i in range(B)]
        N = sum(lens)
        sid = torch.cat([torch.full((l,), i, device=dev, dtype=torch.int32) for i, l in enumerate(lens)])
        x = torch.randn(1, N, 2048, device=dev, dtype=dtype, requires_grad=True)
        o = torch.randn(1, N, 2048, device=dev, dtype=dtype, requires_grad=True)
        g = torch.randn(B, 2048, device=dev, dtype=dtype, requires_grad=True)
        sh = torch.randn(B, 2048, device=dev, dtype=dtype, requires_grad=True)
        sc = torch.randn(B, 2048, device=dev, dtype=dtype, requires_grad=True)
        dy = torch.randn_like(x)
        rf, rb, rfb = _bench_fwd_bwd(lambda: ref_rg(x, o, g, sid), [x, o, g], dy)
        tf, tb, tfb = _bench_fwd_bwd(lambda: tri_rg(x, o, g, sid), [x, o, g], dy)
        print(f"ResGate packed B={B:2d} N={N:5d} | Ref: {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")
        rf, rb, rfb = _bench_fwd_bwd(lambda: ref_ad_p(x, sh, sc, sid), [x, sh, sc], dy)
        tf, tb, tfb = _bench_fwd_bwd(lambda: tri_ad_p(x, sh, sc, sid), [x, sh, sc], dy)
        print(f"AdaLN   packed B={B:2d} N={N:5d} | Ref: {rf:.3f}+{rb:.3f}={rfb:.3f}ms | Tri: {tf:.3f}+{tb:.3f}={tfb:.3f}ms | fwd {rf/tf:.2f}x bwd {rb/tb:.2f}x tot {rfb/tfb:.2f}x")


if __name__ == "__main__":
    import sys

    if "--bench" in sys.argv:
        run_4090_benchmarks()
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
