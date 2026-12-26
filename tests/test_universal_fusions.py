"""Comprehensive unit and GPU tests for universal SM 7.5+ memory-bound fusions.

Runs with either ``python -m unittest tests/test_universal_fusions.py -v`` or ``pytest``.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig

from trainer.modeling.anima import (
    AnimaBlock,
    AnimaParams,
    AnimaTransformer,
    _apply_split_half_rope,
    _torch_adaln_layernorm,
    _torch_res_gate,
)
from trainer.modeling.moss_image import MOSSImage, MOSSParams, _Block, _rotate, _situ
from trainer.training import custom_kernels as ck
from trainer.training import universal_fusions as uf
from trainer.training import unlocked_fp32_linear as ufl
from trainer.training.quant import QuantConfig, quantize_module
from trainer.training.riemannion import apply_riemann_loi


CUDA_AVAILABLE = torch.cuda.is_available()

_CLEAN_ENV_KEYS = (
    "BLUFLOW_CUSTOM_KERNELS",
    "BLUFLOW_CUSTOM_KERNELS_DIR",
    "BLUFLOW_CUSTOM_KERNELS_STRICT",
    "BLUFLOW_UNIVERSAL_FUSIONS",
    "BLUFLOW_ANIMA_KERNELS",
    "BLUFLOW_SM89_KERNELS",
)


def _cast_trainable_params(model: nn.Module, dtype: torch.dtype) -> None:
    """Match trainer/training/params.py casting LoRA adapter weights to compute dtype."""
    for p in model.parameters():
        if p.requires_grad and p.is_floating_point():
            p.data = p.data.to(dtype)


def _mini_moss_params(num_layers: int = 2) -> MOSSParams:
    return MOSSParams(
        dim=256,
        ffn_dim=512,
        num_heads=4,
        num_layers=num_layers,
        text_dim=128,
        freq_dim=64,
        latent_channels=16,
    )


def _mini_anima_params(num_blocks: int = 2) -> AnimaParams:
    return AnimaParams(
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=256,
        concat_padding_mask=True,
        crossattn_emb_channels=128,
        adaln_lora_dim=64,
        num_blocks=num_blocks,
        num_heads=4,
        mlp_ratio=4.0,
        has_llm_adapter=False,
        context_pad_length=32,
    )


def _moss_lora_cfg(r: int = 16) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=r,
        target_modules=["q", "k", "v", "o", "ffn_up_gate", "ffn_down"],
    )


def _anima_lora_cfg(r: int = 16) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=r,
        target_modules=["q_proj", "k_proj", "v_proj", "output_proj", "layer1", "layer2"],
    )


def _make_moss_inputs(device: torch.device, dtype: torch.dtype, batch: int = 2, hw: int = 8, tlen: int = 12):
    g = torch.Generator(device="cpu").manual_seed(123)
    latents = [
        torch.randn((1, 16, 1, hw, hw), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        for _ in range(batch)
    ]
    ts = torch.linspace(0.2, 0.8, batch, dtype=torch.float32, device=device)
    ctx = torch.randn((batch, tlen, 128), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    mask = torch.ones((batch, tlen), dtype=torch.bool, device=device)
    mask[0, -2:] = False
    return latents, ts, (ctx, mask)


def _make_anima_inputs(
    device: torch.device,
    dtype: torch.dtype,
    batch: int = 2,
    hw: int = 16,
    ctx_len: int = 16,
    packed: bool = False,
):
    g = torch.Generator(device="cpu").manual_seed(456)
    if packed:
        xs = [
            torch.randn((1, 16, 1, hw, hw), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
            for _ in range(batch)
        ]
    else:
        xs = torch.randn((batch, 16, 1, hw, hw), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    ts = torch.linspace(0.2, 0.8, batch, dtype=torch.float32, device=device)
    ctx = torch.randn((batch, ctx_len, 128), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return xs, ts, ctx


class UniversalFusionsTestCase(unittest.TestCase):
    def setUp(self):
        self._saved_env = {k: os.environ.get(k) for k in _CLEAN_ENV_KEYS}
        for k in _CLEAN_ENV_KEYS:
            os.environ.pop(k, None)
        self._reset_state()

    def tearDown(self):
        self._reset_state()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    @staticmethod
    def _reset_state():
        ck.uninstall_custom_kernels()
        ufl.uninstall_unlocked_fp32_linear()
        uf.uninstall_universal_fusions()
        uf._CAP_CACHE.clear()
        uf._SM_COUNT_CACHE.clear()

    # ------------------------------------------------------------------
    # 1. Kernel-Level Numerical Parity (BF16 & FP16, LoRA & Full-FT)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_sdnq_dequant_parity(self):
        for dtype in (torch.bfloat16, torch.float16):
            for w_dtype, has_zp, gs in ((torch.uint8, True, 128), (torch.int8, False, 512)):
                with self.subTest(dtype=dtype, w_dtype=w_dtype, has_zp=has_zp, gs=gs):
                    torch.manual_seed(11)
                    N, K = 384, 512
                    G = K // gs
                    if w_dtype == torch.uint8:
                        w_q = torch.randint(0, 256, (N, G, gs), device="cuda", dtype=torch.uint8)
                    else:
                        w_q = torch.randint(-128, 128, (N, G, gs), device="cuda", dtype=torch.int8)
                    scale = torch.randn((N, G, 1), device="cuda", dtype=torch.float32) * 0.02
                    zp = (torch.randn((N, G, 1), device="cuda", dtype=torch.float32) * 0.1) if has_zp else None

                    out = uf.universal_sdnq_dequant(w_q, scale, zp, dtype)
                    wf = w_q.to(torch.float32)
                    ref = (torch.addcmul(zp, wf, scale) if zp is not None else wf * scale).reshape(N, K).to(dtype)

                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(tuple(out.shape), (N, K))
                    # Triton fuses w*sc+zp into single-rounding FMA vs PyTorch separate mul+add
                    # (at most 1 ULP on exact halfway ties; exact 0.0 when no zp).
                    if zp is None:
                        self.assertEqual((out - ref).abs().max().item(), 0.0)
                    else:
                        self.assertTrue(torch.allclose(out, ref, atol=1e-5, rtol=2e-3))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_moss_situ_parity_fwd_bwd(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(12)
                ug_ref = (torch.randn(1, 320, 1024, device="cuda", dtype=dtype) * 2.0).requires_grad_(True)
                ug_uf = ug_ref.detach().clone().requires_grad_(True)
                go = torch.randn(1, 320, 512, device="cuda", dtype=dtype)

                h, g = ug_ref.chunk(2, -1)
                y_ref = _situ(h, g)
                y_ref.backward(go)

                y_uf = uf.universal_moss_situ(ug_uf)
                y_uf.backward(go)

                tol = 5e-2 if dtype == torch.bfloat16 else 2e-2
                self.assertTrue(torch.allclose(y_uf, y_ref, atol=tol, rtol=2e-2))
                self.assertTrue(torch.allclose(ug_uf.grad, ug_ref.grad, atol=tol, rtol=3e-2))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_moss_qk_rmsnorm_rope_parity_fwd_bwd(self):
        for dtype in (torch.bfloat16, torch.float16):
            for train_norms in (False, True):
                with self.subTest(dtype=dtype, train_norms=train_norms):
                    torch.manual_seed(13)
                    M, H, HD = 192, 4, 64
                    D = H * HD
                    q_ref = torch.randn(1, M, D, device="cuda", dtype=dtype, requires_grad=True)
                    k_ref = torch.randn(1, M, D, device="cuda", dtype=dtype, requires_grad=True)
                    q_uf = q_ref.detach().clone().requires_grad_(True)
                    k_uf = k_ref.detach().clone().requires_grad_(True)

                    phase = torch.randn(1, M, HD // 2, device="cuda", dtype=torch.float32)
                    rope = torch.cat((phase.sin(), phase.cos()), dim=-1).to(dtype)
                    qw_ref = (torch.ones(HD, device="cuda", dtype=dtype) + 0.1 * torch.randn(HD, device="cuda", dtype=dtype)).requires_grad_(train_norms)
                    kw_ref = (torch.ones(HD, device="cuda", dtype=dtype) + 0.1 * torch.randn(HD, device="cuda", dtype=dtype)).requires_grad_(train_norms)
                    qw_uf = qw_ref.detach().clone().requires_grad_(train_norms)
                    kw_uf = kw_ref.detach().clone().requires_grad_(train_norms)

                    def _ref_rmsnorm(t, w):
                        tf = t.float()
                        return (tf * torch.rsqrt(tf.square().mean(-1, keepdim=True) + 1e-6)).to(t.dtype) * w

                    qn = _ref_rmsnorm(q_ref.reshape(1, M, H, HD), qw_ref)
                    kn = _ref_rmsnorm(k_ref.reshape(1, M, H, HD), kw_ref)
                    qo_ref = _rotate(qn, rope)[0].contiguous()
                    ko_ref = _rotate(kn, rope)[0].contiguous()

                    qo_uf, ko_uf = uf.universal_moss_qk_rmsnorm_rope(q_uf, k_uf, rope, qw_uf, kw_uf, H)

                    dqo = torch.randn_like(qo_ref)
                    dko = torch.randn_like(ko_ref)
                    (qo_ref * dqo + ko_ref * dko).sum().backward()
                    (qo_uf * dqo + ko_uf * dko).sum().backward()

                    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
                    self.assertTrue(torch.allclose(qo_uf, qo_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(ko_uf, ko_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(q_uf.grad, q_ref.grad, atol=tol, rtol=3e-2))
                    self.assertTrue(torch.allclose(k_uf.grad, k_ref.grad, atol=tol, rtol=3e-2))
                    if train_norms:
                        self.assertTrue(torch.allclose(qw_uf.grad, qw_ref.grad, atol=0.15, rtol=3e-2))
                        self.assertTrue(torch.allclose(kw_uf.grad, kw_ref.grad, atol=0.15, rtol=3e-2))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_moss_compact_adaln_and_resgate_parity_fwd_bwd(self):
        for dtype in (torch.bfloat16, torch.float16):
            for full_ft in (False, True):
                with self.subTest(dtype=dtype, full_ft=full_ft):
                    torch.manual_seed(14)
                    lengths = [97, 131, 64]
                    M = sum(lengths)
                    B = len(lengths)
                    D = 384  # non-power-of-two like 3072

                    sid = torch.repeat_interleave(
                        torch.arange(B, device="cuda", dtype=torch.int32),
                        torch.tensor(lengths, device="cuda", dtype=torch.int64),
                    )

                    x_ref = torch.randn(1, M, D, device="cuda", dtype=dtype, requires_grad=True)
                    o_ref = torch.randn(1, M, D, device="cuda", dtype=dtype, requires_grad=True)
                    f_ref = torch.randn(1, M, D, device="cuda", dtype=dtype, requires_grad=True)
                    n1_ref = (torch.ones(D, device="cuda", dtype=dtype) + 0.1 * torch.randn(D, device="cuda", dtype=dtype)).requires_grad_(full_ft)
                    n2_ref = (torch.ones(D, device="cuda", dtype=dtype) + 0.1 * torch.randn(D, device="cuda", dtype=dtype)).requires_grad_(full_ft)
                    mod_ref = (torch.randn(B, 6, D, device="cuda", dtype=dtype) * 0.2).requires_grad_(full_ft)

                    x_uf = x_ref.detach().clone().requires_grad_(True)
                    o_uf = o_ref.detach().clone().requires_grad_(True)
                    f_uf = f_ref.detach().clone().requires_grad_(True)
                    n1_uf = n1_ref.detach().clone().requires_grad_(full_ft)
                    n2_uf = n2_ref.detach().clone().requires_grad_(full_ft)
                    mod_uf = mod_ref.detach().clone().requires_grad_(full_ft)

                    def _ref_rmsnorm(t, w):
                        tf = t.float()
                        return (tf * torch.rsqrt(tf.square().mean(-1, keepdim=True) + 1e-6)).to(t.dtype) * w

                    mod_exp = mod_ref[sid.long()].unsqueeze(0)
                    sh_a, sc_a, ga, sh_f, sc_f, gf = mod_exp.unbind(2)
                    y1_ref = (_ref_rmsnorm(x_ref, n1_ref) * (1.0 + sc_a) + sh_a).to(dtype)
                    x2_ref = x_ref + o_ref * ga
                    y2_ref = (_ref_rmsnorm(x2_ref, n2_ref) * (1.0 + sc_f) + sh_f).to(dtype)
                    x3_ref = x2_ref + f_ref * gf

                    y1_uf = uf.universal_moss_rmsnorm_adaln(x_uf, n1_uf, mod_uf, sid, 0, 1)
                    x2_uf, y2_uf = uf.universal_moss_res_gate_rmsnorm_adaln(x_uf, o_uf, n2_uf, mod_uf, sid)
                    x3_uf = uf.universal_moss_res_gate(x2_uf, f_uf, mod_uf, sid, 5)

                    g1 = torch.randn_like(y1_ref)
                    g2 = torch.randn_like(y2_ref)
                    g3 = torch.randn_like(x3_ref)
                    (y1_ref * g1 + y2_ref * g2 + x3_ref * g3).sum().backward()
                    (y1_uf * g1 + y2_uf * g2 + x3_uf * g3).sum().backward()

                    tol = 4e-2 if dtype == torch.bfloat16 else 1.5e-2
                    self.assertTrue(torch.allclose(y1_uf, y1_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(x2_uf, x2_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(y2_uf, y2_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(x3_uf, x3_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(x_uf.grad, x_ref.grad, atol=tol * 2, rtol=3e-2))
                    self.assertTrue(torch.allclose(o_uf.grad, o_ref.grad, atol=tol, rtol=3e-2))
                    self.assertTrue(torch.allclose(f_uf.grad, f_ref.grad, atol=tol, rtol=3e-2))
                    if full_ft:
                        for name, g_uf, g_ref in (
                            ("n1", n1_uf.grad, n1_ref.grad),
                            ("n2", n2_uf.grad, n2_ref.grad),
                            ("mod", mod_uf.grad, mod_ref.grad),
                        ):
                            cos = F.cosine_similarity(g_uf.float().flatten()[None], g_ref.float().flatten()[None]).item()
                            self.assertGreater(cos, 0.999, f"{name} grad cos={cos:.6f}")

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_anima_res_adaln_parity_fwd_bwd(self):
        combos = (
            (torch.bfloat16, torch.bfloat16),
            (torch.float16, torch.float16),
            (torch.float32, torch.float16),
        )
        for res_dtype, comp_dtype in combos:
            for packed in (False, True):
                with self.subTest(res_dtype=res_dtype, comp_dtype=comp_dtype, packed=packed):
                    torch.manual_seed(15)
                    D = 256
                    if packed:
                        lengths = [73, 111, 52]
                        B = len(lengths)
                        N = sum(lengths)
                        sid = torch.repeat_interleave(
                            torch.arange(B, device="cuda", dtype=torch.int32),
                            torch.tensor(lengths, device="cuda", dtype=torch.int64),
                        )
                        x_shape = (N, D)
                        m_shape = (B, D)
                    else:
                        B, L = 3, 96
                        sid = None
                        x_shape = (B, L, D)
                        m_shape = (B, 1, D)

                    x_ref = torch.randn(x_shape, device="cuda", dtype=res_dtype, requires_grad=True)
                    r_ref = torch.randn(x_shape, device="cuda", dtype=comp_dtype, requires_grad=True)
                    g_ref = (torch.randn(m_shape, device="cuda", dtype=comp_dtype) * 0.3).requires_grad_(True)
                    sh_ref = (torch.randn(m_shape, device="cuda", dtype=comp_dtype) * 0.3).requires_grad_(True)
                    sc_ref = (torch.randn(m_shape, device="cuda", dtype=comp_dtype) * 0.3).requires_grad_(True)

                    x_uf = x_ref.detach().clone().requires_grad_(True)
                    r_uf = r_ref.detach().clone().requires_grad_(True)
                    g_uf = g_ref.detach().clone().requires_grad_(True)
                    sh_uf = sh_ref.detach().clone().requires_grad_(True)
                    sc_uf = sc_ref.detach().clone().requires_grad_(True)

                    ln = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6).to("cuda")
                    x_next_ref = _torch_res_gate(x_ref, r_ref.to(res_dtype), g_ref.to(res_dtype), sample_ids=sid)
                    y_ref = _torch_adaln_layernorm(
                        x_next_ref, ln, sh_ref.to(res_dtype), sc_ref.to(res_dtype), sample_ids=sid
                    ).to(comp_dtype)

                    x_next_uf, y_uf = uf.universal_anima_res_adaln(
                        x_uf, r_uf, g_uf, sh_uf, sc_uf, sample_ids=sid, eps=1e-6
                    )

                    gx = torch.randn_like(x_next_ref)
                    gy = torch.randn_like(y_ref)
                    (x_next_ref * gx + y_ref.to(res_dtype) * gy.to(res_dtype)).sum().backward()
                    (x_next_uf * gx + y_uf.to(res_dtype) * gy.to(res_dtype)).sum().backward()

                    self.assertEqual(x_next_uf.dtype, res_dtype)
                    self.assertEqual(y_uf.dtype, comp_dtype)
                    tol = 3e-2 if comp_dtype == torch.bfloat16 else 1.5e-2
                    self.assertTrue(torch.allclose(x_next_uf, x_next_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(y_uf, y_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(x_uf.grad, x_ref.grad, atol=tol * 2, rtol=3e-2))
                    self.assertTrue(torch.allclose(r_uf.grad, r_ref.grad, atol=tol * 2, rtol=3e-2))
                    for name, g_uf, g_ref in (
                        ("g", g_uf.grad, g_ref.grad),
                        ("sh", sh_uf.grad, sh_ref.grad),
                        ("sc", sc_uf.grad, sc_ref.grad),
                    ):
                        cos = F.cosine_similarity(g_uf.float().flatten()[None], g_ref.float().flatten()[None]).item()
                        self.assertGreater(cos, 0.999, f"anima_res_adaln {name} grad cos={cos:.6f}")

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_anima_qk_rmsnorm_rope3d_parity_fwd_bwd(self):
        for dtype in (torch.bfloat16, torch.float16):
            for packed in (False, True):
                with self.subTest(dtype=dtype, packed=packed):
                    torch.manual_seed(16)
                    H, HD = 4, 64
                    if packed:
                        N = 144
                        q_ref = torch.randn(N, H, HD, device="cuda", dtype=dtype, requires_grad=True)
                        k_ref = torch.randn(N, H, HD, device="cuda", dtype=dtype, requires_grad=True)
                        phase = torch.randn(N, HD // 2, device="cuda", dtype=torch.float32)
                    else:
                        B, S = 2, 64
                        q_ref = torch.randn(B, S, H, HD, device="cuda", dtype=dtype, requires_grad=True)
                        k_ref = torch.randn(B, S, H, HD, device="cuda", dtype=dtype, requires_grad=True)
                        phase = torch.randn(S, HD // 2, device="cuda", dtype=torch.float32)
                    cos, sin = phase.cos(), phase.sin()

                    qw_ref = (torch.ones(HD, device="cuda", dtype=dtype) + 0.1 * torch.randn(HD, device="cuda", dtype=dtype)).requires_grad_(True)
                    kw_ref = (torch.ones(HD, device="cuda", dtype=dtype) + 0.1 * torch.randn(HD, device="cuda", dtype=dtype)).requires_grad_(True)
                    q_uf = q_ref.detach().clone().requires_grad_(True)
                    k_uf = k_ref.detach().clone().requires_grad_(True)
                    qw_uf = qw_ref.detach().clone().requires_grad_(True)
                    kw_uf = kw_ref.detach().clone().requires_grad_(True)

                    qn = F.rms_norm(q_ref.float(), (HD,), qw_ref.float(), 1e-6).to(dtype)
                    kn = F.rms_norm(k_ref.float(), (HD,), kw_ref.float(), 1e-6).to(dtype)
                    qo_ref = _apply_split_half_rope(qn, cos, sin)
                    ko_ref = _apply_split_half_rope(kn, cos, sin)

                    qo_uf, ko_uf = uf.universal_anima_qk_rmsnorm_rope3d(q_uf, k_uf, cos, sin, qw_uf, kw_uf, eps=1e-6)

                    dqo = torch.randn_like(qo_ref)
                    dko = torch.randn_like(ko_ref)
                    (qo_ref * dqo + ko_ref * dko).sum().backward()
                    (qo_uf * dqo + ko_uf * dko).sum().backward()

                    tol = 3e-2 if dtype == torch.bfloat16 else 1.5e-2
                    self.assertTrue(torch.allclose(qo_uf, qo_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(ko_uf, ko_ref, atol=tol, rtol=2e-2))
                    self.assertTrue(torch.allclose(q_uf.grad, q_ref.grad, atol=tol, rtol=3e-2))
                    self.assertTrue(torch.allclose(k_uf.grad, k_ref.grad, atol=tol, rtol=3e-2))
                    for name, g_uf, g_ref in (("qw", qw_uf.grad, qw_ref.grad), ("kw", kw_uf.grad, kw_ref.grad)):
                        cos = F.cosine_similarity(g_uf.float().flatten()[None], g_ref.float().flatten()[None]).item()
                        self.assertGreater(cos, 0.9995, f"anima_qk {name} grad cos={cos:.6f}")

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_universal_lora_linear_parity_all_ranks(self):
        for dtype in (torch.bfloat16, torch.float16):
            for rank in (16, 64, 128):
                for quant_mode in ("dense", "sdnq_u8", "sdnq_i8"):
                    with self.subTest(dtype=dtype, rank=rank, quant_mode=quant_mode):
                        torch.manual_seed(17)
                        M, K, N = 160, 256, 384
                        scaling = 1.5
                        x_ref = torch.randn(2, M // 2, K, device="cuda", dtype=dtype, requires_grad=True)
                        x_uf = x_ref.detach().clone().requires_grad_(True)
                        la_ref = (torch.randn(rank, K, device="cuda", dtype=dtype) * 0.05).requires_grad_(True)
                        lb_ref = (torch.randn(N, rank, device="cuda", dtype=dtype) * 0.05).requires_grad_(True)
                        la_uf = la_ref.detach().clone().requires_grad_(True)
                        lb_uf = lb_ref.detach().clone().requires_grad_(True)

                        if quant_mode == "dense":
                            w_data = torch.randn(N, K, device="cuda", dtype=dtype) * 0.05
                            w_scale = w_zp = None
                            w_dense = w_data
                        elif quant_mode == "sdnq_u8":
                            w_data = torch.randint(0, 256, (N, 2, K // 2), device="cuda", dtype=torch.uint8)
                            w_scale = torch.randn((N, 2, 1), device="cuda", dtype=torch.float32) * 0.002
                            w_zp = torch.randn((N, 2, 1), device="cuda", dtype=torch.float32) * 0.01
                            w_dense = uf.universal_sdnq_dequant(w_data, w_scale, w_zp, dtype)
                        else:
                            w_data = torch.randint(-128, 128, (N, 1, K), device="cuda", dtype=torch.int8)
                            w_scale = torch.randn((N, 1, 1), device="cuda", dtype=torch.float32) * 0.002
                            w_zp = None
                            w_dense = uf.universal_sdnq_dequant(w_data, w_scale, w_zp, dtype)

                        y_ref = F.linear(x_ref, w_dense) + F.linear(F.linear(x_ref, la_ref), lb_ref) * scaling
                        y_uf = uf.universal_lora_linear(x_uf, w_data, w_scale, w_zp, la_uf, lb_uf, scaling)

                        go = torch.randn_like(y_ref)
                        y_ref.backward(go)
                        y_uf.backward(go)

                        tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
                        self.assertTrue(torch.allclose(y_uf, y_ref, atol=tol, rtol=2e-2))
                        self.assertTrue(torch.allclose(x_uf.grad, x_ref.grad, atol=tol, rtol=2e-2))
                        for name, g_uf, g_ref in (("la", la_uf.grad, la_ref.grad), ("lb", lb_uf.grad, lb_ref.grad)):
                            cos = F.cosine_similarity(g_uf.float().flatten()[None], g_ref.float().flatten()[None]).item()
                            self.assertGreater(cos, 0.9995, f"lora {name} grad cos={cos:.6f}")

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_fp16_lora_backward_no_subnormal_underflow(self):
        """Verify FP32 LoRA backward avoids FP16 subnormal underflow on tiny gradients (T4/RTX 2080 safety)."""
        torch.manual_seed(18)
        M, K, N, R = 64, 256, 256, 16
        x = torch.randn(M, K, device="cuda", dtype=torch.float16, requires_grad=True)
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
        la = (torch.randn(R, K, device="cuda", dtype=torch.float16) * 0.02).requires_grad_(True)
        lb = (torch.randn(N, R, device="cuda", dtype=torch.float16) * 5e-4).requires_grad_(True)
        go = torch.randn(M, N, device="cuda", dtype=torch.float16) * 2e-3

        h_f = x.detach().float() @ la.detach().float().t()
        gh_f = go.float() @ lb.detach().float()
        da_ref = (gh_f.t() @ x.detach().float()).to(torch.float16)
        db_ref = (go.float().t() @ h_f).to(torch.float16)

        y = uf.universal_lora_linear(x, w, None, None, la, lb, 1.0)
        y.backward(go)

        self.assertGreater(la.grad.abs().max().item(), 0.0)
        self.assertGreater(lb.grad.abs().max().item(), 0.0)
        self.assertTrue(torch.allclose(la.grad, da_ref, atol=5e-4, rtol=5e-2))
        self.assertTrue(torch.allclose(lb.grad, db_ref, atol=5e-4, rtol=5e-2))

    # ------------------------------------------------------------------
    # 2. End-to-End Mini Model Parity (MOSS & Anima, LoRA & Full-FT, BF16 & FP16)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_mini_moss_e2e_parity(self):
        for dtype in (torch.bfloat16, torch.float16):
            for mode in ("dense_lora", "sdnq_lora", "sdnq_fullft", "dense_fullft"):
                for attn_backend in ("sdpa", "torch_varlen"):
                    with self.subTest(dtype=dtype, mode=mode, attn_backend=attn_backend):
                        self._reset_state()
                        torch.manual_seed(21)
                        num_layers = 4 if mode in ("sdnq_fullft", "sdnq_lora") else 2
                        base_model = MOSSImage(_mini_moss_params(num_layers=num_layers)).to("cuda", dtype=dtype)
                        if mode == "sdnq_lora":
                            qcfg = QuantConfig(preset="standard", mode="frozen", weights_dtype="uint8", use_quantized_matmul=False)
                            quantize_module(base_model, qcfg, torch.device("cuda"), dtype)
                            self.assertEqual(type(base_model.layers[1].proj["q"]).__name__, "SDNQLinear")
                            for p in base_model.parameters():
                                p.requires_grad_(False)
                            base_model.add_adapter(_moss_lora_cfg(r=16))
                            _cast_trainable_params(base_model, dtype)
                            self.assertEqual(type(base_model.layers[1].proj["q"].base_layer).__name__, "SDNQLinear")
                        elif mode == "dense_lora":
                            for p in base_model.parameters():
                                p.requires_grad_(False)
                            base_model.add_adapter(_moss_lora_cfg(r=16))
                            _cast_trainable_params(base_model, dtype)
                        elif mode == "sdnq_fullft":
                            qcfg = QuantConfig(mode="training", weights_dtype="uint8", group_size=0, use_quantized_matmul=False)
                            quantize_module(base_model, qcfg, torch.device("cuda"), dtype)
                        with torch.no_grad():
                            for name, p in base_model.named_parameters():
                                if "lora_B" in name:
                                    p.normal_(0.0, 0.02)

                        ref_model = deepcopy(base_model)
                        uf_model = deepcopy(base_model)
                        ref_model.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend=attn_backend)
                        uf_model.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend=attn_backend)

                        latents, ts, enc = _make_moss_inputs(torch.device("cuda"), dtype)

                        out_ref = ref_model(latents, ts, enc)[0]
                        sum((o.float() ** 2).mean() for o in out_ref).backward()

                        counts = uf.apply_universal_fusions(uf_model, device=torch.device("cuda"), printer=lambda _m: None)
                        self.assertEqual(counts["blocks"], num_layers)
                        out_uf = uf_model(latents, ts, enc)[0]
                        sum((o.float() ** 2).mean() for o in out_uf).backward()

                        for o_uf, o_ref in zip(out_uf, out_ref):
                            self.assertTrue(torch.allclose(o_uf, o_ref, atol=6e-2, rtol=4e-2))

                        checked_grads = 0
                        for (n_uf, p_uf), (_n_ref, p_ref) in zip(uf_model.named_parameters(), ref_model.named_parameters()):
                            if not p_uf.requires_grad:
                                continue
                            self.assertIsNotNone(p_uf.grad, f"missing grad on {n_uf}")
                            self.assertIsNotNone(p_ref.grad)
                            g_uf = p_uf.grad.float()
                            g_ref = p_ref.grad.float()
                            cos = F.cosine_similarity(g_uf.flatten().unsqueeze(0), g_ref.flatten().unsqueeze(0)).item()
                            self.assertGreater(cos, 0.995, f"grad mismatch on {n_uf}: cos={cos:.5f}")
                            checked_grads += 1
                        self.assertGreater(checked_grads, 0)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_mini_anima_e2e_parity(self):
        for dtype in (torch.bfloat16, torch.float16):
            for mode in ("lora_r16", "lora_r64", "fullft"):
                for packed in (False, True):
                    with self.subTest(dtype=dtype, mode=mode, packed=packed):
                        self._reset_state()
                        if dtype == torch.float16:
                            os.environ["BLUFLOW_ANIMA_KERNELS"] = "0"
                        else:
                            os.environ.pop("BLUFLOW_ANIMA_KERNELS", None)
                        torch.manual_seed(22)
                        base_model = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=dtype)
                        if mode.startswith("lora"):
                            r = 16 if mode == "lora_r16" else 64
                            for p in base_model.parameters():
                                p.requires_grad_(False)
                            base_model.add_adapter(_anima_lora_cfg(r=r))
                            _cast_trainable_params(base_model, dtype)
                            with torch.no_grad():
                                for name, p in base_model.named_parameters():
                                    if "lora_B" in name:
                                        p.normal_(0.0, 0.02)

                        ref_model = deepcopy(base_model)
                        uf_model = deepcopy(base_model)
                        ref_model.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")
                        uf_model.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")

                        xs, ts, ctx = _make_anima_inputs(torch.device("cuda"), dtype, packed=packed)

                        out_ref = ref_model(xs, ts, ctx)[0]
                        loss_ref = (
                            sum((o.float() ** 2).mean() for o in out_ref)
                            if isinstance(out_ref, list)
                            else (out_ref.float() ** 2).mean()
                        )
                        loss_ref.backward()

                        counts = uf.apply_universal_fusions(uf_model, device=torch.device("cuda"), printer=lambda _m: None)
                        self.assertEqual(counts["blocks"], 2)
                        out_uf = uf_model(xs, ts, ctx)[0]
                        loss_uf = (
                            sum((o.float() ** 2).mean() for o in out_uf)
                            if isinstance(out_uf, list)
                            else (out_uf.float() ** 2).mean()
                        )
                        loss_uf.backward()

                        if isinstance(out_ref, list):
                            for o_uf, o_ref in zip(out_uf, out_ref):
                                self.assertTrue(torch.allclose(o_uf, o_ref, atol=6e-2, rtol=4e-2))
                        else:
                            self.assertTrue(torch.allclose(out_uf, out_ref, atol=6e-2, rtol=4e-2))

                        checked_grads = 0
                        for (n_uf, p_uf), (_n_ref, p_ref) in zip(uf_model.named_parameters(), ref_model.named_parameters()):
                            if not p_uf.requires_grad:
                                continue
                            self.assertIsNotNone(p_uf.grad, f"missing grad on {n_uf}")
                            g_uf = p_uf.grad.float()
                            g_ref = p_ref.grad.float()
                            cos = F.cosine_similarity(g_uf.flatten().unsqueeze(0), g_ref.flatten().unsqueeze(0)).item()
                            self.assertGreater(cos, 0.995, f"grad mismatch on {n_uf}: cos={cos:.5f}")
                            checked_grads += 1
                        self.assertGreater(checked_grads, 0)

    # ------------------------------------------------------------------
    # 3. CPU / Missing-Triton / SM < 7.5 Fallback & Opt-Out Controls
    # ------------------------------------------------------------------

    def test_cpu_missing_triton_sm70_and_optouts(self):
        self.assertFalse(uf.universal_fusions_enabled(torch.device("cpu")))

        w_q = torch.randint(0, 256, (16, 2, 16), dtype=torch.uint8)
        sc = torch.ones(16, 2, 1, dtype=torch.float32) * 0.01
        zp = torch.zeros(16, 2, 1, dtype=torch.float32)
        self.assertEqual(tuple(uf.universal_sdnq_dequant(w_q, sc, zp, torch.bfloat16).shape), (16, 32))
        self.assertEqual(tuple(uf.universal_moss_situ(torch.randn(1, 8, 32)).shape), (1, 8, 16))

        x_cpu = torch.randn(2, 8, 32)
        r_cpu = torch.randn(2, 8, 32)
        g_cpu = torch.randn(2, 1, 32)
        sh_cpu = torch.randn(2, 1, 32)
        sc_cpu = torch.randn(2, 1, 32)
        xo, yo = uf.universal_anima_res_adaln(x_cpu, r_cpu, g_cpu, sh_cpu, sc_cpu)
        self.assertEqual(tuple(xo.shape), (2, 8, 32))
        self.assertEqual(tuple(yo.shape), (2, 8, 32))

        if CUDA_AVAILABLE:
            uf._CAP_CACHE[0] = (7, 0)
            self.assertFalse(uf.universal_fusions_enabled(0))
            uf._CAP_CACHE.clear()

            with patch.object(uf, "_HAS_TRITON", False):
                self.assertFalse(uf.universal_fusions_enabled(0))

            with patch.dict(os.environ, {"BLUFLOW_UNIVERSAL_FUSIONS": "0"}):
                self.assertFalse(uf.universal_fusions_enabled(0))
                m = AnimaTransformer(_mini_anima_params(num_blocks=1))
                self.assertEqual(uf.apply_universal_fusions(m, device=torch.device("cuda")), {})

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                (tmp_path / "disable_uf.py").write_text(
                    'KERNEL_API_VERSION = 1\ndef register(ctx):\n    ctx.disable_builtin("universal_fusions")\n    return True\n',
                    encoding="utf-8",
                )
                ck.install_custom_kernels(torch.device("cuda"), torch.bfloat16, dirs=[tmp_path], strict=True)
                self.assertTrue(ck.is_builtin_disabled("universal_fusions"))
                self.assertFalse(uf.universal_fusions_enabled(0))
                m = AnimaTransformer(_mini_anima_params(num_blocks=1))
                ck.apply_custom_kernel_model_hooks(m, None, device=torch.device("cuda"), strict=True)
                self.assertFalse(getattr(m.blocks[0], "_uf_anima_res_adaln", False))

    # ------------------------------------------------------------------
    # 4. CPU-Side on_model_ready (require_cuda=False matching train.py:960)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_cpu_side_on_model_ready_then_move_to_cuda(self):
        moss = MOSSImage(_mini_moss_params(num_layers=2)).to(dtype=torch.bfloat16)
        for p in moss.parameters():
            p.requires_grad_(False)
        moss.add_adapter(_moss_lora_cfg(r=16))
        _cast_trainable_params(moss, torch.bfloat16)

        ck.apply_custom_kernel_model_hooks(moss, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
        self.assertTrue(getattr(moss, "_uf_moss_compact_mod", False))
        self.assertTrue(getattr(moss.layers[0], "_uf_moss_fused", False))
        self.assertTrue(hasattr(moss.layers[0].proj["o"], "_uf_orig_forward"))

        moss = moss.to("cuda")
        latents, ts, enc = _make_moss_inputs(torch.device("cuda"), torch.bfloat16)
        out = moss(latents, ts, enc)[0]
        sum((o.float() ** 2).mean() for o in out).backward()
        self.assertTrue(any(p.grad is not None for p in moss.parameters() if p.requires_grad))

        ck.uninstall_custom_kernels()

        anima = AnimaTransformer(_mini_anima_params(num_blocks=2)).to(dtype=torch.bfloat16)
        for p in anima.parameters():
            p.requires_grad_(False)
        anima.add_adapter(_anima_lora_cfg(r=16))
        _cast_trainable_params(anima, torch.bfloat16)

        ck.apply_custom_kernel_model_hooks(anima, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
        self.assertTrue(getattr(anima.blocks[0], "_uf_anima_res_adaln", False))
        self.assertTrue(hasattr(anima.blocks[0].self_attn, "_uf_orig_forward_self"))
        self.assertTrue(hasattr(anima.blocks[0].mlp.layer1, "_uf_orig_forward"))

        anima = anima.to("cuda")
        xs, ts, ctx = _make_anima_inputs(torch.device("cuda"), torch.bfloat16)
        out_a = anima(xs, ts, ctx)[0]
        (out_a.float() ** 2).mean().backward()
        self.assertTrue(any(p.grad is not None for p in anima.parameters() if p.requires_grad))

    # ------------------------------------------------------------------
    # 5. Riemannion LOI Hook Compatibility (skipped=0)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_riemann_loi_skipped_zero_anima_and_moss_sdnq(self):
        anima = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
        for p in anima.parameters():
            p.requires_grad_(False)
        anima.add_adapter(_anima_lora_cfg(r=16))
        _cast_trainable_params(anima, torch.bfloat16)
        anima.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")
        uf.apply_universal_fusions(anima, device=torch.device("cuda"), printer=lambda _m: None)

        xs, ts, ctx = _make_anima_inputs(torch.device("cuda"), torch.bfloat16)
        stats_a = apply_riemann_loi(anima, lambda m: (m(xs, ts, ctx)[0].float() ** 2).mean())
        self.assertEqual(stats_a["skipped_layers"], 0)
        self.assertGreater(stats_a["layers_initialized"], 0)

        uf.uninstall_universal_fusions()

        moss = MOSSImage(_mini_moss_params(num_layers=4)).to("cuda", dtype=torch.bfloat16)
        qcfg = QuantConfig(preset="standard", mode="frozen", weights_dtype="uint8", use_quantized_matmul=False)
        quantize_module(moss, qcfg, torch.device("cuda"), torch.bfloat16)
        self.assertEqual(type(moss.layers[1].proj["q"]).__name__, "SDNQLinear")
        for p in moss.parameters():
            p.requires_grad_(False)
        moss.add_adapter(_moss_lora_cfg(r=16))
        _cast_trainable_params(moss, torch.bfloat16)
        self.assertEqual(type(moss.layers[1].proj["q"].base_layer).__name__, "SDNQLinear")
        moss.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")
        uf.apply_universal_fusions(moss, device=torch.device("cuda"), printer=lambda _m: None)

        latents, ts_m, enc_m = _make_moss_inputs(torch.device("cuda"), torch.bfloat16)
        stats_m = apply_riemann_loi(moss, lambda m: sum((o.float() ** 2).mean() for o in m(latents, ts_m, enc_m)[0]))
        self.assertEqual(stats_m["skipped_layers"], 0)
        self.assertGreater(stats_m["layers_initialized"], 0)

    # ------------------------------------------------------------------
    # 6. Regional torch.compile(..., dynamic=True) Zero Graph Breaks
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_moss_block_compile_dynamic_zero_graph_breaks(self):
        for mode in ("dense_lora", "sdnq_lora", "sdnq_fullft", "dense_fullft"):
            with self.subTest(mode=mode):
                self._reset_state()
                torch.compiler.reset()
                num_layers = 4 if mode in ("sdnq_fullft", "sdnq_lora") else 2
                model = MOSSImage(_mini_moss_params(num_layers=num_layers)).to("cuda", dtype=torch.bfloat16)
                if mode == "sdnq_lora":
                    qcfg = QuantConfig(preset="standard", mode="frozen", weights_dtype="uint8", use_quantized_matmul=False)
                    quantize_module(model, qcfg, torch.device("cuda"), torch.bfloat16)
                    self.assertEqual(type(model.layers[1].proj["q"]).__name__, "SDNQLinear")
                    for p in model.parameters():
                        p.requires_grad_(False)
                    model.add_adapter(_moss_lora_cfg(r=16))
                    _cast_trainable_params(model, torch.bfloat16)
                    self.assertEqual(type(model.layers[1].proj["q"].base_layer).__name__, "SDNQLinear")
                elif mode == "dense_lora":
                    for p in model.parameters():
                        p.requires_grad_(False)
                    model.add_adapter(_moss_lora_cfg(r=16))
                    _cast_trainable_params(model, torch.bfloat16)
                elif mode == "sdnq_fullft":
                    qcfg = QuantConfig(mode="training", weights_dtype="uint8", group_size=0, use_quantized_matmul=False)
                    quantize_module(model, qcfg, torch.device("cuda"), torch.bfloat16)

                uf.apply_universal_fusions(model, device=torch.device("cuda"), printer=lambda _m: None)
                blk = model.layers[1] if num_layers == 4 else model.layers[0]

                def _make_blk_args(seq_lens):
                    M = sum(seq_lens)
                    x = torch.randn(1, M, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    rope = torch.randn(1, M, 64, device="cuda", dtype=torch.bfloat16)
                    mod_c = torch.randn(len(seq_lens), 6, 256, device="cuda", dtype=torch.bfloat16, requires_grad=(mode.endswith("fullft")))
                    sid = torch.repeat_interleave(
                        torch.arange(len(seq_lens), device="cuda", dtype=torch.int32),
                        torch.tensor(seq_lens, device="cuda", dtype=torch.int64),
                    )
                    cu = F.pad(torch.tensor(seq_lens, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
                    packed = (seq_lens, cu, max(seq_lens), "torch_varlen")
                    return x, rope, (mod_c, sid), packed

                x1, rope1, mod1, p1 = _make_blk_args([64, 80])
                expl = torch._dynamo.explain(_Block.forward)(blk, x1, rope1, mod1, p1)
                self.assertEqual(expl.graph_break_count, 0, f"MOSS {mode} graph breaks: {expl.break_reasons}")
                self.assertEqual(expl.graph_count, 1)

                compiled_fwd = torch.compile(_Block.forward, fullgraph=True, dynamic=True)
                for lens in ([64, 80], [96, 48]):
                    x, rope, mod, packed = _make_blk_args(lens)
                    y = compiled_fwd(blk, x, rope, mod, packed)
                    y.float().square().mean().backward()
                    self.assertIsNotNone(x.grad)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_anima_block_compile_dynamic_zero_graph_breaks(self):
        for mode in ("lora", "fullft"):
            for packed in (False, True):
                with self.subTest(mode=mode, packed=packed):
                    self._reset_state()
                    torch.compiler.reset()
                    model = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
                    if mode == "lora":
                        for p in model.parameters():
                            p.requires_grad_(False)
                        model.add_adapter(_anima_lora_cfg(r=16))
                        _cast_trainable_params(model, torch.bfloat16)

                    uf.apply_universal_fusions(model, device=torch.device("cuda"), printer=lambda _m: None)
                    blk = model.blocks[0]

                    def _make_blk_args(s1, s2):
                        B = 2
                        if packed:
                            q_lens = (s1, s2)
                            N = s1 + s2
                            x = torch.randn(N, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                            t_emb = torch.randn(B, 256, device="cuda", dtype=torch.bfloat16)
                            adaln_lora = torch.randn(B, 768, device="cuda", dtype=torch.bfloat16)
                            cos = torch.randn(N, 32, device="cuda", dtype=torch.float32)
                            sin = torch.randn(N, 32, device="cuda", dtype=torch.float32)
                            sid = torch.repeat_interleave(
                                torch.arange(B, device="cuda", dtype=torch.int32),
                                torch.tensor(q_lens, device="cuda", dtype=torch.int64),
                            )
                            cu_q = F.pad(torch.tensor(q_lens, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
                            ctx = torch.randn(B, 16, 128, device="cuda", dtype=torch.bfloat16)
                            meta = (True, False, "torch_varlen", q_lens, (16, 16), max(q_lens), 16, None, False, 0)
                        else:
                            q_lens = (s1, s1)
                            x = torch.randn(B, s1, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                            t_emb = torch.randn(B, 1, 256, device="cuda", dtype=torch.bfloat16)
                            adaln_lora = torch.randn(B, 1, 768, device="cuda", dtype=torch.bfloat16)
                            cos = torch.randn(s1, 32, device="cuda", dtype=torch.float32)
                            sin = torch.randn(s1, 32, device="cuda", dtype=torch.float32)
                            sid = None
                            cu_q = torch.arange(0, (B + 1) * s1, s1, device="cuda", dtype=torch.int32)
                            ctx = torch.randn(B, 16, 128, device="cuda", dtype=torch.bfloat16)
                            meta = (False, False, "torch_varlen", q_lens, (16, 16), s1, 16, None, False, 0)
                        return x, t_emb, adaln_lora, ctx, cos, sin, sid, cu_q, None, None, meta

                    args1 = _make_blk_args(64, 48)
                    expl = torch._dynamo.explain(AnimaBlock.forward)(blk, *args1)
                    self.assertEqual(expl.graph_break_count, 0, f"Anima {mode} packed={packed} breaks: {expl.break_reasons}")
                    self.assertEqual(expl.graph_count, 1)

                    compiled_fwd = torch.compile(AnimaBlock.forward, fullgraph=True, dynamic=True)
                    for s1, s2 in ((64, 48), (80, 64)):
                        args = _make_blk_args(s1, s2)
                        y = compiled_fwd(blk, *args)
                        y.float().square().mean().backward()
                        self.assertIsNotNone(args[0].grad)

    # ------------------------------------------------------------------
    # 7. Lifecycle Cleanup (Repeated register -> uninstall -> re-register)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_lifecycle_cleanup_and_reapply_cycles(self):
        from sdnq.dequantizer import SDNQDequantizer

        orig_sdnq_call = SDNQDequantizer.__call__
        orig_moss_blk_fwd = _Block.forward
        orig_moss_img_fwd = MOSSImage.forward
        orig_anima_blk_fwd = AnimaBlock.forward

        moss = MOSSImage(_mini_moss_params(num_layers=2)).to("cuda", dtype=torch.bfloat16)
        moss.add_adapter(_moss_lora_cfg(r=16))
        _cast_trainable_params(moss, torch.bfloat16)

        anima = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
        anima.add_adapter(_anima_lora_cfg(r=16))
        _cast_trainable_params(anima, torch.bfloat16)

        for _cycle in range(3):
            ck.apply_custom_kernel_model_hooks(moss, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
            ck.apply_custom_kernel_model_hooks(anima, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
            self.assertIs(_Block.forward, uf._uf_moss_block_forward)
            self.assertIs(MOSSImage.forward, uf._uf_moss_image_forward)
            self.assertIs(AnimaBlock.forward, uf._uf_anima_block_forward)
            self.assertIs(SDNQDequantizer.__call__, uf._fast_sdnq_dequant_call)
            self.assertIs(moss.block_forward, uf._uf_moss_block_forward)
            self.assertIs(anima.block_forward, uf._uf_anima_block_forward)

            ck.uninstall_custom_kernels()
            self.assertIs(_Block.forward, orig_moss_blk_fwd)
            self.assertIs(MOSSImage.forward, orig_moss_img_fwd)
            self.assertIs(AnimaBlock.forward, orig_anima_blk_fwd)
            self.assertIs(SDNQDequantizer.__call__, orig_sdnq_call)
            self.assertIs(moss.block_forward, orig_moss_blk_fwd)
            self.assertIs(anima.block_forward, orig_anima_blk_fwd)
            self.assertFalse(hasattr(moss, "_uf_moss_compact_mod"))
            self.assertFalse(hasattr(moss.layers[0], "_uf_moss_fused"))
            self.assertNotIn("forward", moss.layers[0].proj["o"].__dict__)
            self.assertFalse(hasattr(moss.layers[0].proj["o"], "_uf_orig_forward"))
            self.assertFalse(hasattr(anima.blocks[0], "_uf_anima_res_adaln"))
            self.assertNotIn("forward_self", anima.blocks[0].self_attn.__dict__)
            self.assertFalse(hasattr(anima.blocks[0].self_attn, "_uf_orig_forward_self"))
            self.assertNotIn("forward", anima.blocks[0].mlp.layer1.__dict__)

    # ------------------------------------------------------------------
    # 8. FrozenINT8Linear Guard (preset="balanced" / "fast")
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_frozen_int8_linear_guard_moss_and_anima(self):
        orig_moss_blk_fwd = _Block.forward
        orig_moss_img_fwd = MOSSImage.forward

        moss = MOSSImage(_mini_moss_params(num_layers=3)).to("cuda", dtype=torch.bfloat16)
        moss.layers[1].proj["ffn_up_gate"]._trainer_sdnq_matmul = True
        counts = uf.apply_universal_fusions(moss, device=torch.device("cuda"), printer=lambda _m: None)
        self.assertEqual(counts, {})
        self.assertIs(_Block.forward, orig_moss_blk_fwd)
        self.assertIs(MOSSImage.forward, orig_moss_img_fwd)
        self.assertFalse(hasattr(moss, "_uf_moss_compact_mod"))

        anima = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
        anima.blocks[1].self_attn.q_proj._trainer_sdnq_matmul = True
        counts_a = uf.apply_universal_fusions(anima, device=torch.device("cuda"), printer=lambda _m: None)
        self.assertEqual(counts_a["blocks"], 2)
        self.assertIn("forward_self", anima.blocks[0].self_attn.__dict__)
        self.assertNotIn("forward_self", anima.blocks[1].self_attn.__dict__)

    # ------------------------------------------------------------------
    # 9. Coexistence With Higher-Priority Unlocked & Generic Linear Plugins
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_coexistence_with_priority200_turbo_and_generic_linear_plugins(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 9a. Higher-priority (PRIORITY=200) MOSS turbo plugin cleanly supersedes universal fusions
            (tmp_path / "mock_moss_turbo.py").write_text(
                """
from trainer.modeling.moss_image import _Block
KERNEL_API_VERSION = 1
PRIORITY = 200
SUPPORTED_FAMILIES = ("moss_image",)
_ORIG_BLK = None
def _turbo_blk(self, *args, **kwargs):
    return _ORIG_BLK(self, *args, **kwargs)
def register(ctx):
    return True
def on_model_ready(ctx, transformer, text_encoder):
    global _ORIG_BLK
    _ORIG_BLK = _Block.forward
    _Block.forward = _turbo_blk
    transformer._rtx4090_moss_compact_mod = True
def cleanup(ctx):
    global _ORIG_BLK
    if _ORIG_BLK is not None:
        _Block.forward = _ORIG_BLK
        _ORIG_BLK = None
""",
                encoding="utf-8",
            )
            moss = MOSSImage(_mini_moss_params(num_layers=2)).to("cuda", dtype=torch.bfloat16)
            ck.install_custom_kernels(torch.device("cuda"), torch.bfloat16, model_family="moss_image", dirs=[tmp_path], strict=True)
            ck.apply_custom_kernel_model_hooks(moss, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
            self.assertFalse(hasattr(moss, "_uf_moss_compact_mod"))
            self.assertFalse(hasattr(moss.layers[0], "_uf_moss_fused"))
            latents, ts, enc = _make_moss_inputs(torch.device("cuda"), torch.bfloat16)
            sum((o.float() ** 2).mean() for o in moss(latents, ts, enc)[0]).backward()
            ck.uninstall_custom_kernels()

            # 9b. Higher-priority (PRIORITY=200) Anima turbo plugin cleanly supersedes universal fusions
            (tmp_path / "mock_anima_turbo.py").write_text(
                """
from trainer.modeling.anima import AnimaBlock
KERNEL_API_VERSION = 1
PRIORITY = 200
SUPPORTED_FAMILIES = ("anima",)
_ORIG_BLK = None
def _turbo_blk(self, *args, **kwargs):
    return _ORIG_BLK(self, *args, **kwargs)
def register(ctx):
    return True
def on_model_ready(ctx, transformer, text_encoder):
    global _ORIG_BLK
    _ORIG_BLK = AnimaBlock.forward
    AnimaBlock.forward = _turbo_blk
def cleanup(ctx):
    global _ORIG_BLK
    if _ORIG_BLK is not None:
        AnimaBlock.forward = _ORIG_BLK
        _ORIG_BLK = None
""",
                encoding="utf-8",
            )
            anima = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
            ck.install_custom_kernels(torch.device("cuda"), torch.bfloat16, model_family="anima", dirs=[tmp_path], strict=True)
            ck.apply_custom_kernel_model_hooks(anima, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
            self.assertFalse(hasattr(anima.blocks[0], "_uf_anima_res_adaln"))
            self.assertFalse(hasattr(anima.blocks[0].self_attn, "_uf_orig_forward_self"))
            xs, ts_a, ctx_a = _make_anima_inputs(torch.device("cuda"), torch.bfloat16)
            (anima(xs, ts_a, ctx_a)[0].float() ** 2).mean().backward()
            ck.uninstall_custom_kernels()

            # 9c. Generic linear-only plugin (like rtx4090_unlocked_fp32) -> universal fusions DO activate on top!
            lin_dir = tmp_path / "lin_only"
            lin_dir.mkdir()
            (lin_dir / "mock_unlocked_linear.py").write_text(
                """
KERNEL_API_VERSION = 1
PRIORITY = 100
def register(ctx):
    orig_lin = ctx.orig_f_linear
    orig_mm = ctx.orig_torch_mm
    ctx.set_linear(lambda x, w, b=None: orig_lin(x, w, b), replace_builtin=True)
    ctx.set_mm_nn(lambda a, b: orig_mm(a, b))
    return True
""",
                encoding="utf-8",
            )
            anima_l = AnimaTransformer(_mini_anima_params(num_blocks=2)).to("cuda", dtype=torch.bfloat16)
            for p in anima_l.parameters():
                p.requires_grad_(False)
            anima_l.add_adapter(_anima_lora_cfg(r=16))
            _cast_trainable_params(anima_l, torch.bfloat16)

            ck.install_custom_kernels(torch.device("cuda"), torch.bfloat16, model_family="anima", dirs=[lin_dir], strict=True)
            ck.apply_custom_kernel_model_hooks(anima_l, None, device=torch.device("cuda"), strict=True, printer=lambda _m: None)
            self.assertTrue(getattr(anima_l.blocks[0], "_uf_anima_res_adaln", False))
            self.assertTrue(hasattr(anima_l.blocks[0].self_attn, "_uf_orig_forward_self"))
            self.assertFalse(uf._STOCK_CUBLAS_BASE)
            xs_l, ts_l, ctx_l = _make_anima_inputs(torch.device("cuda"), torch.bfloat16)
            (anima_l(xs_l, ts_l, ctx_l)[0].float() ** 2).mean().backward()
            ck.uninstall_custom_kernels()

    # ------------------------------------------------------------------
    # 10. Regression Tests for Pillar-1 Adversarial Audit Fixes (#193)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_sdnq_dequant_non_pow2_group_size_straddling_tiles(self):
        """Bug #1: GS > 256 with GS % 256 != 0 must not corrupt group boundaries."""
        cases = (
            (64, 3072, 8),   # GS=384, G=8
            (64, 768, 2),    # GS=384, G=2
            (64, 640, 2),    # GS=320, G=2
            (64, 400, 1),    # GS=400, G=1
        )
        for dtype in (torch.bfloat16, torch.float16):
            for N, K, G in cases:
                GS = K // G
                for w_dtype, has_zp in ((torch.uint8, True), (torch.int8, False)):
                    with self.subTest(dtype=dtype, N=N, K=K, G=G, w_dtype=w_dtype):
                        torch.manual_seed(91)
                        if w_dtype == torch.uint8:
                            w_q = torch.randint(0, 256, (N, G, GS), device="cuda", dtype=torch.uint8)
                        else:
                            w_q = torch.randint(-128, 128, (N, G, GS), device="cuda", dtype=torch.int8)
                        sc = torch.randn((N, G, 1), device="cuda", dtype=torch.float32) * 0.05
                        zp = (torch.randn((N, G, 1), device="cuda", dtype=torch.float32) * 0.2) if has_zp else None

                        out = uf.universal_sdnq_dequant(w_q, sc, zp, dtype)
                        wf = w_q.to(torch.float32)
                        ref = (torch.addcmul(zp, wf, sc) if zp is not None else wf * sc).reshape(N, K).to(dtype)
                        # Triton fuses w*sc+zp into single-rounding FMA (at most 1 ULP of dtype on halfway ties).
                        rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
                        self.assertTrue(torch.allclose(out, ref, atol=1e-4, rtol=rtol))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_mixed_quantized_dense_fullft_qkv_safe(self):
        """Bug #2: Mixed SDNQLinear + nn.Linear in QKV (partial skip_policy) must never crash."""
        # Anima with partial extra_skip on v_proj or q_proj (matches skip_policy="anima_int8_mm")
        for skip_name in ("v_proj", "q_proj"):
            with self.subTest(family="anima", skip=skip_name):
                self._reset_state()
                torch.compiler.reset()
                torch.manual_seed(92)
                base = AnimaTransformer(_mini_anima_params(num_blocks=3)).to("cuda", dtype=torch.bfloat16)
                qcfg = QuantConfig(
                    mode="training",
                    weights_dtype="uint8",
                    group_size=0,
                    use_quantized_matmul=False,
                    extra_skip=[skip_name],
                )
                quantize_module(base, qcfg, torch.device("cuda"), torch.bfloat16)
                ref_m = deepcopy(base)
                uf_m = deepcopy(base)
                ref_m.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")
                uf_m.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")

                uf.apply_universal_fusions(uf_m, device=torch.device("cuda"), printer=lambda _m: None)
                xs, ts, ctx = _make_anima_inputs(torch.device("cuda"), torch.bfloat16)
                o_ref = ref_m(xs, ts, ctx)[0]
                (o_ref.float() ** 2).mean().backward()
                o_uf = uf_m(xs, ts, ctx)[0]
                (o_uf.float() ** 2).mean().backward()
                self.assertTrue(torch.allclose(o_uf, o_ref, atol=6e-2, rtol=4e-2))

                # Also verify regional compile(dynamic=True) succeeds on mixed block!
                uf_m.configure_execution(gradient_checkpointing=False, compile_mode="default", compile_dynamic=True, attention_backend="torch_varlen")
                uf_m.zero_grad(set_to_none=True)
                o_c = uf_m(xs, ts, ctx)[0]
                (o_c.float() ** 2).mean().backward()
                self.assertTrue(torch.allclose(o_c, o_ref, atol=6e-2, rtol=4e-2))

        # MOSS with partial extra_skip on q or v
        for skip_name in ("proj.q", "proj.v"):
            with self.subTest(family="moss", skip=skip_name):
                self._reset_state()
                torch.compiler.reset()
                torch.manual_seed(93)
                base = MOSSImage(_mini_moss_params(num_layers=4)).to("cuda", dtype=torch.bfloat16)
                qcfg = QuantConfig(
                    mode="training",
                    weights_dtype="uint8",
                    group_size=0,
                    use_quantized_matmul=False,
                    extra_skip=[skip_name],
                )
                quantize_module(base, qcfg, torch.device("cuda"), torch.bfloat16)
                ref_m = deepcopy(base)
                uf_m = deepcopy(base)
                ref_m.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")
                uf_m.configure_execution(gradient_checkpointing=False, compile_mode=None, attention_backend="torch_varlen")

                uf.apply_universal_fusions(uf_m, device=torch.device("cuda"), printer=lambda _m: None)
                latents, ts, enc = _make_moss_inputs(torch.device("cuda"), torch.bfloat16)
                o_ref = ref_m(latents, ts, enc)[0]
                sum((o.float() ** 2).mean() for o in o_ref).backward()
                o_uf = uf_m(latents, ts, enc)[0]
                sum((o.float() ** 2).mean() for o in o_uf).backward()
                for a, b in zip(o_uf, o_ref):
                    self.assertTrue(torch.allclose(a, b, atol=6e-2, rtol=4e-2))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_sdnq_dequant_respects_optouts_and_sm70(self):
        """Bug #3: universal_sdnq_dequant must NOT launch Triton when disabled or on SM < 7.5."""
        w_q = torch.randint(0, 256, (64, 2, 128), device="cuda", dtype=torch.uint8)
        sc = torch.randn((64, 2, 1), device="cuda", dtype=torch.float32) * 0.02
        zp = torch.randn((64, 2, 1), device="cuda", dtype=torch.float32) * 0.1
        ref = torch.addcmul(zp, w_q.float(), sc).reshape(64, 256).to(torch.bfloat16)

        class _FailIfLaunched:
            def __getitem__(self, _grid):
                raise AssertionError("Triton SDNQ dequant kernel must not launch when universal fusions are disabled!")

        with patch.object(uf, "_uf_sdnq_dequant_1pass_kernel", _FailIfLaunched()):
            with patch.dict(os.environ, {"BLUFLOW_UNIVERSAL_FUSIONS": "0"}):
                out_env = uf.universal_sdnq_dequant(w_q, sc, zp, torch.bfloat16)
                self.assertEqual((out_env - ref).abs().max().item(), 0.0)

            uf._CAP_CACHE[0] = (7, 0)
            try:
                out_sm70 = uf.universal_sdnq_dequant(w_q, sc, zp, torch.bfloat16)
                self.assertEqual((out_sm70 - ref).abs().max().item(), 0.0)
            finally:
                uf._CAP_CACHE.clear()

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                (tmp_path / "disable_uf.py").write_text(
                    'KERNEL_API_VERSION = 1\ndef register(ctx):\n    ctx.disable_builtin("universal_fusions")\n    return True\n',
                    encoding="utf-8",
                )
                ck.install_custom_kernels(torch.device("cuda"), torch.bfloat16, dirs=[tmp_path], strict=True)
                out_dis = uf.universal_sdnq_dequant(w_q, sc, zp, torch.bfloat16)
                self.assertEqual((out_dis - ref).abs().max().item(), 0.0)
                ck.uninstall_custom_kernels()

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_sdnq_dequant_hook_shape_and_double_quant_guards(self):
        """Bug #4: _fast_sdnq_dequant_call must fall back cleanly on broadcast scales / double-quant / mismatched result_shape."""
        from sdnq.dequantizer import SDNQDequantizer

        torch.manual_seed(94)
        w_q = torch.randint(0, 256, (64, 128), device="cuda", dtype=torch.uint8)
        sc_col = torch.randn((1, 128), device="cuda", dtype=torch.float32) * 0.05
        zp_col = torch.randn((1, 128), device="cuda", dtype=torch.float32) * 0.2
        deq = SDNQDequantizer(result_dtype=torch.bfloat16, result_shape=torch.Size([64, 128]), weights_dtype="uint8")

        ref_col = deq(weight=w_q, scale=sc_col, zero_point=zp_col)
        # Activate universal SDNQ dequant hook
        uf._install_sdnq_dequant_hook()
        out_col = deq(weight=w_q, scale=sc_col, zero_point=zp_col)
        self.assertEqual((out_col - ref_col).abs().max().item(), 0.0)

        # Mismatched result_shape (128, 64) vs weight (64, 128) must fall back to original dequantizer
        deq_shape = SDNQDequantizer(result_dtype=torch.bfloat16, result_shape=torch.Size([128, 64]), weights_dtype="uint8")
        sc_row = torch.randn((64, 1), device="cuda", dtype=torch.float32) * 0.05
        zp_row = torch.randn((64, 1), device="cuda", dtype=torch.float32) * 0.2
        uf._SDNQ_DEQUANT_PATCHED = False
        ref_shape = deq_shape(weight=w_q, scale=sc_row, zero_point=zp_row)
        uf._SDNQ_DEQUANT_PATCHED = True
        out_shape = deq_shape(weight=w_q, scale=sc_row, zero_point=zp_row)
        self.assertEqual(out_shape.shape, ref_shape.shape)
        self.assertEqual((out_shape - ref_shape).abs().max().item(), 0.0)

        # Verify _extract_frozen_sdnq_base rejects broadcast scale and double-quant attrs
        dummy = nn.Module()
        dummy.sdnq_dequantizer = deq
        dummy.bias = None
        dummy.weight = w_q
        dummy.scale = sc_col
        dummy.zero_point = zp_col
        self.assertIsNone(uf._extract_frozen_sdnq_base(dummy, require_cuda=True))

        dummy.scale = sc_row
        dummy.zero_point = zp_row
        self.assertIsNotNone(uf._extract_frozen_sdnq_base(dummy, require_cuda=True))
        dummy.scale_2 = torch.ones((64, 1), device="cuda", dtype=torch.float32)
        self.assertIsNone(uf._extract_frozen_sdnq_base(dummy, require_cuda=True))
        dummy.scale_2 = None
        dummy.zero_point_scale = torch.ones((64, 1), device="cuda", dtype=torch.float32)
        self.assertIsNone(uf._extract_frozen_sdnq_base(dummy, require_cuda=True))


if __name__ == "__main__":
    unittest.main()
