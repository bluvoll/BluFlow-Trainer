"""Regression tests for MOSS-Image 5.08B adapter, optimizer, and export audit fixes.

Covers:
- B4 + B19: DoRA FP32 decomposition, BF16 step-0 identity, default FP32 DoRA on BF16 MOSS,
  and pure PyTorch autograd (no buggy LyCORIS Triton DoRA backward).
- B5: PEFT LoKr logical 2D reshape under 3D grouped SDNQ weights & zero module_dropout fast path.
- B14: Spectrum init via dense_weight() on quantized layers & content-fingerprinted cache keys.
- B28: Strict AdapterConfig / param-group numerical & boolean validation.
- B7 + P4: FP16 plain AdamW rejection, BF16 optimizer warnings, unsupported eps rejection.
- B26: FusedOptimizerGroups skipping empty source subgroups across all Optimi variants.
- B29 + B38 + B39: Cross-backend LoKr reload rejection, source_checkpoint mismatch warning,
  MOSS dotted DoRA exact baking (separated & fused bases), LoKr rank/dense baking,
  heterogeneous-rank absolute alpha warning, alpha-edit provenance for recover_config,
  and SVD resize small-spectrum retention + sqrt FP16 overflow prevention.
- P3 + B42 + B43: Export QKV metadata/warnings & FP32 dora_scale, MOSS shard weight_map
  verification, and block_lr Full-FT resume message.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from trainer.data.dataset import DatasetConfig
from trainer.modeling.export import export_checkpoint
from trainer.modeling.moss_export import fuse_qkv
from trainer.modeling.moss_image import MOSSImage, MOSSParams
from trainer.modeling.moss_loader import load_transformer
from trainer.tools.lora_resize import resize_state
from trainer.tools.recover_config import recover_settings
from trainer.training.adapter_loading import load_adapter_weights
from trainer.training.block_lr import BlockLRConfig
from trainer.training.config import Config, OptimizerConfig
from trainer.training.lycoris import apply_lycoris_lora, dense_weight
from trainer.training.optim import build_optimizer
from trainer.training.params import (
    AdapterConfig,
    ComponentLRs,
    adapter_target_names,
    apply_adapter,
    build_adapter_param_groups,
    build_param_groups,
)
from trainer.training.spectrum_init import spectrum_init
from trainer.ui_core.lora_alpha import BaseModel, LoraFile


def _tiny_moss(dtype: torch.dtype = torch.float32, device: str = "cpu", seed: int = 101) -> MOSSImage:
    torch.manual_seed(seed)
    model = MOSSImage(
        MOSSParams(
            dim=32,
            ffn_dim=64,
            num_heads=2,
            num_layers=2,
            text_dim=16,
            latent_channels=8,
        )
    )
    model.configure_execution(False)
    return model.to(device=device, dtype=dtype)


def _tiny_inputs(dtype: torch.dtype = torch.float32, device: str = "cpu"):
    torch.manual_seed(202)
    xs = [torch.randn(1, 8, 1, 2, 2, device=device, dtype=dtype)]
    t = torch.tensor([0.5], device=device, dtype=torch.float32)
    text = torch.randn(1, 4, 16, device=device, dtype=dtype)
    mask = torch.ones(1, 4, device=device, dtype=torch.bool)
    return xs, t, text, mask


class DoRAFixTests(unittest.TestCase):
    def test_bf16_dora_step0_exact_identity_both_axes_and_frozen_block(self):
        for wd_on_out in (True, False):
            with self.subTest(wd_on_out=wd_on_out):
                model = _tiny_moss(dtype=torch.bfloat16)
                xs, t, text, mask = _tiny_inputs(dtype=torch.bfloat16)
                model.eval()
                with torch.no_grad():
                    base_out = model(xs, t, (text, mask))[0][0].clone()

                cfg = AdapterConfig(
                    kind="lycoris_lora",
                    lycoris_algo="dora",
                    rank=2,
                    alpha=2.0,
                    dtype="bfloat16",
                    lycoris_wd_on_output=wd_on_out,
                    moss_train_text_refiner=False,
                )
                apply_adapter(model, cfg)
                blk = BlockLRConfig(
                    enabled=True,
                    ranges=[
                        dict(start=0, end=0, lr_mul=0.0),
                        dict(start=1, end=1, lr_mul=1.0),
                    ],
                )
                report = build_adapter_param_groups(model, ComponentLRs(), 1e-3, block_lr=blk)
                self.assertTrue(report.groups)

                # Step-0 forward must match the unadapted base exactly (no BF16 eps shrinkage).
                model.eval()
                with torch.no_grad():
                    dora_out = model(xs, t, (text, mask))[0][0]
                torch.testing.assert_close(dora_out, base_out, rtol=0, atol=0)

                # Verify frozen block 0 parameters remain frozen and receive zero grad.
                model.train()
                out = model(xs, t, (text, mask))[0][0]
                out.float().square().mean().backward()
                for name, p in model.named_parameters():
                    if name.startswith("layers.0."):
                        self.assertFalse(p.requires_grad, name)
                        self.assertIsNone(p.grad, name)
                self.assertTrue(
                    any(
                        name.startswith("layers.1.")
                        and "dora_scale" in name
                        and p.grad is not None
                        and torch.isfinite(p.grad).all()
                        for name, p in model.named_parameters()
                    )
                )

    def test_default_fp32_dora_on_bf16_moss_forward_and_backward(self):
        for wd_on_out in (True, False):
            with self.subTest(wd_on_out=wd_on_out):
                model = _tiny_moss(dtype=torch.bfloat16)
                xs, t, text, mask = _tiny_inputs(dtype=torch.bfloat16)
                with torch.no_grad():
                    base_out = model(xs, t, (text, mask))[0][0].clone()

                # Default dtype is "float32" on a BF16 MOSS model.
                cfg = AdapterConfig(
                    kind="lycoris_lora",
                    lycoris_algo="dora",
                    rank=2,
                    alpha=2.0,
                    lycoris_wd_on_output=wd_on_out,
                    moss_train_text_refiner=False,
                )
                self.assertEqual(cfg.dtype, "float32")
                apply_adapter(model, cfg)

                out = model(xs, t, (text, mask))[0][0]
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out.detach(), base_out, rtol=0, atol=0)

                out.float().square().mean().backward()
                grads = [
                    p.grad
                    for n, p in model.named_parameters()
                    if p.requires_grad and ("lora_up" in n or "dora_scale" in n)
                ]
                self.assertTrue(grads)
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.abs().sum().item() > 0 for g in grads))

    def test_dora_autograd_matches_fp64_reference_and_skips_triton_kernel(self):
        # Verify apply_weight_decompose matches true FP64 derivative (||W|| * n^2, not n^3)
        # and never invokes lycoris.functional.general.apply_dora.
        import lycoris.functional.general as lfg

        model = _tiny_moss(dtype=torch.bfloat16)
        apply_adapter(
            model,
            AdapterConfig(
                kind="lycoris_lora",
                lycoris_algo="dora",
                rank=2,
                alpha=2.0,
                dtype="bfloat16",
                moss_train_text_refiner=False,
            ),
        )
        adapter = model.layers[0].proj.q.lycoris_adapter

        def _forbid(*args, **kwargs):
            raise AssertionError("Buggy LyCORIS Triton apply_dora must not be called")

        with mock.patch.object(lfg, "apply_dora", side_effect=_forbid):
            torch.manual_seed(5)
            w = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
            m = torch.rand(32, 1, dtype=torch.float32) + 0.5
            adapter.dora_scale.data = m.clone()

            y = adapter.apply_weight_decompose(w, multiplier=1.0)
            g_out = torch.randn_like(y)
            (y * g_out).sum().backward()
            actual_grad = w.grad.clone()

            # FP64 analytic / autograd reference without +finfo.eps shift.
            w64 = w.detach().double().requires_grad_(True)
            m64 = m.double()
            norm64 = w64.norm(dim=1, keepdim=True)
            y64 = w64 * (m64 / norm64)
            (y64 * g_out.double()).sum().backward()
            torch.testing.assert_close(actual_grad, w64.grad.float(), rtol=1e-5, atol=1e-6)

    def test_non_bypass_locon_never_materializes_base_weight(self):
        model = _tiny_moss(dtype=torch.bfloat16)
        xs, t, text, mask = _tiny_inputs(dtype=torch.bfloat16)
        apply_adapter(
            model,
            AdapterConfig(
                kind="lycoris_lora",
                lycoris_algo="locon",
                lycoris_bypass=False,
                rank=2,
                alpha=2.0,
                dtype="float32",
                moss_train_text_refiner=False,
            ),
        )
        adapters = [m for n, m in model.named_modules() if n.endswith(".lycoris_adapter")]
        self.assertTrue(adapters)
        self.assertTrue(all(not a.bypass_mode and not a.wd for a in adapters))

        calls = 0

        def _spy():
            nonlocal calls
            calls += 1
            raise AssertionError("Non-bypass LoCon must not call _current_weight()")

        for adapter in adapters:
            adapter._current_weight = _spy

        out = model(xs, t, (text, mask))[0][0]
        self.assertEqual(calls, 0)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())
        out.float().square().mean().backward()
        self.assertEqual(calls, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_dora_cuda_bf16_and_fp32_never_calls_triton(self):
        import lycoris.functional.general as lfg

        def _forbid(*args, **kwargs):
            raise AssertionError("Buggy LyCORIS Triton apply_dora must not be called")

        with mock.patch.object(lfg, "apply_dora", side_effect=_forbid):
            # 1. Exact 3072-wide BF16 identity projection (audit B19 repro: old DoRA gave 0.9921875*I).
            lin = nn.Linear(3072, 3072, bias=False).to("cuda", torch.bfloat16)
            with torch.no_grad():
                lin.weight.copy_(torch.eye(3072, device="cuda", dtype=torch.bfloat16))

            class _Host(nn.Module):
                model_family = "moss_image"

                def __init__(self, q):
                    super().__init__()
                    self.layers = nn.ModuleList([nn.Module()])
                    self.layers[0].proj = nn.Module()
                    self.layers[0].proj.q = q

            host = _Host(lin)
            x_id = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                y_base = lin(x_id).clone()
            apply_adapter(
                host,
                AdapterConfig(
                    kind="lycoris_lora",
                    lycoris_algo="dora",
                    rank=8,
                    alpha=8.0,
                    dtype="bfloat16",
                    components=["image_attn"],
                    moss_train_text_refiner=False,
                ),
            )
            with torch.no_grad():
                y_dora = lin(x_id)
            torch.testing.assert_close(y_dora, y_base, rtol=0, atol=0)

            # 2. Full BF16 MOSS forward+backward for both BF16 and default FP32 DoRA,
            # bit-identical at step 0 to zero-init LoCon on the same eager projection path.
            for adapter_dtype in ("bfloat16", "float32"):
                with self.subTest(adapter_dtype=adapter_dtype):
                    model = _tiny_moss(dtype=torch.bfloat16, device="cuda")
                    locon_ref = copy.deepcopy(model)
                    xs, t, text, mask = _tiny_inputs(dtype=torch.bfloat16, device="cuda")
                    apply_adapter(
                        locon_ref,
                        AdapterConfig(
                            kind="lycoris_lora",
                            lycoris_algo="locon",
                            rank=2,
                            alpha=2.0,
                            dtype=adapter_dtype,
                            moss_train_text_refiner=False,
                        ),
                    )
                    apply_adapter(
                        model,
                        AdapterConfig(
                            kind="lycoris_lora",
                            lycoris_algo="dora",
                            rank=2,
                            alpha=2.0,
                            dtype=adapter_dtype,
                            moss_train_text_refiner=False,
                        ),
                    )
                    with torch.no_grad():
                        ref_out = locon_ref(xs, t, (text, mask))[0][0].clone()
                    out = model(xs, t, (text, mask))[0][0]
                    self.assertEqual(out.dtype, torch.bfloat16)
                    torch.testing.assert_close(out.detach(), ref_out, rtol=0, atol=0)
                    out.float().square().mean().backward()
                    self.assertTrue(
                        any(
                            "dora_scale" in n and p.grad is not None and torch.isfinite(p.grad).all()
                            for n, p in model.named_parameters()
                        )
                    )


class PEFTLoKrFixTests(unittest.TestCase):
    def test_peft_lokr_logical_2d_shape_on_3d_grouped_sdnq_width_3072(self):
        class _Grouped3DLinear(nn.Linear):
            """Simulates Standard SDNQ group_size=0 storing a 3072x3072 weight as [3072, 3, 1024]."""

            def __init__(self, in_features: int, out_features: int):
                super().__init__(in_features, out_features, bias=False, device="meta")
                self.weight = nn.Parameter(
                    torch.zeros(out_features, 3, in_features // 3, dtype=torch.uint8),
                    requires_grad=False,
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(*x.shape[:-1], self.out_features, device=x.device, dtype=x.dtype)

        class _Host(nn.Module):
            model_family = "moss_image"

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].proj = nn.Module()
                self.layers[0].proj.q = _Grouped3DLinear(3072, 3072)

            def add_adapter(self, peft_config):
                from peft import get_peft_model

                wrapped = get_peft_model(self, peft_config)
                self.peft_config = wrapped.peft_config

        host = _Host()
        apply_adapter(
            host,
            AdapterConfig(
                kind="lokr",
                rank=16,
                alpha=16.0,
                components=["image_attn"],
                moss_train_text_refiner=False,
            ),
        )
        lokr_layer = host.layers[0].proj.q
        delta = lokr_layer.get_delta_weight("default")
        self.assertEqual(tuple(delta.shape), (3072, 3072))

        x = torch.randn(2, 3072, dtype=torch.float32, requires_grad=True)
        out = lokr_layer(x)
        self.assertEqual(tuple(out.shape), (2, 3072))
        out.square().mean().backward()
        self.assertIsNotNone(x.grad)

    def test_peft_lokr_zero_module_dropout_never_calls_rand_or_skips(self):
        model = _tiny_moss(dtype=torch.float32)
        apply_adapter(
            model,
            AdapterConfig(
                kind="lokr",
                rank=4,
                alpha=4.0,
                dropout=0.0,
                moss_train_text_refiner=False,
            ),
        )
        layer = model.layers[0].proj.q
        with torch.no_grad():
            for p in layer.parameters():
                if p.requires_grad:
                    p.fill_(0.05)

        x = torch.randn(2, 32)
        layer.eval()
        with torch.no_grad():
            expected = layer(x)

        layer.train()
        # Original PEFT LoKr evaluates `torch.rand(1) > 0.0` which returns False when rand == 0.0.
        with mock.patch("torch.rand", return_value=torch.zeros(1)) as mocked_rand:
            with torch.no_grad():
                actual = layer(x)
            self.assertEqual(mocked_rand.call_count, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_peft_lokr_real_sdnq_standard_group0_width_3072_cuda(self):
        from sdnq import SDNQConfig, apply_sdnq_to_module

        class _Host(nn.Module):
            model_family = "moss_image"

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].proj = nn.Module()
                self.layers[0].proj.q = nn.Linear(3072, 3072, bias=False)

            def add_adapter(self, peft_config):
                from peft import get_peft_model

                wrapped = get_peft_model(self, peft_config)
                self.peft_config = wrapped.peft_config

        host = _Host().to("cuda", torch.bfloat16)
        apply_sdnq_to_module(
            host,
            SDNQConfig(weights_dtype="uint8", group_size=0, use_quantized_matmul=False),
        )
        self.assertEqual(tuple(host.layers[0].proj.q.weight.shape), (3072, 3, 1024))
        apply_adapter(
            host,
            AdapterConfig(
                kind="lokr",
                rank=16,
                alpha=16.0,
                dtype="bfloat16",
                components=["image_attn"],
                moss_train_text_refiner=False,
            ),
        )
        layer = host.layers[0].proj.q
        self.assertEqual(tuple(layer.get_delta_weight("default").shape), (3072, 3072))
        x = torch.randn(2, 3072, device="cuda", dtype=torch.bfloat16)
        out = layer(x)
        self.assertEqual(tuple(out.shape), (2, 3072))
        self.assertTrue(torch.isfinite(out).all())
        out.float().square().mean().backward()
        self.assertTrue(
            any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters() if p.requires_grad)
        )


class SpectrumInitFixTests(unittest.TestCase):
    def test_spectrum_init_uses_dense_weight_for_sdnq_and_frozen_int8(self):
        from sdnq.training import SDNQTensor

        class _FakeSDNQLinear(nn.Linear):
            def __init__(self, dense: torch.Tensor):
                super().__init__(dense.shape[1], dense.shape[0], bias=False, device="meta")
                # Store grouped 3D uint8 codes + a dequantizer returning the exact dense weight.
                self.weight = nn.Parameter(
                    torch.randint(0, 255, (dense.shape[0], 2, dense.shape[1] // 2), dtype=torch.uint8),
                    requires_grad=False,
                )
                self.scale = nn.Parameter(torch.ones(dense.shape[0], 1), requires_grad=False)
                self.zero_point = None
                self.svd_up = None
                self.svd_down = None
                self._dense = dense.clone()

                class _Deq:
                    use_quantized_matmul = False
                    weights_dtype = "uint8"
                    group_size = 0
                    use_hadamard = False
                    original_shape = dense.shape

                    def __call__(_self, *args, **kwargs):
                        return self._dense.clone()

                self.sdnq_dequantizer = _Deq()

        class _FakeFrozenINT8(nn.Linear):
            _trainer_sdnq_matmul = True

            def __init__(self, dense: torch.Tensor):
                super().__init__(dense.shape[1], dense.shape[0], bias=False, device="meta")
                scale = dense.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
                q = torch.clamp((dense / scale).round(), -127, 127).to(torch.int8)
                self.weight = nn.Parameter(q, requires_grad=False)
                self.register_buffer("_sdnq_scale", scale.float())
                self.register_buffer("_sdnq_rotation", None)

        torch.manual_seed(9)
        true_w = torch.randn(16, 16, dtype=torch.float32)

        for label, base in (
            ("sdnq_linear", _FakeSDNQLinear(true_w)),
            ("frozen_int8", _FakeFrozenINT8(true_w)),
        ):
            with self.subTest(label=label):
                expected_dense = dense_weight(base).float()
                self.assertEqual(tuple(expected_dense.shape), (16, 16))
                ref_vh = torch.linalg.svd(expected_dense, full_matrices=False)[2][:4]

                lora_a = nn.Linear(16, 4, bias=False)
                with torch.no_grad():
                    lora_a.weight.copy_(torch.randn_like(lora_a.weight))
                orig_norm = lora_a.weight.detach().float().norm().item()

                wrapper = nn.Module()
                wrapper.base_layer = base
                wrapper.lora_A = nn.ModuleDict({"default": lora_a})
                root = nn.Module()
                root.proj = wrapper

                touched = spectrum_init(root, "top")
                self.assertEqual(touched, 1)
                expected_a = ref_vh * (orig_norm / ref_vh.norm())
                # Singular vectors are unique up to row sign; compare row-wise cosine / subspace.
                got = lora_a.weight.detach().float()
                self.assertAlmostEqual(got.norm().item(), orig_norm, places=5)
                proj_got = got.T @ got
                proj_exp = expected_a.T @ expected_a
                torch.testing.assert_close(proj_got, proj_exp, rtol=1e-4, atol=1e-4)

        # Also verify SDNQTensor weights dequantize cleanly through dense_weight().
        lin = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        lin.weight = nn.Parameter(
            SDNQTensor.from_float(lin.weight.detach(), weights_dtype="int8", group_size=-1),
            requires_grad=False,
        )
        dw = dense_weight(lin)
        self.assertEqual(tuple(dw.shape), (16, 16))
        self.assertTrue(dw.is_floating_point())

    def test_spectrum_init_cache_isolates_different_bases(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "spec.pt"

            def _make_model(seed: int):
                m = _tiny_moss(dtype=torch.float32, seed=seed)
                apply_adapter(
                    m,
                    AdapterConfig(kind="lora", rank=2, alpha=2.0, moss_train_text_refiner=False),
                )
                return m

            m1 = _make_model(11)
            m2 = _make_model(22)
            # Same initial lora_A norm so comparison reflects subspace only.
            with torch.no_grad():
                for (_, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                    if p1.requires_grad:
                        p2.copy_(p1)

            spectrum_init(m1, "top", cache=cache_file)
            spectrum_init(m2, "top", cache=cache_file)

            # Reference fresh uncached SVD for m2 must match cached run on m2, NOT m1.
            m2_ref = _make_model(22)
            with torch.no_grad():
                for (n, p_ref), (_, p2) in zip(m2_ref.named_parameters(), m2.named_parameters()):
                    if p_ref.requires_grad and "lora_A" in n:
                        p_ref.copy_(torch.ones_like(p_ref))
                        p_ref.mul_(p2.norm() / p_ref.norm())
            spectrum_init(m2_ref, "top", cache=None)

            a1 = m1.layers[0].proj.q.lora_A["default"].weight.detach()
            a2 = m2.layers[0].proj.q.lora_A["default"].weight.detach()
            a2_ref = m2_ref.layers[0].proj.q.lora_A["default"].weight.detach()
            self.assertFalse(torch.allclose(a1, a2, atol=1e-2))
            torch.testing.assert_close(a2.T @ a2, a2_ref.T @ a2_ref, rtol=1e-4, atol=1e-4)

            store = torch.load(cache_file, map_location="cpu", weights_only=True)
            q_keys = [k for k in store if k.startswith("layers.0.proj.q|top|2|32x32|")]
            self.assertEqual(len(q_keys), 2)


class ParamsValidationFixTests(unittest.TestCase):
    def test_adapter_config_strict_validation(self):
        # PEFT LoRA requires finite positive alpha and positive int rank.
        for bad_alpha in (0, 0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "alpha"):
                AdapterConfig(kind="lora", alpha=bad_alpha)
        for bad_rank in (0, -2, True, 4.0):
            with self.assertRaisesRegex(ValueError, "rank"):
                AdapterConfig(kind="lora", rank=bad_rank)
        for bad_dropout in (-0.1, 1.0, 1.5, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "dropout"):
                AdapterConfig(kind="lora", dropout=bad_dropout)
        # Strict bool for moss_train_text_refiner (reject "false" string and ints).
        for bad_flag in ("false", "true", 0, 1):
            with self.assertRaisesRegex(ValueError, "moss_train_text_refiner"):
                AdapterConfig(kind="lora", moss_train_text_refiner=bad_flag)
        with self.assertRaisesRegex(ValueError, "moss_train_text_refiner"):
            adapter_target_names(_tiny_moss(), ["image_attn"], moss_train_text_refiner="false")

        # Reject nonzero dropout for non-bypass LyCORIS LoCon.
        with self.assertRaisesRegex(ValueError, "lycoris_bypass"):
            AdapterConfig(kind="lycoris_lora", lycoris_algo="locon", lycoris_bypass=False, dropout=0.1)
        # Bypass LoCon with dropout is valid.
        ok = AdapterConfig(kind="lycoris_lora", lycoris_algo="locon", lycoris_bypass=True, dropout=0.1)
        self.assertEqual(ok.dropout, 0.1)

        # Also catch post-init mutation in apply_lycoris_lora.
        mutated = AdapterConfig(kind="lycoris_lora", lycoris_algo="locon", lycoris_bypass=False, dropout=0.0)
        mutated.dropout = 0.2
        with self.assertRaisesRegex(ValueError, "lycoris_bypass"):
            apply_lycoris_lora(_tiny_moss(), mutated)

    def test_param_group_lr_validation_blocks_inf_times_zero(self):
        model = _tiny_moss()
        blk = BlockLRConfig(
            enabled=True,
            ranges=[dict(start=0, end=0, lr_mul=0.0), dict(start=1, end=1, lr_mul=1.0)],
        )
        for bad_lr in (float("inf"), float("nan"), -1e-4, True):
            with self.assertRaisesRegex(ValueError, "default_lr"):
                build_param_groups(model, ComponentLRs(), bad_lr, block_lr=blk)

        apply_adapter(model, AdapterConfig(kind="lora", rank=2, alpha=2.0, moss_train_text_refiner=False))
        for bad_lr in (float("inf"), float("nan"), -1e-4, True):
            with self.assertRaisesRegex(ValueError, "default_lr"):
                build_adapter_param_groups(model, ComponentLRs(), bad_lr, block_lr=blk)
        with self.assertRaisesRegex(ValueError, "weight_decay"):
            build_adapter_param_groups(model, ComponentLRs(), 1e-4, weight_decay=float("inf"))
        with self.assertRaisesRegex(ValueError, "loraplus_lr_ratio"):
            build_adapter_param_groups(model, ComponentLRs(), 1e-4, loraplus_lr_ratio=float("inf"))


class OptimizerAndFusedFixTests(unittest.TestCase):
    def test_plain_adamw_rejects_fp16_and_sdnq_tensor(self):
        from sdnq.training import SDNQTensor

        p16 = nn.Parameter(torch.randn(8, 8, dtype=torch.float16))
        with self.assertRaisesRegex(ValueError, "FP16"):
            build_optimizer([{"params": [p16]}], OptimizerConfig(kind="adamw"))
        with self.assertRaisesRegex(ValueError, "FP16"):
            build_optimizer(
                [{"params": [p16]}],
                OptimizerConfig(kind="adamw", max_grad_norm=0, fused_optimizer_groups=2),
            )

        q = nn.Parameter(SDNQTensor.from_float(torch.randn(16, 16, dtype=torch.bfloat16), weights_dtype="int8", group_size=-1))
        with self.assertRaisesRegex(ValueError, "SDNQ"):
            build_optimizer([{"params": [q]}], OptimizerConfig(kind="adamw"))

    def test_bf16_optimizer_warnings(self):
        p_bf16 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
        p_bf16_2 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))

        # Stock AdamW on BF16 warns once even with fused_optimizer_groups=2.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_optimizer(
                [{"params": [p_bf16, p_bf16_2]}],
                OptimizerConfig(kind="adamw", max_grad_norm=0, fused_optimizer_groups=2),
            )
        adamw_warns = [w for w in caught if "torch.optim.AdamW" in str(w.message)]
        self.assertEqual(len(adamw_warns), 1)

        # optimi_adan default (kahan_sum=False) warns on BF16; kahan_sum=True does not.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_optimizer([{"params": [p_bf16]}], OptimizerConfig(kind="optimi_adan"))
        self.assertTrue(any("optimi_adan" in str(w.message) for w in caught))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_optimizer([{"params": [p_bf16]}], OptimizerConfig(kind="optimi_adan", kahan_sum=True))
        self.assertFalse(any("optimi_adan" in str(w.message) for w in caught))

        # optimi_ranger with BF16 Kahan warns; kahan_sum=False does not.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_optimizer([{"params": [p_bf16]}], OptimizerConfig(kind="optimi_ranger"))
        self.assertTrue(any("optimi_ranger" in str(w.message) for w in caught))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_optimizer([{"params": [p_bf16]}], OptimizerConfig(kind="optimi_ranger", kahan_sum=False))
        self.assertFalse(any("optimi_ranger" in str(w.message) for w in caught))

    def test_sdnq_and_no_eps_optimizers_reject_explicit_eps(self):
        p = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        for kind in ("adamw8bit", "adafactor", "came", "lion", "muon", "sinkgd", "optimi_lion", "optimi_sgd"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "eps"):
                    build_optimizer([{"params": [p]}], OptimizerConfig(kind=kind, eps=1e-6))

    def test_fused_optimi_skips_empty_source_subgroups_all_variants(self):
        optimi_kinds = (
            "optimi_adam",
            "optimi_adamw",
            "optimi_adan",
            "optimi_lion",
            "optimi_radam",
            "optimi_ranger",
            "optimi_sgd",
            "optimi_stableadamw",
        )
        for kind in optimi_kinds:
            with self.subTest(kind=kind):
                used = nn.Parameter(torch.ones(8, 8, dtype=torch.float32))
                unused = nn.Parameter(torch.ones(8, 8, dtype=torch.float32))
                groups = [
                    {"params": [used], "lr": 1e-2, "weight_decay": 0.0, "component": "image_attn"},
                    {"params": [unused], "lr": 2e-2, "weight_decay": 0.0, "component": "text_attn"},
                ]
                cfg = OptimizerConfig(kind=kind, lr=1e-2, max_grad_norm=0, fused_optimizer_groups=1)
                opt = build_optimizer(groups, cfg, param_order=[used, unused])
                # Force foreach=True on CPU so empty param list would definitely crash if unguarded.
                for g in opt.param_groups:
                    g["foreach"] = True
                    g["triton"] = False

                # Hook-driven fused path: only `used` receives a gradient.
                opt.enable_hooks(world_size=1, device="cpu", seed=0)
                opt.begin_step(0, grad_scale=1.0)
                (used * 2.0).sum().backward()
                opt.finish_step()

                self.assertFalse(torch.equal(used.detach(), torch.ones(8, 8)))
                self.assertTrue(torch.equal(unused.detach(), torch.ones(8, 8)))
                # Empty subgroup must not have initialized/incremented its step counter.
                self.assertNotIn("step", opt.optimizers[0].param_groups[1])
                self.assertEqual(len(opt.optimizers[0].param_groups), 2)

                # Direct step() fallback path (hooks removed) must also skip empty subgroups.
                opt.remove_hooks()
                before_used = used.detach().clone()
                used.grad = torch.full_like(used, 0.5)
                unused.grad = None
                opt.step()
                self.assertFalse(torch.equal(used.detach(), before_used))
                self.assertTrue(torch.equal(unused.detach(), torch.ones(8, 8)))
                self.assertEqual(len(opt.optimizers[0].param_groups), 2)


class AdapterLoadingAndToolsFixTests(unittest.TestCase):
    def test_cross_backend_lokr_rejected_and_source_checkpoint_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Export dense LyCORIS LoKr (rank 64, alpha 64) and try loading into PEFT LoKr (rank 128, alpha 64).
            lyc_model = _tiny_moss()
            cfg = Config(dataset=DatasetConfig(path=tmp))
            cfg.train.model_family = "moss_image"
            cfg.adapter = AdapterConfig(
                kind="lycoris_lora",
                lycoris_algo="lokr",
                rank=64,
                alpha=64.0,
                moss_train_text_refiner=False,
            )
            apply_adapter(lyc_model, cfg.adapter)
            export_checkpoint(lyc_model, tmp_path, "lyc_lokr", cfg, torch.float32, 1)

            peft_model = _tiny_moss()
            apply_adapter(
                peft_model,
                AdapterConfig(
                    kind="lokr",
                    rank=128,
                    alpha=64.0,
                    moss_train_text_refiner=False,
                ),
            )
            with self.assertRaisesRegex(ValueError, "LyCORIS.*PEFT|backend"):
                load_adapter_weights(peft_model, tmp_path / "lyc_lokr.safetensors")

            # Also reject stripped-metadata dense LoKr loaded into PEFT LoKr with non-unit alpha/r.
            raw_state = load_file(tmp_path / "lyc_lokr.safetensors")
            stripped_path = tmp_path / "stripped_lokr.safetensors"
            save_file(raw_state, stripped_path)
            with self.assertRaisesRegex(ValueError, "peft_lokr_dense_scale|strength"):
                load_adapter_weights(peft_model, stripped_path)

            # Reverse direction: PEFT LoKr -> LyCORIS LoKr rejected.
            peft_cfg = Config(dataset=DatasetConfig(path=tmp))
            peft_cfg.train.model_family = "moss_image"
            peft_cfg.adapter = AdapterConfig(
                kind="lokr",
                rank=64,
                alpha=64.0,
                moss_train_text_refiner=False,
            )
            peft_src = _tiny_moss()
            apply_adapter(peft_src, peft_cfg.adapter)
            export_checkpoint(
                peft_src,
                tmp_path,
                "peft_lokr",
                peft_cfg,
                torch.float32,
                1,
                runtime={"source_checkpoint": {"name": "base_a.safetensors", "md5": "aaaa1111bbbb2222"}},
            )
            with self.assertRaisesRegex(ValueError, "PEFT.*LyCORIS|backend"):
                load_adapter_weights(lyc_model, tmp_path / "peft_lokr.safetensors")

            # Source checkpoint hash mismatch warns, while matching hash stays quiet.
            peft_dst = _tiny_moss()
            apply_adapter(peft_dst, peft_cfg.adapter)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                load_adapter_weights(
                    peft_dst,
                    tmp_path / "peft_lokr.safetensors",
                    source_checkpoint={"name": "base_b.safetensors", "md5": "cccc3333dddd4444"},
                )
            self.assertTrue(any("source_checkpoint" in str(w.message) for w in caught))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                load_adapter_weights(
                    peft_dst,
                    tmp_path / "peft_lokr.safetensors",
                    source_checkpoint={"name": "base_a.safetensors", "md5": "aaaa1111bbbb2222"},
                )
            self.assertFalse(any("source_checkpoint" in str(w.message) for w in caught))

    def test_lora_alpha_moss_dotted_dora_bake_separated_and_fused_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            torch.manual_seed(77)
            base_sep = {
                "layers.0.proj.q.weight": torch.randn(8, 8, dtype=torch.float32),
                "layers.0.proj.k.weight": torch.randn(8, 8, dtype=torch.float32),
                "layers.0.proj.v.weight": torch.randn(8, 8, dtype=torch.float32),
                "layers.0.proj.o.weight": torch.randn(8, 8, dtype=torch.float32),
            }
            base_fused = {
                "layers.0.proj.qkv.weight": torch.cat(
                    [base_sep[f"layers.0.proj.{p}.weight"] for p in ("q", "k", "v")], dim=0
                ),
                "layers.0.proj.o.weight": base_sep["layers.0.proj.o.weight"],
            }
            sep_path = tmp_path / "base_sep.safetensors"
            fused_path = tmp_path / "base_fused.safetensors"
            save_file(base_sep, sep_path)
            save_file(base_fused, fused_path)

            # Build a native dotted MOSS DoRA checkpoint.
            dora_state = {}
            for p in ("q", "k", "v", "o"):
                w = base_sep[f"layers.0.proj.{p}.weight"]
                norms = w.norm(dim=1, keepdim=True) * 1.15
                prefix = f"diffusion_model.layers.0.proj.{p}"
                dora_state[prefix + ".lora_down.weight"] = torch.randn(2, 8, dtype=torch.float32)
                dora_state[prefix + ".lora_up.weight"] = torch.randn(8, 2, dtype=torch.float32)
                dora_state[prefix + ".dora_scale"] = norms.to(torch.float32)
                dora_state[prefix + ".alpha"] = torch.tensor(2.0, dtype=torch.float32)
            dora_path = tmp_path / "moss_dora.safetensors"
            save_file(dora_state, dora_path)

            lora_file = LoraFile(dora_path)
            patches_sep, warn_sep = lora_file.dora_bake(1.5, BaseModel(sep_path))
            patches_fused, warn_fused = lora_file.dora_bake(1.5, BaseModel(fused_path))

            self.assertEqual(warn_sep, [])
            self.assertEqual(warn_fused, [])
            self.assertEqual(len(patches_sep), 8)  # 4 modules * (dora_scale + lora_up)
            self.assertEqual(set(patches_sep), set(patches_fused))
            for k in patches_sep:
                np.testing.assert_allclose(patches_sep[k], patches_fused[k], rtol=1e-6, atol=1e-6)

    def test_lora_alpha_lokr_rank_extraction_and_dense_bake(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Decomposed LoKr: lokr_w1 is (16, 16), lokr_w2_b has rank 4 -> rank must be 4, not 16.
            decomp_path = tmp_path / "decomp_lokr.safetensors"
            save_file(
                {
                    "diffusion_model.layers.0.proj.q.lokr_w1": torch.randn(16, 16),
                    "diffusion_model.layers.0.proj.q.lokr_w2_a": torch.randn(32, 4),
                    "diffusion_model.layers.0.proj.q.lokr_w2_b": torch.randn(4, 32),
                    "diffusion_model.layers.0.proj.q.alpha": torch.tensor(4.0),
                },
                decomp_path,
            )
            decomp = LoraFile(decomp_path)
            self.assertEqual(decomp.alphas["diffusion_model.layers.0.proj.q.alpha"][3], 4)
            self.assertEqual(decomp.dense_lokr_modules, [])

            # Dense LoKr: both lokr_w1 and lokr_w2 present -> rank is None, detected as dense LoKr.
            dense_path = tmp_path / "dense_lokr.safetensors"
            w1 = torch.randn(8, 8)
            w2 = torch.randn(4, 4)
            save_file(
                {
                    "diffusion_model.layers.0.proj.q.lokr_w1": w1,
                    "diffusion_model.layers.0.proj.q.lokr_w2": w2,
                    "diffusion_model.layers.0.proj.q.alpha": torch.tensor(64.0),
                },
                dense_path,
            )
            dense = LoraFile(dense_path)
            self.assertIsNone(dense.alphas["diffusion_model.layers.0.proj.q.alpha"][3])
            self.assertEqual(dense.dense_lokr_modules, ["diffusion_model.layers.0.proj.q"])
            self.assertTrue(dense.alpha_edit_warnings("set"))

            patches = dense.lokr_dense_bake(1.5)
            np.testing.assert_allclose(
                patches["diffusion_model.layers.0.proj.q.lokr_w1"],
                w1.numpy() * 1.5,
                rtol=1e-6,
                atol=1e-6,
            )

    def test_lora_alpha_heterogeneous_rank_warning_and_recover_config_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Fused QKV rank 6 / alpha 6 alongside ordinary rank 2 / alpha 2.
            state = {
                "diffusion_model.layers.0.proj.qkv.lora_down.weight": torch.randn(6, 8),
                "diffusion_model.layers.0.proj.qkv.lora_up.weight": torch.randn(24, 6),
                "diffusion_model.layers.0.proj.qkv.alpha": torch.tensor(6.0),
                "diffusion_model.layers.0.proj.o.lora_down.weight": torch.randn(2, 8),
                "diffusion_model.layers.0.proj.o.lora_up.weight": torch.randn(8, 2),
                "diffusion_model.layers.0.proj.o.alpha": torch.tensor(2.0),
            }
            training_cfg = json.dumps(
                {
                    "train": {"model_family": "moss_image"},
                    "dataset": {"path": "images"},
                    "adapter": {"kind": "lycoris_lora", "rank": 2, "alpha": 2.0},
                }
            )
            src = tmp_path / "fused.safetensors"
            save_file(state, src, metadata={"training_config": training_cfg})

            lf = LoraFile(src)
            self.assertTrue(lf.has_heterogeneous_ranks())
            self.assertTrue(any("heterogeneous ranks" in w for w in lf.alpha_edit_warnings("set")))

            # Uniform absolute alpha edit must emit a warning and record edit provenance.
            abs_out = tmp_path / "abs.safetensors"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lf.save_as(abs_out, new_alpha_for=lambda n, cur, r: 2.0)
            self.assertTrue(any("heterogeneous ranks" in str(w.message) for w in caught))

            # Multiplicative bake preserves relative strength (no heterogeneous warning)
            # and is still flagged as edited for recover_config.
            mul_out = tmp_path / "mul.safetensors"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lf.save_as(mul_out, new_alpha_for=lambda n, cur, r: cur * 1.5)
            self.assertFalse(any("heterogeneous ranks" in str(w.message) for w in caught))

            with safe_open(mul_out, framework="pt") as reader:
                meta = reader.metadata()
                self.assertIn("bluflow_alpha_edit", meta)
                history = json.loads(meta["bluflow_alpha_edit"])
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0]["edited_alphas"], 2)

            _, notes = recover_settings(mul_out)
            self.assertTrue(any("edited after training" in note for note in notes))

    def test_lora_resize_small_spectrum_and_fp16_sqrt_split(self):
        # Small nonzero 4-direction spectrum (5e-7) must retain all 4 directions at 0.99, not rank 1!
        small = {
            "layer.lora_down.weight": torch.eye(4, dtype=torch.float32),
            "layer.lora_up.weight": torch.diag(torch.full((4,), 5e-7, dtype=torch.float32)),
            "layer.alpha": torch.tensor(4.0),
        }
        resized, report = resize_state(small, method="sv_fro", threshold=0.99)
        self.assertEqual(report["modules"]["layer"]["rank"], 4)
        self.assertAlmostEqual(report["modules"]["layer"]["retained_fro"], 1.0, places=6)

        # Exact zero still reduces to rank 1.
        zero = {
            "layer.lora_down.weight": torch.eye(4, dtype=torch.float32),
            "layer.lora_up.weight": torch.zeros(4, 4, dtype=torch.float32),
            "layer.alpha": torch.tensor(4.0),
        }
        z_res, z_rep = resize_state(zero, method="sv_fro", threshold=0.99)
        self.assertEqual(z_rep["modules"]["layer"]["rank"], 1)
        self.assertEqual(torch.count_nonzero(z_res["layer.lora_up.weight"]).item(), 0)

        # FP16 rank-1 factors whose singular value exceeds FP16 max (65504) stay finite via sqrt split!
        fp16_state = {
            "layer.lora_down.weight": torch.full((1, 4), 256.0, dtype=torch.float16),
            "layer.lora_up.weight": torch.full((4, 1), 200.0, dtype=torch.float16),
            "layer.alpha": torch.tensor(1.0),
        }
        res_fp16, _ = resize_state(fp16_state, rank=1)
        self.assertTrue(torch.isfinite(res_fp16["layer.lora_down.weight"]).all())
        self.assertTrue(torch.isfinite(res_fp16["layer.lora_up.weight"]).all())
        expected_prod = fp16_state["layer.lora_up.weight"].float() @ fp16_state["layer.lora_down.weight"].float()
        actual_prod = res_fp16["layer.lora_up.weight"].float() @ res_fp16["layer.lora_down.weight"].float()
        torch.testing.assert_close(actual_prod, expected_prod, rtol=1e-2, atol=1.0)

        # Unrepresentable overflow (even sqrt > FP16 max) must raise ValueError instead of silent inf.
        huge_fp16 = {
            "layer.lora_down.weight": torch.full((1, 4), 256.0, dtype=torch.float16),
            "layer.lora_up.weight": torch.full((4, 1), 200.0, dtype=torch.float16),
            "layer.alpha": torch.tensor(1e8),
        }
        with self.assertRaisesRegex(ValueError, "overflow|nonfinite"):
            resize_state(huge_fp16, rank=1)


class ExportShardAndBlockLRFixTests(unittest.TestCase):
    def test_export_dora_fp32_scale_and_moss_qkv_warnings_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. DoRA BF16 export preserves FP32 dora_scale and alpha.
            model = _tiny_moss(dtype=torch.bfloat16)
            cfg = Config(dataset=DatasetConfig(path=tmp))
            cfg.train.model_family = "moss_image"
            cfg.adapter = AdapterConfig(
                kind="lycoris_lora",
                lycoris_algo="dora",
                rank=2,
                alpha=2.0,
                dtype="bfloat16",
                moss_train_text_refiner=False,
            )
            apply_adapter(model, cfg.adapter)
            export_checkpoint(model, tmp_path, "dora_bf16", cfg, torch.bfloat16, 1)
            exported = load_file(tmp_path / "dora_bf16.safetensors")
            dora_keys = [k for k in exported if k.endswith(".dora_scale")]
            self.assertTrue(dora_keys)
            self.assertTrue(all(exported[k].dtype == torch.float32 for k in dora_keys))

            # Explicit fused QKV on DoRA must fail directly in export_checkpoint.
            cfg.train.moss_qkv_format = "fused"
            with self.assertRaisesRegex(ValueError, "Fused QKV"):
                export_checkpoint(model, tmp_path, "dora_bad", cfg, torch.bfloat16, 1)

            # 2. Fused directory Full-FT warns about stock diffusers separated expectation.
            ft_model = _tiny_moss(dtype=torch.float32)
            ft_cfg = Config(dataset=DatasetConfig(path=tmp))
            ft_cfg.train.model_family = "moss_image"
            ft_cfg.adapter = AdapterConfig(kind="none")
            ft_cfg.train.save_native = False
            ft_cfg.train.moss_qkv_format = "auto"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                export_checkpoint(ft_model, tmp_path, "ft", ft_cfg, torch.float32, 1)
            self.assertTrue(any("save_native=false" in str(w.message) for w in caught))
            config_json = json.loads((tmp_path / "transformer" / "config.json").read_text())
            self.assertTrue(config_json["fused_qkv"])

            # Separated directory Full-FT emits no warning and writes fused_qkv=False.
            ft_cfg.train.moss_qkv_format = "separated"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                export_checkpoint(ft_model, tmp_path / "sep", "ft", ft_cfg, torch.float32, 1)
            self.assertEqual(caught, [])
            sep_cfg_json = json.loads((tmp_path / "sep" / "transformer" / "config.json").read_text())
            self.assertFalse(sep_cfg_json["fused_qkv"])

    def test_moss_loader_verifies_shard_weight_map_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "transformer"
            tdir.mkdir()
            model = _tiny_moss(dtype=torch.float32)
            (tdir / "config.json").write_text(json.dumps(asdict(model.params)))
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            keys = sorted(sd)
            mid = len(keys) // 2
            shard1 = {k: sd[k] for k in keys[:mid]}
            shard2 = {k: sd[k] for k in keys[mid:]}
            save_file(shard1, tdir / "model-00001-of-00002.safetensors")
            save_file(shard2, tdir / "model-00002-of-00002.safetensors")

            weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
            weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
            index_path = tdir / "diffusion_pytorch_model.safetensors.index.json"
            index_path.write_text(json.dumps({"weight_map": weight_map}))

            # Valid sharded checkpoint loads cleanly.
            reloaded = load_transformer(root, tdir, torch.float32)
            for k, v in sd.items():
                torch.testing.assert_close(reloaded.state_dict()[k], v, rtol=0, atol=0)

            # Corrupt weight_map: assign one shard1 key to shard2 -> must fail!
            bad_map = dict(weight_map)
            bad_map[keys[0]] = "model-00002-of-00002.safetensors"
            index_path.write_text(json.dumps({"weight_map": bad_map}))
            with self.assertRaisesRegex(ValueError, "weight_map"):
                load_transformer(root, tdir, torch.float32)

            # Corrupt weight_map: phantom key missing from shard -> must fail!
            bad_map2 = dict(weight_map)
            bad_map2["nonexistent.weight"] = "model-00001-of-00002.safetensors"
            index_path.write_text(json.dumps({"weight_map": bad_map2}))
            with self.assertRaisesRegex(ValueError, "weight_map"):
                load_transformer(root, tdir, torch.float32)

    def test_block_lr_resume_error_guides_to_transformer_path(self):
        cfg = BlockLRConfig(enabled=True, ranges=[dict(start=0, end=41, lr_mul=0.5)])
        with self.assertRaises(ValueError) as ctx:
            cfg.check_resume([1.0] * 42)
        msg = str(ctx.exception)
        self.assertIn("block LR multipliers changed", msg)
        self.assertIn("train.transformer_path", msg)
        self.assertIn("train.model_path", msg)


if __name__ == "__main__":
    unittest.main()
