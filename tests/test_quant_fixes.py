"""Regression tests for quantization, calibration, Triton cache, and CPU-only import fixes."""
from __future__ import annotations

from contextlib import nullcontext
import copy
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import torch
from torch import nn
import torch.nn.functional as F

from trainer.training import int8_calibration as cal
from trainer.training.quant import (
    QuantConfig,
    build_sdnq_config,
    quantize_module,
    quantized_layer_report,
    text_encoder_quant_config,
)


class QuantConfigAndCPUFixesTests(unittest.TestCase):
    def test_b28_strict_bool_and_numeric_validation(self):
        # Valid configurations
        self.assertIs(QuantConfig(use_quantized_matmul=True).use_quantized_matmul, True)
        self.assertIs(QuantConfig(use_quantized_matmul=False).use_quantized_matmul, False)
        self.assertEqual(QuantConfig(use_quantized_matmul="auto").use_quantized_matmul, "auto")
        self.assertIs(QuantConfig(use_hadamard=True).use_hadamard, True)
        self.assertIs(QuantConfig(use_stochastic_rounding=False).use_stochastic_rounding, False)
        self.assertEqual(QuantConfig(dynamic_loss_threshold=0.05).dynamic_loss_threshold, 0.05)

        # Reject non-bool ints/strings for bool flags
        for bad in (1, 0, "true", "false", None):
            with self.subTest(field="use_quantized_matmul", bad=bad):
                with self.assertRaises(ValueError):
                    QuantConfig(use_quantized_matmul=bad)
        for field_name in ("use_hadamard", "use_stochastic_rounding", "quantize_text_encoder"):
            for bad in (1, 0, "true", "false", None):
                with self.subTest(field=field_name, bad=bad):
                    with self.assertRaises(ValueError):
                        QuantConfig(**{field_name: bad})
        for bad in (True, False, 1.5, "0"):
            with self.subTest(field="group_size", bad=bad):
                with self.assertRaises(ValueError):
                    QuantConfig(group_size=bad)
        for bad in (True, False, 0, -0.1, float("nan"), float("inf"), "0.1"):
            with self.subTest(field="dynamic_loss_threshold", bad=bad):
                with self.assertRaises(ValueError):
                    QuantConfig(dynamic_loss_threshold=bad)

    def test_b28_dynamic_loss_threshold_enabled_or_rejected(self):
        cpu = torch.device("cpu")
        # Frozen storage-only SDNQ enables use_dynamic_quantization=True
        cfg_ok = QuantConfig(
            mode="frozen", weights_dtype="int4", use_quantized_matmul=False,
            dynamic_loss_threshold=0.05,
        )
        sdnq_cfg = build_sdnq_config(cfg_ok, cpu, is_training=False, use_qmm=False)
        self.assertTrue(sdnq_cfg.use_dynamic_quantization)
        self.assertAlmostEqual(sdnq_cfg.dynamic_loss_threshold, 0.05)

        # Without threshold, dynamic quantization stays off
        cfg_none = QuantConfig(mode="frozen", weights_dtype="uint8", use_quantized_matmul=False)
        sdnq_none = build_sdnq_config(cfg_none, cpu, is_training=False, use_qmm=False)
        self.assertFalse(sdnq_none.use_dynamic_quantization)

        # Training mode rejects dynamic_loss_threshold instead of silently ignoring it
        cfg_train = QuantConfig(mode="training", dynamic_loss_threshold=0.05)
        with self.assertRaisesRegex(ValueError, "dynamic_loss_threshold"):
            build_sdnq_config(cfg_train, cpu, is_training=True, use_qmm=False)

        # ConvRot rejects dynamic_loss_threshold
        cfg_conv = QuantConfig(mode="frozen", backend="convrot", dynamic_loss_threshold=0.05)
        with self.assertRaisesRegex(ValueError, "dynamic_loss_threshold"):
            build_sdnq_config(cfg_conv, cpu, is_training=False, use_qmm=False)

        # Functional check on CPU: very tight threshold keeps layer unquantized / higher precision
        torch.manual_seed(0)
        lin_tight = nn.Sequential(nn.Linear(256, 256, bias=False))
        lin_loose = copy.deepcopy(lin_tight)
        lin_tight = quantize_module(
            lin_tight,
            QuantConfig(
                mode="frozen", weights_dtype="int4", use_quantized_matmul=False,
                dynamic_loss_threshold=1e-9,
            ),
            cpu, torch.float32,
        )
        lin_loose = quantize_module(
            lin_loose,
            QuantConfig(
                mode="frozen", weights_dtype="int4", use_quantized_matmul=False,
                dynamic_loss_threshold=1.0,
            ),
            cpu, torch.float32,
        )
        # Under 1e-9 threshold, int4 cannot satisfy loss so SDNQ either skips or upgrades dtype
        loose_dtype = lin_loose[0].sdnq_dequantizer.weights_dtype
        tight_dq = getattr(lin_tight[0], "sdnq_dequantizer", None)
        self.assertEqual(loose_dtype, "int4")
        self.assertTrue(tight_dq is None or tight_dq.weights_dtype != "int4")

    def test_b18_text_encoder_quant_config_is_deterministic(self):
        cfg = QuantConfig(
            mode="training",
            weights_dtype="uint8",
            quantize_text_encoder=True,
            use_stochastic_rounding=True,
        )
        te_cfg = text_encoder_quant_config(cfg)
        self.assertIsNotNone(te_cfg)
        self.assertIs(te_cfg.use_stochastic_rounding, False)
        self.assertIs(te_cfg.use_quantized_matmul, False)
        self.assertIs(te_cfg.use_hadamard, False)
        self.assertEqual(te_cfg.mode, "frozen")

        # Quantizing identical weights under different RNG seeds must be bit-identical
        torch.manual_seed(1)
        base = nn.Sequential(nn.Linear(256, 256, bias=False))
        m1 = copy.deepcopy(base)
        m2 = copy.deepcopy(base)
        torch.manual_seed(42)
        m1 = quantize_module(m1, te_cfg, torch.device("cpu"), torch.float32, False)
        torch.manual_seed(43)
        m2 = quantize_module(m2, te_cfg, torch.device("cpu"), torch.float32, False)
        self.assertTrue(torch.equal(m1[0].weight, m2[0].weight))
        self.assertTrue(torch.equal(m1[0].scale, m2[0].scale))
        if m1[0].zero_point is not None:
            self.assertTrue(torch.equal(m1[0].zero_point, m2[0].zero_point))

    def test_p1_training_mode_without_stochastic_rounding_warns(self):
        m = nn.Sequential(nn.Linear(256, 256, bias=False))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            quantize_module(
                m,
                QuantConfig(
                    mode="training", weights_dtype="int8",
                    use_quantized_matmul=False, use_stochastic_rounding=False,
                ),
                torch.device("cpu"), torch.float32, False,
            )
        self.assertTrue(
            any("use_stochastic_rounding" in str(w.message) for w in caught),
            f"Expected stochastic rounding warning, got {[str(w.message) for w in caught]}",
        )

        m_sr = nn.Sequential(nn.Linear(256, 256, bias=False))
        with warnings.catch_warnings(record=True) as caught_sr:
            warnings.simplefilter("always")
            quantize_module(
                m_sr,
                QuantConfig(
                    mode="training", weights_dtype="int8",
                    use_quantized_matmul=False, use_stochastic_rounding=True,
                ),
                torch.device("cpu"), torch.float32, False,
            )
        self.assertFalse(any("use_stochastic_rounding" in str(w.message) for w in caught_sr))

    def test_b17_skip_policy_mlp_down_skips_moss_ffn_down(self):
        from trainer.modeling.moss_image import MOSSImage, MOSSParams

        torch.manual_seed(0)
        params = MOSSParams(dim=256, ffn_dim=512, num_heads=4, num_layers=5, text_dim=128, latent_channels=16)
        m_default = MOSSImage(params)
        m_default = quantize_module(
            m_default,
            QuantConfig(mode="frozen", weights_dtype="uint8", use_quantized_matmul=False, skip_policy="default"),
            torch.device("cpu"), torch.float32, False,
        )
        nq_def, _, skipped_def = quantized_layer_report(m_default)
        # Blocks 1 & 2 eligible (blocks 0, 3, 4 protected) -> 2 * 6 = 12 quantized
        self.assertEqual(nq_def, 12)
        self.assertNotIn("layers.1.proj.ffn_down", skipped_def)
        self.assertNotIn("layers.2.proj.ffn_down", skipped_def)

        m_mlp = MOSSImage(params)
        m_mlp = quantize_module(
            m_mlp,
            QuantConfig(mode="frozen", weights_dtype="uint8", use_quantized_matmul=False, skip_policy="mlp_down"),
            torch.device("cpu"), torch.float32, False,
        )
        nq_mlp, _, skipped_mlp = quantized_layer_report(m_mlp)
        # 0 MOSS ffn_down layers quantized -> 2 * 5 = 10 quantized
        self.assertEqual(nq_mlp, 10)
        ffn_down_names = [n for n, _ in m_mlp.named_modules() if n.endswith(".ffn_down")]
        self.assertTrue(ffn_down_names)
        for name in ffn_down_names:
            self.assertIn(name, skipped_mlp)
            mod = m_mlp.get_submodule(name)
            self.assertFalse(hasattr(mod, "sdnq_dequantizer"))

    def test_b1_frozen_storage_sdnq_cpu_differentiable(self):
        from sdnq.utils import get_sdnq_params

        torch.manual_seed(11)
        for qmm in (False, "auto"):
            with self.subTest(use_quantized_matmul=qmm):
                layer = nn.Sequential(
                    nn.Linear(256, 256, bias=True),
                    nn.Linear(256, 256, bias=False),
                )
                layer = quantize_module(
                    layer,
                    QuantConfig(mode="frozen", weights_dtype="uint8", use_quantized_matmul=qmm),
                    torch.device("cpu"), torch.float32,
                )
                self.assertEqual(quantized_layer_report(layer)[0], 2)
                # Ensure weights remain frozen
                self.assertFalse(layer[0].weight.requires_grad)
                self.assertFalse(layer[1].weight.requires_grad)

                x = torch.randn(4, 256, requires_grad=True)
                y = layer(x)
                self.assertTrue(y.requires_grad)
                grad_out = torch.randn_like(y)
                y.backward(grad_out)
                self.assertIsNotNone(x.grad)
                self.assertGreater(x.grad.norm().item(), 0.0)

                # Compare against exact dense dequantized reference
                w0 = layer[0].sdnq_dequantizer(**get_sdnq_params(layer[0])).detach()
                w1 = layer[1].sdnq_dequantizer(**get_sdnq_params(layer[1])).detach()
                x_ref = x.detach().clone().requires_grad_(True)
                y_ref = F.linear(F.linear(x_ref, w0, layer[0].bias.detach()), w1, None)
                y_ref.backward(grad_out)
                torch.testing.assert_close(y.detach(), y_ref.detach(), rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

                # Inference no_grad path matches exactly
                with torch.no_grad():
                    y_ng = layer(x.detach())
                torch.testing.assert_close(y_ng, y.detach(), rtol=0, atol=0)

    def test_b44_cpu_only_import_without_triton(self):
        script = (
            "import sys, torch\n"
            "sys.modules['triton'] = None\n"
            "sys.modules['triton.language'] = None\n"
            "from trainer.modeling.moss_image import MOSSImage, MOSSParams, sm89_kernels_enabled\n"
            "assert not sm89_kernels_enabled(torch.device('cpu'))\n"
            "assert not sm89_kernels_enabled(torch.device('cuda:0'))\n"
            "m = MOSSImage(MOSSParams(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, latent_channels=8))\n"
            "xs = [torch.randn(1, 8, 1, 2, 2)]\n"
            "t = torch.tensor([0.5])\n"
            "txt = torch.randn(1, 4, 32)\n"
            "mask = torch.ones(1, 4, dtype=torch.bool)\n"
            "out = m(xs, t, (txt, mask))[0][0]\n"
            "out.square().mean().backward()\n"
            "print('OK', tuple(out.shape))\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("OK (1, 8, 1, 2, 2)", res.stdout)

        # Also test moss_image import guard if sm89_kernels itself fails to import
        script_guard = (
            "import sys, torch\n"
            "sys.modules['trainer.training.sm89_kernels'] = None\n"
            "from trainer.modeling.moss_image import sm89_kernels_enabled, apply_sm89_adaln_qkv\n"
            "assert not sm89_kernels_enabled(torch.device('cpu'))\n"
            "assert apply_sm89_adaln_qkv(None, None, None, None, None, None, None) is None\n"
            "print('GUARD_OK')\n"
        )
        res_guard = subprocess.run(
            [sys.executable, "-c", script_guard],
            capture_output=True, text=True, check=False,
        )
        # Note: frozen_matmul imports sm89_kernels, so simulate only sm89_kernels failing after frozen_matmul
        if res_guard.returncode != 0:
            # Verify moss_image handles ImportError from sm89_kernels specifically
            script_guard2 = (
                "import sys, types, torch\n"
                "fm = types.ModuleType('trainer.training.frozen_matmul')\n"
                "fm.apply_shared_frozen_qkv = lambda *a, **k: None\n"
                "fm.apply_sm89_frozen_ffn = lambda *a, **k: None\n"
                "fm.apply_sm89_frozen_linear = lambda *a, **k: None\n"
                "sys.modules['trainer.training.frozen_matmul'] = fm\n"
                "sys.modules['trainer.training.sm89_kernels'] = None\n"
                "from trainer.modeling.moss_image import sm89_kernels_enabled, apply_sm89_adaln_qkv\n"
                "assert not sm89_kernels_enabled(torch.device('cpu'))\n"
                "assert apply_sm89_adaln_qkv(None, None, None, None, None, None, None) is None\n"
                "print('GUARD_OK')\n"
            )
            res_guard2 = subprocess.run(
                [sys.executable, "-c", script_guard2],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_guard2.returncode, 0, f"stderr={res_guard2.stderr}")
            self.assertIn("GUARD_OK", res_guard2.stdout)

    def test_b41_triton_cache_validates_json_structure(self):
        try:
            from triton import knobs
            from triton.runtime.cache import FileCacheManager
            from trainer.training.triton_cache import RecoveringFileCacheManager
        except ImportError:
            self.skipTest("Triton not installed")

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(knobs.cache, "dir", tmp):
                mgr = RecoveringFileCacheManager("test-kernel-b41")
                child = mgr.put(b"kernel bytes", "kernel.cubin")
                bad_payloads = [
                    b"",
                    b'{"child_paths":',
                    b"\xff",
                    b"null",
                    b"[]",
                    b"123",
                    b'"hello"',
                    b"{}",
                    b'{"child_paths": null}',
                    b'{"child_paths": []}',
                    b'{"child_paths": "str"}',
                    b'{"child_paths": {"kernel.cubin": 123}}',
                    b'{"child_paths": {"kernel.cubin": null}}',
                ]
                for payload in bad_payloads:
                    with self.subTest(payload=payload):
                        index = Path(mgr.put(payload, "__grp__kernel.json"))
                        with self.assertLogs("trainer.training.triton_cache", level=logging.WARNING):
                            self.assertIsNone(mgr.get_group("kernel.json"))
                        # File is preserved (no unlink race with other DDP ranks)
                        self.assertEqual(index.read_bytes(), payload)

                # Valid group still works cleanly with no warnings
                mgr.put_group("kernel.json", {"kernel.cubin": child})
                self.assertEqual(mgr.get_group("kernel.json"), {"kernel.cubin": child})

                # PermissionError still propagates
                with patch.object(FileCacheManager, "get_group", side_effect=PermissionError("denied")):
                    with self.assertRaises(PermissionError):
                        mgr.get_group("missing.json")

    def test_b41_int8_calibration_clears_stale_tile_cache_on_deactivate(self):
        tile = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, GROUP_SIZE_M=8, num_warps=4, num_stages=2)
        ident = dict(
            schema=cal.SCHEMA, gpu="Mock", uuid="GPU-0", torch="test", driver="test",
            shapes=[[256, 256, False]], tokens=[512, 4096], candidates=[tile],
        )
        prof = dict(
            identity=ident,
            entries=[
                dict(m=m, n=256, k=256, contiguous=False, tile=copy.deepcopy(tile), ms=0.1)
                for m in (512, 4096)
            ],
        )
        cal.clear_active()
        try:
            dev0 = torch.device("cuda:0")
            dev1 = torch.device("cuda:1")
            cal.activate(dev0, prof)
            cal.activate(dev1, prof)
            self.assertEqual(cal.select_tile(dev0, 513, 256, 256, False), tile)
            self.assertEqual(cal.select_tile(dev1, 513, 256, 256, False), tile)

            # Deactivating dev1 via _prepare(..., mode='off') must invalidate dev1's cached tiles
            with patch.object(torch.cuda, "device", lambda d: nullcontext()):
                self.assertIsNone(cal._prepare(dev1, [(256, 256, False)], mode="off"))
            self.assertIsNone(cal.select_tile(dev1, 513, 256, 256, False))
            self.assertFalse(any(k[0] == 1 for k in cal._TILE_CACHE))
            # dev0 remains intact
            self.assertEqual(cal.select_tile(dev0, 513, 256, 256, False), tile)
        finally:
            cal.clear_active()

    def test_b30_int8_calibration_measure_uses_per_device_stream(self):
        created_streams = []
        captured_streams = []

        class DummyStream:
            def __init__(self, device=None):
                self.device = device
                created_streams.append(device)

        class DummyGraph:
            def replay(self):
                pass

        class DummyGraphCtx:
            def __init__(self, graph, stream=None):
                captured_streams.append(stream)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class DummyEvent:
            def __init__(self, enable_timing=False):
                pass

            def record(self):
                pass

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return 5.0

        dev = torch.device("cuda:1")
        with (
            patch.object(torch.cuda.memory, "get_allocator_backend", return_value="native"),
            patch.object(torch.cuda, "Stream", DummyStream),
            patch.object(torch.cuda, "CUDAGraph", DummyGraph),
            patch.object(torch.cuda, "graph", DummyGraphCtx),
            patch.object(torch.cuda, "Event", DummyEvent),
            patch.object(torch.cuda, "synchronize", lambda d=None: None),
        ):
            elapsed = cal._measure(lambda: None, dev)
        self.assertAlmostEqual(elapsed, 1.0)
        self.assertEqual(created_streams, [dev])
        self.assertEqual(len(captured_streams), 1)
        self.assertIsInstance(captured_streams[0], DummyStream)
        self.assertEqual(captured_streams[0].device, dev)


class QuantGPUFixesTests(unittest.TestCase):
    def _require_cuda(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

    def test_b1_moss_5layer_standard_matches_none_and_balanced_cuda(self):
        """B1 CRITICAL: 5-layer MOSS under standard / auto frozen SDNQ propagates all L1 grads."""
        self._require_cuda()
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.params import AdapterConfig, apply_adapter

        dev = torch.device("cuda")
        torch.manual_seed(77)
        xs = [torch.randn(1, 16, 1, 8, 8, device=dev, dtype=torch.bfloat16)]
        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
        txt = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
        mask = torch.ones(1, 8, device=dev, dtype=torch.bool)
        projs = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

        for compile_mode in (None, "default"):
            with self.subTest(compile_mode=compile_mode):
                results = {}
                for label, qcfg in (
                    ("none", None),
                    ("standard", QuantConfig(preset="standard")),
                    ("auto_frozen", QuantConfig(mode="frozen", weights_dtype="uint8", use_quantized_matmul="auto")),
                    ("balanced", QuantConfig(preset="balanced")),
                ):
                    torch._dynamo.reset()
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    m = MOSSImage(
                        MOSSParams(
                            dim=256, ffn_dim=512, num_heads=4, num_layers=5,
                            text_dim=128, latent_channels=16,
                        )
                    ).to(dev, torch.bfloat16)
                    if qcfg is not None:
                        m = quantize_module(m, qcfg, dev, torch.bfloat16)
                        self.assertEqual(quantized_layer_report(m)[0], 12)
                    apply_adapter(
                        m,
                        AdapterConfig(
                            kind="lora", rank=8, alpha=8.0, dtype="bfloat16",
                            moss_train_text_refiner=False,
                        ),
                    )
                    m.to(dev)
                    m.configure_execution(
                        gradient_checkpointing=True, compile_mode=compile_mode,
                        attention_backend="torch_varlen",
                    )
                    out = m(xs, t, (txt, mask))[0][0]
                    out.float().square().mean().backward()
                    named = dict(m.named_parameters())
                    results[label] = {
                        p: named[f"layers.1.proj.{p}.lora_B.default.weight"].grad.detach().float().clone()
                        for p in projs
                    }

                ref = results["none"]
                for label in ("standard", "auto_frozen", "balanced"):
                    for p in projs:
                        g_ref = ref[p].flatten()
                        g_got = results[label][p].flatten()
                        self.assertTrue(torch.isfinite(g_got).all(), f"{label} {p} nonfinite")
                        self.assertGreater(g_got.norm().item(), 1e-4, f"{label} L1.{p} got zero grad!")
                        cos = F.cosine_similarity(g_ref, g_got, dim=0).item()
                        self.assertGreater(cos, 0.995, f"{label} L1.{p} cosine={cos:.6f}")

    def test_b1_standard_sdnq_adapters_and_safetensors_cuda(self):
        """Verify standard SDNQ (uint8, group_size=0) works with LoRA, LoKr, LoCon, DoRA, model_storage, safetensors."""
        self._require_cuda()
        from safetensors.torch import save_file
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.distributed import model_storage
        from trainer.training.params import AdapterConfig, apply_adapter

        dev = torch.device("cuda")
        xs = [torch.randn(1, 16, 1, 4, 4, device=dev, dtype=torch.bfloat16)]
        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
        txt = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
        mask = torch.ones(1, 8, device=dev, dtype=torch.bool)

        cases = [
            ("peft_lora", AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="bfloat16", moss_train_text_refiner=False)),
            ("peft_lokr", AdapterConfig(kind="lokr", rank=4, alpha=4.0, lokr_factor=4, dtype="bfloat16", moss_train_text_refiner=False)),
            ("lycoris_locon", AdapterConfig(kind="lycoris_lora", lycoris_algo="locon", rank=4, alpha=4.0, dtype="bfloat16", moss_train_text_refiner=False)),
            ("lycoris_dora", AdapterConfig(kind="lycoris_lora", lycoris_algo="dora", rank=4, alpha=4.0, dtype="bfloat16", moss_train_text_refiner=False)),
        ]
        for label, acfg in cases:
            with self.subTest(adapter=label):
                torch.manual_seed(9)
                m = MOSSImage(
                    MOSSParams(
                        dim=256, ffn_dim=512, num_heads=4, num_layers=4,
                        text_dim=128, latent_channels=16,
                    )
                ).to(dev, torch.bfloat16)
                m = quantize_module(m, QuantConfig(preset="standard"), dev, torch.bfloat16)
                self.assertEqual(quantized_layer_report(m)[0], 6)
                apply_adapter(m, acfg)
                m.to(dev)
                m.configure_execution(gradient_checkpointing=False, compile_mode=None)
                out = m(xs, t, (txt, mask))[0][0]
                self.assertTrue(torch.isfinite(out).all())
                out.float().square().mean().backward()

                # Verify upstream projections in block 1 get real non-zero gradients
                for proj in ("q", "ffn_up_gate"):
                    sub = m.layers[1].proj[proj]
                    grads = [p.grad for p in sub.parameters() if p.requires_grad]
                    self.assertTrue(grads, f"{label} {proj} missing trainable params")
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                    self.assertTrue(
                        any(g.float().norm().item() > 0 for g in grads),
                        f"{label} L1.{proj} received zero gradient",
                    )

                # model_storage and safetensors state_dict serialization remain compatible
                storage = dict(model_storage(m))
                self.assertTrue(storage)
                with tempfile.TemporaryDirectory() as tmp:
                    sd = {k: v.detach().contiguous() for k, v in m.state_dict().items()}
                    save_file(sd, str(Path(tmp) / f"{label}.safetensors"))

    def test_b1_recomputes_dequant_without_saving_bf16_weights_cuda(self):
        """Verify _FrozenSDNQLinearFn saves only compact quantized tensors, not BF16 weights."""
        self._require_cuda()
        dev = torch.device("cuda")
        torch.manual_seed(13)
        stack = nn.Sequential(*[nn.Linear(1024, 1024, bias=False) for _ in range(4)]).to(dev, torch.bfloat16)
        stack = quantize_module(
            stack,
            QuantConfig(mode="frozen", weights_dtype="uint8", group_size=0, use_quantized_matmul=False),
            dev, torch.bfloat16,
        )
        self.assertEqual(quantized_layer_report(stack)[0], 4)

        saved_tensors = []

        def pack_hook(tensor):
            saved_tensors.append((tuple(tensor.shape), tensor.dtype, tensor.numel() * tensor.element_size()))
            return tensor

        x = torch.randn(4, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
            y = stack(x)
        # None of the saved tensors should be a full 1024x1024 BF16 dequantized weight (2 MiB)
        bf16_weight_saves = [
            s for s in saved_tensors if s[1] == torch.bfloat16 and s[0] == (1024, 1024)
        ]
        self.assertEqual(bf16_weight_saves, [], f"Dequantized BF16 weights were cached: {bf16_weight_saves}")
        y.float().square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.float().norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
