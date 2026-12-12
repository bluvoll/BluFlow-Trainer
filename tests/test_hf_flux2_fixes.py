"""Regression tests for FLUX.2 unpacked 8x HF loss (P8), masked HF stability & high-exponent
overflow protection (B34), and eager SciPy OT solver validation (B35)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from trainer.training.flow import (
    FlowConfig,
    _laplacian_energy,
    _tokenize,
    cosine_optimal_transport,
    hf_loss,
    hf_token_weights,
    load_flux2_bn_stats,
    prepare_flow_batch,
)

MOSS_VAE_DIR = Path(__file__).resolve().parents[1] / "moss-image" / "vae"


class TestFlux2UnpackedHFLoss(unittest.TestCase):
    """P8: FLUX.2 128ch 2x2-unpacked 8x-grid HF token weights and BN stats loading."""

    def test_unpacked_exact_inverse_of_flux2_packing(self):
        g = torch.Generator().manual_seed(17)
        # 8px grid latent (B=2, C_u=32, 2H=16, 2W=20)
        u = torch.randn(2, 32, 16, 20, generator=g)
        packed = F.pixel_unshuffle(u, 2)  # (2, 128, 8, 10)
        mean = torch.randn(128, generator=g) * 0.25
        var = torch.rand(128, generator=g) * 2.5 + 1.5
        eps = 1e-4
        clean_norm = (packed - mean.view(1, 128, 1, 1)) / (var.view(1, 128, 1, 1) + eps).sqrt()

        for patch in (1, 2):
            for exp in (0.5, 1.0, 2.0):
                got = hf_token_weights(
                    clean_norm, patch, exp, unpack_2x2=True, flux2_bn=(mean, var, eps)
                )
                detail_ref = _tokenize(_laplacian_energy(u), patch * 2).mean(dim=-1)
                raw_ref = ((detail_ref + 1e-6) / (detail_ref.mean(dim=-1, keepdim=True) + 1e-6)) ** exp
                want = raw_ref / raw_ref.mean(dim=-1, keepdim=True)
                self.assertEqual(got.shape, (2, (8 // patch) * (10 // patch)))
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(got.mean(dim=-1), torch.ones(2), rtol=1e-5, atol=1e-6)

        # RNG neutrality + gradient flows only to model_pred
        clean5 = clean_norm.unsqueeze(2)
        t = torch.tensor([0.3, 0.7])
        noise = torch.randn_like(clean5)
        noisy = (1.0 - t.view(-1, 1, 1, 1, 1)) * clean5 + t.view(-1, 1, 1, 1, 1) * noise
        pred = torch.randn_like(clean5, requires_grad=True)
        mean_req = mean.clone().requires_grad_(True)
        var_req = var.clone().requires_grad_(True)

        torch.manual_seed(1234)
        rng_before = torch.get_rng_state()
        loss = hf_loss(
            pred, noisy, clean5, t, 1, 1.5, unpack_2x2=True, flux2_bn=(mean_req, var_req, eps)
        )
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)
        self.assertIsNone(mean_req.grad)
        self.assertIsNone(var_req.grad)

    def test_unpacked_flat_latent_degenerates_to_uniform_1(self):
        # 1. Zero packed latent without BN stats -> exact 1.0
        zero = torch.zeros(2, 128, 8, 8)
        w_zero = hf_token_weights(zero, 1, 2.0, unpack_2x2=True)
        self.assertTrue(torch.equal(w_zero, torch.ones_like(w_zero)))

        # 2. Constant 8px latent packed + non-uniform BN -> reversed BN recovers flat 8px grid -> uniform 1.0
        g = torch.Generator().manual_seed(23)
        mean = torch.randn(128, generator=g) * 0.1
        var = torch.rand(128, generator=g) * 1.0 + 2.5
        eps = 1e-4
        const_u = torch.full((2, 32, 16, 16), 0.75)
        const_packed = F.pixel_unshuffle(const_u, 2)
        const_norm = (const_packed - mean.view(1, 128, 1, 1)) / (var.view(1, 128, 1, 1) + eps).sqrt()

        w_flat = hf_token_weights(const_norm, 1, 2.0, unpack_2x2=True, flux2_bn=(mean, var, eps))
        torch.testing.assert_close(w_flat, torch.ones_like(w_flat), rtol=0, atol=1e-5)

        clean5 = const_norm.unsqueeze(2)
        t = torch.tensor([0.25, 0.65])
        noisy = torch.randn_like(clean5)
        pred = torch.randn_like(clean5)
        x0_hat = noisy - t.view(-1, 1, 1, 1, 1) * pred
        plain_mse = (x0_hat - clean5).square().mean()
        got_loss = hf_loss(pred, noisy, clean5, t, 1, 2.0, unpack_2x2=True, flux2_bn=(mean, var, eps))
        torch.testing.assert_close(got_loss, plain_mse, rtol=1e-5, atol=1e-6)

        # 3. Single-token 1x1 grid -> exact 1.0
        one = torch.randn(1, 128, 1, 1, generator=g)
        w_one = hf_token_weights(one, 1, 2.0, unpack_2x2=True, flux2_bn=(mean, var, eps))
        self.assertTrue(torch.equal(w_one, torch.ones(1, 1)))

    def test_unpacked_detects_intra_token_2x2_stripes(self):
        # 8px latent: left half flat, right half alternating +/-1 every 1 latent cell (=16px period).
        u = torch.zeros(1, 32, 32, 32)
        xs = torch.arange(32)
        stripes = ((xs % 2) * 2 - 1).float()
        u[:, :, :, 16:] = stripes[16:].view(1, 1, 1, -1)

        g = torch.Generator().manual_seed(31)
        mean = torch.randn(128, generator=g) * 0.05
        var = torch.rand(128, generator=g) * 0.5 + 3.0
        eps = 1e-4
        packed = (F.pixel_unshuffle(u, 2) - mean.view(1, 128, 1, 1)) / (var.view(1, 128, 1, 1) + eps).sqrt()

        w_packed = hf_token_weights(packed, 1, 1.0, unpack_2x2=False).view(16, 16)
        w_unpacked = hf_token_weights(packed, 1, 1.0, unpack_2x2=True, flux2_bn=(mean, var, eps)).view(16, 16)

        # In packed 16px space, matching phases repeat every token so striped interior has ~0 energy!
        packed_stripe = w_packed[2:-2, 10:-2].mean().item()
        unpacked_stripe = w_unpacked[2:-2, 10:-2].mean().item()
        unpacked_flat = w_unpacked[2:-2, 2:6].mean().item()
        self.assertLess(packed_stripe, 0.05)
        self.assertGreater(unpacked_stripe, 1.8)
        self.assertLess(unpacked_flat, 0.05)

    def test_real_moss_image_vae_16px_stripes_and_flat_probe(self):
        if not (MOSS_VAE_DIR / "diffusion_pytorch_model.safetensors").is_file():
            self.skipTest("local moss-image/vae not present")

        from trainer.data.cache import LatentCacher
        from trainer.modeling.flux2_vae_loader import load_flux2_vae

        vae = load_flux2_vae(MOSS_VAE_DIR, dtype=torch.float32).eval()
        bn = load_flux2_bn_stats(MOSS_VAE_DIR)
        self.assertIsNotNone(bn)
        bn_from_mod = load_flux2_bn_stats(vae)
        self.assertIsNotNone(bn_from_mod)
        self.assertTrue(torch.equal(bn[0], bn_from_mod[0]))
        self.assertTrue(torch.equal(bn[1], bn_from_mod[1]))
        self.assertEqual(bn[2], bn_from_mod[2])

        cacher = LatentCacher(vae, device="cpu", dtype=torch.float32, flux2_vae=True)

        # 256x256 half-flat / half-16px cosine stripe image
        size = 256
        img = torch.zeros(1, 3, 1, size, size)
        xs = torch.arange(size, dtype=torch.float32)
        stripe = torch.cos(2.0 * math.pi * xs / 16.0)
        img[:, :, :, :, size // 2 :] = stripe[size // 2 :].view(1, 1, 1, 1, -1)

        lat = cacher.encode_tensor(img).squeeze(2)  # (1, 128, 16, 16)
        h, w = lat.shape[-2:]
        w_packed = hf_token_weights(lat, 1, 1.0, unpack_2x2=False).view(h, w)
        w_unpacked = hf_token_weights(lat, 1, 1.0, unpack_2x2=True, flux2_bn=bn).view(h, w)

        stripe_packed = w_packed[2:-2, w // 2 + 2 : -2].mean().item()
        stripe_unpacked = w_unpacked[2:-2, w // 2 + 2 : -2].mean().item()
        flat_unpacked = w_unpacked[2:-2, 2 : w // 2 - 2].mean().item()

        # Packed 16px misses intra-token 16px stripes (<0.15); unpacked 8px jumps dramatically (>1.5).
        self.assertLess(stripe_packed, 0.15)
        self.assertGreater(stripe_unpacked, 1.5)
        self.assertLess(flat_unpacked, 0.05)

        # True flat 8px latent passed through MOSS BN still degenerates cleanly to uniform 1.0.
        mean, var, eps = bn
        flat_u = torch.full((1, 32, 32, 32), 0.25)
        flat_packed = (F.pixel_unshuffle(flat_u, 2) - mean.view(1, 128, 1, 1)) / (
            var.view(1, 128, 1, 1) + eps
        ).sqrt()
        w_flat = hf_token_weights(flat_packed, 1, 1.5, unpack_2x2=True, flux2_bn=bn)
        torch.testing.assert_close(w_flat, torch.ones_like(w_flat), rtol=0, atol=1e-5)

    def test_load_flux2_bn_stats_sources_and_validation(self):
        self.assertIsNone(load_flux2_bn_stats(None))
        self.assertIsNone(load_flux2_bn_stats(""))
        self.assertIsNone(load_flux2_bn_stats("/nonexistent/path/to/vae"))
        self.assertIsNone(load_flux2_bn_stats(SimpleNamespace()))

        if (MOSS_VAE_DIR / "diffusion_pytorch_model.safetensors").is_file():
            from_root = load_flux2_bn_stats(MOSS_VAE_DIR.parent)
            from_dir = load_flux2_bn_stats(MOSS_VAE_DIR)
            from_file = load_flux2_bn_stats(MOSS_VAE_DIR / "diffusion_pytorch_model.safetensors")
            self.assertIsNotNone(from_root)
            self.assertEqual(from_root[0].shape, (128,))
            self.assertAlmostEqual(from_root[2], 1e-4)
            for other in (from_dir, from_file):
                self.assertTrue(torch.equal(from_root[0], other[0]))
                self.assertTrue(torch.equal(from_root[1], other[1]))
                self.assertEqual(from_root[2], other[2])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mean = torch.linspace(-0.2, 0.2, 16)
            var = torch.linspace(1.0, 2.0, 16)

            # Standalone single-file safetensors with first_stage_model prefix
            single = root / "standalone_vae.safetensors"
            save_file(
                {
                    "first_stage_model.bn.running_mean": mean,
                    "first_stage_model.bn.running_var": var,
                    "first_stage_model.encoder.weight": torch.zeros(1),
                },
                str(single),
            )
            loaded = load_flux2_bn_stats(single)
            self.assertIsNotNone(loaded)
            torch.testing.assert_close(loaded[0], mean)
            torch.testing.assert_close(loaded[1], var)
            self.assertEqual(loaded[2], 1e-4)

            # Non-FLUX.2 safetensors (no bn.*) -> None
            mage = root / "mage_vae.safetensors"
            save_file({"encoder.conv_in.weight": torch.zeros(1)}, str(mage))
            self.assertIsNone(load_flux2_bn_stats(mage))

            # Sharded VAE dir with custom batch_norm_eps
            sharded = root / "sharded_vae"
            sharded.mkdir()
            save_file({"bn.running_mean": mean}, str(sharded / "shard1.safetensors"))
            save_file({"bn.running_var": var}, str(sharded / "shard2.safetensors"))
            (sharded / "config.json").write_text(json.dumps({"batch_norm_eps": 2.5e-4}), encoding="utf-8")
            (sharded / "diffusion_pytorch_model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "bn.running_mean": "shard1.safetensors",
                            "bn.running_var": "shard2.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded_sharded = load_flux2_bn_stats(sharded)
            self.assertIsNotNone(loaded_sharded)
            torch.testing.assert_close(loaded_sharded[0], mean)
            torch.testing.assert_close(loaded_sharded[1], var)
            self.assertAlmostEqual(loaded_sharded[2], 2.5e-4)

            # Partial / corrupted BN stats must fail loudly
            partial = root / "partial.safetensors"
            save_file({"bn.running_mean": mean}, str(partial))
            with self.assertRaises(ValueError):
                load_flux2_bn_stats(partial)

            bad_nan = root / "bad_nan.safetensors"
            m_nan = mean.clone()
            m_nan[0] = float("nan")
            save_file({"bn.running_mean": m_nan, "bn.running_var": var}, str(bad_nan))
            with self.assertRaises(ValueError):
                load_flux2_bn_stats(bad_nan)

            bad_neg_var = root / "bad_var.safetensors"
            v_neg = var.clone()
            v_neg[3] = -0.1
            save_file({"bn.running_mean": mean, "bn.running_var": v_neg}, str(bad_neg_var))
            with self.assertRaises(ValueError):
                load_flux2_bn_stats(bad_neg_var)

            # Module with zero var and zero eps -> rejected
            bad_mod = SimpleNamespace(bn=SimpleNamespace(running_mean=mean, running_var=torch.zeros_like(var), eps=0.0))
            with self.assertRaises(ValueError):
                load_flux2_bn_stats(bad_mod)

    def test_unpack_2x2_guards(self):
        clean8 = torch.randn(1, 8, 4, 4)
        mean8 = torch.zeros(8)
        var8 = torch.ones(8)
        with self.assertRaises(ValueError):
            hf_token_weights(clean8, 1, 1.0, unpack_2x2=False, flux2_bn=(mean8, var8, 1e-4))
        with self.assertRaises(ValueError):
            hf_token_weights(clean8, 1, 1.0, unpack_2x2=True, flux2_bn=(torch.zeros(16), torch.ones(16), 1e-4))

        # Non-multiple-of-4 channels with unpack_2x2=True and flux2_bn=None falls back cleanly
        clean6 = torch.randn(1, 6, 4, 4)
        torch.testing.assert_close(
            hf_token_weights(clean6, 1, 1.0, unpack_2x2=True),
            hf_token_weights(clean6, 1, 1.0, unpack_2x2=False),
        )
        with self.assertRaises(ValueError):
            hf_token_weights(clean6, 1, 1.0, unpack_2x2=True, flux2_bn=(torch.zeros(6), torch.ones(6), 1e-4))


class TestMaskedHFAndHighExponentStability(unittest.TestCase):
    """B34: Masked HF collapse fix & log-domain high-exponent FP32 overflow fix."""

    def test_high_exponent_sparse_latent_no_fp32_overflow(self):
        # Exact audit reproducer: sparse 64x64 latent with a single spike overflows naive pow at exp >= 11.
        sparse = torch.zeros(1, 16, 1, 64, 64)
        sparse[0, :, 0, 32, 32] = 10.0
        detail = _tokenize(_laplacian_energy(sparse.squeeze(2)), 1).mean(dim=-1)
        naive_raw = ((detail + 1e-6) / (detail.mean(dim=-1, keepdim=True) + 1e-6)) ** 11.0
        self.assertTrue(torch.isinf(naive_raw).any(), "control: naive pow should overflow fp32 at exp=11")

        t = torch.tensor([0.5])
        noisy = sparse + 0.25
        for unpack in (False, True):
            for exp in (11.0, 20.0, 50.0, 200.0):
                w = hf_token_weights(sparse.squeeze(2), 1, exp, unpack_2x2=unpack)
                self.assertTrue(torch.isfinite(w).all(), f"non-finite w at exp={exp}, unpack={unpack}")
                torch.testing.assert_close(w.mean(dim=-1), torch.ones(1), rtol=1e-5, atol=1e-5)

                pred = torch.zeros_like(sparse, requires_grad=True)
                loss = hf_loss(pred, noisy, sparse, t, 1, exp, unpack_2x2=unpack)
                self.assertTrue(torch.isfinite(loss), f"non-finite loss at exp={exp}, unpack={unpack}")
                loss.backward()
                self.assertTrue(torch.isfinite(pred.grad).all())

    def test_masked_hf_does_not_collapse_with_outside_detail(self):
        # Exact audit reproducer: flat supervised region + high detail outside mask + unit error.
        clean = torch.zeros(1, 16, 1, 16, 16)
        # Put intense detail far outside the supervised region [0:4, 0:4]
        clean[:, :, :, 10:, 10:] = torch.tensor(
            [[(-1.0) ** (i + j) for j in range(6)] for i in range(6)]
        ) * 50.0
        mask = torch.zeros(1, 1, 1, 16, 16)
        mask[:, :, :, :4, :4] = 1.0

        # Choose pred so x0_pred - clean == 1.0 everywhere (t = 1.0, noisy = clean + 1, pred = 0)
        t = torch.tensor([1.0])
        noisy = clean + 1.0
        for unpack in (False, True):
            for exp in (1.0, 2.0, 3.0, 11.0, 50.0):
                w = hf_token_weights(clean.squeeze(2), 1, exp, mask=mask, unpack_2x2=unpack).view(16, 16)
                torch.testing.assert_close(w[:4, :4], torch.ones(4, 4), rtol=0, atol=1e-6)
                self.assertTrue(torch.equal(w[mask.view(16, 16) == 0], torch.zeros(16 * 16 - 16)))

                pred = torch.zeros_like(clean, requires_grad=True)
                loss = hf_loss(pred, noisy, clean, t, 1, exp, mask=mask, unpack_2x2=unpack)
                torch.testing.assert_close(loss, torch.tensor(1.0), rtol=1e-5, atol=1e-6)
                loss.backward()
                self.assertTrue(torch.isfinite(pred.grad).all())
                self.assertGreater(pred.grad[:, :, :, :4, :4].abs().sum().item(), 0.0)
                self.assertEqual(pred.grad[:, :, :, 4:, :].abs().sum().item(), 0.0)

    def test_masked_hf_invariance_to_far_outside_and_fractional_reference(self):
        g = torch.Generator().manual_seed(41)
        clean_a = torch.randn(2, 8, 1, 12, 12, generator=g)
        clean_b = clean_a.clone()
        # Perturb far outside the supervised [0:4, 0:4] region (leaving a 2-token margin around mask)
        clean_b[:, :, :, 7:, 7:] = torch.randn(2, 8, 1, 5, 5, generator=g) * 100.0

        mask = torch.zeros(2, 1, 1, 12, 12)
        mask[:, :, :, :4, :4] = torch.rand(2, 1, 1, 4, 4, generator=g) * 0.9 + 0.1
        t = torch.tensor([0.3, 0.7])
        noisy_a = clean_a + 0.5
        noisy_b = clean_b + 0.5
        pred = torch.randn(2, 8, 1, 12, 12, generator=g)

        for exp in (1.0, 2.5, 12.0):
            loss_a = hf_loss(pred, noisy_a, clean_a, t, 1, exp, mask=mask)
            loss_b = hf_loss(pred, noisy_b, clean_b, t, 1, exp, mask=mask)
            torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)

            # Check against independent fp64 exact formula over supervised support
            d = _tokenize(_laplacian_energy(clean_a.squeeze(2)), 1).mean(dim=-1).double()
            m = _tokenize(mask.reshape(2, 1, 12, 12), 1).mean(dim=-1).double()
            x0_hat = (noisy_a - t.view(-1, 1, 1, 1, 1) * pred).squeeze(2)
            err = _tokenize(x0_hat - clean_a.squeeze(2), 1).square().mean(dim=-1).double()
            log_d = torch.log(d + 1e-6)
            log_max = log_d.masked_fill(m <= 0, float("-inf")).max(dim=-1, keepdim=True).values
            rw = torch.where(m > 0, m * torch.exp(exp * (log_d - log_max)), torch.zeros_like(m))
            want = ((rw * err).sum(dim=-1) / rw.sum(dim=-1)).mean().float()
            torch.testing.assert_close(loss_a, want, rtol=1e-5, atol=1e-6)

        # Tiny uniform positive mask (1e-10) must NOT be crushed by any 1e-8 denominator clamp
        tiny_mask = torch.zeros(1, 1, 1, 8, 8)
        tiny_mask[:, :, :, :2, :2] = 1e-10
        flat_c = torch.zeros(1, 8, 1, 8, 8)
        loss_tiny = hf_loss(torch.zeros_like(flat_c), flat_c + 1.0, flat_c, torch.tensor([1.0]), 1, 2.0, mask=tiny_mask)
        torch.testing.assert_close(loss_tiny, torch.tensor(1.0), rtol=1e-5, atol=1e-6)

    def test_masked_hf_zero_mask_and_mixed_batch_gradients(self):
        clean = torch.randn(2, 8, 1, 8, 8)
        t = torch.tensor([0.4, 0.6])
        noisy = clean + 0.5

        # All-zero mask: returns 0.0, finite, and backward produces exact zero gradients
        zero_mask = torch.zeros(2, 1, 1, 8, 8)
        pred_z = torch.randn_like(clean, requires_grad=True)
        loss_z = hf_loss(pred_z, noisy, clean, t, 1, 2.0, mask=zero_mask, snr_cut=1.0 / 9.0, unpack_2x2=True)
        self.assertEqual(loss_z.item(), 0.0)
        loss_z.backward()
        self.assertIsNotNone(pred_z.grad)
        self.assertTrue(torch.isfinite(pred_z.grad).all())
        self.assertEqual(pred_z.grad.abs().sum().item(), 0.0)

        # Mixed batch: sample 0 supervised, sample 1 empty mask
        mixed_mask = torch.zeros(2, 1, 1, 8, 8)
        mixed_mask[0, :, :, :4, :4] = 1.0
        pred_m = torch.randn_like(clean, requires_grad=True)
        loss_m = hf_loss(pred_m, noisy, clean, t, 1, 1.5, mask=mixed_mask, snr_cut=1.0 / 9.0, unpack_2x2=True)
        loss_0 = hf_loss(
            pred_m.detach()[:1], noisy[:1], clean[:1], t[:1], 1, 1.5,
            mask=mixed_mask[:1], snr_cut=1.0 / 9.0, unpack_2x2=True,
        )
        torch.testing.assert_close(loss_m, loss_0 * 0.5, rtol=1e-5, atol=1e-6)
        loss_m.backward()
        self.assertTrue(torch.isfinite(pred_m.grad).all())
        self.assertGreater(pred_m.grad[0].abs().sum().item(), 0.0)
        self.assertEqual(pred_m.grad[1].abs().sum().item(), 0.0)


class TestOTValidationAndFailure(unittest.TestCase):
    """B35: Eager SciPy solver validation & no silent ImportError fallback in cosine_optimal_transport."""

    def test_flow_config_eagerly_rejects_missing_or_broken_scipy_solver(self):
        # Working SciPy succeeds
        cfg = FlowConfig(use_ot=True)
        self.assertTrue(cfg.use_ot)

        # Missing scipy spec
        with mock.patch("importlib.util.find_spec", return_value=None):
            with self.assertRaises(ValueError):
                FlowConfig(use_ot=True)

        # Installed scipy spec, but broken scipy.optimize import (ImportError)
        with mock.patch.dict(sys.modules, {"scipy.optimize": None}):
            with self.assertRaises(ValueError):
                FlowConfig(use_ot=True)
            # use_ot=False must still work without scipy.optimize
            self.assertFalse(FlowConfig(use_ot=False).use_ot)

        # Broken module lacking linear_sum_assignment
        with mock.patch.dict(sys.modules, {"scipy.optimize": SimpleNamespace()}):
            with self.assertRaises(ValueError):
                FlowConfig(use_ot=True)

    def test_cosine_optimal_transport_raises_instead_of_identity_fallback(self):
        x = torch.randn(6, 8, 1, 4, 4)
        y = torch.randn(6, 8, 1, 4, 4)

        with mock.patch.dict(sys.modules, {"scipy.optimize": None}):
            with self.assertRaises(ImportError):
                cosine_optimal_transport(x, y)

        # With working SciPy, OT pairs rows to increase total cosine similarity over identity
        torch.manual_seed(7)
        x = torch.randn(8, 16, 1, 8, 8)
        y = torch.randn(8, 16, 1, 8, 8)
        perm = cosine_optimal_transport(x, y)
        self.assertEqual(sorted(perm.tolist()), list(range(8)))
        xn = F.normalize(x.flatten(1), dim=1)
        yn = F.normalize(y.flatten(1), dim=1)
        self.assertGreater((xn * yn[perm]).sum().item(), (xn * yn).sum().item())

        stats: dict[str, float] = {}
        prepare_flow_batch(x, FlowConfig(use_ot=True), stats=stats)
        self.assertGreater(stats["ot_moved"], 0.0)


if __name__ == "__main__":
    unittest.main()
