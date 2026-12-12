"""Regression tests for data, bucketing, caching, masking, packing, and caption audit fixes."""
from __future__ import annotations

import contextlib
import io
import json
import random
import tempfile
import unittest
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from trainer.data.bucket import BucketManager, make_bucket_resolutions, verify_max_resolution
from trainer.data.cache import (
    LatentCacher,
    audit_cache,
    cache_path,
    check_duplicate_image_stems,
    load_and_crop,
    load_cached_latent,
    open_rgb_image,
    read_image_size,
)
from trainer.data.cache_provenance import (
    atomic_save,
    file_sha256,
    vae_identity,
    validate_cache,
    validate_dataset_caches,
)
from trainer.data.caption import (
    CaptionConfig,
    build_caption,
    process_nl,
    process_tags,
)
from trainer.data.caption_variations import (
    CaptionVariationCache,
    _encoder_fingerprint_payload,
    encoder_fingerprint,
)
from trainer.data.dataset import (
    IMAGE_EXTENSIONS,
    BucketBatchSampler,
    DatasetConfig,
    MageFlowDataset,
    SubsetConfig,
)
from trainer.data.masks import load_mask
from trainer.data.packed import TokenBudgetBatchSampler
from trainer.data.staged import StagedBatchSampler
from trainer.data.texture import TextureConfig
from trainer.modeling.flux2_vae_loader import load_flux2_vae
from trainer.tools import cache_latents
from trainer.training.curriculum import Curriculum, Phase
from trainer.training.quant import QuantConfig
from trainer.training.resolution_schedule import ResolutionSchedule


def _write_valid_latent(
    path: Path,
    bucket: tuple[int, int],
    *,
    original_size: tuple[int, int] | None = None,
    source_sha256: str | None = None,
    provenance: dict | None = None,
    dtype: torch.dtype = torch.float32,
    value: float = 0.0,
) -> None:
    w, h = bucket
    tensor = torch.full((128, 1, h // 16, w // 16), value, dtype=dtype)
    meta = {"version": "mageflow-1", "bucket": f"{w}x{h}"}
    if original_size is not None:
        meta["original_size"] = f"{original_size[0]}x{original_size[1]}"
    if source_sha256 is not None:
        meta["source_sha256"] = source_sha256
    if provenance is not None:
        meta["cache_provenance"] = json.dumps(provenance, sort_keys=True)
    atomic_save({"latents": tensor}, path, meta)


class BucketingFixTests(unittest.TestCase):
    def test_fukuro_207_images_zero_regressions_across_tiers(self):
        audit_path = Path("benchmarks/fukuro-data-audit/images.json")
        self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
        images = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(len(images), 207)

        for step in (64, 32, 16):
            regressions = []
            for row in images:
                w, h = row["width"], row["height"]
                areas = []
                for tier in (1024, 1280, 1344):
                    bm = BucketManager(
                        no_upscale=True,
                        max_reso=(tier, tier),
                        min_size=256,
                        max_size=4096,
                        reso_steps=step,
                    )
                    bucket, resized, _ = bm.select_bucket(w, h)
                    self.assertLessEqual(bucket[0], w)
                    self.assertLessEqual(bucket[1], h)
                    self.assertLessEqual(bucket[0] * bucket[1], tier * tier)
                    self.assertLessEqual(max(bucket), 4096)
                    self.assertEqual(bucket[0] % step, 0)
                    self.assertEqual(bucket[1] % step, 0)
                    self.assertEqual(bucket[0] % 16, 0)
                    self.assertEqual(bucket[1] % 16, 0)
                    self.assertGreaterEqual(resized[0], bucket[0])
                    self.assertGreaterEqual(resized[1], bucket[1])
                    areas.append(bucket[0] * bucket[1])
                if areas[1] < areas[0] or areas[2] < areas[1]:
                    regressions.append((row["name"], (w, h), areas))
            self.assertEqual(regressions, [], f"step={step} regressed: {regressions[:5]}")

    def test_no_upscale_eliminates_cliff_and_tier_shrinkage(self):
        bm1024 = BucketManager(True, (1024, 1024), 256, 4096, 64)
        b_1922, _, _ = bm1024.select_bucket(1080, 1922)
        b_1923, _, _ = bm1024.select_bucket(1080, 1923)
        self.assertEqual(b_1922, (768, 1344))
        self.assertEqual(b_1923, (768, 1344))
        self.assertEqual(bm1024.select_bucket(1231, 1080)[0], (1088, 960))

        bm1280 = BucketManager(True, (1280, 1280), 256, 4096, 64)
        bm1344 = BucketManager(True, (1344, 1344), 256, 4096, 64)
        b1280 = bm1280.select_bucket(1033, 2048)[0]
        b1344 = bm1344.select_bucket(1033, 2048)[0]
        self.assertEqual(b1280, (896, 1792))
        self.assertGreaterEqual(b1344[0] * b1344[1], b1280[0] * b1280[1])
        self.assertEqual(b1344, (960, 1856))

    def test_dimension_and_mod16_guards(self):
        bm = BucketManager(True, (1024, 1024), 256, 4096, 64)
        for bad_w, bad_h in ((0, 512), (512, 0), (-16, 512), (512, -16), (10, 10)):
            with self.assertRaises(ValueError):
                bm.select_bucket(bad_w, bad_h)

        for bad_step in (0, -16, 8, 24, True):
            with self.assertRaises(ValueError):
                BucketManager(True, (1024, 1024), 256, 4096, bad_step)
            with self.assertRaises(ValueError):
                make_bucket_resolutions((1024, 1024), 256, 4096, bad_step)
            with self.assertRaises(ValueError):
                DatasetConfig(path="/unused", bucket_reso_steps=bad_step)

        with self.assertRaises(ValueError):
            verify_max_resolution([(520, 512)])
        with self.assertRaises(ValueError):
            verify_max_resolution([(512, 0)])
        verify_max_resolution([(528, 512), (1024, 1024)])

    def test_multires_training_upscale_mode_preserves_area_utilization(self):
        bm = BucketManager(
            no_upscale=False,
            max_reso=(1024, 1024),
            min_size=256,
            max_size=4096,
            reso_steps=64,
            multires_training=True,
        )
        bm.make_buckets()
        bucket, _, _ = bm.select_bucket(1600, 2200)
        self.assertGreaterEqual(bucket[0] * bucket[1], 0.75 * 1024 * 1024)
        self.assertEqual(bucket, (832, 1152))


class Flux2VaeDirectoryValidationTests(unittest.TestCase):
    def test_directory_load_rejects_missing_bn_and_encoder_and_bad_stats(self):
        from diffusers import AutoencoderKLFlux2

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vae = AutoencoderKLFlux2(block_out_channels=(32, 32, 32, 32))
            vae.bn.running_mean.copy_(torch.linspace(-1.0, 1.0, 128))
            vae.bn.running_var.copy_(torch.full((128,), 3.0))
            good_dir = root / "good"
            vae.save_pretrained(good_dir)

            loaded = load_flux2_vae(good_dir, torch.float32)
            torch.testing.assert_close(loaded.bn.running_mean, vae.bn.running_mean)
            torch.testing.assert_close(loaded.bn.running_var, vae.bn.running_var)

            sf_path = good_dir / "diffusion_pytorch_model.safetensors"
            full_sd = load_file(str(sf_path))

            # Missing bn.* keys
            no_bn_dir = root / "no_bn"
            vae.save_pretrained(no_bn_dir)
            save_file(
                {k: v for k, v in full_sd.items() if not k.startswith("bn.")},
                str(no_bn_dir / "diffusion_pytorch_model.safetensors"),
            )
            with self.assertRaisesRegex(ValueError, "missing required encoder/bn keys"):
                load_flux2_vae(no_bn_dir, torch.float32)

            # Missing encoder.* keys
            no_enc_dir = root / "no_enc"
            vae.save_pretrained(no_enc_dir)
            save_file(
                {k: v for k, v in full_sd.items() if not k.startswith("encoder.conv_in")},
                str(no_enc_dir / "diffusion_pytorch_model.safetensors"),
            )
            with self.assertRaisesRegex(ValueError, "missing required encoder/bn keys"):
                load_flux2_vae(no_enc_dir, torch.float32)

            # Non-finite running_mean
            nan_dir = root / "nan_mean"
            vae.save_pretrained(nan_dir)
            nan_sd = dict(full_sd)
            bad_mean = full_sd["bn.running_mean"].clone()
            bad_mean[0] = float("nan")
            nan_sd["bn.running_mean"] = bad_mean
            save_file(nan_sd, str(nan_dir / "diffusion_pytorch_model.safetensors"))
            with self.assertRaisesRegex(ValueError, "running_mean"):
                load_flux2_vae(nan_dir, torch.float32)

            # Non-positive running_var
            zero_var_dir = root / "zero_var"
            vae.save_pretrained(zero_var_dir)
            z_sd = dict(full_sd)
            bad_var = full_sd["bn.running_var"].clone()
            bad_var[5] = 0.0
            z_sd["bn.running_var"] = bad_var
            save_file(z_sd, str(zero_var_dir / "diffusion_pytorch_model.safetensors"))
            with self.assertRaisesRegex(ValueError, "running_var"):
                load_flux2_vae(zero_var_dir, torch.float32)

    def test_bundled_moss_vae_if_present_passes_validation(self):
        moss_vae = Path("moss-image/vae")
        if not moss_vae.is_dir():
            self.skipTest("local moss-image/vae directory not present")
        vae = load_flux2_vae(moss_vae, torch.float32)
        self.assertEqual(tuple(vae.bn.running_mean.shape), (128,))
        self.assertTrue(bool(torch.isfinite(vae.bn.running_mean).all()))
        self.assertTrue(bool((vae.bn.running_var > 0).all()))


class CacheFreshnessProvenanceAndAuditTests(unittest.TestCase):
    def test_latents_only_detects_conflicting_original_size_and_source_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sample.txt").write_text("1girl", encoding="utf-8")
            # Stale 512x512 generation sorts before rebuilt 1024x1024 generation!
            _write_valid_latent(
                root / "sample_0512x0512_trainer.safetensors",
                (512, 512),
                original_size=(512, 512),
                source_sha256="old_sha",
            )
            _write_valid_latent(
                root / "sample_1024x1024_trainer.safetensors",
                (1024, 1024),
                original_size=(1024, 1024),
                source_sha256="new_sha",
            )
            with self.assertRaisesRegex(RuntimeError, "disagree on original_size"):
                MageFlowDataset(DatasetConfig(path=str(root), resolution=1024, source="latents"))

            # Same original_size across tiers, but differing source_sha256
            _write_valid_latent(
                root / "sample_0512x0512_trainer.safetensors",
                (512, 512),
                original_size=(1024, 1024),
                source_sha256="old_sha",
            )
            with self.assertRaisesRegex(RuntimeError, "disagree on source_sha256"):
                MageFlowDataset(
                    DatasetConfig(path=str(root), resolutions=[512, 1024], source="latents")
                )

    def test_duplicate_source_stems_rejected_in_dataset_cache_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "portrait.png"
            p2 = root / "portrait.jpg"
            Image.new("RGB", (256, 256), (10, 20, 30)).save(p1)
            Image.new("RGB", (256, 256), (40, 50, 60)).save(p2)
            (root / "portrait.txt").write_text("tag", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "share the stem 'portrait'"):
                check_duplicate_image_stems([p1, p2], root)

            with self.assertRaisesRegex(ValueError, "share the stem 'portrait'"):
                MageFlowDataset(
                    DatasetConfig(path=str(root), resolution=256, source="encode"),
                    require_cache=False,
                )

            class DummyVAE(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w = torch.nn.Parameter(torch.zeros(1))

                def encode(self, x):
                    return torch.zeros(len(x), 128, x.shape[-2] // 16, x.shape[-1] // 16)

            cacher = LatentCacher(DummyVAE(), device="cpu")
            bm = BucketManager(True, (256, 256), 256, 4096, 64)
            with self.assertRaisesRegex(ValueError, "share the stem 'portrait'"):
                cacher.cache_batch([p1, p2], bm)

            args = SimpleNamespace(
                path=str(root),
                model_path=str(root),
                model_family="moss_image",
                cache_validation="warn",
                vae_path=None,
                flux2_vae=True,
                resolution=[256],
                min_bucket_reso=256,
                max_bucket_reso=4096,
                bucket_reso_steps=64,
                upscale=False,
                multires=False,
                overwrite=False,
                allow_missing_captions=False,
                dry_run=True,
                device="cpu",
                batch_size=1,
                devices="",
                shard_index=0,
                num_shards=1,
            )
            with self.assertRaisesRegex(ValueError, "share the stem 'portrait'"):
                cache_latents.cmd_cache(args)

    def test_provenance_source_sha_caching_encode_dtype_and_storage_dtype(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vae = root / "vae.safetensors"
            vae.write_bytes(b"fake-vae-weights")
            expected = vae_identity("", vae, "moss_image")
            self.assertEqual(expected["encode_dtype"], "float32")
            self.assertEqual(expected["storage_dtype"], "float32")

            img = root / "pic.png"
            Image.new("RGB", (512, 512), (20, 40, 60)).save(img)
            (root / "pic.txt").write_text("a tag", encoding="utf-8")
            sha = file_sha256(img)

            # BF16-encoded MOSS cache must fail validation
            bf16_enc_cache = root / "pic_0256x0256_trainer.safetensors"
            _write_valid_latent(
                bf16_enc_cache,
                (256, 256),
                original_size=(512, 512),
                source_sha256=sha,
                provenance=dict(expected, encode_dtype="bfloat16"),
            )
            with self.assertRaisesRegex(ValueError, "encode_dtype mismatch"):
                validate_cache(bf16_enc_cache, expected, "warn", source=img)

            # Stored BF16 tensor must fail BOTH load_cached_latent and validate_cache
            bf16_store_cache = root / "pic_0512x0512_trainer.safetensors"
            _write_valid_latent(
                bf16_store_cache,
                (512, 512),
                original_size=(512, 512),
                source_sha256=sha,
                provenance=expected,
                dtype=torch.bfloat16,
            )
            with self.assertRaisesRegex(ValueError, "float32"):
                load_cached_latent(bf16_store_cache)
            with self.assertRaisesRegex(ValueError, "storage_dtype mismatch"):
                validate_cache(bf16_store_cache, expected, "warn", source=img)

            # Now write two valid FP32 tier caches for the same source image
            _write_valid_latent(
                bf16_enc_cache,
                (256, 256),
                original_size=(512, 512),
                source_sha256=sha,
                provenance=expected,
            )
            _write_valid_latent(
                bf16_store_cache,
                (512, 512),
                original_size=(512, 512),
                source_sha256=sha,
                provenance=expected,
            )
            ds = MageFlowDataset(
                DatasetConfig(
                    path=str(root),
                    resolutions=[256, 512],
                    source="images",
                    min_bucket_reso=256,
                )
            )
            train = SimpleNamespace(
                model_path="",
                vae_path=str(vae),
                model_family="moss_image",
                flux2_vae=False,
            )
            hash_calls = []
            real_sha = file_sha256

            def counting_sha(p):
                hash_calls.append(Path(p).resolve())
                return real_sha(p)

            with patch("trainer.data.cache_provenance.file_sha256", side_effect=counting_sha):
                validate_dataset_caches(ds, train, policy="strict")
            # Source image was hashed exactly once across both 256 and 512 tiers!
            self.assertEqual(hash_calls.count(img.resolve()), 1)

            # Replace source image with same dimensions -> must fail validate_dataset_caches!
            Image.new("RGB", (512, 512), (200, 10, 10)).save(img)
            with self.assertRaisesRegex(ValueError, "source image content changed"):
                validate_dataset_caches(ds, train, policy="strict")

    def test_audit_cache_blocks_corrupt_duplicates_unverified_and_disk_estimate_exact(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "a.png"
            Image.new("RGB", (1024, 1024), (100, 120, 140)).save(img)
            (root / "a.txt").write_text("tag", encoding="utf-8")

            # 0-byte fake cache MUST NOT be safe to delete!
            cache_file = root / "a_1024x1024_trainer.safetensors"
            cache_file.write_bytes(b"")
            rep = audit_cache(root, IMAGE_EXTENSIONS)
            self.assertFalse(rep.safe_to_delete_images)
            self.assertEqual(len(rep.corrupt_caches), 1)

            # Valid float32 cache WITHOUT provenance -> unverified -> NOT safe to delete!
            _write_valid_latent(
                cache_file,
                (1024, 1024),
                original_size=(1024, 1024),
                source_sha256=file_sha256(img),
            )
            rep = audit_cache(root, IMAGE_EXTENSIONS)
            self.assertFalse(rep.safe_to_delete_images)
            self.assertEqual(rep.unverified_provenance, [cache_file.name])

            # Valid float32 cache WITH verified provenance + matching source -> SAFE!
            prov = {"vae_sha256": "abc123", "encode_dtype": "float32", "storage_dtype": "float32"}
            _write_valid_latent(
                cache_file,
                (1024, 1024),
                original_size=(1024, 1024),
                source_sha256=file_sha256(img),
                provenance=prov,
            )
            rep = audit_cache(root, IMAGE_EXTENSIONS)
            self.assertTrue(rep.safe_to_delete_images)

            # Adding duplicate stem a.jpg -> NOT safe!
            dup = root / "a.jpg"
            Image.new("RGB", (1024, 1024), (10, 20, 30)).save(dup)
            rep = audit_cache(root, IMAGE_EXTENSIONS)
            self.assertFalse(rep.safe_to_delete_images)
            self.assertIn("a", rep.duplicate_stems)
            dup.unlink()

            # Check dry-run disk-space estimate for 1024x1024: 128 * 4 * 64 * 64 = 2.097 MB (~2 MB)
            args = SimpleNamespace(
                path=str(root),
                model_path=str(root),
                model_family="moss_image",
                cache_validation="warn",
                vae_path=None,
                flux2_vae=True,
                resolution=[1024],
                min_bucket_reso=256,
                max_bucket_reso=4096,
                bucket_reso_steps=64,
                upscale=False,
                multires=False,
                overwrite=False,
                allow_missing_captions=False,
                dry_run=True,
                device="cpu",
                batch_size=1,
                devices="",
                shard_index=0,
                num_shards=1,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cache_latents.cmd_cache(args)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("~      2 MB", out)


class ImageDecodingAndMaskTransparencyTests(unittest.TestCase):
    def test_16bit_grayscale_scaling_not_clipped(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gray16.png"
            arr16 = np.zeros((64, 64), dtype=np.uint16)
            arr16[:16, :] = 128
            arr16[16:32, :] = 255
            arr16[32:48, :] = 32768
            arr16[48:, :] = 65535
            Image.fromarray(arr16).save(p)

            rgb = np.asarray(open_rgb_image(p))
            self.assertEqual(rgb.shape, (64, 64, 3))
            self.assertLessEqual(int(rgb[0, 0, 0]), 2)       # 128 / 65535 * 255 ~= 0.5
            self.assertLessEqual(int(rgb[20, 0, 0]), 2)      # 255 / 65535 * 255 ~= 1.0
            self.assertAlmostEqual(int(rgb[40, 0, 0]), 128, delta=1)
            self.assertEqual(int(rgb[60, 0, 0]), 255)

    def test_transparent_rgba_and_palette_composite_white_and_opaque_rgb_bit_identical(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # RGBA with hidden garbage RGB behind alpha=0
            rgba = np.zeros((64, 64, 4), dtype=np.uint8)
            rgba[:, :, :3] = (23, 50, 79)
            rgba[:32, :, 3] = 255  # top half opaque
            rgba[32:, :, 3] = 0    # bottom half transparent
            p_rgba = root / "alpha.png"
            Image.fromarray(rgba, mode="RGBA").save(p_rgba)
            out = np.asarray(open_rgb_image(p_rgba))
            self.assertEqual(out[0, 0].tolist(), [23, 50, 79])
            self.assertEqual(out[48, 0].tolist(), [255, 255, 255])

            # Palette PNG with transparency index 0 holding garbage color (10, 20, 30)
            pal = Image.new("P", (64, 64), color=0)
            pal.putpalette([10, 20, 30, 100, 150, 200] + [0] * 762)
            for y in range(32):
                for x in range(64):
                    pal.putpixel((x, y), 1)
            p_pal = root / "pal.png"
            pal.save(p_pal, transparency=0)
            out_pal = np.asarray(open_rgb_image(p_pal))
            self.assertEqual(out_pal[0, 0].tolist(), [100, 150, 200])
            self.assertEqual(out_pal[48, 0].tolist(), [255, 255, 255])

            # Opaque 8-bit RGB remains bit-identical
            rng = np.random.default_rng(7)
            raw = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            p_rgb = root / "opaque.png"
            Image.fromarray(raw, mode="RGB").save(p_rgb)
            np.testing.assert_array_equal(np.asarray(open_rgb_image(p_rgb)), raw)

    def test_exif_orientation_consistent_across_size_and_crop(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rotated.jpg"
            im = Image.new("RGB", (128, 256), (40, 80, 120))
            exif = im.getexif()
            exif[0x0112] = 6  # Rotate 90 CW -> displayed as 256x128
            im.save(p, exif=exif)
            self.assertEqual(read_image_size(p), (256, 128))
            bm = BucketManager(True, (256, 256), 128, 4096, 64)
            cropped, meta = load_and_crop(p, bm)
            self.assertEqual(meta["original_size"], (256, 128))
            self.assertEqual(cropped.size, (256, 128))

    def test_palette_and_trns_transparent_masks_composite_over_black(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Indexed PNG where palette index 0 is white-transparent, index 1 is white-opaque
            pal = Image.new("P", (64, 64), color=0)
            pal.putpalette([255, 255, 255, 255, 255, 255] + [0] * 762)
            for y in range(32):
                for x in range(64):
                    pal.putpixel((x, y), 1)
            p_pal = root / "mask_pal.png"
            pal.save(p_pal, transparency=0)
            cov = load_mask(p_pal, (64, 64), (64, 64), (64, 64))
            torch.testing.assert_close(cov[0, :2, :], torch.ones((2, 4)), rtol=0, atol=1e-6)
            torch.testing.assert_close(cov[0, 2:, :], torch.zeros((2, 4)), rtol=0, atol=1e-6)

            # RGB PNG with color-key transparency on white (255, 255, 255)
            rgb_mask = Image.new("RGB", (64, 64), (255, 255, 255))
            p_trns = root / "mask_trns.png"
            rgb_mask.save(p_trns, transparency=(255, 255, 255))
            cov_trns = load_mask(p_trns, (64, 64), (64, 64), (64, 64))
            torch.testing.assert_close(cov_trns, torch.zeros((1, 4, 4)), rtol=0, atol=1e-6)


class DatasetFixesTests(unittest.TestCase):
    def test_texture_oversize_skip_never_upscales_undersized_images(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Two undersized (512x512) and two fitting (1400x1400) images
            for i in range(2):
                Image.new("RGB", (512, 512), (90, 90, 90)).save(root / f"small_{i}.png")
                (root / f"small_{i}.txt").write_text("small", encoding="utf-8")
                Image.new("RGB", (1400, 1400), (180, 180, 180)).save(root / f"big_{i}.png")
                (root / f"big_{i}.txt").write_text("big", encoding="utf-8")

            tcfg = TextureConfig(canvases=[(1024, 1024)], oversize="skip")
            cfg = DatasetConfig(path=str(root), resolution=1024, source="encode", texture=tcfg)
            ds = MageFlowDataset(cfg)
            sampler = BucketBatchSampler(ds, batch_size=2, shuffle=False, seed=0)
            sampler.set_curriculum(
                Curriculum([Phase(at=0.0, mode="texture")]), total_epochs=1, texture=tcfg
            )
            batches = list(sampler)
            self.assertEqual(len(sampler), len(batches))
            self.assertEqual(len(sampler), 1)
            served_paths = []
            for batch in batches:
                for item in batch:
                    sample = ds[item]
                    served_paths.append(Path(sample["path"]).name)
                    self.assertEqual(sample["bucket"], (1024, 1024))
            self.assertEqual(sorted(served_paths), ["big_0.png", "big_1.png"])

            # Verify len(sampler) == len(list(sampler)) and phase alignment on mixed fullres+texture too
            mixed_cur = Curriculum([Phase(at=0.0, mode="fullres"), Phase(at=0.5, mode="texture")])
            sampler_mixed = BucketBatchSampler(ds, batch_size=1, shuffle=True, seed=3)
            sampler_mixed.set_curriculum(mixed_cur, total_epochs=2, texture=tcfg)
            for ep in range(2):
                sampler_mixed.set_epoch(ep)
                yielded = list(sampler_mixed)
                self.assertEqual(len(sampler_mixed), len(yielded))
                for emitted_idx, batch in enumerate(yielded):
                    expected_phase = sampler_mixed._phase_for(emitted_idx)
                    self.assertIs(batch[0][2], expected_phase)
                    if expected_phase.mode == "texture":
                        self.assertEqual(batch[0][3], (1024, 1024))
                        self.assertTrue(ds.entries[batch[0][0]].path.name.startswith("big_"))

            # Direct _texture_sample on undersized image under oversize="skip" refuses fallback
            small_entry = next(e for e in ds.entries if e.path.name == "small_0.png")
            with self.assertRaisesRegex(ValueError, "oversize='skip'"):
                ds._texture_sample(small_entry, (1024, 1024), random.Random(0))

    def test_staged_batch_sampler_supports_fractional_num_repeats_step_and_epoch_modes(self):
        for n_images in (5, 1):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                for i in range(n_images):
                    img = root / f"img{i}.png"
                    Image.new("RGB", (512, 512), (10 * i, 20, 30)).save(img)
                    (root / f"img{i}.txt").write_text("tag", encoding="utf-8")
                    for res in (256, 512):
                        _write_valid_latent(
                            cache_path(img, (res, res)),
                            (res, res),
                            original_size=(512, 512),
                        )

                cfg = DatasetConfig(
                    path=str(root),
                    resolutions=[256, 512],
                    source="images",
                    tier_collapse="repeat",
                    num_repeats=0.5,
                    cache_validation="off",
                )
                ds = MageFlowDataset(cfg, caption_seed=7)

                # 1. Step-based staged mode across world=1 and world=2 (variable / empty cycles)
                step_sched = ResolutionSchedule(
                    enabled=True,
                    unit="steps",
                    stages=[
                        {"resolution": 256, "share": 0.5},
                        {"resolution": 512, "share": 0.5},
                    ],
                )
                for world in (1, 2):
                    for rank in range(world):
                        sampler = StagedBatchSampler(
                            ds,
                            {256: 2, 512: 2},
                            step_sched,
                            steps=6,
                            seed=5,
                            rank=rank,
                            world=world,
                            accumulation=1,
                        )
                        for stage in (0, 1):
                            sampler.configure(stage, 0, 4)
                            full = list(sampler)
                            self.assertEqual(len(full), 4)
                            self.assertTrue(all(len(b) == 2 for b in full))
                            # Mid-stream cursor resume matches uninterrupted slice exactly
                            sampler.configure(stage, 2, 2)
                            self.assertEqual(list(sampler), full[2:])

                # 2. Epoch-based staged mode across world=1 and world=2 (incl. empty epoch 1 for n=1)
                epoch_sched = ResolutionSchedule(
                    enabled=True,
                    unit="epochs",
                    stages=[
                        {"resolution": 256, "share": 0.5},
                        {"resolution": 512, "share": 0.5},
                    ],
                )
                for world in (1, 2):
                    for stage in (0, 1):
                        total_seen = 0
                        for rank in range(world):
                            sampler = StagedBatchSampler(
                                ds,
                                {256: 2, 512: 2},
                                epoch_sched,
                                steps=4,
                                seed=5,
                                rank=rank,
                                world=world,
                                accumulation=1,
                            )
                            first = sum(sampler.epoch_counts[:stage])
                            for ep in range(first, first + sampler.epoch_counts[stage]):
                                sampler.configure_epoch(stage, ep)
                                batches = list(sampler)
                                self.assertEqual(len(batches), len(sampler))
                                self.assertTrue(all(len(b) > 0 for b in batches))
                                total_seen += sum(len(b) for b in batches)
                                for cur in range(len(batches) + 1):
                                    sampler.configure_epoch(stage, ep, cur)
                                    self.assertEqual(list(sampler), batches[cur:])
                        self.assertEqual(total_seen, sampler.plan[stage]["images"])

    def test_bucket_splitting_by_texture_ok_only_when_texture_phases_active(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subj = root / "subject"
            reg = root / "reg"
            subj.mkdir()
            reg.mkdir()
            for i in range(7):
                Image.new("RGB", (512, 512), (10, 20, 30)).save(subj / f"s{i}.png")
                (subj / f"s{i}.txt").write_text("subject", encoding="utf-8")
            Image.new("RGB", (512, 512), (200, 0, 0)).save(reg / "r0.png")
            (reg / "r0.txt").write_text("reg", encoding="utf-8")

            cfg = DatasetConfig(
                subsets=[
                    SubsetConfig(path=str(subj), texture=True),
                    SubsetConfig(path=str(reg), texture=False),
                ],
                resolution=512,
                source="encode",
            )
            ds = MageFlowDataset(cfg)
            sampler = BucketBatchSampler(ds, batch_size=8, shuffle=False, seed=0)
            # Without texture phases: single unified batch of 8 (no isolated batch of 1!)
            self.assertEqual([len(b) for b in sampler._batches()], [8])

            # With fullres-only curriculum: still single unified batch of 8
            sampler.set_curriculum(Curriculum([Phase(at=0.0, mode="fullres")]), total_epochs=1)
            self.assertEqual([len(b) for b in sampler._batches()], [8])

            # With active texture phase: cleanly split into [7] and [1]
            sampler.set_curriculum(
                Curriculum([Phase(at=0.0, mode="fullres"), Phase(at=0.5, mode="texture")]),
                total_epochs=1,
            )
            self.assertEqual(sorted(len(b) for b in sampler._batches()), [1, 7])

    def test_allow_missing_captions_enforced_in_image_backed_modes_and_blank_moss_warns(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (256, 256), (10, 20, 30)).save(root / "a.png")
            Image.new("RGB", (256, 256), (40, 50, 60)).save(root / "b.png")
            (root / "a.txt").write_text("a tag", encoding="utf-8")

            # source="encode" (default require_cache=True) refuses missing caption unless allowed
            with self.assertRaisesRegex(RuntimeError, "allow_missing_captions"):
                MageFlowDataset(DatasetConfig(path=str(root), resolution=256, source="encode"))

            ds_ok = MageFlowDataset(
                DatasetConfig(
                    path=str(root),
                    resolution=256,
                    source="encode",
                    allow_missing_captions=True,
                )
            )
            self.assertEqual({e.path.stem: e.tags for e in ds_ok.entries}, {"a": "a tag", "b": ""})

            # source="images" (with caches, default require_cache=True) also enforces it
            for stem in ("a", "b"):
                _write_valid_latent(
                    root / f"{stem}_0256x0256_trainer.safetensors",
                    (256, 256),
                    original_size=(256, 256),
                )
            with self.assertRaisesRegex(RuntimeError, "allow_missing_captions"):
                MageFlowDataset(DatasetConfig(path=str(root), resolution=256, source="images"))

            # Blank .txt alongside _moss.json emits a warning
            (root / "b.txt").write_text("   \n", encoding="utf-8")
            doc = {"caption": {"short": "s", "medium": "m", "long": "l"}}
            (root / "b_moss.json").write_text(json.dumps(doc), encoding="utf-8")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                MageFlowDataset(
                    DatasetConfig(
                        path=str(root),
                        resolution=256,
                        source="images",
                        caption=CaptionConfig(caption_mode="mixed_json"),
                    )
                )
            self.assertTrue(
                any("blank .txt" in str(w.message) for w in caught),
                f"Expected blank .txt warning, got {[str(w.message) for w in caught]}",
            )

    def test_fractional_num_repeats_carries_deterministically_across_epochs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (256, 256), (10, 20, 30)).save(root / "only.png")
            (root / "only.txt").write_text("tag", encoding="utf-8")

            ds1 = MageFlowDataset(
                DatasetConfig(path=str(root), resolution=256, source="encode", num_repeats=0.5),
                caption_seed=42,
            )
            counts1 = [len(ds1.epoch_indices(ep)) for ep in range(6)]
            self.assertEqual(counts1, [1, 0, 1, 0, 1, 0])
            # Replay determinism: querying epoch 0 again yields the same result
            self.assertEqual(len(ds1.epoch_indices(0)), 1)

            # 5 images at 0.5 repeats -> alternates [3, 2, 3, 2] instead of [2, 2, 2, 2]
            for i in range(4):
                Image.new("RGB", (256, 256), (i, 20, 30)).save(root / f"extra_{i}.png")
                (root / f"extra_{i}.txt").write_text("tag", encoding="utf-8")
            ds5 = MageFlowDataset(
                DatasetConfig(path=str(root), resolution=256, source="encode", num_repeats=0.5),
                caption_seed=42,
            )
            counts5 = [len(ds5.epoch_indices(ep)) for ep in range(4)]
            self.assertEqual(counts5, [3, 2, 3, 2])
            self.assertEqual(sum(counts5), 10)


class TokenPackingDdpFairnessTests(unittest.TestCase):
    def test_ddp_group_rank_randomization_and_padding_rotation(self):
        @dataclass
        class _E:
            bucket: tuple[int, int]
            resolution: int
            tags: str = "a"
            nl: str | None = None
            moss: dict | None = None
            texture_ok: bool = True

        class _DS:
            def __init__(self, entries):
                self.entries = entries
                self.weighted = False

            def __len__(self):
                return len(self.entries)

        # 3 singleton packs that cannot merge at budget=7000: 1280^2, 1152^2, 1088^2
        entries = [_E((1280, 1280), 1280), _E((1152, 1152), 1152), _E((1088, 1088), 1088)]
        ds = _DS(entries)
        sampler = TokenBudgetBatchSampler(
            ds, token_budget=7000, max_text_tokens=16, shuffle=True, seed=0, ddp_group_size=2
        )
        first_indices = []
        full_group_rank_loads = [0, 0]
        for ep in range(4):
            sampler.set_epoch(ep)
            batches = [[item[0] for item in b] for b in sampler]
            self.assertEqual(len(batches), 3)
            # Smallest pack stays as tail; index 0 (which Accelerate repeats) rotates!
            self.assertEqual(batches[-1], [2])
            first_indices.append(batches[0][0])
            for pos in range(2):
                full_group_rank_loads[pos] += sum(sampler._entry_tokens[i] for i in batches[pos])
        # Over 4 epochs, index 0 visited both pack 0 and pack 1 equally (2 each, NOT 4x pack 0!)
        self.assertEqual(first_indices.count(0), 2)
        self.assertEqual(first_indices.count(1), 2)
        # Within balanced groups, earlier ranks do NOT systematically get heavier loads
        self.assertEqual(full_group_rank_loads[0], full_group_rank_loads[1])

        # Single-GPU ddp_group_size=1 is accepted cleanly
        single = TokenBudgetBatchSampler(ds, token_budget=7000, ddp_group_size=1)
        self.assertEqual(single.ddp_group_size, 1)
        self.assertEqual(len(list(single)), 3)


class CaptionAndVariationFixesTests(unittest.TestCase):
    def test_protected_tags_case_pinning_and_duplicate_dropout(self):
        cfg = CaptionConfig(
            shuffle_tags=True,
            tag_dropout_percent=1.0,
            min_tags_kept=0,
            protected_tags={"MyHero", "Blue_Eyes"},
        )
        self.assertEqual(cfg.protected_tags, {"myhero", "blue_eyes"})
        tags = ["bg", "MYHERO", "hat", "blue_eyes", "tree"]
        kept = process_tags(tags, cfg, random.Random(0))
        self.assertEqual(kept, ["MYHERO", "blue_eyes"])

        # Protected tags stay pinned at their exact index during shuffling!
        cfg_shuf = CaptionConfig(
            shuffle_tags=True,
            tag_dropout_percent=0.0,
            protected_tags={"MyHero"},
        )
        tags_shuf = ["a", "b", "MYHERO", "c", "d", "e"]
        seen_orders = set()
        for seed in range(20):
            out = process_tags(tags_shuf, cfg_shuf, random.Random(seed))
            self.assertEqual(out[2], "MYHERO")
            seen_orders.add(tuple(out))
        self.assertGreater(len(seen_orders), 1)

        # Dropping one duplicate must NOT resurrect the dropped copy
        cfg_dup = CaptionConfig(
            shuffle_tags=False,
            tag_dropout_percent=0.25,  # 1 of 4 dropped
            min_tags_kept=0,
        )
        for seed in range(20):
            out = process_tags(["cat", "cat", "dog", "bird"], cfg_dup, random.Random(seed))
            self.assertEqual(len(out), 3)

        # from_dict merges inline protected_tags + protected_tags_file
        with tempfile.TemporaryDirectory() as td:
            ptf = Path(td) / "protected.txt"
            ptf.write_text("# comment\nFileTag\n", encoding="utf-8")
            merged = CaptionConfig.from_dict(
                {"protected_tags": ["InlineTag"], "protected_tags_file": str(ptf)}
            )
            self.assertEqual(merged.protected_tags, {"inlinetag", "filetag"})

    def test_mixed_weights_order_independent_and_nl_preserves_punctuation(self):
        cfg_a = CaptionConfig(caption_mode="mixed", mixed_weights={"tags": 50, "nl": 50})
        cfg_b = CaptionConfig(caption_mode="mixed", mixed_weights={"nl": 50, "tags": 50})
        self.assertEqual(list(cfg_a.mixed_weights), list(cfg_b.mixed_weights))
        for seed in range(20):
            self.assertEqual(
                build_caption("tag1", "Sentence one. Sentence two.", cfg_a, random.Random(seed)),
                build_caption("tag1", "Sentence one. Sentence two.", cfg_b, random.Random(seed)),
            )

        # _nl.txt shuffling preserves punctuation and quoted spans without ".."
        cfg_nl = CaptionConfig(nl_shuffle_sentences=True)
        for seed in range(20):
            out = process_nl("A cat. A dog. A fox.", cfg_nl, random.Random(seed))
            self.assertNotIn("..", out)
            self.assertTrue(out.endswith("."))
            self.assertEqual(sorted(s.rstrip(".") for s in out.split(". ")), ["A cat", "A dog", "A fox"])
        quoted = 'Scene. A sign reads "Yes! Come in." Rain falls! All clear?'
        for seed in range(16):
            out_q = process_nl(quoted, cfg_nl, random.Random(seed))
            self.assertIn('A sign reads "Yes! Come in."', out_q)
            self.assertIn("Rain falls!", out_q)
            self.assertIn("All clear?", out_q)
            self.assertNotIn("..", out_q)

    def test_caption_variation_slot_coverage_weighted_and_staged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = SimpleNamespace(
                path=root / "img.png", tags="a, b, c, d, e, f", nl=None
            )
            cfg = CaptionConfig(shuffle_tags=True)
            cache = CaptionVariationCache(root / "cache.sqlite", "enc")
            cache.prepare([entry], cfg, 42, 4)

            # 1. Weighted occurrence=0 across 4 consecutive epochs hits ALL 4 slots (no Cantor skip!)
            seen_w = [cache.caption(0, ep, occurrence=0) for ep in range(4)]
            self.assertEqual(len(set(seen_w)), 4)

            # 2. Weighted 2 occurrences per epoch across 2 epochs hits ALL 4 slots!
            seen_2x = [
                cache.caption(0, ep, occurrence=occ)
                for ep in range(2)
                for occ in range(2)
            ]
            self.assertEqual(len(set(seen_2x)), 4)
            cache.close()

            # 3. Staged 3-tier pool (totals=3, count=15) visits 15/15 distinct slots in every stage!
            entries_3 = [
                SimpleNamespace(path=root / f"img_{r:04d}x{r:04d}_trainer.safetensors",
                                tags="a, b, c, d, e, f, g", nl=None)
                for r in (512, 768, 1024)
            ]
            cache_st = CaptionVariationCache(root / "staged.sqlite", "enc")
            cache_st.prepare(entries_3, cfg, 7, 15)
            for stage in range(3):
                got = [cache_st.caption(stage, ep + 1000003 * stage) for ep in range(15)]
                self.assertEqual(len(set(got)), 15, f"stage {stage} skipped slots")
            cache_st.close()

            # 4. Fractional num_repeats=0.5 through MageFlowDataset hits ALL 4/4 slots on its 4 visits!
            img_dir = root / "frac"
            img_dir.mkdir()
            Image.new("RGB", (256, 256)).save(img_dir / "one.png")
            (img_dir / "one.txt").write_text("t1, t2, t3, t4, t5, t6", encoding="utf-8")
            ds = MageFlowDataset(
                DatasetConfig(
                    path=str(img_dir),
                    resolution=256,
                    source="encode",
                    num_repeats=0.5,
                    caption=cfg,
                ),
                caption_seed=11,
            )
            cache_frac = CaptionVariationCache(root / "frac.sqlite", "enc")
            cache_frac.prepare(ds.entries, cfg, 11, 4)
            ds.caption_variation_cache = cache_frac
            frac_caps = []
            for ep in range(8):
                for occ, idx in enumerate(ds.epoch_indices(ep)):
                    frac_caps.append(ds[(idx, ep, None, None, occ)]["caption"])
            self.assertEqual(len(frac_caps), 4)
            self.assertEqual(len(set(frac_caps)), 4)
            cache_frac.close()

    def test_moss_fallback_bundled_tokenizer_fingerprinted(self):
        from trainer.modeling.moss_loader import ASSETS

        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "moss_no_tok"
            (model_dir / "text_encoder").mkdir(parents=True)
            (model_dir / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
            cfg = SimpleNamespace(
                train=SimpleNamespace(
                    model_path=str(model_dir),
                    model_family="moss_image",
                    dtype="bfloat16",
                    max_text_tokens=512,
                ),
                quant=QuantConfig(mode="none", quantize_text_encoder=False),
            )
            payload = _encoder_fingerprint_payload(cfg)
            fingerprinted_paths = {p for p, _, _ in payload["files"]}
            self.assertIn(str((ASSETS / "tokenizer.json").resolve()), fingerprinted_paths)
            self.assertIn(str((ASSETS / "chat_template.jinja").resolve()), fingerprinted_paths)

            # Adding a local tokenizer directory changes the fingerprint away from bundled fallback
            fp_fallback = encoder_fingerprint(cfg)
            (model_dir / "tokenizer").mkdir()
            (model_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            fp_local = encoder_fingerprint(cfg)
            self.assertNotEqual(fp_fallback, fp_local)


class StagedTierCollapseTests(unittest.TestCase):
    @staticmethod
    def _make_latents_fixture(root: Path, sizes: list[tuple[int, int]], tiers: list[int]) -> None:
        managers = {
            t: BucketManager(
                no_upscale=True, max_reso=(t, t), min_size=256, max_size=1920, reso_steps=64
            )
            for t in tiers
        }
        for i, (w, h) in enumerate(sizes):
            stem = f"img{i:03d}"
            (root / f"{stem}.txt").write_text(f"tag{i}, shared", encoding="utf-8")
            seen: set[tuple[int, int]] = set()
            for t in tiers:
                b = managers[t].select_bucket(w, h)[0]
                if b in seen:
                    continue
                seen.add(b)
                _write_valid_latent(
                    root / f"{stem}_{b[0]:04d}x{b[1]:04d}_trainer.safetensors",
                    b,
                    original_size=(w, h),
                    source_sha256=f"{i:016x}",
                )

    @staticmethod
    def _make_staged_config(root: Path, tiers: list[int], tier_collapse: str, unit: str = "steps"):
        from trainer.training.config import Config
        from trainer.training.resolution_schedule import ResolutionSchedule

        share = 1.0 / len(tiers)
        shares = [share] * (len(tiers) - 1)
        shares.append(1.0 - sum(shares))
        if unit == "stage_epochs":
            stages = [{"resolution": r, "epochs": 1.0} for r in tiers]
        else:
            stages = [{"resolution": r, "share": s} for r, s in zip(tiers, shares)]
        cfg = Config(
            dataset=DatasetConfig(
                path=str(root),
                source="latents",
                resolutions=tiers,
                tier_collapse=tier_collapse,
                cache_validation="off",
            )
        )
        cfg.train.model_family = "moss_image"
        cfg.train.pack_resolutions = True
        cfg.train.batch_size = {r: 1 for r in tiers}
        if unit == "epochs":
            cfg.train.epochs = len(tiers) * 2
            cfg.train.max_steps = None
        elif unit == "stage_epochs":
            cfg.train.epochs = None
            cfg.train.max_steps = None
        else:
            cfg.train.max_steps = len(tiers) * 4
        cfg.resolution_schedule = ResolutionSchedule(enabled=True, unit=unit, stages=stages)
        return cfg

    def test_staged_dedup_upper_stage_sees_only_growing_sources_and_repeat_keeps_all(self):
        from trainer.data.staged import StagedBatchSampler
        from trainer.training.resolution_schedule import ResolutionSchedule

        tiers = [512, 768, 1024]
        sizes = [(512, 512), (512, 512), (1200, 1200), (1200, 1200)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes, tiers)
            sched_steps = ResolutionSchedule(
                enabled=True,
                unit="steps",
                stages=[
                    {"resolution": 512, "share": 0.25},
                    {"resolution": 768, "share": 0.25},
                    {"resolution": 1024, "share": 0.50},
                ],
            )
            sched_epochs = ResolutionSchedule(
                enabled=True,
                unit="epochs",
                stages=[
                    {"resolution": 512, "share": 0.25},
                    {"resolution": 768, "share": 0.25},
                    {"resolution": 1024, "share": 0.50},
                ],
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_dedup = MageFlowDataset(
                    DatasetConfig(
                        path=str(root),
                        source="latents",
                        resolutions=tiers,
                        tier_collapse="dedup",
                        cache_validation="off",
                    )
                )
                ds_repeat = MageFlowDataset(
                    DatasetConfig(
                        path=str(root),
                        source="latents",
                        resolutions=tiers,
                        tier_collapse="repeat",
                        cache_validation="off",
                    )
                )

            batches = {512: 1, 768: 1, 1024: 1}
            sampler_dedup = StagedBatchSampler(ds_dedup, batches, sched_steps, 8, seed=0)
            sampler_repeat = StagedBatchSampler(ds_repeat, batches, sched_steps, 8, seed=0)
            self.assertNotEqual(sampler_dedup.identity, sampler_repeat.identity)

            # Under dedup, stage 0 sees all 4 sources while upper stages see ONLY growing sources.
            for stage, expected_keys in enumerate([
                {"img000", "img001", "img002", "img003"},
                {"img002", "img003"},
                {"img002", "img003"},
            ]):
                sampler_dedup.configure(stage, 0, 8)
                seen_keys = {
                    ds_dedup.entries[item[0]].source_key
                    for batch in sampler_dedup
                    for item in batch
                }
                self.assertEqual(seen_keys, expected_keys)

            # Under repeat, every stage sees all 4 sources.
            for stage in range(3):
                sampler_repeat.configure(stage, 0, 8)
                seen_keys = {
                    ds_repeat.entries[item[0]].source_key
                    for batch in sampler_repeat
                    for item in batch
                }
                self.assertEqual(seen_keys, {"img000", "img001", "img002", "img003"})

            # Also verify epoch mode under dedup.
            ep_sampler = StagedBatchSampler(ds_dedup, batches, sched_epochs, 4, seed=0)
            self.assertEqual([row["entries"] for row in ep_sampler.plan], [4, 2, 2])
            ep_sampler.configure_epoch(2, sum(ep_sampler.epoch_counts[:2]))
            seen_ep_keys = {
                ds_dedup.entries[item[0]].source_key
                for batch in ep_sampler
                for item in batch
            }
            self.assertEqual(seen_ep_keys, {"img002", "img003"})

    def test_staged_dedup_empty_upper_stage_raises_clear_error(self):
        from trainer.data.staged import StagedBatchSampler
        from trainer.tools.stage_plan import inspect_plan

        tiers = [512, 768, 1024]
        sizes = [(512, 512), (512, 512), (512, 512)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes, tiers)
            cfg_dedup = self._make_staged_config(root, tiers, tier_collapse="dedup")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_dedup = MageFlowDataset(cfg_dedup.dataset)
            with self.assertRaises(ValueError) as ctx:
                StagedBatchSampler(
                    ds_dedup,
                    cfg_dedup.train.batch_size,
                    cfg_dedup.resolution_schedule,
                    cfg_dedup.train.max_steps,
                )
            msg = str(ctx.exception)
            self.assertIn("768px", msg)
            self.assertIn("1024px", msg)
            self.assertIn("tier_collapse", msg)
            self.assertIn("repeat", msg)

            # inspect_plan also raises the same clear error under dedup...
            with self.assertRaises(ValueError) as plan_ctx:
                inspect_plan(cfg_dedup, world=1)
            plan_msg = str(plan_ctx.exception)
            self.assertIn("768px", plan_msg)
            self.assertIn("1024px", plan_msg)
            self.assertIn("tier_collapse", plan_msg)

            # ...and succeeds cleanly under repeat.
            cfg_repeat = self._make_staged_config(root, tiers, tier_collapse="repeat")
            plan_repeat = inspect_plan(cfg_repeat, world=1)
            self.assertEqual([r["entries"] for r in plan_repeat["stages"]], [3, 3, 3])

    def test_staged_dedup_sparse_upper_stage_warns_under_20_percent(self):
        from trainer.data.staged import StagedBatchSampler
        from trainer.tools.stage_plan import inspect_plan

        tiers = [512, 1024]
        # 1 of 6 (16.7% < 20%) grows to 1024px -> must warn under dedup
        sizes_sparse = [(512, 512)] * 5 + [(1200, 1200)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes_sparse, tiers)

            cfg_dedup = self._make_staged_config(root, tiers, tier_collapse="dedup")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_dedup = MageFlowDataset(cfg_dedup.dataset)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                StagedBatchSampler(
                    ds_dedup,
                    cfg_dedup.train.batch_size,
                    cfg_dedup.resolution_schedule,
                    cfg_dedup.train.max_steps,
                )
            sparse_warns = [str(w.message) for w in caught if "1024px" in str(w.message)]
            self.assertEqual(len(sparse_warns), 1, f"got warnings: {[str(w.message) for w in caught]}")
            self.assertIn("1/6", sparse_warns[0])
            self.assertIn("tier_collapse = 'repeat'", sparse_warns[0])

            # inspect_plan surfaces the sparse-stage warning in both warnings and formatted text
            plan_dedup = inspect_plan(cfg_dedup, world=1)
            self.assertTrue(
                any("1024px" in w and "1/6" in w for w in plan_dedup["warnings"]),
                f"expected sparse warning in {plan_dedup['warnings']}",
            )
            self.assertIn("1/6", plan_dedup["text"])

            # Physical num_repeats > 1 still counts unique sources accurately (1/6, not 3/18).
            cfg_rep_n = self._make_staged_config(root, tiers, tier_collapse="dedup")
            cfg_rep_n.dataset.num_repeats = 3
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_rep_n = MageFlowDataset(cfg_rep_n.dataset)
            with warnings.catch_warnings(record=True) as caught_rep_n:
                warnings.simplefilter("always")
                StagedBatchSampler(
                    ds_rep_n,
                    cfg_rep_n.train.batch_size,
                    cfg_rep_n.resolution_schedule,
                    cfg_rep_n.train.max_steps,
                )
            self.assertTrue(
                any("1024px" in str(w.message) and "1/6" in str(w.message) for w in caught_rep_n)
            )

            # Under tier_collapse="repeat", no sparse-stage warning fires.
            cfg_repeat = self._make_staged_config(root, tiers, tier_collapse="repeat")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_repeat = MageFlowDataset(cfg_repeat.dataset)
            with warnings.catch_warnings(record=True) as caught_repeat:
                warnings.simplefilter("always")
                StagedBatchSampler(
                    ds_repeat,
                    cfg_repeat.train.batch_size,
                    cfg_repeat.resolution_schedule,
                    cfg_repeat.train.max_steps,
                )
            self.assertFalse(any("1024px" in str(w.message) for w in caught_repeat))

        # Exact 20% boundary (1/5 = 20.0%) must NOT emit the < 20% sparse-stage warning.
        sizes_boundary = [(512, 512)] * 4 + [(1200, 1200)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes_boundary, tiers)
            cfg_b = self._make_staged_config(root, tiers, tier_collapse="dedup")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_b = MageFlowDataset(cfg_b.dataset)
            with warnings.catch_warnings(record=True) as caught_b:
                warnings.simplefilter("always")
                StagedBatchSampler(
                    ds_b,
                    cfg_b.train.batch_size,
                    cfg_b.resolution_schedule,
                    cfg_b.train.max_steps,
                )
            self.assertFalse(any("1024px" in str(w.message) for w in caught_b))

    def test_stage_plan_inspect_plan_respects_tier_collapse_dedup_vs_repeat(self):
        from trainer.tools.stage_plan import inspect_plan

        tiers = [512, 768, 1024]
        sizes = [(512, 512), (512, 512), (1200, 1200), (1200, 1200)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes, tiers)
            cfg_dedup = self._make_staged_config(root, tiers, tier_collapse="dedup", unit="epochs")
            cfg_repeat = self._make_staged_config(root, tiers, tier_collapse="repeat", unit="epochs")
            plan_dedup = inspect_plan(cfg_dedup, world=1)
            plan_repeat = inspect_plan(cfg_repeat, world=1)
            self.assertEqual([r["entries"] for r in plan_dedup["stages"]], [4, 2, 2])
            self.assertEqual([r["entries"] for r in plan_repeat["stages"]], [4, 4, 4])

    def test_collapse_warning_wording_accurate_for_dedup_and_repeat(self):
        tiers = [512, 1024]
        sizes = [(512, 512), (1200, 1200)]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_latents_fixture(root, sizes, tiers)
            with warnings.catch_warnings(record=True) as w_dedup:
                warnings.simplefilter("always")
                MageFlowDataset(
                    DatasetConfig(
                        path=str(root),
                        source="latents",
                        resolutions=tiers,
                        tier_collapse="dedup",
                        cache_validation="off",
                    )
                )
            msgs_dedup = [str(w.message) for w in w_dedup if "duplicate a lower tier" in str(w.message)]
            self.assertEqual(len(msgs_dedup), 1)
            self.assertIn(
                "tier_collapse='dedup', so they are skipped in that tier rather than repeating the same bucket.",
                msgs_dedup[0],
            )

            with warnings.catch_warnings(record=True) as w_repeat:
                warnings.simplefilter("always")
                MageFlowDataset(
                    DatasetConfig(
                        path=str(root),
                        source="latents",
                        resolutions=tiers,
                        tier_collapse="repeat",
                        cache_validation="off",
                    )
                )
            msgs_repeat = [str(w.message) for w in w_repeat if "duplicate a lower tier" in str(w.message)]
            self.assertEqual(len(msgs_repeat), 1)
            self.assertIn(
                "tier_collapse='repeat', so they stay in that tier at the same lower-res bucket.",
                msgs_repeat[0],
            )


if __name__ == "__main__":
    unittest.main()
