"""Tests for Anima Wan2.1 latent caching, provenance, bucketing, CLI, and musaigen compatibility."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from trainer.data.bucket import BucketManager
from trainer.data.cache import (
    ANIMA_CACHE_SUFFIX,
    ANIMA_CACHE_VERSION,
    CACHE_SUFFIX,
    LatentCacher,
    audit_cache,
    cache_path,
    cache_suffix_for,
    find_cached_latents,
    is_anima_cache_path,
    is_cached,
    latent_spec,
    load_cached_latent,
    parse_cache_filename,
    read_cache_metadata,
)
from trainer.data.cache_provenance import (
    atomic_save,
    file_sha256,
    resolve_cache_model_family,
    vae_identity,
    validate_cache,
    validate_dataset_caches,
)
from trainer.data.caption import CaptionConfig
from trainer.data.dataset import (
    IMAGE_EXTENSIONS,
    BucketBatchSampler,
    DatasetConfig,
    MageFlowDataset,
    collate,
)
from trainer.modeling.wan_vae_loader import WAN_LATENTS_MEAN, WAN_LATENTS_STD
from trainer.tools import cache_latents


class _FakePosterior:
    def __init__(self, mean: torch.Tensor):
        self._mean = mean

    def mode(self) -> torch.Tensor:
        return self._mean


class _FakeWanVAE(torch.nn.Module):
    """Minimal AutoencoderKLQwenImage-compatible stub routed through real encode_wan_vae."""

    def __init__(self, dtype: torch.dtype = torch.float32, offset: float = 0.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        self.offset = offset
        self.config = SimpleNamespace(
            latents_mean=list(WAN_LATENTS_MEAN),
            latents_std=list(WAN_LATENTS_STD),
        )

    def encode(self, x: torch.Tensor):
        # x: (B, 3, 1, H, W)
        assert x.ndim == 5 and x.shape[1] == 3 and x.shape[2] == 1
        b, _, t, h, w = x.shape
        # Deterministic 8x spatial average expanded to 16 channels so pixel changes propagate.
        pooled = torch.nn.functional.avg_pool2d(x.squeeze(2).float(), kernel_size=8, stride=8)
        base = pooled.mean(dim=1, keepdim=True)  # (B, 1, H/8, W/8)
        ch = torch.arange(16, device=x.device, dtype=torch.float32).view(1, 16, 1, 1) * 0.1
        mu = (base + ch + self.offset).unsqueeze(2).to(dtype=x.dtype)
        return SimpleNamespace(latent_dist=_FakePosterior(mu))


class _FakeMossVAE(torch.nn.Module):
    """Minimal packed FLUX.2 / MOSS VAE stub returning 128c/16x latents."""

    outputs_packed_flux2 = True

    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))

    def encode(self, x: torch.Tensor):
        b, _, h, w = x.shape
        return torch.full((b, 128, h // 16, w // 16), 0.25, dtype=x.dtype, device=x.device)


def _write_moss_cache(
    path: Path,
    bucket: tuple[int, int],
    *,
    original_size: tuple[int, int],
    source_sha256: str,
    provenance: dict,
    value: float = 0.5,
) -> None:
    w, h = bucket
    tensor = torch.full((128, 1, h // 16, w // 16), value, dtype=torch.float32)
    meta = {
        "version": "mageflow-1",
        "bucket": f"{w}x{h}",
        "original_size": f"{original_size[0]}x{original_size[1]}",
        "source_sha256": source_sha256,
        "cache_provenance": json.dumps(provenance, sort_keys=True),
    }
    atomic_save({"latents": tensor}, path, meta)


def _write_anima_cache(
    path: Path,
    bucket: tuple[int, int],
    *,
    original_size: tuple[int, int] | None = None,
    source_sha256: str | None = None,
    provenance: dict | None = None,
    dtype: torch.dtype = torch.float32,
    value: float = 0.25,
) -> None:
    w, h = bucket
    tensor = torch.full((16, 1, h // 8, w // 8), value, dtype=dtype)
    meta = {"version": ANIMA_CACHE_VERSION, "bucket": f"{w}x{h}"}
    if original_size is not None:
        meta["original_size"] = f"{original_size[0]}x{original_size[1]}"
    if source_sha256 is not None:
        meta["source_sha256"] = source_sha256
    if provenance is not None:
        meta["cache_provenance"] = json.dumps(provenance, sort_keys=True)
    atomic_save({"latents": tensor}, path, meta)


# ---------------------------------------------------------------------------
# 1. Suffixes, filename parsing, and non-collision
# ---------------------------------------------------------------------------


def test_anima_suffix_and_disjoint_filename_parsing(tmp_path):
    assert cache_suffix_for(None) == CACHE_SUFFIX == "_trainer.safetensors"
    assert cache_suffix_for("moss_image") == CACHE_SUFFIX
    assert cache_suffix_for("mage_flow") == CACHE_SUFFIX
    assert cache_suffix_for("flux3") == CACHE_SUFFIX
    assert cache_suffix_for("anima") == ANIMA_CACHE_SUFFIX == "_anima_trainer.safetensors"

    assert latent_spec(None) == (128, 16)
    assert latent_spec("moss_image") == (128, 16)
    assert latent_spec("anima") == (16, 8)

    with pytest.raises(ValueError, match="Unsupported model family"):
        cache_suffix_for("unknown_family")

    # Even stems containing `_anima` or bucket-like digits remain 100% disjoint!
    for stem in ("sample", "char_anima", "clip_1024x0576_anima"):
        img = tmp_path / f"{stem}.png"
        moss_p = cache_path(img, (1024, 576), model_family="moss_image")
        anima_p = cache_path(img, (1024, 576), model_family="anima")

        assert moss_p.name == f"{stem}_1024x0576_trainer.safetensors"
        assert anima_p.name == f"{stem}_1024x0576_anima_trainer.safetensors"
        assert moss_p != anima_p
        assert not is_anima_cache_path(moss_p)
        assert is_anima_cache_path(anima_p)

        # Strict family parsing never crosses over.
        assert parse_cache_filename(moss_p, model_family="moss_image") == (stem, (1024, 576))
        assert parse_cache_filename(moss_p, model_family="anima") is None
        assert parse_cache_filename(anima_p, model_family="anima") == (stem, (1024, 576))
        assert parse_cache_filename(anima_p, model_family="moss_image") is None

        # Auto parsing handles both cleanly (used by caption_variations.py).
        assert parse_cache_filename(moss_p) == (stem, (1024, 576))
        assert parse_cache_filename(anima_p) == (stem, (1024, 576))

        moss_p.write_bytes(b"m")
        anima_p.write_bytes(b"a")
        assert is_cached(img, (1024, 576), model_family="moss_image")
        assert is_cached(img, (1024, 576), model_family="anima")

    found_default = find_cached_latents(tmp_path)
    found_moss = find_cached_latents(tmp_path, model_family="moss_image")
    found_anima = find_cached_latents(tmp_path, model_family="anima")

    assert found_default == found_moss
    assert set(found_moss.keys()) == {"sample", "char_anima", "clip_1024x0576_anima"}
    assert set(found_anima.keys()) == {"sample", "char_anima", "clip_1024x0576_anima"}
    assert all(not p.name.endswith(ANIMA_CACHE_SUFFIX) for v in found_moss.values() for p, _ in v)
    assert all(p.name.endswith(ANIMA_CACHE_SUFFIX) for v in found_anima.values() for p, _ in v)


# ---------------------------------------------------------------------------
# 2. Provenance identity & auto-detection
# ---------------------------------------------------------------------------


def test_anima_provenance_identity_and_auto_detection(tmp_path):
    qwen_vae = tmp_path / "qwen_image_vae.safetensors"
    qwen_vae.write_bytes(b"wan21-vae-bytes-v1")

    # Auto-detect via --vae-path even when model_path is default "mage-flow"
    assert resolve_cache_model_family("mage-flow", qwen_vae, "auto") == "anima"
    assert resolve_cache_model_family("", tmp_path / "wan2.1_vae.safetensors", "auto") == "anima"
    assert resolve_cache_model_family(tmp_path / "anima-base-v1.0.safetensors", None, "auto") == "anima"

    # Auto-detect via safetensors header keys even when filenames are generic!
    renamed_vae = tmp_path / "custom_v.safetensors"
    save_file(
        {
            "encoder.conv1.weight": torch.zeros(1),
            "encoder.head.0.gamma": torch.zeros(1),
        },
        renamed_vae,
    )
    assert resolve_cache_model_family("mage-flow", renamed_vae, "auto") == "anima"

    renamed_dit = tmp_path / "custom_m.safetensors"
    save_file({"net.llm_adapter.blocks.0.cross_attn.q_proj.weight": torch.zeros(1)}, renamed_dit)
    assert resolve_cache_model_family(renamed_dit, None, "auto") == "anima"

    # Auto-detect via diffusers Anima directory
    diffusers_dir = tmp_path / "diff_anima"
    (diffusers_dir / "vae").mkdir(parents=True)
    (diffusers_dir / "model_index.json").write_text(json.dumps({"_class_name": "AnimaPipeline"}))
    (diffusers_dir / "vae" / "config.json").write_text(
        json.dumps({"_class_name": "AutoencoderKLQwenImage", "z_dim": 16})
    )
    (diffusers_dir / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"diff-wan")
    assert resolve_cache_model_family(diffusers_dir, None, "auto") == "anima"
    assert resolve_cache_model_family("", diffusers_dir / "vae", "auto") == "anima"

    # Zero false positives on generic directory names containing "anima" or MOSS checkpoints!
    plain_dir = tmp_path / "anima_named_empty_dir"
    plain_dir.mkdir()
    assert resolve_cache_model_family(plain_dir, None, "auto") == "mage_flow"
    moss_vae = tmp_path / "moss-vae.safetensors"
    save_file({"bn.running_mean": torch.zeros(128), "encoder.conv_in.weight": torch.zeros(1)}, moss_vae)
    assert resolve_cache_model_family("", moss_vae, "auto") == "mage_flow"

    # Exact provenance identity for Anima
    ident = vae_identity("mage-flow", qwen_vae, "auto")
    assert ident["schema"] == 1
    assert ident["layout"] == "16x1xh8xw8"
    assert ident["posterior"] == "mean"
    assert ident["normalization"] == "wan21-zdim16"
    assert ident["preprocessing"] == "rgb-lanczos-center-v1"
    assert ident["encode_dtype"] == "float32"
    assert ident["storage_dtype"] == "float32"
    assert ident["vae_sha256"] == file_sha256(qwen_vae)

    # Moving the VAE file preserves content identity
    moved_vae = tmp_path / "relocated_qwen_image_vae.safetensors"
    moved_vae.write_bytes(qwen_vae.read_bytes())
    assert vae_identity("", moved_vae, "anima") == ident

    # Diffusers Anima directory hashes both weights + config.json
    diff_ident = vae_identity(diffusers_dir, None, "auto")
    assert diff_ident["layout"] == "16x1xh8xw8"
    assert diff_ident["normalization"] == "wan21-zdim16"
    assert "vae_sha256" in diff_ident

    # Single-file DiT without VAE omits vae_sha256 cleanly
    no_vae_ident = vae_identity(tmp_path / "anima-base-v1.0.safetensors", None, "auto")
    assert no_vae_ident["layout"] == "16x1xh8xw8"
    assert "vae_sha256" not in no_vae_ident

    # Combining flux2_vae=True with Anima is rejected
    with pytest.raises(ValueError, match="FLUX.2"):
        vae_identity("", qwen_vae, "anima", flux2_vae=True)

    # Cross-family mismatch guards
    moss_ident = vae_identity("", moss_vae, "moss_image")
    anima_file = tmp_path / "x_0256x0256_anima_trainer.safetensors"
    _write_anima_cache(anima_file, (256, 256), provenance=ident)
    validate_cache(anima_file, ident, "strict")
    with pytest.raises(ValueError, match="layout mismatch|normalization mismatch"):
        validate_cache(anima_file, moss_ident, "warn")

    moss_file = tmp_path / "x_0256x0256_trainer.safetensors"
    _write_moss_cache(moss_file, (256, 256), original_size=(256, 256), source_sha256="abc", provenance=moss_ident)
    with pytest.raises(ValueError, match="layout mismatch|normalization mismatch"):
        validate_cache(moss_file, ident, "warn")

    # BF16 encode_dtype and BF16 storage_dtype rejected for Anima
    bf16_enc = tmp_path / "bf16enc_0256x0256_anima_trainer.safetensors"
    _write_anima_cache(bf16_enc, (256, 256), provenance=dict(ident, encode_dtype="bfloat16"))
    with pytest.raises(ValueError, match="encode_dtype mismatch"):
        validate_cache(bf16_enc, ident, "warn")

    bf16_store = tmp_path / "bf16store_0256x0256_anima_trainer.safetensors"
    _write_anima_cache(bf16_store, (256, 256), provenance=ident, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="storage_dtype mismatch"):
        validate_cache(bf16_store, ident, "warn")
    with pytest.raises(ValueError, match="float32"):
        load_cached_latent(bf16_store, model_family="anima")


# ---------------------------------------------------------------------------
# 3. LatentCacher (real encode_wan_vae), strict shape guards, MOSS coexistence
# ---------------------------------------------------------------------------


def test_anima_cacher_encode_wan_vae_and_moss_coexistence(tmp_path):
    dataset_dir = tmp_path / "musaigen_like"
    dataset_dir.mkdir()
    img_a = dataset_dir / "scene_a.png"
    img_b = dataset_dir / "scene_b.png"
    Image.new("RGB", (1920, 1080), (60, 110, 180)).save(img_a)
    Image.new("RGB", (1920, 1080), (200, 90, 40)).save(img_b)
    (dataset_dir / "scene_a.txt").write_text("1girl, blue sky, smile, musaigen", encoding="utf-8")
    (dataset_dir / "scene_a_nl.txt").write_text(
        "A girl smiles under a blue sky. Soft warm lighting fills the room.", encoding="utf-8"
    )
    (dataset_dir / "scene_b.txt").write_text("2girls, classroom, sitting, musaigen", encoding="utf-8")
    (dataset_dir / "scene_b_nl.txt").write_text(
        "Two girls sit in a sunlit classroom. Wooden desks line the floor.", encoding="utf-8"
    )

    moss_vae_file = tmp_path / "moss-vae.safetensors"
    moss_vae_file.write_bytes(b"moss-vae-weights")
    anima_vae_file = tmp_path / "qwen_image_vae.safetensors"
    anima_vae_file.write_bytes(b"qwen-image-vae-weights")

    moss_prov = vae_identity("", moss_vae_file, "moss_image")
    anima_prov = vae_identity("", anima_vae_file, "anima")

    bm1024 = DatasetConfig(path=str(dataset_dir), resolution=1024).build_bucket_manager(1024)
    bm640 = DatasetConfig(path=str(dataset_dir), resolution=640).build_bucket_manager(640)
    b640 = bm640.select_bucket(1920, 1080)[0]
    b1024 = bm1024.select_bucket(1920, 1080)[0]
    assert b1024 == (1344, 768)
    assert b640[0] % 16 == 0 and b640[1] % 16 == 0
    assert b1024[0] % 16 == 0 and b1024[1] % 16 == 0

    # First: create existing MOSS caches at two tiers (like real musaigen!)
    moss_cacher = LatentCacher(
        _FakeMossVAE(), device="cpu", dtype=torch.float32, flux2_vae=True,
        provenance=moss_prov, cache_validation="strict", model_family="moss_image",
    )
    moss_cacher.cache_batch([img_a, img_b], bm640)
    moss_cacher.cache_batch([img_a, img_b], bm1024)

    moss_files = sorted(p for p in dataset_dir.glob(f"*{CACHE_SUFFIX}") if not is_anima_cache_path(p))
    assert len(moss_files) == 4
    moss_snapshots = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in moss_files}

    # Next: cache Anima into the EXACT SAME directory
    anima_vae = _FakeWanVAE(dtype=torch.float32)
    anima_cacher = LatentCacher(
        anima_vae, device="cpu", dtype=torch.float32,
        provenance=anima_prov, cache_validation="strict", model_family="anima",
    )
    written = anima_cacher.cache_batch([img_a, img_b], bm1024)
    assert len(written) == 2

    # CRITICAL: every existing MOSS cache is byte-for-byte & mtime untouched!
    for p in moss_files:
        assert p.read_bytes() == moss_snapshots[p.name][0]
        assert p.stat().st_mtime_ns == moss_snapshots[p.name][1]

    # Verify Anima cache filenames, shape, dtype, normalization, and provenance metadata
    for out_path, meta in written:
        assert out_path.name.endswith("_1344x0768_anima_trainer.safetensors")
        assert meta["bucket"] == (1344, 768)
        lat = load_cached_latent(out_path, model_family="anima")
        assert lat.shape == (16, 1, 768 // 8, 1344 // 8)  # (16, 1, 96, 168)
        assert lat.dtype == torch.float32
        assert bool(torch.isfinite(lat).all())
        # Auto-detection from suffix also works without passing model_family
        assert torch.equal(load_cached_latent(out_path), lat)

        # Verify exact Wan2.1 per-channel (mu - mean) / std normalization happened!
        raw_img_path = dataset_dir / f"{parse_cache_filename(out_path, model_family='anima')[0]}.png"
        from trainer.data.cache import image_to_tensor, load_and_crop
        cropped, _ = load_and_crop(raw_img_path, bm1024)
        px = image_to_tensor(cropped)
        raw_mu = anima_vae.encode(px).latent_dist.mode().float().squeeze(0)
        mean = torch.tensor(WAN_LATENTS_MEAN, dtype=torch.float32).view(16, 1, 1, 1)
        std = torch.tensor(WAN_LATENTS_STD, dtype=torch.float32).view(16, 1, 1, 1)
        torch.testing.assert_close(lat, (raw_mu - mean) / std, rtol=1e-6, atol=1e-6)

        hdr = read_cache_metadata(out_path)
        assert hdr["version"] == ANIMA_CACHE_VERSION
        assert hdr["bucket"] == "1344x768"
        assert hdr["original_size"] == "1920x1080"
        assert hdr["source_sha256"] == file_sha256(raw_img_path)
        prov = json.loads(hdr["cache_provenance"])
        assert prov == anima_prov

    # Re-running Anima cache without overwrite reuses cleanly (0 rewritten, 0 warnings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert anima_cacher.cache_batch([img_a, img_b], bm1024, overwrite=False) == []
    assert caught == []

    # Both MOSS and Anima datasets coexist in the SAME directory and pass strict validation!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds_moss = MageFlowDataset(
            DatasetConfig(path=str(dataset_dir), resolutions=[640, 1024], source="images"),
            model_family="moss_image",
        )
        ds_anima = MageFlowDataset(
            DatasetConfig(
                path=str(dataset_dir),
                resolution=1024,
                source="images",
                caption=CaptionConfig(caption_mode="mixed", shuffle_tags=True, nl_shuffle_sentences=True),
            ),
            model_family="anima",
        )
        validate_dataset_caches(
            ds_moss,
            SimpleNamespace(model_path="", vae_path=str(moss_vae_file), model_family="moss_image", flux2_vae=False),
            policy="strict",
        )
        validate_dataset_caches(
            ds_anima,
            SimpleNamespace(model_path="", vae_path=str(anima_vae_file), model_family="anima", flux2_vae=False),
            policy="strict",
        )
    assert caught == []
    assert len(ds_moss) == 4
    assert len(ds_anima) == 2
    assert ds_moss[0]["latents"].shape == (128, 1, b640[1] // 16, b640[0] // 16)
    assert ds_anima[0]["latents"].shape == (16, 1, 96, 168)
    assert all(e.latent_path.name.endswith(ANIMA_CACHE_SUFFIX) for e in ds_anima.entries)
    assert all(not e.latent_path.name.endswith(ANIMA_CACHE_SUFFIX) for e in ds_moss.entries)

    # Batching + collate works cleanly for Anima
    sampler = BucketBatchSampler(ds_anima, batch_size=2, shuffle=False, seed=0)
    batch = collate([ds_anima[item] for item in next(iter(sampler))])
    assert batch["latents"].shape == (2, 16, 1, 96, 168)
    assert batch["bucket"] == (1344, 768)

    # Delete source images -> BOTH latents-only datasets work cleanly with ZERO stale warnings!
    img_a.unlink()
    img_b.unlink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds_anima_lat = MageFlowDataset(
            DatasetConfig(path=str(dataset_dir), resolution=1024, source="latents"),
            model_family="anima",
        )
        ds_moss_lat = MageFlowDataset(
            DatasetConfig(path=str(dataset_dir), resolutions=[640, 1024], source="latents"),
            model_family="moss_image",
        )
    assert caught == []
    assert len(ds_anima_lat) == 2
    assert len(ds_moss_lat) == 4
    assert ds_anima_lat[0]["latents"].shape == (16, 1, 96, 168)
    assert ds_moss_lat[0]["latents"].shape == (128, 1, b640[1] // 16, b640[0] // 16)


def test_load_cached_latent_and_cacher_strict_shape_and_alignment_guards(tmp_path):
    # Odd latent dims (520x520 -> 65x65) violate Anima DiT patch_spatial=2 (16px pixel alignment)
    odd_file = tmp_path / "odd_0520x0520_anima_trainer.safetensors"
    save_file({"latents": torch.zeros(16, 1, 65, 65, dtype=torch.float32)}, odd_file)
    with pytest.raises(ValueError, match="must be even"):
        load_cached_latent(odd_file, model_family="anima")

    # Wrong channel count (128ch inside _anima_trainer.safetensors or 16ch inside _trainer.safetensors)
    wrong_ch_anima = tmp_path / "bad_0256x0256_anima_trainer.safetensors"
    save_file({"latents": torch.zeros(128, 1, 16, 16, dtype=torch.float32)}, wrong_ch_anima)
    with pytest.raises(ValueError, match="Anima Wan2.1 VAE"):
        load_cached_latent(wrong_ch_anima)

    wrong_ch_moss = tmp_path / "bad_0256x0256_trainer.safetensors"
    save_file({"latents": torch.zeros(16, 1, 32, 32, dtype=torch.float32)}, wrong_ch_moss)
    with pytest.raises(ValueError, match="Mage-VAE"):
        load_cached_latent(wrong_ch_moss)

    # NaN rejected
    nan_anima = tmp_path / "nan_0256x0256_anima_trainer.safetensors"
    t = torch.zeros(16, 1, 32, 32, dtype=torch.float32)
    t[0, 0, 0, 0] = float("nan")
    save_file({"latents": t}, nan_anima)
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_cached_latent(nan_anima, model_family="anima")

    # LatentCacher rejects non-16px-aligned pixel tensors and flux2_vae+anima combo
    with pytest.raises(ValueError, match="flux2_vae"):
        LatentCacher(_FakeWanVAE(), device="cpu", flux2_vae=True, model_family="anima")

    cacher = LatentCacher(_FakeWanVAE(), device="cpu", dtype=torch.float32, model_family="anima")
    with pytest.raises(ValueError, match="16px-aligned"):
        cacher.encode_tensor(torch.zeros(1, 3, 1, 24, 24))


def test_anima_painted_masks_match_8x_latent_grid(tmp_path):
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()

    img = img_dir / "item.png"
    Image.new("RGB", (512, 512), (80, 90, 100)).save(img)
    (img_dir / "item.txt").write_text("1girl, solo", encoding="utf-8")
    Image.new("L", (512, 512), 255).save(mask_dir / "item.png")

    vae_file = tmp_path / "qwen_image_vae.safetensors"
    vae_file.write_bytes(b"wan")
    prov = vae_identity("", vae_file, "anima")
    _write_anima_cache(
        cache_path(img, (512, 512), model_family="anima"),
        (512, 512),
        original_size=(512, 512),
        source_sha256=file_sha256(img),
        provenance=prov,
    )

    ds = MageFlowDataset(
        DatasetConfig(path=str(img_dir), resolution=512, mask_path=str(mask_dir), source="images"),
        model_family="anima",
    )
    sample = ds[0]
    assert sample["latents"].shape == (16, 1, 64, 64)
    assert sample["mask"].shape == (1, 64, 64)


# ---------------------------------------------------------------------------
# 4. CLI cache_latents.py cache & audit for Anima (explicit + auto-detected)
# ---------------------------------------------------------------------------


def test_cli_cache_and_audit_anima_explicit_and_autodetect(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    img = root / "hero.png"
    Image.new("RGB", (1024, 1024), (50, 100, 150)).save(img)
    (root / "hero.txt").write_text("1girl, hero, standing", encoding="utf-8")

    # Pre-existing MOSS cache in the same folder
    moss_vae_file = tmp_path / "moss-vae.safetensors"
    moss_vae_file.write_bytes(b"moss-vae")
    moss_prov = vae_identity("", moss_vae_file, "moss_image")
    moss_cache = cache_path(img, (1024, 1024), model_family="moss_image")
    _write_moss_cache(
        moss_cache, (1024, 1024), original_size=(1024, 1024),
        source_sha256=file_sha256(img), provenance=moss_prov,
    )
    moss_bytes = moss_cache.read_bytes()

    qwen_vae_file = tmp_path / "qwen_image_vae.safetensors"
    qwen_vae_file.write_bytes(b"qwen-vae-v1")

    # 1. Dry-run auto-detected via --model-path anima-base-v1.0.safetensors (exact ~1 MB for 1024x1024!)
    buf = io.StringIO()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cache_latents", "cache", str(root),
            "--model-path", str(tmp_path / "anima-base-v1.0.safetensors"),
            "--resolution", "1024",
            "--dry-run",
        ],
    )
    with contextlib.redirect_stdout(buf):
        assert cache_latents.main() == 0
    out = buf.getvalue()
    assert ANIMA_CACHE_SUFFIX in out
    assert "~      1 MB" in out  # 16 * 4 * 128 * 128 = 1.049 MB

    # 2. Audit BEFORE Anima caching: MOSS audit passes (0), Anima audit fails (1, uncached) with 0 corrupt
    buf_moss = io.StringIO()
    monkeypatch.setattr(sys, "argv", ["cache_latents", "audit", str(root)])
    with contextlib.redirect_stdout(buf_moss):
        assert cache_latents.main() == 0
    assert "SAFE to delete" in buf_moss.getvalue()

    buf_anima_pre = io.StringIO()
    monkeypatch.setattr(
        sys, "argv", ["cache_latents", "audit", str(root), "--model-family", "anima"]
    )
    with contextlib.redirect_stdout(buf_anima_pre):
        assert cache_latents.main() == 1
    assert "images with no cache         1" in buf_anima_pre.getvalue()
    assert "corrupt/unreadable caches    0" in buf_anima_pre.getvalue()

    # 3. Full CPU cache run auto-detected purely from --vae-path qwen_image_vae.safetensors!
    monkeypatch.setattr(
        "trainer.modeling.wan_vae_loader.load_wan_vae",
        lambda source, dtype=torch.float32: _FakeWanVAE(dtype=dtype),
    )
    buf_cache = io.StringIO()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cache_latents", "cache", str(root),
            "--vae-path", str(qwen_vae_file),
            "--resolution", "1024",
            "--device", "cpu",
        ],
    )
    with contextlib.redirect_stdout(buf_cache):
        assert cache_latents.main() == 0
    assert "cached 1, skipped 0" in buf_cache.getvalue()

    anima_cache = cache_path(img, (1024, 1024), model_family="anima")
    assert anima_cache.is_file()
    assert moss_cache.read_bytes() == moss_bytes  # MOSS cache untouched!
    assert load_cached_latent(anima_cache, model_family="anima").shape == (16, 1, 128, 128)

    # 4. Second run skips cleanly (cached 0, skipped 1)
    buf_skip = io.StringIO()
    with contextlib.redirect_stdout(buf_skip):
        assert cache_latents.main() == 0
    assert "cached 0, skipped 1" in buf_skip.getvalue()

    # 5. Audit AFTER Anima caching: BOTH auto-detected via --vae-path and explicit --model-family pass!
    for audit_args in (
        ["cache_latents", "audit", str(root), "--model-family", "anima"],
        ["cache_latents", "audit", str(root), "--vae-path", str(qwen_vae_file)],
        ["cache_latents", "audit", str(root), "--model-path", str(tmp_path / "anima-base-v1.0.safetensors")],
        ["cache_latents", "audit", str(root)],  # MOSS audit still 100% green!
    ):
        buf_a = io.StringIO()
        monkeypatch.setattr(sys, "argv", audit_args)
        with contextlib.redirect_stdout(buf_a):
            assert cache_latents.main() == 0, f"audit failed for {audit_args}: {buf_a.getvalue()}"
        assert "SAFE to delete" in buf_a.getvalue()

    # 6. Audit with a DIFFERENT qwen_image_vae.safetensors catches vae_sha256 mismatch!
    other_vae = tmp_path / "other_qwen_image_vae.safetensors"
    other_vae.write_bytes(b"qwen-vae-v2-different")
    buf_mismatch = io.StringIO()
    monkeypatch.setattr(
        sys, "argv", ["cache_latents", "audit", str(root), "--vae-path", str(other_vae)]
    )
    with contextlib.redirect_stdout(buf_mismatch):
        assert cache_latents.main() == 1
    assert "corrupt/unreadable caches    1" in buf_mismatch.getvalue()

    # 7. Real cache without --vae-path on single-file Anima checkpoint fails loudly
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cache_latents", "cache", str(root),
            "--model-path", str(tmp_path / "anima-base-v1.0.safetensors"),
            "--resolution", "1024",
            "--device", "cpu",
        ],
    )
    with pytest.raises(ValueError, match="--vae-path"):
        cache_latents.main()


def test_cli_latents_only_folder_respects_family_isolation(tmp_path, monkeypatch):
    root = tmp_path / "latents_only"
    root.mkdir()
    (root / "only_moss_0256x0256_trainer.safetensors").write_bytes(b"moss")

    # MOSS cache command recognizes latents-only MOSS dir -> returns 0
    monkeypatch.setattr(
        sys, "argv", ["cache_latents", "cache", str(root), "--model-family", "moss_image"]
    )
    assert cache_latents.main() == 0

    # Anima cache command MUST NOT mistake MOSS caches for Anima caches -> returns 1 (no images / no anima caches)
    monkeypatch.setattr(
        sys, "argv", ["cache_latents", "cache", str(root), "--model-family", "anima"]
    )
    assert cache_latents.main() == 1


# ---------------------------------------------------------------------------
# 5. Real musaigen dataset & real Forge model path verification (read-only!)
# ---------------------------------------------------------------------------


MUSAIGEN_DIR = Path(os.environ["ANIMA_TEST_DATASET_DIR"]) if os.environ.get("ANIMA_TEST_DATASET_DIR") else None
REAL_ANIMA_CKPT = Path(os.environ["ANIMA_CKPT_PATH"]) if os.environ.get("ANIMA_CKPT_PATH") else None
REAL_QWEN_VAE = Path(os.environ["ANIMA_VAE_PATH"]) if os.environ.get("ANIMA_VAE_PATH") else None


@pytest.mark.skipif(not (MUSAIGEN_DIR and MUSAIGEN_DIR.is_dir()), reason="ANIMA_TEST_DATASET_DIR not set")
def test_musaigen_captions_mixed_augmentations_and_moss_non_collision():
    # 1. Existing 452 MOSS caches are untouched and invisible to Anima audit
    moss_audit = audit_cache(MUSAIGEN_DIR, IMAGE_EXTENSIONS)
    assert len(moss_audit.trainable) == 113
    assert moss_audit.safe_to_delete_images

    anima_audit = audit_cache(MUSAIGEN_DIR, IMAGE_EXTENSIONS, model_family="anima")
    assert anima_audit.corrupt_caches == []
    assert anima_audit.mismatched_sources == []
    assert anima_audit.conflicting_generations == []
    # Any Anima caches that may or may not exist are strictly separate from MOSS
    assert len(anima_audit.trainable) + len(anima_audit.uncached_images) == 113

    # 2. Verify tags (.txt), nl (_nl.txt), and mixed (tags/nl/tags_nl/nl_tags) + augmentations
    ds_tags = MageFlowDataset(
        DatasetConfig(
            path=str(MUSAIGEN_DIR),
            resolution=1024,
            source="encode",
            caption=CaptionConfig(caption_mode="tags"),
        ),
        caption_seed=42,
        model_family="anima",
    )
    assert len(ds_tags) == 113
    assert all(e.bucket == (1344, 768) for e in ds_tags.entries)  # 16px aligned (8*2)
    assert all(e.tags and e.nl for e in ds_tags.entries)
    assert all(e.latent_path.name.endswith("_1344x0768_anima_trainer.safetensors") for e in ds_tags.entries)

    ds_nl = MageFlowDataset(
        DatasetConfig(
            path=str(MUSAIGEN_DIR),
            resolution=1024,
            source="encode",
            caption=CaptionConfig(
                caption_mode="nl",
                nl_shuffle_sentences=True,
                nl_keep_first_sentence=True,
            ),
        ),
        caption_seed=42,
        model_family="anima",
    )
    sample_nl_ep0 = ds_nl[(0, 0, None, None)]["caption"]
    first_sentence = ds_nl.entries[0].nl.split(". ")[0]
    assert sample_nl_ep0.startswith(first_sentence)

    ds_mixed = MageFlowDataset(
        DatasetConfig(
            path=str(MUSAIGEN_DIR),
            resolution=1024,
            source="encode",
            caption=CaptionConfig(
                caption_mode="mixed",
                mixed_weights={"tags": 25, "nl": 25, "tags_nl": 25, "nl_tags": 25},
                shuffle_tags=True,
                shuffle_keep_first_n=2,
                tag_dropout_percent=0.25,
                min_tags_kept=3,
                protected_tags={"musaigen no phantom world"},
                caption_dropout_percent=0.15,
                nl_shuffle_sentences=True,
                nl_keep_first_sentence=True,
            ),
        ),
        caption_seed=123,
        model_family="anima",
    )
    # Sample across epochs to confirm on-the-fly diversity, CFG empty dropout, and determinism
    e0 = ds_mixed.entries[0]
    lead_tags = [t.strip() for t in e0.tags.split(",")][:2]
    captions_over_epochs = [ds_mixed[(0, ep, None, None)]["caption"] for ep in range(40)]
    # Deterministic replay
    assert ds_mixed[(0, 7, None, None)]["caption"] == captions_over_epochs[7]
    # Variety across epochs (not frozen)
    non_empty = [c for c in captions_over_epochs if c]
    assert len(set(non_empty)) >= 15
    # CFG dropout fires at least once in 40 draws at 15%
    assert "" in captions_over_epochs
    # When tags-only or tags_nl fires, protected tag & leading 2 tags are preserved
    has_tags_only = any(c.startswith(f"{lead_tags[0]}, {lead_tags[1]}") and ". " not in c for c in non_empty)
    has_nl_only = any(c.startswith(e0.nl.split(". ")[0]) and "musaigen no phantom world" not in c for c in non_empty)
    has_tags_nl = any(c.startswith(f"{lead_tags[0]}, {lead_tags[1]}") and ". " in c for c in non_empty)
    has_nl_tags = any(c.startswith(e0.nl.split(". ")[0]) and "musaigen no phantom world" in c for c in non_empty)
    assert has_tags_only and has_nl_only and has_tags_nl and has_nl_tags


@pytest.mark.skipif(
    not (REAL_ANIMA_CKPT and REAL_ANIMA_CKPT.is_file() and REAL_QWEN_VAE and REAL_QWEN_VAE.is_file()),
    reason="ANIMA_CKPT_PATH / ANIMA_VAE_PATH not set",
)
def test_real_anima_and_qwen_vae_autodetection_and_identity():
    assert resolve_cache_model_family(REAL_ANIMA_CKPT, None, "auto") == "anima"
    assert resolve_cache_model_family("mage-flow", REAL_QWEN_VAE, "auto") == "anima"
    ident = vae_identity(REAL_ANIMA_CKPT, REAL_QWEN_VAE, "auto")
    assert ident["layout"] == "16x1xh8xw8"
    assert ident["normalization"] == "wan21-zdim16"
    assert ident["encode_dtype"] == "float32"
    assert ident["storage_dtype"] == "float32"
    assert len(ident["vae_sha256"]) == 64
