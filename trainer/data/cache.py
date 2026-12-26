"""Latent caches: Mage/FLUX.2 (128ch, 16x) and Anima Wan2.1 (16ch, 8x)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from .bucket import BucketManager
from .caption import has_caption_file
from .masks import center_crop_box, is_keymask

Image.MAX_IMAGE_PIXELS = None  # dataset images legitimately exceed the decompression-bomb guard

CACHE_SUFFIX = "_trainer.safetensors"
ANIMA_CACHE_SUFFIX = "_anima_trainer.safetensors"
CACHE_VERSION = "mageflow-1"
ANIMA_CACHE_VERSION = "anima-1"

_VALID_MODEL_FAMILIES = (None, "auto", "mage_flow", "flux3", "moss_image", "anima")

# `<stem>_WWWWxHHHH_trainer.safetensors` (Mage/FLUX.2/MOSS) and
# `<stem>_WWWWxHHHH_anima_trainer.safetensors` (Anima Wan2.1) -- the bucket is recoverable from
# the name alone, which is what lets a dataset run from latents after its source images have been
# deleted. The two patterns are disjoint (`\d{4,}_trainer` vs `_anima_trainer`), so MOSS and Anima
# caches coexist cleanly in the exact same dataset directory.
_CACHE_RE = re.compile(rf"^(?P<stem>.+)_(?P<w>\d{{4,}})x(?P<h>\d{{4,}}){re.escape(CACHE_SUFFIX)}$")
_ANIMA_CACHE_RE = re.compile(
    rf"^(?P<stem>.+)_(?P<w>\d{{4,}})x(?P<h>\d{{4,}}){re.escape(ANIMA_CACHE_SUFFIX)}$"
)


def _validate_model_family(model_family: str | None) -> None:
    if model_family not in _VALID_MODEL_FAMILIES:
        raise ValueError(f"Unsupported model family: {model_family!r}")


def cache_suffix_for(model_family: str | None = None) -> str:
    """Return the non-colliding latent cache filename suffix for `model_family`."""
    _validate_model_family(model_family)
    return ANIMA_CACHE_SUFFIX if model_family == "anima" else CACHE_SUFFIX


def is_anima_cache_path(path: str | Path) -> bool:
    return Path(path).name.endswith(ANIMA_CACHE_SUFFIX)


def latent_spec(model_family: str | None = None) -> tuple[int, int]:
    """Return `(channels, spatial_downsample)` for `model_family`."""
    _validate_model_family(model_family)
    return (16, 8) if model_family == "anima" else (128, 16)


@dataclass
class CachedLatent:
    latents: torch.Tensor          # (128, 1, H/16, W/16) or (16, 1, H/8, W/8) for Anima
    bucket: tuple[int, int]
    original_size: tuple[int, int]
    crop_ltrb: tuple[int, int, int, int]


def cache_path(
    image_path: str | Path,
    bucket: tuple[int, int],
    model_family: str | None = None,
) -> Path:
    p = Path(image_path)
    suffix = cache_suffix_for(model_family)
    return p.with_name(f"{p.stem}_{bucket[0]:04d}x{bucket[1]:04d}{suffix}")


def check_duplicate_image_stems(paths: Iterable[str | Path], root: Path | None = None) -> None:
    """Reject two source images sharing one filename stem in the same directory."""
    seen: dict[tuple[Path, str], Path] = {}
    for raw in paths:
        p = Path(raw)
        parent = p.parent.resolve()
        key = (parent, p.stem)
        prev = seen.get(key)
        if prev is not None and prev.resolve() != p.resolve():
            location = root if root is not None else p.parent
            raise ValueError(
                f"{location}: two images share the stem {p.stem!r} ({prev.name}, {p.name}); keep one"
            )
        seen[key] = p


def _exif_orientation(im: Image.Image) -> int:
    try:
        return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def read_image_size(image_path: str | Path) -> tuple[int, int]:
    """Return the EXIF-oriented `(width, height)` without decoding pixel data."""
    with Image.open(image_path) as im:
        w, h = im.size
        return (h, w) if _exif_orientation(im) in (5, 6, 7, 8) else (w, h)


def open_rgb_image(image_path: str | Path) -> Image.Image:
    """Decode an image to 8-bit RGB, handling EXIF orientation, 16-bit grayscale, and alpha.

    Opaque 8-bit RGB images without EXIF rotation bypass extra conversions so pixels remain
    bit-identical to existing caches.
    """
    with Image.open(image_path) as im:
        if _exif_orientation(im) != 1:
            im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
            arr = np.asarray(im, dtype=np.float32) / 65535.0
            u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")
        has_alpha = (
            im.mode in ("RGBA", "LA", "PA", "RGBa", "La")
            or bool(getattr(im, "has_transparency_data", False))
            or "transparency" in im.info
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        if im.mode == "RGB":
            return im.copy()
        return im.convert("RGB")


def load_and_crop(image_path: str | Path, bucket_mgr: BucketManager) -> tuple[Image.Image, dict]:
    """Resize to the bucket's aspect then centre-crop. Never pads."""
    img = open_rgb_image(image_path)
    w, h = img.size
    bucket, resized, ar_error = bucket_mgr.select_bucket(w, h)

    if bucket[0] <= 0 or bucket[1] <= 0:
        raise ValueError(f"{image_path}: degenerate bucket {bucket} for source {w}x{h}")

    # The box is shared with `masks.load_mask`, which must crop a painted mask exactly like this.
    box = center_crop_box(resized, bucket)
    img = img.resize(resized, Image.LANCZOS).crop(box)

    return img, {
        "bucket": bucket,
        "original_size": (w, h),
        "crop_ltrb": box,
        "ar_error": ar_error,
    }


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL -> (1, 3, 1, H, W) in [-1, 1], the dataset image layout."""
    # np.array (not asarray): PIL exposes a read-only buffer, and torch.from_numpy on a
    # non-writable array warns and yields a tensor with undefined write semantics.
    x = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1)
    x = x.float().div_(127.5).sub_(1.0)
    return x.unsqueeze(0).unsqueeze(2)


def supports_cuda_bf16(device: torch.device | str) -> bool:
    """Return True iff ``device`` is a CUDA GPU with native BF16 support (SM >= 8.0)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        if not torch.cuda.is_bf16_supported():
            return False
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        major, _minor = torch.cuda.get_device_capability(idx)
        return major >= 8
    except Exception:
        return False


class LatentCacher:
    """Encode VAE posterior means for Mage-VAE, FLUX.2, or Anima Wan2.1/Qwen-Image."""

    def __init__(
        self,
        vae,
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
        flux2_vae: bool = False,
        provenance: dict | None = None,
        cache_validation: str = "warn",
        model_family: str | None = None,
        anima_vae: bool = False,
    ):
        _validate_model_family(model_family)
        is_anima = bool(
            anima_vae
            or model_family == "anima"
            or (
                provenance is not None
                and (
                    provenance.get("normalization") == "wan21-zdim16"
                    or provenance.get("layout") == "16x1xh8xw8"
                )
            )
        )
        if is_anima and flux2_vae:
            raise ValueError("Cannot combine flux2_vae with Anima Wan2.1 VAE")
        self.vae = vae.to(device).eval()
        self.device = torch.device(device)
        self.dtype = (
            dtype
            if dtype is not None
            else (
                torch.bfloat16
                if (not flux2_vae and not is_anima and supports_cuda_bf16(device))
                else torch.float32
            )
        )
        self.flux2_vae = flux2_vae
        self.is_anima = is_anima
        self.model_family = "anima" if is_anima else model_family
        self.provenance = (
            dict(provenance, encode_dtype=self._encode_dtype_name())
            if provenance is not None
            else None
        )
        self.cache_validation = cache_validation

    def _encode_dtype_name(self) -> str:
        param = next(self.vae.parameters(), None)
        dt = param.dtype if param is not None else self.dtype
        return str(dt).removeprefix("torch.")

    @torch.no_grad()
    def encode_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """[B,3,1,H,W] pixels -> [B,128,1,H/16,W/16] (Mage/FLUX.2) or [B,16,1,H/8,W/8] (Anima)."""
        if x.ndim != 5 or x.shape[2] != 1:
            raise ValueError(
                "Anima Wan2.1 VAE only supports image batches"
                if self.is_anima
                else "Mage-VAE only supports image batches"
            )
        if self.is_anima:
            if x.shape[-2] % 16 != 0 or x.shape[-1] % 16 != 0:
                raise ValueError(
                    f"Anima latent caching requires 16px-aligned dimensions (8x VAE * 2x DiT patch), "
                    f"got {tuple(x.shape[-2:])}"
                )
            from ..modeling.wan_vae_loader import encode_wan_vae

            latents = encode_wan_vae(self.vae, x.to(self.device))
            if latents.ndim == 4:
                latents = latents.unsqueeze(2)
            expected_hw = (x.shape[-2] // 8, x.shape[-1] // 8)
            if latents.ndim != 5 or latents.shape[1:3] != (16, 1) or tuple(latents.shape[-2:]) != expected_hw:
                raise ValueError(
                    f"Anima Wan2.1 VAE returned unexpected latent shape {tuple(latents.shape)}; "
                    f"expected [B, 16, 1, {expected_hw[0]}, {expected_hw[1]}]"
                )
            return latents.float()
        encoded = self.vae.encode(x.squeeze(2).to(self.device, next(self.vae.parameters()).dtype))
        latents = encoded.latent_dist.mean if hasattr(encoded, "latent_dist") else encoded
        if self.flux2_vae and not getattr(self.vae, "outputs_packed_flux2", False):
            latents = torch.nn.functional.pixel_unshuffle(latents, 2)
            bn = getattr(self.vae, "bn", None)
            if bn is None:
                raise ValueError("FLUX.2 VAE must expose bn running statistics")
            latents = (latents - bn.running_mean[None, :, None, None].to(latents)) / (bn.running_var[None, :, None, None].to(latents) + bn.eps).sqrt()
        return latents.float().unsqueeze(2)

    def encode(self, img: Image.Image) -> torch.Tensor:
        return self.encode_tensor(image_to_tensor(img)).squeeze(0).to(torch.float32)

    def _metadata(self, image_path, meta):
        from .cache_provenance import file_sha256
        result = {
            "version": ANIMA_CACHE_VERSION if self.is_anima else CACHE_VERSION,
            "bucket": f"{meta['bucket'][0]}x{meta['bucket'][1]}",
            "original_size": f"{meta['original_size'][0]}x{meta['original_size'][1]}",
            "crop_ltrb": ",".join(str(v) for v in meta["crop_ltrb"]),
            "source": hashlib.sha256(str(Path(image_path).name).encode()).hexdigest()[:16],
            "source_sha256": file_sha256(image_path),
        }
        if self.provenance is not None:
            result["cache_provenance"] = json.dumps(
                dict(self.provenance, encode_dtype=self._encode_dtype_name()),
                sort_keys=True,
            )
        return result

    def cache_image(self, image_path, bucket_mgr, overwrite=False):
        _, meta = load_and_crop(image_path, bucket_mgr)
        self.cache_batch([image_path], bucket_mgr, overwrite)
        return cache_path(image_path, meta["bucket"], model_family=self.model_family), meta

    def cache_batch(self, image_paths, bucket_mgr, overwrite=False):
        """Cache same-bucket images; validate provenance before reusing any file."""
        from .cache_provenance import validate_cache, atomic_save
        check_duplicate_image_stems(image_paths)
        prepared = []
        for image_path in image_paths:
            img, meta = load_and_crop(image_path, bucket_mgr)
            out = cache_path(image_path, meta["bucket"], model_family=self.model_family)
            if not overwrite and out.exists():
                validate_cache(out, self.provenance, self.cache_validation, source=image_path)
            else:
                prepared.append((Path(image_path), out, meta, image_to_tensor(img)))
        if not prepared:
            return []
        latents = self.encode_tensor(torch.cat([row[3] for row in prepared], dim=0))
        written = []
        for (image_path, out, meta, _), latent in zip(prepared, latents):
            atomic_save({"latents": latent.contiguous()}, out, self._metadata(image_path, meta))
            written.append((out, meta))
        return written


def load_cached_latent(path: str | Path, model_family: str | None = None) -> torch.Tensor:
    _validate_model_family(model_family)
    tensors = load_file(path)
    if "latents" not in tensors:
        raise ValueError(f"{path}: missing 'latents' tensor; rebuild cache")
    tensor = tensors["latents"]
    anima = (model_family == "anima") or (
        model_family in (None, "auto") and is_anima_cache_path(path)
    )
    expected_ch, scale = (16, 8) if anima else (128, 16)
    parsed = parse_cache_filename(path, model_family="anima" if anima else "mage_flow")
    if tensor.ndim != 4 or tensor.shape[:2] != (expected_ch, 1):
        label = "Anima Wan2.1 VAE" if anima else "Mage-VAE"
        raise ValueError(
            f"{path}: expected {label} latents [{expected_ch},1,h,w]; rebuild cache"
        )
    if tensor.dtype != torch.float32:
        raise ValueError(
            f"{path}: expected float32 cached latents, got {tensor.dtype}; rebuild cache"
        )
    if anima and (tensor.shape[-2] % 2 != 0 or tensor.shape[-1] % 2 != 0):
        raise ValueError(
            f"{path}: Anima latent spatial dimensions {tuple(tensor.shape[-2:])} must be even "
            f"(patch_spatial=2 requires 16px pixel bucket alignment); rebuild cache"
        )
    if parsed and tensor.shape[-2:] != (parsed[1][1] // scale, parsed[1][0] // scale):
        raise ValueError(f"{path}: latent dimensions do not match the cache bucket")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{path}: cached latents contain NaN or Inf; rebuild cache")
    return tensor


def read_cache_metadata(path: str | Path) -> dict[str, str]:
    """Header-only read -- the tensor is never touched.

    `original_size` is what makes latents-only multi-resolution possible: with the source image
    gone, it is the only way to re-derive which tier explains a given cached bucket. It has been
    written since CACHE_VERSION 1, but callers must tolerate its absence rather than assume.
    """
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}


def parse_original_size(meta: dict[str, str]) -> tuple[int, int] | None:
    raw = meta.get("original_size")
    if not raw or "x" not in raw:
        return None
    w, _, h = raw.partition("x")
    try:
        return int(w), int(h)
    except ValueError:
        return None


def is_cached(
    image_path: str | Path,
    bucket: tuple[int, int],
    model_family: str | None = None,
) -> bool:
    return cache_path(image_path, bucket, model_family=model_family).exists()


def parse_cache_filename(
    path: str | Path,
    model_family: str | None = None,
) -> tuple[str, tuple[int, int]] | None:
    """`<stem>_1024x0576[_anima]_trainer.safetensors` -> ("<stem>", (1024, 576)).

    When `model_family` is explicitly `"anima"` only `_anima_trainer.safetensors` matches;
    when explicitly non-Anima (`"mage_flow"`, `"flux3"`, `"moss_image"`) only
    `_trainer.safetensors` (excluding `_anima_trainer.safetensors`) matches;
    when `None` or `"auto"`, either format is parsed.
    """
    _validate_model_family(model_family)
    name = Path(path).name
    if model_family == "anima":
        m = _ANIMA_CACHE_RE.match(name)
    elif model_family in ("mage_flow", "flux3", "moss_image"):
        if name.endswith(ANIMA_CACHE_SUFFIX):
            return None
        m = _CACHE_RE.match(name)
    else:
        m = _ANIMA_CACHE_RE.match(name) or _CACHE_RE.match(name)
    if not m:
        return None
    return m.group("stem"), (int(m.group("w")), int(m.group("h")))


def find_cached_latents(
    root: str | Path,
    model_family: str | None = None,
) -> dict[str, list[tuple[Path, tuple[int, int]]]]:
    """Map stem -> [(cache_path, bucket)] for the selected model family only.

    Non-Anima calls (`model_family=None` / `"auto"` / `"mage_flow"` / `"flux3"` / `"moss_image"`)
    strictly ignore `*_anima_trainer.safetensors`, and `model_family="anima"` strictly ignores
    non-Anima `*_trainer.safetensors`.
    """
    _validate_model_family(model_family)
    is_anima = model_family == "anima"
    suffix = ANIMA_CACHE_SUFFIX if is_anima else CACHE_SUFFIX
    match_family = "anima" if is_anima else "mage_flow"
    out: dict[str, list[tuple[Path, tuple[int, int]]]] = {}
    for p in sorted(Path(root).glob(f"*{suffix}")):
        if not is_anima and p.name.endswith(ANIMA_CACHE_SUFFIX):
            continue
        parsed = parse_cache_filename(p, model_family=match_family)
        if parsed and not is_keymask(parsed[0] + ".png"):
            stem, bucket = parsed
            out.setdefault(stem, []).append((p, bucket))
    return out


@dataclass
class CacheAudit:
    trainable: list[str]            # cache + caption both present and verified readable
    missing_caption: list[str]      # cached but no .txt -- would be dropped
    uncached_images: list[str]      # image present with no valid cache -- would be lost on delete
    multi_bucket: dict[str, list[tuple[int, int]]]
    total_cache_bytes: int
    total_image_bytes: int
    corrupt_caches: list[str] = field(default_factory=list)
    duplicate_stems: dict[str, list[str]] = field(default_factory=dict)
    mismatched_sources: list[str] = field(default_factory=list)
    unverified_provenance: list[str] = field(default_factory=list)
    conflicting_generations: list[str] = field(default_factory=list)

    @property
    def safe_to_delete_images(self) -> bool:
        return (
            bool(self.trainable)
            and not self.uncached_images
            and not self.missing_caption
            and not self.corrupt_caches
            and not self.duplicate_stems
            and not self.mismatched_sources
            and not self.conflicting_generations
            and not self.unverified_provenance
        )


def audit_cache(
    root: str | Path,
    image_extensions: tuple[str, ...],
    model_family: str | None = None,
    expected_provenance: dict | None = None,
    *,
    allow_nl_only: bool = False,
) -> CacheAudit:
    """Check a directory before its images get deleted.

    Deleting source images is irreversible, so this verifies every cache file is non-empty,
    readable, float32, finite, shape-consistent, provenance-verified, and consistent with its
    source image and sibling cache generations before ever declaring deletion safe.
    """
    from .cache_provenance import file_sha256

    _validate_model_family(model_family)
    root = Path(root)
    cached = find_cached_latents(root, model_family=model_family)

    required_prov: dict[str, object] = dict(expected_provenance) if expected_provenance else {}
    if model_family == "anima":
        required_prov.setdefault("layout", "16x1xh8xw8")
        required_prov.setdefault("normalization", "wan21-zdim16")
        required_prov.setdefault("encode_dtype", "float32")
        required_prov.setdefault("storage_dtype", "float32")

    images_by_stem: dict[str, list[Path]] = {}
    for p in sorted(root.iterdir()):
        if (
            p.is_file()
            and p.suffix.lower() in image_extensions
            and not is_keymask(p)
            and not p.name.endswith(CACHE_SUFFIX)
            and not p.name.endswith(ANIMA_CACHE_SUFFIX)
        ):
            images_by_stem.setdefault(p.stem, []).append(p)
    duplicate_stems = {
        stem: [p.name for p in ps] for stem, ps in sorted(images_by_stem.items()) if len(ps) > 1
    }

    corrupt_caches: list[str] = []
    mismatched_sources: list[str] = []
    unverified_provenance: list[str] = []
    conflicting_generations: list[str] = []
    source_hashes: dict[Path, str] = {}
    valid_stems: set[str] = set()
    trainable: list[str] = []
    missing_caption: list[str] = []

    for stem, variants in sorted(cached.items()):
        stem_ok = True
        sizes: set[tuple[int, int] | None] = set()
        variant_source_shas: set[str] = set()
        unique_src = images_by_stem[stem][0] if len(images_by_stem.get(stem, ())) == 1 else None

        for p, _ in variants:
            try:
                if p.stat().st_size == 0:
                    raise ValueError("empty cache file")
                load_cached_latent(p, model_family=model_family)
                meta = read_cache_metadata(p)
            except Exception as exc:
                corrupt_caches.append(f"{p.name}: {exc}")
                stem_ok = False
                continue

            raw_prov = meta.get("cache_provenance")
            prov = None
            if raw_prov:
                try:
                    parsed_prov = json.loads(raw_prov)
                    if isinstance(parsed_prov, dict):
                        prov = parsed_prov
                except Exception:
                    prov = None
            if prov is None or not prov.get("vae_sha256"):
                unverified_provenance.append(p.name)
            elif required_prov:
                for key, expected_val in required_prov.items():
                    if key == "vae_sha256" and not expected_val:
                        continue
                    if prov.get(key) != expected_val:
                        corrupt_caches.append(
                            f"{p.name}: provenance {key} mismatch "
                            f"(got {prov.get(key)!r}, expected {expected_val!r})"
                        )
                        stem_ok = False
                        break

            sizes.add(parse_original_size(meta))
            src_sha = meta.get("source_sha256")
            if src_sha:
                variant_source_shas.add(src_sha)
                if unique_src is not None:
                    actual_sha = source_hashes.get(unique_src)
                    if actual_sha is None:
                        actual_sha = file_sha256(unique_src)
                        source_hashes[unique_src] = actual_sha
                    if actual_sha != src_sha:
                        mismatched_sources.append(p.name)
                        stem_ok = False

        non_none_sizes = {s for s in sizes if s is not None}
        if len(non_none_sizes) > 1 or len(variant_source_shas) > 1 or (None in sizes and non_none_sizes):
            conflicting_generations.append(stem)
            stem_ok = False

        if stem_ok:
            valid_stems.add(stem)
        if not has_caption_file(root / f"{stem}.txt", allow_nl_only=allow_nl_only):
            missing_caption.append(stem)
        elif stem_ok:
            trainable.append(stem)

    uncached = sorted(set(images_by_stem) - valid_stems)
    multi = {s: [b for _, b in v] for s, v in cached.items() if len(v) > 1}

    cache_bytes = sum(p.stat().st_size for v in cached.values() for p, _ in v)
    image_bytes = sum(p.stat().st_size for ps in images_by_stem.values() for p in ps)

    return CacheAudit(
        trainable=sorted(trainable),
        missing_caption=sorted(missing_caption),
        uncached_images=uncached,
        multi_bucket=multi,
        total_cache_bytes=cache_bytes,
        total_image_bytes=image_bytes,
        corrupt_caches=sorted(corrupt_caches),
        duplicate_stems=duplicate_stems,
        mismatched_sources=sorted(mismatched_sources),
        unverified_provenance=sorted(unverified_provenance),
        conflicting_generations=sorted(conflicting_generations),
    )
