"""Dataset and aspect-ratio batch sampler.

Every sample in a batch must share a bucket -- latents of different shapes cannot be stacked -- so
batching is bucket-first: the sampler groups indices by bucket, then yields fixed-size batches
from within each bucket.

Per-bucket micro-batch sizes are supported because cost is not linear in resolution. Attention is
O(tokens^2), and tokens = W*H/256, so a 1536px bucket costs roughly 5x a 1024px one. A single
global batch size either wastes VRAM at low resolution or OOMs at high.
"""

from __future__ import annotations

import random
import math
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

from .bucket import BucketManager, verify_max_resolution
from .caption import JSON_MIXES, CaptionConfig, build_caption, has_caption_file, read_caption_files
from .masks import LATENT_SCALE, find_masks, is_keymask, load_mask, loss_weights
from .texture import TextureConfig, fitting_canvases
from .cache import (
    ANIMA_CACHE_SUFFIX,
    CACHE_SUFFIX,
    cache_path,
    cache_suffix_for,
    check_duplicate_image_stems,
    find_cached_latents,
    image_to_tensor,
    latent_spec,
    load_and_crop,
    load_cached_latent,
    open_rgb_image,
    parse_cache_filename,
    parse_original_size,
    read_cache_metadata,
    read_image_size,
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _mix(*values: int) -> int:
    """Fold ints into one seed. splitmix64's finalizer, so adjacent (epoch, index) pairs -- which
    is exactly what we feed it -- decorrelate instead of producing neighbouring RNG streams."""
    h = 0
    for v in values:
        h = (h * 0x9E3779B97F4A7C15 + (v & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 30
        h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 27
        h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 31
    return h


@dataclass
class SubsetConfig:
    """One source directory, with its own repeat count and texture eligibility.

    `texture = false` is the load-bearing field and the reason this exists. Texture crops replace
    the image's caption with `texture.trigger` (see `_texture_sample`), which is right for detail
    crops of a captioned subject and catastrophic for a regularization set: a flat colour field
    trained with an empty caption teaches the UNCONDITIONAL branch that colour, and CFG then
    subtracts it -- `pred = uncond + scale*(cond - uncond)` -- so colour anchors delivered through
    texture mode make generations less colourful, not more. Marking a subset `texture = false`
    keeps it in fullres for the whole run, captions intact, whatever the curriculum is doing.

    It is also the honest thing for flat images on their own terms: `energy_map` of a constant
    image is exactly zero, so `choose_crop` falls back to a uniform position. Texture mode exists
    to find native-scale high-frequency detail, and these have none by construction.
    """

    path: str
    num_repeats: float = 1
    texture: bool = True
    target_images: int | None = None
    # Folder of painted loss masks for this subset's images, matched by filename stem. See
    # `DatasetConfig.mask_path`; unset leaves the subset unmasked.
    mask_path: str | None = None

    def __post_init__(self):
        if (isinstance(self.num_repeats, bool) or not isinstance(self.num_repeats, (int, float))
                or not math.isfinite(self.num_repeats) or self.num_repeats < 0):
            raise ValueError('num_repeats must be finite and nonnegative')
        if self.target_images is not None and (type(self.target_images) is not int or self.target_images < 0):
            raise ValueError('target_images must be a nonnegative integer')

    @property
    def active(self) -> bool:
        """An explicit target overrides repeats, including a target of zero."""
        return (self.target_images if self.target_images is not None else self.num_repeats) > 0


@dataclass
class DatasetConfig:
    # Exactly one of `path` / `subsets`. `path` is the single-directory form and stays the default
    # so every existing config is untouched; `subsets` is the multi-source form.
    path: str | None = None
    subsets: list[SubsetConfig] = field(default_factory=list)
    resolution: int = 1024                 # AREA budget: max_reso = (r, r)
    # Multi-resolution: train every image at every listed area budget. Unset -> [resolution], which
    # is bit-identical to single-tier behaviour. A tier is a repeat with a different resolution, so
    # N tiers cost N x the epoch and N x the cache.
    resolutions: list[int] | None = None
    # What to do when two tiers produce the same bucket for an image. See `_scan_images`.
    tier_collapse: str = "dedup"           # "dedup" | "repeat"
    # Drop sources smaller than this fraction of the SMALLEST tier's area budget. 0.0 = keep all.
    # Mage-Flow has no size micro-conditioning, so a tiny source contributes low-token supervision the
    # model cannot attribute to the source being small -- unlike SDXL, which conditions on
    # original_size for exactly this reason.
    min_source_area: float = 0.0
    min_bucket_reso: int = 256
    # User-selected per-side cap, independent of the resolution area budget.
    max_bucket_reso: int = 4096
    bucket_reso_steps: int = 64
    bucket_no_upscale: bool = True
    multires_training: bool = False
    num_repeats: float = 1
    target_images: int | None = None
    caption: CaptionConfig = field(default_factory=CaptionConfig)

    # Painted loss masks (`masks.py`): a grayscale image per training image, matched by filename
    # stem, white = learn this region. `mask_path` pairs with `path`; with `subsets`, each subset
    # names its own. Once a folder is set every image in it needs a mask -- a stem mismatch that
    # silently left most of a dataset unmasked would look exactly like a run that worked.
    mask_path: str | None = None
    # Off trains unmasked without clearing the folders, for an A/B against the same config.
    use_masks: bool = True
    # Loss weight where the mask is black. 0 ignores those pixels entirely; 1 is unmasked training.
    mask_outside_weight: float = 0.0
    # Grow (negative: shrink) and Gaussian-soften every mask, in bucket pixels, before it is reduced
    # to the latent grid. Slack around a tight silhouette keeps its edge cells fully supervised.
    mask_dilate_px: int = 0
    mask_feather_px: float = 0.0

    # Train from cached latents alone, with the source images deleted. A sample is then
    # `<stem>_WWWWxHHHH_trainer.safetensors` plus the same caption files as an image. Buckets
    # come from the cache filenames rather than from measuring images. "auto" uses latents-only
    # when the directory contains caches but no images, so a run keeps working after a cleanup.
    # "encode" is the odd one out: it buckets from images exactly like "images", but yields *pixels*
    # and has the trainer run the VAE every step instead of reading a cache. It exists for modes
    # where the crop is chosen per step and so cannot be precomputed (see the texture curriculum);
    # for ordinary training it is strictly worse -- a VAE forward every step, forever, plus the VAE
    # resident in VRAM, to reproduce a tensor that never changes.
    cache_validation: str = "warn"  # warn permits legacy caches; strict requires provenance; off bypasses
    source: str = "auto"  # "images" | "latents" | "encode" | "auto"
    # Images without a usable caption train with an empty caption (the unconditional prompt). Off by
    # default because a missing caption is usually a mistake: latent caching then stops and lists
    # them, and latents-only mode refuses them. Slider training ignores captions, so it implies this.
    allow_missing_captions: bool = False

    # Only read when a curriculum phase has `mode = "texture"`. Nested under [dataset.texture].
    texture: TextureConfig = field(default_factory=TextureConfig)

    def __post_init__(self):
        SubsetConfig(self.path or '', self.num_repeats, target_images=self.target_images)
        if self.cache_validation not in ("warn", "strict", "off"):
            raise ValueError("dataset.cache_validation must be warn, strict or off")
        self.subsets = [
            s if isinstance(s, SubsetConfig) else SubsetConfig(**s) for s in self.subsets
        ]
        if bool(self.path) == bool(self.subsets):
            raise ValueError(
                "dataset needs exactly one of `path` (single directory) or `subsets` "
                "(a list of [[dataset.subsets]] tables), not "
                + ("both" if self.path else "neither")
            )
        seen = {}
        for s in self.subsets:
            if s.path in seen:
                raise ValueError(
                    f"dataset.subsets lists {s.path!r} twice; use num_repeats to weight it instead"
                )
            seen[s.path] = s
        if self.mask_path and self.subsets:
            raise ValueError(
                "dataset.mask_path pairs with dataset.path; with [[dataset.subsets]] set mask_path "
                "on each subset instead"
            )
        if type(self.use_masks) is not bool:
            raise ValueError("dataset.use_masks must be a boolean")
        if (isinstance(self.mask_outside_weight, bool)
                or not isinstance(self.mask_outside_weight, (int, float))
                or not math.isfinite(self.mask_outside_weight)
                or not 0.0 <= self.mask_outside_weight <= 1.0):
            raise ValueError(
                f"dataset.mask_outside_weight must be in [0, 1], got {self.mask_outside_weight}"
            )
        if type(self.mask_dilate_px) is not int:
            raise ValueError("dataset.mask_dilate_px must be an integer number of pixels")
        if (isinstance(self.mask_feather_px, bool)
                or not isinstance(self.mask_feather_px, (int, float))
                or not math.isfinite(self.mask_feather_px)
                or self.mask_feather_px < 0.0):
            raise ValueError(f"dataset.mask_feather_px must be >= 0, got {self.mask_feather_px}")
        if self.tier_collapse not in ("dedup", "repeat"):
            raise ValueError(
                f"dataset.tier_collapse must be 'dedup' or 'repeat', got {self.tier_collapse!r}"
            )
        if self.min_source_area < 0.0:
            raise ValueError(f"dataset.min_source_area must be >= 0, got {self.min_source_area}")
        for field_name in ("resolution", "min_bucket_reso", "max_bucket_reso", "bucket_reso_steps"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"dataset.{field_name} must be a positive integer, got {val!r}")
        if self.bucket_reso_steps % 16 != 0:
            raise ValueError(
                f"dataset.bucket_reso_steps must be a positive multiple of 16, got {self.bucket_reso_steps}"
            )
        if self.resolutions is not None:
            if not self.resolutions:
                raise ValueError("dataset.resolutions is empty; omit it for a single tier")
            for r in self.resolutions:
                if r <= 0:
                    raise ValueError(f"dataset.resolutions contains a non-positive tier: {r}")
                # A square image at tier r wants an r x r bucket, so a tier above the per-side cap
                # can never actually be reached -- it would silently behave as max_bucket_reso.
                if r > self.max_bucket_reso:
                    raise ValueError(
                        f"dataset.resolutions tier {r} exceeds max_bucket_reso "
                        f"{self.max_bucket_reso}; a square image could not reach it"
                    )

    def effective_subsets(self) -> list[SubsetConfig]:
        """Both config forms as one list, so scanning has a single code path.

        The single-`path` form is exactly a one-subset dataset carrying the top-level
        `num_repeats`, which is what keeps every existing config byte-identical in behaviour.
        """
        if self.subsets:
            return self.subsets
        return [SubsetConfig(path=self.path, num_repeats=self.num_repeats, texture=True,
                             target_images=self.target_images, mask_path=self.mask_path)]

    def active_subsets(self) -> list[SubsetConfig]:
        """Sources to visit on disk; keep disabled rows in effective_subsets for identity."""
        return [subset for subset in self.effective_subsets() if subset.active]

    @property
    def masked(self) -> bool:
        """Whether any active sample carries a painted loss mask."""
        return self.use_masks and any(s.mask_path for s in self.active_subsets())

    @property
    def tiers(self) -> list[int]:
        """Area budgets to train at, ascending. Buckets are monotone non-decreasing in tier, which
        is what lets `_scan_images` dedup by keeping the first occurrence."""
        return sorted(set(self.resolutions)) if self.resolutions else [self.resolution]

    def build_bucket_manager(self, resolution: int | None = None) -> BucketManager:
        bm = BucketManager(
            no_upscale=self.bucket_no_upscale,
            max_reso=((resolution or self.resolution),) * 2,
            min_size=self.min_bucket_reso,
            max_size=self.max_bucket_reso,
            reso_steps=self.bucket_reso_steps,
            multires_training=self.multires_training,
        )
        if not self.bucket_no_upscale:
            bm.make_buckets()
            verify_max_resolution(bm.predefined_resos)
        return bm

    def build_bucket_managers(self) -> dict[int, BucketManager]:
        """One manager per tier. Not shareable: `add_if_new_reso` accumulates per-instance state."""
        return {t: self.build_bucket_manager(t) for t in self.tiers}


@dataclass
class ImageEntry:
    """One trainable sample. `path` is the source image when it exists and is informational only;
    `latent_path` is what actually gets read, so entries stay valid after images are deleted.

    `resolution` is the tier this entry came from -- reporting only, since the bucket already
    determines everything about the sample."""

    path: Path
    latent_path: Path
    bucket: tuple[int, int]
    tags: str
    nl: str | None
    resolution: int = 0
    # The ORIGINAL image size, not the bucket. Only texture mode reads it, to pick a canvas the
    # source can hold; (0, 0) means unknown (latents-only mode, where there may be no image left)
    # and disables fit-aware selection for that entry rather than guessing from the bucket.
    source_size: tuple[int, int] = (0, 0)
    # False for entries from a `texture = false` subset: they stay fullres and keep their captions
    # even while the curriculum is in a texture phase. See `SubsetConfig`.
    texture_ok: bool = True
    source_key: str = ''
    moss: dict[str, str] | None = None
    # Per-cell loss weights from the painted mask, (1, h/16, w/16) on this entry's bucket. None for
    # an entry without one; it then trains at uniform weight.
    mask: torch.Tensor | None = None
    keymasks: dict[str, torch.Tensor] | None = None


def resume_caption_fields(entry):
    """Keep the legacy fingerprint when a sample has no MOSS conditioning."""
    fields = (entry.tags, entry.nl)
    moss = getattr(entry, "moss", None)
    return fields if moss is None else (*fields, moss)


@dataclass
class TierReport:
    """What the tier cross-product actually produced, so the cost is visible rather than implied."""

    tiers: list[int]
    entries_per_tier: dict[int, int]
    collapsed_per_tier: dict[int, int]
    dropped_small: list[str]
    n_sources: int

    def summary(self) -> str:
        if len(self.tiers) == 1 and not self.dropped_small:
            return ""
        lines = [f"tiers    {self.n_sources} sources x {len(self.tiers)} tier(s)"]
        for t in self.tiers:
            n, c = self.entries_per_tier[t], self.collapsed_per_tier[t]
            note = f"  ({c} collapsed onto a lower tier)" if c else ""
            lines.append(f"         {t:>5}: {n:>6} entries{note}")
        if self.dropped_small:
            lines.append(f"         dropped {len(self.dropped_small)} source(s) below "
                         f"min_source_area (e.g. {self.dropped_small[:3]})")
        return "\n".join(lines)


def _merge_tier_reports(reports: list[TierReport]) -> TierReport | None:
    """Fold per-subset reports into one, so the startup summary describes the run and not its
    last subset. Tiers are dataset-wide (they come from `DatasetConfig`), so the keys always
    agree and the merge is a plain sum."""
    if not reports:
        return None
    if len(reports) == 1:
        return reports[0]
    tiers = reports[0].tiers
    return TierReport(
        tiers=tiers,
        entries_per_tier={t: sum(r.entries_per_tier.get(t, 0) for r in reports) for t in tiers},
        collapsed_per_tier={t: sum(r.collapsed_per_tier.get(t, 0) for r in reports) for t in tiers},
        dropped_small=[n for r in reports for n in r.dropped_small],
        n_sources=sum(r.n_sources for r in reports),
    )


class MageFlowDataset(Dataset):
    """Serves cached latents plus a freshly-built caption.

    The caption is rebuilt per __getitem__ rather than precomputed, so tag shuffling and dropout
    produce a different view of the same image on every epoch. That is the whole reason text
    embeddings are not cached by default.
    """

    def __init__(self, config: DatasetConfig, require_cache: bool = True, caption_seed: int = 0,
                 *, layout_tokenizer_path=None, max_text_tokens=512, keymasks=False,
                 model_family: str | None = None):
        self.config = config
        self.model_family = model_family
        self.cache_suffix = cache_suffix_for(model_family)
        self.latent_channels, self.latent_scale = latent_spec(model_family)
        self.bucket_managers = config.build_bucket_managers()
        # Back-compat alias: single-tier callers (the cache CLI, older tests) want one manager.
        self.bucket_mgr = self.bucket_managers[config.tiers[0]]
        self.entries: list[ImageEntry] = []
        self.require_cache = require_cache
        self._require_captions = bool(require_cache) and not config.allow_missing_captions
        self._allow_nl_only = config.caption.allows_nl_only
        self.caption_seed = caption_seed
        self.texture_cfg = config.texture
        self.layout_tokenizer_path = layout_tokenizer_path
        self.max_text_tokens = max_text_tokens
        self.tier_report: TierReport | None = None
        self.masked = config.masked
        self.keymasks = keymasks
        self._weighted_epoch_counts: dict[int, Counter[int]] = {}
        self._scan()

    def _scan(self) -> None:
        subsets = self.config.effective_subsets()
        # Keep the legacy physical repeat layout (and checkpoint/cache identity) unchanged.
        self.weighted = any(s.target_images is not None or s.num_repeats == 0
                            or not float(s.num_repeats).is_integer() for s in subsets)
        self.source_pools = []
        resolved = [(s, self._resolve_source(Path(s.path))) for s in self.config.active_subsets()]
        if not resolved:
            raise ValueError('Dataset weighting produces an empty dataset')

        # `auto` is resolved per directory, so two subsets can legitimately disagree -- but a batch
        # carries either `pixels` or `latents`, never both (`collate` picks one key), so a mixed
        # dataset would fail at the first batch that happened to span them. Refuse up front and say
        # which subset disagreed, rather than at some random step.
        modes = {m for _, m in resolved}
        if len(modes) > 1:
            detail = ", ".join(f"{Path(s.path).name}={m}" for s, m in resolved)
            raise ValueError(
                f"dataset.subsets resolve to different source modes ({detail}). A batch is either "
                f"pixels or latents, so all subsets must agree. Set `dataset.source` explicitly "
                f"instead of leaving it 'auto'."
            )

        # "encode" reads pixels at train time, so a cache is not merely optional -- requiring one
        # would defeat the mode. Recorded on self because __getitem__ has to know which it is.
        self.encode_on_the_fly = modes.pop() == "encode"
        if self.encode_on_the_fly:
            self.require_cache = False

        reports: list[TierReport] = []
        self.subset_report: list[tuple[SubsetConfig, int]] = []
        for sub, mode in resolved:
            root = Path(sub.path)
            start = len(self.entries)
            self.tier_report = None   # so a subset's report can never be counted twice
            if mode == "latents":
                self._scan_latents(root)
            else:
                self._scan_images(root)
            fresh = self.entries[start:]
            if self.config.caption.uses_moss:
                from .moss_captions import attach_moss_captions
                attach_moss_captions(fresh, self.bucket_managers, layout_variants=self.config.caption.layout_variants,
                                     use_cached=not self.encode_on_the_fly, tokenizer_path=self.layout_tokenizer_path,
                                     max_tokens=self.max_text_tokens)
            blank_moss = sorted({
                e.source_key for e in fresh
                if not e.tags.strip() and (e.moss is not None or (root / f"{e.source_key}_moss.json").is_file())
            })
            if blank_moss:
                import warnings
                warnings.warn(
                    f"{len(blank_moss)} source(s) in {root} have blank .txt tag files alongside "
                    f"_moss.json sidecars (e.g. {blank_moss[:5]}); selecting a tags variant will "
                    f"produce unintended unconditional (empty) captions.",
                    UserWarning,
                    stacklevel=3,
                )
            if not sub.texture:
                for e in fresh:
                    e.texture_ok = False
            if self.masked and sub.mask_path:
                self._attach_masks(fresh, Path(sub.mask_path))
            if self.keymasks:
                from .keymasks import attach_keymasks
                attach_keymasks(fresh, root, self.bucket_managers, use_cached=not self.encode_on_the_fly)
            # Per-subset repeats, applied to that subset's slice only. This is the knob that
            # balances a small regularization set against a large training set.
            if self.weighted:
                groups = {}
                for i, e in enumerate(fresh, start):
                    groups.setdefault(e.source_key, []).append(i)
                self.source_pools.append((sub, groups))
            elif sub.num_repeats > 1:
                self.entries.extend(fresh * (int(sub.num_repeats) - 1))
            self.subset_report.append((sub, len(self.entries) - start))
            if self.tier_report is not None:
                reports.append(self.tier_report)

        verify_max_resolution({e.bucket for e in self.entries})
        self.tier_report = _merge_tier_reports(reports)
        selected = self.epoch_indices(0)
        if not selected:
            if not self.weighted or not any(groups for _, groups in self.source_pools):
                raise ValueError('Dataset weighting produces an empty dataset')
            import warnings
            warnings.warn(
                "Fractional dataset weighting yielded 0 presentations in epoch 0; "
                "exposure will carry forward deterministically in later epochs.",
                UserWarning,
                stacklevel=3,
            )
        if self.weighted:
            counts = Counter(selected)
            self.subset_report = [(sub, sum(counts[i] for group in groups.values() for i in group))
                                  for sub, groups in self.source_pools]
            zero_subs = [sub.path for sub, n_sel in self.subset_report if n_sel == 0]
            if zero_subs and selected:
                import warnings
                warnings.warn(
                    f"Active subset(s) {zero_subs} received 0 presentations in epoch 0 due to "
                    f"small fractional num_repeats; exposure carries forward in subsequent epochs.",
                    UserWarning,
                    stacklevel=3,
                )

    def _attach_masks(self, entries: list[ImageEntry], root: Path) -> None:
        """Give each entry its painted mask, cropped to the entry's own bucket.

        Masks are built once here, not per step: they are tiny at latent resolution, and a missing
        or mismatched mask should stop the run before the first step rather than hundreds in. The
        crop is re-derived from the source size through the entry's tier manager -- the same
        `select_bucket` call that chose the bucket -- so it matches cached latents exactly.
        """
        cfg = self.config
        masks = find_masks(root)
        missing: list[str] = []
        empty: list[str] = []
        tiny: list[str] = []
        for e in entries:
            if e.source_size != (0, 0):
                stem, size = e.path.stem, e.source_size
            else:
                # Latents-only: the entry is the cache file, whose metadata carries the source size.
                stem = parse_cache_filename(e.latent_path, model_family=self.model_family)[0]
                size = parse_original_size(read_cache_metadata(e.latent_path))
                if size is None:
                    raise RuntimeError(
                        f"{e.latent_path.name}: cached latent has no `original_size` metadata, "
                        f"so its mask cannot be cropped to match. Re-cache it."
                    )
            mask_file = masks.get(stem)
            if mask_file is None:
                missing.append(stem)
                continue
            bucket, resized, _ = self.bucket_managers[e.resolution].select_bucket(*size)
            if bucket != e.bucket:
                raise RuntimeError(
                    f"{stem}: re-derived bucket {bucket} differs from the entry's {e.bucket}; the "
                    f"mask would not line up with its latent"
                )
            coverage = load_mask(mask_file, size, bucket, resized,
                                 dilate_px=cfg.mask_dilate_px, feather_px=cfg.mask_feather_px)
            total_coverage = float(coverage.sum())
            if total_coverage == 0.0:
                empty.append(stem)
            elif total_coverage < 1.0:
                tiny.append(stem)
            if self.latent_scale != LATENT_SCALE:
                factor = LATENT_SCALE // self.latent_scale
                coverage = coverage.repeat_interleave(factor, dim=1).repeat_interleave(factor, dim=2)
            e.mask = loss_weights(coverage, cfg.mask_outside_weight)

        if missing:
            raise ValueError(
                f"mask folder {root} has no mask for {len(missing)} image(s) (matched by filename "
                f"stem), e.g. {missing[:10]}. Every image needs one; paint missing ones white to "
                f"train them unmasked."
            )
        if empty and cfg.mask_outside_weight == 0.0:
            import warnings

            warnings.warn(
                f"{len(empty)} mask(s) in {root} are entirely black (e.g. {empty[:5]}); with "
                f"mask_outside_weight = 0 those images train nothing.",
                stacklevel=3,
            )
        if tiny and cfg.mask_outside_weight == 0.0:
            import warnings

            warnings.warn(
                f"{len(tiny)} mask(s) in {root} cover less than 1 latent cell after cropping "
                f"(e.g. {tiny[:5]}); with mask_outside_weight = 0 per-sample normalization can "
                f"amplify gradients on those cells.",
                stacklevel=3,
            )

    def epoch_indices(self, epoch, resolution=None):
        """Immutable candidate indices; selection rotates before tier expansion and rank sharding."""
        if epoch < 0:
            raise ValueError(f"epoch must be nonnegative, got {epoch}")
        if not self.weighted:
            return [i for i, e in enumerate(self.entries)
                    if resolution is None or e.resolution == resolution]
        result = []
        for sub, groups in self.source_pools:
            sources = list(groups)
            n = len(sources)
            if not n:
                continue
            if sub.target_images is not None:
                count = sub.target_images
            else:
                # Deterministic cumulative rounding carries fractional exposure across epochs
                # so e.g. num_repeats=0.5 on 1 image alternates [1, 0, 1, 0, ...] instead of 0 forever.
                rate = float(sub.num_repeats) * n
                prev = 0 if epoch == 0 else math.floor(epoch * rate + 0.5 + 1e-12)
                curr = math.floor((epoch + 1) * rate + 0.5 + 1e-12)
                count = max(0, curr - prev)
            whole, extra = divmod(count, n)
            key = f'{self.caption_seed}:{Path(sub.path).resolve()}:{epoch}'.encode()
            remainder = sources.copy()
            random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big')).shuffle(remainder)
            for source in sources * whole + remainder[:extra]:
                result.extend(i for i in groups[source]
                              if resolution is None or self.entries[i].resolution == resolution)
        return result

    def _weighted_prior_visits(self, index: int, local_epoch: int) -> int:
        """Cumulative deterministic visits of entry `index` across epochs `0 .. local_epoch - 1`."""
        total = 0
        for ep in range(local_epoch):
            counts = self._weighted_epoch_counts.get(ep)
            if counts is None:
                counts = Counter(self.epoch_indices(ep))
                self._weighted_epoch_counts[ep] = counts
            total += counts.get(index, 0)
        return total

    def _resolve_source(self, root: Path) -> str:
        if not root.exists():
            raise FileNotFoundError(f"dataset path not found: {root}")
        source = self.config.source
        if source == "auto":
            has_images = any(p.suffix.lower() in IMAGE_EXTENSIONS and not is_keymask(p) for p in root.iterdir())
            source = "images" if has_images else "latents"
        if source not in ("images", "latents", "encode"):
            raise ValueError(f"unknown source mode: {source!r}")
        return source

    def _read_captions(self, path: Path) -> tuple[str, str | None]:
        mode = self.config.caption.caption_mode
        # Tags-only runs historically include _nl.txt in their cache and resume fingerprints.
        # Keep those identities stable even if the folder also contains .nl.txt files.
        return read_caption_files(path, read_nl=mode not in JSON_MIXES, include_dotted=mode != "tags")

    def _scan_latents(self, root: Path) -> None:
        """Build entries from cached latents; source images need not exist.

        Multiple cached buckets per stem is the *normal* case under multi-resolution, so the old
        "more than one valid bucket -> stale, delete them" rule cannot simply be relaxed or the
        stale-cache guard goes with it. Instead each cache is attributed to the tier that explains
        it: `original_size` from the cache metadata re-derives what `select_bucket` would have
        chosen at every declared tier. A file matching no tier is stale; a tier with no file is
        missing. Exact either way, and it works on caches already on disk.
        """
        cached = find_cached_latents(root, model_family=self.model_family)
        if not cached:
            raise ValueError(
                f"no cached latents in {root} (looked for *{self.cache_suffix}). "
                f"Cache with source='images' first."
            )

        tiers = self.config.tiers
        min_px = self._min_source_pixels()
        per_tier = {t: 0 for t in tiers}
        collapsed = {t: 0 for t in tiers}
        dropped: list[str] = []
        skipped: list[str] = []
        stale: list[str] = []
        missing: list[str] = []
        unattributed = 0

        for stem, variants in sorted(cached.items()):
            caption_path = root / f"{stem}.txt"
            if not self.config.allow_missing_captions and not has_caption_file(
                caption_path, allow_nl_only=self._allow_nl_only
            ):
                skipped.append(stem)
                continue

            by_bucket = {b: p for p, b in variants}
            metas = [read_cache_metadata(p) for p, _ in variants]
            sizes = {parse_original_size(meta) for meta in metas}
            non_none_sizes = {s for s in sizes if s is not None}
            source_shas = {meta.get("source_sha256") for meta in metas if meta.get("source_sha256")}
            if len(non_none_sizes) > 1:
                formatted = sorted(f"{w}x{h}" for w, h in non_none_sizes)
                raise RuntimeError(
                    f"{stem}: conflicting cached latent generations disagree on original_size "
                    f"({formatted}); delete stale caches and rebuild"
                )
            if len(source_shas) > 1:
                raise RuntimeError(
                    f"{stem}: conflicting cached latent generations disagree on source_sha256; "
                    f"delete stale caches and rebuild"
                )
            if None in sizes and non_none_sizes:
                raise RuntimeError(
                    f"{stem}: mixes legacy cached latents without original_size with newer caches; "
                    f"delete stale caches and rebuild"
                )
            size = next(iter(non_none_sizes)) if non_none_sizes else None

            if size is None:
                # Pre-metadata cache: fall back to the area filter. Cannot attribute tiers, so
                # multi-res is refused rather than guessed at.
                unattributed += 1
                if len(tiers) > 1:
                    raise RuntimeError(
                        f"{stem}: cached latents carry no `original_size` metadata, so they cannot "
                        f"be attributed to a tier. Re-cache to use multiple resolutions."
                    )
                wanted = [(p, b) for p, b in variants if self._bucket_allowed(b)]
                if not wanted:
                    skipped.append(stem)
                    continue
                if len(wanted) > 1:
                    raise RuntimeError(
                        f"{stem}: {len(wanted)} cached buckets are all valid for this config "
                        f"({[b for _, b in wanted]}). Delete the stale ones."
                    )
                wanted_pairs = [(tiers[0], wanted[0][1])]
            else:
                w, h = size
                if min_px and w * h < min_px:
                    dropped.append(stem)
                    continue
                for t in self._collapsed_tiers(w, h):
                    collapsed[t] += 1
                wanted_pairs = self._tier_buckets(w, h)

                expected = {b for _, b in wanted_pairs}
                for b in sorted(set(by_bucket) - expected):
                    stale.append(f"{stem} @ {b[0]}x{b[1]}")
                for b in sorted(expected - set(by_bucket)):
                    missing.append(f"{stem} @ {b[0]}x{b[1]}")

            tags, nl = self._read_captions(caption_path)
            for tier, bucket in wanted_pairs:
                p = by_bucket.get(bucket)
                if p is None:
                    continue  # reported via `missing` below
                per_tier[tier] += 1
                self.entries.append(
                    ImageEntry(
                        path=p,  # the cache file itself; there may be no image any more
                        latent_path=p, bucket=bucket, tags=tags, nl=nl, resolution=tier,
                        source_key=stem,
                    )
                )

        if missing:
            raise RuntimeError(
                f"{len(missing)} declared (source, tier) pair(s) have no cached latent (e.g. "
                f"{missing[:4]}). Cache every tier ({' '.join(str(t) for t in tiers)}) first."
            )
        if stale:
            # Warn, do not raise. Exact tier attribution means an unmatched cache is never *chosen*
            # -- it is simply not used -- so ignoring it is safe, and a genuinely stale cache still
            # hard-fails above via `missing`. Erroring here would also make latents mode disagree
            # with images mode, which ignores extra cache files silently, and would forbid the
            # normal workflow of keeping several tiers cached and switching between them in config.
            import warnings

            warnings.warn(
                f"{len(stale)} cached latent(s) match no declared tier and are being ignored "
                f"(e.g. {stale[:3]}). That is expected if you cached other resolutions; delete "
                f"them to reclaim the disk, or add their tier to dataset.resolutions to train on "
                f"them.",
                stacklevel=3,
            )
        if not self.entries:
            raise ValueError(
                f"{root}: found {len(cached)} cached latents but none had a .txt caption. Set "
                f"dataset.allow_missing_captions = true to train them with an empty caption."
            )
        if skipped:
            raise RuntimeError(
                f"{len(skipped)} cached latents have no usable .txt caption or bucket "
                f"(e.g. {skipped[:5]}). They would be silently dropped; fix or remove them, or set "
                f"dataset.allow_missing_captions = true to train them with an empty caption."
            )

        self.tier_report = TierReport(
            tiers=tiers, entries_per_tier=per_tier, collapsed_per_tier=collapsed,
            dropped_small=dropped, n_sources=len(cached) - len(dropped),
        )
        if not unattributed:
            self._warn_collapse(self.tier_report)

    def _bucket_allowed(self, bucket: tuple[int, int]) -> bool:
        """Legacy filter, used only for caches predating `original_size` metadata.

        Deliberately does NOT enforce `min_bucket_reso`: `select_bucket`'s no_upscale branch never
        applies a minimum side, so requiring one here rejected caches the image path had happily
        created (a 200x1500 source yields a 192x1472 bucket). The two paths now agree.
        """
        c = self.config
        return (
            max(bucket) <= c.max_bucket_reso
            and bucket[0] % c.bucket_reso_steps == 0
            and bucket[1] % c.bucket_reso_steps == 0
            and bucket[0] * bucket[1] <= c.resolution * c.resolution
        )

    def _tier_buckets(self, w: int, h: int) -> list[tuple[int, tuple[int, int]]]:
        """(tier, bucket) for one source, with `tier_collapse` applied.

        `bucket_no_upscale` caps a bucket by the *source*, so an image already under a tier's area
        budget is left untouched and every tier above it yields the identical bucket. Buckets are
        therefore monotone non-decreasing in tier and duplicates form a contiguous run at the top,
        which is why keeping the first occurrence is the correct dedup.

        This is a per-image *ceiling*, not a floor -- `min_bucket_reso` has no bearing on it, since
        `select_bucket`'s no_upscale branch never reads `min_size`.
        """
        out: list[tuple[int, tuple[int, int]]] = []
        seen: set[tuple[int, int]] = set()
        for tier in self.config.tiers:
            bucket = self.bucket_managers[tier].select_bucket(w, h)[0]
            if self.config.tier_collapse == "dedup" and bucket in seen:
                continue
            seen.add(bucket)
            out.append((tier, bucket))
        return out

    def _collapsed_tiers(self, w: int, h: int) -> list[int]:
        """Tiers whose bucket duplicates a lower tier's -- i.e. that bought no new resolution."""
        collapsed, seen = [], set()
        for tier in self.config.tiers:
            bucket = self.bucket_managers[tier].select_bucket(w, h)[0]
            if bucket in seen:
                collapsed.append(tier)
            seen.add(bucket)
        return collapsed

    def _min_source_pixels(self) -> float:
        cfg = self.config
        return cfg.min_source_area * min(cfg.tiers) ** 2 if cfg.min_source_area else 0.0

    def _warn_collapse(self, report: TierReport) -> None:
        """Multi-res degrading into plain `num_repeats` is invisible otherwise: it costs the same
        VRAM, disk and wall-clock while producing no extra resolution. Say so."""
        if len(report.tiers) < 2 or not report.n_sources:
            return
        import warnings

        for tier in report.tiers:
            frac = report.collapsed_per_tier[tier] / report.n_sources
            if frac >= 0.01:
                warnings.warn(
                    f"tier {tier} exceeds the native area of {frac * 100:.1f}% of your sources "
                    f"({report.collapsed_per_tier[tier]}/{report.n_sources}); those images "
                    f"duplicate a lower tier's bucket rather than gaining resolution"
                    + ("  -- tier_collapse='dedup', so they are skipped in that tier rather than "
                       "repeating the same bucket."
                       if self.config.tier_collapse == "dedup"
                       else "  -- tier_collapse='repeat', so they stay in that tier at the same "
                            "lower-res bucket.")
                    + " Lower the top tier, or check `cache_latents.py audit` for a ladder that "
                      "fits this dataset's size distribution.",
                    stacklevel=3,
                )

    def _scan_images(self, root: Path) -> None:
        files = sorted(
            p for p in root.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS and not is_keymask(p)
        )
        if not files:
            raise ValueError(f"no images found in {root}")
        check_duplicate_image_stems(files, root)

        tiers = self.config.tiers
        min_px = self._min_source_pixels()
        per_tier = {t: 0 for t in tiers}
        collapsed = {t: 0 for t in tiers}
        dropped: list[str] = []
        missing_cache: list[tuple[str, tuple[int, int]]] = []
        missing_captions: list[str] = []

        for p in files:
            w, h = read_image_size(p)

            if min_px and w * h < min_px:
                dropped.append(p.name)
                continue

            if not self.config.allow_missing_captions and not has_caption_file(
                p, allow_nl_only=self._allow_nl_only
            ):
                missing_captions.append(p.name)

            for t in self._collapsed_tiers(w, h):
                collapsed[t] += 1

            tags = nl = None
            for tier, bucket in self._tier_buckets(w, h):
                cpath = cache_path(p, bucket, model_family=self.model_family)
                if self.require_cache and not cpath.exists():
                    missing_cache.append((p.name, bucket))
                    continue
                if tags is None:
                    tags, nl = self._read_captions(p)
                per_tier[tier] += 1
                self.entries.append(
                    ImageEntry(
                        path=p, latent_path=cpath, bucket=bucket,
                        tags=tags, nl=nl, resolution=tier, source_size=(w, h),
                        source_key=p.stem,
                    )
                )

        if missing_cache:
            shown = ", ".join(f"{n} @ {b[0]}x{b[1]}" for n, b in missing_cache[:4])
            family_hint = " with --model-family anima" if self.model_family == "anima" else ""
            raise RuntimeError(
                f"{len(missing_cache)} (image, bucket) pair(s) have no cached latent (e.g. "
                f"{shown}). Run latent caching{family_hint} for every tier "
                f"({' '.join(str(t) for t in tiers)}) first."
            )
        if missing_captions:
            if self._require_captions:
                raise RuntimeError(
                    f"{len(missing_captions)} image(s) in {root} have no .txt caption "
                    f"(e.g. {missing_captions[:5]}). Add captions or set "
                    f"dataset.allow_missing_captions = true to train them with an empty caption."
                )
            import warnings
            warnings.warn(
                f"{len(missing_captions)} image(s) in {root} have no .txt caption "
                f"(e.g. {missing_captions[:5]}); they will train with an empty caption unless "
                f"captions are added.",
                UserWarning,
                stacklevel=3,
            )

        self.tier_report = TierReport(
            tiers=tiers, entries_per_tier=per_tier, collapsed_per_tier=collapsed,
            dropped_small=dropped, n_sources=len(files),
        )
        self._warn_collapse(self.tier_report)

    def bucket_of(self, index: int) -> tuple[int, int]:
        return self.entries[index].bucket

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int | tuple) -> dict:
        # The sampler yields (index, epoch) so the caption RNG can be seeded from the sample
        # itself. Deriving it from global `random` would be wrong twice over: forked DataLoader
        # workers inherit the parent's RNG state, and every DDP rank forks from the same seed --
        # so ranks would draw *identical* tag shuffles and dropouts. That silently collapses
        # caption diversity instead of failing, which is why it is seeded explicitly here.
        phase = canvas = occurrence = None
        if isinstance(index, tuple):
            index, epoch, phase, canvas, occurrence = (index + (None,) * 4)[:5]
        else:
            index, epoch = index, 0
        e = self.entries[index]
        rng = random.Random(_mix(self.caption_seed, epoch, index) if occurrence is None
                            else _mix(self.caption_seed, epoch, index, occurrence))

        if canvas is not None:
            return self._texture_sample(e, canvas, rng)

        if hasattr(self, "caption_variation_cache"):
            visit = None
            if self.weighted and occurrence is not None:
                _, local_epoch = divmod(epoch, 1000003)
                visit = self._weighted_prior_visits(index, local_epoch) + occurrence
            caption = self.caption_variation_cache.caption(index, epoch, occurrence, visit=visit)
        else:
            caption = build_caption(e.tags, e.nl, self.config.caption, rng, e.moss)
        sample = {"caption": caption, "bucket": e.bucket, "path": str(e.path)}
        if e.keymasks:
            sample["keymasks"] = e.keymasks
        if self.masked:
            # An entry from an unmasked subset still carries a uniform mask, so every sample of a
            # masked dataset has the key `collate` stacks.
            sample["mask"] = (e.mask if e.mask is not None else
                              torch.ones(1, e.bucket[1] // self.latent_scale, e.bucket[0] // self.latent_scale))

        if self.encode_on_the_fly:
            # Crop through the same helper the cacher uses, and against this entry's *own* tier's
            # bucket manager -- otherwise a multi-tier run would re-derive one bucket for every
            # tier and silently break the sampler's bucket-homogeneity guarantee.
            img, _ = load_and_crop(e.path, self.bucket_managers[e.resolution])
            sample["pixels"] = image_to_tensor(img).squeeze(0)  # (3, 1, H, W) in [-1, 1]
        else:
            sample["latents"] = load_cached_latent(e.latent_path, model_family=self.model_family)
        return sample


    def _texture_sample(self, e: ImageEntry, canvas: tuple[int, int], rng: random.Random) -> dict:
        """A canvas-sized crop chosen by detail content, plus its feathered loss mask.

        Always encodes live -- the crop is chosen per step from image content, so no cache can
        express it. That is the entire reason `source = "encode"` exists.
        """
        from .texture import crop_canvas, feather_mask

        img = open_rgb_image(e.path)
        crop, valid = crop_canvas(img, canvas, self.texture_cfg, rng)
        if crop is None:
            raise ValueError(
                f"{e.path}: image {img.size[0]}x{img.size[1]} is smaller than texture canvas "
                f"{canvas[0]}x{canvas[1]} under texture.oversize='skip'"
            )

        cw, ch = canvas
        scale = self.latent_scale
        mask = feather_mask(ch // scale, cw // scale, self.texture_cfg, rng)
        if valid is not None and self.texture_cfg.mask_padding:
            # Invented pixels stay in the forward pass as context but carry no target. Reduced to
            # latent resolution by AREA (mean over each cell block), not by sampling, so a latent
            # cell that is half padding is weighted 0.5 rather than being all-or-nothing on
            # whichever pixel a nearest-neighbour resize happened to land on.
            v = torch.from_numpy(valid).view(ch // scale, scale, cw // scale, scale).mean(dim=(1, 3))
            mask = mask * v
        return {
            # Trigger only, never the image's tags -- see TextureConfig.trigger for why this is
            # load-bearing rather than a convenience.
            "caption": self.texture_cfg.trigger,
            "bucket": canvas,
            "path": str(e.path),
            "pixels": image_to_tensor(crop).squeeze(0),
            "mask": mask,
        }


def collate(batch: list[dict]) -> dict:
    buckets = {b["bucket"] for b in batch}
    if len(buckets) != 1:
        raise RuntimeError(f"batch mixes buckets {buckets}; the sampler must group by bucket")
    key = "pixels" if "pixels" in batch[0] else "latents"
    out = {
        key: torch.stack([b[key] for b in batch]),
        "captions": [b["caption"] for b in batch],
        "bucket": batch[0]["bucket"],
        "paths": [b["path"] for b in batch],
    }
    if "mask" in batch[0]:
        out["mask"] = torch.stack([b["mask"] for b in batch])
    if any("keymasks" in b for b in batch):
        out["keymasks"] = [b.get("keymasks", {}) for b in batch]
    return out


class BucketBatchSampler(Sampler[list[int]]):
    """Yields batches whose members all share a bucket.

    `batch_size` is an int, or a map keyed by **resolution tier** -- the values in
    `dataset.resolutions` (or the single `dataset.resolution`), matched exactly:

        resolutions = [768, 1024, 1280]
        batch_size  = { 768 = 16, 1024 = 12, 1280 = 8 }

    Keyed on the tier, not on the bucket's longest side, because the tier is what predicts cost and
    the longest side is not. Bucketing targets a constant *area*, so `tier^2 / 256` is an exact
    upper bound on a tier's token count (measured on a mixed set: tiers 768/1024/1280 top out at exactly
    2304/4096/6400 tokens) while the longest side ranges overlap almost completely across tiers --
    704-1280 at tier 768 against 768-1792 at tier 1024. Sorting by longest side therefore sorts by
    something that is not the cost.

    This used to be a threshold lookup on `max(bucket)`, where each key was a floor covering
    everything up to the next one. That reads like a label and behaves like a range: `{512: 32,
    1024: 12}` silently gave a 960x960 bucket 32 images -- 2.4x the load of the 1024x1024 bucket
    next to it, and an OOM several minutes into a run. Exact tier matching cannot express that, and
    `load_config` rejects a key that is not a declared tier.

    A bucket can host more than one tier (two different sources can land on the same bucket from
    different tiers). Cost depends only on the bucket, so any of their sizes would do; the largest
    tier present wins, which is the smaller batch and therefore the safe direction.

    **This sampler is rank-agnostic on purpose.** `accelerator.prepare(dataloader)` wraps the batch
    sampler in Accelerate's `BatchSamplerShard`, which hands whole batches to each rank round-robin
    and pads with `even_batches` so ranks stay in lockstep. Because it distributes *whole* batches
    it preserves bucket homogeneity, so there is nothing for us to add. Sharding here as well would
    shard twice -- each rank would see roughly 1/world_size^2 of the data, which shows up only as a
    quietly reduced step count rather than an error.
    """

    def __init__(
        self,
        dataset: MageFlowDataset,
        batch_size: int | dict[int, int],
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        if isinstance(batch_size, dict):
            if not batch_size:
                raise ValueError("batch_size mapping must not be empty")
            for k, v in batch_size.items():
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                    raise ValueError(f"batch_size[{k!r}] must be a positive integer, got {v!r}")
            self._by_tier = dict(batch_size)
            self._flat = None
        else:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
                raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
            self._by_tier = None
            self._flat = int(batch_size)

        # `bucket_indices` stays keyed by bucket alone: it is what the trainer reads to size
        # `use_quantized_matmul` and to report the bucket table, and both want the whole dataset.
        # `_groups` is the finer split that batching uses.
        self.bucket_indices: dict[tuple[int, int], list[int]] = {}
        self._groups: dict[tuple[tuple[int, int], bool], list[int]] = {}
        self._bucket_tier: dict[tuple[int, int], int] = {}
        for i in range(len(dataset)):
            e = dataset.entries[i]
            bucket = e.bucket
            self.bucket_indices.setdefault(bucket, []).append(i)
            self._groups.setdefault((bucket, e.texture_ok), []).append(i)
            self._bucket_tier[bucket] = max(self._bucket_tier.get(bucket, 0), e.resolution)

    def batch_size_for(self, bucket: tuple[int, int]) -> int:
        if self._flat is not None:
            return self._flat
        tier = self._bucket_tier.get(bucket, 0)
        if tier in self._by_tier:
            return self._by_tier[tier]
        # Unreachable through `load_config`, which requires the keys to be exactly the declared
        # tiers. Falling back to the smallest configured size keeps a hand-built sampler safe
        # rather than silently generous.
        return min(self._by_tier.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def _split_by_texture(self) -> bool:
        """Only split buckets by `texture_ok` when a texture curriculum phase is actually configured."""
        curriculum = getattr(self, "curriculum", None)
        if curriculum is None:
            return False
        phases = getattr(curriculum, "phases", None) or ()
        return any(getattr(p, "mode", "fullres") == "texture" for p in phases)

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        # Split by (bucket, texture eligibility) only when texture phases are active; otherwise
        # keeping a bucket unified prevents small `texture=false` regularization subsets from being
        # isolated into tiny batches that receive full optimizer updates.
        split_texture = self._split_by_texture
        if getattr(self.dataset, 'weighted', False):
            groups = {}
            for i in self.dataset.epoch_indices(self.epoch):
                e = self.dataset.entries[i]
                key = (e.bucket, e.texture_ok) if split_texture else (e.bucket, True)
                groups.setdefault(key, []).append(i)
        elif split_texture:
            groups = self._groups
        else:
            groups = {(bucket, True): indices for bucket, indices in self.bucket_indices.items()}
        for (bucket, _), indices in groups.items():
            indices = list(indices)
            if self.shuffle:
                rng.shuffle(indices)
            bs = self.batch_size_for(bucket)
            for i in range(0, len(indices), bs):
                chunk = indices[i : i + bs]
                if len(chunk) < bs and self.drop_last:
                    continue
                batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)  # decorrelate bucket order across the epoch

        # No rank sharding and no truncation: Accelerate does both. A trailing partial
        # accumulation group is fine -- Accelerate forces a gradient sync at end_of_dataloader
        # (`Accelerator._do_sync`), so the remainder steps and no sample is dropped. This is the
        # same behaviour sd-scripts relies on.
        return batches

    def set_curriculum(self, curriculum, total_epochs: int, texture=None, *,
                       total_steps: int | None = None, gradient_accumulation_steps: int = 1,
                       num_processes: int = 1) -> None:
        """Let the sampler resolve the curriculum phase for each batch it emits.

        The phase has to reach `__getitem__`, and `__getitem__` runs in forked workers that
        prefetch ahead -- so setting a flag on the dataset from the training loop would arrive
        late by however deep the prefetch queue is (8 workers x prefetch 2 is ~16 batches, about 4
        optimizer steps at accum 4, against 5%-of-run phases only ~21 steps long). Resolving here
        instead uses the optimizer-step ordinal, with the same total-step budget as the trainer.
        Accumulation groups share a phase, including a partial group at the end of an epoch.
        An explicit max_steps must override the epoch-derived budget for BOTH crop selection and
        timestep/LR selection. Texture curricula remain single-GPU by default.
        """
        from .texture import TextureConfig
        self.curriculum = curriculum
        self.total_epochs = max(1, total_epochs)
        self.texture = texture or TextureConfig()
        self.curriculum_batches_per_step = max(1, gradient_accumulation_steps * num_processes)
        batches = len(self._batches())
        self.curriculum_steps_per_epoch = (
            batches + self.curriculum_batches_per_step - 1) // self.curriculum_batches_per_step
        self.curriculum_total_steps = max(
            1, total_steps if total_steps is not None else self.curriculum_steps_per_epoch * self.total_epochs)
        if (
            hasattr(self, "dataset")
            and self._split_by_texture
            and getattr(self.texture, "oversize", "pad") == "skip"
        ):
            actual = len(self._planned_batches())
            self.curriculum_steps_per_epoch = (
                actual + self.curriculum_batches_per_step - 1
            ) // self.curriculum_batches_per_step
            if total_steps is None:
                self.curriculum_total_steps = max(
                    1, self.curriculum_steps_per_epoch * self.total_epochs
                )

    def _phase_for(self, batch_ordinal: int) -> object | None:
        if not getattr(self, "curriculum", None):
            return None
        step = (self.epoch_step_offsets[self.epoch] if hasattr(self, 'epoch_step_offsets')
                else self.epoch * self.curriculum_steps_per_epoch)
        step = (step
                + batch_ordinal // self.curriculum_batches_per_step)
        return self.curriculum.resolve(step / self.curriculum_total_steps)

    def _planned_batches(self) -> list[tuple[list[int], object | None, tuple[int, int] | None]]:
        """Deterministic list of `(batch_indices, phase, canvas)` for the current epoch.

        Shared by `__len__()` and `__iter__()` so `texture.oversize == "skip"` filtering and empty-
        batch drops always keep `len(sampler) == len(list(sampler))` and align `_phase_for` with
        emitted batch ordinals.
        """
        rng = random.Random(self.seed + self.epoch)
        planned: list[tuple[list[int], object | None, tuple[int, int] | None]] = []
        raw_batches = self._batches()
        skip_mode = (
            self._split_by_texture
            and getattr(getattr(self, "texture", None), "oversize", "pad") == "skip"
        )
        for batch in raw_batches:
            if not batch:
                continue
            emitted_ordinal = len(planned)
            phase = self._phase_for(emitted_ordinal)
            canvas = None
            # `_batches` guarantees the batch is homogeneous in `texture_ok` when texture phases
            # are configured, so member 0 speaks for all of them. A `texture = false` subset
            # therefore stays fullres -- captions intact -- no matter what the curriculum says.
            if (phase is not None and getattr(phase, "mode", "fullres") == "texture"
                    and self.dataset.entries[batch[0]].texture_ok):
                if skip_mode:
                    batch, canvas = self._select_skip_canvas(batch, rng)
                    if not batch:
                        continue
                else:
                    canvas = self._choose_canvas(batch, rng)
            planned.append((batch, phase, canvas))
        return planned

    def __iter__(self):
        # (index, epoch, phase, canvas): the dataset needs the epoch to seed its caption RNG, the
        # phase to know whether this is a texture crop, and the canvas so every sample in the
        # batch is the same shape. The canvas is drawn *here*, once per batch, for that reason --
        # drawing it per sample would produce a batch that cannot be stacked.
        visits = {}
        weighted = getattr(self.dataset, "weighted", False)
        for batch, phase, canvas in self._planned_batches():
            if weighted:
                samples = []
                for i in batch:
                    occurrence = visits.get(i, 0)
                    visits[i] = occurrence + 1
                    samples.append((i, self.epoch, phase, canvas, occurrence))
                yield samples
            else:
                yield [(i, self.epoch, phase, canvas) for i in batch]

    def _entry_fits_canvas(self, index: int, canvas: tuple[int, int]) -> bool:
        w, h = self.dataset.entries[index].source_size
        return (w, h) == (0, 0) or (w >= canvas[0] and h >= canvas[1])

    def _select_skip_canvas(
        self, batch: list[int], rng: random.Random
    ) -> tuple[list[int], tuple[int, int] | None]:
        """Honor `texture.oversize == 'skip'` by excluding undersized entries for the chosen canvas."""
        canvases = self.texture.canvases
        if not getattr(self.texture, "fit_aware", True):
            canvas = rng.choice(canvases)
            kept = [i for i in batch if self._entry_fits_canvas(i, canvas)]
            return kept, canvas
        eligible = [i for i in batch if any(self._entry_fits_canvas(i, c) for c in canvases)]
        if not eligible:
            return [], None
        sizes = [self.dataset.entries[i].source_size for i in eligible]
        if any(s == (0, 0) for s in sizes):
            canvas = rng.choice(canvases)
            return [i for i in eligible if self._entry_fits_canvas(i, canvas)], canvas
        w, h = min(s[0] for s in sizes), min(s[1] for s in sizes)
        fits_all = fitting_canvases((w, h), canvases)
        if fits_all:
            return eligible, rng.choice(fits_all)
        counts = [sum(1 for i in eligible if self._entry_fits_canvas(i, c)) for c in canvases]
        best_count = max(counts)
        if best_count <= 0:
            return [], None
        best_canvases = [c for c, cnt in zip(canvases, counts) if cnt == best_count]
        canvas = rng.choice(best_canvases)
        return [i for i in eligible if self._entry_fits_canvas(i, canvas)], canvas

    def _choose_canvas(self, batch: list[int], rng: random.Random) -> tuple[int, int]:
        """Pick the batch's canvas -- from those every image in it can hold, when possible.

        Drawing blind and forcing the fit is what makes padding common (56% of draws on one texture set);
        drawing from what fits makes it rare (1%), without upscaling anything. The choice is per
        BATCH, not per sample, because the batch has to stack -- so a larger batch has fewer
        canvases available to it, and at some size the intersection empties and this degrades to
        the blind draw. That is a real cost of batching in texture mode, and it degrades smoothly
        rather than failing.
        """
        canvases = self.texture.canvases
        if not getattr(self.texture, "fit_aware", True):
            return rng.choice(canvases)
        sizes = [self.dataset.entries[i].source_size for i in batch]
        if any(s == (0, 0) for s in sizes):
            return rng.choice(canvases)          # unknown source size: cannot reason about fit
        w, h = min(s[0] for s in sizes), min(s[1] for s in sizes)
        fits = fitting_canvases((w, h), canvases)
        # No canvas fits every image: fall back to the blind draw and let the crop cascade handle
        # it. Choosing the "least bad" canvas here instead would quietly bias the aspect mix toward
        # whatever the smallest image in the batch happens to be.
        return rng.choice(fits or canvases)

    def __len__(self) -> int:
        if (
            self._split_by_texture
            and getattr(getattr(self, "texture", None), "oversize", "pad") == "skip"
        ):
            return len(self._planned_batches())
        return len(self._batches())
