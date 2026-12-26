"""Latent caching and cache auditing.

    python -m trainer.tools.cache_latents cache /path/to/dataset --resolution 1024
    python -m trainer.tools.cache_latents audit /path/to/dataset

Caching is a prerequisite for training: the dataset layer reads latents, never images. It is also
where bucket assignment is frozen, so a change to `resolution` / `bucket_reso_steps` /
`bucket_no_upscale` invalidates the cache and needs a re-run.

`audit` exists because of the latents-only workflow. Deleting source images is irreversible, and
the two ways to lose data silently are an image with no cache and a cache with no caption. It
reports both and refuses to bless the directory unless neither exists.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

from ..training.config import DEFAULT_MODEL_PATH
from ..data.bucket import verify_max_resolution
from ..data.cache import (
    ANIMA_CACHE_SUFFIX,
    CACHE_SUFFIX,
    LatentCacher,
    audit_cache,
    cache_path,
    check_duplicate_image_stems,
    find_cached_latents,
    latent_spec,
    read_image_size,
    supports_cuda_bf16,
)
from ..data.cache_provenance import resolve_cache_model_family, vae_identity
from ..data.caption import has_caption_file, nl_caption_path
from ..data.dataset import IMAGE_EXTENSIONS, DatasetConfig
from ..data.masks import is_keymask


_AUTO_TILING_VRAM_BYTES = int(16.5 * (1024 ** 3))


def _should_enable_vae_tiling(mode: str, device: str | torch.device) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    if mode != "auto":
        raise ValueError(f"--tiling must be 'auto', 'on', or 'off', got {mode!r}")
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total_bytes = int(torch.cuda.get_device_properties(idx).total_memory)
        return total_bytes <= _AUTO_TILING_VRAM_BYTES
    except Exception:
        return False


def _configure_vae_tiling(vae, mode: str, device: str | torch.device) -> bool:
    if not _should_enable_vae_tiling(mode, device):
        return False
    enabled = False
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
        enabled = True
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
        enabled = True
    return enabled


def _images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.iterdir()
        if (
            p.suffix.lower() in IMAGE_EXTENSIONS
            and not is_keymask(p)
            and not p.name.endswith(CACHE_SUFFIX)
            and not p.name.endswith(ANIMA_CACHE_SUFFIX)
        )
    )


def captions_optional(cfg) -> bool:
    """Whether this config trains images that have no `.txt` caption. Slider steps never read
    dataset captions, so a slider dataset needs none."""
    return bool(cfg.dataset.allow_missing_captions or cfg.slider.enabled)


def config_cache_commands(args):
    """Use the config's exact subset paths and bucket/VAE settings."""
    from ..training.config import load_config
    cfg = load_config(args.config)
    commands = []
    subsets = cfg.dataset.active_subsets()
    if not subsets:
        raise ValueError('Dataset weighting produces an empty dataset')
    for subset in subsets:
        command = [sys.executable, "-u", "-m", "trainer.tools.cache_latents", "cache", subset.path,
                   "--model-path", cfg.train.model_path, "--model-family", cfg.train.model_family,
                   "--resolution", *map(str, args.resolution or cfg.dataset.tiers),
                   "--min-bucket-reso", str(cfg.dataset.min_bucket_reso),
                   "--max-bucket-reso", str(cfg.dataset.max_bucket_reso),
                   "--bucket-reso-steps", str(cfg.dataset.bucket_reso_steps),
                   "--batch-size", str(args.batch_size),
                   "--cache-validation", cfg.dataset.cache_validation]
        if cfg.train.vae_path:
            command += ["--vae-path", cfg.train.vae_path]
        if cfg.train.flux2_vae:
            command.append("--flux2-vae")
        if not cfg.dataset.bucket_no_upscale:
            command.append("--upscale")
        if cfg.dataset.multires_training:
            command.append("--multires")
        if args.devices:
            command += ["--devices", args.devices]
        tiling = getattr(args, "tiling", "auto")
        if tiling != "auto":
            command += ["--tiling", tiling]
        for flag in ("overwrite", "dry_run"):
            if getattr(args, flag):
                command.append("--" + flag.replace("_", "-"))
        if args.allow_missing_captions or captions_optional(cfg):
            command.append("--allow-missing-captions")
        if cfg.dataset.caption.allows_nl_only:
            command.append("--allow-nl-only")
        commands.append(command)
    return commands


def cmd_cache_config(args):
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    commands = config_cache_commands(args)
    for i, command in enumerate(commands, 1):
        print(f"\nCaching subset {i}/{len(commands)}: {command[5]}", flush=True)
        result = subprocess.run(
            command, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        if result.returncode:
            return result.returncode
    return 0


def cmd_cache(args) -> int:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    devices = [d.strip() for d in (args.devices or "").split(",") if d.strip()]
    if len(devices) > 1 and args.num_shards == 1:
        # One coordinator spawns one independent encoder per selected physical GPU.
        # Each child gets a disjoint round-robin image shard, so no cache files race.
        base = list(sys.argv[1:])
        at = base.index("--devices")
        del base[at:at + 2]
        children = []
        for rank, gpu in enumerate(devices):
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = gpu
            command = [sys.executable, "-u", "-m", "trainer.tools.cache_latents", *base,
                       "--shard-index", str(rank), "--num-shards", str(len(devices))]
            children.append(subprocess.Popen(
                command, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            ))
        statuses = [child.wait() for child in children]
        return 0 if all(status == 0 for status in statuses) else 1
    root = Path(args.path)
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 1

    family = resolve_cache_model_family(
        getattr(args, "model_path", None),
        getattr(args, "vae_path", None),
        getattr(args, "model_family", "auto"),
    )
    is_anima = family == "anima"
    if is_anima and getattr(args, "flux2_vae", False):
        raise ValueError("Cannot combine --flux2-vae with Anima Wan2.1 / Qwen-Image VAE")

    files = _images(root)
    if not files:
        if find_cached_latents(root, model_family=family):
            # Latents-only folder (images deleted after caching). Nothing to encode, and failing
            # here would stop the GUI's cache-before-train step for a dataset that can train.
            print(f"no images in {root}, only cached latents: nothing to cache")
            return 0
        print(f"no images in {root}")
        return 1
    check_duplicate_image_stems(files, root)

    tiers = sorted(set(args.resolution))
    cfg = DatasetConfig(
        path=str(root),
        resolutions=tiers,
        min_bucket_reso=args.min_bucket_reso,
        max_bucket_reso=args.max_bucket_reso,
        bucket_reso_steps=args.bucket_reso_steps,
        bucket_no_upscale=not args.upscale,
        multires_training=args.multires,
    )
    managers = cfg.build_bucket_managers()

    plan: dict[Path, list[tuple[int, tuple[int, int]]]] = {}
    sizes: dict[Path, tuple[int, int]] = {}
    collapsed = {t: 0 for t in tiers}
    for p in files:
        sizes[p] = read_image_size(p)
        seen, keep = set(), []
        for t in tiers:
            b = managers[t].select_bucket(*sizes[p])[0]
            if b in seen:
                collapsed[t] += 1
                continue
            seen.add(b)
            keep.append((t, b))
        plan[p] = keep
    verify_max_resolution({b for v in plan.values() for _, b in v})

    latent_ch, latent_scale = latent_spec(family)
    family_note = f" ({family}, suffix={ANIMA_CACHE_SUFFIX})" if is_anima else ""
    print(f"\n{len(files)} images x {len(tiers)} tier(s) -> "
          f"{sum(len(v) for v in plan.values())} cache files{family_note}")
    for t in tiers:
        bs = [b for v in plan.values() for tt, b in v if tt == t]
        mb = sum(latent_ch * 4 * (b[0] // latent_scale) * (b[1] // latent_scale) for b in bs) / 1e6
        note = f", {collapsed[t]} collapsed onto a lower tier" if collapsed[t] else ""
        print(f"  tier {t:>5}: {len(bs):>5} images, {len(set(bs)):>4} buckets, ~{mb:>7.0f} MB{note}")

    counts: dict[tuple[int, int], int] = {}
    for v in plan.values():
        for _, b in v:
            counts[b] = counts.get(b, 0) + 1
    print(f"\n{len(counts)} distinct buckets overall")
    for b, n in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {b[0]:>5}x{b[1]:<5} {n:>5}")
    if len(counts) > 12:
        print(f"  ... {len(counts) - 12} more")

    allow_nl_only = getattr(args, "allow_nl_only", False)
    missing_caption = [p.name for p in files if not has_caption_file(p, allow_nl_only=allow_nl_only)]
    if missing_caption and not args.allow_missing_captions:
        print(f"\n{len(missing_caption)} images have no .txt caption "
              f"(e.g. {missing_caption[:3]}). Stopping, since a missing caption is usually a "
              f"mistake.")
        if not allow_nl_only and any(nl_caption_path(root / name) for name in missing_caption):
            print("Found _nl.txt or .nl.txt prose. Select NL caption mode to train on prose alone. "
                  "A tags-only draw needs a matching <stem>.txt file.")
        print("Re-run with --allow-missing-captions (GUI: Dataset > Allow missing captions, or "
              "dataset.allow_missing_captions = true) to cache them anyway; they then train with "
              "an empty caption.")
        return 1
    if missing_caption:
        print(f"\n{len(missing_caption)} images have no .txt caption; caching them anyway "
              f"(--allow-missing-captions).")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    if args.num_shards > 1:
        files = files[args.shard_index::args.num_shards]
        plan = {path: plan[path] for path in files}
        print(f"\nshard {args.shard_index + 1}/{args.num_shards}: {len(files)} images on {args.device}")

    if is_anima:
        vae_source = args.vae_path
        if not vae_source:
            mp = Path(args.model_path) if args.model_path else None
            if mp is not None and mp.is_dir() and (mp / "vae").is_dir():
                vae_source = str(mp / "vae")
            else:
                raise ValueError(
                    "Anima latent caching requires --vae-path (e.g. qwen_image_vae.safetensors) "
                    "or a diffusers Anima directory containing vae/."
                )
        print(f"\nloading Anima Wan2.1 VAE from {vae_source}")
        from ..modeling.wan_vae_loader import load_wan_vae

        vae = load_wan_vae(vae_source, dtype=torch.float32)
        provenance = vae_identity(args.model_path, vae_source, family, flux2_vae=False)
        cacher = LatentCacher(
            vae,
            device=args.device,
            dtype=torch.float32,
            flux2_vae=False,
            provenance=provenance,
            cache_validation=args.cache_validation,
            model_family="anima",
        )
    else:
        from ..modeling.loader import load_components

        # A named FLUX.2 checkpoint is unambiguous. Keep the explicit switch for
        # generic filenames, but do not let a GUI/CLI wiring omission feed Flux
        # weights into MageVAE and fail several seconds after planning the cache.
        args.flux2_vae = family in ('flux3', 'moss_image') or bool(args.flux2_vae or "flux2" in Path(args.vae_path or "").name.lower())
        vae_label = "FLUX.2" if args.flux2_vae else "Mage"
        vae_dtype = (
            torch.float32
            if (args.flux2_vae or not supports_cuda_bf16(args.device))
            else torch.bfloat16
        )
        print(f"\nloading {vae_label} VAE from {args.vae_path or args.model_path}")
        components = load_components(
            args.model_path, dtype=vae_dtype,
            vae_path=args.vae_path,
            model_family=args.model_family,
            flux2_vae=args.flux2_vae,
            load_text_encoder=False, load_vae=True, load_tokenizers=False, load_transformer=False,
        )
        provenance = vae_identity(args.model_path, args.vae_path, family, args.flux2_vae)
        cacher = LatentCacher(
            components.vae,
            device=args.device,
            dtype=vae_dtype,
            flux2_vae=args.flux2_vae,
            provenance=provenance,
            cache_validation=args.cache_validation,
            model_family=family,
        )

    if _configure_vae_tiling(cacher.vae, getattr(args, "tiling", "auto"), args.device):
        print("VAE tiling/slicing enabled")

    work: dict[tuple[int, tuple[int, int]], list[Path]] = {}
    for path in files:
        for tier, bucket in plan[path]:
            work.setdefault((tier, bucket), []).append(path)
    total = sum(len(paths) for paths in work.values())
    done = skipped = seen = 0
    for (tier, bucket), paths in work.items():
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start:start + args.batch_size]
            pending = [
                path for path in batch
                if args.overwrite or not cache_path(path, bucket, model_family=family).exists()
            ]
            skipped += len(batch) - len(pending)
            if pending:
                written = cacher.cache_batch(pending, managers[tier], overwrite=args.overwrite)
                done += len(written)
            seen += len(batch)
            if seen % 25 < len(batch) or seen == total:
                print(f"  {seen}/{total} cache entries  cached {done}, skipped {skipped}", flush=True)

    print(f"\ncached {done}, skipped {skipped} (already present)")
    return 0


def _source_sizes(root: Path, model_family: str | None = None) -> list[tuple[int, int]]:
    """Source dimensions, from the images if present, else from the caches' `original_size`."""
    files = _images(root)
    if files:
        return [read_image_size(p) for p in files]

    from ..data.cache import parse_original_size, read_cache_metadata

    out = []
    for variants in find_cached_latents(root, model_family=model_family).values():
        sizes = set()
        for p, _ in variants:
            try:
                size = parse_original_size(read_cache_metadata(p))
            except Exception:
                continue
            if size:
                sizes.add(size)
        if len(sizes) == 1:
            out.append(next(iter(sizes)))
    return out


def _report_size_distribution(root: Path, steps: int, model_family: str | None = None) -> None:
    """Print the source-area distribution and propose a ladder.

    This is the number that decides whether multi-resolution does anything at all. With
    `bucket_no_upscale`, a tier above an image's native area yields the *same* bucket as the tier
    below it -- so a ladder sitting above the dataset's size distribution silently degrades into
    plain `num_repeats` at full VRAM, disk and wall-clock cost.
    """
    sizes = _source_sizes(root, model_family=model_family)
    if not sizes:
        return
    areas = sorted(w * h for w, h in sizes)

    def q(p: float) -> int:
        return areas[min(int(p * len(areas)), len(areas) - 1)]

    def side(area: int) -> int:
        return max(64, int(area ** 0.5) // steps * steps)

    print(f"\nsource-area distribution ({len(areas)} sources)")
    print("   pct     MP    tier at this source's own ceiling")
    for p in (0.01, 0.05, 0.10, 0.25, 0.50, 0.90):
        a = q(p)
        print(f"   p{int(p * 100):<4} {a / 1e6:>6.2f}   {side(a):>5}px")

    # Top rung at the p10 ceiling, so ~10% of sources collapse there. Lower rungs step *down*
    # geometrically rather than clustering under the top: every tier below an image's own ceiling
    # produces a genuinely different bucket, so spreading down is what buys real resolution
    # variation. Spacing is geometric because cost scales with area, not with side length.
    top = side(q(0.10))
    ladder = sorted({max(steps, side(int((top / 1.25 ** k) ** 2))) for k in range(3)})
    over = sum(1 for a in areas if a < ladder[-1] ** 2)
    print(f"\n   suggested ladder: resolutions = {ladder}")
    print(f"   -> {over}/{len(areas)} sources ({100 * over / len(areas):.1f}%) sit below the top "
          f"rung, so they collapse onto a lower tier there and simply get fewer repeats.")
    print("   Lower the top rung to shrink that; raise it to train higher at that cost.")


def cmd_audit(args) -> int:
    root = Path(args.path)
    model_path = getattr(args, "model_path", None)
    vae_path = getattr(args, "vae_path", None)
    raw_family = getattr(args, "model_family", "auto")
    family = resolve_cache_model_family(model_path, vae_path, raw_family)
    expected_prov = (
        vae_identity(model_path or "", vae_path, family)
        if (model_path or vae_path)
        else None
    )
    audit_family = family if (family == "anima" or raw_family not in (None, "auto")) else None
    report = audit_cache(
        root,
        IMAGE_EXTENSIONS,
        model_family=audit_family,
        expected_provenance=expected_prov,
        allow_nl_only=args.allow_nl_only,
    )

    header = f"\n{root} (anima: *{ANIMA_CACHE_SUFFIX})" if family == "anima" else f"\n{root}"
    print(header)
    print(f"  trainable (cache + caption)  {len(report.trainable)}")
    print(f"  cached but no caption        {len(report.missing_caption)}")
    print(f"  images with no cache         {len(report.uncached_images)}")
    print(f"  corrupt/unreadable caches    {len(report.corrupt_caches)}")
    print(f"  duplicate source stems       {len(report.duplicate_stems)}")
    print(f"  source hash mismatches       {len(report.mismatched_sources)}")
    print(f"  conflicting generations      {len(report.conflicting_generations)}")
    print(f"  unverified provenance        {len(report.unverified_provenance)}")
    print(f"  cached under >1 bucket       {len(report.multi_bucket)}")
    print(f"  cache size                   {report.total_cache_bytes / 1e6:.1f} MB")
    print(f"  image size                   {report.total_image_bytes / 1e6:.1f} MB")
    if report.total_cache_bytes:
        print(f"  ratio                        "
              f"{report.total_image_bytes / report.total_cache_bytes:.1f}x smaller")

    if not report.trainable and not report.corrupt_caches and not report.unverified_provenance:
        if family != "anima":
            other = find_cached_latents(root, model_family="anima")
            if other:
                n_other = sum(len(v) for v in other.values())
                print(f"\n  note: found {n_other} Anima (*{ANIMA_CACHE_SUFFIX}) cache file(s); "
                      f"pass --model-family anima to audit them.")
        else:
            other = find_cached_latents(root, model_family="moss_image")
            if other:
                n_other = sum(len(v) for v in other.values())
                print(f"\n  note: {n_other} non-Anima (*{CACHE_SUFFIX}) cache file(s) present "
                      f"and untouched by Anima audit.")

    for label, items in (
        ("no caption", report.missing_caption),
        ("no cache", report.uncached_images),
        ("corrupt cache", report.corrupt_caches),
        ("source hash mismatch", report.mismatched_sources),
        ("conflicting cache generations", report.conflicting_generations),
        ("unverified provenance", report.unverified_provenance),
    ):
        if items:
            print(f"\n  {label}: {items[:5]}{' ...' if len(items) > 5 else ''}")
    if report.duplicate_stems:
        shown = dict(list(report.duplicate_stems.items())[:5])
        print(f"\n  duplicate stems: {shown}")
    if report.multi_bucket:
        n = len(report.multi_bucket)
        widths = sorted({len(v) for v in report.multi_bucket.values()})
        print(f"\n  {n} stem(s) cached under multiple buckets ({widths} each), e.g. "
              f"{dict(list(report.multi_bucket.items())[:2])}")
        print("  Expected under multi-resolution -- each is one tier. Otherwise they are stale")
        print("  caches from an earlier config; the trainer ignores unmatched ones with a warning.")

    _report_size_distribution(root, args.bucket_reso_steps, model_family=audit_family)

    if report.safe_to_delete_images:
        print("\nSAFE to delete source images: every image is cached with readable verified float32")
        print("latents, consistent provenance, and a caption. Confirm all required resolution tiers")
        print("are cached; training then continues with source = \"latents\" (or \"auto\").")
        return 0

    print("\nNOT safe to delete source images -- the items listed above would be lost or remain unverified.")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Mage-Flow latent cache tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    cc = sub.add_parser("cache-config", help="cache every dataset subset from a training TOML")
    cc.add_argument("config")
    cc.add_argument("--resolution", type=int, nargs="+", help="Override config resolution tiers")
    cc.add_argument("--batch-size", type=int, default=1)
    cc.add_argument("--devices", default="", help="Physical GPU IDs, e.g. 0,1; batch size is per GPU")
    cc.add_argument(
        "--tiling",
        choices=("auto", "on", "off"),
        default="auto",
        help="VAE tiling/slicing during encoding (auto enables on <=16.5 GiB CUDA GPUs)",
    )
    cc.add_argument("--overwrite", action="store_true")
    cc.add_argument("--dry-run", action="store_true")
    cc.add_argument("--allow-missing-captions", action="store_true",
                    help="cache images without a .txt caption (implied by dataset.allow_missing_captions or [slider])")
    cc.set_defaults(func=cmd_cache_config)

    c = sub.add_parser("cache", help="encode images to cached latents")
    c.add_argument("path")
    c.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    c.add_argument(
        "--model-family",
        choices=["auto", "mage_flow", "flux3", "moss_image", "anima"],
        default="auto",
    )
    c.add_argument("--cache-validation", choices=("warn", "strict", "off"), default="warn")
    c.add_argument("--vae-path", help="Separate VAE .safetensors or directory (overrides --model-path)")
    c.add_argument("--flux2-vae", action="store_true", help="Experimental: encode with FLUX.2 VAE, pack 32c/8x to 128c/16x, and apply vae_bn normalization")
    c.add_argument("--resolution", type=int, nargs="+", default=[1024],
                   help="AREA budget(s), not side lengths. Several values cache every image at "
                        "every tier, which is what dataset.resolutions then trains on.")
    c.add_argument("--min-bucket-reso", type=int, default=256)
    c.add_argument("--max-bucket-reso", type=int, default=4096,
                   help="PER-SIDE cap (default: 4096); resolution controls the pixel-area budget separately")
    c.add_argument("--bucket-reso-steps", type=int, default=64)
    c.add_argument("--upscale", action="store_true", help="allow upscaling small images")
    c.add_argument("--multires", action="store_true", help="area tie-break between buckets")
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--allow-missing-captions", action="store_true",
                   help="cache images without a .txt caption; they train with an empty caption")
    c.add_argument("--dry-run", action="store_true",
                   help="report the bucket plan and cache size, write nothing")
    c.add_argument("--device", default="cuda")
    c.add_argument(
        "--tiling",
        choices=("auto", "on", "off"),
        default="auto",
        help="VAE tiling/slicing during encoding (auto enables on <=16.5 GiB CUDA GPUs)",
    )
    c.add_argument("--batch-size", type=int, default=1, help="Images per VAE encode within one resolved bucket")
    c.add_argument("--devices", default="", help="Comma-separated physical GPU IDs; launches one cache shard per GPU")
    c.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    c.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    c.set_defaults(func=cmd_cache)

    a = sub.add_parser("audit", help="check a directory before deleting its images")
    a.add_argument("path")
    a.add_argument("--model-path", default=None)
    a.add_argument(
        "--model-family",
        choices=["auto", "mage_flow", "flux3", "moss_image", "anima"],
        default="auto",
    )
    a.add_argument(
        "--vae-path",
        default=None,
        help="Optional VAE path for model-family auto-detection and provenance verification",
    )
    a.add_argument("--bucket-reso-steps", type=int, default=64)
    a.set_defaults(func=cmd_audit)

    for parser in (c, a):
        parser.add_argument("--allow-nl-only", action="store_true",
                            help="accept _nl.txt or .nl.txt alone for natural-language training")

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
