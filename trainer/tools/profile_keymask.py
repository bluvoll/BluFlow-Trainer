"""Frozen MOSS localization probe. See docs/keymask.md for the profiling stages."""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

GROUPS = {
    "hat": ["hat"],
    "glasses": ["glasses"],
    "ears": ["animal ears"],
    "eyes": ["red eyes", "blue eyes"],
    "hair": ["red hair", "blue hair", "black hair", "white hair"],
}
SIGMAS = (0.15, 0.35, 0.55, 0.75, 0.95)


def sample(root, seed, count):
    from trainer.data.caption import split_tags
    from trainer.data.dataset import IMAGE_EXTENSIONS
    from trainer.data.masks import is_keymask

    pool = {}
    for image in sorted(root.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTENSIONS or is_keymask(image):
            continue
        tags = image.with_suffix(".txt")
        if not tags.is_file():
            continue
        caption = tags.read_text(encoding="utf-8-sig").strip()
        names = set(split_tags(caption.lower()))
        if "solo" in names and not names.intersection(
            {
                "nude",
                "nsfw",
                "nipples",
                "explicit",
                "sex",
                "panties",
                "underwear",
                "bikini",
            }
        ):
            pool[image] = (names, caption)
    rng = random.Random(seed)
    rows = []
    for group, tags in GROUPS.items():
        for i in range(count):
            tag = tags[i % len(tags)]
            options = [p for p, (names, _) in pool.items() if tag in names]
            if not options:
                raise ValueError(f"Insufficient unique solo examples for {tag}")
            path = rng.choice(options)
            _, caption = pool.pop(path)
            sidecar = path.with_name(path.name + ".enrich.json")
            if sidecar.is_file():
                data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                if tag not in [x.lower() for x in data["txt"]["data"]["tags"]]:
                    raise ValueError(f"{path.name}: JSON and caption disagree on {tag}")
            rows.append(
                {"image": path.name, "tag": tag, "caption": caption, "group": group}
            )
    return rows


def prepare(args, cfg):
    from accelerate import cpu_offload

    from trainer.data.bucket import BucketManager
    from trainer.data.cache import LatentCacher, load_and_crop
    from trainer.modeling.loader import (
        encode_prompts,
        load_components,
        model_load_kwargs,
    )

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = sample(args.dataset, args.seed, args.count)
    res = args.resolution
    manager = BucketManager(False, (res, res), 256, 2 * res, 32)
    manager.make_buckets()
    for i, row in enumerate(rows):
        img, meta = load_and_crop(args.dataset / row["image"], manager)
        img.save(out / f"{i}.png")
        row["size"] = meta["bucket"]
    settings = model_load_kwargs(cfg.train)
    manifest = {
        "rows": rows,
        "seed": args.seed,
        "model": settings,
        "resolution": res,
        "max_tokens": cfg.train.max_text_tokens,
        "sigmas": SIGMAS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Encoding crops", flush=True)
    vae = load_components(
        cfg.train.model_path,
        load_transformer=False,
        load_text_encoder=False,
        load_tokenizers=False,
        **settings,
    ).vae
    cacher = LatentCacher(vae, "cuda", flux2_vae=True)
    for i in range(len(rows)):
        with Image.open(out / f"{i}.png") as img:
            torch.save(cacher.encode(img).cpu(), out / f"{i}.latent.pt")
    del vae, cacher
    gc.collect()
    torch.cuda.empty_cache()
    print("Loading text encoder", flush=True)
    components = load_components(
        cfg.train.model_path, load_transformer=False, load_vae=False, **settings
    )
    # Keep the Qwen model in host memory and stream weights for small VRAM budgets.
    cpu_offload(components.text_encoder, execution_device=torch.device("cuda:0"))
    for i, row in enumerate(rows):
        for kind in ("tag", "caption"):
            context = encode_prompts(
                components, [row[kind]], "cuda", cfg.train.max_text_tokens
            )
            torch.save(tuple(x.cpu() for x in context), out / f"{i}.{kind}.pt")
        print(f"Encoded {i + 1}/{len(rows)}", flush=True)


class Probe:
    """One unpadded image per call. Full softmax is a diagnostic only."""

    def __init__(self, n, ids, device):
        self.n = n
        self.keys = torch.tensor(ids, device=device) + n
        self.maps = []

    def __call__(self, q, k):
        q, k = q[0, :, : self.n], k[0]
        scale = q.shape[-1] ** -0.5
        keys = k.index_select(1, self.keys)
        raw = (q @ keys.transpose(-1, -2)).float().mean(-1) * scale
        reference = []
        for chunk in q.split(256, dim=1):
            scores = (chunk @ k.transpose(-1, -2)).float() * scale
            reference.append(scores.softmax(-1).index_select(-1, self.keys).mean(-1))
        self.maps.append(torch.stack((raw, torch.cat(reference, 1))))
        return raw.new_zeros(())


@torch.no_grad()
def profile(args, cfg):
    from trainer.data.keymasks import PhraseMatcher
    from trainer.modeling.loader import load_components, model_load_kwargs
    from trainer.training.quant import QuantConfig, quantize_module

    out = args.output
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    if (
        manifest["model"] != model_load_kwargs(cfg.train)
        or manifest["max_tokens"] != cfg.train.max_text_tokens
    ):
        raise ValueError("Different conditioning or model settings. Run prepare again.")
    device = torch.device("cuda:0")
    print("Loading frozen MOSS on", torch.cuda.get_device_name(device), flush=True)
    matcher = PhraseMatcher.from_train(cfg.train)
    model = load_components(
        cfg.train.model_path,
        load_text_encoder=False,
        load_vae=False,
        load_tokenizers=False,
        **manifest["model"],
    ).transformer
    model.requires_grad_(False).eval()
    model = quantize_module(
        model, QuantConfig(mode="frozen"), device, torch.bfloat16, False
    )
    model.to(device).eval()
    model.configure_execution(gradient_checkpointing=False)
    if args.stage == "benchmark":
        benchmark(model, manifest, matcher, out, device)
        return
    blocks = tuple(range(len(model.layers)))
    start = time.monotonic()
    for i, row in enumerate(manifest["rows"]):
        latent = torch.load(out / f"{i}.latent.pt", weights_only=True)[None].to(device)
        n = latent.shape[-2] * latent.shape[-1]
        rng = torch.Generator(device=device).manual_seed(manifest["seed"] + i)
        noise = torch.randn(latent.shape, device=device, generator=rng)
        results = []
        for kind in ("tag", "caption"):
            context = torch.load(
                out / f"{i}.{kind}.pt", map_location=device, weights_only=True
            )
            ids = matcher(row[kind], [row["tag"]])[row["tag"]]
            assert max(ids) < context[0].shape[1]
            for sigma in manifest["sigmas"]:
                probe = Probe(n, ids, device)
                model(
                    latent.lerp(noise, sigma).bfloat16(),
                    torch.tensor([sigma], device=device),
                    context,
                    keymask=probe,
                    keymask_blocks=blocks,
                )
                # Store FP16 logits and rescaled probabilities to conserve disk space.
                maps = torch.stack(probe.maps)
                maps[:, 1] *= n
                results.append(maps.half().cpu())
        torch.save(torch.stack(results), out / f"{i}.maps.pt")
        print(
            f"Profiled {i + 1}/{len(manifest['rows'])} in {time.monotonic() - start:.1f}s",
            flush=True,
        )
    print("Peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


def benchmark(model, manifest, matcher, out, device):
    """Alternate identical frozen forwards, including sparse target preparation."""
    from statistics import median

    import numpy as np

    from trainer.training.keymask import KeymaskConfig, prepare_keymask

    i = next(i for i, r in enumerate(manifest["rows"]) if r["group"] == "hair")
    row = manifest["rows"][i]
    x = torch.load(out / f"{i}.latent.pt", weights_only=True)[None].to(device)
    noisy = x.lerp(torch.randn_like(x), 0.55).bfloat16()
    time_input = torch.tensor([0.55], device=device)
    context = torch.load(
        out / f"{i}.caption.pt", map_location=device, weights_only=True
    )
    with Image.open(out / f"{i}.reference.png") as im:
        ref = torch.tensor(np.array(im.convert("L")), dtype=torch.float32) / 255
    h, w = x.shape[-2:]
    mask = ref.view(h, 16, w, 16).mean((1, 3)).flatten()
    batch = {
        "captions": [row["caption"]],
        "latents": x,
        "keymasks": [{row["tag"]: mask}],
    }
    modes = ["off", "positive", "competitive"]
    samples = {k: [] for k in modes}
    for iteration in range(11):
        for mode in modes if iteration % 2 == 0 else reversed(modes):
            config = KeymaskConfig(mode=mode)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            options = {}
            if config.enabled:
                targets, _, count = prepare_keymask(batch, context, matcher, config)
                assert count == 1
                options = {"keymask": targets, "keymask_blocks": config.selected_blocks}
            result = model(noisy, time_input, context, **options)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated() / 2**20
            if not config.enabled:
                baseline = result[0].clone()
            else:
                assert torch.equal(result[0], baseline) and result[1].isfinite().all()
            if iteration > 1:
                samples[mode].append((elapsed, peak))
            del result
    data = {
        mode: {
            "median_ms": median(x[0] for x in runs),
            "peak_mib": max(x[1] for x in runs),
        }
        for mode, runs in samples.items()
    }
    print(data)
    (out / "benchmark.json").write_text(json.dumps(data, indent=2), encoding="utf8")


def _standardize(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(
        -1, correction=0, keepdim=True
    ).clamp_min(1e-7)


def report(args):
    """Compare location and attention agreement without retaining the joint matrix."""
    import numpy as np

    out = args.output
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    rows, sigmas = manifest["rows"], manifest["sigmas"]
    raw_maps, by_head, pooled, agreements, refs = [], [], [], [], []
    for i, row in enumerate(rows):
        w, h = row["size"]
        maps = torch.load(out / f"{i}.maps.pt", weights_only=True).float()
        with Image.open(out / f"{i}.reference.png") as image:
            if image.size != (w, h):
                raise ValueError(f"Reference {i} must match the prepared crop")
            ref = torch.from_numpy(
                np.asarray(image.convert("L"), dtype="float32") / 255.0
            )
        ref = ref.reshape(h // 16, 16, w // 16, 16).mean((1, 3)).flatten()
        if ref.std() == 0 or not maps.isfinite().all():
            raise ValueError(f"Empty reference or nonfinite maps for {i}")
        refs.append(ref)
        weights = ref / ref.sum()
        by_head.append((_standardize(maps[:, :, 0]) * weights).sum(-1))
        both = _standardize(maps.mean(3))
        raw_maps.append(both)
        pooled.append((both * weights).sum(-1))
        agreements.append(both.prod(2).mean(-1))

    # Average across the two prompt types and matched noise levels. Reduce
    # per group before ranking so small accessory regions have equal say.
    scores = torch.stack(pooled).unflatten(1, (2, len(sigmas)))
    corr = torch.stack(agreements).mean((0, 1))
    groups = {
        group: scores[[i for i, row in enumerate(rows) if row["group"] == group]].mean(
            (0, 1, 2)
        )
        for group in GROUPS
    }
    group_scores = torch.stack(list(groups.values())).mean(-1)
    rank = group_scores.mean(0) - 0.25 * group_scores.std(0) + 0.1 * corr
    order = rank.argsort(descending=True).tolist()
    best = order[:3]
    head_scores = torch.stack(by_head).mean((0, 1))
    # Count active positive hinges for the default margin, before any LoRA updates.
    from trainer.training.keymask import KeymaskConfig

    margin = KeymaskConfig().margin
    active = scores[:, :, :, best, 0] < margin
    result = {
        "blocks": best,
        "margin": margin,
        "positive_active_by_prompt": active.sum((0, 2, 3)).tolist(),
        "observations_per_prompt": active[:, 0].numel(),
        "ranking": order,
        "score": rank.tolist(),
        "sparse_probability_pearson": corr.tolist(),
        "mean_lift": scores.mean((0, 1, 2)).tolist(),
        "by_head_sparse": head_scores.tolist(),
        "by_group": {k: v.tolist() for k, v in groups.items()},
        "by_sigma": scores.mean((0, 1)).tolist(),
        "by_prompt": scores.mean((0, 2)).tolist(),
        "sigmas": sigmas,
        "prompts": ["tag", "caption"],
        "metrics": ["sparse", "probability"],
        "samples": len(rows),
        "resolution": manifest["resolution"],
        "seed": manifest["seed"],
    }
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    print("Block, score, lift (sparse/probability), Pearson, strongest head")
    for b in order[:8]:
        print(
            b,
            round(float(rank[b]), 3),
            result["mean_lift"][b],
            float(corr[b]),
            int(head_scores[b].argmax()),
        )
    for name, v in groups.items():
        print(name, v[best].mean(0).tolist(), "best sparse", int(v[:, 0].argmax()))
    print("sigma", scores[:, :, :, best].mean((0, 1, 3)).tolist())
    print("prompt", scores[:, :, :, best].mean((0, 2, 3)).tolist())

    # Diagnostic contact sheets, one row per image. Common +/- 3 SD color scale.
    for group in GROUPS:
        rows_in_group = [i for i, row in enumerate(rows) if row["group"] == group]
        labels = ["Crop", "Reference", "Single tag", "Full caption", "Full softmax"] + [
            f"Block {b}" for b in best
        ]
        sheet = Image.new(
            "RGB", (len(labels) * 152, len(rows_in_group) * 200 + 42), "#111823"
        )
        draw = ImageDraw.Draw(sheet)
        for col, label in enumerate(labels):
            draw.text((col * 152 + 6, 8), label, fill="white")
        for r, i in enumerate(rows_in_group):
            row, maps = rows[i], raw_maps[i].unflatten(0, (2, len(sigmas))).mean(1)
            w, h = row["size"]
            draw.text((6, 32 + r * 200), f"{i}  {row['tag']}", fill="white")
            views = [
                None,
                refs[i],
                maps[0, best, 0].mean(0),
                maps[1, best, 0].mean(0),
                maps[1, best, 1].mean(0),
                *maps[1, best, 0],
            ]
            for col, view in enumerate(views):
                if col == 0:
                    with Image.open(out / f"{i}.png") as im:
                        tile = im.convert("RGB")
                else:
                    color = view if col == 1 else ((view + 3) / 6).clamp(0, 1)
                    rgb = torch.stack((color, color.square(), 1 - color), -1)
                    tile = Image.fromarray(
                        (rgb.view(h // 16, w // 16, 3) * 255).byte().numpy()
                    )
                    tile = tile.resize((w, h), Image.Resampling.BILINEAR)
                tile.thumbnail((148, 175))
                sheet.paste(tile, (col * 152 + (152 - tile.width) // 2, 49 + r * 200))
        sheet.save(out / f"{group}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "profile", "report", "benchmark"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    from trainer.training.config import load_config

    cfg = load_config(args.config)
    if cfg.train.model_family != "moss_image":
        parser.error("Use a MOSS training preset")
    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    if args.stage == "prepare":
        if not args.dataset:
            parser.error("--dataset is required for prepare")
        with torch.no_grad():
            prepare(args, cfg)
    elif args.stage in ("profile", "benchmark"):
        profile(args, cfg)
    else:
        report(args)


if __name__ == "__main__":
    main()
