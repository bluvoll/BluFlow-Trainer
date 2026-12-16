"""Sparse, differentiable phrase guidance for MOSS joint attention."""

import math
from dataclasses import dataclass, field

import torch

# Zero-based joint blocks, selected by the frozen MOSS attention profile.
DEFAULT_BLOCKS = (21, 28, 31)


@dataclass
class KeymaskConfig:
    mode: str = "off"
    scale: float = 0.01
    margin: float = 0.4
    blocks: list[int] = field(default_factory=list)
    fade_end: float = 0.60

    def __post_init__(self):
        if self.mode not in ("off", "positive", "competitive"):
            raise ValueError("keymask.mode must be off, positive or competitive")
        for name in ("scale", "margin", "fade_end"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"keymask.{name} must be finite and nonnegative")
        if not 0 < self.fade_end <= 1:
            raise ValueError("keymask.fade_end must be in (0, 1]")
        if (
            not isinstance(self.blocks, list)
            or any(type(i) is not int or not 0 <= i < 42 for i in self.blocks)
            or len(set(self.blocks)) != len(self.blocks)
        ):
            raise ValueError("keymask.blocks must be unique MOSS indices in [0, 41]")

    @property
    def enabled(self):
        return self.mode != "off" and self.scale > 0

    @property
    def selected_blocks(self):
        return tuple(self.blocks) or DEFAULT_BLOCKS

    def weight(self, progress):
        if not self.enabled or progress >= self.fade_end:
            return 0.0
        phase = progress / self.fade_end
        return self.scale * min(0.5 + 3 * phase, 1.0, (1.0 - phase) * 12 / 5)


def phrase_loss(scores, coverage, margin, competitive):
    """[image cells, phrases] -> mean hinge and detached mean achieved margin."""
    scores = scores.float()
    scale = scores.detach().std(dim=0, correction=0).clamp_min(1e-4)
    inside = (coverage * scores).sum(0) / coverage.sum(0).clamp_min(1e-6)
    if competitive:
        outside = 1 - coverage
        reference = (outside * scores).sum(0) / outside.sum(0).clamp_min(1e-6)
    else:
        reference = scores.detach().mean(0)
    gap = (inside - reference) / scale
    return torch.stack(((margin - gap).relu().mean(), gap.detach().mean()))


@dataclass
class KeymaskBatch:
    # One tuple per matched example. Indices into the concatenated image/text
    # sequence are local to this forward, including in mixed-resolution packs.
    samples: list
    margin: float
    competitive: bool

    def __call__(self, q, k):
        # Pure tensor computation, also used during checkpoint recomputation.
        terms = []
        for start, stop, positions, pool, coverage in self.samples:
            queries = q[0, :, start:stop]
            keys = k[0].index_select(1, positions)
            logits = (queries @ keys.transpose(-1, -2)).float().mean(0) * (
                q.shape[-1] ** -0.5
            )
            # Keep reductions in float32 even under the trainer's BF16 autocast.
            with torch.autocast(device_type=q.device.type, enabled=False):
                scores = logits @ pool
                terms.append(
                    phrase_loss(scores, coverage, self.margin, self.competitive)
                )
        return torch.stack(terms)


def prepare_keymask(batch, context, matcher, config):
    """Only active occurrences allocate attention targets. One padding-length read per batch."""
    masks = batch.get("keymasks")
    if not masks:
        return None, [], 0
    matches = [matcher(c, m) for c, m in zip(batch["captions"], masks, strict=True)]
    count = sum(map(len, matches))
    if not count:
        return None, [], 0
    device = context[0].device
    lengths = context[1].sum(1).tolist()
    samples, indices = [], []
    latents = batch.get("latents")
    offset = 0
    for i, (spans, length) in enumerate(zip(matches, lengths, strict=True)):
        if latents is not None:
            n = math.prod(latents[i].shape[-2:])
        else:
            n = math.prod(batch["pixels"][i].shape[-2:]) // 256
        if spans:
            ids = sorted({pos for row in spans.values() for pos in row})
            if ids[-1] >= length:
                raise ValueError(
                    "Keymask token positions disagree with MOSS text conditioning"
                )
            lookup = {pos: j for j, pos in enumerate(ids)}
            pool = torch.zeros(len(ids), len(spans), dtype=torch.float32)
            for j, row in enumerate(spans.values()):
                pool[[lookup[pos] for pos in row], j] = 1.0 / len(row)
            positions = torch.tensor([offset + n + pos for pos in ids], device=device)
            coverage = torch.stack([masks[i][key] for key in spans], dim=1)
            if coverage.shape[0] != n:
                raise ValueError("Keymask dimensions disagree with image latent grid")
            samples.append(
                (offset, offset + n, positions, pool.to(device), coverage.to(device))
            )
            indices.append(i)
        offset += n + length
    return (
        KeymaskBatch(samples, config.margin, config.mode == "competitive"),
        indices,
        count,
    )
