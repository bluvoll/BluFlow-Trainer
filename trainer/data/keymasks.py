"""Optional phrase masks, separate from ordinary flow-loss weights."""

import re
import warnings
from functools import lru_cache

from .masks import load_mask


def normalize_key(text):
    return " ".join(text.lower().split())


def attach_keymasks(entries, root, managers, *, use_cached):
    from .cache import parse_original_size, read_cache_metadata
    from .masks import is_keymask

    by_stem = {}
    for path in sorted(root.iterdir()):
        if not is_keymask(path) or not path.is_file():
            continue
        stem, key = re.split(r"\.keymask\.", path.name, maxsplit=1, flags=re.IGNORECASE)
        key = normalize_key(key[:-4])
        if not stem or not key:
            raise ValueError(
                f"Malformed keymask {path}. Expected image.keymask.phrase.png"
            )
        masks = by_stem.setdefault(stem, {})
        if key in masks:
            raise ValueError(f"Duplicate keymask for {key!r}: {masks[key]} and {path}")
        masks[key] = path

    unused = set(by_stem)
    for entry in entries:
        files = by_stem.get(entry.source_key)
        if not files:
            continue
        unused.discard(entry.source_key)
        size = entry.source_size
        crop = None
        if use_cached and entry.latent_path.is_file():
            meta = read_cache_metadata(entry.latent_path)
            original = parse_original_size(meta)
            if original and all(size) and original != size:
                raise ValueError(
                    f"{entry.path}: cached original_size disagrees with source image"
                )
            size = original or size
            if meta.get("crop_ltrb"):
                crop = tuple(map(int, meta["crop_ltrb"].split(",")))
        if not size or not all(size):
            raise ValueError(
                f"{entry.latent_path}: re-cache with original_size for keymasks"
            )
        bucket, resized, _ = managers[entry.resolution].select_bucket(*size)
        if bucket != entry.bucket:
            raise ValueError(
                f"{entry.path}: keymask crop disagrees with cached bucket {entry.bucket}"
            )
        entry.keymasks = {}
        for key, path in files.items():
            coverage = load_mask(path, size, bucket, resized, crop=crop).flatten()
            if (coverage.max() - coverage.min()).item() <= 1e-6:
                warnings.warn(
                    f"{path}: no spatial contrast in {bucket}, skipping keymask",
                    stacklevel=2,
                )
                continue
            entry.keymasks[key] = coverage
    if unused:
        warnings.warn(
            f"{root}: {len(unused)} unmatched keymask stems, e.g. {sorted(unused)[:3]}",
            stacklevel=2,
        )


class PhraseMatcher:
    """Resolve against the rendered prompt. Positions include the chat-template prefix."""

    def __init__(self, tokenizer, max_tokens):
        from ..modeling.moss_loader import format_prompt

        if not tokenizer.is_fast:
            raise ValueError("Keymask supervision needs a fast tokenizer with offsets")
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        marker = "__bluflow_user_caption__"
        self.prefix = format_prompt(tokenizer, marker).split(marker)[0]
        self._lookup = lru_cache(maxsize=8192)(self._resolve)

    @classmethod
    def from_train(cls, train):
        from transformers import AutoTokenizer

        from ..modeling.moss_loader import text_sources

        _, path = text_sources(train.model_path, tokenizer_path=train.tokenizer_path)
        return cls(
            AutoTokenizer.from_pretrained(
                path, local_files_only=True, padding_side="right"
            ),
            train.max_text_tokens,
        )

    def __call__(self, caption, keys):
        if not caption.strip() or not keys:
            return {}
        return self._lookup(caption, tuple(keys))

    def _resolve(self, caption, keys):
        from ..modeling.moss_loader import format_prompt

        prompt = format_prompt(self.tokenizer, caption)
        text = caption.strip()
        base = prompt.find(text, len(self.prefix))
        if base < 0:
            raise ValueError(
                "MOSS template changed the caption. Cannot locate keymask offsets."
            )
        encoded = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_tokens,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        result = {}
        for key in keys:
            spans = set()
            pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, key.split())) + r"(?!\w)"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                left, right = base + match.start(), base + match.end()
                ids = [
                    i
                    for i, (a, b) in enumerate(offsets)
                    if a < right and b > left and a < b
                ]
                if ids and offsets[ids[0]][0] <= left and offsets[ids[-1]][1] >= right:
                    spans.update(ids)
            if spans:
                result[key] = tuple(sorted(spans))
        return result
