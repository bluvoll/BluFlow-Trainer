"""Persistent caption slots with exact embedding deduplication and bounded reads."""

import functools
import hashlib
from contextlib import closing
import json
import math
import os
from pathlib import Path
import random
import sqlite3
from dataclasses import asdict, replace

import torch
from torch.nn.utils.rnn import pad_sequence

from .caption import build_caption


def caption_cache_path(cfg):
    """Keep explicit destinations; default to the first source used by training."""
    if cfg.train.caption_cache_path:
        return cfg.train.caption_cache_path
    subsets = cfg.dataset.active_subsets()
    if not subsets:
        raise ValueError('Dataset weighting produces an empty dataset')
    return str(Path(subsets[0].path) / "cached_text_embeddings" / "caption_variations.sqlite")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=lambda x: sorted(x)).encode()
    ).hexdigest()


def _encoder_fingerprint_payload(cfg):
    root = Path(cfg.train.model_path)
    from ..modeling.loader import resolve_model_family
    transformer_path = getattr(cfg.train, "transformer_path", None)
    family = resolve_model_family(
        root,
        getattr(cfg.train, "model_family", "auto"),
        transformer_path=transformer_path,
    )

    files = []
    text_encoder_path = getattr(cfg.train, "text_encoder_path", None)
    tokenizer_path = getattr(cfg.train, "tokenizer_path", None)
    overrides = any((text_encoder_path, tokenizer_path))
    if family == "anima":
        from ..modeling.anima_loader import tokenizer_sources as anima_tokenizer_sources

        te_src = Path(text_encoder_path) if text_encoder_path else root / "text_encoder"
        tok_qwen, tok_t5 = anima_tokenizer_sources(
            root,
            tokenizer_path,
            getattr(cfg.train, "tokenizer_2_path", None),
        )
        sources = [te_src, tok_qwen, tok_t5]
        dit_src = (
            Path(transformer_path)
            if transformer_path
            else (root if root.is_file() else root / "transformer")
        )
        if dit_src.is_file() or dit_src.is_dir():
            sources.append(dit_src)
    elif family == "moss_image":
        from ..modeling.moss_loader import (
            ASSETS as MOSS_ASSETS,
            component_config,
            text_sources as moss_text_sources,
        )
        sources = list(moss_text_sources(root, text_encoder_path, tokenizer_path))
        if not tokenizer_path:
            tok_dir = sources[1]
            if (
                tok_dir.is_dir()
                and tok_dir != MOSS_ASSETS
                and not any(
                    (tok_dir / name).is_file()
                    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
                )
            ):
                sources[1] = MOSS_ASSETS
        if sources[0].is_file():
            sources.append(component_config(root, "text_encoder"))
    elif overrides:
        from ..modeling.loader import ASSETS, text_sources
        sources = list(text_sources(root, text_encoder_path, tokenizer_path))
        if sources[0].is_file():
            sources.append(ASSETS / "qwen3vl4b/config.json")
    else:
        # Preserve existing cache keys for the original directory loading method.
        sources = [root / folder for folder in ("text_encoder", "tokenizer")]
    for source in sources:
        for p in ([source] if source.is_file() else sorted(source.rglob("*"))):
            if p.is_file():
                st = p.stat()
                files.append((str(p.resolve()), st.st_size, st.st_mtime_ns))
    from ..modeling.batched import (
        PROMPT_TEMPLATE_ENCODE,
        PROMPT_TEMPLATE_ENCODE_START_IDX,
    )
    from importlib.metadata import version

    versions = {name: version(name) for name in ("torch", "transformers", "sdnq")}
    from ..training.quant import text_encoder_quant_config

    quant = text_encoder_quant_config(cfg.quant)
    quant_payload = asdict(quant) if quant is not None else None
    if quant_payload is not None:
        # Selector metadata is not encoder behavior; preserve existing cache keys.
        quant_payload.pop("text_encoder_weights_dtype", None)
        quant_payload.pop("backend", None)
        quant_payload.pop("preset", None)
        quant_payload.pop("use_hadamard", None)  # Always off for the encoder.
    payload = dict(
        version=1,
        versions=versions,
        files=files,
        dtype=cfg.train.dtype,
        tokens=cfg.train.max_text_tokens,
        template=(PROMPT_TEMPLATE_ENCODE, PROMPT_TEMPLATE_ENCODE_START_IDX),
        quant=quant_payload,
    )

    if family == 'flux3':
        from ..modeling.flux3_loader import TEXT_TEMPLATE, TEXT_LAYERS
        payload.update(model_family='flux3', template=TEXT_TEMPLATE, layers=TEXT_LAYERS,
                       padding_multiple=80, padding_cap="max_text_tokens", final_norm="encoder_last_layer", padding_positions=1)
    if family == 'moss_image':
        from ..modeling.moss_loader import TEXT_TEMPLATE_VERSION
        payload.update(model_family='moss_image', template=TEXT_TEMPLATE_VERSION,
                       layers='last_hidden_state', padding='individual_unpadded')
    if family == 'anima':
        payload.update(
            model_family='anima',
            template='anima-raw-qwen3-t5-v1',
            layers='llm_adapter',
            padding='zero_masked_t5',
        )
    return payload


def encoder_fingerprint(cfg, cache_path=None):
    """Key actual encoder behavior; reuse compatible v1 namespaces without copying blobs."""
    payload = _encoder_fingerprint_payload(cfg)
    canonical = digest(payload)
    if cache_path is None or not Path(cache_path).is_file() or payload["quant"] is None:
        return canonical
    # Older keys included transformer-only options which encoder loading overrides.
    # Enumerate only those overrides: precision, weights, tokens, model identity and
    # all other effective encoder options must still match exactly.
    from itertools import product
    from ..training.quant import SKIP_POLICIES

    compatible = {canonical}
    for mode, qmm, skip, extra in product(
        ("frozen", "training"),
        (False, True, "auto"),
        SKIP_POLICIES,
        ([], ["lm_head"], cfg.quant.extra_skip),
    ):
        old_quant = asdict(
            replace(
                cfg.quant,
                preset="custom",
                mode=mode,
                use_quantized_matmul=qmm,
                skip_policy=skip,
                extra_skip=extra,
            )
        )
        old_quant.pop("text_encoder_weights_dtype", None)
        old_quant.pop("backend", None)
        old_quant.pop("preset", None)
        old_quant.pop("use_hadamard", None)
        # An explicit encoder override must not reuse the transformer's dtype.
        old_quant["weights_dtype"] = payload["quant"]["weights_dtype"]
        compatible.add(digest({**payload, "quant": old_quant}))
    with closing(
        sqlite3.connect(Path(cache_path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embeddings'"
        ).fetchone():
            return canonical
        namespaces = db.execute(
            "SELECT encoder,COUNT(*) FROM embeddings GROUP BY encoder"
        ).fetchall()
    matches = [
        (count, key == canonical, key) for key, count in namespaces if key in compatible
    ]
    return max(matches)[2] if matches else canonical


@functools.lru_cache(maxsize=64)
def _low_discrepancy_order(n: int) -> tuple[int, ...]:
    """Deterministic van der Corput permutation of 0..n-1 with maximal spacing."""
    if n <= 1:
        return (0,) if n == 1 else ()
    bits = (n - 1).bit_length()
    order = []
    for k in range(1 << bits):
        rev = 0
        v = k
        for _ in range(bits):
            rev = (rev << 1) | (v & 1)
            v >>= 1
        if rev < n:
            order.append(rev)
    return tuple(order)


class CaptionVariationCache:
    def __init__(self, path, encoder_key):
        self.path = str(Path(path).resolve())
        self.encoder_key = encoder_key
        self._db = None
        self._pid = None

    def close(self):
        if self._db is not None:
            self._db.close()
        self._db = None

    def __getstate__(self):
        return {**self.__dict__, "_db": None, "_pid": None}

    def reader(self):
        if self._db is None or self._pid != os.getpid():
            self.close()
            self._db = sqlite3.connect(Path(self.path).as_uri() + "?mode=ro", uri=True)
            self._db.execute("PRAGMA cache_size=-8192")
            self._pid = os.getpid()
        return self._db

    def writer(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=120)
        try:
            row = db.execute("PRAGMA journal_mode=WAL").fetchone()
            if row is None or str(row[0]).lower() != "wal":
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.OperationalError:
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA cache_size=-8192")
        db.executescript("""
          CREATE TABLE IF NOT EXISTS captions(id TEXT PRIMARY KEY, text TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS slots(pool TEXT, slot INTEGER, caption TEXT NOT NULL,
            PRIMARY KEY(pool,slot));
          CREATE TABLE IF NOT EXISTS embeddings(encoder TEXT, caption TEXT, rows INTEGER,
            cols INTEGER, dtype TEXT, data BLOB, PRIMARY KEY(encoder,caption));
        """)
        return db

    def prepare(self, entries, caption_cfg, seed, count, write=True, extra_captions=()):
        """Keep N slots, including duplicates. Increasing N preserves the old prefix."""
        self.count = count
        self.seed = seed
        self.dropout = caption_cfg.caption_dropout_percent
        aug = replace(caption_cfg, caption_dropout_percent=0)
        legacy = aug.without_moss()
        self.sampling_pools = {}
        self.indices = []
        totals = {}
        unique = {}
        for entry in entries:
            # Repeated entries and resolution variants sharing captions/source stem use one pool.
            from .cache import parse_cache_filename

            parsed = parse_cache_filename(entry.path)
            stem = parsed[0] if parsed else entry.path.stem
            identity = (str(entry.path.parent.resolve()), stem, entry.tags, entry.nl)
            moss = getattr(entry, "moss", None)
            if moss is None:
                sig = (identity, asdict(legacy), seed, "caption-slots-v1")
                if legacy.nl_shuffle_sentences:
                    sig += ("nl-sentence-shuffle-v2",)
                if legacy.protected_tags:
                    sig += ("protected-tags-v2",)
                pool = digest(sig)
                sampling = pool
            else:
                # A layout changes with the crop. Draw the same caption variant and tag
                # permutation across tiers and in a matched prose-versus-layout run.
                sampling = digest((identity, seed, "moss-caption-draw-v1"))
                signature = (sampling, asdict(aug), moss)
                if aug.nl_shuffle_sentences:
                    signature += ("moss-prose-shuffle-v1",)
                if aug.protected_tags:
                    signature += ("protected-tags-v2",)
                pool = digest(signature)
                self.sampling_pools[pool] = sampling
            ordinal = totals.get(sampling, 0)
            self.indices.append((pool, ordinal))
            totals[sampling] = ordinal + 1
            unique[pool] = entry
        self.totals = totals
        if not write:
            return
        with self.writer() as db:
            db.execute("INSERT OR IGNORE INTO captions VALUES (?,?)", (digest(""), ""))
            from tqdm import tqdm

            pending_commits = 0
            for pool, entry in tqdm(unique.items(), desc="Planning caption slots"):
                sampling = self.sampling_pools.get(pool, pool)
                moss = getattr(entry, "moss", None)
                config = legacy if moss is None else aug
                existing = db.execute(
                    "SELECT COALESCE(MAX(slot)+1,0) FROM slots WHERE pool=?", (pool,)
                ).fetchone()[0]
                for slot in range(existing, count):
                    text = build_caption(
                        entry.tags, entry.nl, config, random.Random(digest((sampling, slot))), moss,
                    )
                    key = digest(text)
                    db.execute(
                        "INSERT OR IGNORE INTO captions VALUES (?,?)", (key, text)
                    )
                    db.execute("INSERT INTO slots VALUES (?,?,?)", (pool, slot, key))
                pending_commits += 1
                if pending_commits >= 500:
                    db.commit()
                    pending_commits = 0
            if pending_commits:
                db.commit()
            db.execute("CREATE TEMP TABLE active(pool TEXT PRIMARY KEY)")
            db.executemany("INSERT INTO active VALUES (?)", ((p,) for p in unique))
            # Disk-backed pending list: do not hold millions of captions/embeddings in RAM.
            db.execute(
                "CREATE TABLE IF NOT EXISTS pending(encoder TEXT, caption TEXT, PRIMARY KEY(encoder,caption))"
            )
            db.execute("DELETE FROM pending WHERE encoder=?", (self.encoder_key,))
            db.execute(
                """INSERT OR IGNORE INTO pending SELECT ?, s.caption FROM slots s
                JOIN active a ON a.pool=s.pool LEFT JOIN embeddings e ON e.encoder=? AND e.caption=s.caption
                WHERE s.slot < ? AND e.caption IS NULL""",
                (self.encoder_key, self.encoder_key, count),
            )
            # Curriculum crops use a separate trigger rather than an image caption slot.
            for text in dict.fromkeys(("", *extra_captions)):
                key = digest(text)
                db.execute("INSERT OR IGNORE INTO captions VALUES (?,?)", (key, text))
                db.execute(
                    """INSERT OR IGNORE INTO pending SELECT ?, ? WHERE NOT EXISTS
                    (SELECT 1 FROM embeddings WHERE encoder=? AND caption=?)""",
                    (self.encoder_key, key, self.encoder_key, key),
                )
            slots, unique_captions = db.execute(
                """SELECT COUNT(*),COUNT(DISTINCT s.caption) FROM slots s
                JOIN active a ON a.pool=s.pool WHERE s.slot<?""",
                (count,),
            ).fetchone()
            pending_count = db.execute(
                "SELECT COUNT(*) FROM pending WHERE encoder=?", (self.encoder_key,)
            ).fetchone()[0]
            self.statistics = dict(
                images=len(unique),
                slots=slots,
                unique_captions=unique_captions,
                pending_embeddings=pending_count,
            )
        db.close()

    def pending(self, rank=0, world_size=1):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid caption-cache rank/world_size")
        # Keyset pagination avoids both an unbounded list and a long read transaction during writes.
        last = ""
        while True:
            rows = (
                self.reader()
                .execute(
                    """SELECT c.id,c.text FROM pending p JOIN captions c ON c.id=p.caption
                WHERE p.encoder=? AND p.caption>? ORDER BY p.caption LIMIT 64""",
                    (self.encoder_key, last),
                )
                .fetchall()
            )
            if not rows:
                break
            for key, text in rows:
                # Stable ownership even while other ranks delete completed rows.
                # Offset/modulo on row numbers would skip work as the table shrinks.
                if int(key[:16], 16) % world_size == rank:
                    yield key, text
            last = rows[-1][0]

    def add(self, key, hidden, mask, db=None):
        value = hidden[0, mask[0].bool()].detach().cpu().contiguous()
        own = db is None
        db = self.writer() if own else db
        db.execute(
            "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?,?)",
            (
                self.encoder_key,
                key,
                *value.shape,
                str(value.dtype).split(".")[-1],
                value.view(torch.uint8).numpy().tobytes(),
            ),
        )
        db.execute(
            "DELETE FROM pending WHERE encoder=? AND caption=?", (self.encoder_key, key)
        )
        if own:
            db.commit()
            db.close()

    def caption(self, index, epoch, occurrence=None, *, visit=None):
        pool, ordinal = self.indices[index]
        sampling = self.sampling_pools.get(pool, pool)
        totals = self.totals[sampling]
        count = self.count
        stage, local_epoch = divmod(epoch, 1000003)

        # Partition each cycle cleanly across ordinals so both multi-tier non-staged runs AND
        # single-tier staged runs visit every slot without stride-induced cycle skipping.
        if totals <= count:
            ord_cycle = 0
            block_start = (ordinal * count) // totals
        else:
            ord_cycle, block_start = divmod(ordinal, count)

        if visit is not None:
            vis_cycle, vis_off = divmod(visit, count)
            offset = (block_start + vis_off) % count
            cycle_key = (
                vis_cycle
                if stage == 0 and ord_cycle == 0
                else (stage, vis_cycle, ord_cycle)
            )
        else:
            if occurrence is None:
                occ_cycle = 0
                occ_shift = 0
            else:
                occ_cycle, occ_rem = divmod(occurrence, count)
                occ_shift = _low_discrepancy_order(count)[occ_rem]
            ep_cycle, ep_off = divmod(local_epoch, count)
            offset = (block_start + ep_off + occ_shift) % count
            cycle_key = (
                ep_cycle
                if stage == 0 and ord_cycle == 0 and occ_cycle == 0
                else (stage, ep_cycle, ord_cycle, occ_cycle)
            )

        # Affine permutation is O(1) space/time and visits each slot once per cycle.
        rng = random.Random(digest((self.seed, sampling, cycle_key)))
        a = rng.randrange(1, count + 1)
        while math.gcd(a, count) != 1:
            a = a % count + 1
        slot = (a * offset + rng.randrange(count)) % count
        drop_key = (
            (sampling, epoch, ordinal, "dropout")
            if occurrence is None
            else (sampling, epoch, ordinal, occurrence, "dropout")
        )
        if random.Random(digest(drop_key)).random() < self.dropout:
            return ""
        row = (
            self.reader()
            .execute(
                """SELECT c.text FROM slots s JOIN captions c ON c.id=s.caption
            WHERE s.pool=? AND s.slot=?""",
                (pool, slot),
            )
            .fetchone()
        )
        if row is None:
            raise RuntimeError("Caption variation cache is incomplete")
        return row[0]

    def get(self, captions, device, dtype):
        values = []
        for text in captions:
            row = (
                self.reader()
                .execute(
                    "SELECT rows,cols,dtype,data FROM embeddings WHERE encoder=? AND caption=?",
                    (self.encoder_key, digest(text)),
                )
                .fetchone()
            )
            if row is None:
                raise RuntimeError(
                    "Missing cached caption embedding; rebuild the variation cache"
                )
            rows, cols, stored_dtype, blob = row
            values.append(
                torch.frombuffer(
                    bytearray(blob), dtype=getattr(torch, stored_dtype)
                ).reshape(rows, cols)
            )
        hidden = pad_sequence(values, batch_first=True).to(device=device, dtype=dtype)
        lengths = torch.tensor([v.shape[0] for v in values], device=device)
        mask = torch.arange(hidden.shape[1], device=device)[None] < lengths[:, None]
        return hidden, mask
