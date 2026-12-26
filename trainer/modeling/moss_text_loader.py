"""Qwen3.5 text-only safetensors loading without ComfyUI runtime dependencies."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .stream_load import assign_streamed_tensor, expected_state_layout, release_file_page_cache


@lru_cache(maxsize=8)
def regular_hadamard(size):
    """Normalized regular Hadamard used by the ConvRot checkpoint format."""
    if size < 4 or size & (size - 1) or (size.bit_length() - 1) % 2:
        raise ValueError(f"ConvRot group size must be a power of four, got {size}")
    seed = torch.ones(4, 4)
    seed[torch.arange(4), torch.arange(3, -1, -1)] = -1
    matrix = seed
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, seed)
    return matrix / size**0.5


_ALLOWED_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_EMBED_CHUNK_ROWS = 16384


def read_weight(reader, key, dtype, *, keys=None):
    """Decode one weight, chunking large 2D/vocab tables to bound temporary RAM."""
    prefix = key.removesuffix(".weight")
    quant_key = prefix + ".comfy_quant"
    if keys is None:
        keys = set(reader.keys())
    if quant_key not in keys:
        view = reader.get_slice(key)
        if view.get_dtype() not in _ALLOWED_FLOAT_DTYPES:
            raise ValueError(
                f"{key}: unsupported quantization without comfy_quant metadata"
            )
        shape = tuple(view.get_shape())
        if len(shape) == 2 and (
            key.endswith("embed_tokens.weight") or shape[0] > _EMBED_CHUNK_ROWS
        ):
            out = torch.empty(shape, dtype=dtype)
            for start in range(0, shape[0], _EMBED_CHUNK_ROWS):
                stop = min(start + _EMBED_CHUNK_ROWS, shape[0])
                part = view[start:stop]
                out[start:stop].copy_(part)
                del part
            return out
        value = reader.get_tensor(key)
        return value if value.dtype == dtype else value.to(dtype)
    conf = json.loads(bytes(reader.get_tensor(quant_key).tolist()).decode("utf-8"))
    if conf.get("format") != "int8_tensorwise":
        fmt = conf.get("format")
        low_bit = fmt in {"asym_w4a8_int8", "convrot_w4a4", "nvfp4", "fp4", "int4"}
        detail = (
            " This is a 4-bit weight format (even if its name contains 'int8')."
            " Four-bit quantization can alter caption embeddings more than INT8;"
            " converting it to BF16 cannot recover the discarded precision."
            if low_bit else ""
        )
        raise ValueError(
            f"MOSS text encoder: unsupported quantization format {fmt!r} at {key}."
            f"{detail} Set train.text_encoder_path to Qwen3.5-9B BF16/FP16 weights"
            " or an int8_tensorwise checkpoint (ConvRot is supported)."
            " This concerns the text encoder, not the transformer."
        )
    view = reader.get_slice(key)
    shape = view.get_shape()
    if view.get_dtype() != "I8" or len(shape) != 2:
        raise ValueError(f"{key}: expected a two-dimensional INT8 weight")
    scale = reader.get_tensor(prefix + ".weight_scale").float()
    if scale.numel() == 1:
        scale = scale.reshape(1, 1)
    elif tuple(scale.shape) != (shape[0], 1):
        raise ValueError(f"{key}: unsupported INT8 scale shape {tuple(scale.shape)}")
    rotation = None
    if conf.get("convrot", False):
        group = int(conf.get("convrot_groupsize", 256))
        rotation = regular_hadamard(group)
        if shape[1] % group:
            raise ValueError(f"{key}: width is not divisible by ConvRot group size")
    out = torch.empty(shape, dtype=dtype)
    for start in range(0, shape[0], 512):
        stop = min(start + 512, shape[0])
        part = view[start:stop].float() * (
            scale if scale.numel() == 1 else scale[start:stop]
        )
        if rotation is not None:
            part = (part.reshape(-1, group) @ rotation.T).reshape(
                stop - start, shape[1]
            )
        out[start:stop].copy_(part)
    return out


def _qwen35_dir_weight_files(source: Path) -> list[Path]:
    single = source / "model.safetensors"
    if single.is_file():
        return [single]
    index = source / "model.safetensors.index.json"
    if index.is_file():
        raw = json.loads(index.read_text(encoding="utf-8"))
        weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid Qwen3.5 shard index weight_map: {index}")
        root = source.resolve()
        paths = [(source / name).resolve() for name in sorted(set(weight_map.values()))]
        if any(not p.is_relative_to(root) for p in paths):
            raise ValueError(
                "Qwen3.5 shard paths must stay inside their model directory"
            )
        missing_files = [p for p in paths if not p.is_file()]
        if missing_files:
            raise FileNotFoundError(
                f"Missing Qwen3.5 safetensors shard(s): {[p.name for p in missing_files[:4]]}"
            )
        return paths
    raise FileNotFoundError(f"No Qwen3.5 safetensors weights found at {source}")


def _load_qwen35_from_shards(files, config_source, dtype, *, quant_factory=None):
    from accelerate import init_empty_weights
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    data = json.loads(Path(config_source).read_text(encoding="utf-8"))
    config = Qwen3_5TextConfig(**data.get("text_config", data))
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen3_5TextModel(config)
    expected_shapes, buffer_keys, _ = expected_state_layout(model)

    # Pass 1: inspect shard headers only (0 weight bytes allocated in RAM).
    all_keys: set[str] = set()
    key_to_shard: dict[str, Path] = {}
    shard_key_sets: dict[Path, set[str]] = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            keys = set(reader.keys())
            dup = all_keys & keys
            if dup:
                raise ValueError(
                    f"Duplicate Qwen3.5 tensor keys across shards: {sorted(dup)[:4]}"
                )
            all_keys.update(keys)
            shard_key_sets[path] = keys
            for k in keys:
                key_to_shard[k] = path

    prefixes = ["model.language_model.", "language_model.", "model.", ""]
    prefix = next((p for p in prefixes if p + "embed_tokens.weight" in all_keys), None)
    if prefix is None:
        raise ValueError(
            "Qwen3.5 checkpoint has no recognized text embedding table"
        )
    expected_names = list(expected_shapes.keys())
    used: set[str] = set()
    by_shard: dict[Path, list[tuple[str, str]]] = {}
    for name in expected_names:
        key = prefix + name
        if key not in all_keys:
            raise ValueError(f"Qwen3.5 checkpoint is missing {key}")
        used.add(key)
        if name.endswith(".weight"):
            used.update({key[:-7] + ".comfy_quant", key[:-7] + ".weight_scale"})
        by_shard.setdefault(key_to_shard[key], []).append((name, key))
    # Vision, generation head and multi-token prediction are unused for captions.
    extra = {
        k
        for k in all_keys - used
        if not k.startswith(
            ("model.visual.", "visual.", "lm_head.", "mtp.", "model.mtp.")
        )
    }
    if extra:
        raise ValueError(f"Unexpected Qwen3.5 text tensors: {sorted(extra)[:10]}")

    # Pass 2: stream tensor-by-tensor per shard, casting/quantizing immediately and evicting page cache.
    quantizer = quant_factory(model) if quant_factory is not None else None
    for path in files:
        items = by_shard.get(path)
        if not items:
            continue
        keys = shard_key_sets[path]
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for idx, (name, key) in enumerate(items, start=1):
                value = read_weight(reader, key, dtype, keys=keys)
                assign_streamed_tensor(
                    model,
                    name,
                    value,
                    expected_shape=expected_shapes[name],
                    is_buffer=(name in buffer_keys),
                    requires_grad=False,
                    dtype=dtype,
                    quantizer=quantizer,
                )
                del value
                if idx % 64 == 0:
                    release_file_page_cache(path)
        release_file_page_cache(path)

    if quantizer is not None:
        model = quantizer.finalize()
    return model.requires_grad_(False).eval()


def load_single_text_encoder(source, config_source, dtype, *, quant_factory=None):
    return _load_qwen35_from_shards(
        [Path(source)], config_source, dtype, quant_factory=quant_factory
    )


def load_streaming_qwen35_dir(source, dtype, *, config_source=None, quant_factory=None):
    """Stream a HuggingFace Qwen3.5 safetensors directory (single or sharded) with bounded RAM."""
    source = Path(source)
    cfg_path = Path(config_source) if config_source is not None else source / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Qwen3.5 config.json not found at {cfg_path}")
    files = _qwen35_dir_weight_files(source)
    return _load_qwen35_from_shards(files, cfg_path, dtype, quant_factory=quant_factory)
