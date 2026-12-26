"""Local MOSS-Image components; no model-code execution or network downloads."""

import json
from dataclasses import fields
from pathlib import Path

import torch
from safetensors import safe_open

from .moss_image import MOSSImage, MOSSParams
from .stream_load import assign_streamed_tensor, expected_state_layout, release_file_page_cache

_ALLOWED_SAFETENSORS_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})

TEXT_TEMPLATE_VERSION = "moss-chat-thinking-v1"
ASSETS = Path(__file__).with_name("assets") / "moss_image"


def component_config(root, component):
    local = Path(root) / component / "config.json"
    return local if local.is_file() else ASSETS / f"{component}_config.json"


def text_sources(root, text_encoder_path=None, tokenizer_path=None):
    root = Path(root)
    encoder = Path(text_encoder_path) if text_encoder_path else root / "text_encoder"
    tokenizer = Path(tokenizer_path) if tokenizer_path else root / "tokenizer"
    if not tokenizer_path and not tokenizer.is_dir():
        tokenizer = ASSETS
    return encoder, tokenizer


def weight_files(source):
    source = Path(source)
    if source.is_file():
        return [source]
    single = source / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return [single]
    index = source / "diffusion_pytorch_model.safetensors.index.json"
    names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    paths = [(source / name).resolve() for name in names]
    if any(not p.is_relative_to(source.resolve()) for p in paths):
        raise ValueError(
            "Checkpoint shard paths must stay inside their model directory"
        )
    return paths


def _expected_shard_keys(source):
    source = Path(source)
    if source.is_file() or (source / "diffusion_pytorch_model.safetensors").is_file():
        return None
    index = source / "diffusion_pytorch_model.safetensors.index.json"
    raw = json.loads(index.read_text(encoding="utf-8"))
    weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid MOSS shard index weight_map: {index}")
    root = source.resolve()
    expected = {}
    for key, name in weight_map.items():
        if not isinstance(key, str) or not isinstance(name, str):
            raise ValueError(f"Invalid MOSS shard index entry in {index}")
        path = (source / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(
                "Checkpoint shard paths must stay inside their model directory"
            )
        expected.setdefault(path, set()).add(key)
    return expected


def load_transformer(root, source, dtype, *, quant_factory=None):
    root = Path(root)
    config = json.loads(
        component_config(root, "transformer").read_text(encoding="utf-8")
    )
    params = MOSSParams(
        **{f.name: config[f.name] for f in fields(MOSSParams) if f.name in config}
    )
    with torch.device("meta"):
        model = MOSSImage(params)
    weight_source = source or root / "transformer"
    expected_by_shard = _expected_shard_keys(weight_source)
    files = weight_files(weight_source)

    # Pass 1: inspect shard headers (0 weight bytes allocated in RAM).
    all_raw_keys: set[str] = set()
    shard_keys: list[tuple[Path, list[str]]] = []
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            actual_keys = list(reader.keys())
            if expected_by_shard is not None:
                expected_keys = expected_by_shard.get(path.resolve(), set())
                actual_set = set(actual_keys)
                if actual_set != expected_keys:
                    missing = sorted(expected_keys - actual_set)
                    unexpected = sorted(actual_set - expected_keys)
                    raise ValueError(
                        f"MOSS shard {path.name} keys do not match index weight_map "
                        f"(missing={missing[:4]}, unexpected={unexpected[:4]})"
                    )
            for k in actual_keys:
                if k in all_raw_keys:
                    raise ValueError("Duplicate tensor keys in MOSS shards")
                if reader.get_slice(k).get_dtype() not in _ALLOWED_SAFETENSORS_FLOAT_DTYPES:
                    raise ValueError("Load unquantized MOSS weights, then apply SDNQ")
                all_raw_keys.add(k)
            shard_keys.append((path, actual_keys))

    prefix = ""
    for cand in ("model.diffusion_model.", "diffusion_model."):
        if all_raw_keys and all(k.startswith(cand) for k in all_raw_keys):
            prefix = cand
            break

    stripped_keys = {k[len(prefix) :] for k in all_raw_keys} if prefix else set(all_raw_keys)
    qkv_split_keys: set[str] = set()
    for i in range(params.num_layers):
        qkv_prefix = f"layers.{i}.proj."
        key = qkv_prefix + "qkv.weight"
        if key in stripped_keys:
            for name in ("q", "k", "v"):
                target = qkv_prefix + name + ".weight"
                if target in stripped_keys:
                    raise ValueError(f"Ambiguous MOSS checkpoint: both {key} and {target}")
            qkv_split_keys.add(key)

    logical_keys = set(stripped_keys)
    for key in qkv_split_keys:
        logical_keys.remove(key)
        qkv_prefix = key[: -len("qkv.weight")]
        for name in ("q", "k", "v"):
            logical_keys.add(qkv_prefix + name + ".weight")

    expected_shapes, buffer_keys, req_grad = expected_state_layout(model)
    has_rope_bands = "rope.bands" in logical_keys
    if not has_rope_bands:
        logical_keys.add("rope.bands")
    missing = sorted(set(expected_shapes.keys()) - logical_keys)
    unexpected = sorted(logical_keys - set(expected_shapes.keys()))
    if missing or unexpected:
        raise RuntimeError(
            f"Error(s) in loading state_dict for MOSSImage: "
            f"missing={missing[:6]}, unexpected={unexpected[:6]}"
        )

    quantizer = quant_factory(model) if quant_factory is not None else None

    # Pass 2: stream each tensor, cast per-tensor to `dtype`, and assign/quantize.
    converted = 0
    for path, keys in shard_keys:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for idx, raw_k in enumerate(keys, start=1):
                mapped = raw_k[len(prefix) :] if prefix else raw_k
                if mapped in qkv_split_keys:
                    weight = reader.get_tensor(raw_k)
                    if tuple(weight.shape) != (3 * params.dim, params.dim):
                        raise ValueError(
                            f"{mapped}: expected {(3 * params.dim, params.dim)}, got {tuple(weight.shape)}"
                        )
                    qkv_prefix = mapped[: -len("qkv.weight")]
                    for name, part in zip(("q", "k", "v"), weight.chunk(3, dim=0)):
                        target = qkv_prefix + name + ".weight"
                        chunk = part.to(dtype=dtype).contiguous()
                        assign_streamed_tensor(
                            model,
                            target,
                            chunk,
                            expected_shape=expected_shapes[target],
                            is_buffer=(target in buffer_keys),
                            requires_grad=req_grad.get(target, True),
                            dtype=dtype,
                            quantizer=quantizer,
                        )
                        del chunk
                    del weight
                    converted += 1
                else:
                    tensor = reader.get_tensor(raw_k)
                    # Keep rope.bands in FP32 when derived/loaded as float32; cast model weights to dtype.
                    target_dtype = None if mapped == "rope.bands" else dtype
                    assign_streamed_tensor(
                        model,
                        mapped,
                        tensor,
                        expected_shape=expected_shapes[mapped],
                        is_buffer=(mapped in buffer_keys),
                        requires_grad=req_grad.get(mapped, True),
                        dtype=target_dtype,
                        quantizer=quantizer,
                    )
                    del tensor
                if idx % 64 == 0:
                    release_file_page_cache(path)
        release_file_page_cache(path)

    if converted:
        print(f"MOSS transformer: split fused Q/K/V weights in {converted} blocks into native training tensors")
    if not has_rope_bands:
        bands = model.rope._default_bands(torch.device("cpu"))
        assign_streamed_tensor(
            model,
            "rope.bands",
            bands,
            expected_shape=expected_shapes["rope.bands"],
            is_buffer=True,
            requires_grad=False,
            dtype=None,
            quantizer=quantizer,
        )
    if quantizer is not None:
        return quantizer.finalize()
    return model


def format_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)


@torch.no_grad()
def encode_prompts(components, prompts, device, max_length):
    rows = []
    for prompt in prompts:
        text = format_prompt(components.tokenizer, prompt)
        inputs = components.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(device)
        result = components.text_encoder(**inputs, use_cache=False, return_dict=True)
        row = result.last_hidden_state[0]
        if not bool(torch.isfinite(row).all()):
            raise FloatingPointError(
                f"MOSS text encoder produced non-finite hidden states (dtype={row.dtype}); "
                "FP16 overflow detected — load the text encoder in float32/bfloat16."
            )
        rows.append(row)
    hidden = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    lengths = torch.tensor([len(row) for row in rows], device=device)
    return hidden, torch.arange(hidden.shape[1], device=device)[None] < lengths[:, None]
