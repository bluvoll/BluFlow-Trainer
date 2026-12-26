"""Shared Simple Training Mode controller (Qt-free, Electron-free).

Owns MOSS-Image LoRA Simple Mode defaults, fast header-only checkpoint
compatibility checks, expert-setting detection, view-model derivation,
and conflict-reconciling patch application for both PySide6 and Electron.
"""

from __future__ import annotations

import copy
from functools import lru_cache
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal

from ..data.caption import CAPTION_VARIANTS, JSON_MIXES, MIX_DEFAULTS
from ..gui import bridge
from ..training.quant import QUANT_PRESETS
from ..training.resolution_schedule import MAX_STAGE_LR_MUL, ResolutionSchedule

DEFAULT_MODEL_PATH = "moss-image"
DEFAULT_RUN_NAME = "moss-lora"
DEFAULT_OUTPUT_DIR = "output"
DEFAULT_RESOLUTION = 1024
DEFAULT_BATCH_SIZE = 4
DEFAULT_EPOCHS = 10
DEFAULT_MAX_STEPS = 560
DEFAULT_RANK = 16
DEFAULT_LR = 4e-4
DEFAULT_CAPTION_VARIATIONS = 15
DEFAULT_MIN_TAGS_KEPT = 3
DEFAULT_STAGED_TIERS = (512, 768, 1024)
DEFAULT_STAGED_SHARES = (0.2, 0.2, 0.6)
DEFAULT_STAGED_LR_MULS = {512: 0.8, 768: 0.9}

ANIMA_DEFAULT_MODEL_PATH = "anima"
ANIMA_DEFAULT_RUN_NAME = "anima-lora"
ANIMA_DEFAULT_BATCH_SIZE = 10
ANIMA_DEFAULT_EPOCHS = 20
ANIMA_DEFAULT_RANK = 16
ANIMA_DEFAULT_LR = 2e-5
ANIMA_DEFAULT_BUCKET_RESO_STEPS = 16

SIMPLE_MODEL_FAMILIES: tuple[str, ...] = ("moss_image", "anima")

SIMPLE_CAPTION_MODES: tuple[str, ...] = (
    "tags",
    "nl",
    "mixed",
    "mixed_json",
    "mixed_json_layout",
)
SIMPLE_MIXED_MODES: tuple[str, ...] = ("mixed", "mixed_json", "mixed_json_layout")
CAPTION_WEIGHT_LABELS: dict[str, str] = {
    "tags": "Tags",
    "nl": "Natural language",
    "tags_nl": "Tags + NL",
    "nl_tags": "NL + tags",
    "tags_moss_long": "Tags + long prose",
    "moss_long_tags": "Long prose + tags",
    "moss_short": "Short prose",
    "moss_medium": "Medium prose",
    "moss_long": "Long prose",
    "layout": "Boxes + medium",
    "layout_long": "Boxes + long",
}

SIMPLE_DEFAULT_SUMMARY = (
    "Standard UINT8/BF16 · MOSS timesteps · AdamW8bit + Kahan + ReREX · "
    "UINT8 cached Qwen3.5 · bucket step 32 · dedup · compile default"
)
ANIMA_DEFAULT_SUMMARY = (
    "Native BF16 · Sigmoid 1.2 · shift 1.0 · AdamW8bit + Kahan + ReREX · "
    "Live frozen Qwen3-0.6B · bucket step 16 · dedup · compile default"
)

_ALLOWED_WEIGHT_DTYPES = frozenset({"BF16", "F16", "F32"})

_ROLE_LABELS = {
    "transformer": "MOSS transformer",
    "text_encoder": "Qwen3.5 text encoder",
}

_ROLE_ADVICE = {
    "transformer": (
        "Select an unquantized BF16/FP16 MOSS-Image transformer checkpoint instead "
        "(the trainer applies SDNQ quantization automatically)."
    ),
    "text_encoder": (
        "Select an unquantized BF16/FP16 Qwen3.5-9B text encoder checkpoint instead "
        "(Simple Mode applies SDNQ UINT8 quantization and caches text embeddings before training)."
    ),
}

_PATCH_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "model_family": ("modelFamily", "model_family"),
    "model_source_mode": ("modelSourceMode", "model_source_mode"),
    "model_path": ("modelPath", "model_path"),
    "transformer_path": ("transformerPath", "transformer_path"),
    "text_encoder_path": ("textEncoderPath", "text_encoder_path"),
    "vae_path": ("vaePath", "vae_path"),
    "run_name": ("runName", "run_name"),
    "output_dir": ("outputDir", "output_dir"),
    "datasets": ("datasets",),
    "batching_mode": ("batchingMode", "batching_mode"),
    "resolution_mode": ("resolutionMode", "resolution_mode"),
    "resolution_rows": ("resolutionRows", "resolution_rows"),
    "stage_unit": ("stageUnit", "stage_unit"),
    "length_unit": ("lengthUnit", "length_unit"),
    "length_value": ("lengthValue", "length_value"),
    "rank": ("rank",),
    "lr": ("lr",),
    "caption_variations": ("captionVariations", "caption_variations"),
    "caption_mode": ("captionMode", "caption_mode"),
    "mixed_weights": ("mixedWeights", "mixed_weights"),
    "shuffle_tags": ("shuffleTags", "shuffle_tags"),
    "shuffle_keep_first_n": ("shuffleKeepFirstN", "shuffle_keep_first_n"),
    "tag_dropout": ("tagDropout", "tag_dropout", "tag_dropout_percent"),
    "min_tags_kept": ("minTagsKept", "min_tags_kept"),
    "caption_dropout": ("captionDropout", "caption_dropout", "caption_dropout_percent"),
    "protected_tags": ("protectedTags", "protected_tags"),
    "nl_shuffle_sentences": ("nlShuffleSentences", "nl_shuffle_sentences"),
    "nl_keep_first_sentence": ("nlKeepFirstSentence", "nl_keep_first_sentence"),
}
_ALL_PATCH_KEYS = frozenset(
    alias for aliases in _PATCH_KEY_ALIASES.values() for alias in aliases
)


def _resolve_platform(platform: str | None) -> str:
    return sys.platform if platform is None else platform


def _gpu_supports_ampere_features(
    sm_capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when the active GPU supports SM 8.0+ features (native BF16 + FA2).

    Returns True when CUDA is unavailable so headless/CPU GUI tests keep existing defaults.
    """
    if sm_capability is not None:
        return tuple(sm_capability) >= (8, 0)
    try:
        import torch

        if not torch.cuda.is_available():
            return True
        if torch.cuda.get_device_capability() < (8, 0):
            return False
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return True


def has_flash_attn() -> bool:
    """Return True if the optional flash_attn package is importable."""
    try:
        return importlib.util.find_spec("flash_attn") is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def default_packed_attention(
    platform: str | None = None,
    *,
    sm_capability: tuple[int, int] | None = None,
) -> str:
    """Preferred attention backend for Packed Native / Staged MOSS training."""
    if not _gpu_supports_ampere_features(sm_capability):
        return "sdpa"
    return "flash_attn_2" if _resolve_platform(platform) == "win32" else "torch_varlen"


def default_bucketing_attention(
    platform: str | None = None,
    *,
    flash_attn_available: bool | None = None,
    sm_capability: tuple[int, int] | None = None,
) -> str:
    """Preferred attention backend for standard Bucketing MOSS training."""
    if not _gpu_supports_ampere_features(sm_capability):
        return "sdpa"
    if _resolve_platform(platform) == "win32":
        avail = (
            has_flash_attn()
            if flash_attn_available is None
            else bool(flash_attn_available)
        )
        return "flash_attn_2" if avail else "sdpa"
    return "torch_varlen"


def windows_flash_attn_error(
    flat: dict[str, Any],
    platform: str | None = None,
    *,
    flash_attn_available: bool | None = None,
) -> str | None:
    """Return a blocking Windows attention error when Flash Attention is missing."""
    if _resolve_platform(platform) != "win32":
        return None
    avail = (
        has_flash_attn()
        if flash_attn_available is None
        else bool(flash_attn_available)
    )
    packed = bool(flat.get("train.pack_resolutions"))
    backend = str(flat.get("train.attention_backend") or "sdpa")
    if backend == "torch_varlen":
        return (
            "torch_varlen is unavailable on Windows. Use Packed Native with "
            "flash_attn_2 (requires a compatible flash_attn wheel) or switch "
            "Batching to Bucketing (sdpa)."
        )
    if packed and backend != "flash_attn_2":
        return (
            "Packed Native and Staged training on Windows require "
            "attention_backend='flash_attn_2' with a compatible flash_attn wheel, "
            "or switch Batching to Bucketing."
        )
    if (packed or backend == "flash_attn_2") and not avail:
        return (
            "flash_attn is not installed in this Python environment. Packed Native "
            "and Staged training on Windows require a compatible flash_attn wheel "
            "for flash_attn_2 — install flash_attn or switch Batching to Bucketing (sdpa)."
        )
    return None


def simple_defaults(
    platform: str | None = None,
    model_family: str = "moss_image",
    *,
    sm_capability: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Return a fresh, normalized Simple Mode flat config for MOSS-Image or Anima LoRA."""
    from .config import normalize

    family = str(model_family or "moss_image").strip().lower()
    if family not in SIMPLE_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported Simple Mode model_family: {model_family!r} "
            f"(expected one of {SIMPLE_MODEL_FAMILIES})"
        )

    pre_ampere = not _gpu_supports_ampere_features(sm_capability)
    resolved_platform = _resolve_platform(platform)
    pack_default = not (pre_ampere and resolved_platform == "win32")

    flat = bridge.defaults("adamw8bit")
    if family == "anima":
        flat.update(
            {
                "train.model_family": "anima",
                "train.model_path": ANIMA_DEFAULT_MODEL_PATH,
                "train.transformer_path": None,
                "train.text_encoder_path": None,
                "train.vae_path": None,
                "train.tokenizer_path": None,
                "train.tokenizer_2_path": None,
                "train.dtype": "float16" if pre_ampere else "bfloat16",
                "train.save_dtype": "bfloat16" if pre_ampere else None,
                "train.compile": None if pre_ampere else "default",
                "train.compile_regional": True,
                "train.moss_qkv_format": "auto",
                "train.cache_text_embeddings": False,
                "train.offload_text_encoder": False,
                "train.caption_variations": 0,
                "train.pack_resolutions": pack_default,
                "train.pack_mode": "samples",
                "train.attention_backend": default_packed_attention(
                    platform, sm_capability=sm_capability
                ),
                "train.epochs": ANIMA_DEFAULT_EPOCHS,
                "train.max_steps": None,
                "train.batch_size": ANIMA_DEFAULT_BATCH_SIZE,
                "train.run_name": ANIMA_DEFAULT_RUN_NAME,
                "train.output_dir": DEFAULT_OUTPUT_DIR,
                "adapter.kind": "lora",
                "adapter.rank": ANIMA_DEFAULT_RANK,
                "adapter.alpha": float(ANIMA_DEFAULT_RANK),
                "adapter.dtype": "float32" if pre_ampere else "bfloat16",
                "adapter.loraplus_lr_ratio": 1.0,
                "adapter.init": "random",
                "adapter.moss_train_text_refiner": False,
                "adapter.anima_train_llm_adapter": False,
                "quant.preset": "standard" if pre_ampere else "custom",
                **(
                    {f"quant.{k}": v for k, v in QUANT_PRESETS["standard"].items()}
                    if pre_ampere
                    else {"quant.backend": "sdnq", "quant.mode": "none"}
                ),
                "quant.quantize_text_encoder": True if pre_ampere else False,
                "quant.text_encoder_weights_dtype": "uint8" if pre_ampere else None,
                "quant.skip_policy": "default",
                "quant.extra_skip": [],
                "flow.timestep_sample_method": "logit_normal",
                "flow.sigmoid_scale": 1.2,
                "flow.shift": 1.0,
                "flow.res_shift": False,
                "flow.flux_shift": False,
                "flow.cabal_shift": False,
                "flow.hf_scale": 0.0,
                "optimizer.kind": "adamw8bit",
                "optimizer.lr": ANIMA_DEFAULT_LR,
                "optimizer.quantize_state": True,
                "optimizer.use_kahan": False if pre_ampere else True,
                "schedule.kind": "rerex",
                "schedule.warmup_steps": 5,
                "dataset.source": "latents",
                "dataset.path": None,
                "dataset.subsets": [],
                "dataset.resolution": DEFAULT_RESOLUTION,
                "dataset.resolutions": None,
                "dataset.bucket_reso_steps": ANIMA_DEFAULT_BUCKET_RESO_STEPS,
                "dataset.tier_collapse": "dedup",
                "dataset.cache_validation": "warn",
                "resolution_schedule.enabled": False,
                "resolution_schedule.save_stage_end": True,
                "resolution_schedule.restart_lr_each_stage": True,
                "resolution_schedule.unit": "steps",
                "resolution_schedule.stages": [],
            }
        )
        return normalize(flat)

    flat.update(
        {
            "train.model_family": "moss_image",
            "train.model_path": DEFAULT_MODEL_PATH,
            "train.transformer_path": None,
            "train.text_encoder_path": None,
            "train.vae_path": None,
            "train.tokenizer_path": None,
            "train.dtype": "float16" if pre_ampere else "bfloat16",
            "train.save_dtype": "bfloat16" if pre_ampere else None,
            "train.compile": None if pre_ampere else "default",
            "train.compile_regional": True,
            "train.moss_qkv_format": "separated",
            "train.cache_text_embeddings": True,
            "train.caption_variations": 15,
            "train.pack_resolutions": pack_default,
            "train.pack_mode": "samples",
            "train.attention_backend": default_packed_attention(
                platform, sm_capability=sm_capability
            ),
            "train.epochs": DEFAULT_EPOCHS,
            "train.max_steps": None,
            "train.batch_size": DEFAULT_BATCH_SIZE,
            "train.run_name": DEFAULT_RUN_NAME,
            "train.output_dir": DEFAULT_OUTPUT_DIR,
            "adapter.kind": "lora",
            "adapter.rank": DEFAULT_RANK,
            "adapter.alpha": float(DEFAULT_RANK),
            "adapter.dtype": "float32" if pre_ampere else "bfloat16",
            "adapter.loraplus_lr_ratio": 1.0,
            "adapter.moss_train_text_refiner": False,
            "quant.preset": "standard",
            **{f"quant.{k}": v for k, v in QUANT_PRESETS["standard"].items()},
            "quant.quantize_text_encoder": True,
            "quant.text_encoder_weights_dtype": "uint8",
            "quant.skip_policy": "default",
            "quant.extra_skip": [],
            "flow.timestep_sample_method": "moss",
            "flow.res_shift": True,
            "flow.shift": 1.0,
            "flow.flux_shift": False,
            "flow.cabal_shift": False,
            "flow.sigmoid_scale": 1.0,
            "flow.hf_scale": 0.0,
            "optimizer.kind": "adamw8bit",
            "optimizer.lr": DEFAULT_LR,
            "optimizer.quantize_state": True,
            "optimizer.use_kahan": False if pre_ampere else True,
            "schedule.kind": "rerex",
            "schedule.warmup_steps": 5,
            "dataset.source": "latents",
            "dataset.path": None,
            "dataset.subsets": [],
            "dataset.resolution": DEFAULT_RESOLUTION,
            "dataset.resolutions": None,
            "dataset.bucket_reso_steps": 32,
            "dataset.tier_collapse": "dedup",
            "dataset.cache_validation": "warn",
            "resolution_schedule.enabled": False,
            "resolution_schedule.save_stage_end": True,
            "resolution_schedule.restart_lr_each_stage": True,
            "resolution_schedule.unit": "steps",
            "resolution_schedule.stages": [],
        }
    )
    return normalize(flat)


# ------------------------------------------------ header-only checkpoint guard


def _filename_convrot_hint(
    path: Path, role: Literal["transformer", "text_encoder"]
) -> tuple[bool, str | None]:
    if "convrot" in path.name.lower():
        label = _ROLE_LABELS[role]
        return (
            False,
            f"Incompatible {label} path ({path.name}): filename indicates a "
            f"pre-quantized ConvRot checkpoint. {_ROLE_ADVICE[role]}",
        )
    return True, None


def _decode_comfy_quant_label(raw_tensor: Any) -> str:
    try:
        values = raw_tensor.reshape(-1).tolist()
        conf = json.loads(bytes(int(b) & 0xFF for b in values).decode("utf-8"))
        if isinstance(conf, dict):
            fmt = str(conf.get("format") or "").strip()
            is_convrot = bool(conf.get("convrot"))
            if is_convrot and "convrot" not in fmt.lower():
                return f"{fmt} (convrot)" if fmt else "int8_convrot"
            if fmt:
                return fmt
    except Exception:
        pass
    return "comfy_quant"


@lru_cache(maxsize=256)
def _inspect_safetensors_cached(
    resolved_path: str,
    mtime_ns: int,
    size: int,
    role: Literal["transformer", "text_encoder"],
) -> tuple[bool, str | None]:
    del mtime_ns, size  # cache key discriminator only
    from safetensors import safe_open

    path = Path(resolved_path)
    label = _ROLE_LABELS[role]
    advice = _ROLE_ADVICE[role]
    try:
        with safe_open(resolved_path, framework="pt") as reader:
            keys = sorted(reader.keys())
            for key in keys:
                if key.endswith(".comfy_quant"):
                    fmt = _decode_comfy_quant_label(reader.get_tensor(key))
                    return (
                        False,
                        f"Incompatible {label} checkpoint ({path.name}): "
                        f"pre-quantized {fmt!r} metadata detected at {key}. {advice}",
                    )
            for key in keys:
                if not key.endswith(".weight"):
                    continue
                dtype = reader.get_slice(key).get_dtype()
                if dtype not in _ALLOWED_WEIGHT_DTYPES:
                    return (
                        False,
                        f"Incompatible {label} checkpoint ({path.name}): "
                        f"pre-quantized weight dtype {dtype!r} detected at {key} "
                        f"(expected BF16/FP16/FP32). {advice}",
                    )
        return True, None
    except Exception:
        return _filename_convrot_hint(path, role)


def clear_checkpoint_compat_cache() -> None:
    """Clear the cached safetensors header inspection results."""
    _inspect_safetensors_cached.cache_clear()


def _resolve_dir_shards(directory: Path) -> list[Path]:
    for single_name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        candidate = directory / single_name
        if candidate.is_file():
            return [candidate]
    index_candidates = [
        directory / "diffusion_pytorch_model.safetensors.index.json",
        directory / "model.safetensors.index.json",
        *sorted(directory.glob("*.safetensors.index.json")),
    ]
    root = directory.resolve()
    seen_index: set[Path] = set()
    for idx in index_candidates:
        if idx in seen_index or not idx.is_file():
            continue
        seen_index.add(idx)
        try:
            raw = json.loads(idx.read_text(encoding="utf-8"))
            weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                continue
            shards: list[Path] = []
            for name in sorted(set(weight_map.values())):
                if not isinstance(name, str):
                    continue
                shard = (directory / name).resolve()
                if shard.is_relative_to(root) and shard.is_file():
                    shards.append(shard)
            if shards:
                return shards
        except (OSError, ValueError, TypeError):
            continue
    return sorted(p for p in directory.glob("*.safetensors") if p.is_file())


def inspect_checkpoint_compat(
    path: str | None,
    role: Literal["transformer", "text_encoder"],
) -> tuple[bool, str | None]:
    """Inspect a safetensors checkpoint or sharded directory for pre-quantized weights.

    Uses header-only ``safetensors.safe_open`` cached by ``(resolved_path, mtime_ns, size)``
    so repeated UI refreshes cost ~0 ms and never load weights into RAM.
    """
    if role not in _ROLE_LABELS:
        raise ValueError(f"Unknown checkpoint role: {role!r}")
    text = str(path or "").strip()
    if not text:
        return True, None
    target = Path(text).expanduser()
    if not target.exists():
        return _filename_convrot_hint(target, role)
    if target.is_file():
        if target.suffix.lower() != ".safetensors":
            return _filename_convrot_hint(target, role)
        try:
            resolved = target.resolve()
            st = resolved.stat()
        except OSError:
            return _filename_convrot_hint(target, role)
        return _inspect_safetensors_cached(str(resolved), st.st_mtime_ns, st.st_size, role)
    if target.is_dir():
        for shard in _resolve_dir_shards(target):
            try:
                resolved = shard.resolve()
                st = resolved.stat()
            except OSError:
                continue
            ok, err = _inspect_safetensors_cached(
                str(resolved), st.st_mtime_ns, st.st_size, role
            )
            if not ok:
                return False, err
    return True, None


def checkpoint_field_errors(
    flat: dict[str, Any],
    *,
    include_text_encoder: bool = True,
) -> dict[str, str | None]:
    """Return per-field compatibility errors for transformer and text encoder."""
    model_path = str(flat.get("train.model_path") or "").strip()
    transformer_path = str(flat.get("train.transformer_path") or "").strip()
    text_encoder_path = str(flat.get("train.text_encoder_path") or "").strip()

    transformer_err: str | None = None
    if transformer_path:
        _, transformer_err = inspect_checkpoint_compat(transformer_path, "transformer")
    elif model_path:
        mp = Path(model_path).expanduser()
        candidate = mp / "transformer" if mp.is_dir() else mp
        if candidate.exists():
            _, transformer_err = inspect_checkpoint_compat(str(candidate), "transformer")

    text_encoder_err: str | None = None
    if include_text_encoder:
        if text_encoder_path:
            _, text_encoder_err = inspect_checkpoint_compat(
                text_encoder_path, "text_encoder"
            )
        elif model_path:
            candidate = Path(model_path).expanduser() / "text_encoder"
            if candidate.exists():
                _, text_encoder_err = inspect_checkpoint_compat(
                    str(candidate), "text_encoder"
                )

    return {
        "transformer_path": transformer_err,
        "text_encoder_path": text_encoder_err,
    }


def checkpoint_compat_errors(
    flat: dict[str, Any],
    *,
    include_text_encoder: bool = True,
    platform: str | None = None,
    include_windows_flash_attn: bool = False,
    flash_attn_available: bool | None = None,
) -> list[str]:
    """Return blocking compatibility error strings for the current config."""
    field_errs = checkpoint_field_errors(
        flat, include_text_encoder=include_text_encoder
    )
    errors = [
        err
        for err in (field_errs["transformer_path"], field_errs["text_encoder_path"])
        if err
    ]
    if include_windows_flash_attn:
        win_err = windows_flash_attn_error(
            flat, platform=platform, flash_attn_available=flash_attn_available
        )
        if win_err:
            errors.append(win_err)
    return errors


def compat_advisories(
    flat: dict[str, Any],
    *,
    ui_mode: str = "expert",
    platform: str | None = None,
    flash_attn_available: bool | None = None,
) -> list[tuple[str, str]]:
    """Return ``('error', msg)`` advisories for ``evaluate()`` and Qt preflight."""
    is_simple = ui_mode == "simple"
    errors = checkpoint_compat_errors(
        flat,
        include_text_encoder=is_simple,
        platform=platform,
        include_windows_flash_attn=is_simple,
        flash_attn_available=flash_attn_available,
    )
    return [("error", msg) for msg in errors]


# ------------------------------------------------ expert setting detection


def detect_expert_settings(flat: dict[str, Any]) -> list[str]:
    """Return human-readable reasons why ``flat`` uses settings outside Simple Mode."""
    reasons: list[str] = []

    family = flat.get("train.model_family") or "auto"
    is_anima = family == "anima"
    if family not in ("auto", "moss_image", "anima"):
        reasons.append(f"Non-MOSS/Anima model family ({family})")

    adapter_kind = flat.get("adapter.kind", "none")
    if adapter_kind in (None, "", "none"):
        reasons.append("Full Finetuning (adapter.kind = 'none')")
    elif adapter_kind != "lora":
        if adapter_kind == "lycoris_lora":
            algo = flat.get("adapter.lycoris_algo") or "locon"
            reasons.append(f"LyCORIS adapter ({algo})")
        else:
            reasons.append(f"Non-LoRA adapter ({adapter_kind})")
    else:
        loraplus = flat.get("adapter.loraplus_lr_ratio", 1.0)
        if (
            loraplus is not None
            and not isinstance(loraplus, bool)
            and not math.isclose(float(loraplus), 1.0, abs_tol=1e-9)
        ):
            reasons.append(f"LoRA+ learning rate ratio ({float(loraplus):g}x)")
        rank = flat.get("adapter.rank")
        alpha = flat.get("adapter.alpha")
        if (
            rank is not None
            and alpha is not None
            and not isinstance(rank, bool)
            and not isinstance(alpha, bool)
            and not math.isclose(float(rank), float(alpha), abs_tol=1e-9)
        ):
            reasons.append(f"Custom LoRA alpha ({float(alpha):g} != rank {rank})")
        adapter_init = flat.get("adapter.init") or "random"
        if adapter_init != "random":
            reasons.append(f"Custom LoRA initialization (adapter.init = {adapter_init!r})")

    if is_anima:
        if adapter_kind not in (None, "", "none") and bool(
            flat.get("adapter.anima_train_llm_adapter", False)
        ):
            reasons.append("Anima LLM adapter training (adapter.anima_train_llm_adapter)")
    else:
        if adapter_kind not in (None, "", "none") and bool(
            flat.get("adapter.moss_train_text_refiner", False)
        ):
            reasons.append("MOSS text refiner adapter training")

    quant_backend = flat.get("quant.backend", "sdnq")
    quant_mode = flat.get("quant.mode", "none")
    quant_preset = flat.get("quant.preset", "custom")
    if is_anima:
        if quant_backend == "convrot":
            reasons.append("ConvRot quantization backend")
        elif quant_mode == "training":
            reasons.append("Quantized full-finetuning mode (quant.mode = 'training')")
        elif quant_mode != "none":
            reasons.append(
                f"Quantized Anima base (mode={quant_mode}, "
                f"dtype={flat.get('quant.weights_dtype', 'int8')})"
            )
        if bool(flat.get("quant.quantize_text_encoder", False)):
            reasons.append("Quantized Qwen3-0.6B text encoder (quant.quantize_text_encoder)")
    else:
        if quant_backend == "convrot":
            reasons.append("ConvRot quantization backend")
        elif quant_mode == "training":
            reasons.append("Quantized full-finetuning mode (quant.mode = 'training')")
        elif quant_preset in ("balanced", "fast"):
            reasons.append(f"Quantization preset '{quant_preset}'")
        elif quant_preset != "standard":
            reasons.append(
                f"Custom quantization (mode={quant_mode}, "
                f"dtype={flat.get('quant.weights_dtype', 'int8')})"
            )

        quantize_te = bool(flat.get("quant.quantize_text_encoder", False))
        te_dtype = flat.get("quant.text_encoder_weights_dtype")
        if not quantize_te:
            reasons.append("Unquantized text encoder (quant.quantize_text_encoder = false)")
        elif te_dtype not in (None, "uint8", "int8"):
            reasons.append(f"Custom text encoder quantization dtype ({te_dtype})")

    skip_policy = flat.get("quant.skip_policy") or "default"
    if skip_policy != "default":
        reasons.append(f"Custom quantization skip policy ({skip_policy})")
    extra_skip = flat.get("quant.extra_skip") or []
    if extra_skip:
        reasons.append(f"Custom quantization extra_skip ({len(extra_skip)} pattern(s))")

    if bool(flat.get("block_lr.enabled", False)):
        reasons.append("Block LR multipliers (block_lr.enabled)")

    comp_lrs = sorted(
        k.removeprefix("component_lr.")
        for k, v in flat.items()
        if k.startswith("component_lr.") and v is not None
    )
    if comp_lrs:
        reasons.append(f"Component LR overrides ({', '.join(comp_lrs)})")

    hf_scale = flat.get("flow.hf_scale") or 0.0
    if not isinstance(hf_scale, bool) and float(hf_scale) > 0.0:
        reasons.append(f"High-frequency loss (flow.hf_scale = {float(hf_scale):g})")

    paired_scale = flat.get("paired_texture.scale") or 0.0
    if not isinstance(paired_scale, bool) and float(paired_scale) > 0.0:
        reasons.append(
            f"Paired texture loss (paired_texture.scale = {float(paired_scale):g})"
        )

    if bool(flat.get("perceptual.enabled", False)):
        reasons.append("Perceptual loss (perceptual.enabled)")
    if bool(flat.get("flow.use_ot", False)):
        reasons.append("Optimal transport batch coupling (flow.use_ot)")

    ts_method = flat.get("flow.timestep_sample_method") or "logit_normal"
    if is_anima:
        if ts_method != "logit_normal":
            reasons.append(f"Custom timestep sampler ({ts_method})")
    else:
        if ts_method != "moss":
            reasons.append(f"Custom timestep sampler ({ts_method})")

    grad_align = flat.get("train.grad_align") or "none"
    if grad_align != "none":
        reasons.append(f"Gradient alignment (train.grad_align = {grad_align!r})")

    curriculum = flat.get("curriculum") or []
    if curriculum:
        reasons.append(f"Training curriculum ({len(curriculum)} phase(s))")
    has_mask_path = bool(str(flat.get("dataset.mask_path") or "").strip()) or any(
        isinstance(s, dict) and bool(str(s.get("mask_path") or "").strip())
        for s in (flat.get("dataset.subsets") or [])
    )
    if bool(flat.get("dataset.use_masks", True)) and has_mask_path:
        reasons.append("Loss masks (dataset.use_masks / mask_path)")
    if flat.get("keymask.mode") in ("positive", "competitive"):
        reasons.append(f"Keymask attention loss (keymask.mode = '{flat['keymask.mode']}')")
    if flat.get("train.pack_mode") == "tokens":
        reasons.append("Token-budget packing (train.pack_mode = 'tokens')")

    opt_kind = flat.get("optimizer.kind") or "adamw"
    if opt_kind != "adamw8bit":
        reasons.append(f"Custom optimizer ({opt_kind})")
    fused_groups = flat.get("optimizer.fused_optimizer_groups") or 0
    if not isinstance(fused_groups, bool) and int(fused_groups) > 0:
        reasons.append(f"Fused optimizer groups ({int(fused_groups)})")
    if bool(flat.get("optimizer.gradient_release", False)):
        reasons.append("Gradient release (optimizer.gradient_release)")

    for key, label in (
        ("self_flow.enabled", "Experimental Self-Flow"),
        ("preserve.enabled", "Concept preservation (preserve.enabled)"),
        ("slider.enabled", "Slider training (slider.enabled)"),
        ("rti.enabled", "Region/Text Interface (rti.enabled)"),
        ("adversarial.enabled", "Adversarial loss (adversarial.enabled)"),
        ("flow.dual_timestep", "Dual timestep noising (flow.dual_timestep)"),
    ):
        if bool(flat.get(key, False)):
            reasons.append(label)

    if str(flat.get("train.resume_from") or "").strip():
        reasons.append("Resume from checkpoint (train.resume_from)")

    return reasons


# ------------------------------------------------ view model derivation


def _coerce_nonneg_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except (ValueError, TypeError):
        return default


def _coerce_unit_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)
        if not math.isfinite(parsed):
            return default
        return min(1.0, max(0.0, parsed))
    except (ValueError, TypeError):
        return default


def _normalize_protected_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = raw.replace("\n", ",").split(",")
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(item) for item in raw]
    else:
        raise ValueError("protectedTags must be a list of tag strings or comma-separated string")
    return sorted({p.strip().lower() for p in parts if p and p.strip()})


def _derive_mixed_weights(caption_mode: str, raw_weights: Any) -> dict[str, float]:
    if caption_mode in SIMPLE_MIXED_MODES:
        defaults = MIX_DEFAULTS[caption_mode]
        source = raw_weights if isinstance(raw_weights, dict) else {}
        return {
            k: (
                float(source[k])
                if k in source
                and not isinstance(source[k], bool)
                and isinstance(source[k], (int, float))
                and math.isfinite(float(source[k]))
                and float(source[k]) >= 0
                else float(default_v)
            )
            for k, default_v in defaults.items()
        }
    if caption_mode == "mixed_custom" and isinstance(raw_weights, dict):
        return {
            k: float(v)
            for k, v in raw_weights.items()
            if k in CAPTION_VARIANTS
            and not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(float(v))
            and float(v) > 0
        }
    return {}


def _captions_vary(flat: dict[str, Any]) -> bool:
    if any(
        bool(flat.get(k))
        for k in (
            "dataset.caption.shuffle_tags",
            "dataset.caption.nl_shuffle_sentences",
        )
    ):
        return True
    for k in (
        "dataset.caption.tag_dropout_percent",
        "dataset.caption.caption_dropout_percent",
    ):
        val = flat.get(k)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and float(val) > 0.0:
            return True
    mode = flat.get("dataset.caption.caption_mode") or "tags"
    if mode in MIX_DEFAULTS:
        weights = flat.get("dataset.caption.mixed_weights")
        if not isinstance(weights, dict):
            weights = MIX_DEFAULTS[mode]
        active = sum(
            1
            for v in weights.values()
            if not isinstance(v, bool)
            and isinstance(v, (int, float))
            and float(v) > 0.0
        )
        if active > 1:
            return True
    return False


def _coerce_positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except (ValueError, TypeError):
        return default


def _coerce_positive_float(value: Any, default: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed > 0 else default
    except (ValueError, TypeError):
        return default


def _clean_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


def _balanced_shares(count: int, existing: list[float | None] | None = None) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [1.0]
    if existing is None or len(existing) != count or any(
        s is None or isinstance(s, bool) or not math.isfinite(float(s)) or float(s) <= 0
        for s in existing
    ):
        if count == 3 and existing is None:
            return list(DEFAULT_STAGED_SHARES)
        base = round(1.0 / count, 6)
        shares = [base] * count
        shares[-1] = round(1.0 - sum(shares[:-1]), 6)
        return shares
    raw = [float(s) for s in existing]
    total = sum(raw)
    if math.isclose(total, 1.0, abs_tol=1e-9):
        return raw
    if math.isclose(total, 1.0, abs_tol=1e-6):
        adjusted = list(raw)
        adjusted[-1] = 1.0 - sum(adjusted[:-1])
        if adjusted[-1] > 0:
            return adjusted
    norm = [round(s / total, 6) for s in raw]
    norm[-1] = round(1.0 - sum(norm[:-1]), 6)
    if norm[-1] <= 0:
        return _balanced_shares(count, None)
    return norm


def _batch_size_for_tier(raw_bs: Any, tier: int) -> int:
    if isinstance(raw_bs, dict):
        if tier in raw_bs:
            return _coerce_positive_int(raw_bs[tier], DEFAULT_BATCH_SIZE)
        if str(tier) in raw_bs:
            return _coerce_positive_int(raw_bs[str(tier)], DEFAULT_BATCH_SIZE)
        for v in raw_bs.values():
            return _coerce_positive_int(v, DEFAULT_BATCH_SIZE)
        return DEFAULT_BATCH_SIZE
    return _coerce_positive_int(raw_bs, DEFAULT_BATCH_SIZE)


def derive_simple_view(
    flat: dict[str, Any],
    platform: str | None = None,
    *,
    auto_notes: list[str] | None = None,
    flash_attn_available: bool | None = None,
    model_source_mode: str | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable Simple Mode view model shared by Qt and Electron."""
    raw_family = str(flat.get("train.model_family") or "auto").strip().lower()
    model_family = "anima" if raw_family == "anima" else "moss_image"
    is_anima = model_family == "anima"
    default_lr = ANIMA_DEFAULT_LR if is_anima else DEFAULT_LR
    default_bs = ANIMA_DEFAULT_BATCH_SIZE if is_anima else DEFAULT_BATCH_SIZE
    default_epochs = ANIMA_DEFAULT_EPOCHS if is_anima else DEFAULT_EPOCHS
    defaults_summary = ANIMA_DEFAULT_SUMMARY if is_anima else SIMPLE_DEFAULT_SUMMARY
    live_text_encoder = not bool(flat.get("train.cache_text_embeddings"))

    transformer_path = str(flat.get("train.transformer_path") or "").strip()
    text_encoder_path = str(flat.get("train.text_encoder_path") or "").strip()
    vae_path = str(flat.get("train.vae_path") or "").strip()
    model_path = str(flat.get("train.model_path") or "").strip()
    resolved_model_source_mode = (
        "single_files"
        if any((transformer_path, text_encoder_path, vae_path))
        or model_source_mode == "single_files"
        else "directory"
    )

    raw_subsets = flat.get("dataset.subsets") or []
    if raw_subsets:
        datasets = [
            {
                "path": str(s.get("path") or ""),
                "num_repeats": (
                    float(s["num_repeats"])
                    if s.get("num_repeats") is not None
                    and not isinstance(s.get("num_repeats"), bool)
                    else 1.0
                ),
            }
            for s in raw_subsets
            if isinstance(s, dict)
        ]
    else:
        single_path = str(flat.get("dataset.path") or "").strip()
        raw_reps = flat.get("dataset.num_repeats", 1)
        reps = (
            float(raw_reps)
            if raw_reps is not None and not isinstance(raw_reps, bool)
            else 1.0
        )
        datasets = [{"path": single_path, "num_repeats": reps}] if single_path else []

    batching_mode = "packed" if flat.get("train.pack_resolutions") else "bucketing"
    attention_backend = str(flat.get("train.attention_backend") or "sdpa")

    staged = bool(flat.get("resolution_schedule.enabled"))
    raw_resolutions = flat.get("dataset.resolutions") or []
    raw_stages = flat.get("resolution_schedule.stages") or []
    stage_unit = str(flat.get("resolution_schedule.unit") or "steps")
    if stage_unit not in ("steps", "epochs", "stage_epochs"):
        stage_unit = "steps"

    if staged:
        resolution_mode = "staged"
        if raw_stages:
            tiers = [
                _coerce_positive_int(s.get("resolution"), DEFAULT_RESOLUTION)
                for s in raw_stages
                if isinstance(s, dict)
            ]
        elif raw_resolutions:
            tiers = [
                _coerce_positive_int(r, DEFAULT_RESOLUTION) for r in raw_resolutions
            ]
        else:
            tiers = list(DEFAULT_STAGED_TIERS)
    elif raw_resolutions:
        resolution_mode = "multires"
        tiers = [_coerce_positive_int(r, DEFAULT_RESOLUTION) for r in raw_resolutions]
    else:
        resolution_mode = "single"
        tiers = [_coerce_positive_int(flat.get("dataset.resolution"), DEFAULT_RESOLUTION)]

    if not tiers:
        tiers = [DEFAULT_RESOLUTION]

    stage_by_res: dict[int, dict[str, Any]] = {}
    for stage in raw_stages:
        if isinstance(stage, dict) and stage.get("resolution") is not None:
            stage_by_res[_coerce_positive_int(stage["resolution"], DEFAULT_RESOLUTION)] = stage

    default_shares = _balanced_shares(len(tiers))
    raw_bs = flat.get("train.batch_size", default_bs)
    resolution_rows: list[dict[str, Any]] = []
    for idx, tier in enumerate(tiers):
        stage = (
            raw_stages[idx]
            if staged and idx < len(raw_stages) and isinstance(raw_stages[idx], dict)
            else stage_by_res.get(tier)
        )
        share_val = (
            _coerce_positive_float(stage.get("share"), default_shares[idx])
            if stage and stage.get("share") is not None
            else default_shares[idx]
        )
        epochs_val = (
            _coerce_positive_float(stage.get("epochs"), 1.0)
            if stage and stage.get("epochs") is not None
            else 1.0
        )
        lr_mul_val = (
            _coerce_positive_float(
                stage.get("lr_mul"), DEFAULT_STAGED_LR_MULS.get(tier, 1.0)
            )
            if stage
            else DEFAULT_STAGED_LR_MULS.get(tier, 1.0)
        )
        resolution_rows.append(
            {
                "resolution": int(tier),
                "batch_size": _batch_size_for_tier(raw_bs, tier),
                "share": round(share_val, 6),
                "epochs": round(epochs_val, 6),
                "lr_mul": round(lr_mul_val, 6),
            }
        )

    if staged:
        if stage_unit == "steps":
            length_unit = "steps"
            length_value = _coerce_positive_int(
                flat.get("train.max_steps"), DEFAULT_MAX_STEPS
            )
        else:
            length_unit = "epochs"
            length_value = _coerce_positive_int(
                flat.get("train.epochs"), default_epochs
            )
    elif flat.get("train.max_steps"):
        length_unit = "steps"
        length_value = _coerce_positive_int(
            flat.get("train.max_steps"), DEFAULT_MAX_STEPS
        )
    else:
        length_unit = "epochs"
        length_value = _coerce_positive_int(flat.get("train.epochs"), default_epochs)

    rank = _coerce_positive_int(flat.get("adapter.rank"), DEFAULT_RANK)
    raw_alpha = flat.get("adapter.alpha")
    alpha = (
        float(raw_alpha)
        if raw_alpha is not None and not isinstance(raw_alpha, bool)
        else float(rank)
    )
    lr = _coerce_positive_float(flat.get("optimizer.lr"), default_lr)

    field_errors = checkpoint_field_errors(flat, include_text_encoder=True)
    compat_errors = checkpoint_compat_errors(
        flat,
        include_text_encoder=True,
        platform=platform,
        include_windows_flash_attn=True,
        flash_attn_available=flash_attn_available,
    )
    expert_reasons = detect_expert_settings(flat)
    flash_avail = (
        has_flash_attn()
        if flash_attn_available is None
        else bool(flash_attn_available)
    )

    caption_variations = _coerce_nonneg_int(
        flat.get("train.caption_variations"),
        0 if live_text_encoder else DEFAULT_CAPTION_VARIATIONS,
    )
    caption_mode = str(flat.get("dataset.caption.caption_mode") or "tags")
    mixed_weights = _derive_mixed_weights(
        caption_mode, flat.get("dataset.caption.mixed_weights")
    )
    shuffle_tags = bool(flat.get("dataset.caption.shuffle_tags", False))
    shuffle_keep_first_n = _coerce_nonneg_int(
        flat.get("dataset.caption.shuffle_keep_first_n"), 0
    )
    tag_dropout = round(
        _coerce_unit_float(flat.get("dataset.caption.tag_dropout_percent"), 0.0), 6
    )
    min_tags_kept = _coerce_nonneg_int(
        flat.get("dataset.caption.min_tags_kept"), DEFAULT_MIN_TAGS_KEPT
    )
    caption_dropout = round(
        _coerce_unit_float(flat.get("dataset.caption.caption_dropout_percent"), 0.0), 6
    )
    protected_tags = _normalize_protected_tags(
        flat.get("dataset.caption.protected_tags")
    )
    nl_shuffle_sentences = bool(flat.get("dataset.caption.nl_shuffle_sentences", False))
    nl_keep_first_sentence = bool(
        flat.get("dataset.caption.nl_keep_first_sentence", False)
    )

    return {
        "modelFamily": model_family,
        "liveTextEncoder": live_text_encoder,
        "defaultLr": default_lr,
        "modelSourceMode": resolved_model_source_mode,
        "modelPath": model_path,
        "transformerPath": transformer_path,
        "textEncoderPath": text_encoder_path,
        "vaePath": vae_path,
        "runName": str(flat.get("train.run_name") or ""),
        "outputDir": str(flat.get("train.output_dir") or DEFAULT_OUTPUT_DIR),
        "datasets": datasets,
        "batchingMode": batching_mode,
        "attentionBackend": attention_backend,
        "resolutionMode": resolution_mode,
        "resolutionRows": resolution_rows,
        "stageUnit": stage_unit,
        "lengthUnit": length_unit,
        "lengthValue": length_value,
        "rank": rank,
        "alpha": alpha,
        "lr": lr,
        "captionVariations": caption_variations,
        "captionMode": caption_mode,
        "mixedWeights": mixed_weights,
        "shuffleTags": shuffle_tags,
        "shuffleKeepFirstN": shuffle_keep_first_n,
        "tagDropout": tag_dropout,
        "minTagsKept": min_tags_kept,
        "captionDropout": caption_dropout,
        "protectedTags": protected_tags,
        "nlShuffleSentences": nl_shuffle_sentences,
        "nlKeepFirstSentence": nl_keep_first_sentence,
        "compatErrors": compat_errors,
        "fieldErrors": field_errors,
        "autoNotes": list(auto_notes or []),
        "expertReasons": expert_reasons,
        "hasExpertSettings": bool(expert_reasons),
        "flashAttnAvailable": flash_avail,
        "defaultsSummary": defaults_summary,
    }


# ------------------------------------------------ patch application & sync


def _has_patch(patch: dict[str, Any], canonical: str) -> bool:
    return any(alias in patch for alias in _PATCH_KEY_ALIASES[canonical])


def _get_patch(patch: dict[str, Any], canonical: str, default: Any = None) -> Any:
    for alias in _PATCH_KEY_ALIASES[canonical]:
        if alias in patch:
            return patch[alias]
    return default


def _coerce_strict_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _coerce_strict_unit_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{label} must be between 0.0 and 1.0")
    return float(value)


def _coerce_strict_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _coerce_strict_positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{label} must be a positive number")
    return float(value)


def _sync_datasets(updated: dict[str, Any], prev: dict[str, Any], raw_datasets: Any) -> None:
    if not isinstance(raw_datasets, list):
        raise ValueError("datasets must be a list")
    existing_subsets = [
        s for s in (prev.get("dataset.subsets") or []) if isinstance(s, dict)
    ]
    existing_by_path: dict[str, dict[str, Any]] = {}
    for s in existing_subsets:
        p = str(s.get("path") or "").strip()
        if p and p not in existing_by_path:
            existing_by_path[p] = s

    rows: list[dict[str, Any]] = []
    for item in raw_datasets:
        if not isinstance(item, dict):
            raise ValueError("Each dataset entry must be an object")
        path = str(item.get("path") or "").strip()
        raw_rep = item.get("num_repeats", item.get("repeats", 1))
        if isinstance(raw_rep, bool) or not isinstance(raw_rep, (int, float)):
            raise ValueError("Dataset num_repeats must be a number")
        rep_float = float(raw_rep)
        if not math.isfinite(rep_float) or rep_float < 0:
            raise ValueError("Dataset num_repeats must be finite and nonnegative")
        rows.append({"path": path, "num_repeats": _clean_number(rep_float)})

    if not rows:
        updated["dataset.path"] = None
        updated["dataset.num_repeats"] = 1
        updated["dataset.subsets"] = []
        return

    if len(rows) == 1:
        row = rows[0]
        prev_sub = existing_by_path.get(row["path"])
        has_subset_meta = bool(
            prev_sub
            and (
                prev_sub.get("mask_path")
                or prev_sub.get("texture") is False
                or prev_sub.get("target_images") is not None
            )
        )
        if (
            not has_subset_meta
            and math.isclose(float(row["num_repeats"]), 1.0, abs_tol=1e-9)
        ):
            updated["dataset.path"] = row["path"] or None
            updated["dataset.num_repeats"] = 1
            updated["dataset.subsets"] = []
            return
        if not has_subset_meta and not row["path"]:
            updated["dataset.path"] = None
            updated["dataset.num_repeats"] = row["num_repeats"]
            updated["dataset.subsets"] = []
            return

    subsets: list[dict[str, Any]] = []
    for row in rows:
        p = row["path"]
        entry = copy.deepcopy(existing_by_path[p]) if p in existing_by_path else {}
        entry["path"] = p
        entry["num_repeats"] = row["num_repeats"]
        subsets.append(entry)
    updated["dataset.path"] = None
    updated["dataset.subsets"] = subsets


def _default_multires_rows(current_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first = current_rows[0] if current_rows else {
        "resolution": DEFAULT_RESOLUTION,
        "batch_size": DEFAULT_BATCH_SIZE,
    }
    res = _coerce_positive_int(first.get("resolution"), DEFAULT_RESOLUTION)
    bs = _coerce_positive_int(first.get("batch_size"), DEFAULT_BATCH_SIZE)
    other = 768 if res == 1024 else 1024
    tiers = sorted({res, other})
    shares = _balanced_shares(len(tiers))
    return [
        {
            "resolution": t,
            "batch_size": bs,
            "share": shares[i],
            "epochs": 1.0,
            "lr_mul": DEFAULT_STAGED_LR_MULS.get(t, 1.0),
        }
        for i, t in enumerate(tiers)
    ]


def _default_staged_rows(current_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bs = _coerce_positive_int(
        current_rows[0].get("batch_size") if current_rows else DEFAULT_BATCH_SIZE,
        DEFAULT_BATCH_SIZE,
    )
    return [
        {
            "resolution": tier,
            "batch_size": bs,
            "share": share,
            "epochs": 1.0,
            "lr_mul": DEFAULT_STAGED_LR_MULS.get(tier, 1.0),
        }
        for tier, share in zip(DEFAULT_STAGED_TIERS, DEFAULT_STAGED_SHARES)
    ]


def _parse_resolution_rows(raw_rows: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("resolutionRows must be a non-empty list")
    parsed: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError("Each resolution row must be an object")
        res = _coerce_strict_positive_int(row.get("resolution"), "Resolution")
        bs = _coerce_strict_positive_int(row.get("batch_size"), "Batch size")
        raw_share = row.get("share")
        share = (
            None
            if raw_share is None
            else _coerce_strict_positive_float(raw_share, "Stage share")
        )
        raw_epochs = row.get("epochs")
        epochs = (
            None
            if raw_epochs is None
            else _coerce_strict_positive_float(raw_epochs, "Stage epochs")
        )
        raw_lr_mul = row.get("lr_mul", DEFAULT_STAGED_LR_MULS.get(res, 1.0))
        lr_mul = _coerce_strict_positive_float(raw_lr_mul, "Stage lr_mul")
        if lr_mul > MAX_STAGE_LR_MUL:
            raise ValueError(
                f"Stage lr_mul must be at most {MAX_STAGE_LR_MUL} (300%)"
            )
        parsed.append(
            {
                "resolution": res,
                "batch_size": bs,
                "share": share,
                "epochs": epochs,
                "lr_mul": lr_mul,
            }
        )
    return parsed


def apply_simple_patch(
    flat: dict[str, Any],
    patch: dict[str, Any],
    platform: str | None = None,
    *,
    flash_attn_available: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply high-level Simple Mode edits onto ``flat`` while preserving expert keys.

    Returns ``(normalized_flat, auto_notes)`` where ``auto_notes`` explains any
    automatic conflict reconciliation performed to keep the config valid.
    """
    from .config import normalize

    if not isinstance(patch, dict):
        raise ValueError("Simple mode patch must be a dict")
    unknown = sorted(set(patch) - _ALL_PATCH_KEYS)
    if unknown:
        raise ValueError(f"Unknown simple mode patch field(s): {unknown}")

    resolved_platform = _resolve_platform(platform)
    prev = copy.deepcopy(flat)
    updated = copy.deepcopy(flat)
    view = derive_simple_view(
        prev, platform=resolved_platform, flash_attn_available=flash_attn_available
    )
    notes: list[str] = []

    def add_note(msg: str) -> None:
        if msg not in notes:
            notes.append(msg)

    # 0. Model Family switch (MOSS-Image <-> Anima)
    if _has_patch(patch, "model_family"):
        new_family = str(_get_patch(patch, "model_family") or "").strip().lower()
        if new_family not in SIMPLE_MODEL_FAMILIES:
            raise ValueError(
                f"modelFamily must be one of {SIMPLE_MODEL_FAMILIES}, got {new_family!r}"
            )
        cur_family = "anima" if prev.get("train.model_family") == "anima" else "moss_image"
        if new_family != cur_family or prev.get("train.model_family") != new_family:
            target_defaults = simple_defaults(resolved_platform, model_family=new_family)
            # Preserve datasets, output directory, caption settings, and custom run name.
            preserved_keys = (
                "dataset.path",
                "dataset.subsets",
                "dataset.num_repeats",
                "dataset.target_images",
                "dataset.mask_path",
                "train.output_dir",
                "train.pack_resolutions",
                "train.attention_backend",
            )
            for k in preserved_keys:
                if k in prev:
                    target_defaults[k] = copy.deepcopy(prev[k])
            for k, v in prev.items():
                if k.startswith("dataset.caption.") or k == bridge.IMPORTED_CAPTION:
                    target_defaults[k] = copy.deepcopy(v)
            if (
                new_family == "anima"
                and target_defaults.get("dataset.caption.caption_mode") in JSON_MIXES
            ):
                target_defaults.pop(bridge.IMPORTED_CAPTION, None)
                target_defaults["dataset.caption.caption_mode"] = "mixed"
                target_defaults["dataset.caption.mixed_weights"] = MIX_DEFAULTS["mixed"].copy()
                add_note(
                    "Switched caption mode from MOSS JSON sidecars to Mixed (tags + NL) "
                    "because JSON layout sidecars are MOSS-Image only."
                )
            prev_run = str(prev.get("train.run_name") or "").strip()
            if prev_run and prev_run not in (DEFAULT_RUN_NAME, ANIMA_DEFAULT_RUN_NAME):
                target_defaults["train.run_name"] = prev_run
            updated = target_defaults
            view = derive_simple_view(
                updated, platform=resolved_platform, flash_attn_available=flash_attn_available
            )
            if new_family == "anima":
                add_note(
                    "Switched Simple Mode to Anima LoRA defaults (native BF16, live frozen Qwen3-0.6B, "
                    "Sigmoid 1.2 / shift 1.0, bucket step 16, LR 2e-5, batch 10, 20 epochs)."
                )
            else:
                add_note(
                    "Switched Simple Mode to MOSS-Image LoRA defaults (Standard UINT8/BF16, "
                    "MOSS timesteps, UINT8 cached Qwen3.5, bucket step 32, LR 4e-4, batch 4, 10 epochs)."
                )

    active_family = "anima" if updated.get("train.model_family") == "anima" else "moss_image"
    family_default_model_path = (
        ANIMA_DEFAULT_MODEL_PATH if active_family == "anima" else DEFAULT_MODEL_PATH
    )
    family_default_epochs = (
        ANIMA_DEFAULT_EPOCHS if active_family == "anima" else DEFAULT_EPOCHS
    )

    # 1. Model source & paths
    patched_model_mode = _has_patch(patch, "model_source_mode")
    model_mode = _get_patch(patch, "model_source_mode")
    if patched_model_mode and model_mode not in ("directory", "single_files"):
        raise ValueError("modelSourceMode must be 'directory' or 'single_files'")

    for canonical, key in (
        ("transformer_path", "train.transformer_path"),
        ("text_encoder_path", "train.text_encoder_path"),
        ("vae_path", "train.vae_path"),
    ):
        if _has_patch(patch, canonical):
            raw = str(_get_patch(patch, canonical) or "").strip()
            updated[key] = raw or None

    patched_model_path = _has_patch(patch, "model_path")
    if patched_model_path:
        raw_mp = str(_get_patch(patch, "model_path") or "").strip()
        updated["train.model_path"] = raw_mp or family_default_model_path

    single_file_edited = any(
        _has_patch(patch, c) and bool(str(_get_patch(patch, c) or "").strip())
        for c in ("transformer_path", "text_encoder_path", "vae_path")
    )

    if model_mode == "directory":
        updated["train.transformer_path"] = None
        updated["train.text_encoder_path"] = None
        updated["train.vae_path"] = None
        if not str(updated.get("train.model_path") or "").strip():
            updated["train.model_path"] = family_default_model_path
    elif model_mode == "single_files" or single_file_edited:
        if (updated.get("train.model_family") or "auto") not in SIMPLE_MODEL_FAMILIES:
            updated["train.model_family"] = "moss_image"
            add_note("Set model family to MOSS-Image for Single Files mode.")
            if updated.get("flow.dual_timestep"):
                updated["flow.dual_timestep"] = False
                add_note("Disabled flow.dual_timestep because MOSS-Image does not support dual timestep noising.")
            step = updated.get("dataset.bucket_reso_steps")
            if isinstance(step, int) and not isinstance(step, bool) and step % 16 != 0:
                updated["dataset.bucket_reso_steps"] = 32
                add_note("Adjusted dataset.bucket_reso_steps to 32 (MOSS-Image requires a multiple of 16).")
        if not patched_model_path:
            tf = str(updated.get("train.transformer_path") or "").strip()
            if tf:
                parent = str(Path(tf).expanduser().parent)
                updated["train.model_path"] = (
                    parent if parent and parent != "." else family_default_model_path
                )
            elif not str(updated.get("train.model_path") or "").strip():
                updated["train.model_path"] = family_default_model_path

    # 2. Run name & output directory
    if _has_patch(patch, "run_name"):
        updated["train.run_name"] = str(_get_patch(patch, "run_name") or "").strip()
    if _has_patch(patch, "output_dir"):
        raw_out = str(_get_patch(patch, "output_dir") or "").strip()
        updated["train.output_dir"] = raw_out or DEFAULT_OUTPUT_DIR

    # 3. Datasets
    if _has_patch(patch, "datasets"):
        _sync_datasets(updated, prev, _get_patch(patch, "datasets"))

    # 4. LoRA Rank & Learning Rate
    if _has_patch(patch, "rank"):
        new_rank = _coerce_strict_positive_int(_get_patch(patch, "rank"), "LoRA rank")
        old_rank = prev.get("adapter.rank")
        old_alpha = prev.get("adapter.alpha")
        updated["adapter.rank"] = new_rank
        if old_alpha is None or (
            old_rank is not None
            and not isinstance(old_rank, bool)
            and not isinstance(old_alpha, bool)
            and math.isclose(float(old_alpha), float(old_rank), abs_tol=1e-9)
        ):
            updated["adapter.alpha"] = float(new_rank)
        if updated.get("adapter.kind", "none") in (None, "", "none"):
            updated["adapter.kind"] = "lora"
            label_family = "Anima" if active_family == "anima" else "MOSS"
            add_note(
                f"Switched training target from Full Finetuning to {label_family} LoRA "
                "because LoRA Rank was edited."
            )
            if updated.get("quant.mode") == "training":
                if active_family == "anima":
                    updated["quant.preset"] = "custom"
                    updated["quant.mode"] = "none"
                    add_note(
                        "Switched quantization from training mode to native BF16 for Anima LoRA."
                    )
                else:
                    updated["quant.preset"] = "standard"
                    updated.update(
                        {f"quant.{k}": v for k, v in QUANT_PRESETS["standard"].items()}
                    )
                    add_note(
                        "Switched quantization from training mode to SDNQ Standard "
                        "(frozen UINT8/BF16) for LoRA."
                    )

    if _has_patch(patch, "lr"):
        updated["optimizer.lr"] = _coerce_strict_positive_float(
            _get_patch(patch, "lr"), "Learning rate"
        )

    # 5. Unified Resolution, Batching, Staged & Length Sync
    patched_batching = _has_patch(patch, "batching_mode")
    patched_res_mode = _has_patch(patch, "resolution_mode")
    patched_rows = _has_patch(patch, "resolution_rows")
    patched_stage_unit = _has_patch(patch, "stage_unit")
    patched_length_unit = _has_patch(patch, "length_unit")
    patched_length_val = _has_patch(patch, "length_value")

    if any(
        (
            patched_batching,
            patched_res_mode,
            patched_rows,
            patched_stage_unit,
            patched_length_unit,
            patched_length_val,
        )
    ):
        batching_mode = (
            _get_patch(patch, "batching_mode")
            if patched_batching
            else view["batchingMode"]
        )
        res_mode = (
            _get_patch(patch, "resolution_mode")
            if patched_res_mode
            else view["resolutionMode"]
        )
        stage_unit = (
            _get_patch(patch, "stage_unit")
            if patched_stage_unit
            else view["stageUnit"]
        )
        length_unit = (
            _get_patch(patch, "length_unit")
            if patched_length_unit
            else view["lengthUnit"]
        )
        length_value = (
            _coerce_strict_positive_int(
                _get_patch(patch, "length_value"), "Training length"
            )
            if patched_length_val
            else view["lengthValue"]
        )

        if batching_mode not in ("packed", "bucketing"):
            raise ValueError("batchingMode must be 'packed' or 'bucketing'")
        if res_mode not in ("single", "multires", "staged"):
            raise ValueError("resolutionMode must be 'single', 'multires', or 'staged'")
        if stage_unit not in ("steps", "epochs", "stage_epochs"):
            raise ValueError("stageUnit must be 'steps', 'epochs', or 'stage_epochs'")
        if length_unit not in ("epochs", "steps"):
            raise ValueError("lengthUnit must be 'epochs' or 'steps'")

        rows = (
            _parse_resolution_rows(_get_patch(patch, "resolution_rows"))
            if patched_rows
            else copy.deepcopy(view["resolutionRows"])
        )

        # Bucketing <-> Staged auto-override in both directions
        if res_mode == "staged" and batching_mode != "packed":
            if patched_batching and not patched_res_mode:
                res_mode = "single" if len(rows) <= 1 else "multires"
                target_label = "Single" if res_mode == "single" else "Multi-Res"
                add_note(
                    f"Switched Resolution Mode from Staged to {target_label} "
                    "because Bucketing does not support staged resolution schedules."
                )
            else:
                batching_mode = "packed"
                attn = default_packed_attention(resolved_platform)
                add_note(
                    f"Staged resolutions use Packed Native batching ({attn}) automatically."
                )

        # Mode transition row shaping when caller didn't supply explicit rows
        if patched_res_mode and not patched_rows:
            if res_mode == "single":
                rows = [rows[0]]
            elif res_mode == "multires" and len(rows) < 2:
                rows = _default_multires_rows(rows)
            elif res_mode == "staged" and len(rows) < 2:
                rows = _default_staged_rows(rows)

        # Stage unit <-> length unit alignment
        old_stage_unit = view["stageUnit"]
        if patched_stage_unit:
            if stage_unit == "steps":
                length_unit = "steps"
            elif stage_unit == "epochs":
                length_unit = "epochs"
            # Convert existing rows smoothly between share-based and stage_epochs
            if not patched_rows and view["resolutionMode"] == "staged":
                if stage_unit == "stage_epochs" and old_stage_unit != "stage_epochs":
                    durations = [1.0] * len(rows)
                    if old_stage_unit == "epochs":
                        try:
                            share_stages = [
                                {
                                    "resolution": r["resolution"],
                                    "share": r["share"],
                                    "lr_mul": r["lr_mul"],
                                }
                                for r in rows
                            ]
                            durations = ResolutionSchedule(
                                enabled=True, stages=share_stages, unit="epochs"
                            ).budgets(
                                _coerce_positive_int(
                                    prev.get("train.epochs"), DEFAULT_EPOCHS
                                )
                            )
                        except (ValueError, TypeError):
                            pass
                    for r, dur in zip(rows, durations):
                        r["epochs"] = float(dur)
                elif old_stage_unit == "stage_epochs" and stage_unit != "stage_epochs":
                    durs = [
                        _coerce_positive_float(r.get("epochs"), 1.0) for r in rows
                    ]
                    shares = _balanced_shares(len(rows), durs)
                    for r, sh in zip(rows, shares):
                        r["share"] = sh
        elif patched_length_unit and res_mode == "staged":
            if stage_unit != "stage_epochs":
                stage_unit = "steps" if length_unit == "steps" else "epochs"
        elif (
            patched_res_mode
            and res_mode == "staged"
            and view["resolutionMode"] != "staged"
        ):
            stage_unit = "steps" if length_unit == "steps" else "epochs"

        # Apply batching & attention backend
        if batching_mode == "packed":
            updated["train.pack_resolutions"] = True
            if prev.get("train.pack_mode") == "tokens":
                add_note(
                    "Switched packing mode from token-budget ('tokens') to "
                    "per-sample ('samples')."
                )
            updated["train.pack_mode"] = "samples"
            if not _gpu_supports_ampere_features():
                allowed_packed = ("sdpa",)
            else:
                allowed_packed = (
                    ("flash_attn_2",)
                    if resolved_platform == "win32"
                    else ("torch_varlen", "flash_attn_2")
                )
            if updated.get("train.attention_backend") not in allowed_packed:
                updated["train.attention_backend"] = default_packed_attention(
                    resolved_platform
                )
            if updated.get("flow.use_ot"):
                updated["flow.use_ot"] = False
                add_note(
                    "Disabled flow.use_ot because Packed Native batching does not "
                    "support optimal transport."
                )
            if updated.get("curriculum"):
                updated["curriculum"] = []
                add_note(
                    "Cleared training curriculum because Packed Native batching "
                    "does not support curricula."
                )
        else:
            updated["train.pack_resolutions"] = False
            updated["train.pack_mode"] = "samples"
            if patched_batching or (
                resolved_platform == "win32"
                and updated.get("train.attention_backend") == "torch_varlen"
            ):
                updated["train.attention_backend"] = default_bucketing_attention(
                    resolved_platform, flash_attn_available=flash_attn_available
                )

        # Apply resolution rows & batch sizes
        if res_mode == "single":
            row = rows[0]
            updated["dataset.resolution"] = int(row["resolution"])
            updated["dataset.resolutions"] = None
            updated["resolution_schedule.enabled"] = False
            updated["train.batch_size"] = int(row["batch_size"])
        elif res_mode == "multires":
            updated["dataset.resolution"] = None
            updated["dataset.resolutions"] = [int(r["resolution"]) for r in rows]
            updated["resolution_schedule.enabled"] = False
            bs_values = [int(r["batch_size"]) for r in rows]
            if batching_mode == "packed":
                if len(set(bs_values)) > 1:
                    add_note(
                        f"Packed Multi-Res uses a single shared batch size ({bs_values[0]}) "
                        "across tiers; use Staged or Bucketing for per-resolution batch sizes."
                    )
                updated["train.batch_size"] = bs_values[0]
            elif len(set(bs_values)) == 1:
                updated["train.batch_size"] = bs_values[0]
            else:
                updated["train.batch_size"] = {
                    int(r["resolution"]): int(r["batch_size"]) for r in rows
                }
        else:  # staged
            updated["dataset.resolution"] = None
            updated["dataset.resolutions"] = [int(r["resolution"]) for r in rows]
            updated["train.batch_size"] = {
                int(r["resolution"]): int(r["batch_size"]) for r in rows
            }
            updated["resolution_schedule.enabled"] = True
            updated["resolution_schedule.unit"] = stage_unit
            if stage_unit == "stage_epochs":
                updated["resolution_schedule.stages"] = [
                    {
                        "resolution": int(r["resolution"]),
                        "epochs": _coerce_positive_float(r.get("epochs"), 1.0),
                        "lr_mul": float(r["lr_mul"]),
                    }
                    for r in rows
                ]
            else:
                shares = _balanced_shares(
                    len(rows), [r.get("share") for r in rows]
                )
                updated["resolution_schedule.stages"] = [
                    {
                        "resolution": int(r["resolution"]),
                        "share": float(sh),
                        "lr_mul": float(r["lr_mul"]),
                    }
                    for r, sh in zip(rows, shares)
                ]

            # Reconcile all staged-blocking settings cleanly
            if (updated.get("train.model_family") or "auto") not in SIMPLE_MODEL_FAMILIES:
                updated["train.model_family"] = "moss_image"
                add_note(
                    "Set model family to MOSS-Image because Staged resolutions "
                    "require MOSS-Image or Anima."
                )
                if updated.get("flow.dual_timestep"):
                    updated["flow.dual_timestep"] = False
                    add_note(
                        "Disabled flow.dual_timestep because MOSS-Image does not "
                        "support dual timestep noising."
                    )
                step = updated.get("dataset.bucket_reso_steps")
                if isinstance(step, int) and not isinstance(step, bool) and step % 16 != 0:
                    updated["dataset.bucket_reso_steps"] = 32
                    add_note(
                        "Adjusted dataset.bucket_reso_steps to 32 (MOSS-Image "
                        "requires a multiple of 16)."
                    )
            if (
                updated.get("adapter.kind") == "lycoris_lora"
                and updated.get("adapter.lycoris_algo") == "dora"
            ):
                updated["adapter.kind"] = "lora"
                add_note(
                    "Switched adapter from LyCORIS DoRA to MOSS LoRA because "
                    "Staged resolutions do not support DoRA."
                )
            if updated.get("dataset.source") != "latents":
                updated["dataset.source"] = "latents"
                add_note(
                    "Switched dataset.source to 'latents' because Staged "
                    "resolutions require cached latents."
                )
            if updated.get("optimizer.gradient_release"):
                updated["optimizer.gradient_release"] = False
                add_note(
                    "Disabled optimizer.gradient_release because it cannot combine "
                    "with Staged resolutions."
                )
            if (updated.get("optimizer.fused_optimizer_groups") or 0) > 0:
                updated["optimizer.fused_optimizer_groups"] = 0
                add_note(
                    "Disabled optimizer.fused_optimizer_groups because it cannot "
                    "combine with Staged resolutions."
                )
            for flag, label in (
                ("self_flow.enabled", "self_flow"),
                ("perceptual.enabled", "perceptual loss"),
                ("adversarial.enabled", "adversarial loss"),
                ("preserve.enabled", "concept preservation"),
                ("rti.enabled", "RTI"),
            ):
                if updated.get(flag):
                    updated[flag] = False
                    add_note(
                        f"Disabled {label} because it cannot combine with Staged resolutions."
                    )

        # Apply training length
        if res_mode == "staged":
            if stage_unit == "steps":
                if patched_length_val:
                    steps = length_value
                else:
                    existing_steps = prev.get("train.max_steps")
                    steps = (
                        _coerce_positive_int(existing_steps, DEFAULT_MAX_STEPS)
                        if existing_steps
                        else DEFAULT_MAX_STEPS
                    )
                    if steps < len(rows):
                        steps = len(rows)
                        add_note(
                            f"Increased total steps to {steps} so every resolution "
                            "stage receives at least 1 update."
                        )
                updated["train.max_steps"] = steps
            elif stage_unit == "epochs":
                if patched_length_val:
                    epochs = length_value
                else:
                    epochs = _coerce_positive_int(
                        prev.get("train.epochs"), family_default_epochs
                    )
                    if epochs < len(rows):
                        epochs = len(rows)
                        add_note(
                            f"Increased total epochs to {epochs} so every resolution "
                            "stage receives at least 1 epoch."
                        )
                updated["train.epochs"] = epochs
                updated["train.max_steps"] = None
            else:  # stage_epochs
                updated["train.max_steps"] = None
        else:
            if length_unit == "steps":
                steps = (
                    length_value
                    if patched_length_val
                    else (
                        _coerce_positive_int(
                            prev.get("train.max_steps"), DEFAULT_MAX_STEPS
                        )
                        if prev.get("train.max_steps")
                        else DEFAULT_MAX_STEPS
                    )
                )
                updated["train.max_steps"] = steps
            else:
                epochs = (
                    length_value
                    if patched_length_val
                    else _coerce_positive_int(prev.get("train.epochs"), family_default_epochs)
                )
                updated["train.epochs"] = epochs
                updated["train.max_steps"] = None

    # 6. Captions & Augmentations
    patched_caption_vars = _has_patch(patch, "caption_variations")
    patched_caption_mode = _has_patch(patch, "caption_mode")
    patched_mixed_weights = _has_patch(patch, "mixed_weights")
    patched_shuffle_tags = _has_patch(patch, "shuffle_tags")
    patched_keep_first_n = _has_patch(patch, "shuffle_keep_first_n")
    patched_tag_dropout = _has_patch(patch, "tag_dropout")
    patched_min_tags = _has_patch(patch, "min_tags_kept")
    patched_caption_dropout = _has_patch(patch, "caption_dropout")
    patched_protected_tags = _has_patch(patch, "protected_tags")
    patched_nl_shuffle = _has_patch(patch, "nl_shuffle_sentences")
    patched_nl_keep_first = _has_patch(patch, "nl_keep_first_sentence")

    if any(
        (
            patched_caption_vars,
            patched_caption_mode,
            patched_mixed_weights,
            patched_shuffle_tags,
            patched_keep_first_n,
            patched_tag_dropout,
            patched_min_tags,
            patched_caption_dropout,
            patched_protected_tags,
            patched_nl_shuffle,
            patched_nl_keep_first,
        )
    ):
        if patched_caption_vars:
            vars_count = _coerce_strict_nonneg_int(
                _get_patch(patch, "caption_variations"), "Caption variations"
            )
            updated["train.caption_variations"] = vars_count
            if (
                vars_count > 0
                and not updated.get("train.cache_text_embeddings")
                and not updated.get("slider.enabled")
            ):
                updated["train.cache_text_embeddings"] = True
                if updated.get("train.offload_text_encoder"):
                    updated["train.offload_text_encoder"] = False
                add_note(
                    "Enabled cached text embeddings because caption_variations > 0 "
                    "requires text caching."
                )

        if patched_caption_mode:
            new_mode = str(_get_patch(patch, "caption_mode") or "").strip()
            if new_mode not in SIMPLE_CAPTION_MODES:
                raise ValueError(
                    f"captionMode must be one of {SIMPLE_CAPTION_MODES}, got {new_mode!r}"
                )
            old_mode = str(prev.get("dataset.caption.caption_mode") or "tags")
            updated.pop(bridge.IMPORTED_CAPTION, None)
            updated["dataset.caption.caption_mode"] = new_mode
            if new_mode in SIMPLE_MIXED_MODES:
                if not patched_mixed_weights:
                    existing_w = prev.get("dataset.caption.mixed_weights") or {}
                    allowed = MIX_DEFAULTS[new_mode]
                    compatible = (
                        isinstance(existing_w, dict)
                        and old_mode == new_mode
                        and any(
                            existing_w.get(k, 0) for k in allowed
                        )
                        and not any(
                            v and k not in allowed for k, v in existing_w.items()
                        )
                    )
                    if not compatible:
                        if old_mode in JSON_MIXES and new_mode in JSON_MIXES:
                            medium = float(existing_w.get("moss_medium", 0)) + float(
                                existing_w.get("layout", 0)
                            )
                            new_w = {
                                k: _clean_number(float(existing_w.get(k, 0)))
                                for k in allowed
                            }
                            new_w["moss_medium"] = (
                                _clean_number(medium)
                                if new_mode == "mixed_json"
                                else 0
                            )
                            if new_mode == "mixed_json_layout":
                                new_w["layout"] = _clean_number(medium)
                            else:
                                new_w["moss_long"] = _clean_number(
                                    float(new_w["moss_long"])
                                    + float(existing_w.get("layout_long", 0))
                                )
                            updated["dataset.caption.mixed_weights"] = new_w
                        else:
                            updated["dataset.caption.mixed_weights"] = MIX_DEFAULTS[
                                new_mode
                            ].copy()
            else:
                updated["dataset.caption.mixed_weights"] = MIX_DEFAULTS["mixed"].copy()

        if patched_mixed_weights:
            raw_w = _get_patch(patch, "mixed_weights")
            if not isinstance(raw_w, dict):
                raise ValueError("mixedWeights must be an object mapping variant names to weights")
            cur_mode = str(updated.get("dataset.caption.caption_mode") or "tags")
            allowed_keys = (
                MIX_DEFAULTS[cur_mode] if cur_mode in MIX_DEFAULTS else CAPTION_VARIANTS
            )
            cleaned_w: dict[str, int | float] = {}
            for k, v in raw_w.items():
                if k not in CAPTION_VARIANTS:
                    raise ValueError(f"Unknown mixedWeights key: {k!r}")
                if (
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(float(v))
                    or float(v) < 0.0
                ):
                    raise ValueError(
                        f"mixedWeights.{k} must be finite and nonnegative"
                    )
                if cur_mode in MIX_DEFAULTS and k not in allowed_keys:
                    if float(v) > 0.0:
                        raise ValueError(f"{cur_mode} does not use mixedWeights.{k}")
                    continue
                cleaned_w[k] = _clean_number(float(v))
            if cur_mode in MIX_DEFAULTS:
                for k in MIX_DEFAULTS[cur_mode]:
                    cleaned_w.setdefault(k, 0)
            updated["dataset.caption.mixed_weights"] = cleaned_w

        if patched_shuffle_tags:
            val = _get_patch(patch, "shuffle_tags")
            if not isinstance(val, bool):
                raise ValueError("shuffleTags must be a boolean")
            updated["dataset.caption.shuffle_tags"] = val

        if patched_keep_first_n:
            updated["dataset.caption.shuffle_keep_first_n"] = _coerce_strict_nonneg_int(
                _get_patch(patch, "shuffle_keep_first_n"), "Pin first N tags"
            )

        if patched_tag_dropout:
            updated["dataset.caption.tag_dropout_percent"] = _coerce_strict_unit_float(
                _get_patch(patch, "tag_dropout"), "Tag dropout"
            )

        if patched_min_tags:
            updated["dataset.caption.min_tags_kept"] = _coerce_strict_nonneg_int(
                _get_patch(patch, "min_tags_kept"), "Min tags kept"
            )

        if patched_caption_dropout:
            updated["dataset.caption.caption_dropout_percent"] = (
                _coerce_strict_unit_float(
                    _get_patch(patch, "caption_dropout"), "Caption dropout"
                )
            )

        if patched_protected_tags:
            updated["dataset.caption.protected_tags"] = _normalize_protected_tags(
                _get_patch(patch, "protected_tags")
            )

        if patched_nl_shuffle:
            val = _get_patch(patch, "nl_shuffle_sentences")
            if not isinstance(val, bool):
                raise ValueError("nlShuffleSentences must be a boolean")
            updated["dataset.caption.nl_shuffle_sentences"] = val

        if patched_nl_keep_first:
            val = _get_patch(patch, "nl_keep_first_sentence")
            if not isinstance(val, bool):
                raise ValueError("nlKeepFirstSentence must be a boolean")
            updated["dataset.caption.nl_keep_first_sentence"] = val

        # Smart auto-reconciliation for cached text embeddings + varying captions
        if updated.get("train.cache_text_embeddings") and _captions_vary(updated):
            cur_vars = _coerce_nonneg_int(updated.get("train.caption_variations"), 0)
            if cur_vars == 0:
                if patched_caption_vars:
                    add_note(
                        "Caption variations = 0 requires fixed captions; set caption "
                        "variations >= 1 or disable caption mixing and augmentations."
                    )
                else:
                    updated["train.caption_variations"] = DEFAULT_CAPTION_VARIATIONS
                    add_note(
                        f"Set caption variations per image to {DEFAULT_CAPTION_VARIATIONS} "
                        "because cached text embeddings require >= 1 variation for mixed "
                        "or augmented captions."
                    )

    result = normalize(updated, prev)
    if result.get("resolution_schedule.enabled") and result.get(
        "resolution_schedule.unit"
    ) in ("epochs", "stage_epochs"):
        result["train.max_steps"] = None
    return result, notes
