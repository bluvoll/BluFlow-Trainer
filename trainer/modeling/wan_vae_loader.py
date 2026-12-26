"""Standalone Wan2.1 / Qwen-Image 16-channel 3D Causal VAE loader for Anima.

Supports both single-file ComfyUI/Forge safetensors exports
(e.g. ``qwen_image_vae.safetensors``) and offline diffusers directories
(``AutoencoderKLQwenImage``), with exact Wan2.1 per-channel latent normalization.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .stream_load import release_file_page_cache

ASSETS = Path(__file__).with_name("assets") / "anima"

WAN_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
)

WAN_LATENTS_STD: tuple[float, ...] = (
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
)


def _load_vae_config(config_path: Path | None = None) -> dict:
    path = config_path if config_path is not None and config_path.is_file() else ASSETS / "vae" / "config.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = {k: v for k, v in raw.items() if not k.startswith("_")}
    if "temporal_downsample" in cfg and "temperal_downsample" not in cfg:
        cfg["temperal_downsample"] = cfg.pop("temporal_downsample")
    cfg.setdefault("base_dim", 96)
    cfg.setdefault("z_dim", 16)
    cfg.setdefault("dim_mult", [1, 2, 4, 4])
    cfg.setdefault("num_res_blocks", 2)
    cfg.setdefault("attn_scales", [])
    cfg.setdefault("temperal_downsample", [False, True, True])
    cfg.setdefault("dropout", 0.0)
    cfg.setdefault("latents_mean", list(WAN_LATENTS_MEAN))
    cfg.setdefault("latents_std", list(WAN_LATENTS_STD))
    return cfg


def _get_wan_stats(vae=None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    cfg = getattr(vae, "config", None)
    mean = getattr(cfg, "latents_mean", None) if cfg is not None else None
    std = getattr(cfg, "latents_std", None) if cfg is not None else None
    if mean is None or std is None:
        return WAN_LATENTS_MEAN, WAN_LATENTS_STD
    return tuple(float(v) for v in mean), tuple(float(v) for v in std)


def _validate_wan_vae(vae, source: Path) -> None:
    z_dim = getattr(vae, "z_dim", None)
    if z_dim != 16:
        raise ValueError(f"{source}: Wan2.1 VAE must have z_dim=16, got {z_dim!r}")
    mean, std = _get_wan_stats(vae)
    if len(mean) != 16 or len(std) != 16:
        raise ValueError(
            f"{source}: Wan2.1 VAE latent stats must have length 16, "
            f"got mean={len(mean)}, std={len(std)}"
        )
    if any(not math.isfinite(v) for v in mean):
        raise ValueError(f"{source}: Wan2.1 VAE latents_mean contains non-finite values")
    if any((not math.isfinite(v)) or v <= 0.0 for v in std):
        raise ValueError(f"{source}: Wan2.1 VAE latents_std must be finite and strictly positive")


def _vae_param_ref(vae) -> torch.Tensor:
    for p in vae.parameters():
        return p
    raise ValueError("Wan2.1 VAE has no parameters")


def normalize_wan_latents(z: torch.Tensor, vae=None) -> torch.Tensor:
    """Apply exact Wan2.1 per-channel normalization: ``(z - mean) / std``."""
    mean_vals, std_vals = _get_wan_stats(vae)
    if z.ndim == 5:
        shape = (1, 16, 1, 1, 1)
    elif z.ndim == 4:
        shape = (1, 16, 1, 1)
    else:
        raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z.shape)}")
    if z.shape[1] != 16:
        raise ValueError(f"Expected 16 latent channels, got shape {tuple(z.shape)}")
    mean = torch.tensor(mean_vals, device=z.device, dtype=z.dtype).view(shape)
    std = torch.tensor(std_vals, device=z.device, dtype=z.dtype).view(shape)
    return (z - mean) / std


def denormalize_wan_latents(z: torch.Tensor, vae=None) -> torch.Tensor:
    """Invert Wan2.1 per-channel normalization: ``z * std + mean``."""
    mean_vals, std_vals = _get_wan_stats(vae)
    if z.ndim == 5:
        shape = (1, 16, 1, 1, 1)
    elif z.ndim == 4:
        shape = (1, 16, 1, 1)
    else:
        raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z.shape)}")
    if z.shape[1] != 16:
        raise ValueError(f"Expected 16 latent channels, got shape {tuple(z.shape)}")
    mean = torch.tensor(mean_vals, device=z.device, dtype=z.dtype).view(shape)
    std = torch.tensor(std_vals, device=z.device, dtype=z.dtype).view(shape)
    return z * std + mean


def load_wan_vae(source: str | Path, dtype: torch.dtype = torch.float32):
    """Load Wan2.1 / Qwen-Image 16ch VAE from a single safetensors file or diffusers dir."""
    from diffusers import AutoencoderKLQwenImage
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    source = Path(source)
    if source.is_dir():
        cfg_file = source / "config.json"
        extra_kwargs = {}
        if cfg_file.is_file():
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if "temporal_downsample" in raw and "temperal_downsample" not in raw:
                extra_kwargs["temperal_downsample"] = raw["temporal_downsample"]
        vae, info = AutoencoderKLQwenImage.from_pretrained(
            source,
            torch_dtype=dtype,
            local_files_only=True,
            output_loading_info=True,
            **extra_kwargs,
        )
        missing = list(info.get("missing_keys") or [])
        if missing:
            raise ValueError(f"{source}: incomplete Wan2.1 VAE directory; missing keys: {missing[:8]}")
        mismatched = list(info.get("mismatched_keys") or [])
        if mismatched:
            raise ValueError(f"{source}: Wan2.1 VAE directory has mismatched keys: {mismatched[:8]}")
        vae.requires_grad_(False).eval()
        for weight_file in source.glob("*.safetensors"):
            release_file_page_cache(weight_file)
        _validate_wan_vae(vae, source)
        return vae

    if not source.is_file():
        raise FileNotFoundError(f"Wan2.1 VAE file not found: {source}")

    state = load_file(str(source))
    release_file_page_cache(source)
    for prefix in ("vae.", "first_stage_model.", "module."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix) :]: v for k, v in state.items()}
            break

    if "conv1.weight" in state or "encoder.conv1.weight" in state:
        orig_count = len(state)
        state = convert_wan_vae_to_diffusers(state)
        if len(state) != orig_count:
            raise ValueError(
                f"{source}: Wan2.1 VAE conversion did not preserve all tensors "
                f"({len(state)} != {orig_count})"
            )

    sidecar = source.parent / "config.json"
    cfg = _load_vae_config(sidecar if sidecar.is_file() else None)
    with torch.device("meta"):
        vae = AutoencoderKLQwenImage(**cfg)
    vae.load_state_dict(state, strict=True, assign=True)
    del state
    vae = vae.to(dtype=dtype).requires_grad_(False).eval()
    _validate_wan_vae(vae, source)
    return vae


@torch.no_grad()
def encode_wan_vae(vae, pixel_tensor: torch.Tensor) -> torch.Tensor:
    """Encode RGB pixel tensor in ``[-1, 1]`` to FP32 Wan2.1-normalized latents.

    Args:
        vae: Loaded ``AutoencoderKLQwenImage`` (preferably in ``torch.float32``).
        pixel_tensor: ``(B, 3, H, W)`` or ``(B, 3, T, H, W)`` tensor in ``[-1, 1]``.

    Returns:
        ``(B, 16, T_lat, H // 8, W // 8)`` FP32 tensor normalized with Wan2.1 stats
        (for single images, ``(B, 16, 1, H // 8, W // 8)``).
    """
    if pixel_tensor.ndim == 4:
        x = pixel_tensor.unsqueeze(2)
    elif pixel_tensor.ndim == 5:
        x = pixel_tensor
    else:
        raise ValueError(
            f"encode_wan_vae expects 4D (B,3,H,W) or 5D (B,3,T,H,W), got {tuple(pixel_tensor.shape)}"
        )
    if x.shape[1] != 3:
        raise ValueError(f"encode_wan_vae expects 3 RGB channels, got {tuple(x.shape)}")
    if x.shape[-2] % 8 != 0 or x.shape[-1] % 8 != 0:
        raise ValueError(
            f"encode_wan_vae requires spatial dims divisible by 8, got {tuple(x.shape[-2:])}"
        )

    ref = _vae_param_ref(vae)
    x = x.to(device=ref.device, dtype=ref.dtype)
    posterior = vae.encode(x).latent_dist
    mu = posterior.mode().float()
    return normalize_wan_latents(mu, vae=vae)


@torch.no_grad()
def decode_wan_vae(vae, latent_tensor: torch.Tensor) -> torch.Tensor:
    """Decode Wan2.1-normalized latents back to RGB pixels in ``[-1, 1]``.

    Args:
        vae: Loaded ``AutoencoderKLQwenImage``.
        latent_tensor: ``(B, 16, T, H_lat, W_lat)`` or ``(B, 16, H_lat, W_lat)``.

    Returns:
        ``(B, 3, T_out, H_lat * 8, W_lat * 8)`` tensor in ``[-1, 1]``.
    """
    if latent_tensor.ndim == 4:
        z = latent_tensor.unsqueeze(2)
    elif latent_tensor.ndim == 5:
        z = latent_tensor
    else:
        raise ValueError(
            f"decode_wan_vae expects 4D (B,16,H,W) or 5D (B,16,T,H,W), got {tuple(latent_tensor.shape)}"
        )
    if z.shape[1] != 16:
        raise ValueError(f"decode_wan_vae expects 16 latent channels, got {tuple(z.shape)}")

    ref = _vae_param_ref(vae)
    z = denormalize_wan_latents(z.to(device=ref.device, dtype=torch.float32), vae=vae)
    z = z.to(dtype=ref.dtype)
    return vae.decode(z).sample
