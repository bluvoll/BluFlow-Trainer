"""Standalone FLUX.2 VAE loading, including original LDM safetensors exports."""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .stream_load import release_file_page_cache


def _validate_flux2_vae_bn(vae, source: Path) -> None:
    bn = getattr(vae, "bn", None)
    if bn is None:
        raise ValueError(f"{source}: FLUX.2 VAE is missing batch-norm normalization statistics (`bn`)")
    mean = getattr(bn, "running_mean", None)
    var = getattr(bn, "running_var", None)
    if not isinstance(mean, torch.Tensor) or not isinstance(var, torch.Tensor):
        raise ValueError(f"{source}: FLUX.2 VAE `bn` must provide running_mean and running_var tensors")
    if tuple(mean.shape) != (128,) or tuple(var.shape) != (128,):
        raise ValueError(
            f"{source}: FLUX.2 VAE `bn` stats must have shape (128,), "
            f"got running_mean={tuple(mean.shape)}, running_var={tuple(var.shape)}"
        )
    if not bool(torch.isfinite(mean).all()):
        raise ValueError(f"{source}: FLUX.2 VAE `bn.running_mean` contains non-finite values")
    if not bool(torch.isfinite(var).all()) or not bool((var > 0).all()):
        raise ValueError(
            f"{source}: FLUX.2 VAE `bn.running_var` must be finite and strictly positive"
        )
    eps = getattr(bn, "eps", None)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"{source}: FLUX.2 VAE `bn.eps` must be finite and nonnegative, got {eps!r}")


def load_flux2_vae(source, dtype=torch.float32):
    from diffusers import AutoencoderKLFlux2
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    source = Path(source)
    if source.is_dir():
        vae, info = AutoencoderKLFlux2.from_pretrained(
            source, torch_dtype=dtype, local_files_only=True, output_loading_info=True
        )
        missing = list(info.get("missing_keys") or [])
        critical_missing = [
            k for k in missing if k.startswith(("encoder.", "quant_conv.", "bn."))
        ]
        if critical_missing:
            raise ValueError(
                f"{source}: incomplete FLUX.2 VAE directory; missing required encoder/bn keys: "
                f"{critical_missing[:8]}"
            )
        mismatched = list(info.get("mismatched_keys") or [])
        if mismatched:
            raise ValueError(
                f"{source}: FLUX.2 VAE directory has mismatched keys: {mismatched[:8]}"
            )
        for weight_file in source.glob("*.safetensors"):
            release_file_page_cache(weight_file)
        _validate_flux2_vae_bn(vae, source)
        return vae
    state = load_file(str(source))
    release_file_page_cache(source)
    state = {
        k.removeprefix("first_stage_model.").removeprefix("module."): v
        for k, v in state.items()
    }
    original = "encoder.down.0.block.0.conv1.weight" in state
    if original:
        enc = [
            state[f"encoder.down.{i}.block.0.conv1.weight"].shape[0] for i in range(4)
        ]
        dec = [state[f"decoder.up.{i}.block.0.conv1.weight"].shape[0] for i in range(4)]
    else:
        enc = [
            state[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0]
            for i in range(4)
        ]
        dec = [
            state[f"decoder.up_blocks.{i}.resnets.0.conv1.weight"].shape[0]
            for i in reversed(range(4))
        ]
    config = {
        "block_out_channels": enc,
        "decoder_block_out_channels": dec,
        "latent_channels": 32,
        "layers_per_block": 2,
        "batch_norm_eps": 1e-4,
        "down_block_types": ["DownEncoderBlock2D"] * 4,
        "up_block_types": ["UpDecoderBlock2D"] * 4,
    }
    if original:
        relocated = {
            k.replace("encoder.quant_conv.", "quant_conv.").replace(
                "decoder.post_quant_conv.", "post_quant_conv."
            ): v
            for k, v in state.items()
        }
        converted = convert_ldm_vae_checkpoint(relocated, config)
        del relocated
        converted.update({k: v for k, v in state.items() if k.startswith("bn.")})
        if len(converted) != len(state):
            raise ValueError(
                "Unsupported FLUX.2 VAE tensors: conversion did not preserve all keys"
            )
        state = converted
    with torch.device("meta"):
        vae = AutoencoderKLFlux2(**config)
    vae.load_state_dict(state, strict=True, assign=True)
    del state
    vae = vae.to(dtype=dtype)
    _validate_flux2_vae_bn(vae, source)
    return vae
