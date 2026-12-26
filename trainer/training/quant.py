"""SDNQ quantization for Mage-Flow. Quantized matmul requires explicit opt-in."""

from __future__ import annotations


from dataclasses import dataclass, field, replace
import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .unlocked_fp32_linear import unlocked_mm_nn

_ADALN_ALL = ["img_mod", "txt_mod", "adaln_modulation"]
_ADALN_FIRST_BLOCK = [
    "transformer_blocks.0.img_mod.1.weight",
    "transformer_blocks.0.txt_mod.1.weight",
    ".blocks.0.adaln_modulation",
]
_MLP_DOWN_ALL = ["*.img_mlp.net.2.weight", "*.txt_mlp.net.2.weight", "ffn_down", "*.mlp.layer2.weight"]
# Supplied by SDNQ's author for Anima specifically (33 layers, ~377M params / 19.3% of the trunk)
# to keep activation-outlier MLP down-projections and early/final attention/MLP layers in BF16.
# Mapped to native AnimaTransformer module names (`blocks.{i}.*`).
_ANIMA_INT8_MM = [
    "blocks.0.self_attn.k_proj.weight",
    "blocks.0.self_attn.output_proj.weight",
    "blocks.0.self_attn.q_proj.weight",
    "blocks.0.cross_attn.q_proj.weight",
    "blocks.0.mlp.layer1.weight",
    "blocks.1.self_attn.k_proj.weight",
    "blocks.1.self_attn.v_proj.weight",
    "blocks.1.cross_attn.q_proj.weight",
    "blocks.1.mlp.layer1.weight",
    "blocks.2.self_attn.k_proj.weight",
    "blocks.2.self_attn.q_proj.weight",
    "blocks.2.self_attn.v_proj.weight",
    "blocks.2.cross_attn.q_proj.weight",
    "blocks.2.mlp.layer1.weight",
    "blocks.2.mlp.layer2.weight",
    "blocks.3.self_attn.v_proj.weight",
    "blocks.3.mlp.layer2.weight",
    "blocks.5.mlp.layer2.weight",
    "blocks.7.mlp.layer2.weight",
    "blocks.9.mlp.layer2.weight",
    "blocks.10.mlp.layer2.weight",
    "blocks.11.mlp.layer2.weight",
    "blocks.12.mlp.layer2.weight",
    "blocks.13.mlp.layer2.weight",
    "blocks.21.mlp.layer2.weight",
    "blocks.22.mlp.layer2.weight",
    "blocks.23.mlp.layer2.weight",
    "blocks.24.mlp.layer2.weight",
    "blocks.25.mlp.layer2.weight",
    "blocks.26.mlp.layer2.weight",
    "blocks.27.self_attn.k_proj.weight",
    "blocks.27.self_attn.q_proj.weight",
    "blocks.27.mlp.layer2.weight",
]
_HIGH_PRECISION = [
    "region_interface",
    "time_text_embed",
    "img_in",
    "txt_in",
    "txt_norm",
    "norm_out",
    "proj_out",
    "pos_embed",
]
SKIP_POLICIES = ("default", "first_block_adaln", "all_adaln", "anima_int8_mm", "mlp_down")
QUANT_PRESETS = {
    "standard": dict(mode="frozen", backend="sdnq", weights_dtype="uint8",
                     use_quantized_matmul=False, use_hadamard=False, group_size=0,
                     use_stochastic_rounding=False, dynamic_loss_threshold=None),
    "balanced": dict(mode="frozen", backend="sdnq", weights_dtype="int8",
                     use_quantized_matmul=True, use_hadamard=True, group_size=-1,
                     use_stochastic_rounding=False, dynamic_loss_threshold=None),
    "fast": dict(mode="frozen", backend="sdnq", weights_dtype="int8",
                 use_quantized_matmul=True, use_hadamard=False, group_size=-1,
                 use_stochastic_rounding=False, dynamic_loss_threshold=None),
}


@dataclass
class QuantConfig:
    """Transformer quantization settings; the frozen encoder has its own toggle."""

    preset: str = "custom"  # Existing configs retain their explicit settings.
    mode: str = "none"  # "none" | "frozen" | "training"
    backend: str = "sdnq"  # Transformer only; the text encoder always uses SDNQ.
    weights_dtype: str = (
        "int8"  # int8 default: faster than fp8 here, and 2x lower error
    )
    use_quantized_matmul: bool | str = "auto"
    use_hadamard: bool = False
    matmul_tuning: str = "auto"  # auto: calibrate/cache; cached: reuse only; off: previous selection.
    quantize_text_encoder: bool = False
    text_encoder_weights_dtype: str | None = None  # None inherits weights_dtype

    skip_policy: str = "default"
    extra_skip: list[str] = field(default_factory=list)

    dynamic_loss_threshold: float | None = None

    group_size: int = 0
    use_stochastic_rounding: bool = True

    def __post_init__(self):
        if self.matmul_tuning not in ("auto", "cached", "off"):
            raise ValueError("quant.matmul_tuning must be auto, cached or off")
        if self.preset != "custom" and self.preset not in QUANT_PRESETS:
            raise ValueError(f"unknown quant preset: {self.preset!r}")
        for key, value in QUANT_PRESETS.get(self.preset, {}).items():
            setattr(self, key, value)
        if self.backend not in ("sdnq", "convrot"):
            raise ValueError(f"unknown quant backend: {self.backend!r}")
        if self.mode not in ("none", "frozen", "training"):
            raise ValueError(f"unknown quant mode: {self.mode!r}")
        if self.skip_policy not in SKIP_POLICIES:
            raise ValueError(
                f"unknown skip_policy: {self.skip_policy!r} (expected {SKIP_POLICIES})"
            )
        if not (isinstance(self.use_quantized_matmul, bool) or self.use_quantized_matmul == "auto"):
            raise ValueError(
                f'use_quantized_matmul must be true, false, or "auto", '
                f"got {self.use_quantized_matmul!r}"
            )
        if not isinstance(self.use_hadamard, bool):
            raise ValueError(f"use_hadamard must be a bool, got {self.use_hadamard!r}")
        if not isinstance(self.use_stochastic_rounding, bool):
            raise ValueError(
                f"use_stochastic_rounding must be a bool, got {self.use_stochastic_rounding!r}"
            )
        if not isinstance(self.quantize_text_encoder, bool):
            raise ValueError(
                f"quantize_text_encoder must be a bool, got {self.quantize_text_encoder!r}"
            )
        if not isinstance(self.group_size, int) or isinstance(self.group_size, bool):
            raise ValueError(f"group_size must be an int, got {self.group_size!r}")
        if self.dynamic_loss_threshold is not None:
            if (
                isinstance(self.dynamic_loss_threshold, bool)
                or not isinstance(self.dynamic_loss_threshold, (int, float))
                or not math.isfinite(self.dynamic_loss_threshold)
                or self.dynamic_loss_threshold <= 0
            ):
                raise ValueError(
                    f"dynamic_loss_threshold must be a finite positive number or None, "
                    f"got {self.dynamic_loss_threshold!r}"
                )

    @property
    def frozen_matmul(self) -> bool:
        return self.backend == "sdnq" and self.mode == "frozen" and self.use_quantized_matmul is True

    def skip_keys(self) -> list[str]:
        keys = _HIGH_PRECISION + list(self.extra_skip)
        if self.skip_policy == "all_adaln":
            keys += _ADALN_ALL
        elif self.skip_policy == "first_block_adaln":
            keys += _ADALN_FIRST_BLOCK
        elif self.skip_policy == "anima_int8_mm":
            keys += _ANIMA_INT8_MM
        elif self.skip_policy == "mlp_down":
            keys += _MLP_DOWN_ALL
        return keys


def text_encoder_quant_config(cfg: QuantConfig) -> QuantConfig | None:
    """Effective frozen encoder settings, independent of transformer training mode."""
    if not cfg.quantize_text_encoder:
        return None
    return replace(
        cfg,
        preset="custom",
        mode="frozen",
        backend="sdnq",
        weights_dtype=cfg.text_encoder_weights_dtype or cfg.weights_dtype,
        text_encoder_weights_dtype=None,
        skip_policy="default",
        extra_skip=["lm_head"],
        use_quantized_matmul=False,
        use_hadamard=False,
        use_stochastic_rounding=False,
    )


def resolve_quantized_matmul(cfg, tokens=None):
    """Presets opt in explicitly; legacy auto remains storage-only."""
    return (
        False if cfg.use_quantized_matmul == "auto" else bool(cfg.use_quantized_matmul)
    )


def tokens_for_bucket(bucket: tuple[int, int]) -> int:
    """Pixels -> DiT tokens: 16x Mage-VAE downsampling and patch_size=1."""
    w, h = bucket
    return (w // 16) * (h // 16)


def build_sdnq_config(
    cfg: QuantConfig,
    device: torch.device,
    is_training: bool,
    use_qmm: bool | None = None,
    return_device: torch.device | None = None,
):
    from sdnq import SDNQConfig

    use_dynamic = cfg.dynamic_loss_threshold is not None
    if use_dynamic and (is_training or cfg.frozen_matmul or cfg.backend != "sdnq"):
        raise ValueError(
            "quant.dynamic_loss_threshold is only supported with frozen storage-only "
            "SDNQ quantization (not training mode, frozen INT8 matmul, or ConvRot)"
        )

    return SDNQConfig(
        weights_dtype=cfg.weights_dtype,
        use_quantized_matmul=resolve_quantized_matmul(cfg, None)
        if use_qmm is None
        else use_qmm,
        group_size=cfg.group_size,
        use_dynamic_quantization=use_dynamic,
        dynamic_loss_threshold=float(cfg.dynamic_loss_threshold) if use_dynamic else None,
        use_stochastic_rounding=cfg.use_stochastic_rounding,
        modules_to_not_convert=cfg.skip_keys(),
        add_skip_keys=True,  # also apply SDNQ's generic list
        quantization_device=device,
        return_device=device if return_device is None else return_device,
        is_training=is_training,
        use_hadamard=cfg.use_hadamard,
        hadamard_group_size=256,
        **({"quantized_matmul_dtype": "int8"} if cfg.frozen_matmul else {}),
    )


class _FrozenSDNQLinearFn(torch.autograd.Function):
    """Differentiable frozen storage-only SDNQ linear without caching dequantized weights."""

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        bias: torch.Tensor | None,
        dequantizer,
        keys: tuple[str, ...],
        *tensors: torch.Tensor,
    ) -> torch.Tensor:
        ctx.input_shape = input.shape
        ctx.dequantizer = dequantizer
        ctx.keys = keys
        ctx.bias_dtype = bias.dtype if bias is not None else None
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(*tensors)
        else:
            ctx.save_for_backward()
        params = dict(zip(keys, tensors))
        weight = dequantizer(**params, skip_compile=torch.compiler.is_compiling())
        return F.linear(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_db = ctx.needs_input_grad[1]
        n_tail = 2 + len(ctx.keys)
        if not need_dx and not need_db:
            return (None, None) + (None,) * n_tail
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
        grad_input = None
        if need_dx:
            params = dict(zip(ctx.keys, ctx.saved_tensors))
            weight = ctx.dequantizer(**params, skip_compile=torch.compiler.is_compiling())
            if weight.dtype != grad_2d.dtype:
                weight = weight.to(grad_2d.dtype)
            grad_input = unlocked_mm_nn(grad_2d, weight).view(ctx.input_shape)
        grad_bias = None
        if need_db:
            grad_bias = grad_2d.sum(dim=0)
            if ctx.bias_dtype is not None and grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return (grad_input, grad_bias) + (None,) * n_tail


def _frozen_sdnq_linear_forward(self, input: torch.Tensor) -> torch.Tensor:
    from sdnq.utils import get_sdnq_params

    params = get_sdnq_params(self)
    if not torch.is_grad_enabled() or (
        not input.requires_grad and (self.bias is None or not self.bias.requires_grad)
    ):
        with torch.no_grad():
            weight = self.sdnq_dequantizer(**params, skip_compile=torch.compiler.is_compiling())
            return F.linear(input, weight, self.bias)
    items = [(k, v) for k, v in params.items() if v is not None]
    keys = tuple(k for k, _ in items)
    tensors = tuple(v for _, v in items)
    return _FrozenSDNQLinearFn.apply(input, self.bias, self.sdnq_dequantizer, keys, *tensors)


def _install_differentiable_frozen_sdnq(module: nn.Module) -> nn.Module:
    """Replace SDNQ's @no_grad inference linear forward with a differentiable recomputing path."""
    from sdnq.layers import SDNQLinear
    from sdnq.layers.linear.forward import quantized_linear_forward

    for m in module.modules():
        if isinstance(m, SDNQLinear) and m.forward_func is quantized_linear_forward:
            m.forward_func = _frozen_sdnq_linear_forward
    return module


def _apply_family_skip_keys(module: nn.Module, cfg: QuantConfig) -> QuantConfig:
    """Return a copy of ``cfg`` augmented with architecture-specific protected skip keys."""
    if getattr(module, 'model_family', None) == 'flux3':
        # Conservative protection inspired by the package's FP8/NVFP4 exclusions.
        # Inference quantization recipes are not assumed to be training recipes.
        depth = module.params.depth_single
        protected = ['emb_in', 'txt_in', 'time_in', 'final_layer',
                     'early_stream_modulations', 'single_stream_modulations',
                     'txt_mode_blocks', 'content_mode_blocks.image.0.',
                     'content_mode_blocks.image_cond']
        protected += [f'single_blocks.{i}.' for i in range(max(0, depth - 4), depth)]
        cfg = replace(cfg, extra_skip=cfg.extra_skip + ["." + name.rstrip(".") + "." for name in protected])
    if getattr(module, 'model_family', None) == 'moss_image':
        # Protect conditioning, shared modulation, and boundary blocks initially.
        protected = ['video_embedder', 'text_embedder', 'time_embedding',
                     'shared_block_modulation', 'video_head_modulation',
                     'final_norm_video', 'final_linear_video', 'layers.0']
        protected += [f'layers.{i}' for i in range(max(0, module.params.num_layers - 2), module.params.num_layers)]
        cfg = replace(cfg, extra_skip=cfg.extra_skip + ['.' + name + '.' for name in protected])
    if getattr(module, 'model_family', None) == 'anima':
        # Protect patch/time/final projections, llm_adapter, and boundary DiT blocks.
        n_blocks = len(module.blocks) if hasattr(module, 'blocks') else module.params.num_blocks
        protected = ['x_embedder', 't_embedder', 't_embedding_norm',
                     'final_layer', 'llm_adapter', 'blocks.0']
        protected += [f'blocks.{i}' for i in range(max(0, n_blocks - 2), n_blocks)]
        cfg = replace(cfg, extra_skip=cfg.extra_skip + ['.' + name + '.' for name in protected])
    if getattr(getattr(module, "params", None), "modulation_rank", 0):
        cfg = replace(
            cfg,
            extra_skip=cfg.extra_skip + ["modulation_down", "img_mod", "txt_mod"],
        )
    if getattr(module, "region_interface", None) is not None:
        cfg = replace(cfg, extra_skip=cfg.extra_skip + ["region_interface"])
    return cfg


def can_stream_quantize(
    cfg: QuantConfig | None,
    use_qmm: bool | None = None,
    *,
    rti_enabled: bool = False,
) -> bool:
    """Return True when ``cfg`` can quantize frozen SDNQ layers one-by-one during load."""
    if cfg is None or rti_enabled:
        return False
    if cfg.mode != "frozen" or cfg.backend != "sdnq" or cfg.frozen_matmul:
        return False
    resolved_qmm = resolve_quantized_matmul(cfg, None) if use_qmm is None else bool(use_qmm)
    return not resolved_qmm


class StreamingSDNQQuantizer:
    """Quantize frozen storage-only SDNQ layers as individual weights stream from disk.

    Matches ``quantize_module`` layer-for-layer while holding at most one unquantized
    layer weight in CPU RAM at a time (essential for 12.7 GB Colab T4 runtimes).
    When ``offload_to_cpu=True``, each layer is quantized on ``device`` (e.g. CUDA)
    and its quantized parameters/buffers are moved immediately to CPU so co-resident
    models (e.g. offloaded text encoder + DiT) never exceed GPU VRAM.
    """

    def __init__(
        self,
        module: nn.Module,
        cfg: QuantConfig,
        device: torch.device,
        dtype: torch.dtype,
        offload_to_cpu: bool = False,
    ) -> None:
        from sdnq.training import add_module_skip_keys

        self.module = module
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_to_cpu = bool(offload_to_cpu)
        self.target_device = torch.device("cpu") if self.offload_to_cpu else self.device
        prepared_cfg = _apply_family_skip_keys(module, cfg)
        sdnq_cfg = build_sdnq_config(
            prepared_cfg,
            self.device,
            False,
            False,
            return_device=self.target_device,
        )
        self.module, self.sdnq_cfg = add_module_skip_keys(self.module, sdnq_cfg)

    def assign_tensor(
        self,
        name: str,
        tensor: torch.Tensor,
        *,
        is_buffer: bool = False,
        requires_grad: bool = False,
    ) -> None:
        from sdnq.layers import SDNQLinear
        from sdnq.quantizer import check_quant_is_allowed, sdnq_quantize_layer
        from sdnq.utils import check_param_name_in

        parent_path, _, leaf = name.rpartition(".")
        sub = self.module.get_submodule(parent_path) if parent_path else self.module

        if is_buffer:
            sub._buffers[leaf] = tensor.to(device=self.target_device)
            return

        if leaf != "weight":
            setattr(
                sub,
                leaf,
                nn.Parameter(
                    tensor.to(device=self.target_device, dtype=self.dtype),
                    requires_grad=False,
                ),
            )
            return

        # Place weight temporarily on module so SDNQ's exact eligibility + layer quantizer run.
        setattr(sub, "weight", nn.Parameter(tensor, requires_grad=False))
        if (
            check_param_name_in(name, self.sdnq_cfg.modules_to_not_convert) is None
            and check_quant_is_allowed(
                sub.__class__.__name__, sub.weight, self.sdnq_cfg, pre_quantized=False
            )
        ):
            new_sub, self.sdnq_cfg = sdnq_quantize_layer(
                sub, self.sdnq_cfg, torch_dtype=self.dtype, param_name=name
            )
            if parent_path:
                gp_path, _, attr = parent_path.rpartition(".")
                gp = self.module.get_submodule(gp_path) if gp_path else self.module
                setattr(gp, attr, new_sub)
            else:
                self.module = new_sub
            # Layers skipped inside sdnq_quantize_layer (e.g. Embedding / Conv) stay dense;
            # move them straight to target_device so they live on the requested device.
            if (
                not isinstance(new_sub, SDNQLinear)
                and hasattr(new_sub, "weight")
                and isinstance(new_sub.weight, torch.Tensor)
                and new_sub.weight.device != self.target_device
            ):
                setattr(
                    new_sub,
                    "weight",
                    nn.Parameter(
                        new_sub.weight.detach().to(device=self.target_device, dtype=self.dtype),
                        requires_grad=False,
                    ),
                )
            elif self.offload_to_cpu:
                # Ensure all quantized weights/scales/buffers on this layer are resident on CPU.
                new_sub.to(device=self.target_device)
        else:
            if name not in self.sdnq_cfg.modules_to_not_convert:
                self.sdnq_cfg.modules_to_not_convert.append(name)
            setattr(
                sub,
                "weight",
                nn.Parameter(
                    tensor.to(device=self.target_device, dtype=self.dtype),
                    requires_grad=False,
                ),
            )

    def finalize(self) -> nn.Module:
        """Move any remaining buffers/params (e.g. FP32 RoPE tables) and install differentiable SDNQ."""
        for sub in self.module.modules():
            for bname, buf in list(sub._buffers.items()):
                if buf is not None and buf.device.type != "meta" and buf.device != self.target_device:
                    sub._buffers[bname] = buf.to(device=self.target_device)
            for pname, param in list(sub._parameters.items()):
                if param is not None and param.device.type != "meta" and param.device != self.target_device:
                    sub._parameters[pname] = nn.Parameter(
                        param.detach().to(device=self.target_device),
                        requires_grad=param.requires_grad,
                    )
        self.module = _install_differentiable_frozen_sdnq(self.module)
        self.module._bluflow_stream_quantized = True
        if self.offload_to_cpu and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.module


def quantize_module(
    module: nn.Module,
    cfg: QuantConfig,
    device: torch.device,
    dtype: torch.dtype,
    use_qmm: bool | None = None,
) -> nn.Module:
    """Quantize one module in place-ish (returns the converted module)."""
    if getattr(module, "_bluflow_stream_quantized", False):
        return module
    from sdnq import apply_sdnq_to_module
    from sdnq.training import add_module_skip_keys, apply_sdnq_training_to_module

    cfg = _apply_family_skip_keys(module, cfg)
    is_training = cfg.mode == "training"
    if is_training and (resolve_quantized_matmul(cfg) if use_qmm is None else use_qmm):
        from .sdnq_compat import fix_training_tensor_detach
        from .sm89_kernels import install_sm89_training_matmul, warmup_sm89_cache
        fix_training_tensor_detach()
        warmup_sm89_cache(torch.device(device))
        install_sm89_training_matmul()
    if cfg.frozen_matmul:
        if (getattr(module, "model_family", None) not in ("moss_image", "anima")
                or torch.device(device).type != "cuda" or dtype != torch.bfloat16
                or cfg.weights_dtype != "int8" or cfg.group_size != -1
                or cfg.use_stochastic_rounding or cfg.dynamic_loss_threshold is not None
                or use_qmm is False):
            raise ValueError("Frozen INT8 matmul requires MOSS or Anima CUDA/BF16, INT8 row-wise weights "
                             "(group_size=-1), stochastic rounding off and no dynamic loss threshold")
        module.requires_grad_(False)
    if is_training and cfg.use_stochastic_rounding:
        from .sdnq_rounding import enable_unbiased_integer_rounding

        enable_unbiased_integer_rounding()
    elif is_training and not cfg.use_stochastic_rounding:
        warnings.warn(
            "quant.mode='training' with quant.use_stochastic_rounding=False uses deterministic "
            "rounding on SDNQTensor weight updates, which can silently discard small gradient "
            "updates (especially with low learning rates or block_lr multipliers). Enable "
            "quant.use_stochastic_rounding=True (and/or optimizer.use_kahan=True) for quantized "
            "full finetuning.",
            UserWarning,
            stacklevel=2,
        )
    sdnq_cfg = build_sdnq_config(cfg, device, is_training or cfg.frozen_matmul, use_qmm)

    module, sdnq_cfg = add_module_skip_keys(module, sdnq_cfg)

    if cfg.backend == "convrot":
        from .convrot import apply_convrot
        if cfg.mode != "frozen" or getattr(module, "model_family", None) != "moss_image":
            raise ValueError("ConvRot requires a frozen MOSS transformer")
        return apply_convrot(module, sdnq_cfg, device, dtype)

    apply = apply_sdnq_training_to_module if is_training or cfg.frozen_matmul else apply_sdnq_to_module
    module, _ = apply(module, sdnq_cfg, torch_dtype=dtype)
    if cfg.frozen_matmul:
        from .frozen_matmul import install_frozen_matmul
        module = install_frozen_matmul(module)
    elif not is_training:
        module = _install_differentiable_frozen_sdnq(module)
    return module


def dequantize_state_dict(
    state_dict: dict, dtype: torch.dtype = torch.bfloat16, device=None
) -> dict[str, torch.Tensor]:
    """Turn `SDNQTensor` master weights back into plain tensors.

    Required before export: safetensors cannot serialize an SDNQTensor (it raises
    "Attempted to access the data pointer on an invalid python storage"), so a quantized full
    finetune would train fine and then fail at the first checkpoint without this.

    The exported weights are the dequantized values, so the checkpoint is an ordinary bf16 model --
    it carries the quantization error the training accumulated, but needs no special loader.
    """
    from sdnq.training import SDNQTensor

    out = {}
    for key, value in state_dict.items():
        if isinstance(value, SDNQTensor):
            value = value.dequantize(dtype)
        out[key] = value.detach().to(device=device, dtype=dtype)
    return out


def quantized_layer_report(module: nn.Module) -> tuple[int, int, list[str]]:
    """-> (quantized Linear count, total Linear count, unquantized layer names).

    Worth printing: a skip list that matches nothing is indistinguishable from a correct one until
    quality drops, and a typo'd key fails silently.
    """
    from sdnq.layers import SDNQLayer, SDNQLinear

    quantized, skipped = 0, []
    for name, m in module.named_modules():
        if (isinstance(m, (SDNQLinear, SDNQLayer)) or getattr(m, "_trainer_convrot", False)
                or getattr(m, "_trainer_sdnq_matmul", False)):
            quantized += 1
        elif isinstance(m, nn.Linear):
            skipped.append(name)
    return quantized, quantized + len(skipped), skipped
