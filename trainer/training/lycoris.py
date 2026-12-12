"""LyCORIS LoRA registered under each target, so DDP and checkpointing see its tensors."""

from dataclasses import asdict
from functools import wraps

import torch


ALGORITHMS = ("locon", "lokr", "dora")
DECOMPOSED = {"dora"}


def dense_weight(module):
    if getattr(module, "_trainer_sdnq_matmul", False):
        w = (module.weight.float() * module._sdnq_scale).to(torch.bfloat16)
        rot = module._sdnq_rotation
        if rot is not None:
            g = rot.shape[0]
            w = (w.reshape(-1, g) @ rot).reshape(w.shape)
        return w.detach()
    if hasattr(module, "sdnq_dequantizer"):
        return module.sdnq_dequantizer(
            module.weight,
            module.scale,
            zero_point=module.zero_point,
            svd_up=module.svd_up,
            svd_down=module.svd_down,
            skip_quantized_matmul=bool(module.sdnq_dequantizer.use_quantized_matmul),
        ).detach()
    if hasattr(module.weight, "sdnq_dequantizer"):
        return module.weight.dequantize().detach()
    return module.weight.detach()


def _dora_norm(weight: torch.Tensor, wd_on_out: bool) -> torch.Tensor:
    norm_dims = weight.dim() - 1
    if wd_on_out:
        return (
            weight.reshape(weight.shape[0], -1)
            .norm(dim=1, keepdim=True)
            .reshape(weight.shape[0], *[1] * norm_dims)
        )
    return (
        weight.transpose(0, 1)
        .reshape(weight.shape[1], -1)
        .norm(dim=1, keepdim=True)
        .reshape(weight.shape[1], *[1] * norm_dims)
        .transpose(0, 1)
    )


class SDNQWeightAccess:
    def _current_weight(self):
        return dense_weight(self.org_module[0])

    @property
    def org_weight(self):
        return self._current_weight()


_ADAPTER_CLASSES = None


def install_allocator_safe_timing():
    """Avoid pinned LyCORIS's graph-capture/free abort with cudaMallocAsync.

    Patch only its tuner's timing entry point, not the kernels or torch.compile.
    Native allocation retains upstream graph timing; already cached choices work.
    """
    from lycoris.kernels.tuner import measure

    original = measure.time_candidates
    if getattr(original, '_bluflow_allocator_guard', False):
        return
    announced = False

    @wraps(original)
    def time_candidates(makers, sets, dev, rounds=4, use_graph=True, prune=2.0, errors=None):
        nonlocal announced
        if dev.kind == 'cuda' and torch.cuda.memory.get_allocator_backend() == 'cudaMallocAsync':
            use_graph = False
            if not announced:
                print('LyCORIS: using CUDA-event tuning without graph capture for cudaMallocAsync; '
                      'fused adapter kernels remain enabled.', flush=True)
                announced = True
        return original(makers, sets, dev, rounds=rounds, use_graph=use_graph,
                        prune=prune, errors=errors)

    time_candidates._bluflow_allocator_guard = True
    measure.time_candidates = time_candidates


class ContiguousLoConInput:
    def bypass_forward_diff(self, x, scale=1):
        # Pinned LyCORIS's atomic bypass backward allocates empty_like(x), but
        # indexes that gradient using x's strides. Sliced/broadcast inputs can
        # therefore write outside the allocation (verified with compute-sanitizer).
        # Keep the frozen base unchanged; normalize only the adapter input.
        # Already contiguous activations incur no copy.
        return super().bypass_forward_diff(x.contiguous(), scale=scale)


class SafeDoRAForward:
    """Compute DoRA weight decomposition in FP32 with PyTorch autograd.

    Avoids three pinned LyCORIS bugs:
    1. Default FP32 DoRA on BF16 models crashing inside F.linear(bf16_x, fp32_delta).
    2. Adding torch.finfo(bfloat16).eps (0.0078125) to every norm, shrinking step-0
       and frozen block_lr=0 outputs by 0.56-1.35%.
    3. LyCORIS's fused Triton DoRA backward dividing by n^3 instead of ||W|| * n^2.
    """

    def apply_weight_decompose(self, weight, multiplier=1):
        weight_f32 = weight.float()
        weight_norm = _dora_norm(weight_f32, self.wd_on_out)
        dora_scale = self.dora_scale.to(device=weight_f32.device, dtype=torch.float32)
        scale = dora_scale / weight_norm.clamp_min(1e-6)
        if multiplier != 1:
            scale = multiplier * (scale - 1.0) + 1.0
        return weight_f32 * scale

    def forward(self, x, *args, **kwargs):
        if self.module_dropout and self.training:
            if torch.rand(1) < self.module_dropout:
                return self.org_forward(x, *args, **kwargs)

        if self.bypass_mode:
            return self.bypass_forward(x, scale=self.multiplier)

        base = self.org_forward(x, *args, **kwargs)
        device = x.device
        diff_weight = self.make_weight(device).float() * self.scale
        if self.wd:
            base_weight = self._current_weight().to(device=device, dtype=torch.float32)
            merged = base_weight + diff_weight
            weight_norm = _dora_norm(merged, self.wd_on_out)
            dora_scale = self.dora_scale.to(device=device, dtype=torch.float32)
            scale = dora_scale / weight_norm.clamp_min(1e-6)
            if self.multiplier != 1:
                scale = self.multiplier * (scale - 1.0) + 1.0
            delta_weight = (
                base_weight * (scale - 1.0) + diff_weight * scale
            ).to(dtype=x.dtype)
        else:
            delta_weight = (diff_weight * self.multiplier).to(dtype=x.dtype)

        delta = self.op(x, delta_weight, None, **self.kw_dict)
        return base + delta


def algorithm_classes():
    global _ADAPTER_CLASSES
    if _ADAPTER_CLASSES is None:
        from lycoris.modules import LoConModule, LokrModule

        install_allocator_safe_timing()
        base = dict(locon=LoConModule, lokr=LokrModule, dora=LoConModule)
        _ADAPTER_CLASSES = {
            k: type("Mage" + k.title(),
                    (SDNQWeightAccess, ContiguousLoConInput, SafeDoRAForward, cls)
                    if k in ("locon", "dora") else (SDNQWeightAccess, cls), {})
            for k, cls in base.items()
        }
    return _ADAPTER_CLASSES


def apply_lycoris_lora(model, cfg):
    from .params import adapter_target_names, classify

    cfg._validate_lora_targets()
    if cfg.lycoris_algo == "locon" and not cfg.lycoris_bypass and cfg.dropout:
        raise ValueError(
            "Adapter dropout for LyCORIS LoCon requires adapter.lycoris_bypass=true "
            "(non-bypass LoCon ignores dropout)"
        )
    targets = [
        (name, model.get_submodule(name))
        for name in adapter_target_names(
            model, cfg.components, moss_train_text_refiner=cfg.moss_train_text_refiner
        )
    ]
    model.requires_grad_(False)
    for name, module in targets:
        if classify(name + ".weight") == "adaln":
            raise ValueError("AdaLN must remain frozen for LoRA")
        # Bypass keeps SDNQ's frozen-base forward intact; only the low-rank
        # activation path is dispatched through LyCORIS kernels.
        wd = cfg.lycoris_algo in DECOMPOSED
        source = module
        dora_norm = None
        if wd:
            # Materialize one target only to initialize the magnitude; release it immediately.
            init_weight = dense_weight(module)
            source = torch.nn.Linear(
                module.in_features, module.out_features, bias=False, device="meta"
            )
            source.weight = torch.nn.Parameter(init_weight, requires_grad=False)
            dora_norm = _dora_norm(
                init_weight.to(device=module.weight.device, dtype=torch.float32),
                cfg.lycoris_wd_on_output,
            )
            del init_weight
        adapter = algorithm_classes()[cfg.lycoris_algo](
            name,
            source,
            lora_dim=cfg.rank,
            alpha=cfg.alpha,
            dropout=cfg.dropout,
            bypass_mode=cfg.lycoris_bypass and not wd,
            weight_decompose=wd,
            wd_on_out=cfg.lycoris_wd_on_output,
            factor=cfg.lokr_factor,
            decompose_both=cfg.lokr_decompose_both,
        )
        adapter.org_module = [module]
        adapter.org_forward = module.forward
        adapter.bypass_mode = cfg.lycoris_bypass and not wd
        del source
        alpha = (
            adapter.alpha.detach().clone().float()
            if hasattr(adapter, "alpha")
            else None
        )
        adapter.to(device=module.weight.device, dtype=getattr(torch, cfg.dtype))
        # Preserve the algorithm's effective alpha (LoKr can normalize its scale).
        if alpha is not None:
            adapter.alpha = alpha.to(module.weight.device)
        # Keep DoRA magnitudes in FP32 matching the forward FP32 norm so step-0
        # is an exact identity even for BF16 adapters and frozen block_lr=0 blocks.
        if dora_norm is not None and hasattr(adapter, "dora_scale"):
            adapter.dora_scale.data = dora_norm.to(device=module.weight.device, dtype=torch.float32)
        module.add_module("lycoris_adapter", adapter)
        adapter.apply_to()
    model._lycoris_config = asdict(cfg)
    return model


def lycoris_state_dict(model):
    """Native dotted Mage-Flow targets with LyCORIS down/up/alpha tensor names."""
    return {
        "diffusion_model." + name.removesuffix(".lycoris_adapter") + "." + key: value
        for name, module in model.named_modules()
        if name.endswith(".lycoris_adapter")
        for key, value in module.state_dict().items()
    }


def load_lycoris_state_dict(model, state):
    expected = lycoris_state_dict(model)
    if set(state) != set(expected):
        raise ValueError(
            "LyCORIS checkpoint targets do not match this adapter configuration"
        )
    for name, module in model.named_modules():
        if name.endswith(".lycoris_adapter"):
            prefix = "diffusion_model." + name.removesuffix(".lycoris_adapter") + "."
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )
