"""Mage-Flow component groups and PEFT adapters."""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field

import torch
from torch import nn

from .block_lr import BlockLRConfig, block_count_for_family

_COMPONENT_PATTERNS = [
    ("rti", re.compile(r"^region_interface\.")),
    ("adaln", re.compile(r"^transformer_blocks\.\d+\.(img_mod|txt_mod)\.")),
    (
        "text_attn",
        re.compile(r"^transformer_blocks\.\d+\.attn\.(add_|to_add_|norm_added)"),
    ),
    ("image_attn", re.compile(r"^transformer_blocks\.\d+\.attn\.")),
    ("mlp", re.compile(r"^transformer_blocks\.\d+\.(img_mlp|txt_mlp)\.")),
    ("adaln", re.compile(r"^(norm_out|time_text_embed|modulation_down)\.")),
    ("base", re.compile(r"^(img_in|txt_in|txt_norm|proj_out)\.")),
]
COMPONENTS = ("image_attn", "text_attn", "mlp", "adaln", "base", "rti")
_LORA_TARGETS = {
    "image_attn": ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"),
    "text_attn": (
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    ),
    "mlp": (
        "img_mlp.net.0.proj",
        "img_mlp.net.2",
        "txt_mlp.net.0.proj",
        "txt_mlp.net.2",
    ),
    "adaln": (
        "img_mod.1",
        "txt_mod.1",
        "norm_out.linear",
        "time_text_embed.timestep_embedder.linear_1",
        "time_text_embed.timestep_embedder.linear_2",
    ),
    "base": ("img_in", "txt_in", "proj_out"),
}


def classify(name: str) -> str:
    """Map a transformer parameter name to its component. Unmatched names are an error, not a
    silent drop into a default bucket -- a diffusers version bump that renames a submodule would
    otherwise quietly stop training it."""
    if name.startswith(('t_embedder.', 't_embedding_norm.', 'final_layer.adaln_modulation.')):
        return 'adaln'
    if name.startswith(('x_embedder.', 'final_layer.linear.', 'llm_adapter.embed.', 'llm_adapter.norm.')):
        return 'base'
    if name.startswith('blocks.'):
        if '.adaln_modulation_' in name:
            return 'adaln'
        if '.mlp.' in name:
            return 'mlp'
        if '.cross_attn.' in name:
            return 'text_attn'
        if '.self_attn.' in name:
            return 'image_attn'
    if name.startswith('llm_adapter.'):
        if '.mlp.' in name or '.norm_mlp.' in name:
            return 'mlp'
        return 'text_attn'
    if name.startswith(('time_embedding.', 'shared_block_modulation.', 'video_head_modulation.')):
        return 'adaln'
    if name.startswith(('video_embedder.', 'final_norm_video.', 'final_linear_video.', 'text_embedder.proj.')):
        return 'base'
    if name.startswith(('layers.', 'text_embedder.blocks.')):
        if '.ffn_' in name or '.proj.ffn_' in name:
            return 'mlp'
        return 'text_attn' if name.startswith('text_embedder.') else 'image_attn'
    if name.startswith(('early_stream_modulations.', 'single_stream_modulations.', 'time_in.', 'final_layer.image.adaLN_modulation.')):
        return 'adaln'
    if name.startswith(('emb_in.', 'final_layer.image.linear.')):
        return 'base'
    if name.startswith(('content_mode_blocks.', 'txt_mode_blocks.', 'single_blocks.')):
        if '.mlp_' in name: return 'mlp'
        return 'text_attn' if name.startswith('txt_mode_blocks.') else 'image_attn'
    for component, pattern in _COMPONENT_PATTERNS:
        if pattern.match(name):
            return component
    raise KeyError(f"unclassified transformer parameter: {name!r}")


@dataclass
class ComponentLRs:
    """Per-component learning rates. None means "use the global lr"; 0.0 means freeze.

    Applies to **both** full finetuning and LoRA. Under LoRA the split is over the adapter tensors,
    grouped by the component of the base module each one wraps -- `classify()` matches LoRA
    parameter names unchanged, because the peft suffix (`.lora_A.default.weight`) sits after the
    part the patterns key on.

    """

    image_attn: float | None = None
    text_attn: float | None = None
    mlp: float | None = None
    adaln: float | None = None
    base: float | None = None
    rti: float | None = None

    def __post_init__(self):
        for component in COMPONENTS:
            lr = getattr(self, component)
            if lr is not None and (
                isinstance(lr, bool) or not isinstance(lr, (int, float))
                or not math.isfinite(lr) or lr < 0
            ):
                raise ValueError(f"component_lr.{component} must be a finite nonnegative number or unset")

    def resolve(self, component: str, default_lr: float) -> float:
        lr = getattr(self, component)
        return default_lr if lr is None else float(lr)

    def explicit(self) -> dict[str, float]:
        """Components the user actually set, for reporting and for validation against
        `adapter.components` -- a LR on a component with no adapter injected is a no-op."""
        default = ComponentLRs()
        return {
            c: getattr(self, c)
            for c in COMPONENTS
            if getattr(self, c) != getattr(default, c)
        }


@dataclass
class ParamGroupReport:
    groups: list[dict]
    counts: dict[str, int]  # component -> trainable parameter count
    frozen: dict[str, int]  # component -> frozen parameter count

    def summary(self) -> str:
        lines = []
        for c in COMPONENTS:
            n_train, n_frozen = self.counts.get(c, 0), self.frozen.get(c, 0)
            if not (n_train or n_frozen):
                continue
            rates = sorted({g['lr'] for g in self.groups if g['component'] == c})
            state = ('FROZEN' if not n_train else f'lr={rates[0]:.2e}' if len(rates) == 1
                     else f'lr={rates[0]:.2e}..{rates[-1]:.2e}')
            lines.append(
                f"  {c:<12} {n_train / 1e6:8.2f}M trainable  {n_frozen / 1e6:8.2f}M frozen  {state}"
            )
        total = sum(self.counts.values())
        lines.append(
            f"  {'TOTAL':<12} {total / 1e6:8.2f}M trainable "
            f"({total / max(total + sum(self.frozen.values()), 1):.1%})"
        )
        return "\n".join(lines)


def _validate_nonnegative_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")
    return float(value)


def _validate_positive_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def build_param_groups(
    transformer: nn.Module,
    lrs: ComponentLRs,
    default_lr: float,
    weight_decay: float = 0.0,
    block_lr: BlockLRConfig | None = None,
    *,
    freeze_llm_adapter: bool = True,
) -> ParamGroupReport:
    """Split parameters by component, freeze the zero-LR ones, and return optimizer groups.

    Freezing happens here rather than in the caller so that `requires_grad` and the optimizer
    groups can never disagree -- a parameter is in a group if and only if it is trainable.
    """
    default_lr = _validate_nonnegative_finite(default_lr, "default_lr")
    weight_decay = _validate_nonnegative_finite(weight_decay, "weight_decay")
    block_count = block_count_for_family(getattr(transformer, 'model_family', None))
    multipliers = (block_lr or BlockLRConfig()).expanded(block_count)
    buckets: dict[tuple[str, float], list[torch.nn.Parameter]] = {}
    counts: dict[str, int] = {}
    frozen: dict[str, int] = {}

    named = [(n, classify(n), p) for n, p in transformer.named_parameters()
             if not (getattr(transformer, 'model_family', None) == 'flux3' and '.image_cond.' in n)]
    if getattr(transformer, 'model_family', None) == 'flux3':
        for n,p in transformer.named_parameters():
            if '.image_cond.' in n: p.requires_grad_(False)

    for name, component, param in named:
        if getattr(transformer, 'model_family', None) == 'anima' and freeze_llm_adapter and name.startswith('llm_adapter.'):
            param.requires_grad_(False)
            frozen[component] = frozen.get(component, 0) + param.numel()
            continue
        # All parameters within a transformer block, including norms/biases. Text refiner,
        # LLM adapter, and input/output/time projections retain their component learning rate.
        match = re.match(r'^(?:layers|blocks)\.(\d+)\.', name)
        multiplier = multipliers[int(match[1])] if match and block_lr and block_lr.enabled else 1.0
        base_lr = _validate_nonnegative_finite(
            lrs.resolve(component, default_lr), f"component_lr.{component}"
        )
        if base_lr == 0.0 or multiplier == 0.0:
            param.requires_grad_(False)
            frozen[component] = frozen.get(component, 0) + param.numel()
            continue
        effective_lr = base_lr * multiplier
        if not math.isfinite(effective_lr):
            raise ValueError(f"effective lr for {component} is nonfinite: {effective_lr!r}")
        param.requires_grad_(True)
        buckets.setdefault((component, multiplier), []).append(param)
        counts[component] = counts.get(component, 0) + param.numel()

    groups = [
        {
            "params": params,
            "lr": lrs.resolve(component, default_lr) * multiplier,
            "weight_decay": 0.0 if component == "rti" else weight_decay,
            "component": component,
            **({"block_lr_mul": multiplier} if block_lr and block_lr.enabled else {}),
        }
        for (component, multiplier), params in sorted(
            buckets.items(), key=lambda item: (COMPONENTS.index(item[0][0]), item[0][1]))
        if params
    ]
    if not groups:
        raise ValueError("every component is frozen; nothing to train")

    return ParamGroupReport(groups=groups, counts=counts, frozen=frozen)


def build_adapter_param_groups(
    transformer: nn.Module,
    lrs: ComponentLRs,
    default_lr: float,
    weight_decay: float = 0.0,
    block_lr: BlockLRConfig | None = None,
    loraplus_lr_ratio: float = 1.0,
) -> ParamGroupReport:
    """The adapter counterpart of `build_param_groups`: split adapter tensors by the component
    of the base module they wrap.

    Only parameters that are already trainable are considered -- `apply_adapter` has frozen the
    bases by then, so this sees adapter tensors and nothing else. A component set to 0.0 is frozen,
    though dropping it from `adapter.components` is better: that skips injecting the adapter at all
    rather than carrying dead zero tensors into the export.
    """
    default_lr = _validate_nonnegative_finite(default_lr, "default_lr")
    weight_decay = _validate_nonnegative_finite(weight_decay, "weight_decay")
    loraplus_lr_ratio = _validate_positive_finite(loraplus_lr_ratio, "adapter.loraplus_lr_ratio")
    block_count = block_count_for_family(getattr(transformer, 'model_family', None))
    multipliers = (block_lr or BlockLRConfig()).expanded(block_count)
    buckets: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}
    counts: dict[str, int] = {}
    frozen: dict[str, int] = {}

    for name, param in transformer.named_parameters():
        if not param.requires_grad:
            continue
        component = classify(name)
        match = re.match(r'^(?:layers|blocks)\.(\d+)\.', name)
        # PEFT and LyCORIS adapters retain their base module's qualified name.
        # Text-refiner / LLM-adapter blocks live under text_embedder.blocks / llm_adapter.blocks
        # and are unaffected.
        multiplier = multipliers[int(match[1])] if match and block_lr and block_lr.enabled else 1.0
        b_mul = float(loraplus_lr_ratio) if (loraplus_lr_ratio != 1.0 and ".lora_B." in name) else 1.0
        base_lr = _validate_nonnegative_finite(
            lrs.resolve(component, default_lr), f"component_lr.{component}"
        )
        if base_lr == 0.0 or multiplier == 0.0:
            param.requires_grad_(False)
            frozen[component] = frozen.get(component, 0) + param.numel()
            continue
        effective_lr = base_lr * multiplier * b_mul
        if not math.isfinite(effective_lr):
            raise ValueError(f"effective adapter lr for {component} is nonfinite: {effective_lr!r}")
        buckets.setdefault((component, multiplier, b_mul), []).append(param)
        counts[component] = counts.get(component, 0) + param.numel()

    groups = [
        {
            "params": params,
            "lr": lrs.resolve(component, default_lr) * multiplier * b_mul,
            "weight_decay": 0.0 if component == "rti" else weight_decay,
            "component": component,
            "block_lr_mul": multiplier,
        }
        for (component, multiplier, b_mul), params in sorted(
            buckets.items(), key=lambda item: (COMPONENTS.index(item[0][0]), item[0][1], item[0][2]))
        if params
    ]
    if not groups:
        raise ValueError(
            "every adapter component is frozen by component_lr/block_lr; nothing to train"
        )
    return ParamGroupReport(groups=groups, counts=counts, frozen=frozen)


def lora_target_modules(components: list[str]) -> list[str]:
    """Suffix patterns PEFT matches against module names, for the listed components."""
    unknown = [c for c in components if c not in _LORA_TARGETS]
    if unknown:
        raise ValueError(
            f"no LoRA targets defined for {unknown}; valid: {sorted(_LORA_TARGETS)}"
        )
    targets = [t for c in components for t in _LORA_TARGETS[c]]
    if not targets:
        raise ValueError(
            f"components {components} contain no LoRA-injectable Linear layers"
        )
    return targets


def adapter_target_names(
    transformer,
    components,
    *,
    moss_train_text_refiner=True,
    anima_train_llm_adapter: bool | None = None,
):
    """Exact targets, excluding the final block's discarded text output branch."""
    if type(moss_train_text_refiner) is not bool:
        raise ValueError("adapter.moss_train_text_refiner must be a boolean")
    if anima_train_llm_adapter is None:
        anima_train_llm_adapter = bool(getattr(transformer, "_anima_train_llm_adapter", False))
    elif type(anima_train_llm_adapter) is not bool:
        raise ValueError("adapter.anima_train_llm_adapter must be a boolean")
    if getattr(transformer, 'model_family', None) == 'anima':
        prefixes = ('blocks.', 'llm_adapter.') if anima_train_llm_adapter else ('blocks.',)
        names = [name for name, module in transformer.named_modules()
                 if isinstance(module, nn.Linear)
                 and name.startswith(prefixes)
                 and classify(name + '.weight') in components]
        if not names:
            raise ValueError("No trainable Anima adapter targets matched")
        return names
    if getattr(transformer, 'model_family', None) == 'moss_image':
        prefixes = ('layers.', 'text_embedder.blocks.') if moss_train_text_refiner else ('layers.',)
        return [name for name,module in transformer.named_modules()
                if isinstance(module, nn.Linear)
                and name.startswith(prefixes)
                and classify(name+'.weight') in components]
    if getattr(transformer, 'model_family', None) == 'flux3':
        return [name for name,module in transformer.named_modules()
                if isinstance(module, nn.Linear) and '.image_cond.' not in name
                and name.startswith(('content_mode_blocks.', 'txt_mode_blocks.', 'single_blocks.'))
                and classify(name+'.weight') in components]
    suffixes = lora_target_modules(components)
    last = f"transformer_blocks.{len(transformer.transformer_blocks) - 1}."
    unused = {last + suffix for suffix in (
        "attn.add_q_proj", "attn.to_add_out", "txt_mlp.net.0.proj", "txt_mlp.net.2"
    )}
    names = [name for name, _ in transformer.named_modules()
             if any(name == s or name.endswith('.' + s) for s in suffixes)
             and name not in unused]
    if not names:
        raise ValueError("No trainable Mage-Flow adapter targets matched")
    return names


@dataclass
class AdapterConfig:
    """LoRA / LoKr settings. LoKr factorises the update as a Kronecker product, so it reaches a
    given expressivity with far fewer parameters than LoRA at the same rank -- worth it when
    optimizer state is the binding constraint, which on 24GB it usually is."""

    kind: str = "lora"  # "lora" | "lycoris_lora" | "lokr" | "none"
    rank: int = 32
    dtype: str = "float32"
    alpha: float = 32.0
    dropout: float = 0.0
    loraplus_lr_ratio: float = 1.0  # PEFT LoRA+ multiplier for lora_B LR (1.0 = standard LoRA)
    components: list[str] = field(
        default_factory=lambda: ["image_attn", "text_attn", "mlp"]
    )
    lycoris_algo: str = "locon"
    lycoris_bypass: bool = True
    lycoris_wd_on_output: bool = True
    # LoKr only.
    lokr_factor: int = -1  # -1 = pick the most balanced factorisation
    lokr_decompose_both: bool = False
    lokr_init: str = "peft"  # PEFT default; "lycoris" starts the large factor at zero.
    # Which subspace `lora_A` starts in: "random" (PEFT's own), "riemann_loi" (gradient top-2r
    # Locally Optimal Initialization applied post-prepare), or a band of the base weight's
    # singular directions -- "top" | "mid" | "bottom". See `spectrum_init`.
    init: str = "random"
    # Where to cache the singular directions. One SVD pass serves all three bands.
    init_cache: str | None = None
    # Preserve existing MOSS target selection when loading older configs.
    moss_train_text_refiner: bool = True
    # Anima only: keep 6-layer llm_adapter frozen by default; set True to inject adapters into it.
    anima_train_llm_adapter: bool = False

    def __post_init__(self):
        if self.kind not in ("lora", "lycoris_lora", "lokr", "none"):
            raise ValueError(f"unknown adapter kind: {self.kind}")
        if self.dtype not in ("float32", "bfloat16"):
            raise ValueError("adapter.dtype must be float32 or bfloat16")
        for flag_name in (
            "moss_train_text_refiner",
            "anima_train_llm_adapter",
            "lycoris_bypass",
            "lycoris_wd_on_output",
            "lokr_decompose_both",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"adapter.{flag_name} must be a boolean")
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("adapter.rank must be a positive integer")
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (float, int))
            or not math.isfinite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError("adapter.alpha must be finite and positive")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (float, int))
            or not math.isfinite(self.dropout)
            or not 0.0 <= self.dropout < 1.0
        ):
            raise ValueError("adapter.dropout must be finite and in [0, 1)")
        if type(self.lokr_factor) is not int or self.lokr_factor < -1:
            raise ValueError("adapter.lokr_factor must be an integer >= -1")
        if self.lokr_init not in ('peft', 'lycoris'):
            raise ValueError("adapter.lokr_init must be peft or lycoris")
        self._validate_lora_targets()
        if self.lycoris_algo == "lora":
            self.lycoris_algo = "locon"
        from .lycoris import ALGORITHMS
        if self.lycoris_algo not in ALGORITHMS:
            raise ValueError(f"Unknown LyCORIS algorithm: {self.lycoris_algo}")
        if self.kind == "lycoris_lora" and self.lycoris_algo != "locon" and self.dropout:
            raise ValueError("Adapter dropout is only supported for plain LyCORIS LoRA; caption dropout is independent")
        if self.kind == "lycoris_lora" and self.lycoris_algo == "locon" and not self.lycoris_bypass and self.dropout:
            raise ValueError("Adapter dropout for LyCORIS LoCon requires adapter.lycoris_bypass=true (non-bypass LoCon ignores dropout)")
        from .spectrum_init import MODES

        valid_inits = (*MODES, "riemann_loi")
        if self.init not in valid_inits:
            raise ValueError(f"adapter.init must be one of {valid_inits}, got {self.init!r}")
        if self.init != "random" and self.kind != "lora":
            raise ValueError(f"adapter.init={self.init!r} applies to kind='lora' only")
        if (
            isinstance(self.loraplus_lr_ratio, bool)
            or not isinstance(self.loraplus_lr_ratio, (int, float))
            or not math.isfinite(self.loraplus_lr_ratio)
            or self.loraplus_lr_ratio <= 0.0
        ):
            raise ValueError("adapter.loraplus_lr_ratio must be finite and > 0")
        if self.loraplus_lr_ratio != 1.0 and self.kind != "lora":
            raise ValueError("adapter.loraplus_lr_ratio is supported for PEFT LoRA (adapter.kind='lora') only")

    def _validate_lora_targets(self):
        if self.kind in ("lora", "lycoris_lora") and "adaln" in self.components:
            raise ValueError("AdaLN must remain frozen for LoRA; remove 'adaln' from adapter.components")

    def build(self):
        """-> a peft config. Imported lazily so full-finetune runs need no peft import."""
        # Recheck mutable configs before injection, including programmatic callers.
        self._validate_lora_targets()
        from peft import LoKrConfig, LoraConfig

        targets = lora_target_modules(self.components)
        if self.kind == "lora":
            return LoraConfig(
                r=self.rank,
                lora_alpha=self.alpha,
                lora_dropout=self.dropout,
                target_modules=targets,
                init_lora_weights="gaussian",
            )
        return LoKrConfig(
            r=self.rank,
            alpha=self.alpha,
            rank_dropout=self.dropout,
            target_modules=targets,
            decompose_factor=self.lokr_factor,
            decompose_both=self.lokr_decompose_both,
            init_weights='lycoris' if self.lokr_init == 'lycoris' else True,
        )


_PATCHED_LOKR_CLASSES: dict[type, type] = {}


def _patch_peft_lokr_layer(layer: nn.Module) -> None:
    """Fix two upstream PEFT LoKr bugs on attached layers:

    1. ``get_delta_weight`` reshapes the Kronecker product to ``base_layer.weight.shape``,
       which is 3D (e.g. ``[3072, 3, 1024]``) under Standard SDNQ ``group_size=0`` and
       crashes ``F.linear``. Reshape to logical ``(out_features, in_features)`` instead.
    2. ``forward`` evaluates ``torch.rand(1) > module_dropout`` even when ``module_dropout == 0.0``,
       causing rare random skips (when ``rand == 0.0``) and ``torch.compile`` graph breaks.
    """
    cls = type(layer)
    if getattr(cls, "_bluflow_lokr_patched", False):
        return
    patched = _PATCHED_LOKR_CLASSES.get(cls)
    if patched is None:
        from peft.tuners.lokr.layer import make_kron, make_weight_cp

        class _BluflowLoKrLayer(cls):
            _bluflow_lokr_patched = True

            def _logical_weight_shape(self) -> tuple[int, ...]:
                base_layer = self.get_base_layer()
                if hasattr(base_layer, "out_features") and hasattr(base_layer, "in_features"):
                    return (int(base_layer.out_features), int(base_layer.in_features))
                deq = getattr(base_layer, "sdnq_dequantizer", None)
                if deq is not None and hasattr(deq, "original_shape"):
                    return tuple(deq.original_shape)
                return tuple(base_layer.weight.shape)

            def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
                if adapter_name in self.lokr_w1:
                    w1 = self.lokr_w1[adapter_name]
                else:
                    w1 = self.lokr_w1_a[adapter_name] @ self.lokr_w1_b[adapter_name]

                if adapter_name in self.lokr_w2:
                    w2 = self.lokr_w2[adapter_name]
                elif adapter_name in self.lokr_t2:
                    w2 = make_weight_cp(
                        self.lokr_t2[adapter_name],
                        self.lokr_w2_a[adapter_name],
                        self.lokr_w2_b[adapter_name],
                    )
                else:
                    w2 = self.lokr_w2_a[adapter_name] @ self.lokr_w2_b[adapter_name]

                weight = make_kron(w1, w2, self.scaling[adapter_name])
                weight = weight.reshape(self._logical_weight_shape())

                rank_dropout = self.rank_dropout[adapter_name]
                if self.training and rank_dropout:
                    drop = (torch.rand(weight.size(0), device=weight.device) > rank_dropout).to(weight.dtype)
                    drop = drop.view(-1, *[1] * len(weight.shape[1:]))
                    if self.rank_dropout_scale[adapter_name]:
                        drop /= drop.mean()
                    weight = weight * drop

                return weight

            def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
                previous_dtype = x.dtype

                if self.disable_adapters:
                    if self.merged:
                        self.unmerge()
                    result = self.base_layer(x, *args, **kwargs)
                elif self.merged:
                    result = self.base_layer(x, *args, **kwargs)
                else:
                    result = self.base_layer(x, *args, **kwargs)
                    for active_adapter in self.active_adapters:
                        if active_adapter not in self._available_adapters:
                            continue
                        module_dropout = self.module_dropout[active_adapter]
                        if (
                            (not self.training)
                            or module_dropout == 0.0
                            or (torch.rand(1) > module_dropout)
                        ):
                            result = result + self._get_delta_activations(active_adapter, x, *args, **kwargs)

                return result.to(previous_dtype)

        _BluflowLoKrLayer.__name__ = cls.__name__
        _BluflowLoKrLayer.__qualname__ = cls.__qualname__
        _PATCHED_LOKR_CLASSES[cls] = patched = _BluflowLoKrLayer
    layer.__class__ = patched


def apply_adapter(
    transformer: nn.Module,
    cfg: AdapterConfig,
) -> nn.Module:
    """Wrap the modules with PEFT adapters and freeze everything else.

    The base weights are frozen *before* injection so that the only trainable tensors are the
    adapter's own -- which is the whole point, and also what lets the base be quantized later
    without touching the optimizer.
    """
    if cfg.kind == "none":
        return transformer
    # Stash Anima llm_adapter target selection on the module so LyCORIS (which calls
    # adapter_target_names without an explicit kwarg) and PEFT agree identically.
    transformer._anima_train_llm_adapter = bool(cfg.anima_train_llm_adapter)
    if cfg.kind == "lycoris_lora":
        from .lycoris import apply_lycoris_lora

        return apply_lycoris_lora(transformer, cfg)

    peft_config = cfg.build()
    peft_config.target_modules = set(adapter_target_names(
        transformer,
        cfg.components,
        moss_train_text_refiner=cfg.moss_train_text_refiner,
        anima_train_llm_adapter=cfg.anima_train_llm_adapter,
    ))
    if getattr(transformer, "model_family", None) == "anima" and not cfg.anima_train_llm_adapter:
        # PEFT matches set target_modules by suffix (`key.endswith('.' + target)`), so
        # 'blocks.0.self_attn.q_proj' would otherwise also wrap 'llm_adapter.blocks.0.self_attn.q_proj'.
        peft_config.exclude_modules = r"llm_adapter\..*"
    transformer.requires_grad_(False)
    transformer.add_adapter(peft_config)

    if cfg.kind == "lokr":
        from peft.tuners.lokr.layer import LoKrLayer

        for module in transformer.modules():
            if isinstance(module, LoKrLayer):
                _patch_peft_lokr_layer(module)

    if cfg.init not in ("random", "riemann_loi"):
        from .spectrum_init import spectrum_init

        n = spectrum_init(transformer, cfg.init, cfg.init_cache)
        print(
            f"init     lora_A from base-weight SVD, band={cfg.init}, {n} layer(s)",
            flush=True,
        )

    # PEFT defaults to FP32 after injecting into quantized bases. Make adapter
    # storage/compute precision explicit without changing frozen base weights.
    adapter_dtype = getattr(torch, cfg.dtype)
    for param in transformer.parameters():
        if param.requires_grad:
            param.data = param.data.to(adapter_dtype)

    return transformer


def trainable_parameters(*modules: nn.Module | None) -> list[torch.nn.Parameter]:
    return [
        p for m in modules if m is not None for p in m.parameters() if p.requires_grad
    ]


def count_parameters(*modules: nn.Module | None) -> tuple[int, int]:
    """-> (trainable, total)."""
    trainable = total = 0
    for m in modules:
        if m is None:
            continue
        for p in m.parameters():
            total += p.numel()
            trainable += p.numel() if p.requires_grad else 0
    return trainable, total
