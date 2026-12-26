"""TOML training config.

Unknown keys are a hard error. A typo'd `learing_rate` that silently keeps the default would cost
a full training run to notice, and this trainer exists specifically for runs that are expensive.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from ..data.caption import CaptionConfig, load_protected_tags
from ..data.dataset import DatasetConfig, SubsetConfig
from ..data.texture import TextureConfig
from .curriculum import Curriculum, Phase
from .flow import FlowConfig
from .params import AdapterConfig, ComponentLRs
from .block_lr import BlockLRConfig
from .preserve import PreserveConfig
from .slider import SliderConfig, validate_slider_options
from .perceptual import PerceptualConfig
from .eye_adversarial import EyeAdversarialConfig
from .paired_texture import PairedTextureConfig
from .keymask import KeymaskConfig
from .quant import QuantConfig
from ..modeling.region_tokens import BudgetSchedule
from .optimizer_specs import OPTIMIZERS, supports
from .resolution_schedule import ResolutionSchedule


def _validate_finite_nonnegative(value, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")


@dataclass
class OptimizerConfig:
    kind: str = "adamw"                 # See optimizer_specs. Optimi kinds use optimi_ prefix.
    lr: float = 1e-5
    # Omitted values use the selected optimizer's upstream defaults.
    betas: tuple[float, ...] | None = None
    eps: float | None = None
    weight_decay: float | None = None
    max_grad_norm: float = 1.0
    # sdnq.optim: quantize and/or offload optimizer state. For a 2B full finetune this is not
    # optional -- fp32 AdamW state alone is 16GB.
    quantize_state: bool = False
    offload_state: bool = False
    # Kahan summation over the bf16 master weight. sdnq keeps a per-parameter residual buffer and
    # folds the part of each update that the bf16 cast threw away back into the next one, so
    # updates below an ulp accumulate instead of vanishing. This is *not* an alternative to
    # stochastic rounding -- sdnq applies both (`optim/utils.py:57`), SR on the cast and Kahan on
    # what the cast lost. Costs one extra buffer per trainable parameter.
    use_kahan: bool = False
    # SDNQ Adafactor/CAME update normalization; None preserves upstream defaults.
    norm_mode: str | None = None
    use_first_moment: bool = False  # SDNQ Adafactor; smoothing uses betas[1].
    sinkhorn_iterations: int = 5  # Standalone SinkGD normalization passes.

    # Optimi's name is deliberately separate from SDNQ's use_kahan.
    kahan_sum: bool | str | None = None
    momentum: float = 0.0
    gradient_release: bool = False
    # Number of fused backward-pass optimizer groups (0 = disabled). Works with SDNQ and
    # multi-GPU DDP; steps and frees each parameter group's gradients during backward.
    fused_optimizer_groups: int = 0

    # MND (Matrix Normal Diagonal) options; only active when kind == "mnd".
    mnd_beta2: float | None = None
    mnd_centered: bool = True
    mnd_num_sweeps: int = 1
    mnd_angular_ball: bool = False
    mnd_angular_ball_clip: float | None = 1.0
    mnd_cautious: bool = False
    mnd_lr_1d: float | None = None
    mnd_compile_step: bool = False

    # Riemannion LOI (Locally Optimal Initialization) options; active when adapter.init == "riemann_loi".
    riemann_loi_batches: int = 4
    riemann_loi_scale: float = 1e-3
    riemann_loi_zero_offset: bool = False

    def __post_init__(self):
        self.kind = self.kind.lower()
        _validate_finite_nonnegative(self.lr, "optimizer.lr")
        _validate_finite_nonnegative(self.max_grad_norm, "optimizer.max_grad_norm")
        if type(self.fused_optimizer_groups) is not int or self.fused_optimizer_groups < 0:
            raise ValueError("optimizer.fused_optimizer_groups must be a nonnegative integer")
        if self.fused_optimizer_groups > 0 and self.kind == "riemannion":
            raise ValueError(
                "optimizer.fused_optimizer_groups is not supported by 'riemannion' "
                "(backward-pass partitioning can split paired LoRA (lora_A, lora_B) factors); "
                "set optimizer.fused_optimizer_groups=0"
            )
        if self.gradient_release and self.fused_optimizer_groups > 0:
            raise ValueError("optimizer.gradient_release and optimizer.fused_optimizer_groups cannot both be enabled")
        if self.gradient_release and not self.kind.startswith("optimi_"):
            raise ValueError("optimizer.gradient_release requires an Optimi optimizer")
        if self.gradient_release and self.max_grad_norm != 0:
            raise ValueError("optimizer.gradient_release requires optimizer.max_grad_norm=0; global clipping needs persistent gradients")
        if self.fused_optimizer_groups > 0 and self.max_grad_norm != 0:
            raise ValueError("optimizer.fused_optimizer_groups requires optimizer.max_grad_norm=0; global clipping needs persistent gradients")
        if self.kind not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer: {self.kind!r}")
        spec = OPTIMIZERS[self.kind]
        if type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 1:
            raise ValueError("optimizer.sinkhorn_iterations must be a positive integer")
        if self.kind != "sinkgd" and self.sinkhorn_iterations != 5:
            raise ValueError("optimizer.sinkhorn_iterations only applies to SinkGD")
        if type(self.use_first_moment) is not bool:
            raise ValueError("optimizer.use_first_moment must be true or false")
        if self.use_first_moment and self.kind != "adafactor":
            raise ValueError("optimizer.use_first_moment is only supported by SDNQ Adafactor")
        if self.norm_mode is not None:
            if self.kind not in ("adafactor", "came"):
                raise ValueError("optimizer.norm_mode is only supported by SDNQ Adafactor/CAME")
            if self.norm_mode not in ("relative", "rms_clip", "rms", "clip", "none"):
                raise ValueError(f"unknown optimizer.norm_mode: {self.norm_mode!r}")
        for flag_name in (
            "mnd_centered",
            "mnd_angular_ball",
            "mnd_cautious",
            "mnd_compile_step",
            "riemann_loi_zero_offset",
        ):
            if type(getattr(self, flag_name)) is not bool:
                raise ValueError(f"optimizer.{flag_name} must be true or false")
        if type(self.mnd_num_sweeps) is not int or self.mnd_num_sweeps < 1:
            raise ValueError("optimizer.mnd_num_sweeps must be a positive integer")
        if self.mnd_beta2 is not None and (
            isinstance(self.mnd_beta2, bool)
            or not isinstance(self.mnd_beta2, (int, float))
            or not math.isfinite(self.mnd_beta2)
            or not 0.0 < self.mnd_beta2 < 1.0
        ):
            raise ValueError("optimizer.mnd_beta2 must be finite in (0, 1) or None")
        if self.mnd_angular_ball_clip is not None and (
            isinstance(self.mnd_angular_ball_clip, bool)
            or not isinstance(self.mnd_angular_ball_clip, (int, float))
            or not math.isfinite(self.mnd_angular_ball_clip)
            or self.mnd_angular_ball_clip <= 0.0
        ):
            raise ValueError("optimizer.mnd_angular_ball_clip must be finite and positive or None")
        if self.mnd_lr_1d is not None:
            _validate_finite_nonnegative(self.mnd_lr_1d, "optimizer.mnd_lr_1d")
        if self.kind != "mnd" and (
            self.mnd_beta2 is not None
            or self.mnd_centered is not True
            or self.mnd_num_sweeps != 1
            or self.mnd_angular_ball is not False
            or self.mnd_angular_ball_clip != 1.0
            or self.mnd_cautious is not False
            or self.mnd_lr_1d is not None
            or self.mnd_compile_step is not False
        ):
            raise ValueError("optimizer.mnd_* options only apply when optimizer.kind == 'mnd'")
        if type(self.riemann_loi_batches) is not int or self.riemann_loi_batches < 1:
            raise ValueError("optimizer.riemann_loi_batches must be a positive integer")
        if (
            isinstance(self.riemann_loi_scale, bool)
            or not isinstance(self.riemann_loi_scale, (int, float))
            or not math.isfinite(self.riemann_loi_scale)
            or self.riemann_loi_scale <= 0.0
        ):
            raise ValueError("optimizer.riemann_loi_scale must be finite and positive")
        self.betas = spec.betas if self.betas is None else tuple(self.betas)
        self.eps = spec.eps if self.eps is None else self.eps
        self.weight_decay = spec.weight_decay if self.weight_decay is None else self.weight_decay
        _validate_finite_nonnegative(self.weight_decay, "optimizer.weight_decay")
        if spec.family == "Optimi" and self.kahan_sum is None:
            self.kahan_sum = False if self.kind == "optimi_adan" else "auto"
        if self.kahan_sum is not None and type(self.kahan_sum) is not bool and self.kahan_sum != "auto":
            raise ValueError("optimizer.kahan_sum must be true, false, or 'auto'")
        if len(self.betas) != len(spec.betas):
            raise ValueError(f"optimizer.kind = {self.kind!r} takes {len(spec.betas)} betas; "
                             f"defaults are {spec.betas}, got {self.betas}")
        for i, beta in enumerate(self.betas):
            valid = (
                not isinstance(beta, bool)
                and isinstance(beta, (int, float))
                and math.isfinite(beta)
                and (
                    beta < 0 if self.kind == "adafactor" and i == 0
                    else 0 < beta < 1 if self.kind == "mnd"
                    else 0 <= beta < 1
                )
            )
            if not valid:
                raise ValueError(f"optimizer.betas[{i}] is invalid for {self.kind}: {beta}")
        if self.eps is not None and (
            isinstance(self.eps, bool)
            or not isinstance(self.eps, (int, float))
            or not math.isfinite(self.eps)
            or not self.eps > 0
        ):
            raise ValueError("optimizer.eps must be finite and positive")
        if (
            (self.quantize_state and not supports(self.kind, "quantize_state"))
            or (self.offload_state and not supports(self.kind, "offload_state"))
            or (self.use_kahan and not supports(self.kind, "use_kahan"))
        ):
            raise ValueError(
                f"optimizer.use_kahan/quantize_state/offload_state are not supported by {self.kind!r}"
            )
        if spec.family != "Optimi" and self.kahan_sum is not None:
            raise ValueError("optimizer.kahan_sum is only supported by Optimi")
        if self.kind != "optimi_sgd" and self.momentum != 0:
            raise ValueError("optimizer.momentum is only supported by optimi_sgd")
        if (
            isinstance(self.momentum, bool)
            or not isinstance(self.momentum, (int, float))
            or not math.isfinite(self.momentum)
            or not 0 <= self.momentum < 1
        ):
            raise ValueError("optimizer.momentum must be in [0, 1)")


@dataclass
class ScheduleConfig:
    kind: str = "constant"              # "constant" | "cosine" | "linear" | "rex" | "rerex"
    warmup_steps: int = 0
    # Floor for every decaying schedule, as a fraction of the group's peak LR. sd-scripts hardcodes
    # 0.001 for REX/ReREX; leaving this at 0.0 makes them decay all the way to zero instead.
    min_lr_ratio: float = 0.0

    # --- rex ---
    d: float = 0.9                      # decay sharpness; 0 == linear, higher holds the peak longer

    # --- rerex ---
    global_d: float = 0.78              # `d` of the outer curve the segment endpoints ride
    local_d: float = 0.85               # `d` of the decay inside each segment
    weight_power: float = 1.5           # step-budget skew toward early segments; 0 == equal lengths
    num_segments: int = 8

    def __post_init__(self):
        if self.kind not in ("constant", "cosine", "linear", "rex", "rerex"):
            raise ValueError(f"unknown schedule.kind: {self.kind!r}")
        if not 0.0 <= self.min_lr_ratio < 1.0:
            raise ValueError(f"schedule.min_lr_ratio must be in [0, 1), got {self.min_lr_ratio}")
        # d == 1 makes the REX denominator collapse to the numerator: a flat curve that falls off a
        # cliff at the very last step, and a 0/0 there. Rejected rather than clamped.
        for name in ("d", "global_d", "local_d"):
            v = getattr(self, name)
            if not 0.0 <= v < 1.0:
                raise ValueError(f"schedule.{name} must be in [0, 1), got {v}")
        if self.num_segments < 1:
            raise ValueError(f"schedule.num_segments must be >= 1, got {self.num_segments}")
        if self.weight_power < 0.0:
            raise ValueError(f"schedule.weight_power must be >= 0, got {self.weight_power}")


@dataclass
class RTIConfig:
    enabled: bool = False
    dense_prefix_blocks: int = 2
    dense_suffix_blocks: int = 2
    size_buckets: int = 17
    start_keep: float = .98
    target_keep: float = .75
    identity_steps: int = 0
    warmup_steps: int = 0
    anneal_steps: int = 1000
    budget_steps: list[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.enabled:
            return
        if self.dense_prefix_blocks < 0 or self.dense_suffix_blocks < 1 or self.size_buckets < 1:
            raise ValueError("RTI requires non-negative prefix, positive suffix, and positive size_buckets")
        BudgetSchedule(self.start_keep, self.target_keep, self.identity_steps, self.warmup_steps, self.anneal_steps, tuple(self.budget_steps))

    def schedule(self):
        return BudgetSchedule(self.start_keep, self.target_keep, self.identity_steps, self.warmup_steps, self.anneal_steps, tuple(self.budget_steps))


# The converted diffusers repo (see README section 0). `MAGE_FLOW_MODEL` overrides it, so a machine
# that keeps the model somewhere fixed does not have to set `model_path` in every config; the
# relative fallback resolves for the common layout where the model sits beside this checkout.
DEFAULT_MODEL_PATH = os.environ.get("MAGE_FLOW_MODEL", "mage-flow")


@dataclass
class TrainConfig:
    model_family: str = "auto"  # auto | mage_flow | flux3 | moss_image | anima
    model_path: str = DEFAULT_MODEL_PATH
    transformer_path: str | None = None
    text_encoder_path: str | None = None
    vae_path: str | None = None
    flux2_vae: bool = False  # Experimental: pack FLUX.2 32c/8x latents to Mage's 128c/16x layout.
    tokenizer_path: str | None = None
    tokenizer_2_path: str | None = None
    output_dir: str = "output"
    run_name: str = "mageflow"

    epochs: int = 1
    max_steps: int | None = None
    # int, or {longest_side_threshold: micro_batch_size} e.g. {512 = 8, 1024 = 4, 1536 = 1}.
    batch_size: int | dict[int, int] = 1
    gradient_accumulation_steps: int = 1
    pack_resolutions: bool = False
    pack_mode: str = "samples"          # "samples" (legacy fixed batch_size, per-sample loss) | "tokens" (MOSS token budget, per-token loss)
    pack_token_budget: int = 8576       # MOSS paper Stage 3 default: 8576 image+text tokens per pack
    checkpoint_blocks: list[int] | None = None
    attention_backend: str = "sdpa"
    cache_text_embeddings: bool = False
    text_cache_batch_size: int = 4
    caption_variations: int = 0
    caption_cache_path: str | None = None
    offload_text_encoder: bool = False
    compile_text_encoder: bool = False
    text_encoder_embedding_only: bool = False
    max_text_tokens: int = 512
    activation_offload: bool = False
    activation_offload_budget_mb: int = 1024
    activation_offload_pin_memory: bool = False
    activation_offload_prefetch: bool = False
    nonfinite_patience: int = 3
    gradient_checkpointing: bool = True
    dtype: str = "bfloat16"
    # Export dtype for saved checkpoints / LoRAs (None inherits train.dtype).
    # Casting happens on CPU so Turing/T4 FP16+FP32-adapter runs can export standard BF16 LoRAs.
    save_dtype: str | None = None
    compressed_adaln_dtype: str = "float32"
    seed: int = 42
    num_workers: int = 2
    # Images per VAE forward under `dataset.source = "encode"`. The encode runs under no_grad and
    # is freed before the transformer allocates, so the step peak is max(train, encode) -- this
    # knob decides which of the two wins. Raising it buys nothing: measured at 1024px on 413
    # images, mean step time is 6.52 / 6.52 / 6.53 s/it at chunk 1 / 2 / 6 while peak goes
    # 18.2 / 19.3 / 23.1 GB, and chunk 12 OOMs outright. The VAE encode is not launch-bound, so
    # there is no throughput to recover by batching it. Leave this at 1.
    vae_encode_chunk: int = 1

    save_every_steps: int | None = None
    save_every_epochs: int | None = 1
    moss_qkv_format: str = "auto"  # auto: fused for supported MOSS exports; otherwise separated
    save_native: bool = True            # also write a ComfyUI-loadable single file
    keep_last_n: int | None = None
    resume_from: str | None = None
    resume_mode: str = "exact"  # exact: full saved state; weights: new phase from adapter file.
    # Optimizer + scheduler state alongside each checkpoint. Required to resume; costs roughly the
    # optimizer-state size on disk per checkpoint, which for a quantized full FT is ~3.5GB.
    save_optimizer_state: bool = False
    skip_final_save: bool = False       # benchmarking only
    # Texture curricula are refused on more than one process. Two runs degraded anatomy
    # progressively against single-GPU at MATCHED steps -- so it is not the halved step count, and
    # more steps do not fix it. The cause is not identified: ranks seeding identically was found
    # and fixed (`set_seed(device_specific=True)`), but was never shown to be the mechanism.
    #
    # This exists so re-testing that fix is a deliberate act rather than the default. It is not a
    # "I know better" switch -- if a run under it comes out clean against a single-GPU control at
    # matched steps, the gate should be removed, not the override left on.
    allow_multi_gpu_texture: bool = False

    log_every: int = 1
    # Progress display. "auto" draws a tqdm bar when stdout is a terminal and falls back to the
    # plain per-step line when it is not -- a bar redirected to a file is thousands of \r-separated
    # fragments. "bar"/"plain" force it either way; "off" suppresses the per-step line entirely.
    progress: str = "auto"              # "auto" | "bar" | "plain" | "off"

    # torch.compile, via Accelerate's TorchDynamoPlugin so the compile/DDP ordering is handled.
    # None = off. Measure before enabling: bucketing means many input shapes, and every distinct
    # shape is a potential recompile.
    compile: str | None = None          # "default" | "reduce-overhead" | "max-autotune"
    # Dynamic shapes. Effectively mandatory here -- with static shapes each bucket compiles its
    # own graph and dynamo's recompile limit (8) is exhausted almost immediately, after which it
    # silently falls back to eager for the rest of the run.
    compile_dynamic: bool = True
    # Compile the repeated transformer block once instead of the whole trunk. 28 identical blocks,
    # so this cuts compile time by roughly that factor for nearly all of the benefit.
    compile_regional: bool = True
    # Experimental alternative to the lower-memory outer checkpoint boundary.
    moss_checkpoint_inside_compile: bool = False
    # Optimizer-agnostic gradient alignment (T³ / Nexus).
    grad_align: str = "none"          # "none" | "t3" | "nexus"
    grad_align_eta: float = 0.3       # T³ shift radius eta / Nexus inner step gamma
    grad_align_steps: int = 2         # Nexus inner micro-steps K (>= 2)
    grad_align_targets: str = "all"   # "all" | "lora" | "mlp" | "attn"

    def __post_init__(self):
        if self.resume_mode not in ("exact", "weights"):
            raise ValueError("train.resume_mode must be exact or weights")
        if self.resume_mode == "weights" and not self.resume_from:
            raise ValueError("train.resume_mode='weights' requires train.resume_from")
        if self.moss_qkv_format not in ("auto", "separated", "fused"):
            raise ValueError("train.moss_qkv_format must be auto, separated or fused")
        if self.model_family not in ("auto", "mage_flow", "flux3", "moss_image", "anima"):
            raise ValueError("train.model_family must be auto, mage_flow, flux3, moss_image or anima")
        if self.save_dtype is not None and self.save_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(
                f"train.save_dtype must be None, 'bfloat16', 'float16', or 'float32', got {self.save_dtype!r}"
            )
        if not isinstance(self.grad_align, str) or self.grad_align.lower() not in ("none", "t3", "nexus"):
            raise ValueError("train.grad_align must be 'none', 't3', or 'nexus'")
        self.grad_align = self.grad_align.lower()
        if (
            isinstance(self.grad_align_eta, bool)
            or not isinstance(self.grad_align_eta, (int, float))
            or not math.isfinite(self.grad_align_eta)
            or self.grad_align_eta <= 0.0
        ):
            raise ValueError("train.grad_align_eta must be finite and positive")
        if type(self.grad_align_steps) is not int or self.grad_align_steps < 2:
            raise ValueError("train.grad_align_steps must be an integer >= 2")
        if not isinstance(self.grad_align_targets, str) or self.grad_align_targets.lower() not in ("all", "lora", "mlp", "attn"):
            raise ValueError("train.grad_align_targets must be 'all', 'lora', 'mlp', or 'attn'")
        self.grad_align_targets = self.grad_align_targets.lower()
        if self.compile is False:
            self.compile = None
        from ..tools.windows_toolchain import validate_windows_attention
        validate_windows_attention(self.attention_backend, self.pack_resolutions)
        from ..modeling.loader import resolve_model_family
        resolved_family = resolve_model_family(
            self.model_path, self.model_family, transformer_path=self.transformer_path
        )
        allows_sdpa_packing = resolved_family in ("flux3", "moss_image", "anima")
        if type(self.gradient_accumulation_steps) is not int or self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"train.gradient_accumulation_steps must be a positive integer, got {self.gradient_accumulation_steps!r}"
            )
        if isinstance(self.batch_size, dict):
            if not self.batch_size:
                raise ValueError("train.batch_size map must not be empty")
            normalized_batch_size: dict[int, int] = {}
            for k, v in self.batch_size.items():
                if isinstance(k, bool) or not isinstance(k, (int, str)):
                    raise ValueError(f"train.batch_size tier key must be a positive integer, got {k!r}")
                try:
                    tier = int(k)
                except ValueError as exc:
                    raise ValueError(f"train.batch_size tier key must be a positive integer, got {k!r}") from exc
                if tier < 1:
                    raise ValueError(f"train.batch_size tier key must be a positive integer, got {k!r}")
                if type(v) is not int or v < 1:
                    raise ValueError(
                        f"train.batch_size[{tier}] must be a positive integer, got {v!r}"
                    )
                normalized_batch_size[tier] = v
            self.batch_size = normalized_batch_size
        elif type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError(f"train.batch_size must be a positive integer, got {self.batch_size!r}")
        if self.pack_mode not in ("samples", "tokens"):
            raise ValueError("train.pack_mode must be 'samples' or 'tokens'")
        if self.pack_mode == "tokens" and not self.pack_resolutions:
            raise ValueError(
                "train.pack_mode='tokens' requires train.pack_resolutions=true "
                "(set train.pack_mode='samples' or enable train.pack_resolutions)"
            )
        if type(self.pack_token_budget) is not int or self.pack_token_budget < 512:
            raise ValueError("train.pack_token_budget must be an integer >= 512")
        if self.pack_resolutions and self.attention_backend == "sdpa" and not allows_sdpa_packing:
            raise ValueError("pack_resolutions requires packed attention and a positive batch_size")
        if type(self.text_cache_batch_size) is not int or self.text_cache_batch_size < 1:
            raise ValueError("train.text_cache_batch_size must be a positive integer")
        for name in ("compile_text_encoder", "text_encoder_embedding_only", "moss_checkpoint_inside_compile"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"train.{name} must be a boolean")
        if type(self.nonfinite_patience) is not int or self.nonfinite_patience < 1:
            raise ValueError("train.nonfinite_patience must be a positive integer")
        if type(self.seed) is not int or (self.seed != -1 and not 0 <= self.seed <= 2**32 - 1):
            raise ValueError(
                f"train.seed must be -1 (random each start) or an integer in [0, {2**32 - 1}], got {self.seed!r}"
            )
        if type(self.activation_offload_budget_mb) is not int or self.activation_offload_budget_mb < 1:
            raise ValueError("activation_offload_budget_mb must be a positive integer (per rank)")
        if self.activation_offload and (not self.gradient_checkpointing or self.compile):
            raise ValueError("Activation offload requires gradient checkpointing and compile disabled")
        if self.activation_offload_prefetch and not self.activation_offload_pin_memory:
            raise ValueError("Activation prefetch requires pinned activation memory")
        if self.max_text_tokens < 1:
            raise ValueError("max_text_tokens must be positive")
        if self.attention_backend not in ("sdpa", "torch_varlen", "flash_attn_2", "flash_attn_3"):
            raise ValueError("Unsupported attention_backend")
        if self.checkpoint_blocks is not None:
            if not self.gradient_checkpointing or not isinstance(self.checkpoint_blocks, list):
                raise ValueError("checkpoint_blocks requires gradient_checkpointing and a list")
            if any(type(i) is not int or i < 0 for i in self.checkpoint_blocks) or len(set(self.checkpoint_blocks)) != len(self.checkpoint_blocks):
                raise ValueError("checkpoint_blocks must contain unique nonnegative indices")
        compile_backends = ("sdpa", "torch_varlen")
        if resolved_family in ("moss_image", "anima"):
            compile_backends += ("flash_attn_2",)
        if self.compile is not None and (not self.compile_regional or self.attention_backend not in compile_backends or self.compile not in ("default", "max-autotune-no-cudagraphs")):
            raise ValueError("Compile requires regional SDPA/torch_varlen (or flash_attn_2 for MOSS/Anima) and default/max-autotune-no-cudagraphs mode")
        if self.compressed_adaln_dtype not in ("float32", "bfloat16"):
            raise ValueError("train.compressed_adaln_dtype must be float32 or bfloat16")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"unknown dtype: {self.dtype}")
        if self.vae_encode_chunk < 1:
            raise ValueError(
                f"train.vae_encode_chunk must be >= 1, got {self.vae_encode_chunk}")
        if self.progress not in ("auto", "bar", "plain", "off"):
            raise ValueError(
                f"train.progress must be auto|bar|plain|off, got {self.progress!r}")


@dataclass
class SelfFlowConfig:
    enabled: bool = False
    ema_dtype: str = 'bfloat16'
    ema_device: str = 'cuda'
    adaln_fp32: bool = True
    stochastic_rounding: bool = True
    decay: float = .99
    weight: float = .8

    def __post_init__(self):
        if self.ema_dtype not in ('float32', 'bfloat16') or self.ema_device not in ('cpu', 'cuda'):
            raise ValueError('Invalid Self-Flow EMA dtype/device')
        if not 0 <= self.decay < 1 or not 0 <= self.weight < float('inf'):
            raise ValueError('Self-Flow needs 0 <= decay < 1 and finite nonnegative weight')


@dataclass
class Config:
    resolution_schedule: ResolutionSchedule = field(default_factory=ResolutionSchedule)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(path=""))
    flow: FlowConfig = field(default_factory=FlowConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    component_lr: ComponentLRs = field(default_factory=ComponentLRs)
    block_lr: BlockLRConfig = field(default_factory=BlockLRConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    preserve: PreserveConfig = field(default_factory=PreserveConfig)
    rti: RTIConfig = field(default_factory=RTIConfig)
    self_flow: SelfFlowConfig = field(default_factory=SelfFlowConfig)
    perceptual: PerceptualConfig = field(default_factory=PerceptualConfig)
    adversarial: EyeAdversarialConfig = field(default_factory=EyeAdversarialConfig)
    paired_texture: PairedTextureConfig = field(default_factory=PairedTextureConfig)
    keymask: KeymaskConfig = field(default_factory=KeymaskConfig)
    slider: SliderConfig = field(default_factory=SliderConfig)
    # `[[curriculum]]` -- an array of tables, so it is built by hand in `load_config` rather than
    # through `_SECTIONS`. Empty by default; an empty curriculum is exactly today's behaviour.
    curriculum: Curriculum = field(default_factory=Curriculum)

    @property
    def is_lora(self) -> bool:
        return self.adapter.kind != "none"


# `from __future__ import annotations` makes dataclass field types plain strings, so the section
# classes are resolved from this table rather than from field introspection.
_SECTIONS = {
    "resolution_schedule": ResolutionSchedule,
    "train": TrainConfig,
    "dataset": DatasetConfig,
    "flow": FlowConfig,
    "optimizer": OptimizerConfig,
    "schedule": ScheduleConfig,
    "component_lr": ComponentLRs,
    "block_lr": BlockLRConfig,
    "adapter": AdapterConfig,
    "quant": QuantConfig,
    "preserve": PreserveConfig,
    "rti": RTIConfig,
    "self_flow": SelfFlowConfig,
    "perceptual": PerceptualConfig,
    "adversarial": EyeAdversarialConfig,
    "paired_texture": PairedTextureConfig,
    "keymask": KeymaskConfig,
    "slider": SliderConfig,
}


def _build(cls, data: dict, path: str):
    """Instantiate a flat dataclass from a dict, rejecting unknown keys."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"[{path}] unknown key(s): {unknown}. Valid: {sorted(known)}")
    return cls(**{k: v for k, v in data.items() if k in known})


def validate_model_options(cfg):
    if cfg.train.resume_mode == "weights":
        from .adapter_loading import validate_weights_source
        validate_weights_source(cfg)
    from ..tools.windows_toolchain import validate_windows_attention
    validate_windows_attention(cfg.train.attention_backend, cfg.train.pack_resolutions)
    if cfg.train.dtype == "float16" and (
        cfg.optimizer.gradient_release or cfg.optimizer.fused_optimizer_groups > 0
    ):
        raise ValueError(
            "train.dtype='float16' cannot be combined with optimizer.gradient_release or "
            "optimizer.fused_optimizer_groups > 0 (backward-hook optimizer steps run before "
            "post-backward dynamic FP16 loss scaling can check and unscale gradients). "
            "Disable optimizer.gradient_release and set optimizer.fused_optimizer_groups=0 for FP16 training."
        )
    if cfg.train.activation_offload and cfg.self_flow.enabled:
        raise ValueError("Activation offload does not yet support Self-Flow's alternate forward")
    if cfg.paired_texture.scale and (cfg.flow.dual_timestep or cfg.self_flow.enabled
                                     or any(p.mode == 'texture' for p in cfg.curriculum.phases)):
        raise ValueError('Paired texture loss requires scalar timesteps and unmasked images; '
                         'dual timestep, Self-Flow and texture curriculum phases are unsupported')
    if cfg.dataset.masked:
        # Painted masks weight the per-cell flow (and HF) loss. The terms below compare whole
        # decoded images or global feature statistics, so there is no per-pixel weight to give them;
        # refused here rather than at the first batch, which the GUI never reaches.
        unsupported = [name for name, on in (
            ("paired_texture", bool(cfg.paired_texture.scale)), ("self_flow", cfg.self_flow.enabled),
            ("perceptual", cfg.perceptual.enabled), ("adversarial", cfg.adversarial.enabled)) if on]
        if unsupported:
            raise ValueError(f"painted dataset masks weight the flow loss only and cannot be combined "
                             f"with {', '.join(unsupported)}; disable it or set dataset.use_masks = false")
        if (any(p.mode == 'texture' for p in cfg.curriculum.phases)
                and any(s.mask_path and s.texture for s in cfg.dataset.active_subsets())):
            raise ValueError("texture crops are cut per step from the source and do not carry painted "
                             "masks; list masked folders as [[dataset.subsets]] with texture = false, "
                             "or drop the texture curriculum phases")
    validate_slider_options(cfg)
    if cfg.adversarial.enabled and (not cfg.perceptual.enabled
                                    or not cfg.perceptual.dedicated_low_noise
                                    or cfg.perceptual.weight != 0):
        raise ValueError('Eye adversarial experiment requires dedicated eye examples and perceptual.weight=0 (LPIPS off)')
    from ..modeling.loader import resolve_model_family
    cfg.train.model_family = resolve_model_family(
        cfg.train.model_path, cfg.train.model_family, transformer_path=cfg.train.transformer_path
    )
    if cfg.keymask.enabled and (cfg.train.model_family != "moss_image" or cfg.slider.enabled):
        raise ValueError("Keymask attention loss requires MOSS image training without sliders")
    if cfg.dataset.caption.uses_moss and cfg.train.model_family != "moss_image":
        raise ValueError("MOSS sidecar caption variants require a MOSS-Image model")
    if cfg.block_lr.enabled:
        if cfg.train.model_family not in ('moss_image', 'anima') or not (
                cfg.adapter.kind in ('none', 'lora', 'lokr') or (cfg.adapter.kind == 'lycoris_lora'
                                             and cfg.adapter.lycoris_algo in ('locon', 'lokr', 'dora'))):
            raise ValueError('Experimental block LR requires MOSS or Anima full finetuning, PEFT LoRA/LoKr or LyCORIS LoCon/LoKr/DoRA training')
        from .block_lr import block_count_for_family
        cfg.block_lr.validate_for_model(block_count_for_family(cfg.train.model_family))
    if cfg.train.moss_checkpoint_inside_compile and cfg.train.model_family != "moss_image":
        raise ValueError("train.moss_checkpoint_inside_compile requires MOSS-Image")
    if cfg.quant.preset != "custom":
        allowed_dtypes = ("bfloat16", "float16") if cfg.quant.preset == "standard" else ("bfloat16",)
        if (
            cfg.train.model_family not in ("moss_image", "anima")
            or not cfg.is_lora
            or cfg.train.dtype not in allowed_dtypes
        ):
            raise ValueError(
                "Quantization presets require MOSS or Anima adapter training "
                "(BF16/FP16 for 'standard', BF16 for 'balanced'/'fast'); "
                "use quant.preset='custom' for full finetuning or other models"
            )
    if cfg.quant.frozen_matmul:
        supported_adapter = cfg.adapter.kind in ("lora", "lokr") or (
            cfg.adapter.kind == "lycoris_lora"
            and (
                (cfg.adapter.lycoris_algo in ("locon", "lokr") and cfg.adapter.lycoris_bypass)
                or cfg.adapter.lycoris_algo == "dora"
            )
        )
        if (cfg.train.model_family not in ("moss_image", "anima") or cfg.train.dtype != "bfloat16"
                or not supported_adapter or cfg.adapter.dtype != "bfloat16"
                or cfg.adapter.init != "random" or cfg.quant.weights_dtype != "int8"
                or cfg.quant.group_size != -1 or cfg.quant.use_stochastic_rounding
                or cfg.quant.dynamic_loss_threshold is not None):
            raise ValueError("Frozen SDNQ INT8 matmul input-gradient path requires MOSS or Anima BF16 "
                             "PEFT LoRA/LoKr, bypass LyCORIS LoCon/LoKr, or LyCORIS DoRA, BF16 adapters and random initialization, "
                             "INT8 weights, group_size=-1, stochastic rounding off and no dynamic "
                             "loss threshold. Choose quant.preset='balanced' or 'fast' for the "
                             "quantization settings, or disable quantized matmul.")
    if cfg.quant.use_hadamard and not cfg.quant.frozen_matmul:
        training_hadamard = (
            cfg.train.model_family in ('moss_image', 'anima') and not cfg.is_lora
            and cfg.train.dtype == 'bfloat16' and cfg.quant.backend == 'sdnq'
            and cfg.quant.mode == 'training' and cfg.quant.weights_dtype == 'int8'
            and cfg.quant.group_size == -1 and cfg.quant.use_quantized_matmul is True
            and cfg.quant.dynamic_loss_threshold is None
        )
        if not training_hadamard:
            raise ValueError("Hadamard requires frozen MOSS/Anima INT8 matmul, or MOSS/Anima BF16 full finetuning "
                             "with SDNQ training mode, INT8 weights, group_size=-1, quantized matmul on "
                             "and no dynamic loss threshold")
    if cfg.train.moss_qkv_format == 'fused':
        if cfg.train.model_family != 'moss_image':
            raise ValueError("Fused QKV export is only supported for MOSS-Image")
        if cfg.adapter.kind not in ('none', 'lora') and not (
                cfg.adapter.kind == 'lycoris_lora' and cfg.adapter.lycoris_algo == 'locon'):
            raise ValueError("Fused QKV export supports full finetuning and plain LoRA/LoCon; use separated for LoKr/DoRA")
    if cfg.quant.backend == "convrot":
        if (cfg.quant.mode != "frozen" or cfg.train.model_family != "moss_image"
                or cfg.adapter.kind != "lycoris_lora" or cfg.adapter.lycoris_algo != "locon"
                or not cfg.adapter.lycoris_bypass or cfg.adapter.init != "random"
                or cfg.train.dtype != "bfloat16" or cfg.adapter.dtype != "bfloat16"):
            raise ValueError("Experimental ConvRot requires MOSS, quant.mode='frozen', BF16 training "
                             "and BF16 LyCORIS LoCon with bypass enabled and random initialization")
        if cfg.train.save_optimizer_state:
            raise ValueError(
                "quant.backend='convrot' does not support train.save_optimizer_state=true "
                "(ConvRot QuantizedTensor cannot be serialized by full-state safetensors checkpoints). "
                "Set train.save_optimizer_state=false or use SDNQ quantization."
            )
    if cfg.train.pack_mode == "tokens" and not cfg.train.pack_resolutions:
        raise ValueError(
            "train.pack_mode='tokens' requires train.pack_resolutions=true "
            "(set train.pack_mode='samples' or enable train.pack_resolutions)"
        )
    if cfg.train.model_family in ('flux3', 'moss_image'):
        cfg.train.flux2_vae = True
        if (cfg.flow.dual_timestep or cfg.self_flow.enabled or cfg.rti.enabled or
            cfg.perceptual.enabled or cfg.adversarial.enabled or cfg.preserve.enabled):
            raise ValueError('Flux3/MOSS supports text-to-image flow training without RTI, Self-Flow, dual timestep or decoded losses')
        if cfg.train.model_family == 'flux3' and cfg.curriculum.phases:
            raise ValueError('Flux3 does not support curricula')
        backends = ('sdpa', 'torch_varlen', 'flash_attn_2') if cfg.train.model_family == 'moss_image' else ('sdpa', 'torch_varlen')
        if cfg.train.attention_backend not in backends:
            raise ValueError('Flux3/MOSS requires SDPA or torch_varlen (also flash_attn_2 for MOSS)')
        if cfg.train.model_family == 'flux3' and cfg.train.checkpoint_blocks is not None:
            raise ValueError('Flux3 requires all-block checkpointing')
        if (
            cfg.train.model_family == 'moss_image'
            and cfg.train.checkpoint_blocks is not None
            and cfg.train.compile is not None
            and cfg.train.moss_checkpoint_inside_compile
        ):
            raise ValueError('MOSS selective checkpoint_blocks requires moss_checkpoint_inside_compile = false')
        if cfg.train.compile_text_encoder or cfg.train.text_encoder_embedding_only:
            raise ValueError('Flux3/MOSS text extraction requires compile_text_encoder=false and text_encoder_embedding_only=false')
    if cfg.train.model_family == 'anima':
        if cfg.train.flux2_vae:
            raise ValueError('Anima uses Wan2.1/Qwen-Image 16-channel VAE and cannot enable train.flux2_vae=true')
        if (cfg.flow.dual_timestep or cfg.self_flow.enabled or cfg.rti.enabled or
            cfg.perceptual.enabled or cfg.adversarial.enabled or cfg.preserve.enabled):
            raise ValueError('Anima supports text-to-image flow training without RTI, Self-Flow, dual timestep, preservation, or decoded losses')
        if cfg.train.attention_backend not in ('sdpa', 'torch_varlen', 'flash_attn_2'):
            raise ValueError('Anima requires attention_backend in sdpa, torch_varlen, or flash_attn_2')
        if cfg.train.compile_text_encoder or cfg.train.text_encoder_embedding_only:
            raise ValueError('Anima text extraction requires compile_text_encoder=false and text_encoder_embedding_only=false')
        if cfg.train.cache_text_embeddings:
            if cfg.adapter.anima_train_llm_adapter:
                raise ValueError(
                    'train.cache_text_embeddings cannot be combined with adapter.anima_train_llm_adapter=true '
                    '(cached Anima embeddings bypass llm_adapter); set train.cache_text_embeddings=false'
                )
    if cfg.train.grad_align != 'none':
        if cfg.optimizer.gradient_release or cfg.optimizer.fused_optimizer_groups > 0:
            raise ValueError(
                'train.grad_align cannot be combined with optimizer.gradient_release or '
                'optimizer.fused_optimizer_groups (trial shifts require persistent gradients)'
            )
        if cfg.slider.enabled or cfg.self_flow.enabled:
            raise ValueError('train.grad_align cannot be combined with slider or Self-Flow training')
        if cfg.train.grad_align_targets == 'lora' and not cfg.is_lora:
            raise ValueError("train.grad_align_targets='lora' requires an adapter (adapter.kind != 'none')")
        needed_splits = 2 if cfg.train.grad_align == 't3' else cfg.train.grad_align_steps
        accum = cfg.train.gradient_accumulation_steps
        if accum == 1 and not (cfg.train.pack_resolutions and cfg.train.pack_mode == 'tokens'):
            if isinstance(cfg.train.batch_size, int) and cfg.train.batch_size < needed_splits:
                raise ValueError(
                    f"train.grad_align={cfg.train.grad_align!r} requires at least {needed_splits} splits per step: "
                    f"increase train.batch_size to >= {needed_splits} or set train.gradient_accumulation_steps >= {needed_splits}"
                )
            if isinstance(cfg.train.batch_size, dict) and any(v < needed_splits for v in cfg.train.batch_size.values()):
                raise ValueError(
                    f"train.grad_align={cfg.train.grad_align!r} requires at least {needed_splits} splits per step: "
                    f"set every train.batch_size tier >= {needed_splits} or set train.gradient_accumulation_steps >= {needed_splits}"
                )
        elif 1 < accum < needed_splits:
            raise ValueError(
                f"train.grad_align={cfg.train.grad_align!r} with gradient_accumulation_steps > 1 requires "
                f"train.gradient_accumulation_steps >= {needed_splits} (got {accum}); "
                f"use gradient_accumulation_steps >= {needed_splits} or gradient_accumulation_steps = 1 with batch_size >= {needed_splits}"
            )
    reso_step = cfg.dataset.bucket_reso_steps
    if type(reso_step) is not int or reso_step < 1:
        raise ValueError(f"dataset.bucket_reso_steps must be a positive integer, got {reso_step!r}")
    if (cfg.train.model_family in ("moss_image", "anima") or cfg.train.flux2_vae) and reso_step % 16 != 0:
        raise ValueError(
            f"dataset.bucket_reso_steps must be a positive multiple of 16 for MOSS-Image / Anima / FLUX.2 VAE "
            f"(16px DiT token grid), got {reso_step}"
        )
    if cfg.quant.mode == "training" and OPTIMIZERS[cfg.optimizer.kind].family != "SDNQ" and cfg.optimizer.kind != "mnd":
        if cfg.optimizer.kind.startswith("optimi_"):
            raise ValueError("Optimi does not yet support SDNQ training tensors. Use quant.mode='none' "
                             "for full finetuning, or 'frozen' for adapters.")
        sdnq_opts = ", ".join(k for k, s in OPTIMIZERS.items() if s.family == "SDNQ" or k == "mnd")
        raise ValueError(
            f"quant.mode='training' requires an SDNQ-compatible optimizer ({sdnq_opts}), "
            f"got optimizer.kind={cfg.optimizer.kind!r}. Use quant.mode='none' for full finetuning "
            f"with {cfg.optimizer.kind!r}, or switch to 'mnd' or an SDNQ optimizer such as 'adamw8bit'."
        )
    if cfg.is_lora:
        effective_components = set(cfg.adapter.components)
        if cfg.train.model_family == "moss_image" and not cfg.adapter.moss_train_text_refiner:
            effective_components.discard("text_attn")
        effective_components -= {"adaln", "rti", "base"}
        if cfg.component_lr.base is not None:
            raise ValueError(
                f"[component_lr] sets base={cfg.component_lr.base!r}, which is not supported for "
                f"adapters (adapter.kind={cfg.adapter.kind!r}); remove component_lr.base."
            )
        noop = {
            c: lr for c, lr in cfg.component_lr.explicit().items()
            if lr not in (None, 0.0) and c not in effective_components
        }
        if noop:
            hint = ""
            if (
                "text_attn" in noop
                and cfg.train.model_family == "moss_image"
                and not cfg.adapter.moss_train_text_refiner
            ):
                hint = " (adapter.moss_train_text_refiner is false, so no MOSS text_attn targets exist)"
            raise ValueError(
                f"[component_lr] sets {noop} but no active adapter target exists there{hint}. "
                f"Active adapter components: {sorted(effective_components)}."
            )
    if cfg.perceptual.enabled:
        if cfg.perceptual.dedicated_low_noise and (cfg.train.gradient_accumulation_steps != 1
                                                  or type(cfg.train.batch_size) is not int
                                                  or cfg.train.resume_from):
            raise ValueError('Dedicated eye experiment requires a fresh run, integer batch_size and gradient_accumulation_steps=1')
        if (not cfg.train.flux2_vae or not cfg.train.pack_resolutions
                or cfg.dataset.source != 'latents' or cfg.flow.dual_timestep
                or cfg.self_flow.enabled or cfg.rti.enabled or cfg.curriculum.phases
                or cfg.preserve.enabled or cfg.flow.hf_scale or cfg.flow.use_ot
                or cfg.optimizer.gradient_release or cfg.optimizer.fused_optimizer_groups > 0):
            raise ValueError('Decoded perceptual loss requires packed cached FLUX.2/VSF3 latents; '
                             'dual timestep, Self-Flow, RTI, curriculum, preservation, HF loss, OT, '
                             'gradient release and fused optimizer groups must be disabled for this experiment')
    if cfg.self_flow.enabled:
        if (cfg.train.model_family != 'mage_flow' or cfg.is_lora
                or not cfg.train.pack_resolutions or not cfg.flow.dual_timestep
                or cfg.rti.enabled or cfg.curriculum.phases or cfg.preserve.enabled
                or cfg.flow.hf_scale or cfg.flow.use_ot or cfg.optimizer.gradient_release
                or cfg.optimizer.fused_optimizer_groups > 0
                or cfg.quant.mode == 'frozen' or cfg.quant.use_quantized_matmul is True
                or cfg.dataset.source != 'latents' or not cfg.train.cache_text_embeddings):
            raise ValueError('Experimental Self-Flow requires Mage-Flow full finetuning, '
                             'packed cached latents, Cached Text Encoder, and dual timestep. '
                             'RTI, curriculum, preservation, HF loss, OT, gradient release, '
                             'fused optimizer groups, frozen quantization and quantized matmul are not supported together with it.')


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    if (raw.get('resolution_schedule', {}).get('enabled')
            and raw['resolution_schedule'].get('unit', 'steps') == 'steps'):
        forbidden = {'epochs', 'save_every_epochs'} & raw.get('train', {}).keys()
        if forbidden:
            raise ValueError(f'Staged resolution training is step-driven; remove train keys {sorted(forbidden)}')
    if raw.get("adapter", {}).get("kind") == "lycoris_lora":
        raw_train = raw.get("train", {})
        if not raw_train.get("activation_offload") and raw_train.get("dtype") != "float16":
            raw.setdefault("train", {}).setdefault("compile", "default")

    unknown = sorted(set(raw) - {f.name for f in fields(Config)})
    if unknown:
        raise ValueError(f"unknown top-level section(s): {unknown}")

    sections = {}
    for f in fields(Config):
        if f.name not in raw:
            continue
        if f.name == "curriculum":
            phases = raw["curriculum"]
            if not isinstance(phases, list):
                raise ValueError(
                    "[curriculum] must be an array of tables -- write `[[curriculum]]` (double "
                    "brackets), one block per phase."
                )
            sections[f.name] = Curriculum([_build(Phase, dict(p), "curriculum") for p in phases])
            continue
        data = dict(raw[f.name])
        if f.name == "dataset":
            # Both keys set is always a mistake: `resolutions` wins, so a leftover
            # `resolution = 1024` above `resolutions = [768, 1280]` would be silently ignored.
            # Checked here rather than in the dataclass because only the raw TOML distinguishes
            # "explicitly set" from "left at the default".
            if "resolution" in data and "resolutions" in data:
                raise ValueError(
                    "[dataset] sets both `resolution` and `resolutions`. Use `resolution` for a "
                    "single tier or `resolutions` for several, not both -- `resolution` would be "
                    "ignored."
                )
            # `caption` and `texture` are nested inside `[dataset]` in TOML but are their own
            # dataclasses. Without this they arrive as plain dicts, which fails nowhere at load
            # time and then raises deep inside the first texture batch.
            caption = data.pop("caption", {})
            texture = data.pop("texture", {})
            # `[[dataset.subsets]]` arrives as a list of dicts and needs the same treatment: built
            # per element so an unknown key is named against `dataset.subsets` rather than being
            # swallowed. Passed through the constructor, not assigned after, so `DatasetConfig`'s
            # path/subsets exclusivity check sees both at once.
            if "subsets" in data:
                data["subsets"] = [_build(SubsetConfig, dict(s), "dataset.subsets")
                                   for s in data["subsets"]]
            protected_file = caption.pop("protected_tags_file", None)
            if "protected_tags" in caption and isinstance(caption["protected_tags"], str):
                raise ValueError("[dataset.caption] protected_tags must be a list of tag strings, not a single string")
            cfg = _build(DatasetConfig, data, "dataset")
            cfg.caption = _build(CaptionConfig, caption, "dataset.caption")
            cfg.texture = _build(TextureConfig, texture, "dataset.texture")
            inline_tags = {str(t).strip().lower() for t in cfg.caption.protected_tags if str(t).strip()}
            if protected_file:
                cfg.caption.protected_tags = inline_tags | load_protected_tags(protected_file)
            else:
                cfg.caption.protected_tags = inline_tags
            sections[f.name] = cfg
        else:
            if f.name == "flow" and data.get("timestep_sample_method") == "moss":
                data = {"shift": 1.0, **data}
            if f.name == "flow" and data.get("flux_shift") and "shift" not in data:
                data = {**data, "shift": None}
            sections[f.name] = _build(_SECTIONS[f.name], data, f.name)

    cfg = Config(**sections)
    if cfg.flow.cabal_shift or cfg.flow.res_shift:
        from .timestep_distribution import effective_shift
        for resolution in cfg.dataset.tiers:
            effective_shift(cfg.flow, resolution / 16, resolution / 16)
    cfg.resolution_schedule.validate(cfg)
    if cfg.resolution_schedule.enabled and cfg.resolution_schedule.unit == 'steps':
        cfg.train.save_every_epochs = None
    elif cfg.resolution_schedule.enabled:
        cfg.train.max_steps = None
    validate_model_options(cfg)
    if not cfg.dataset.path and not cfg.dataset.subsets:
        raise ValueError("dataset.path (or a [[dataset.subsets]] list) is required")
    if not cfg.dataset.active_subsets():
        raise ValueError('Dataset weighting produces an empty dataset')

    # A per-tier `batch_size` map must name exactly the tiers that exist. Checked here because it
    # is the one rule that spans two sections, and because getting it wrong is expensive: the old
    # threshold semantics let `{512 = 32, 1024 = 12}` hand a 960x960 bucket 32 images and OOM
    # several minutes into a run. One second at load beats that.
    if isinstance(cfg.train.batch_size, dict):
        tiers = set(cfg.dataset.tiers)
        keys = set(cfg.train.batch_size)
        declared = "resolutions" if cfg.dataset.resolutions else "resolution"
        if unknown := sorted(keys - tiers):
            raise ValueError(
                f"train.batch_size has key(s) {unknown} that are not declared resolutions. "
                f"dataset.{declared} declares {sorted(tiers)}; the map is keyed by tier, matched "
                f"exactly -- it is not a threshold ladder. Use `batch_size = <int>` for one size "
                f"everywhere."
            )
        if missing := sorted(tiers - keys):
            raise ValueError(
                f"train.batch_size gives no size for tier(s) {missing}. dataset.{declared} "
                f"declares {sorted(tiers)}, so every one of them needs an entry (or use a plain "
                f"int for the same size everywhere)."
            )
    # Texture crops are chosen per step from image content, so no cache can hold them. Checked at
    # load rather than at the first texture batch -- which could be several hundred steps in, and
    # which the GUI's status bar would never reach, since it validates the config without running.
    if any(p.mode == "texture" for p in cfg.curriculum.phases) and cfg.dataset.source != "encode":
        raise ValueError(
            f"a curriculum phase uses mode = 'texture', which crops per step from the source "
            f"image, but dataset.source is {cfg.dataset.source!r}. Set "
            f'dataset.source = "encode" -- cached latents are a frozen centre crop and cannot '
            f"express a per-step crop."
        )

    if cfg.train.pack_resolutions and (cfg.curriculum.phases or cfg.flow.use_ot):
        raise ValueError("pack_resolutions currently requires no curriculum and flow.use_ot=false")
    if cfg.rti.enabled:
        if not cfg.train.pack_resolutions:
            raise ValueError("RTI requires train.pack_resolutions=true")
        if cfg.flow.dual_timestep:
            raise ValueError("RTI and flow.dual_timestep cannot be combined")
        if cfg.preserve.enabled:
            raise ValueError("RTI and concept preservation cannot be combined")
        if cfg.is_lora:
            raise ValueError("RTI currently supports full finetuning only; adapters cannot export its interface")
        if cfg.train.compile and not cfg.train.compile_dynamic:
            raise ValueError("RTI compilation requires train.compile_dynamic=true")
    if cfg.adapter.kind == "lycoris_lora" and cfg.preserve.enabled:
        raise ValueError("Concept preservation is not supported with lycoris_lora")
    if cfg.optimizer.gradient_release and cfg.train.gradient_accumulation_steps != 1:
        raise ValueError("optimizer.gradient_release requires train.gradient_accumulation_steps=1")
    if cfg.optimizer.fused_optimizer_groups > 0 and cfg.train.gradient_accumulation_steps != 1:
        raise ValueError("optimizer.fused_optimizer_groups requires train.gradient_accumulation_steps=1")
    if cfg.quant.mode == "frozen" and not cfg.is_lora:
        # A frozen-quantized base has no trainable weights at all, so this would run and produce
        # nothing. Caught here rather than after the model loads.
        raise ValueError(
            "quant.mode='frozen' quantizes the base and trains nothing; it requires an adapter. "
            "For a quantized full finetune use quant.mode='training'."
        )
    if cfg.quant.mode == "training" and cfg.is_lora:
        raise ValueError(
            "quant.mode='training' is for full finetuning; with an adapter use 'frozen'"
        )
    if cfg.train.caption_variations < 0:
        raise ValueError("caption_variations must be >= 0")
    if cfg.train.caption_variations and not cfg.train.cache_text_embeddings and not cfg.slider.enabled:
        # A slider never builds a variation cache, so the setting is simply unused there.
        raise ValueError("caption_variations requires cache_text_embeddings=true")
    if cfg.train.cache_text_embeddings:
        from ..data.text_cache import validate_static_captions
        validate_static_captions(cfg)
        if cfg.train.offload_text_encoder:
            raise ValueError("Cached text embeddings already remove the encoder; offload_text_encoder is redundant")
    return cfg
