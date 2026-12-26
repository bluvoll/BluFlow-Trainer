"""GUI editor definitions and layout for BluFlow-Trainer."""

from __future__ import annotations

from dataclasses import dataclass
from sys import float_info
from typing import Callable

from . import editors as F
from ..data.caption import MIX_DEFAULTS

RAW_GROUP_TITLES: set[str] = set()
TRANSFORMED_GROUP_TITLES: set[str] = set()


@dataclass(frozen=True)
class Spec:
    label: str
    tooltip: str
    make: Callable[[], F.Editor]
    # Rendered as a standalone checkbox with no separate label column.
    inline_label: bool = False


COMPONENT_TOOLTIPS = {
    "image_attn": "Image Q/K/V and attention output projections.",
    "text_attn": "Text Q/K/V and attention output projections in joint attention.",
    "mlp": "Both image and text feed-forward networks.",
    "adaln": "Timestep embeddings, modulation and output normalization.",
    "base": "Image/text input projections, text input norm and image output projection.",
    "rti": "Experimental region read/write interface for full finetuning.",
}


def _spec(label, tooltip, make, inline_label=False):
    return Spec(label, tooltip, make, inline_label)


SPEC: dict[str, Spec] = {
    "flow.hf_high_noise_snr_cut": _spec(
        "HF high-noise SNR cutoff",
        "HF-only attenuation below this SNR. 1/9 corresponds to noise timestep 0.75.",
        lambda: F.FloatEditor(1e-12, 1e6, step=0.01, decimals=12),
    ),
    "flow.hf_high_noise_min_weight": _spec(
        "HF minimum gate",
        "Floor for the HF high-noise gate. Set 1 to recover the previous ungated HF loss.",
        lambda: F.FloatEditor(0, 1, step=0.05, decimals=6),
    ),
    "flow.hf_high_noise_power": _spec(
        "HF gate power",
        "Exponent on the high-noise SNR ratio. Leaves the ordinary flow loss unchanged.",
        lambda: F.FloatEditor(1e-6, 100, step=0.1, decimals=6),
    ),
    "keymask.mode": _spec(
        "Keymask attention loss",
        "MOSS only. Put image.keymask.red hair.png beside image.jpg. Positive boosts the phrase "
        "inside its mask. Competitive also discourages it outside. Both use the final caption.",
        lambda: F.ChoiceEditor(["off", "positive", "competitive"]),
    ),
    "keymask.scale": _spec(
        "Peak weight",
        "Maximum multiplier for the auxiliary attention loss. Zero disables it.",
        lambda: F.FloatEditor(0, 100, step=0.001, decimals=8),
    ),
    "keymask.margin": _spec(
        "Attention margin",
        "Stop guiding a phrase when its regional score exceeds the reference by this many spatial standard deviations.",
        lambda: F.FloatEditor(0, 100, step=0.1, decimals=4),
    ),
    "keymask.blocks": _spec(
        "Joint blocks",
        "Zero-based MOSS block indices. Leave blank for the profiled blocks 21, 28 and 31.",
        lambda: F.IntListEditor("21, 28, 31 (default)"),
    ),
    "keymask.fade_end": _spec(
        "Fade end fraction",
        "Fraction of optimizer steps when guidance reaches zero. 0.6 ends guidance at 60% of training.",
        lambda: F.FloatEditor(0.0001, 1, step=0.05, decimals=4),
    ),
    "paired_texture.scale": _spec(
        "Paired texture loss scale",
        "Experimental latent patch-distribution loss. Zero disables all work; no decoder or extra model forward.",
        lambda: F.FloatEditor(0, 100, step=0.01, decimals=8),
    ),
    "paired_texture.levels": _spec(
        "Detail pyramid levels",
        "Gaussian reduction and Laplacian detail bands; omits the coarse residual.",
        lambda: F.IntEditor(1, 32),
    ),
    "paired_texture.patch": _spec(
        "Local patch size",
        "Odd patch width in latent pixels, independent of transformer token size.",
        lambda: F.IntEditor(1, 255, 2),
    ),
    "paired_texture.tokens": _spec(
        "Sampled patches per level",
        "Reproducible sampling without replacement; preserves signed patch values.",
        lambda: F.IntEditor(1, 1048576),
    ),
    "paired_texture.features": _spec(
        "Fourier frequencies",
        "Number of fixed random frequencies at three bandwidths.",
        lambda: F.IntEditor(1, 65536),
    ),
    "paired_texture.seed": _spec(
        "Texture projection seed",
        "Local RNG only; does not advance training noise RNG.",
        lambda: F.OptIntEditor("1729"),
    ),
    "paired_texture.snr_cut": _spec(
        "Texture SNR cutoff",
        "Attenuate texture loss at high noise independently of the HF gate.",
        lambda: F.FloatEditor(1e-12, 1e6, step=0.01, decimals=12),
    ),
    "paired_texture.min_gate": _spec(
        "Texture minimum gate",
        "Zero removes the texture term at pure noise. No batch normalization of the gate.",
        lambda: F.FloatEditor(0, 1, step=0.05, decimals=6),
    ),
    "adversarial.enabled": _spec(
        "Enable eye discriminator",
        "Experimental. Requires dedicated low-noise eye examples and LPIPS weight zero.",
        lambda: F.BoolEditor("Enable eye adversarial loss"),
        inline_label=True,
    ),
    "adversarial.weight": _spec(
        "Adversarial weight",
        "Zero trains a shadow discriminator but adds no adversarial gradient to the adapter.",
        lambda: F.FloatEditor(0, 100, step=0.0001, decimals=8),
    ),
    "adversarial.discriminator_lr": _spec(
        "Discriminator LR",
        "FP32 Adam learning rate for the small eye discriminator.",
        lambda: F.FloatEditor(0, 1, step=0.00001, decimals=8),
    ),
    "adversarial.warm_start": _spec(
        "Discriminator warm start",
        "Optional eye-discriminator safetensors checkpoint.",
        lambda: F.PathEditor("file", optional=False),
    ),
    "perceptual.enabled": _spec(
        "Enable decoded supervision",
        "Frozen VSF3 decoder path. LPIPS is loaded only when its weight is positive; eye adversarial training uses weight zero here.",
        lambda: F.BoolEditor("Enable decoded supervision"),
        inline_label=True,
    ),
    "perceptual.weight": _spec(
        "LPIPS weight", "Added to ordinary flow MSE.", lambda: F.FloatEditor(0, 100, step=0.01, decimals=6)
    ),
    "perceptual.max_t": _spec(
        "Maximum noise timestep",
        "Apply only to t at or below this threshold (0 is clean).",
        lambda: F.FloatEditor(0.001, 1, step=0.01, decimals=3),
    ),
    "perceptual.every": _spec(
        "Every N microbatches",
        "Frequency per GPU; independent of gradient accumulation.",
        lambda: F.IntEditor(1, 10000),
    ),
    "perceptual.cache_dir": _spec(
        "Decoded target cache",
        "Cache keyed by VAE checksum and latent contents.",
        lambda: F.PathEditor("folder", optional=False),
    ),
    "perceptual.eye_manifest": _spec(
        "Eye annotation manifest",
        "Optional approved eye manifest JSON. Empty uses whole-image LPIPS; unannotated samples receive flow loss only.",
        lambda: F.PathEditor("file", optional=False),
    ),
    "perceptual.dedicated_low_noise": _spec(
        "Dedicated low-noise example",
        "Experimental: add one approved eye example per GPU per update, t uniform in [0.05, max_t]. Weight=0 gives the matched flow-only control.",
        lambda: F.BoolEditor("Add low-noise example"),
        inline_label=True,
    ),
    "self_flow.enabled": _spec(
        "Enable Self-Flow",
        "Experimental full finetuning: configurable batch size, packed cached latents/text, dual timestep; student block 4, teacher block 8. Saves inference checkpoints and EMA resume state.",
        lambda: F.BoolEditor("Enable experimental Self-Flow"),
        inline_label=True,
    ),
    "self_flow.ema_dtype": _spec(
        "EMA storage precision",
        "BF16 saves memory; FP32 retains small EMA updates directly.",
        lambda: F.ChoiceEditor(["bfloat16", "float32"]),
    ),
    "self_flow.ema_device": _spec(
        "EMA storage device",
        "CPU streams the teacher and greatly reduces speed in our tests.",
        lambda: F.ChoiceEditor(["cuda", "cpu"]),
    ),
    "self_flow.adaln_fp32": _spec(
        "Keep AdaLN EMA in FP32",
        "Protects block modulation, timestep embeddings and shared modulation projection.",
        lambda: F.BoolEditor("FP32 AdaLN EMA"),
        inline_label=True,
    ),
    "self_flow.stochastic_rounding": _spec(
        "EMA stochastic rounding",
        "Preserves small BF16 EMA updates in expectation. Not optimizer Kahan. FP32 EMA ignores this.",
        lambda: F.BoolEditor("Stochastic rounding for BF16 EMA"),
        inline_label=True,
    ),
    "self_flow.decay": _spec(
        "EMA decay",
        "EMA = decay * teacher + (1-decay) * student after each optimizer update.",
        lambda: F.FloatEditor(0, 0.999999, step=0.001, decimals=6),
    ),
    "self_flow.weight": _spec(
        "Alignment loss weight",
        "Weight applied to cosine feature alignment loss.",
        lambda: F.FloatEditor(0, 100, step=0.01, decimals=4),
    ),
    "slider.enabled": _spec(
        "Train a concept slider",
        "Port of ai-toolkit Concept Slider. Trains the adapter so strength +1 moves toward the "
        "positive prompt and -1 toward the negative prompt; dataset images only supply noisy latents "
        "and their captions are ignored. Each step runs 3-4 reference forwards plus one forward and "
        "backward per slider end.",
        lambda: F.BoolEditor("Train a concept slider instead of a LoRA"),
        inline_label=True,
    ),
    "slider.target_class": _spec(
        "Target class",
        "The concept the slider acts on; the adapter is trained with this prompt. Empty means the "
        "unconditional prompt.",
        lambda: F.TextEditor("e.g. person"),
    ),
    "slider.positive_prompt": _spec(
        "Positive prompt (+1)",
        "Where strength +1 moves the target class.",
        lambda: F.TextEditor("e.g. person who is happy"),
    ),
    "slider.negative_prompt": _spec(
        "Negative prompt (-1)",
        "Where strength -1 moves the target class.",
        lambda: F.TextEditor("e.g. person who is sad"),
    ),
    "slider.anchor_class": _spec(
        "Anchor class",
        "Optional concept held at the base model while the slider moves. Empty disables the anchor "
        "and its two extra forwards per step.",
        lambda: F.TextEditor("optional"),
    ),
    "slider.guidance_strength": _spec(
        "Guidance strength",
        "How far each end is pushed: target = neutral +/- strength x (positive - negative), "
        "renormalised to the neutral prediction.",
        lambda: F.FloatEditor(-100, 100, step=0.5, decimals=3),
    ),
    "slider.anchor_strength": _spec(
        "Anchor strength",
        "Weight of the anchor term relative to the slider term.",
        lambda: F.FloatEditor(0, 100, step=0.1, decimals=3),
    ),
    "rti.enabled": _spec(
        "Enable RTI",
        "Experimental packed native-resolution region-token finetuning. Requires full finetuning, varlen packing, and dynamic compile.",
        lambda: F.BoolEditor("Enable experimental RTI"),
        inline_label=True,
    ),
    "rti.dense_prefix_blocks": _spec(
        "Dense prefix blocks",
        "Dense blocks before the region read boundary.",
        lambda: F.IntEditor(0, 256),
    ),
    "rti.dense_suffix_blocks": _spec(
        "Dense suffix blocks",
        "Dense blocks after the region write boundary. Must be at least one.",
        lambda: F.IntEditor(1, 256),
    ),
    "rti.size_buckets": _spec(
        "Region size buckets",
        "Fixed log2 size-embedding buckets stored in the checkpoint.",
        lambda: F.IntEditor(1, 128),
    ),
    "rti.start_keep": _spec(
        "Initial keep fraction",
        "Fraction of image tokens retained at the beginning of RTI compression.",
        lambda: F.FloatEditor(0.001, 1.0, step=0.01, decimals=4),
    ),
    "rti.target_keep": _spec(
        "Target keep fraction",
        "Fraction retained after annealing.",
        lambda: F.FloatEditor(0.001, 1.0, step=0.01, decimals=4),
    ),
    "rti.identity_steps": _spec(
        "Identity steps",
        "Optimizer steps with one region per token; trains WRITE and size embeddings before compression.",
        lambda: F.IntEditor(0, 10_000_000),
    ),
    "rti.warmup_steps": _spec(
        "RTI warmup steps",
        "Optimizer steps held at initial keep fraction before annealing.",
        lambda: F.IntEditor(0, 10_000_000),
    ),
    "rti.anneal_steps": _spec(
        "RTI anneal steps",
        "Cosine anneal duration from initial to target keep fraction.",
        lambda: F.IntEditor(0, 10_000_000),
    ),
    "rti.budget_steps": _spec(
        "Discrete keep grid",
        "Optional comma-separated keep fractions. Each scheduled value snaps to its nearest entry.",
        lambda: F.FloatListEditor("e.g. 1.0, 0.9, 0.75"),
    ),
    "train.text_cache_batch_size": _spec(
        "Text cache batch size",
        "Captions per encoder forward per GPU while building either text cache. Independent of training batch size. "
        "Increase for throughput when VRAM permits; reduce if caching runs out of memory.",
        lambda: F.IntEditor(1, 1024),
    ),
    "train.caption_variations": _spec(
        "Caption variations per image",
        "0 uses fixed-caption RAM caching. A positive count creates persistent augmented caption slots; exact duplicate embeddings share disk storage. Enable text caching.",
        lambda: F.IntEditor(0, 100000),
    ),
    "train.caption_cache_path": _spec(
        "Caption cache database",
        "SQLite path. Empty uses cached_text_embeddings/caption_variations.sqlite inside the first active dataset folder. One database covers all subsets and is reused across runs; stores embeddings on disk, not all in RAM.",
        lambda: F.PathEditor("file"),
    ),
    "train.cache_text_embeddings": _spec(
        "Cache text embeddings",
        "Unload Qwen3-VL before training. Set caption variations above zero to persist augmented captions and embeddings in SQLite; zero requires fixed captions.",
        lambda: F.BoolEditor("Cache text embeddings"),
        inline_label=True,
    ),
    "train.offload_text_encoder": _spec(
        "Offload text encoder",
        "Move the live encoder to GPU for caption encoding and back to CPU before transformer execution. Trades transfers for lower GPU residency.",
        lambda: F.BoolEditor("Offload text encoder"),
        inline_label=True,
    ),
    "train.compile_text_encoder": _spec(
        "Compile Loaded Text Encoder",
        "Compile Qwen3 decoder blocks with dynamic shapes. Independent of transformer compilation and SDNQ. First encoding includes compilation; disable text encoder quantization for BF16.",
        lambda: F.BoolEditor("Compile Loaded Text Encoder"),
        inline_label=True,
    ),
    "train.text_encoder_embedding_only": _spec(
        "Loaded Text Encoder: embedding-only output",
        "Skip unused logits and intermediate hidden states. Checks equivalence to the original output on the first batch; disabled for Cached Text Encoder.",
        lambda: F.BoolEditor("Loaded Text Encoder: embedding-only output"),
        inline_label=True,
    ),
    "resolution_schedule.enabled": _spec(
        "Staged resolutions",
        "MOSS full finetuning, PEFT LoRA/LoKr / LyCORIS LoCon/LoKr with cached latents only. Split updates/epochs by shares, or assign explicit fractional epochs per tier.",
        lambda: F.BoolEditor("Enable staged resolutions"),
        inline_label=True,
    ),
    "resolution_schedule.save_stage_end": _spec(
        "Save at stage boundaries",
        "Write step checkpoints after each completed stage; final stage uses the normal final save.",
        lambda: F.BoolEditor("Save stage checkpoints"),
        inline_label=True,
    ),
    "resolution_schedule.restart_lr_each_stage": _spec(
        "Restart LR schedule at each resolution",
        "Run the selected warmup and LR curve within each tier's update budget. Each tier keeps its LR percentage. Short tiers reserve up to two updates after warmup. Weights and optimizer state carry over.",
        lambda: F.BoolEditor("Restart LR schedule at each resolution"),
        inline_label=True,
    ),
    "resolution_schedule.unit": _spec(
        "Stage duration", "Shares split a global budget. Epochs per stage accepts explicit durations such as 0.5 or 2.5; total updates are calculated from the dataset and batching.",
        lambda: F.ChoiceEditor(["Steps", "Epochs", "Epochs per stage"], ["steps", "epochs", "stage_epochs"]),
    ),
    "resolution_schedule.stages": _spec(
        "Resolution stages",
        "Shares must total 100%. Explicit epochs must be positive and can be fractional. An epoch traverses the tier after repeats/weighting. Calculate exposure to see actual presentations including DDP padding. LR % scales the current scheduled LR for each stage (e.g. 150% = 1.5×, maximum 300%). Stage tiers must match Dataset resolutions and per-tier batch sizes.",
        lambda: F.ResolutionStagesEditor(),
    ),
    "train.pack_resolutions": _spec(
        "Pack native resolutions",
        "Mix differently sized images in one batch without image-token padding. Requires packed attention, integer batch size (or per-tier sizes with staged resolutions), no curriculum or OT. On Windows, MOSS packing requires flash_attn_2 and a compatible Flash Attention wheel.",
        lambda: F.BoolEditor("Pack native resolutions"),
        inline_label=True,
    ),
    "train.pack_mode": _spec(
        "Packing mode",
        "Legacy ('samples'): fixed number of images per microbatch (train.batch_size) with equal per-sample loss. "
        "MOSS token budget ('tokens'): packs variable counts up to pack_token_budget image+text tokens with MOSS paper Eq. (3) per-token loss normalization and size-paired DDP balancing.",
        lambda: F.ChoiceEditor(
            ["Fixed samples (legacy)", "MOSS token budget (paper)"],
            ["samples", "tokens"],
        ),
    ),
    "train.pack_token_budget": _spec(
        "Pack token budget",
        "Maximum estimated image+text tokens packed into one microbatch under MOSS token-budget packing. "
        "MOSS Stage 3 paper default is 8576 tokens (~two 1024px images or one 1280px + one 512px image). "
        "Oversized single images still run as singletons.",
        lambda: F.IntEditor(512, 65536, 128),
    ),
    "train.checkpoint_blocks": _spec(
        "Checkpoint blocks",
        "Zero-based block indices; blank checkpoints all blocks.",
        lambda: F.IntListEditor("e.g. 0, 2, 4"),
    ),
    "train.attention_backend": _spec(
        "Attention backend",
        "torch_varlen uses PyTorch's built-in packed attention and is disabled on Windows. MOSS can use flash_attn_2 for packed training, including compilation, with a compatible external Flash Attention wheel. Startup checks forward and backward GPU kernels. SDPA remains available without an extra wheel.",
        lambda: F.ChoiceEditor(
            ["sdpa", "torch_varlen", "flash_attn_2", "flash_attn_3"]
        ),
    ),
    "train.max_text_tokens": _spec(
        "Maximum text tokens",
        "Maximum encoded text sequence length. On MOSS-Image, the full chat-templated prompt "
        "(including user/assistant markers and the thinking suffix) is right-truncated at this "
        "limit without stripping a system prefix; on Mage-Flow, it bounds the caption after "
        "removing the Qwen3-VL system prefix. Increase if long captions exceed 512 tokens.",
        lambda: F.IntEditor(1, 4096),
    ),
    # ------------------------------------------------------------------ train
    "train.moss_qkv_format": _spec(
        "MOSS Q/K/V saving format",
        "Default: fused for MOSS full finetunes and plain LoRA/LoCon; other models and LoKr/DoRA retain their native layout. Fused supports fused-base loaders such as Forge. Plain LoRA/LoCon uses three times the joint QKV rank with equivalent scaling and larger files. Training and optimizer resume state stay native.",
        lambda: F.ChoiceEditor(
            ["Default (fused for MOSS LoRA/LoCon and finetunes)", "fused", "separated"],
            values=["auto", "fused", "separated"],
        ),
    ),
    "train.model_family": _spec(
        "Model family",
        "MOSS-Image and Anima: Tier 1 (primary support). Mage-Flow and FLUX.3: Tier 3 (may be removed).",
        lambda: F.ChoiceEditor(
            [
                "Auto-detect",
                "MOSS-Image (Tier 1)",
                "Anima (Tier 1)",
                "Mage-Flow (Tier 3)",
                "FLUX.3 (Tier 3)",
            ],
            ["auto", "moss_image", "anima", "mage_flow", "flux3"],
        ),
    ),
    "train.model_path": _spec(
        "Model directory",
        "Local Mage-Flow repository, Flux3 BF16 package, or MOSS-Image package with transformer/, text_encoder/, tokenizer/ and vae/.",
        lambda: F.PathEditor("folder", optional=False),
    ),
    "train.output_dir": _spec(
        "Output directory",
        "Checkpoints land in <output_dir>/<run_name>/<tag>/.",
        lambda: F.PathEditor("folder", optional=False),
    ),
    "train.transformer_path": _spec(
        "Transformer file (optional)",
        "Native Mage-Flow, BF16 Flux3, or unquantized MOSS .safetensors. Overrides transformer weights; leave blank to use the model directory.",
        lambda: F.PathEditor("file"),
    ),
    "train.text_encoder_path": _spec(
        "Text encoder file (optional)",
        "Qwen3-VL-4B BF16 .safetensors. Overrides the Diffusers text encoder. Uses the bundled tokenizer by default.",
        lambda: F.PathEditor("file"),
    ),
    "train.vae_path": _spec(
        "VAE file (optional)",
        "Mage-Flow VAE .safetensors. Used by training and latent caching. Overrides the Diffusers VAE.",
        lambda: F.PathEditor("file"),
    ),
    "train.flux2_vae": _spec(
        "Use FLUX.2 VAE (experimental)",
        "Packs FLUX.2 32-channel /8 latents into Mage-Flow's 128-channel /16 layout and applies vae_bn normalization. Supports finetuning and adapters on a base adapted to the selected VAE, including VSF3. Use latent caches made with that same VAE.",
        lambda: F.BoolEditor("Use experimental FLUX.2 VAE"),
        inline_label=True,
    ),
    "train.tokenizer_path": _spec(
        "Tokenizer directory (optional)",
        "Override tokenizer assets. Blank uses the bundled Qwen3-VL / Qwen3 tokenizer for a separate encoder file, or the Diffusers text_encoder directory.",
        lambda: F.PathEditor("folder"),
    ),
    "train.tokenizer_2_path": _spec(
        "T5XXL tokenizer directory (Anima)",
        "Optional override for Anima's secondary T5XXL tokenizer (used by Anima's LLM adapter). Blank falls back to <model_path>/tokenizer_2 or the bundled offline Anima assets.",
        lambda: F.PathEditor("folder"),
    ),
    "train.grad_align": _spec(
        "Gradient alignment",
        "Optimizer-agnostic cross-batch gradient alignment. T³ (First-Order Training-Time Testing) takes a normalized trial step on half A and evaluates half Q. Nexus runs K inner normalized-SGD micro-steps to seek common minima. Off is standard training.",
        lambda: F.ChoiceEditor(
            ["Off", "T³ (Training-Time Testing)", "Nexus (Common Minima)"],
            ["none", "t3", "nexus"],
        ),
    ),
    "train.grad_align_eta": _spec(
        "Alignment step radius (η / γ)",
        "Normalized trial shift L2 radius η for T³ (default 0.3) or inner normalized-SGD step size γ for Nexus.",
        lambda: F.FloatEditor(1e-6, 100.0, 0.05, 4),
    ),
    "train.grad_align_steps": _spec(
        "Nexus inner steps (K)",
        "Number of inner normalized-SGD micro-steps per outer update for Nexus (requires K >= 2).",
        lambda: F.IntEditor(2, 32),
    ),
    "train.grad_align_targets": _spec(
        "Alignment target parameters",
        "Subset of trainable parameters shifted during T³ trial / Nexus inner steps (non-selected trainable parameters still receive averaged gradients).",
        lambda: F.ChoiceEditor(
            ["All trainable", "LoRA adapters", "MLP / FFN", "Attention"],
            ["all", "lora", "mlp", "attn"],
        ),
    ),
    "train.run_name": _spec(
        "Run name",
        "Names the output subdirectory and the checkpoint files.",
        lambda: F.TextEditor("mageflow"),
    ),
    "train.epochs": _spec(
        "Epochs",
        "Passes over the entry list. Under multi-resolution one epoch already covers "
        "every image at every tier, so N tiers make an epoch N times longer.",
        lambda: F.IntEditor(1, 10_000),
    ),
    "train.max_steps": _spec(
        "Max steps",
        "Hard stop on optimizer steps; overrides `epochs` when it is reached first. "
        "Empty = run all epochs.",
        lambda: F.OptIntEditor("all epochs"),
    ),
    "train.batch_size": _spec(
        "Batch size",
        "One number, or one entry per resolution tier: `768=16, 1024=12, 1280=8`.\n\nKeys are "
        "matched EXACTLY against the tiers in Resolution -- this is not a threshold ladder, and a "
        "key that is not a declared tier is a config error.\n\nKeyed on the tier because the tier "
        "predicts cost and the bucket's longest side does not: bucketing targets a constant area, "
        "so tier^2/256 is an exact upper bound on tokens (measured 2304/4096/6400 at "
        "768/1024/1280), while longest sides overlap across tiers (704-1280 at tier 768 against "
        "768-1792 at tier 1024).",
        lambda: F.BucketMapEditor(),
    ),
    "train.gradient_accumulation_steps": _spec(
        "Gradient accumulation",
        "Accumulate this many microbatches per optimizer update. Increases effective batch size without retaining every microbatch graph.",
        lambda: F.IntEditor(1, 256),
    ),
    "train.nonfinite_patience": _spec(
        "Invalid-update limit",
        "Skip invalid ordinary optimizer updates on all ranks; stop after this many consecutive failures. Gradient release stops immediately.",
        lambda: F.IntEditor(1, 100),
    ),
    "train.activation_offload": _spec(
        "Offload checkpoint inputs",
        "Bounded CPU activation storage. Requires gradient checkpointing and torch.compile disabled.",
        lambda: F.BoolEditor("Offload checkpoint inputs"),
        inline_label=True,
    ),
    "train.activation_offload_budget_mb": _spec(
        "Activation CPU budget (MiB/rank)",
        "Maximum live offloaded checkpoint inputs per GPU process. Two GPUs can use twice this RAM. Excess inputs stay on GPU.",
        lambda: F.IntEditor(1, 262144),
    ),
    "train.activation_offload_pin_memory": _spec(
        "Pin activation memory",
        "Optional pinned RAM for transfers. Disabled by default to reduce pressure on host memory.",
        lambda: F.BoolEditor("Pin activation memory"),
        inline_label=True,
    ),
    "train.activation_offload_prefetch": _spec(
        "Prefetch checkpoint inputs",
        "One-block transfer lookahead; requires pinned activation memory. Uses extra transient GPU memory.",
        lambda: F.BoolEditor("Prefetch checkpoint inputs"),
        inline_label=True,
    ),
    "dataset.cache_validation": _spec(
        "Latent cache validation",
        "warn: permit unverified legacy caches but reject known VAE mismatches. strict: require verified provenance and local VAE. off: bypass validation.",
        lambda: F.ChoiceEditor(["warn", "strict", "off"]),
    ),
    "train.gradient_checkpointing": _spec(
        "Gradient checkpointing",
        "Recompute transformer activations during backward to reduce activation memory.",
        lambda: F.BoolEditor("Gradient checkpointing"),
        inline_label=True,
    ),
    "train.dtype": _spec(
        "Precision",
        "bfloat16 on Ada/Ampere. float32 is for debugging only.",
        lambda: F.ChoiceEditor(["bfloat16", "float16", "float32"]),
    ),
    "train.save_dtype": _spec(
        "Export precision",
        "Dtype written to exported .safetensors checkpoints / LoRAs (converted on CPU at save time). "
        "Leave on auto to match train.dtype, or set bfloat16 on FP16/Turing runs to emit standard BF16 LoRAs.",
        lambda: F.ChoiceEditor(
            ["auto (match train.dtype)", "bfloat16", "float16", "float32"],
            [None, "bfloat16", "float16", "float32"],
        ),
    ),
    "train.compressed_adaln_dtype": _spec(
        "Compressed AdaLN precision",
        "Only compressed Mage-Flow: precision of the shared projection and per-block heads. "
        "FP32 is the default; BF16 reduces their weight and gradient memory. Ordinary models are unaffected.",
        lambda: F.ChoiceEditor(["float32", "bfloat16"]),
    ),
    "train.seed": _spec(
        "Seed",
        "Seeds sampling, caption RNG and the batch order. Use -1 to pick a random seed on each "
        "training start (logged at startup and recorded in checkpoint metadata; exact resume "
        "restores the checkpoint's seed). Each sample folds the seed with its index and epoch, so "
        "DDP ranks draw different captions rather than identical ones.",
        lambda: F.IntEditor(-1, 2**31 - 1),
    ),
    "train.num_workers": _spec(
        "Dataloader workers",
        "Re-forked every epoch on purpose: the sampler's epoch is read at __iter__ time, so a "
        "persistent worker would keep serving batches built from a stale epoch.",
        lambda: F.IntEditor(0, 32),
    ),
    "train.vae_encode_chunk": _spec(
        "VAE encode chunk",
        "Images per frozen Mage-VAE forward when encoding live. Smaller chunks reduce transient memory.",
        lambda: F.IntEditor(1, 32),
    ),
    "train.save_every_steps": _spec(
        "Save every N steps",
        "Empty = never; use epochs instead.",
        lambda: F.OptIntEditor("off"),
    ),
    "train.save_every_epochs": _spec(
        "Save every N epochs",
        "Empty = only the final save.",
        lambda: F.OptIntEditor("off"),
    ),
    "train.save_native": _spec(
        "Native single-file save",
        "Write the ComfyUI-loadable layout as well as the diffusers directory. Verified "
        "bit-identical round trip on 685 tensors.",
        lambda: F.BoolEditor("Also write ComfyUI single-file layout"),
        inline_label=True,
    ),
    "train.keep_last_n": _spec(
        "Keep last N checkpoints",
        "Prunes older periodic checkpoints as new ones land. Only ever considers directories this "
        "trainer wrote with an epochNNN/stepNNNNNN tag AND a state.json -- `final` and anything "
        "else in the output directory are never touched.\n\nWorth setting for long full finetunes, "
        "where optimizer state costs ~3.5GB per checkpoint.",
        lambda: F.OptIntEditor("keep all"),
    ),
    "train.resume_from": _spec(
        "Resume from",
        "Exact resume: checkpoint state directory or export with adjacent saved state. "
        "Weights only: adapter .safetensors; match its rank, alpha, algorithm and targets, "
        "and choose a new run name. The base model must be the same as the original run.",
        lambda: F.OptTextEditor("no resume"),
    ),
    "train.resume_mode": _spec(
        "Resume mode",
        "Exact restores saved training state. Weights only loads an existing adapter directly "
        "without merging into the base; optimizer, schedule, RNG, epoch and step counters start "
        "fresh. Epochs/steps describe the new phase. No optimizer-state files needed.",
        lambda: F.ChoiceEditor(
            ["Exact (saved state)", "Weights only (new phase)"], ["exact", "weights"]
        ),
    ),
    "train.save_optimizer_state": _spec(
        "Save optimizer state",
        "Save Accelerate model, optimizer, scheduler and RNG state for resume; consumes additional disk space.",
        lambda: F.BoolEditor("Save optimizer state (for exact resume)"),
        inline_label=True,
    ),
    "train.allow_multi_gpu_texture": _spec(
        "Allow texture mode on multiple GPUs",
        "OFF by default, and the trainer REFUSES the combination rather than warning about it.\n\n"
        "Two multi-GPU texture runs degraded anatomy progressively against a single-GPU run at "
        "MATCHED optimizer steps -- so it is not the halved step count, and more epochs do not fix "
        "it. The cause is not identified: ranks seeding identically was found and fixed, but was "
        "never shown to be the mechanism.\n\n"
        "This is not an 'I know better' switch. It exists so re-testing that fix is deliberate. If "
        "a run under it comes out clean against a single-GPU control at matched steps, the gate "
        "should be removed -- not the override left on.",
        lambda: F.BoolEditor("Allow texture curricula on >1 GPU (not recommended)"),
        inline_label=True,
    ),
    "train.skip_final_save": _spec(
        "Skip final save",
        "Benchmarking only.",
        lambda: F.BoolEditor("Skip final save (benchmarking)"),
        inline_label=True,
    ),
    "train.log_every": _spec(
        "Log every N steps",
        "Also the sampling rate of the live graphs.",
        lambda: F.IntEditor(1, 1000),
    ),
    "train.progress": _spec(
        "Progress display",
        "Under the GUI stdout is a pipe, so `auto` resolves to the plain per-step line -- which is "
        "the one the graphs parse. Leave it on auto unless you are debugging.",
        lambda: F.ChoiceEditor(["auto", "plain", "bar", "off"]),
    ),
    "train.compile": _spec(
        "torch.compile",
        "Compile the shared block callable. Supports default or max-autotune-no-cudagraphs with SDPA, torch_varlen, or flash_attn_2 for MOSS. First steps include compilation.",
        lambda: F.ChoiceEditor(
            ["off", "default", "max-autotune-no-cudagraphs"],
            [None, "default", "max-autotune-no-cudagraphs"],
        ),
    ),
    "train.compile_dynamic": _spec(
        "Dynamic shapes",
        "Effectively mandatory with bucketing. Without it every bucket compiles its own graph and "
        "dynamo's recompile limit is exhausted within a few buckets, after which it SILENTLY falls "
        "back to eager for the rest of the run.",
        lambda: F.BoolEditor("Dynamic shapes (keep on)"),
        inline_label=True,
    ),
    "train.compile_regional": _spec(
        "Regional compilation",
        "Compile the repeated block once instead of the whole 28-block trunk. Without it, "
        "full-model compile ran 25+ minutes here without completing a single step.",
        lambda: F.BoolEditor("Compile the repeated block, not the whole trunk"),
        inline_label=True,
    ),
    "train.moss_checkpoint_inside_compile": _spec(
        "Checkpoint inside compile",
        "MOSS only. Experimental alternative to the default checkpoint around each compiled block. "
        "Can change speed and numerical results, but used about 1.35 GB more peak VRAM in our "
        "1024px batch-7 test. Requires compilation and gradient checkpointing to take effect. "
        "The corrected RMSNorm is used by both boundaries.",
        lambda: F.BoolEditor("Use experimental inside-compile checkpointing"),
        inline_label=True,
    ),
    # ------------------------------------------------------------------ dataset
    "dataset.path": _spec(
        "Dataset directory",
        "Images with .txt tags or _nl.txt / .nl.txt prose, or cached "
        "latents named <stem>_WWWWxHHHH_trainer.safetensors.\n\nDisabled once Dataset subsets below has "
        "any rows -- the two forms are mutually exclusive and the subset list wins.",
        lambda: F.PathEditor("folder"),
    ),
    "dataset.subsets": _spec(
        "Dataset subsets",
        "Train from several folders, each with its own repeat count and texture eligibility. "
        "Leave empty for the ordinary single-directory config above.\n\nThe Texture crops column "
        "is the reason this exists: unchecked keeps a folder in full resolution for the whole run "
        "with its captions intact. That is what a regularization set needs -- texture crops "
        "replace the caption with texture.trigger, so an uncaptioned flat colour would train the "
        "unconditional branch, and CFG subtracts the unconditional.",
        F.SubsetEditor,
    ),
    "dataset.source": _spec(
        "Source",
        "auto = use cached latents when present, else encode images. latents = cache only, which "
        "is what lets you delete the images (884MB -> 67MB on a uniform set). Run the audit first: it "
        "refuses to call deletion safe while any image is uncached or any latent has lost its "
        "caption.\n\nencode = run the VAE every step instead of reading a cache. REQUIRED for "
        "texture crops, which are chosen per sample per step and so cannot be cached. Measured "
        "cost against cached latents: +0.3-0.4GB and +16% step time, with no reduction in the "
        "batch size that fits.",
        lambda: F.ChoiceEditor(["auto", "images", "latents", "encode"]),
    ),
    "dataset.allow_missing_captions": _spec(
        "Allow missing captions",
        "Cache and train images that have no .txt caption; they train with an empty caption (the "
        "unconditional prompt). Off: latent caching stops and lists them, since a missing caption "
        "is usually a mistake.\n\nAlways on for Concept Slider training, which ignores dataset "
        "captions.",
        lambda: F.BoolEditor("Train images without a .txt caption"),
        inline_label=True,
    ),
    "dataset.resolution": _spec(
        "Resolution (single tier)",
        "An AREA budget, not a side length: 1024 means ~1024x1024 worth of pixels, so 1920x1080 "
        "becomes 1344x768.\n\nIgnored when a multi-resolution ladder is set below.",
        lambda: F.IntEditor(128, 8192, 64),
    ),
    "dataset.resolutions": _spec(
        "Multi-resolution ladder",
        "Every image trains at every tier -- the cross product, not a curriculum. N tiers = N x "
        "the epoch and N x the cache.\n\nChoose against your dataset's own size distribution: a "
        "tier above an image's native area yields the same bucket and only buys a repeat. Run the "
        "Audit button first; it prints the percentile table and proposes a ladder.\n\nEmpty = "
        "single tier.",
        lambda: F.IntListEditor(),
    ),
    "dataset.tier_collapse": _spec(
        "Tier collapse handling",
        "What to do when a higher tier picks the same bucket as a lower tier for an image, "
        "which happens above that image's native area.\n\ndedup (default): keep only the first "
        "tier where the bucket appears — in simultaneous multi-resolution each collapsed image "
        "trains once, and in staged resolution schedules upper stages train only on images whose "
        "bucket genuinely grew.\nrepeat: keep smaller images in every tier/stage at their native "
        "bucket (in simultaneous multi-res this multiplies their repeat count; in staged schedules "
        "it keeps them in upper stages at lower resolution).",
        lambda: F.ChoiceEditor(["dedup", "repeat"]),
    ),
    "dataset.min_source_area": _spec(
        "Min source area",
        "Drop sources below this fraction of the smallest tier's area budget. 0 = keep everything. "
        "Mage-Flow has no size micro-conditioning, so it cannot tell 'this source was small' from "
        "'this concept has little detail' -- a floor is the only lever.",
        lambda: F.FloatEditor(0.0, 1.0, 0.05, 2),
    ),
    "dataset.min_bucket_reso": _spec(
        "Min bucket resolution",
        "INERT while `no upscale` is on -- the no-upscale branch never reads it (verified: 256, "
        "128 and 64 give byte-identical buckets). Every image's floor is its own native area.",
        lambda: F.IntEditor(64, 1024, 64),
    ),
    "dataset.max_bucket_reso": _spec(
        "Max bucket resolution (per side)",
        "Maximum image side in pixels. Resolution controls area separately; memory use grows with image size.",
        lambda: F.IntEditor(256, 2**31 - 1, 64),
    ),
    "dataset.bucket_reso_steps": _spec(
        "Bucket step",
        "Bucket sides are multiples of this (minimum 16; FLUX.2 / MOSS require multiples of 16 for 2x2 latent packing). 64 matches sd-scripts.",
        lambda: F.IntEditor(16, 256, 16),
    ),
    "dataset.bucket_no_upscale": _spec(
        "Never upscale",
        "Cap each image's bucket by its own source area. The per-side limit still shrinks an "
        "ultrawide source uniformly -- only ever down, so the no-upscale promise holds exactly.",
        lambda: F.BoolEditor("Never upscale a source to reach the target"),
        inline_label=True,
    ),
    "dataset.multires_training": _spec(
        "Area tie-break",
        "sd-scripts fork behaviour: break bucket ties by area rather than by aspect error. On a "
        "1920x1080 source this picks an exact 1024x576 instead of 1344x768.\n\nUnrelated to the "
        "multi-resolution ladder above, despite the name -- it is sd-scripts' spelling.",
        lambda: F.BoolEditor("Break bucket ties by area"),
        inline_label=True,
    ),
    "dataset.num_repeats": _spec(
        "Repeats",
        "Source-image multiplier, including fractions such as 1.56. Fractional extras rotate reproducibly each epoch, before resolution tiers are expanded.",
        lambda: F.FloatEditor(0, 1_000_000, decimals=6),
    ),
    "dataset.target_images": _spec(
        "Image weighting", "Switch between fractional repeats and an exact source-image count per epoch and resolution. Zero disables a source.",
        lambda: F.ImageTargetEditor(),
    ),
    "dataset.mask_path": _spec(
        "Mask folder",
        "Grayscale loss masks for the Dataset directory, one per image, matched by filename stem "
        "(img_001.png -> img_001.png here). White = learn this region, black = do not, grey = in "
        "between. 16-bit PNGs and RGBA white-on-transparent PNGs are supported. The whole image "
        "still conditions the model; only the training target is weighted, so a character can be "
        "learned without its backgrounds.\n\nEvery image needs a mask once this is set. With "
        "Dataset subsets, set the Masks column per folder instead. Empty = unmasked.",
        lambda: F.PathEditor("folder"),
    ),
    "dataset.use_masks": _spec(
        "Use masks",
        "Off trains unmasked without clearing the mask folders, for an A/B against the same config.",
        lambda: F.BoolEditor("Apply the painted loss masks"),
        inline_label=True,
    ),
    "dataset.mask_outside_weight": _spec(
        "Outside weight",
        "Loss weight where a mask is black. 0 ignores those pixels entirely; 0.1-0.3 keeps a "
        "little supervision on the background; 1 is the same as no mask.",
        lambda: F.FloatEditor(0.0, 1.0, 0.05, 2),
    ),
    "dataset.mask_dilate_px": _spec(
        "Grow (px)",
        "Grow every mask by this many pixels at bucket resolution before it is reduced to the "
        "16x latent grid; negative shrinks. A mask painted tight to a silhouette leaves its edge "
        "half-supervised -- a few pixels of slack hands it back.",
        lambda: F.IntEditor(-256, 256),
    ),
    "dataset.mask_feather_px": _spec(
        "Feather (px)",
        "Gaussian-soften every mask edge, in bucket pixels, after growing. A hard edge between "
        "learned and ignored regions can train as a seam; about half the grow value is a sane start.",
        lambda: F.FloatEditor(0.0, 128.0, 0.5, 1),
    ),
    # ------------------------------------------------------------------ texture crops
    "curriculum": _spec(
        "Training curriculum",
        "A step function over training progress: from `Start %` onward, draw timesteps from "
        "[t min, t max] in this mode. The last phase whose start is at or below the current "
        "progress wins, so phases run until the next one begins.\n\n"
        "This is the ONLY way to reach texture mode -- `texture` is a phase mode, not a dataset "
        "switch. With no phases the run is plain full-resolution training, which is the default.\n"
        "\nTexture phases require Dataset source = encode: a crop is chosen per sample per step, "
        "so there is no fixed latent to have cached.",
        lambda: F.CurriculumEditor(),
    ),
    # ------------------------------------------------------------------ captions
    "dataset.texture.oversize": _spec(
        "Oversize handling",
        "What to do when a source is smaller than the chosen canvas.\n\ncover: scale up to cover, "
        "then crop -- invents no pixels.\npad: reproduce TrainTrain exactly, including its black "
        "bands (PIL fills out-of-bounds crops with zeros). Measured on one texture set this fires for "
        "36-43% of images at the square canvases and 83% at 1536x640. Use it only to reproduce an "
        "existing checkpoint.\nskip: exclude the image for that batch.",
        lambda: F.ChoiceEditor(["cover", "pad", "skip"]),
    ),
    "dataset.texture.canvases": _spec(
        "Texture canvases",
        "Crop sizes, WxH, drawn one per batch so the batch can be stacked. Duplicates are kept "
        "and are meaningful -- the reference lists 1024x1024 twice to give it a 1/3 chance.\n\n"
        "Crop freedom depends entirely on source resolution: median slack for a 1024x1024 canvas "
        "is 1001px on a mixed set (4.4MP sources) but 176px on a texture set (1.2MP). The startup report says "
        "which canvases your dataset can actually fill.",
        lambda: F.CanvasListEditor(),
    ),
    "dataset.texture.energy_power": _spec(
        "Crop energy power",
        "Crop positions are sampled with probability proportional to Laplacian detail raised to "
        "this power. 0 makes position uniform, which is the honest control for whether energy "
        "selection is doing anything. Measured on a synthetic image with detail only past x=1100: "
        "mean crop x is 510 at power 0, 720 at power 1, 846 at power 3.",
        lambda: F.FloatEditor(0.0, 8.0, step=0.5),
    ),
    "dataset.texture.energy_downscale": _spec(
        "Energy map downscale",
        "The energy map is built at 1/N scale to keep crop scoring cheap. The Laplacian itself is "
        "taken at FULL resolution and only then averaged down -- downscaling first would low-pass "
        "away the fine texture this is meant to find.",
        lambda: F.IntEditor(1, 32),
    ),
    "dataset.texture.feather_latent_px": _spec(
        "Mask feather (latent px)",
        "Cosine taper on the supervised sub-region's edges, in latent pixels (1 latent px = 8 "
        "image px).",
        lambda: F.IntEditor(0, 32),
    ),
    "dataset.texture.mask_ratio": _spec(
        "Mask size range",
        "The supervised sub-region as a fraction of the canvas, drawn per sample. The unmasked "
        "remainder is real texture that still conditions the forward pass but carries no target, "
        "so it adds context without adding gradient variance. Varying position stops the model "
        "tying learned content to a fixed spot on the canvas.",
        lambda: F.NumListEditor("0.5, 1.0", cast=float, as_tuple=True),
    ),
    "dataset.texture.fit_aware": _spec(
        "Fit-aware canvas choice",
        "Draw each batch's canvas from those its images can actually hold, instead of drawing "
        "blind and forcing the fit. Measured on one texture set: padding falls from 56% of draws to 1%, "
        "and mean black area from 10.7% to 0.1%, with NO upscaling -- 99% of that dataset fits "
        "some canvas.\n\nThe trade is that the canvas mix follows your dataset's shapes rather "
        "than the flat preset weighting, so extreme aspects get rarer. Those were the ones "
        "producing 15-25% black area.\n\nPer BATCH, not per sample, since a batch must stack -- so "
        "a larger batch has fewer canvases available and this degrades toward the blind draw.",
        lambda: F.BoolEditor("Pick a canvas the batch can hold"),
        inline_label=True,
    ),
    "dataset.texture.cover_max_scale": _spec(
        "Gentle upscale ceiling",
        "A small upscale beats an invented pixel; a large one does not -- unrestricted cover lost "
        "its A/B by softening faces at a mean 1.25x. This caps it. At 1.15x about a quarter of "
        "oversize draws resolve here and the rest fall through to padding. 1.0 disables the rung.",
        lambda: F.FloatEditor(1.0, 4.0, step=0.05),
    ),
    "dataset.texture.pad_mode": _spec(
        "Padding fill",
        "What the remainder is padded with.\n\nreflect: mirror the image's own content into the "
        "overflow -- implausible as composition, but every pixel is real texture.\nblack: PIL's "
        "zero fill, the reference's behaviour. A padded run learned this well enough to emit a "
        "black bar in roughly 1 of 50 generations, which is why it is no longer the default.",
        lambda: F.ChoiceEditor(["reflect", "black"]),
    ),
    "dataset.texture.mask_padding": _spec(
        "Exclude padding from the loss",
        "Invented pixels stay in the forward pass as context but carry no target, so no gradient "
        "ever tells the model to produce them. This is the direct fix for the black-bar artifact "
        "and it composes with every other rung -- worth leaving on even at reflect padding, since "
        "mirrored content is plausible but still not what was in the image.",
        lambda: F.BoolEditor("Invented pixels carry no gradient"),
        inline_label=True,
    ),
    "dataset.texture.trigger": _spec(
        "Texture trigger word",
        "Texture crops are captioned with this ALONE, never the image's tags. Not a convenience: "
        "Mage-Flow has no size micro-conditioning, so it cannot tell a zoomed crop from a large "
        "subject. Captioning a 1024px crop of a 4000px image with whole-image tags teaches that "
        "confusion into every one of those tags. Empty = unconditional.",
        lambda: F.TextEditor(),
    ),
    "dataset.caption.caption_mode": _spec(
        "Caption mode",
        "NL and Mixed look for _nl.txt first, then .nl.txt, and fall back to .txt tags. "
        "NL alone needs no tag file. Mixed needs .txt if the tags-only weight is positive. "
        "The two JSON mixes use .txt tags and "
        "_moss.json prose. Choose the bounding-box mix to include crop-adjusted layouts. "
        "Long layouts fall back to medium layouts when needed. If no layout fits, the JSON "
        "mixes use medium prose. Images without JSON use their tags.",
        lambda: F.ChoiceEditor(
            ["tags", "nl", "Mixed (tags + NL)", "Tags + JSON captions", "Tags + JSON captions + bounding boxes"],
            ["tags", "nl", "mixed", "mixed_json", "mixed_json_layout"]),
    ),
    "dataset.caption.mixed_weights": _spec(
        "Mixed weights",
        "Relative chance of drawing each caption format. For a single format, give it 100 and set the others to 0.",
        lambda: F.WeightsEditor({mode: list(weights) for mode, weights in MIX_DEFAULTS.items()},
                                labels={"layout": "Boxes + medium", "layout_long": "Boxes + long"}),
    ),
    "dataset.caption.shuffle_tags": _spec(
        "Shuffle tags",
        "Breaks positional memorisation of tag order.",
        lambda: F.BoolEditor("Shuffle tags"),
        inline_label=True,
    ),
    "dataset.caption.tag_delimiter": _spec(
        "Tag delimiter",
        "How tags are split and rejoined. Whitespace is significant -- the default is a comma "
        "AND a space, and trimming it to a bare comma rewrites every caption.",
        lambda: F.TextEditor(", ", strip=False),
    ),
    "dataset.caption.shuffle_keep_first_n": _spec(
        "Pin first N tags",
        "Hold the first N tags in place while shuffling the rest -- the usual way to keep a "
        "trigger word first. Verified 3000/3000.",
        lambda: F.IntEditor(0, 20),
    ),
    "dataset.caption.tag_dropout_percent": _spec(
        "Tag dropout",
        "Fraction of tags dropped per sample. The floor below is respected exactly, even at 100%.",
        lambda: F.FloatEditor(0.0, 1.0, 0.05, 2),
    ),
    "dataset.caption.min_tags_kept": _spec(
        "Min tags kept",
        "Dropout never takes a caption below this many tags.",
        lambda: F.IntEditor(0, 50),
    ),
    "dataset.caption.protected_tags": _spec(
        "Protected tags",
        "Never dropped, never shuffled out of position. Comma separated. Verified 3000/3000.",
        lambda: F.StrListEditor("trigger, character name, ...", as_set=True, height=60),
    ),
    "dataset.caption.caption_dropout_percent": _spec(
        "Caption dropout",
        "Fraction of samples trained with an empty caption -- classifier-free guidance "
        "conditioning.",
        lambda: F.FloatEditor(0.0, 1.0, 0.05, 2),
    ),
    "dataset.caption.nl_shuffle_sentences": _spec(
        "Shuffle prose sentences",
        "Shuffle sentences in _nl.txt, .nl.txt and short, medium and long JSON prose, including prose "
        "paired with tags. Structured layouts keep their original wording and box order.",
        lambda: F.BoolEditor("Shuffle prose sentences"),
        inline_label=True,
    ),
    "dataset.caption.nl_keep_first_sentence": _spec(
        "Pin first prose sentence",
        "Hold sentence one in place while shuffling the rest.",
        lambda: F.BoolEditor("Pin the first prose sentence"),
        inline_label=True,
    ),
    # ------------------------------------------------------------------ flow
    "flow.dual_timestep": _spec(
        "Dual-timestep noising (experimental)",
        "Self-Flow noising only: assign a second sampled timestep to a subset of image tokens. "
        "No EMA teacher or alignment loss. Potential convergence gains require validation.",
        lambda: F.BoolEditor("Enable dual-timestep noising"),
        inline_label=True,
    ),
    "flow.dual_timestep_mask_ratio": _spec(
        "Second-timestep token fraction",
        "Probability of assigning each image token the second timestep; range (0, 0.5]. "
        "Only used when dual-timestep noising is enabled. Default 0.25.",
        lambda: F.FloatEditor(0.001, 0.5, 0.05, 3),
    ),
    "flow.timestep_sample_method": _spec(
        "Timestep sampling",
        "logit_normal samples a sigmoid of normal noise; uniform is flat. "
        "moss uses Kohaku's static MOSS recipe: a truncated/rescaled logit-normal distribution "
        "on a discrete grid including pure noise. It locks shared sigmoid scale and shift at 1 "
        "and disables resolution-aware shift. These change sampling frequency, not loss weights.",
        lambda: F.ChoiceEditor(["logit_normal", "uniform", "moss"]),
    ),
    "flow.moss_mu": _spec(
        "MOSS normal mean",
        "Mean before the inverted sigmoid; default -1.09. More negative biases toward noise.",
        lambda: F.FloatEditor(-20, 20, 0.01, 3),
    ),
    "flow.moss_std": _spec(
        "MOSS normal std",
        "Distribution width for MOSS sampling, independent of sigmoid_scale. Default 0.95.",
        lambda: F.FloatEditor(0.001, 20, 0.01, 3),
    ),
    "flow.moss_cutoff": _spec(
        "MOSS cutoff",
        "Condition the base distribution below this cutoff, then rescale onto the full grid "
        "up to t=1. This is NOT the maximum sampled timestep. 1 disables truncation; default 0.95.",
        lambda: F.FloatEditor(0.001, 1, 0.01, 3),
    ),
    "flow.moss_uniform_mix": _spec(
        "MOSS uniform mixture",
        "Fraction mixed with a uniform grid distribution. Default 0.01 (1%).",
        lambda: F.FloatEditor(0, 1, 0.01, 4),
    ),
    "flow.moss_p_full": _spec(
        "MOSS extra pure-noise mass",
        "Extra probability assigned to t=1. Default 0; the final grid bin "
        "already has nonzero probability without an extra atom.",
        lambda: F.FloatEditor(0, 1, 0.01, 4),
    ),
    "flow.moss_steps": _spec(
        "MOSS grid size",
        "Number of discrete timesteps j/N, j=1..N. Default 1000. Not inference steps.",
        lambda: F.IntEditor(2, 100000),
    ),
    "flow.sigmoid_scale": _spec(
        "Standard deviation",
        "Logit-normal standard deviation (sigma). TOML key: sigmoid_scale, retained for compatibility. "
        "Widens or narrows the normal draw before sigmoid. Measured p10/p90: 0.5 -> 0.34/0.65, "
        "1.0 -> 0.21/0.78, 2.0 -> 0.07/0.93.\n\nHAS NO EFFECT under `uniform` -- setting both is a "
        "config error rather than a silent no-op.",
        lambda: F.FloatEditor(0.05, 10.0, 0.1, 2),
    ),
    "flow.logit_mean": _spec(
        "Mean",
        "Logit-normal mean before sigmoid; default 0. More positive biases toward noise. "
        "The SDXL trainer's lognorm_front values are mean=-0.2 and standard deviation=1.5.",
        lambda: F.FloatEditor(-20, 20, 0.01, 3),
    ),
    "flow.normal_low_snr": _spec(
        "Normal low SNR",
        "Fill deficient probability bins in the final 5% of timesteps toward a uniform baseline, "
        "moving mass from lower timesteps. Works with every distribution and respects curriculum ranges. "
        "Does nothing if the tail needs no additional mass or no donor mass exists.",
        lambda: F.BoolEditor("Normal low SNR"),
        inline_label=True,
    ),
    "flow.shift": _spec(
        "Shift",
        "Static timestep shift, or the 1024px anchor when Cabal Timestep Shift is enabled. "
        "Pushes t higher (more noise). Inference default is 3.0. Latents "
        "here normalise to std ~0.69 rather than 1.0, so effective noise is already higher than a "
        "unit-variance schedule assumes -- shift < 3 is worth an A/B on illustration data.\n\n"
        "Leave EMPTY for no shift (saves shift=1.0). Do not type 0: the map sends every timestep to exactly 0, so "
        "the model is fed clean latents and asked to predict pure noise. Loss sits at 1.0 for the "
        "whole run and nothing is learned. Values <= 0 are rejected.",
        lambda: F.SciEditor("none", optional=True),
    ),
    "flow.flux_shift": _spec(
        "Resolution-aware shift",
        "Optional resolution-dependent shift. Mage-Flow pretraining uses the static shift instead; default is shift=6.",
        lambda: F.BoolEditor("Scale shift with resolution (flux_shift)"),
        inline_label=True,
    ),
    "flow.cabal_shift": _spec(
        "Cabal Timestep Shift",
        "Resolution-dependent Cabal curve, anchored by Shift at 1024px with zero offset. "
        "Uses each image's actual dimensions. Mutually exclusive with Flux shift; disabled for the Kohaku MOSS sampler.",
        lambda: F.BoolEditor("Cabal Timestep Shift"),
        inline_label=True,
    ),
    "flow.cabal_shift_offset": _spec(
        "Cabal shift offset",
        "Additional shift offset scaled by effective image resolution / 1024. At 1024px the effective "
        "shift is Shift + offset. Default 0; negative values must still produce a positive shift at every resolution.",
        lambda: F.FloatEditor(-100, 100, 0.1, 3),
    ),
    "flow.res_shift": _spec(
        "Resolution-aware SNR shift",
        "Scale timestep shift by sqrt(tokens / 4096) anchored at 1024px for both MOSS and Logit Normal. "
        "Under MOSS, shifts mu by -0.5*ln(N/4096) so 1024px stays bit-identical to the paper while 512px drops to ~1.49 and 1280px rises to ~3.72 on the native 1000-step grid. "
        "Under Logit Normal/Uniform, scales flow.shift by sqrt(N/4096). Mutually exclusive with Flux and Cabal shift.",
        lambda: F.BoolEditor("Resolution-aware SNR shift (sqrt(N/4096))"),
        inline_label=True,
    ),
    "flow.phase_mapping": _spec(
        "Curriculum phase mapping",
        "How a curriculum phase's t_range restricts the timestep draw. Inert without a "
        "[[curriculum]].\n\nrescale (TrainTrain's behaviour): squeeze the whole distribution into "
        "the range, so shape is preserved and every quantile is span x the full one -- "
        "logit_normal(1.3) on [0, 0.6] goes median 0.499 -> 0.299.\n\ntruncate: keep the "
        "pretraining density and drop out-of-range draws, which skews mass toward the top of the "
        "range -- same setup gives median 0.344. Raises rather than hangs if the range holds "
        "almost no probability.",
        lambda: F.ChoiceEditor(["rescale", "truncate"]),
    ),
    "flow.use_ot": _spec(
        "Optimal transport pairing",
        "Pair noise to latents within the batch by cosine cost instead of at random, which "
        "shortens the average transport path and lowers gradient variance.\n\nA NO-OP at batch "
        "size 1 -- there is nothing to permute. The log prints `ot X.XX`, the fraction of rows "
        "actually reordered (measured 0.00 at batch 1, 1.00 at batch 2, 0.83 at batch 12). "
        "Requires scipy.",
        lambda: F.BoolEditor("Cosine optimal-transport noise pairing"),
        inline_label=True,
    ),
    "flow.hf_scale": _spec(
        "High-frequency loss scale",
        "Weight on the Laplacian-energy-weighted x0 term, added to plain MSE. 0 = off, and off is "
        "bit-identical to the term not existing, so a same-seed A/B is a real A/B.\n\nSuggested "
        "start 0.25. The log decomposes as `loss X (mse Y + hf Z)`.",
        lambda: F.FloatEditor(0.0, 10.0, 0.05, 3),
    ),
    "flow.hf_exponent": _spec(
        "High-frequency exponent",
        "Exponent applied to each token's normalized spatial Laplacian detail energy in the auxiliary HF loss. "
        "Higher values (> 1) concentrate weighting more sharply on high-detail edges and textures, including at patch size 1; "
        "1.0 weights linearly by Laplacian energy.",
        lambda: F.FloatEditor(0.1, 5.0, 0.1, 2),
    ),
    # ------------------------------------------------------------------ optimizer
    "optimizer.kind": _spec(
        "Optimizer",
        "Grouped by implementation. Switching resets betas, epsilon, weight decay and state options "
        "to upstream defaults, while retaining your learning rate. SDNQ supports state quantization/offload.",
        lambda: F.OptimizerEditor(),
    ),
    "optimizer.lr": _spec(
        "Learning rate",
        "Scientific notation accepted. Note the schedule changes what a given LR does: mean "
        "multiplier over 1000 steps is 0.50 for linear/cosine, 0.76 for rerex, 0.83 for rex -- so "
        "moving cosine -> rex at the same LR is a ~1.7x increase in total movement.",
        lambda: F.SciEditor("3e-5"),
    ),
    "optimizer.betas": _spec(
        "Betas",
        "Defaults follow the optimizer. SDNQ Adafactor uses a negative decay exponent; CAME and Optimi Adan use three values.",
        lambda: F.FloatListEditor("0.9, 0.99"),
    ),
    "optimizer.eps": _spec(
        "Epsilon", "Denominator floor.", lambda: F.SciEditor("1e-8")
    ),
    "optimizer.weight_decay": _spec(
        "Weight decay", "Decoupled (AdamW).", lambda: F.FloatEditor(0.0, 1.0, 0.005, 4)
    ),
    "optimizer.norm_mode": _spec(
        "SDNQ update normalization",
        "Adafactor defaults to relative; CAME defaults to rms_clip. Relative normalization "
        "can make zero-initialized LoRA updates extremely small. Use rms_clip for LoRA "
        "with an explicitly tuned learning rate. Separate from gradient clipping.",
        lambda: F.ChoiceEditor(
            ["Upstream default", "relative", "rms_clip", "rms", "clip", "none"],
            [None, "relative", "rms_clip", "rms", "clip", "none"],
        ),
    ),
    "optimizer.sinkhorn_iterations": _spec(
        "SinkGD iterations",
        "Standalone SDNQ-based SinkGD: alternating row/column gradient normalization. "
        "Default 5 passes, no momentum. Vectors use RMS normalization; this is not "
        "Advanced Optimizers SinkSGD. Kahan adds a residual buffer if enabled.",
        lambda: F.IntEditor(1, 100),
    ),
    "optimizer.use_first_moment": _spec(
        "Adafactor first moment",
        "SDNQ Adafactor: smooth normalized updates using the second beta (default 0.999). "
        "Adds a full-size momentum buffer; Quantize optimizer state quantizes eligible buffers. "
        "Off preserves existing behavior. This is separate from Optimi SGD momentum.",
        lambda: F.BoolEditor("Adafactor first moment"),
        inline_label=True,
    ),
    "optimizer.max_grad_norm": _spec(
        "Gradient clipping",
        "0 disables. Clipping runs only on sync steps, under Accelerate.",
        lambda: F.FloatEditor(0.0, 100.0, 0.1, 2),
    ),
    "optimizer.quantize_state": _spec(
        "Quantize optimizer state",
        "Quantize SDNQ optimizer moments to reduce state storage.",
        lambda: F.BoolEditor("Quantize optimizer state"),
        inline_label=True,
    ),
    "optimizer.offload_state": _spec(
        "Offload optimizer state",
        "Keep SDNQ optimizer state in host memory; trades GPU memory for transfer overhead.",
        lambda: F.BoolEditor("Offload optimizer state to CPU"),
        inline_label=True,
    ),
    "optimizer.use_kahan": _spec(
        "SDNQ Kahan summation",
        "SDNQ use_kahan: retain rounding residuals alongside stochastic rounding. Costs an additional buffer.",
        lambda: F.BoolEditor("SDNQ Kahan summation"),
        inline_label=True,
    ),
    "optimizer.kahan_sum": _spec(
        "Optimi Kahan summation",
        "Optimi kahan_sum: Auto enables compensation for low-precision parameters. Adan defaults to Disabled.",
        lambda: F.ChoiceEditor(
            ["Optimizer default", "Auto (parameter dtype)", "Enabled", "Disabled"],
            [None, "auto", True, False],
        ),
    ),
    "optimizer.gradient_release": _spec(
        "Optimi gradient release",
        "Update parameters during backward and immediately release gradients. Single GPU only. "
        "Requires gradient accumulation=1 and gradient clipping=0. DDP is blocked before model loading.",
        lambda: F.BoolEditor("Optimi gradient release (single GPU)"),
        inline_label=True,
    ),
    "optimizer.fused_optimizer_groups": _spec(
        "Fused optimizer groups",
        "Split trainable weights into N backward-pass optimizer groups (0 = disabled). "
        "Steps and frees each group's gradients during backward to cut gradient VRAM; "
        "works with SDNQ (quantized state / Adafactor) and multi-GPU DDP. "
        "Requires gradient accumulation=1 and max_grad_norm=0.",
        lambda: F.IntEditor(0, 128),
    ),
    "optimizer.momentum": _spec(
        "SGD momentum",
        "Only used by Optimi SGD.",
        lambda: F.FloatEditor(0.0, 0.9999, 0.01, 4),
    ),
    "optimizer.mnd_beta2": _spec(
        "MND beta2 (optional)",
        "Optional separate Kronecker factor discount in (0, 1) for MND (beta_2). Empty uses Algorithm 1's shared beta rule.",
        lambda: F.SciEditor("shared beta", optional=True),
    ),
    "optimizer.mnd_centered": _spec(
        "MND centered residuals",
        "Use centered gradient residuals (G_t - M_{t-1}) for Kronecker covariance updates.",
        lambda: F.BoolEditor("Centered residuals (G_t - M_{t-1})"),
        inline_label=True,
    ),
    "optimizer.mnd_num_sweeps": _spec(
        "MND KL sweeps",
        "Alternating row-then-column KL-projection sweeps per step (default 1).",
        lambda: F.IntEditor(1, 16),
    ),
    "optimizer.mnd_angular_ball": _spec(
        "MND angular ball",
        "Apply pre-ball RMS-clipped, SNR-damped geodesic updates on 2D+ parameters (weight_decay sets radial ceiling).",
        lambda: F.BoolEditor("Angular ball geodesic step"),
        inline_label=True,
    ),
    "optimizer.mnd_angular_ball_clip": _spec(
        "MND angular ball clip",
        "Pre-ball RMS clip threshold and SNR damping reference when angular ball is enabled (default 1.0; empty disables clipping).",
        lambda: F.SciEditor("1.0 (empty = unclipped)", optional=True),
    ),
    "optimizer.mnd_cautious": _spec(
        "MND cautious update",
        "Mask update coordinates that disagree in sign with the current gradient.",
        lambda: F.BoolEditor("Cautious sign-agreement masking"),
        inline_label=True,
    ),
    "optimizer.mnd_lr_1d": _spec(
        "MND 1D/0D LR (optional)",
        "Optional separate learning rate for 0D/1D parameters (scales proportionally with LR schedule). Empty uses main LR.",
        lambda: F.SciEditor("same as lr", optional=True),
    ),
    "optimizer.mnd_compile_step": _spec(
        "MND compile step",
        "Wrap MND's per-parameter update pipeline in torch.compile.",
        lambda: F.BoolEditor("Compile MND step (torch.compile)"),
        inline_label=True,
    ),
    "optimizer.riemann_loi_batches": _spec(
        "LOI calibration batches",
        "Number of calibration batches used to estimate the initial gradient for RiemannLoRA Locally Optimal Initialization (adapter.init='riemann_loi').",
        lambda: F.IntEditor(1, 128),
    ),
    "optimizer.riemann_loi_scale": _spec(
        "LOI initial scale",
        "Initial singular value scale ε for Locally Optimal Initialization ΔW_0.",
        lambda: F.SciEditor("1e-3"),
    ),
    "optimizer.riemann_loi_zero_offset": _spec(
        "LOI zero-offset mode",
        "Initialize lora_B = 0 and align lora_A with top-r gradient singular vectors without modifying base weights (required for frozen quantized bases).",
        lambda: F.BoolEditor("Zero-offset LOI (safe for frozen quantized bases)"),
        inline_label=True,
    ),
    # ------------------------------------------------------------------ schedule
    "schedule.kind": _spec(
        "Schedule",
        "rex and rerex hold the LR near peak far longer than cosine. Both were ported from "
        "sd-scripts and verified to 0.0 max|diff| against it -- but there `d` is hardcoded and "
        "here every parameter is tunable.\n\nReRex is MONOTONE, not a warm-restart schedule: "
        "segment i ends exactly where i+1 begins.",
        lambda: F.ChoiceEditor(["constant", "cosine", "linear", "rex", "rerex"]),
    ),
    "schedule.warmup_steps": _spec(
        "Warmup steps",
        "Linear ramp from 0 to the peak LR.",
        lambda: F.IntEditor(0, 100_000),
    ),
    "schedule.min_lr_ratio": _spec(
        "Min LR ratio",
        "Floor for every decaying schedule, as a fraction of peak. 0.001 reproduces sd-scripts; "
        "leaving it at 0 decays all the way to zero instead.",
        lambda: F.FloatEditor(0.0, 0.999, 0.001, 4),
    ),
    "schedule.d": _spec(
        "REX d",
        "Decay sharpness. 0 is linear; higher holds the peak longer. sd-scripts hardcodes 0.9. "
        "Must be < 1: at exactly 1 the REX denominator collapses onto the numerator and the last "
        "step is 0/0, so it is rejected rather than clamped.",
        lambda: F.FloatEditor(0.0, 0.999, 0.01, 3),
    ),
    "schedule.global_d": _spec(
        "ReREX global d",
        "`d` of the outer curve the segment endpoints ride.",
        lambda: F.FloatEditor(0.0, 0.999, 0.01, 3),
    ),
    "schedule.local_d": _spec(
        "ReREX local d",
        "`d` of the decay inside each segment.",
        lambda: F.FloatEditor(0.0, 0.999, 0.01, 3),
    ),
    "schedule.weight_power": _spec(
        "ReREX weight power",
        "Skews the step budget toward early segments; 0 gives equal lengths. At 1.5 with 8 "
        "segments the last segment gets ~1.2% of the budget, so below ~85 steps segments round to "
        "zero length and the curve is no longer the documented one.",
        lambda: F.FloatEditor(0.0, 10.0, 0.1, 2),
    ),
    "schedule.num_segments": _spec(
        "ReREX segments", "Number of recursive segments.", lambda: F.IntEditor(1, 64)
    ),
    "block_lr.enabled": _spec(
        "Block LR tuning",
        "Experimental per-block LR multipliers for MOSS-Image (blocks 0–41) and Anima (blocks 0–27) — "
        "full finetuning, PEFT LoRA/LoKr, or LyCORIS LoCon/LoKr/DoRA. "
        "Does not change rank, alpha, or inference strength. Disabled preserves the usual LR.",
        lambda: F.BoolEditor("Enable block LR multipliers"),
        inline_label=True,
    ),
    "block_lr.min_lr_mul": _spec(
        "Minimum LR (×)",
        "Starting multiplier for the first defined range when it scales by depth. Default is 0.1×.",
        lambda: F.FloatEditor(0.0, float_info.max, 0.05, 6),
    ),
    "block_lr.ranges": _spec(
        "Block ranges",
        "Inclusive zero-based ranges (MOSS-Image 0–41, Anima 0–27). Scale LR by depth ramps from the previous range's target to the LR target. "
        "Unlisted blocks inherit 1×. Multiplies component LR and stage LR. A block with zero effective LR freezes. "
        "Full finetuning includes block norms/biases. Auxiliary modules outside transformer blocks (MOSS text refiner, Anima LLM adapter, embedders, head) are unaffected. "
        "Changing multipliers requires a fresh optimizer: for finetuning, load the saved checkpoint as the model for a new run.",
        F.BlockLRRangesEditor,
    ),
    "component_lr.adaln": _spec(
        "Train AdaLN",
        "Full finetuning only. Enabled by default; disable to freeze AdaLN modulation and timestep projections. "
        "Leave AdaLN LR blank to use the main optimizer LR, or enter a separate rate (e.g. 2e-6). "
        "Applies to shared/per-block modulation, timestep projections, and head modulation (on MOSS-Image, "
        "final_norm_video belongs to 'base' and stays trainable when AdaLN is frozen; on Mage-Flow, norm_out is included). "
        "Zero freezes AdaLN. Training AdaLN adds gradient and optimizer-state memory. LoRA always freezes AdaLN.",
        lambda: F.TrainComponentEditor("Train AdaLN"),
        inline_label=True,
    ),
    # ------------------------------------------------------------------ adapter
    "adapter.kind": _spec(
        "Training mode",
        "none trains base parameters according to component LRs; lora and lokr use PEFT; lycoris_lora uses LyCORIS with compile-compatible adapter kernels.",
        lambda: F.ChoiceEditor(
            ["none (full finetune)", "LoRA (PEFT)", "LyCORIS", "LoKr (PEFT)"],
            ["none", "lora", "lycoris_lora", "lokr"],
        ),
    ),
    "adapter.lycoris_algo": _spec(
        "LyCORIS algorithm",
        "LoCon and LoKr default to bypass; DoRA defaults to output-axis weight decomposition. AdaLN is always excluded.",
        lambda: F.ChoiceEditor(
            ["LoCon (LyCORIS)", "LoKr (LyCORIS)", "DoRA (LyCORIS)"],
            ["locon", "lokr", "dora"],
        ),
    ),
    "adapter.lycoris_bypass": _spec(
        "LyCORIS bypass",
        "Compute the adapter separately from the frozen base. Disabled for weight decomposition so magnitude normalization is applied.",
        lambda: F.BoolEditor("Bypass base weight merging"),
        inline_label=True,
    ),
    "adapter.lycoris_wd_on_output": _spec(
        "Decompose on output",
        "Normalize weight decomposition along the output dimension (wd_on_out).",
        lambda: F.BoolEditor("Weight decomposition on output"),
        inline_label=True,
    ),
    "adapter.dtype": _spec(
        "Adapter dtype",
        "FP32 is the default. BF16 reduces adapter weights, gradients and projection activation memory; validate its training quality separately.",
        lambda: F.ChoiceEditor(["float32", "bfloat16"]),
    ),
    "adapter.moss_train_text_refiner": _spec(
        "Train MOSS text-refinement adapters",
        "Adds adapters to the two text-refinement blocks inside the MOSS transformer, not the Qwen text encoder. "
        "These can adapt how caption features condition the image, adding capacity but also allowing prompt interpretation to change. "
        "Off trains only the main transformer blocks, matching our controlled sd-scripts comparison. "
        "Neither setting guarantees stronger or better results. On preserves existing configs. "
        "MOSS adapters only; cached Qwen embeddings stay valid. Keep this setting unchanged when resuming an adapter run.",
        lambda: F.BoolEditor("Train MOSS text-refinement adapters"),
        inline_label=True,
    ),
    "adapter.anima_train_llm_adapter": _spec(
        "Train Anima LLM adapter",
        "Anima adapters only. Off (default) freezes Anima's 6-layer LLM adapter and trains only the 28 DiT blocks. "
        "On injects adapter layers into llm_adapter as well (runs llm_adapter under autograd).",
        lambda: F.BoolEditor("Train Anima LLM adapter"),
        inline_label=True,
    ),
    "adapter.init": _spec(
        "LoRA initialization",
        "PEFT LoRA initialization strategy. 'Random' is standard Kaiming A + zero B. 'Riemannion LOI' uses Section 5 "
        "Locally Optimal Initialization (top-2r calibration gradient singular subspaces). Spectrum bands initialize A from base weight SVD.",
        lambda: F.ChoiceEditor(
            [
                "Random (PEFT default)",
                "Riemannion LOI (gradient top-2r)",
                "Spectrum Top",
                "Spectrum Mid",
                "Spectrum Bottom",
            ],
            ["random", "riemann_loi", "top", "mid", "bottom"],
        ),
    ),
    "adapter.rank": _spec(
        "Rank / dimension",
        "LoRA rank / LoKr decomposition dimension. LoKr factor and rank jointly determine size; factor 1 alone is not dense. "
        "On default MOSS, factor 1 with rank >=8192 makes all joint-block target matrices dense and costs about 8.86 GiB in BF16 adapter weights alone (text refiners excluded).",
        lambda: F.IntEditor(1, 2**31 - 1),
    ),
    "adapter.alpha": _spec(
        "Alpha",
        "PEFT scales by alpha/r. For PEFT LoKr, alpha equal to rank gives unit scaling even for dense factors. "
        "Dense PEFT LoKr export bakes this scale for Comfy/Forge compatibility; weights-only continuation restores it.",
        lambda: F.FloatEditor(0.1, float(2**31 - 1), 1.0, 2),
    ),
    "adapter.dropout": _spec(
        "Dropout",
        "Applied to the adapter path only.",
        lambda: F.FloatEditor(0.0, 0.9, 0.05, 2),
    ),
    "adapter.loraplus_lr_ratio": _spec(
        "LoRA+ B LR ratio",
        "Multiplies PEFT lora_B learning rate relative to lora_A (1.0 = standard LoRA). "
        "Because PEFT Gaussian init starts lora_A large while lora_B starts at zero, 2–4x helps lora_B grow faster "
        "without destabilizing lora_A. Composes with component LRs and block LRs. PEFT LoRA only.",
        lambda: F.FloatEditor(1e-6, float_info.max, step=0.5, decimals=6),
    ),
    "adapter.lokr_factor": _spec(
        "LoKr factor",
        "PEFT decompose_factor / LyCORIS factor. -1 selects balanced factorization. "
        "1 gives a scalar times a large matrix; rank still controls whether that matrix is decomposed. "
        "Larger factors usually reduce adapter size; factor 1 is not automatically a full-rank update.",
        lambda: F.IntEditor(-1, 2**31 - 1),
    ),
    "adapter.lokr_decompose_both": _spec(
        "LoKr decompose both",
        "Allow low-rank decomposition of both Kronecker factors when the rank is small enough. "
        "At factor 1 the first factor is a scalar, so this usually has no effect.",
        lambda: F.BoolEditor("Decompose both LoKr factors"),
        inline_label=True,
    ),
    "adapter.lokr_init": _spec(
        "PEFT LoKr initialization",
        "Both start with zero adapter effect. PEFT zeros the first factor: at factor 1 the first update trains only a scalar. "
        "LyCORIS-style zeros the large factor instead, allowing its weights to receive gradients immediately. "
        "Older configs retain PEFT initialization. This changes the learning trajectory, not just storage.",
        lambda: F.ChoiceEditor(["PEFT (existing default)", "LyCORIS-style"], ["peft", "lycoris"]),
    ),
    # ------------------------------------------------------------------ quant
    "quant.preset": _spec(
        "MOSS / Anima adapter preset",
        "Standard: UINT8 storage with BF16 matmul. Balanced: Hadamard rotation + INT8 matmul. "
        "Fast: INT8 matmul without rotation. Presets override the locked quantization fields; "
        "Custom preserves manual settings. Balanced/Fast support BF16 PEFT LoRA/LoKr, bypass LyCORIS LoCon/LoKr, or LyCORIS DoRA. "
        "These presets are for MOSS-Image and Anima BF16 adapters, not full finetuning.",
        lambda: F.ChoiceEditor(
            [
                "Custom",
                "Standard — UINT8 / BF16",
                "Balanced — Hadamard / INT8",
                "Fast — INT8 matmul",
            ],
            ["custom", "standard", "balanced", "fast"],
        ),
    ),
    "quant.backend": _spec(
        "Transformer quantization backend",
        "ConvRot is experimental MOSS BF16 LyCORIS LoCon training with a frozen INT8 base, "
        "rotation group 256 and INT8 forward matmul. Requires the convrot extra. "
        "Text encoder and optimizer settings remain independent.",
        lambda: F.ChoiceEditor(
            ["SDNQ", "ConvRot INT8 (experimental)"], ["sdnq", "convrot"]
        ),
    ),
    "quant.mode": _spec(
        "Quantization mode",
        "frozen trains adapters on quantized base weights; training updates quantized master weights for full finetuning.",
        lambda: F.ChoiceEditor(["none", "frozen", "training"]),
    ),
    "quant.weights_dtype": _spec(
        "Weight dtype",
        "SDNQ weight storage dtype (ConvRot always uses INT8). Also the inherited text encoder dtype.",
        lambda: F.ChoiceEditor(
            ["int8", "uint8", "fp8", "int7", "int6", "int5", "int4"]
        ),
    ),
    "quant.use_quantized_matmul": _spec(
        "Quantized matmul",
        "Auto defaults to off. For full finetuning use Custom + SDNQ training mode. "
        "Frozen MOSS INT8 matmul requires BF16 PEFT LoRA/LoKr or bypass LyCORIS LoCon/LoKr, INT8 weights, group_size=-1 and stochastic rounding off. Use Balanced/Fast for those adapters.",
        lambda: F.ChoiceEditor(["auto", "on", "off"], ["auto", True, False]),
    ),
    "quant.matmul_tuning": _spec(
        "INT8 kernel calibration",
        "Auto benchmarks and validates kernels once per GPU/software/model profile before training. "
        "Cached only reuses an existing profile; Off retains the previous kernel selection. "
        "Balanced/Fast and custom frozen INT8 matmul only. First calibration can take minutes; "
        "new shapes may still compile. Use the button below to recalibrate selected GPUs.",
        lambda: F.ChoiceEditor(
            ["Auto (calibrate once)", "Cached only", "Off"], ["auto", "cached", "off"]
        ),
    ),
    "quant.use_hadamard": _spec(
        "Hadamard rotation",
        "Rotate MOSS INT8 weights and activations in groups of 256. Supports frozen adapter matmul or BF16 full finetuning "
        "with Custom + SDNQ training mode, INT8, group_size=-1, matmul on and no dynamic loss threshold. "
        "No additional packages. Full-finetune visual quality and speed need separate evaluation.",
        lambda: F.BoolEditor("Use Hadamard rotation"),
        inline_label=True,
    ),
    "quant.skip_policy": _spec(
        "Skip policy",
        "Input/output and timestep projections stay in high precision. Optional policies also protect modulation, Anima INT8 matmul outlier layers (anima_int8_mm), or MLP down projections.",
        lambda: F.ChoiceEditor(
            ["default", "first_block_adaln", "all_adaln", "anima_int8_mm", "mlp_down"]
        ),
    ),
    "quant.extra_skip": _spec(
        "Extra skip keys",
        "SDNQ key matching is NOT substring matching: a key matches only as a whole parameter "
        "name, a whole dot-separated component, or a glob. `norm1.linear_` matches nothing.",
        lambda: F.StrListEditor("comma separated", height=54),
    ),
    "quant.quantize_text_encoder": _spec(
        "Quantize Qwen3",
        "Quantize the frozen Qwen3-VL encoder with SDNQ for loaded or cached text encoding. Independent of transformer quantization: enabled also with quant.mode=none and Optimi.",
        lambda: F.BoolEditor("Quantize the text encoder"),
        inline_label=True,
    ),
    "quant.text_encoder_weights_dtype": _spec(
        "Text encoder storage dtype",
        "Independent encoder storage dtype. Inherit uses transformer storage dtype. Keep INT8 here when comparing INT8 and UINT8 transformer storage to reuse the same text cache.",
        lambda: F.ChoiceEditor(
            ["Inherit", "int8", "uint8", "fp8"], [None, "int8", "uint8", "fp8"]
        ),
    ),
    "quant.dynamic_loss_threshold": _spec(
        "Dynamic loss threshold",
        "SDNQ internal. Empty = library default.",
        lambda: F.SciEditor(optional=True),
    ),
    "quant.group_size": _spec(
        "Group size",
        "SDNQ group size. 0 = SDNQ automatic grouping (per-channel on small matrices, but auto-groups wide "
        "matrices such as MOSS 3072 into groups of 1024); -1 = strict row-wise per-channel (required for "
        "frozen/training INT8 matmul); positive values set an explicit group width.",
        lambda: F.IntEditor(-1, 1024),
    ),
    "quant.use_stochastic_rounding": _spec(
        "Stochastic rounding",
        "What keeps small updates from vanishing into a quantized master weight. Leave on for "
        "`training` mode.",
        lambda: F.BoolEditor("Stochastic rounding"),
        inline_label=True,
    ),
}


# ---------------------------------------------------------------- layout

LAYOUT: list[tuple[str, list[tuple[str, list[str]]]]] = [
    (
        "Dataset",
        [
            (
                "Dataset Source",
                [
                    "dataset.path",
                    "dataset.source",
                    "dataset.cache_validation",
                    "dataset.allow_missing_captions",
                    "dataset.target_images",
                    "dataset.num_repeats",
                    "dataset.subsets",
                ],
            ),
            (
                "Loss Masks",
                [
                    "dataset.mask_path",
                    "dataset.use_masks",
                    "dataset.mask_outside_weight",
                    "dataset.mask_dilate_px",
                    "dataset.mask_feather_px",
                ],
            ),
            (
                "Resolution",
                [
                    "dataset.resolution",
                    "dataset.resolutions",
                    "dataset.tier_collapse",
                    "dataset.min_source_area",
                ],
            ),
            (
                "Aspect Ratio Bucketing",
                [
                    "dataset.max_bucket_reso",
                    "dataset.min_bucket_reso",
                    "dataset.bucket_reso_steps",
                    "dataset.bucket_no_upscale",
                    "dataset.multires_training",
                ],
            ),
            (
                "Curriculum",
                [
                    "curriculum",
                ],
            ),
            (
                "Texture Crops",
                [
                    "dataset.texture.canvases",
                    "dataset.texture.trigger",
                    "dataset.texture.mask_ratio",
                    "dataset.texture.feather_latent_px",
                    "dataset.texture.energy_power",
                    "dataset.texture.energy_downscale",
                ],
            ),
            # The four rungs plus their terminal fallback, kept together and in the order they fire so
            # the cascade reads as one decision rather than five unrelated switches.
            (
                "Oversize Cascade",
                [
                    "dataset.texture.fit_aware",
                    "dataset.texture.cover_max_scale",
                    "dataset.texture.pad_mode",
                    "dataset.texture.mask_padding",
                    "dataset.texture.oversize",
                ],
            ),
            (
                "Captions",
                [
                    "dataset.caption.caption_mode",
                    "dataset.caption.mixed_weights",
                    "dataset.caption.tag_delimiter",
                ],
            ),
            (
                "Caption Augmentation",
                [
                    "dataset.caption.shuffle_tags",
                    "dataset.caption.shuffle_keep_first_n",
                    "dataset.caption.tag_dropout_percent",
                    "dataset.caption.min_tags_kept",
                    "dataset.caption.caption_dropout_percent",
                    "dataset.caption.protected_tags",
                    "dataset.caption.nl_shuffle_sentences",
                    "dataset.caption.nl_keep_first_sentence",
                ],
            ),
        ],
    ),
    (
        "Training",
        [
            (
                "Model / Output",
                [
                    "train.model_family",
                    "train.model_path",
                    "train.transformer_path",
                    "train.text_encoder_path",
                    "train.vae_path",
                    "train.flux2_vae",
                    "train.tokenizer_path",
                    "train.tokenizer_2_path",
                    "train.output_dir",
                    "train.run_name",
                ],
            ),
            (
                "Staged Resolutions",
                [
                    "resolution_schedule.enabled",
                    "resolution_schedule.unit",
                    "resolution_schedule.stages",
                    "resolution_schedule.restart_lr_each_stage",
                    "resolution_schedule.save_stage_end",
                ],
            ),
            (
                "Schedule Length",
                [
                    "train.epochs",
                    "train.max_steps",
                    "train.seed",
                ],
            ),
            (
                "Batching",
                [
                    "train.batch_size",
                    "train.gradient_accumulation_steps",
                    "train.num_workers",
                    "train.vae_encode_chunk",
                ],
            ),
            (
                "Memory / Precision",
                [
                    "train.activation_offload",
                    "train.activation_offload_budget_mb",
                    "train.activation_offload_pin_memory",
                    "train.activation_offload_prefetch",
                    "train.nonfinite_patience",
                    "train.dtype",
                    "train.save_dtype",
                    "train.compressed_adaln_dtype",
                    "train.gradient_checkpointing",
                    "train.pack_resolutions",
                    "train.pack_mode",
                    "train.pack_token_budget",
                    "train.checkpoint_blocks",
                    "train.attention_backend",
                    "train.max_text_tokens",
                    "train.cache_text_embeddings",
                    "train.text_cache_batch_size",
                    "train.caption_variations",
                    "train.caption_cache_path",
                    "train.offload_text_encoder",
                ],
            ),
            (
                "torch.compile",
                [
                    "train.compile",
                    "train.compile_dynamic",
                    "train.compile_regional",
                    "train.compile_text_encoder",
                    "train.text_encoder_embedding_only",
                ],
            ),
            (
                "Checkpoints",
                [
                    "train.save_every_epochs",
                    "train.save_every_steps",
                    "train.keep_last_n",
                    "train.save_native",
                    "train.moss_qkv_format",
                    "train.save_optimizer_state",
                    "train.resume_from",
                    "train.resume_mode",
                    "train.skip_final_save",
                ],
            ),
            (
                "Logging",
                [
                    "train.log_every",
                    "train.progress",
                ],
            ),
            (
                "Guardrails",
                [
                    "train.allow_multi_gpu_texture",
                ],
            ),
        ],
    ),
    (
        "Optimizer",
        [
            (
                "Optimizer",
                [
                    "optimizer.kind",
                    "optimizer.lr",
                    "optimizer.betas",
                    "optimizer.eps",
                    "optimizer.momentum",
                    "optimizer.weight_decay",
                    "optimizer.max_grad_norm",
                    "optimizer.norm_mode",
                    "optimizer.sinkhorn_iterations",
                ],
            ),
            (
                "Optimizer State",
                [
                    "optimizer.quantize_state",
                    "optimizer.offload_state",
                    "optimizer.use_kahan",
                    "optimizer.kahan_sum",
                    "optimizer.gradient_release",
                    "optimizer.fused_optimizer_groups",
                    "optimizer.use_first_moment",
                ],
            ),
            (
                "MND / Riemannion",
                [
                    "optimizer.mnd_beta2",
                    "optimizer.mnd_centered",
                    "optimizer.mnd_num_sweeps",
                    "optimizer.mnd_angular_ball",
                    "optimizer.mnd_angular_ball_clip",
                    "optimizer.mnd_cautious",
                    "optimizer.mnd_lr_1d",
                    "optimizer.mnd_compile_step",
                    "optimizer.riemann_loi_batches",
                    "optimizer.riemann_loi_scale",
                    "optimizer.riemann_loi_zero_offset",
                ],
            ),
            (
                "Gradient Alignment (T³ / Nexus)",
                [
                    "train.grad_align",
                    "train.grad_align_eta",
                    "train.grad_align_steps",
                    "train.grad_align_targets",
                ],
            ),
            (
                "Learning Rate Schedule",
                [
                    "schedule.kind",
                    "schedule.warmup_steps",
                    "schedule.min_lr_ratio",
                ],
            ),
            (
                "REX / ReREX",
                [
                    "schedule.d",
                    "schedule.global_d",
                    "schedule.local_d",
                    "schedule.weight_power",
                    "schedule.num_segments",
                ],
            ),
            (
                "Experimental Block LR Tuning",
                ["block_lr.enabled", "block_lr.min_lr_mul", "block_lr.ranges"],
            ),
        ],
    ),
    (
        "Method",
        [
            (
                "Adapter",
                [
                    "adapter.kind",
                    "adapter.lycoris_algo",
                    "adapter.lokr_factor",
                    "adapter.lokr_decompose_both",
                    "adapter.lokr_init",
                    "adapter.lycoris_bypass",
                    "adapter.lycoris_wd_on_output",
                    "adapter.rank",
                    "adapter.dtype",
                    "adapter.alpha",
                    "adapter.init",
                    "adapter.dropout",
                    "adapter.loraplus_lr_ratio",
                    "adapter.moss_train_text_refiner",
                    "adapter.anima_train_llm_adapter",
                ],
            ),
            ("Full Finetuning", ["component_lr.adaln"]),
            (
                "Concept Slider",
                [
                    "slider.enabled",
                    "slider.target_class",
                    "slider.positive_prompt",
                    "slider.negative_prompt",
                    "slider.anchor_class",
                    "slider.guidance_strength",
                    "slider.anchor_strength",
                ],
            ),
            (
                "Flow Matching",
                [
                    "flow.timestep_sample_method",
                    "flow.logit_mean",
                    "flow.sigmoid_scale",
                    "flow.normal_low_snr",
                    "flow.shift",
                    "flow.flux_shift",
                    "flow.cabal_shift",
                    "flow.cabal_shift_offset",
                    "flow.res_shift",
                    "flow.use_ot",
                    "flow.phase_mapping",
                    "flow.moss_mu",
                    "flow.moss_std",
                    "flow.moss_cutoff",
                    "flow.moss_uniform_mix",
                    "flow.moss_p_full",
                    "flow.moss_steps",
                    "flow.dual_timestep",
                    "flow.dual_timestep_mask_ratio",
                ],
            ),
            (
                "High-Frequency Token Loss",
                [
                    "flow.hf_scale",
                    "flow.hf_exponent",
                    "flow.hf_high_noise_snr_cut",
                    "flow.hf_high_noise_min_weight",
                    "flow.hf_high_noise_power",
                ],
            ),
            (
                "Experimental Keymask Attention Loss",
                ["keymask.mode", "keymask.scale", "keymask.margin", "keymask.blocks", "keymask.fade_end"],
            ),
            (
                "Experimental MOSS checkpointing",
                ["train.moss_checkpoint_inside_compile"],
            ),
            (
                "Experimental RTI",
                [
                    "rti.enabled",
                    "rti.dense_prefix_blocks",
                    "rti.dense_suffix_blocks",
                    "rti.size_buckets",
                    "rti.start_keep",
                    "rti.target_keep",
                    "rti.identity_steps",
                    "rti.warmup_steps",
                    "rti.anneal_steps",
                    "rti.budget_steps",
                ],
            ),
            (
                "Paired Latent Texture Loss",
                [
                    "paired_texture.scale",
                    "paired_texture.levels",
                    "paired_texture.patch",
                    "paired_texture.tokens",
                    "paired_texture.features",
                    "paired_texture.seed",
                    "paired_texture.snr_cut",
                    "paired_texture.min_gate",
                ],
            ),
            (
                "Experimental Decoded Perceptual Loss",
                [
                    "perceptual.enabled",
                    "perceptual.weight",
                    "perceptual.max_t",
                    "perceptual.every",
                    "perceptual.cache_dir",
                    "perceptual.eye_manifest",
                    "perceptual.dedicated_low_noise",
                ],
            ),
            (
                "Experimental Eye Adversarial Loss",
                [
                    "adversarial.enabled",
                    "adversarial.weight",
                    "adversarial.discriminator_lr",
                    "adversarial.warm_start",
                ],
            ),
            (
                "Experimental Self-Flow",
                [
                    "self_flow.enabled",
                    "self_flow.ema_dtype",
                    "self_flow.ema_device",
                    "self_flow.adaln_fp32",
                    "self_flow.stochastic_rounding",
                    "self_flow.decay",
                    "self_flow.weight",
                ],
            ),
            (
                "Quantization",
                [
                    "quant.preset",
                    "quant.backend",
                    "quant.mode",
                    "quant.weights_dtype",
                    "quant.use_quantized_matmul",
                    "quant.use_hadamard",
                    "quant.matmul_tuning",
                    "quant.skip_policy",
                    "quant.extra_skip",
                    "quant.quantize_text_encoder",
                    "quant.text_encoder_weights_dtype",
                    "quant.use_stochastic_rounding",
                    "quant.group_size",
                    "quant.dynamic_loss_threshold",
                ],
            ),
        ],
    ),
]


def layout_keys() -> list[str]:
    return [k for _, groups in LAYOUT for _, keys in groups for k in keys]


# Group tinting, in Aozora's two-tone convention: groups that describe the data as it is on disk
# read "raw"; groups that change what the model sees read "transformed".
RAW_GROUP_TITLES.update(
    {
        "Dataset Source",
        "Model / Output",
        "Checkpoints",
        "Logging",
        "Batching",
        "Aspect Ratio Bucketing",
        "Memory / Precision",
        "torch.compile",
    }
)
TRANSFORMED_GROUP_TITLES.update(
    {
        "Resolution",
        "Captions",
        "Caption Augmentation",
        "Flow Matching",
        "Curriculum",
        "Texture Crops",
        "Oversize Cascade",
        "High-Frequency Token Loss",
        "Adapter",
        "Text Encoder Adapter",
        "LoKr",
        "Concept Preservation",
        "Concept Slider",
        "Full Finetuning",
        "Quantization",
        "Learning Rate Schedule",
        "REX / ReREX",
        "Per-Component Learning Rates",
        "Optimizer State",
        "MND / Riemannion",
        "Gradient Alignment (T³ / Nexus)",
    }
)
