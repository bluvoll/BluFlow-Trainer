"""Canonical field descriptions and edit transitions for both desktop interfaces."""

import copy
import sys
from dataclasses import asdict
from ..gui import bridge
from ..data.caption import JSON_MIXES, MIX_DEFAULTS
from ..training.block_lr import (
    BlockLRConfig,
    block_count_for_family,
    default_ranges as default_block_lr_ranges,
)
from ..training.optimizer_specs import OPTIMIZERS, optimizer_defaults
from ..training.quant import QUANT_PRESETS
from ..training.flow import FlowConfig
from ..training.resolution_schedule import ResolutionSchedule
from .schema import SPEC, LAYOUT
from .rules import _RULES
from .lr_preview import lr_schedule_preview
from .timestep import distribution, resolution_distributions, SAMPLER_KEYS
from .presets import TRAINTRAIN_CURRICULUM

# Extend shared control availability rules for Anima, MND, Riemannion LOI, and T³/Nexus.
# Mutating `_RULES` keeps both Electron (`evaluate`) and Qt (`app._refresh`) 100% aligned.
_RULES.update(
    {
        "train.tokenizer_2_path": lambda c: (
            (c.get("train.model_family") or "auto") in ("auto", "anima")
        ),
        "train.flux2_vae": lambda c: (c.get("train.model_family") or "auto") != "anima",
        "train.compile_text_encoder": lambda c: (
            not bool(c.get("train.cache_text_embeddings"))
            and (c.get("train.model_family") or "auto") != "anima"
        ),
        "train.text_encoder_embedding_only": lambda c: (
            not bool(c.get("train.cache_text_embeddings"))
            and (c.get("train.model_family") or "auto") != "anima"
        ),
        "train.grad_align_eta": lambda c: (c.get("train.grad_align") or "none") != "none",
        "train.grad_align_steps": lambda c: (c.get("train.grad_align") or "none") == "nexus",
        "train.grad_align_targets": lambda c: (c.get("train.grad_align") or "none") != "none",
        "adapter.anima_train_llm_adapter": lambda c: (
            (c.get("train.model_family") or "auto") in ("auto", "anima")
            and c.get("adapter.kind") != "none"
        ),
        "adapter.init": lambda c: c.get("adapter.kind") == "lora",
        "block_lr.enabled": lambda c: (
            bool(c.get("block_lr.enabled"))
            or (
                (c.get("train.model_family") or "auto") in ("auto", "moss_image", "anima")
                and (
                    c.get("adapter.kind") in ("none", "lora", "lokr")
                    or (
                        c.get("adapter.kind") == "lycoris_lora"
                        and c.get("adapter.lycoris_algo") in ("locon", "lokr", "dora")
                    )
                )
            )
        ),
        "optimizer.fused_optimizer_groups": lambda c: (
            c.get("optimizer.kind") != "riemannion"
            and (c.get("train.grad_align") or "none") == "none"
        ),
        "optimizer.gradient_release": lambda c: (
            str(c.get("optimizer.kind") or "").startswith("optimi_")
            and (c.get("train.grad_align") or "none") == "none"
        ),
        **{
            f"optimizer.{opt}": (lambda c: c.get("optimizer.kind") == "mnd")
            for opt in (
                "mnd_beta2",
                "mnd_centered",
                "mnd_num_sweeps",
                "mnd_angular_ball",
                "mnd_cautious",
                "mnd_lr_1d",
                "mnd_compile_step",
            )
        },
        "optimizer.mnd_angular_ball_clip": lambda c: (
            c.get("optimizer.kind") == "mnd" and bool(c.get("optimizer.mnd_angular_ball"))
        ),
        **{
            f"optimizer.{opt}": (
                lambda c: c.get("adapter.kind") == "lora"
                and (c.get("adapter.init") or "random") == "riemann_loi"
            )
            for opt in (
                "riemann_loi_batches",
                "riemann_loi_scale",
                "riemann_loi_zero_offset",
            )
        },
    }
)


def normalize(flat, previous=None):
    value = copy.deepcopy(flat)
    if previous is not None:
        mode_key, weight_key = "dataset.caption.caption_mode", "dataset.caption.mixed_weights"
        mode, old = value.get(mode_key), previous.get(mode_key)
        if mode != old:
            value.pop(bridge.IMPORTED_CAPTION, None)
        weights = value.get(weight_key) or {}
        if mode in MIX_DEFAULTS and mode != old and (
            weights == previous.get(weight_key) or
            any(v and k not in MIX_DEFAULTS[mode] for k, v in weights.items())
        ):
            if old in JSON_MIXES and mode in JSON_MIXES:
                # Preserve the user's prose/tag balance when adding or removing layout.
                medium = weights.get("moss_medium", 0) + weights.get("layout", 0)
                value[weight_key] = {k: weights.get(k, 0) for k in MIX_DEFAULTS[mode]}
                value[weight_key]["moss_medium"] = medium if mode == "mixed_json" else 0
                if mode == "mixed_json_layout":
                    value[weight_key]["layout"] = medium
                else:
                    value[weight_key]["moss_long"] += weights.get("layout_long", 0)
            else:
                value[weight_key] = MIX_DEFAULTS[mode].copy()
        if value.get("flow.cabal_shift") and not previous.get("flow.cabal_shift"):
            value["flow.flux_shift"] = False
            value["flow.res_shift"] = False
            if value.get("flow.shift") is None:
                value["flow.shift"] = 6.0
        elif value.get("flow.flux_shift") and not previous.get("flow.flux_shift"):
            value["flow.cabal_shift"] = False
            value["flow.res_shift"] = False
            value["flow.shift"] = None
        elif value.get("flow.res_shift") and not previous.get("flow.res_shift"):
            value["flow.flux_shift"] = False
            value["flow.cabal_shift"] = False
            if value.get("flow.timestep_sample_method") != "moss" and value.get("flow.shift") is None:
                value["flow.shift"] = 3.0 if value.get("train.model_family") == "moss_image" else 6.0
        if (
            value.get("flow.timestep_sample_method") == "uniform"
            and previous.get("flow.timestep_sample_method") != "uniform"
        ):
            value["flow.sigmoid_scale"] = 1.0
        if value.get("resolution_schedule.enabled") and not previous.get(
            "resolution_schedule.enabled"
        ):
            tiers = value.get("dataset.resolutions") or [512, 768, 1024]
            stages = value.get("resolution_schedule.stages") or []
            if not stages or [s.get("resolution") for s in stages] != list(tiers):
                shares = (
                    [0.2, 0.2, 0.6]
                    if len(tiers) == 3
                    else [round(100 / len(tiers), 4) / 100] * len(tiers)
                )
                shares[-1] = 1 - sum(shares[:-1])
                value["resolution_schedule.stages"] = [
                    dict(resolution=t, **({'epochs': 1.} if value.get('resolution_schedule.unit') == 'stage_epochs' else {'share': w}),
                         lr_mul={512: 0.8, 768: 0.9}.get(t, 1.0))
                    for t, w in zip(tiers, shares)
                ]
            value["dataset.resolutions"] = tiers
            bs = value.get("train.batch_size")
            if not isinstance(bs, dict):
                value["train.batch_size"] = {
                    t: value.get("train.batch_size", 1) for t in tiers
                }
            elif not previous.get("dataset.resolutions") and set(bs) != set(tiers):
                fallback = next(
                    (v for v in bs.values() if type(v) is int and v >= 1),
                    1,
                )
                value["train.batch_size"] = {t: bs.get(t, fallback) for t in tiers}
            value["train.pack_resolutions"] = True
            value["train.pack_mode"] = "samples"
            if value.get("train.attention_backend") == "sdpa":
                value["train.attention_backend"] = (
                    "flash_attn_2" if sys.platform == "win32" else "torch_varlen"
                )
            if value.get("resolution_schedule.unit", "steps") == "steps" and not value.get("train.max_steps"):
                value["train.max_steps"] = 560
        elif previous.get("resolution_schedule.enabled") and not value.get(
            "resolution_schedule.enabled"
        ):
            bs = value.get("train.batch_size")
            if isinstance(bs, dict) and bs:
                vals = list(bs.values())
                if all(type(v) is int and v >= 1 for v in vals) and len(set(vals)) == 1:
                    value["train.batch_size"] = vals[0]
        unit = value.get('resolution_schedule.unit', 'steps')
        old_unit = previous.get('resolution_schedule.unit', 'steps')
        if unit != old_unit:
            stages = value.get('resolution_schedule.stages') or []
            if unit == 'stage_epochs':
                # Converting shares of epochs preserves their rounded allocations.
                # Step shares cannot imply epochs without a dataset scan: start at
                # one epoch per stage and let the user set the desired exposure.
                durations = [1.] * len(stages)
                if old_unit == 'epochs':
                    try:
                        share_rows = [{k: v for k, v in s.items() if k != 'epochs'} for s in stages]
                        durations = ResolutionSchedule(enabled=True, stages=share_rows, unit=old_unit).budgets(value.get('train.epochs'))
                    except (ValueError, TypeError):
                        pass
                value['resolution_schedule.stages'] = [dict(resolution=s['resolution'], epochs=s.get('epochs', n), lr_mul=s.get('lr_mul', 1.))
                                                       for s, n in zip(stages, durations)]
            elif old_unit == 'stage_epochs' and stages:
                durations = [s.get('epochs') or 1. for s in stages]
                shares = [round(d / sum(durations), 6) for d in durations]
                shares[-1] = 1 - sum(shares[:-1])
                value['resolution_schedule.stages'] = [dict(resolution=s['resolution'], share=s.get('share', n), lr_mul=s.get('lr_mul', 1.))
                                                       for s, n in zip(stages, shares)]
        kind = value.get("optimizer.kind")
        if kind != previous.get("optimizer.kind") and kind in OPTIMIZERS:
            value.update(
                {f"optimizer.{k}": v for k, v in optimizer_defaults(kind).items()}
            )
        if value.get("train.model_family") == "anima" and previous.get("train.model_family") != "anima":
            value["train.flux2_vae"] = False
            value["train.compile_text_encoder"] = False
            value["train.text_encoder_embedding_only"] = False
            if value.get("flow.timestep_sample_method") == "moss":
                value["flow.timestep_sample_method"] = "logit_normal"
                value["flow.sigmoid_scale"] = 1.2
                value["flow.shift"] = 1.0
                value["flow.res_shift"] = False
                value["flow.flux_shift"] = False
                value["flow.cabal_shift"] = False
            if value.get("dataset.caption.caption_mode") in JSON_MIXES:
                value.pop(bridge.IMPORTED_CAPTION, None)
                value["dataset.caption.caption_mode"] = "mixed"
                value["dataset.caption.mixed_weights"] = MIX_DEFAULTS["mixed"].copy()
            step = value.get("dataset.bucket_reso_steps")
            if isinstance(step, int) and not isinstance(step, bool) and step % 16 != 0:
                value["dataset.bucket_reso_steps"] = 16
        if (
            value.get("train.model_family") == "anima"
            and value.get("block_lr.enabled")
            and (
                not previous.get("block_lr.enabled")
                or previous.get("train.model_family") != "anima"
            )
            and value.get("block_lr.ranges") == default_block_lr_ranges()
        ):
            value["block_lr.ranges"] = [
                dict(start=start, end=end, lr_mul=1.0)
                for start, end in ((0, 15), (16, 21), (22, 27))
            ]
        if (
            value.get("train.model_family") == "anima"
            and value.get("adapter.anima_train_llm_adapter")
            and not previous.get("adapter.anima_train_llm_adapter")
            and value.get("train.cache_text_embeddings")
        ):
            value["train.cache_text_embeddings"] = False
        selection = (value.get("adapter.kind"), value.get("adapter.lycoris_algo"))
        if (
            selection
            != (previous.get("adapter.kind"), previous.get("adapter.lycoris_algo"))
            and selection[0] == "lycoris_lora"
        ):
            value.update(
                {
                    "train.compile": "default",
                    "adapter.lycoris_bypass": selection[1] != "dora",
                    "adapter.lycoris_wd_on_output": True,
                }
            )
    value.update(
        {
            f"quant.{k}": v
            for k, v in QUANT_PRESETS.get(value.get("quant.preset"), {}).items()
        }
    )
    if previous is not None and value.get("quant.mode") == "training":
        if (
            previous.get("quant.mode") != "training"
            or previous.get("quant.preset") in QUANT_PRESETS
        ):
            value["quant.use_stochastic_rounding"] = True
    if value.get("flow.timestep_sample_method") == "moss":
        value.update(
            {
                "flow.sigmoid_scale": 1.0,
                "flow.shift": 1.0,
                "flow.flux_shift": False,
                "flow.cabal_shift": False,
            }
        )
    elif value.get("flow.flux_shift") and not value.get("flow.cabal_shift") and not value.get("flow.res_shift"):
        value["flow.shift"] = None
    if (
        previous is not None
        and previous.get("train.pack_resolutions")
        and not value.get("train.pack_resolutions")
    ):
        value["train.pack_mode"] = "samples"
        value["train.pack_token_budget"] = 8576
    if value.get("train.pack_mode", "samples") != "tokens":
        value["train.pack_token_budget"] = 8576
    if not value.get("train.resume_from"):
        value["train.resume_mode"] = "exact"
    if not value.get("train.cache_text_embeddings"):
        value["train.caption_variations"] = 0
        value["train.caption_cache_path"] = None
    else:
        value["train.compile_text_encoder"] = False
        value["train.text_encoder_embedding_only"] = False
    if value.get("adapter.kind", "none") != "none":
        value["component_lr.adaln"] = None
    if value.get("adapter.kind") != "lora":
        value["adapter.loraplus_lr_ratio"] = 1.0
        if value.get("adapter.init") not in (None, "random"):
            value["adapter.init"] = "random"
    if value.get("optimizer.kind") == "riemannion":
        value["optimizer.fused_optimizer_groups"] = 0
    if (value.get("train.grad_align") or "none") != "none":
        value["optimizer.gradient_release"] = False
        value["optimizer.fused_optimizer_groups"] = 0
    if not (value.get("train.activation_offload") and value.get("train.activation_offload_pin_memory")):
        value["train.activation_offload_prefetch"] = False
    if not (
        value.get("quant.backend", "sdnq") == "sdnq"
        and value.get("quant.mode") in ("frozen", "training")
        and value.get("quant.use_quantized_matmul") is True
    ):
        value["quant.use_hadamard"] = False
    if (value.get("train.model_family") or "auto") not in ("auto", "moss_image"):
        value["train.moss_checkpoint_inside_compile"] = False
        value["train.moss_qkv_format"] = "auto"
    if (value.get("train.model_family") or "auto") not in ("auto", "anima"):
        value["adapter.anima_train_llm_adapter"] = False
    if (value.get("train.model_family") or "auto") == "anima":
        value["train.flux2_vae"] = False
        value["train.compile_text_encoder"] = False
        value["train.text_encoder_embedding_only"] = False
    if value.get("dataset.subsets"):
        value["dataset.path"] = None
        value["dataset.mask_path"] = None
    for key in ("train.batch_size",):
        if isinstance(value.get(key), dict):
            normalized_bs = {}
            for k, v in value[key].items():
                if isinstance(k, str):
                    s = k.strip()
                    if s and (s.isdigit() or (s[0] in "+-" and s[1:].isdigit())):
                        normalized_bs[int(s)] = v
                        continue
                normalized_bs[k] = v
            value[key] = normalized_bs
    return value


def descriptors():
    fields = {}
    for key, spec in SPEC.items():
        editor = spec.make().describe()
        if editor["kind"] == "OptimizerEditor":
            editor["args"] = [
                [f"{s.name} ({s.family})" for s in OPTIMIZERS.values()],
                list(OPTIMIZERS),
            ]
        fields[key] = dict(
            key=key,
            label=spec.label,
            tooltip=spec.tooltip,
            inline=spec.inline_label,
            **editor,
        )
    fields["dataset.subsets"].update(
        label="Datasets",
        inline=True,
        tooltip=(
            "Configure one or more dataset folders as structured cards. A single dataset saves "
            "as a standard dataset folder; adding additional datasets switches to "
            "[[dataset.subsets]]. Each card configures its folder path, image weighting "
            "(repeats or target images), optional loss mask directory, and (when a texture "
            "curriculum phase is active) texture-crop eligibility."
        ),
        covers=[
            "dataset.path",
            "dataset.target_images",
            "dataset.num_repeats",
            "dataset.mask_path",
        ],
    )
    fields["flow.res_shift"].update(
        kind="ResolutionShiftEditor",
        label="Resolution shift",
        inline=False,
        args=[],
        kwargs={},
        tooltip=(
            "How timestep shift scales with image resolution. "
            "Static uses the fixed Shift value below (leave Shift blank for no shift). "
            "Flux shift scales shift by token count (mutually exclusive with static Shift). "
            "Cabal shift anchors at 1024px Shift with an optional offset. "
            "SNR shift scales by sqrt(tokens / 4096) anchored at 1024px (works with MOSS too)."
        ),
        covers=["flow.flux_shift", "flow.cabal_shift"],
    )
    fields["train.cache_text_embeddings"].update(
        kind="TextEncoderModeEditor",
        label="Text encoder mode",
        inline=False,
        args=[],
        kwargs={},
        tooltip=(
            "How the frozen text encoder runs during training. "
            "Live (GPU) keeps Qwen3-VL resident on GPU for on-the-fly caption augmentation. "
            "Live (CPU offload) moves Qwen3-VL to GPU only while encoding each batch to save VRAM. "
            "Cached pre-encodes captions and unloads Qwen3-VL before training (set Caption variations > 0 "
            "for persistent augmented slots in SQLite)."
        ),
        covers=["train.offload_text_encoder"],
    )
    fields["resolution_schedule.stages"].update(
        label="Resolution tiers",
        tooltip=(
            "Configure one or more resolution tiers and per-tier batch sizes in a single table. "
            "One row trains at a single resolution; multiple rows train multi-resolution. "
            "When staged resolutions are enabled, Share % (or Epochs) and LR % control each "
            "stage's duration and learning-rate multiplier (up to 300%). Edits keep dataset "
            "resolutions, batch sizes, and stage settings synchronized automatically."
        ),
        covers=["dataset.resolution", "dataset.resolutions", "train.batch_size"],
    )
    pages = []
    experiments = []
    for title, groups in LAYOUT:
        regular = []
        for group, keys in groups:
            if group.startswith("Experimental "):
                experiments.append([group, keys])
                continue
            if title == "Dataset" and group == "Dataset Source":
                regular.append(
                    [
                        group,
                        [
                            "dataset.subsets",
                            "dataset.source",
                            "dataset.cache_validation",
                            "dataset.allow_missing_captions",
                        ],
                    ]
                )
                continue
            if title == "Dataset" and group == "Loss Masks":
                regular.append([group, [k for k in keys if k != "dataset.mask_path"]])
                continue
            if title == "Dataset" and group == "Resolution":
                continue
            if title == "Training" and group == "Batching":
                continue
            if title == "Training" and group == "Staged Resolutions":
                regular.append(
                    [
                        "Resolutions and Batching",
                        [
                            "resolution_schedule.enabled",
                            "resolution_schedule.unit",
                            "resolution_schedule.stages",
                            "train.gradient_accumulation_steps",
                            "resolution_schedule.save_stage_end",
                            "dataset.tier_collapse",
                            "dataset.min_source_area",
                            "train.num_workers",
                            "train.vae_encode_chunk",
                        ],
                    ]
                )
                continue
            if title == "Training" and group == "Memory / Precision":
                text_encoder_keys = {
                    "train.max_text_tokens",
                    "train.cache_text_embeddings",
                    "train.text_cache_batch_size",
                    "train.caption_variations",
                    "train.caption_cache_path",
                    "train.offload_text_encoder",
                }
                preferred_mem = [
                    "train.dtype",
                    "train.compressed_adaln_dtype",
                    "train.nonfinite_patience",
                    "train.gradient_checkpointing",
                    "train.checkpoint_blocks",
                    "train.activation_offload",
                    "train.activation_offload_budget_mb",
                    "train.activation_offload_pin_memory",
                    "train.activation_offload_prefetch",
                    "train.attention_backend",
                    "train.pack_resolutions",
                    "train.pack_mode",
                    "train.pack_token_budget",
                ]
                remaining_mem = [k for k in keys if k not in text_encoder_keys]
                ordered_mem = [k for k in preferred_mem if k in remaining_mem] + [
                    k for k in remaining_mem if k not in preferred_mem
                ]
                regular.append([group, ordered_mem])
                regular.append(
                    [
                        "Text Encoder",
                        [
                            "train.cache_text_embeddings",
                            "train.max_text_tokens",
                            "train.text_cache_batch_size",
                            "train.caption_variations",
                            "train.caption_cache_path",
                            "train.compile_text_encoder",
                            "train.text_encoder_embedding_only",
                        ],
                    ]
                )
                continue
            if title == "Training" and group == "torch.compile":
                regular.append(
                    [
                        group,
                        [
                            k
                            for k in keys
                            if k
                            not in (
                                "train.compile_text_encoder",
                                "train.text_encoder_embedding_only",
                            )
                        ],
                    ]
                )
                continue
            if title == "Optimizer" and group == "Learning Rate Schedule":
                regular.append(
                    [
                        group,
                        [
                            *keys,
                            "schedule.d",
                            "schedule.global_d",
                            "schedule.local_d",
                            "schedule.weight_power",
                            "schedule.num_segments",
                            "resolution_schedule.restart_lr_each_stage",
                        ],
                    ]
                )
                continue
            if title == "Optimizer" and group == "REX / ReREX":
                continue
            if title == "Method" and group == "Adapter":
                regular.append(
                    [
                        "Training Mode / Adapter",
                        [
                            "adapter.kind",
                            "component_lr.adaln",
                            *[k for k in keys if k != "adapter.kind"],
                        ],
                    ]
                )
                continue
            if title == "Method" and group == "Full Finetuning":
                continue
            if title == "Method" and group == "Flow Matching":
                dual = [k for k in keys if k.startswith("flow.dual_timestep")]
                if dual:
                    experiments.append(["Dual timestep noising", dual])
                covered_flow = {"flow.flux_shift", "flow.cabal_shift", *dual}
                preferred = [
                    "flow.timestep_sample_method",
                    "flow.logit_mean",
                    "flow.sigmoid_scale",
                    "flow.normal_low_snr",
                    "flow.res_shift",
                    "flow.shift",
                    "flow.cabal_shift_offset",
                    "flow.moss_mu",
                    "flow.moss_std",
                    "flow.moss_cutoff",
                    "flow.moss_uniform_mix",
                    "flow.moss_p_full",
                    "flow.moss_steps",
                    "flow.phase_mapping",
                    "flow.use_ot",
                ]
                available = [k for k in keys if k not in covered_flow]
                ordered = [k for k in preferred if k in available] + [
                    k for k in available if k not in preferred
                ]
                regular.append([group, ordered])
                continue
            dual = [k for k in keys if k.startswith("flow.dual_timestep")]
            if dual:
                experiments.append(["Dual timestep noising", dual])
            regular.append([group, [k for k in keys if k not in dual]])
        pages.append([title, regular])
    pages.append(["Experimental", experiments])
    return dict(fields=fields, pages=pages, curriculumPreset=TRAINTRAIN_CURRICULUM)


def evaluate(
    flat,
    processes=1,
    show_experimental=False,
    latent_h=64,
    latent_w=64,
    *,
    ui_mode="expert",
):
    enabled = {k: True for k in SPEC}
    locked = {f"quant.{k}" for k in QUANT_PRESETS.get(flat.get("quant.preset"), {})}
    for key, rule in _RULES.items():
        try:
            enabled[key] = bool(rule(flat)) and key not in locked
        except (ValueError, TypeError):
            enabled[key] = True
    if flat.get("dataset.subsets"):
        enabled["dataset.path"] = enabled["dataset.num_repeats"] = enabled["dataset.target_images"] = enabled["dataset.mask_path"] = False
    try:
        ok, error = bridge.validate(flat)
        notes = bridge.advisories(flat, processes)
        summary = bridge.summarize(flat) if ok else "Review configuration"
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        ok, error, notes, summary = False, str(exc), [], "Review configuration"
    from .simple_mode import compat_advisories
    extra_notes = compat_advisories(flat, ui_mode=ui_mode)
    if extra_notes:
        notes = list(notes) + [n for n in extra_notes if n not in notes]
    preview = None
    curves = []
    preview_error = ""
    try:
        cfg = FlowConfig(
            **{
                k.removeprefix("flow."): v
                for k, v in flat.items()
                if k.startswith("flow.") and k.removeprefix("flow.") in SAMPLER_KEYS
            }
        )
        curves = resolution_distributions(cfg, flat)
        preview = asdict(distribution(cfg, latent_h, latent_w))
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as exc:
        preview = None
        preview_error = str(exc)
    stages = None
    if flat.get("resolution_schedule.enabled"):
        try:
            # The Electron batch editor preserves unfinished input (e.g. "1536=")
            # as text. Validation reports that draft; it is not a map we can index
            # by resolution yet. Keep state/save/stop usable while the user edits.
            batch_sizes = flat.get("train.batch_size")
            if not isinstance(batch_sizes, dict):
                raise ValueError("Stage preview requires per-tier batch sizes")
            unit = flat.get('resolution_schedule.unit', 'steps')
            budgets = ResolutionSchedule(
                enabled=True, stages=flat["resolution_schedule.stages"], unit=unit
            ).budgets(flat.get('train.epochs' if unit == 'epochs' else 'train.max_steps'))
            stages = [
                dict(
                    **{**stage, 'steps': budget if unit == 'steps' else None,
                       'epochs': budget if unit != 'steps' else None},
                    unit=unit,
                    effective_batch=(
                        int(batch_sizes[stage["resolution"]])
                        * processes
                        * flat.get("train.gradient_accumulation_steps", 1)
                    ),
                )
                for stage, budget in zip(flat["resolution_schedule.stages"], budgets)
            ]
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            pass
    block_lr_settings = {
        key: flat[f"block_lr.{key}"]
        for key in ("enabled", "ranges", "min_lr_mul")
        if flat.get(f"block_lr.{key}") is not None
    }
    block_count = block_count_for_family(flat.get("train.model_family"))
    try:
        block_lr_preview = dict(
            multipliers=BlockLRConfig(**block_lr_settings).expanded(block_count),
            error="",
        )
    except (ValueError, TypeError) as exc:
        block_lr_preview = dict(multipliers=None, error=str(exc))
    try:
        lr_schedule = lr_schedule_preview(flat)
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as exc:
        lr_schedule = dict(points=None, error=str(exc))
    experiments = show_experimental or flat.get("keymask.mode") in ("positive", "competitive") or any(
        flat.get(k)
        for k in (
            "self_flow.enabled",
            "flow.dual_timestep",
            "rti.enabled",
            "perceptual.enabled",
            "adversarial.enabled",
            "train.moss_checkpoint_inside_compile",
            "block_lr.enabled",
        )
    )
    windows_repair = sys.platform == "win32" and (
        flat.get("train.attention_backend") == "torch_varlen"
        or (
            flat.get("train.pack_resolutions")
            and flat.get("train.attention_backend") != "flash_attn_2"
        )
    )
    return dict(
        valid=ok,
        error=error,
        advisories=notes,
        summary=summary,
        enabled=enabled,
        experimental=bool(experiments),
        distribution=preview,
        resolutionDistributions=curves,
        timestepError=preview_error,
        stages=stages,
        blockLRPreview=block_lr_preview,
        lrSchedulePreview=lr_schedule,
        windowsRepair=bool(windows_repair),
    )
