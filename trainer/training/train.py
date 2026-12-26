"""Mage-Flow training: full finetuning and PEFT adapters, SDNQ, Accelerate and bucketed datasets."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import shutil
import sys
import time
import uuid
from dataclasses import replace, asdict
from itertools import islice, accumulate
from pathlib import Path

from .timing import TrainingTiming, utc_now

_SESSION_STARTED_AT = utc_now()
_SESSION_STARTED_COUNTER = time.perf_counter()

# Must precede `import torch`: the caching allocator parses this once, at first CUDA use.
# Bucketing hands the allocator a different tensor shape per bucket (55 of them on a two-tier
# texture run), which is the textbook way to fragment it -- measured 3.35 GB of reserved-but-
# unallocated on a shape-varying probe, versus 0.74 GB with expandable segments. That gap is the
# difference between fitting and OOM at the batch sizes this trainer targets on Linux.
# The pinned Windows wheel omits support. Preserve either explicit allocator env spelling.
from .allocator import configure_allocator
configure_allocator()

# Triton loads this lazily in compiler workers too. Rebuild corrupt group indexes
# without discarding healthy kernels or overriding a user's custom cache manager.
os.environ.setdefault("TRITON_CACHE_MANAGER",
                      "trainer.training.triton_cache:RecoveringFileCacheManager")

# SDNQ may initialize Triton while importing. Choose the Windows C launcher
# compiler before that happens; MSVC remains available for Inductor's C++ code.
from ..tools.windows_toolchain import configure_windows_triton_compiler
configure_windows_triton_compiler()

import torch
if torch.cuda.is_available():
    os.environ.setdefault("SDNQ_USE_OPENVINO_MM", "0")
from accelerate import Accelerator
from accelerate.utils import set_seed, DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import MageFlowDataset, BucketBatchSampler, collate, resume_caption_fields
from ..modeling.loader import model_load_kwargs, load_components, encode_prompts
from .config import Config, load_config
from .flow import flow_loss, hf_loss, load_flux2_bn_stats, prepare_training_flow_batch, effective_timesteps
from .optim import StageLRScheduler, build_optimizer, build_scheduler, estimate_optimizer_bytes
from .params import (
    apply_adapter,
    build_adapter_param_groups,
    build_param_groups,
    count_parameters,
)
from .preserve import ConceptPreserver
from .quant import (
    StreamingSDNQQuantizer,
    can_stream_quantize,
    quantize_module,
    quantized_layer_report,
    resolve_quantized_matmul,
    tokens_for_bucket,
    text_encoder_quant_config,
)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _peft_state_dict(module) -> dict[str, torch.Tensor]:
    """Adapter tensors only. `get_peft_model_state_dict` is not usable here because diffusers'
    `add_adapter` injects layers without wrapping the module in a PeftModel."""
    return {k: v for k, v in module.state_dict().items() if "lora_" in k or "lokr_" in k}


def _adapter_checkpoint_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extract trainable and adapter tensors only for lightweight LoRA full-state checkpoints."""
    trainable_names = {n for n, p in module.named_parameters() if p.requires_grad}
    out: dict[str, torch.Tensor] = {}
    for name, tensor in module.state_dict().items():
        if (
            name in trainable_names
            or "lora_" in name
            or "lokr_" in name
            or ".lycoris_adapter." in name
            or name.startswith("lycoris_adapter.")
            or "dora_scale" in name
        ):
            out[name] = tensor.detach().cpu().contiguous()
    return out


def _trim_host_memory() -> None:
    """Run Python GC and ask glibc to return freed arena pages to the OS on Linux."""
    import gc

    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _validate_gpu_precision_support(cfg: Config, device: torch.device | str) -> None:
    """Fail fast on pre-Ampere GPUs (e.g. Tesla T4 SM 7.5) when BF16 is requested."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return
    try:
        cap = torch.cuda.get_device_capability(dev)
    except Exception:
        return
    try:
        bf16_hw = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_hw = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16_hw = cap >= (8, 0)
    if cap >= (8, 0) and bf16_hw:
        return

    bf16_fields: list[str] = []
    if cfg.train.dtype == "bfloat16":
        bf16_fields.append("train.dtype = 'bfloat16'")
    if cfg.is_lora and cfg.adapter.dtype == "bfloat16":
        bf16_fields.append("adapter.dtype = 'bfloat16'")
    if cfg.train.compressed_adaln_dtype == "bfloat16":
        bf16_fields.append("train.compressed_adaln_dtype = 'bfloat16'")
    if cfg.self_flow.enabled and cfg.self_flow.ema_dtype == "bfloat16":
        bf16_fields.append("self_flow.ema_dtype = 'bfloat16'")
    if not bf16_fields:
        return

    try:
        gpu_name = str(torch.cuda.get_device_name(dev))
    except Exception:
        gpu_name = str(dev)
    sm_label = f"SM {cap[0]}.{cap[1]}"
    raise ValueError(
        f"Hardware BF16 is not supported on {gpu_name} ({sm_label}), but this config requests "
        f"BF16 via {', '.join(bf16_fields)}. "
        "For Turing / pre-Ampere GPUs (SM < 8.0), set train.dtype = 'float16', "
        "adapter.dtype = 'float32', and train.attention_backend = 'sdpa'."
    )


def _emit(obj, msg: str) -> None:
    """Print without tearing the progress bar.

    Module-level and `getattr`-guarded on purpose: `_prune_checkpoints` is exercised by the gate
    against a duck-typed stub that has no `bar`, and a bound method would make that stub carry
    display state it has nothing to do with.
    """
    if getattr(obj, "bar", None) is not None:
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def _fmt_duration(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


UNCONDITIONAL = " "


def substitute_empty(captions: list[str], filler: str = UNCONDITIONAL) -> list[str]:
    """Replace captions that would tokenize to nothing. See `Trainer._encode` for why."""
    return [c if c.strip() else filler for c in captions]


def require_cuda() -> None:
    """Refuse to start on CPU.

    Torch does not fail on a bad `CUDA_VISIBLE_DEVICES`; it reports zero devices, Accelerate falls
    back to gloo, and a 2B model trains on the CPU at roughly a thousandth of the speed while
    printing a completely normal-looking startup summary. That is the worst failure mode available
    -- it looks like it is working.

    Observed with `CUDA_VISIBLE_DEVICES=all`, which is not a device list. The message names the
    variable and its value because that is nearly always what is wrong.
    """
    import os

    if torch.cuda.is_available():
        return
    if os.environ.get("MAGE_FLOW_ALLOW_CPU"):
        print("WARNING: no CUDA device; continuing because MAGE_FLOW_ALLOW_CPU is set.", flush=True)
        return

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    detail = ""
    if cvd is not None:
        detail = (f"\nCUDA_VISIBLE_DEVICES is set to {cvd!r}. It must be a comma-separated list of "
                  f"device indices (e.g. '0' or '0,1'); anything else -- including 'all' and an "
                  f"empty string -- hides every GPU.")
    raise RuntimeError(
        "no CUDA device is visible, so this would train on the CPU." + detail +
        "\nSet MAGE_FLOW_ALLOW_CPU=1 to override."
    )


def _stabilize_compile_checkpoint_threads(cfg: Config, device: torch.device) -> bool:
    """Match main-thread num_threads to PyTorch's autograd worker (1) under compile + GC on CUDA.

    `accelerate launch` sets `OMP_NUM_THREADS=1`, but direct single-GPU CLI launches
    (`python -m trainer.training.train`) leave `torch.get_num_threads() > 1` on the main
    thread while PyTorch's C++ autograd worker runs checkpoint recomputation with 1 thread.
    Dynamo guards on `GLOBAL_STATE: num_threads`, forcing a backward recompile that can drop
    a saved tensor on `blocks[0]` (`x.requires_grad == False`) and raise `CheckpointError`.
    """
    if (
        cfg.train.compile
        and cfg.train.gradient_checkpointing
        and device.type == "cuda"
        and torch.get_num_threads() != 1
    ):
        torch.set_num_threads(1)
        return True
    return False


def _text_cache_batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _split_batch(batch: dict, num_splits: int) -> list[dict]:
    """Partition a collated regular or packed batch into `num_splits` non-empty sub-batches."""
    n = len(batch["captions"])
    if num_splits < 1 or n < num_splits:
        raise ValueError(f"Cannot split batch of size {n} into {num_splits} parts")
    base, rem = divmod(n, num_splits)
    bounds: list[tuple[int, int]] = []
    start = 0
    for i in range(num_splits):
        end = start + base + (1 if i < rem else 0)
        bounds.append((start, end))
        start = end
    parts: list[dict] = []
    for s, e in bounds:
        sub: dict = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                sub[k] = v[s:e]
            elif isinstance(v, list) and len(v) == n:
                sub[k] = v[s:e]
            else:
                sub[k] = v
        parts.append(sub)
    return parts


def _read_resume_seed(resume_from: str) -> int | None:
    """Read the original resolved seed from a checkpoint's state.json or safetensors metadata."""
    p = Path(resume_from)
    sf_path = None
    if p.is_file() and p.suffix == ".safetensors":
        sf_path = p
        p = p.with_name(p.stem.removesuffix("_te") + "-state")
    state_file = p / "state.json"
    if state_file.is_file():
        try:
            saved = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            saved = None
        if isinstance(saved, dict):
            seed = saved.get("seed")
            if type(seed) is int and 0 <= seed <= 2**32 - 1:
                return seed
    if sf_path is not None and sf_path.is_file():
        try:
            from safetensors import safe_open
            with safe_open(str(sf_path), framework="pt") as handle:
                raw_cfg = (handle.metadata() or {}).get("training_config")
            if raw_cfg:
                seed = json.loads(raw_cfg).get("train", {}).get("seed")
                if type(seed) is int and 0 <= seed <= 2**32 - 1:
                    return seed
        except Exception:
            pass
    return None


def resolve_training_seed(cfg: Config, accelerator=None) -> tuple[int, str]:
    """Resolve train.seed (-1 -> random in [0, 2**31 - 1], or saved seed on exact resume)."""
    seed = cfg.train.seed
    if seed != -1:
        return seed, "fixed"

    is_main = accelerator is None or accelerator.is_main_process
    payload: list = [None, None, None]
    if is_main:
        if cfg.train.resume_from and cfg.train.resume_mode == "exact":
            resumed = _read_resume_seed(cfg.train.resume_from)
            if resumed is not None:
                payload = [resumed, "resumed", None]
            else:
                p = Path(cfg.train.resume_from)
                state_dir = (
                    p.with_name(p.stem.removesuffix("_te") + "-state")
                    if p.is_file() and p.suffix == ".safetensors"
                    else p
                )
                if (state_dir / "state.json").is_file():
                    payload = [
                        None,
                        None,
                        (
                            "Exact resume with train.seed = -1 requires the original seed to be recorded "
                            "in state.json (or checkpoint metadata). Set train.seed to the original run's "
                            "seed, or use train.resume_mode = 'weights' for a new phase."
                        ),
                    ]
                else:
                    payload = [secrets.randbelow(2**31), "random", None]
        else:
            payload = [secrets.randbelow(2**31), "random", None]

    if accelerator is not None and accelerator.num_processes > 1:
        from accelerate.utils import broadcast_object_list
        broadcast_object_list(payload)
    if payload[2]:
        raise ValueError(payload[2])
    return int(payload[0]), str(payload[1])


class Trainer:
    def __init__(self, cfg: Config, config_path: str | Path | None = None):
        self.timing = TrainingTiming(_SESSION_STARTED_AT, _SESSION_STARTED_COUNTER)
        from .config import validate_model_options
        validate_model_options(cfg)
        from ..tools.windows_toolchain import prepare_windows_toolchain, check_windows_triton_compiler, check_windows_cpp_language
        prepare_windows_toolchain(required=bool(cfg.train.compile or cfg.train.compile_text_encoder))
        if cfg.train.compile or cfg.train.compile_text_encoder:
            check_windows_cpp_language(install_missing=True)
        check_windows_triton_compiler()
        require_cuda()
        self.cfg = cfg
        self.config_path = Path(config_path) if config_path else None
        self.dtype = _DTYPES[cfg.train.dtype]

        # `mixed_precision="no"` is explicit, not a default being restated. Left unset, Accelerate
        # reads `~/.cache/huggingface/accelerate/default_config.yaml`, and a `mixed_precision: bf16`
        # there silently wraps every forward in autocast -- but ONLY under `accelerate launch`, so
        # `python -m trainer.training.train` and the GUI (which always launches through accelerate)
        # would run different numerics from the same config file.
        #
        # Modules are already loaded in train.dtype. SDNQ supplies its own compiled
        # backward, and an extra autocast wrapper can give its inputs and grad_output
        # different dtypes. This previously failed on the first backward under
        # accelerate launch; explicit mixed_precision="no" keeps both launch paths aligned.
        # INT8 training uses quantized storage with BF16 logical weights/gradients when
        # train.dtype is BF16, plus FP32 intermediates in the optimizer and loss.
        #
        # Precision is `train.dtype`'s job. Making that the single control is what keeps the CLI
        # and the GUI running the same arithmetic.
        env_mp = os.environ.get("ACCELERATE_MIXED_PRECISION")
        if env_mp and env_mp.lower() != "no":
            print(f"note: ignoring mixed_precision={env_mp!r} from the accelerate environment; "
                  f"this trainer sets precision through train.dtype (={cfg.train.dtype}) and "
                  f"autocast breaks SDNQ's training-mode backward.", flush=True)
        need_unused = not (
            cfg.train.model_family in ("moss_image", "anima")
            and cfg.is_lora
            and not cfg.self_flow.enabled
        )
        self.accelerator = Accelerator(
            gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
            log_with=None,
            kwargs_handlers=[
                DistributedDataParallelKwargs(
                    find_unused_parameters=need_unused,
                    gradient_as_bucket_view=True,
                ),
                self._process_group_kwargs(),
            ],
            mixed_precision="no",
            dynamo_plugin=self._dynamo_plugin(),
        )
        self._validate_accelerator_state()
        _validate_gpu_precision_support(cfg, self.accelerator.device)
        _stabilize_compile_checkpoint_threads(cfg, self.accelerator.device)
        if (cfg.quant.mode == "training" or cfg.quant.backend == "convrot" or cfg.quant.frozen_matmul) and self.accelerator.num_processes > 1:
            from .distributed import configure_quantized_ddp
            self.accelerator.ddp_handler = configure_quantized_ddp(find_unused_parameters=need_unused)
        from .distributed import configure_moss_checkpoint_ddp
        configure_moss_checkpoint_ddp(cfg.train, self.accelerator.num_processes)
        from .attention_check import check_attention_backend
        check_attention_backend(cfg.train.attention_backend, self.accelerator.device, self.dtype)
        if self.accelerator.device.type == "cuda":
            from .custom_kernels import install_custom_kernels
            for rank in range(self.accelerator.num_processes):
                if self.accelerator.process_index == rank:
                    install_custom_kernels(
                        self.accelerator.device,
                        self.dtype,
                        model_family=cfg.train.model_family,
                        config=cfg,
                        rank=self.accelerator.process_index,
                        world_size=self.accelerator.num_processes,
                        printer=self.accelerator.print,
                    )
                if self.accelerator.num_processes > 1:
                    self.accelerator.wait_for_everyone()
        if self.dtype in (torch.bfloat16, torch.float16) and self.accelerator.device.type == "cuda":
            from .custom_kernels import is_builtin_disabled
            from .unlocked_fp32_linear import install_unlocked_fp32_linear
            for rank in range(self.accelerator.num_processes):
                if self.accelerator.process_index == rank and not is_builtin_disabled("unlocked_fp32_linear"):
                    install_unlocked_fp32_linear(
                        self.accelerator.device,
                        dtypes=(self.dtype,),
                        printer=self.accelerator.print,
                    )
                if self.accelerator.num_processes > 1:
                    self.accelerator.wait_for_everyone()
        from .int8_calibration import prepare as prepare_int8, prepare_training
        if cfg.quant.frozen_matmul and cfg.train.model_family == "anima":
            from sdnq.kernel_wrappers import use_contiguous_int8_mm
            from accelerate.utils import broadcast_object_list
            anima_shapes = sorted({
                (2048, 2048, use_contiguous_int8_mm),
                (2048, 1024, use_contiguous_int8_mm),
                (1024, 2048, use_contiguous_int8_mm),
                (8192, 2048, use_contiguous_int8_mm),
                (2048, 8192, use_contiguous_int8_mm),
                (256, 2048, use_contiguous_int8_mm),
                (2048, 256, use_contiguous_int8_mm),
                (6144, 256, use_contiguous_int8_mm),
                (256, 6144, use_contiguous_int8_mm),
            })
            for rank in range(self.accelerator.num_processes):
                error = [None]
                if self.accelerator.process_index == rank:
                    try:
                        prepare_int8(self.accelerator.device, anima_shapes, mode=cfg.quant.matmul_tuning)
                    except Exception as exc:
                        error[0] = f"INT8 calibration failed on rank {rank}: {exc}"
                broadcast_object_list(error, from_process=rank)
                if error[0]:
                    raise RuntimeError(error[0])
        else:
            prepare_training(cfg, self.accelerator)
        # Resolve -1 to a concrete seed on rank 0 and broadcast across ranks before
        # any RNG stream, dataset sampler, caption variation cache, or checkpoint metadata reads it.
        resolved_seed, self._seed_source = resolve_training_seed(cfg, self.accelerator)
        cfg.train.seed = resolved_seed
        if self._seed_source == "random":
            self.accelerator.print(f"Randomized train.seed=-1 -> {cfg.train.seed}")
        elif self._seed_source == "resumed":
            self.accelerator.print(f"Restored train.seed=-1 -> {cfg.train.seed} from resume state")
        # Rank-local global RNG still serves dropout and other model operations.
        # DDP synchronizes initial model/adapter weights. Flow draws use separate
        # streams below; stochastic optimizer updates use shared isolated RNG.
        set_seed(cfg.train.seed, device_specific=True)
        from .flow_rng import FlowRNG
        self.flow_rng = FlowRNG(cfg.train.seed, self.accelerator.process_index,
                                self.accelerator.num_processes, self.accelerator.device)

        self.out_dir = Path(cfg.train.output_dir) / cfg.train.run_name
        if cfg.train.resume_mode == "weights":
            from .adapter_loading import validate_new_phase_output
            from accelerate.utils import broadcast_object_list
            # Check once, before any rank creates the run/config. Otherwise a
            # slower rank can mistake rank zero's new files for an older run.
            error = [None]
            if self.accelerator.is_main_process:
                try:
                    validate_new_phase_output(cfg)
                except (ValueError, OSError) as exc:
                    error[0] = str(exc)
            broadcast_object_list(error)
            if error[0]:
                raise ValueError(error[0])
        if self.accelerator.is_main_process:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            # The config that produced these checkpoints, copied verbatim so its comments survive.
            # Checkpoints outlive the configs directory -- a file gets edited for the next
            # experiment and the run that produced a LoRA becomes unreconstructable. Copied rather
            # than re-serialised for exactly that reason: a round trip through the dataclasses
            # would emit the resolved values and drop every comment explaining them.
            if self.config_path and self.config_path.is_file():
                dest = self.out_dir / f"{cfg.train.run_name}.toml"
                if self.config_path.resolve() != dest.resolve():
                    shutil.copy2(self.config_path, dest)

        # None when no curriculum is configured, which is the default and is exactly today's
        # behaviour: `t_range=None` reaches the sampler and no range mapping happens at all.
        self.phase = None
        # NCCL has no Windows build, so torch falls back to gloo, which does not support the GPU
        # collectives DDP needs here. Caught with a sentence rather than left to surface as a
        # backend error from inside `accelerator.prepare`.
        if self.accelerator.num_processes > 1 and sys.platform == "win32":
            raise RuntimeError(
                f"multi-GPU training is not available on Windows: DDP requires NCCL, which is "
                f"Linux-only, and gloo cannot carry the GPU collectives. Got "
                f"{self.accelerator.num_processes} processes.\n"
                f"Run one process and pick a device with CUDA_VISIBLE_DEVICES=<index>."
            )
        # Refused rather than warned: a texture curriculum under DDP produced progressively
        # worsening anatomy in two runs, already worse than single-GPU at matched step 480. A
        # warning printed at startup scrolls away in the first few seconds of a 25-minute run,
        # which is exactly how those two were lost. Checked here rather than in `load_config`
        # because only the Accelerator knows the process count.
        if (self.accelerator.num_processes > 1
                and any(p.mode == "texture" for p in cfg.curriculum.phases)
                and not cfg.train.allow_multi_gpu_texture):
            raise ValueError(
                f"texture curricula are not supported on {self.accelerator.num_processes} "
                f"processes.\n\nTwo runs here degraded anatomy progressively against a single-GPU "
                f"run at MATCHED optimizer steps, so this is not the halved step count and more "
                f"epochs do not fix it. The cause is not identified -- ranks seeding identically "
                f"was found and fixed, but was never shown to be the mechanism.\n\n"
                f"Run on one process (CUDA_VISIBLE_DEVICES=<one gpu>, no accelerate launch), or "
                f"set train.allow_multi_gpu_texture = true to re-test deliberately against a "
                f"single-GPU control."
            )
        if cfg.optimizer.gradient_release and self.accelerator.num_processes != 1:
            raise ValueError("Optimi gradient release is single-GPU only. DDP can update "
                             "parameters before gradient synchronization; use the isolated "
                             "trainer.tools.probe_gradient_release diagnostic to investigate.")
        self._build_data()
        self._build_model()
        self._build_optimizer()
        self._prepare()
        self.grad_aligner = None
        if cfg.train.grad_align != "none":
            from .gradient_alignment import GradientAligner
            self.grad_aligner = GradientAligner(
                mode=cfg.train.grad_align,
                eta=cfg.train.grad_align_eta,
                inner_steps=cfg.train.grad_align_steps,
                targets=cfg.train.grad_align_targets,
                model=self.transformer,
                sync_grads=True,
            )
        self.riemann_loi_summary = None
        self.paired_texture = None
        if cfg.paired_texture.scale:
            from .paired_texture import PairedTextureLoss
            self.paired_texture = PairedTextureLoss(cfg.paired_texture)
        self.perceptual = None
        if cfg.perceptual.enabled:
            from .perceptual import DecodedPerceptualLoss
            self.perceptual = DecodedPerceptualLoss(cfg.train, cfg.perceptual, self.accelerator.device)
            if self.perceptual.eye_regions is not None:
                covered = sum(str(e.latent_path.resolve()) in self.perceptual.eye_regions
                              for e in self.dataset.entries)
                if not covered:
                    raise ValueError('No dataset latents match the eye annotation manifest')
                self.accelerator.print(f'eye regions {covered}/{len(self.dataset.entries)} samples annotated; '
                                       'remaining samples receive ordinary flow loss only')
            if cfg.perceptual.dedicated_low_noise:
                import random
                self.eye_order = [i for i,e in enumerate(self.dataset.entries)
                                  if str(e.latent_path.resolve()) in self.perceptual.eye_regions]
                random.Random(cfg.train.seed + 1000003).shuffle(self.eye_order)
                self.eye_micro = 0
        self.adversarial = None
        if cfg.adversarial.enabled:
            from .eye_adversarial import EyeAdversarialLoss
            self.adversarial = EyeAdversarialLoss(self.perceptual,cfg.adversarial,self.accelerator.device)
        self.self_flow_ema = None
        if cfg.self_flow.enabled:
            from .self_flow import AdapterEMA
            sf = cfg.self_flow
            self.self_flow_ema = AdapterEMA(self.accelerator.unwrap_model(self.transformer), 8,
                sf.ema_device, sf.decay, getattr(torch, sf.ema_dtype), sf.stochastic_rounding,
                full_finetune=True, adaln_fp32=sf.adaln_fp32)
            self.accelerator.register_for_checkpointing(self.self_flow_ema)
            self.accelerator.print(f'Self-Flow enabled: block 4 -> 8, EMA {sf.ema_dtype} on {sf.ema_device}, '
                                  f'FP32 AdaLN={sf.adaln_fp32}, storage {self.self_flow_ema.nbytes / 2**30:.2f} GiB')

        # Built after `_prepare` so it scales the adapter layers the prepared (DDP/compiled) model
        # actually runs, and encodes its prompts while the text encoder or text cache is ready.
        self.slider = None
        if cfg.slider.enabled:
            import gc
            from .slider import ConceptSlider
            self.slider = ConceptSlider(cfg.slider, self)
            # Slider steps only use the 3-4 fixed prompts encoded above; drop any uncached live
            # text encoder immediately so it does not stay resident in VRAM all run.
            if not cfg.train.cache_text_embeddings and getattr(self, "text_encoder", None) is not None:
                self.text_encoder = None
                if getattr(self, "components", None) is not None:
                    self.components.text_encoder = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.successful_updates = 0
        self.skipped_updates = 0
        self.consecutive_nonfinite = 0
        self.total_images_seen = 0
        self.total_supervised_tokens = 0.0
        self.global_step = 0
        self.start_epoch = 0
        self.resume_skip_batches = 0
        self._last_update_lrs = None
        self.fp16_loss_scale = 1024.0 if self.dtype == torch.float16 else 1.0
        self._fp16_growth_tracker = 0
        self._fp16_growth_interval = 200
        self._fp16_min_scale = 1.0
        self._fp16_max_scale = 65536.0
        if cfg.train.resume_from and cfg.train.resume_mode == "exact":
            self._resume(cfg.train.resume_from)
        elif cfg.is_lora and cfg.adapter.init == "riemann_loi":
            self._apply_riemann_loi()

    def _dynamo_plugin(self):
        # Regional compilation is managed explicitly by `transformer.configure_execution(...)`.
        # Returning an explicit disabled plugin prevents ACCELERATE_DYNAMO_BACKEND from silently
        # wrapping the model when train.compile is disabled (or double-compiling when enabled).
        from accelerate.utils import TorchDynamoPlugin
        return TorchDynamoPlugin(backend="no")

    def _validate_accelerator_state(self) -> None:
        cfg = self.cfg
        if self.accelerator.num_processes > 1 and torch.cuda.is_available():
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE", self.accelerator.num_processes))
            visible = torch.cuda.device_count()
            if visible < local_world:
                cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
                raise RuntimeError(
                    f"DDP launched {local_world} local processes but CUDA only sees {visible} GPU(s) "
                    f"(CUDA_VISIBLE_DEVICES={cvd!r}). Unset CUDA_VISIBLE_DEVICES (or list {local_world} "
                    f"distinct GPUs) for multi-GPU training, or launch with --num_processes 1 for single-GPU."
                )
        effective_accum = self.accelerator.gradient_accumulation_steps
        if effective_accum != cfg.train.gradient_accumulation_steps:
            raise RuntimeError(
                f"Accelerate resolved gradient_accumulation_steps={effective_accum}, which does "
                f"not match train.gradient_accumulation_steps={cfg.train.gradient_accumulation_steps}. "
                f"Unset ACCELERATE_GRADIENT_ACCUMULATION_STEPS or align your Accelerate config."
            )
        if (
            cfg.optimizer.gradient_release or cfg.optimizer.fused_optimizer_groups > 0
        ) and effective_accum != 1:
            raise RuntimeError(
                f"gradient_release / fused_optimizer_groups require effective "
                f"gradient_accumulation_steps=1, got {effective_accum}."
            )


    # ---------------------------------------------------------------- data

    def _build_data(self) -> None:
        cfg = self.cfg
        cfg.resolution_schedule.validate(cfg)
        dataset_cfg = cfg.dataset
        if cfg.slider.enabled:
            # Slider steps never read dataset captions, so uncaptioned latents and stale caption
            # modes (including MOSS JSON/bbox sidecars) must not trigger dataset caption loading.
            from ..data.caption import CaptionConfig
            dataset_cfg = replace(dataset_cfg, allow_missing_captions=True, caption=CaptionConfig())
        from ..data.moss_captions import layout_options
        options = layout_options(cfg)
        self.keymask_matcher = None
        if cfg.keymask.enabled:
            options["keymasks"] = True
        self.dataset = MageFlowDataset(
            dataset_cfg,
            caption_seed=cfg.train.seed,
            model_family=cfg.train.model_family,
            **options,
        )
        if cfg.keymask.enabled:
            from ..data.keymasks import PhraseMatcher
            count = sum(bool(entry.keymasks) for entry in self.dataset.entries)
            self.accelerator.print(
                f"keymask  {cfg.keymask.mode}, blocks {cfg.keymask.selected_blocks}, "
                f"{count}/{len(self.dataset.entries)} entries with spatial targets"
            )
            if count:
                self.keymask_matcher = PhraseMatcher.from_train(cfg.train)
        from ..data.cache_provenance import validate_dataset_caches
        validate_dataset_caches(self.dataset, cfg.train, cfg.dataset.cache_validation)
        from ..data.packed import NativeResolutionBatchSampler, TokenBudgetBatchSampler, collate_native
        if cfg.resolution_schedule.enabled:
            from ..data.staged import StagedBatchSampler
            self.sampler = StagedBatchSampler(
                self.dataset, cfg.train.batch_size, cfg.resolution_schedule,
                cfg.train.epochs if cfg.resolution_schedule.epoch_based else cfg.train.max_steps,
                seed=cfg.train.seed, rank=self.accelerator.process_index,
                world=self.accelerator.num_processes, accumulation=cfg.train.gradient_accumulation_steps)
            self.stage_index = -1
            self.stage_cursor = 0
            self.stage_epoch = 0
            self.stage_images = [0] * len(cfg.resolution_schedule.stages)
            self.stage_attempts = [0] * len(cfg.resolution_schedule.stages)
            self.loader = None
            self.total_steps = sum(self.sampler.budgets)
            self.steps_per_epoch = self.total_batches = 0
        else:
            if cfg.train.pack_resolutions and cfg.train.pack_mode == "tokens":
                self.sampler = TokenBudgetBatchSampler(
                    self.dataset,
                    token_budget=cfg.train.pack_token_budget,
                    max_text_tokens=cfg.train.max_text_tokens,
                    shuffle=True,
                    drop_last=False,
                    seed=cfg.train.seed,
                    ddp_group_size=max(2, self.accelerator.num_processes),
                )
            else:
                sampler_cls = NativeResolutionBatchSampler if cfg.train.pack_resolutions else BucketBatchSampler
                self.sampler = sampler_cls(
                    self.dataset,
                    batch_size=cfg.train.batch_size,
                    shuffle=True,
                    drop_last=False,
                    seed=cfg.train.seed,
                )
            self.loader = DataLoader(
                self.dataset,
                batch_sampler=self.sampler,
                collate_fn=collate_native if cfg.train.pack_resolutions else collate,
                num_workers=cfg.train.num_workers,
                pin_memory=True,
                # `batch_sampler.__iter__()` always executes in the main process and encodes
                # epoch in each yielded index tuple, so workers can stay resident across epochs.
                persistent_workers=cfg.train.num_workers > 0,
                # Always isolate DataLoader worker seeding from global CPU RNG so mid-epoch
                # resume never shifts PEFT LoKr dropout or other CPU random draws.
                generator=torch.Generator().manual_seed(cfg.train.seed),
            )

            if cfg.curriculum:
                # Attach curriculum/texture before measuring sampler lengths so
                # texture_ok bucket splitting and oversize="skip" filtering are active.
                self.sampler.set_curriculum(
                    cfg.curriculum, cfg.train.epochs, cfg.dataset.texture,
                    total_steps=cfg.train.max_steps,
                    gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
                    num_processes=self.accelerator.num_processes,
                )

            # `self.sampler` is unsharded; Accelerate's BatchSamplerShard splits it across ranks and
            # pads with even_batches, so each rank sees ceil(total / num_processes) batches. The
            # trailing partial accumulation group still steps (end_of_dataloader sync), hence ceil()
            # again -- nothing is dropped.
            has_skip_texture = bool(
                cfg.curriculum
                and any(getattr(p, "mode", "fullres") == "texture" for p in cfg.curriculum.phases)
                and getattr(cfg.dataset.texture, "oversize", "pad") == "skip"
            )
            variable_epoch_steps = (
                getattr(self.dataset, "weighted", False)
                or (cfg.train.pack_resolutions and cfg.train.pack_mode == "tokens")
                or has_skip_texture
            )

            def _measure_horizon() -> None:
                self.sampler.set_epoch(0)
                total_batches = len(self.sampler)
                per_rank = math.ceil(total_batches / self.accelerator.num_processes)
                steps_per_epoch = math.ceil(per_rank / cfg.train.gradient_accumulation_steps)
                self.total_batches = total_batches
                self.steps_per_epoch = steps_per_epoch
                self.total_steps = cfg.train.max_steps or steps_per_epoch * cfg.train.epochs
                if variable_epoch_steps:
                    self.epoch_steps = []
                    for epoch in range(cfg.train.epochs):
                        self.sampler.set_epoch(epoch)
                        self.epoch_steps.append(
                            math.ceil(
                                math.ceil(len(self.sampler) / self.accelerator.num_processes)
                                / cfg.train.gradient_accumulation_steps
                            )
                        )
                    self.sampler.set_epoch(0)
                    self.sampler.epoch_step_offsets = [0] + list(accumulate(self.epoch_steps))[:-1]
                    self.total_steps = cfg.train.max_steps or sum(self.epoch_steps)

            _measure_horizon()
            if cfg.curriculum:
                self.sampler.set_curriculum(
                    cfg.curriculum, cfg.train.epochs, cfg.dataset.texture,
                    total_steps=self.total_steps,
                    gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
                    num_processes=self.accelerator.num_processes,
                )
                if has_skip_texture:
                    _measure_horizon()
                    self.sampler.set_curriculum(
                        cfg.curriculum, cfg.train.epochs, cfg.dataset.texture,
                        total_steps=self.total_steps,
                        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
                        num_processes=self.accelerator.num_processes,
                    )

        self.data_epoch = self.data_cursor = 0
        self.sampling_identity = None
        if not cfg.resolution_schedule.enabled:
            self.sampling_identity = self._compute_sampling_identity()
        elif cfg.keymask.enabled:
            self.sampler.identity = self._with_keymask_identity(self.sampler.identity)

        # Progress display. The bar is main-process-only: under DDP every rank runs this loop, and
        # N ranks writing \r to the same terminal is unreadable.
        mode = cfg.train.progress
        if mode == "auto":
            mode = "bar" if sys.stdout.isatty() else "plain"
        self.progress_mode = mode if self.accelerator.is_main_process else "off"
        self.bar: tqdm | None = None
        # (wall clock, global_step) taken *after* the first step of the run, so the ETA average
        # excludes torch.compile and the first dataloader fork -- both one-off costs that would
        # otherwise inflate every estimate for the rest of the run.
        self._eta_anchor: tuple[float, int] | None = None

    @staticmethod
    def _mask_fingerprint(mask: torch.Tensor | None):
        if mask is None:
            return None
        import hashlib
        arr = mask.detach().to(device="cpu", dtype=torch.float32).contiguous()
        return (list(arr.shape), hashlib.sha256(arr.numpy().tobytes()).hexdigest())

    def _compute_sampling_identity(self) -> str:
        import hashlib
        cfg = self.cfg
        encode_live = bool(getattr(self.dataset, "encode_on_the_fly", False))
        entries = []
        for e in self.dataset.entries:
            data_file = e.path if encode_live else e.latent_path
            st = data_file.stat()
            entries.append((
                str(e.latent_path.resolve()),
                e.bucket,
                e.resolution,
                getattr(e, "texture_ok", True),
                *resume_caption_fields(e),
                st.st_size,
                st.st_mtime_ns,
                self._mask_fingerprint(getattr(e, "mask", None)),
            ))
        payload = dict(
            version=3,
            dataset=asdict(cfg.dataset),
            entries=entries,
            batch=cfg.train.batch_size,
            world=self.accelerator.num_processes,
            accumulation=cfg.train.gradient_accumulation_steps,
            seed=cfg.train.seed,
            epochs=cfg.train.epochs,
            max_steps=cfg.train.max_steps,
            pack_resolutions=bool(cfg.train.pack_resolutions),
            pack_mode=cfg.train.pack_mode,
            pack_token_budget=(
                cfg.train.pack_token_budget
                if cfg.train.pack_resolutions and cfg.train.pack_mode == "tokens"
                else None
            ),
            max_text_tokens=cfg.train.max_text_tokens,
            curriculum=[asdict(p) for p in cfg.curriculum.phases] if getattr(cfg, "curriculum", None) else [],
        )
        identity = hashlib.sha256(json.dumps(payload, sort_keys=True, default=sorted).encode()).hexdigest()
        if getattr(cfg, "keymask", None) and cfg.keymask.enabled:
            return self._with_keymask_identity(identity)
        return identity

    def _with_keymask_identity(self, identity):
        import hashlib
        config = self.cfg.keymask
        digest = hashlib.sha256(identity.encode())
        digest.update(json.dumps((asdict(config), config.selected_blocks), sort_keys=True).encode())
        for entry in self.dataset.entries:
            targets = {name: self._mask_fingerprint(mask) for name, mask in (entry.keymasks or {}).items()}
            digest.update(json.dumps(targets, sort_keys=True).encode())
        return digest.hexdigest()

    def _hf_loss_kwargs(self, channels: int) -> dict:
        kwargs = dict(self.cfg.flow.hf_gate_kwargs())
        if getattr(self, "hf_unpack_2x2", False) and channels % 4 == 0:
            kwargs["unpack_2x2"] = True
            bn = getattr(self, "hf_flux2_bn", None)
            if bn is not None and bn[0].numel() == channels:
                kwargs["flux2_bn"] = bn
        return kwargs

    # --------------------------------------------------------------- model

    def _build_model(self) -> None:
        cfg = self.cfg
        self.source_checkpoint = None
        if self.accelerator.is_main_process:
            from ..modeling.checkpoint_metadata import checkpoint_identity
            if cfg.train.transformer_path:
                source = cfg.train.transformer_path
            elif cfg.train.model_family == "anima" and Path(cfg.train.model_path).is_file():
                source = Path(cfg.train.model_path)
            else:
                source = Path(cfg.train.model_path) / ('model.safetensors' if cfg.train.model_family == 'flux3' else 'transformer')
            self.accelerator.print(f"Hashing source transformer: {source}")
            self.source_checkpoint = checkpoint_identity(source)
            if cfg.train.model_family == "anima" and isinstance(self.source_checkpoint, dict):
                self.source_checkpoint["model_type"] = "anima"
        self.text_cache = None
        if cfg.train.cache_text_embeddings:
            # Keep text encoding from consuming the training Torch RNG stream.
            # This does not promise bitwise determinism of compiled CUDA kernels.
            fork_devices = [self.accelerator.device] if self.accelerator.device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices):
                self._build_text_cache()
        needs_te = not cfg.train.cache_text_embeddings
        # Normally latents are cached and the VAE is 243MB of dead weight. Under
        # `dataset.source = "encode"` it is the whole point: pixels arrive per step and have to be
        # encoded before anything else can happen.
        needs_vae = cfg.dataset.source == "encode"

        stream_tf_factory, stream_te_factory = self._streaming_quant_factories(
            include_transformer=True,
            include_text_encoder=needs_te,
        )
        self.components = load_components(
            cfg.train.model_path,
            dtype=self.dtype,
            **model_load_kwargs(cfg.train),
            load_text_encoder=needs_te,
            load_vae=needs_vae,
            load_tokenizers=needs_te,
            transformer_quant_factory=stream_tf_factory,
            text_encoder_quant_factory=stream_te_factory,
        )
        self.transformer = self.components.transformer
        self.text_encoder = self.components.text_encoder

        # Cached and live encoding share the same VAE path.
        self.latent_encoder = None
        if needs_vae:
            from ..data.cache import LatentCacher
            vae_dtype = (
                torch.float32
                if (cfg.train.model_family in ("flux3", "moss_image", "anima") or self.dtype == torch.float16)
                else self.dtype
            )
            self.latent_encoder = LatentCacher(
                self.components.vae,
                device=self.accelerator.device,
                dtype=vae_dtype,
                flux2_vae=cfg.train.flux2_vae,
                model_family=cfg.train.model_family,
            )
            self.components.vae.requires_grad_(False)

        self._flow_patch_size = int(getattr(self.transformer, "patch_size", 1))
        self._anima_train_llm_adapter = (
            cfg.train.model_family == "anima"
            and bool(cfg.adapter.anima_train_llm_adapter)
        )

        # The hf loss tokenizes exactly as the model patchifies, so the patch size is read off the
        # model rather than configured -- a mismatch would weight the wrong spatial extent.
        # patch_size is (T, H, W); T is 1 for images and the spatial dims are square.
        self.hf_patch = None
        self.hf_unpack_2x2 = False
        self.hf_flux2_bn = None
        if cfg.flow.hf_scale > 0.0:
            ph = pw = self.transformer.patch_size
            if ph != pw:
                raise ValueError(f"hf loss assumes a square patch, got {ph}x{pw}")
            self.hf_patch = ph
            self.hf_unpack_2x2 = bool(cfg.train.model_family == "moss_image" or cfg.train.flux2_vae)
            if self.hf_unpack_2x2:
                bn_stats = None
                if self.components.vae is not None:
                    bn_stats = load_flux2_bn_stats(self.components.vae)
                if bn_stats is None:
                    bn_source = cfg.train.vae_path or cfg.train.model_path
                    if bn_source:
                        bn_stats = load_flux2_bn_stats(bn_source)
                if bn_stats is not None:
                    mean, var, eps = bn_stats
                    self.hf_flux2_bn = (
                        mean.to(device=self.accelerator.device, dtype=torch.float32),
                        var.to(device=self.accelerator.device, dtype=torch.float32),
                        float(eps),
                    )

        if cfg.rti.enabled:
            self.rti_interface = self.transformer.configure_rti(
                cfg.rti.dense_prefix_blocks, cfg.rti.dense_suffix_blocks, cfg.rti.size_buckets)
            self.rti_budget = cfg.rti.schedule()
            self.keep_fraction, self.rti_phase = self.rti_budget.resolve(0)
        else:
            self.rti_interface = self.rti_budget = None
            self.keep_fraction, self.rti_phase = 1.0, None
        self._quantize()

        self.adapter_initialization = None
        if cfg.is_lora:
            apply_adapter(
                self.transformer, cfg.adapter
            )
            if cfg.train.resume_mode == "weights":
                from .adapter_loading import load_adapter_weights
                self.adapter_initialization = load_adapter_weights(self.transformer, cfg.train.resume_from)
                self.accelerator.print(
                    f"Loaded adapter weights from {cfg.train.resume_from}; base unchanged. "
                    "Starting a new phase at step 0 with fresh optimizer, schedule and RNG.")
            self.param_report = build_adapter_param_groups(
                self.transformer,
                cfg.component_lr,
                default_lr=cfg.optimizer.lr,
                weight_decay=cfg.optimizer.weight_decay,
                block_lr=cfg.block_lr,
                loraplus_lr_ratio=cfg.adapter.loraplus_lr_ratio,
            )
            groups = self.param_report.groups
        else:
            self.param_report = build_param_groups(
                self.transformer,
                cfg.component_lr,
                default_lr=cfg.optimizer.lr,
                weight_decay=cfg.optimizer.weight_decay,
                block_lr=cfg.block_lr,
                freeze_llm_adapter=not self._anima_train_llm_adapter,
            )
            groups = self.param_report.groups
            if self.text_encoder is not None:
                self.text_encoder.requires_grad_(False)

        from .custom_kernels import apply_custom_kernel_model_hooks
        apply_custom_kernel_model_hooks(
            self.transformer,
            self.text_encoder,
            device=self.accelerator.device,
            printer=self.accelerator.print,
        )

        self.transformer.configure_execution(
            cfg.train.gradient_checkpointing, cfg.train.checkpoint_blocks,
            cfg.train.compile, cfg.train.compile_dynamic, cfg.train.attention_backend,
            activation_offload=cfg.train.activation_offload,
            activation_offload_budget_mb=cfg.train.activation_offload_budget_mb,
            activation_offload_pin_memory=cfg.train.activation_offload_pin_memory,
            activation_offload_prefetch=cfg.train.activation_offload_prefetch,
            **({"moss_checkpoint_inside_compile": cfg.train.moss_checkpoint_inside_compile}
               if cfg.train.model_family == "moss_image" else {}))
        self.groups = groups
        if cfg.self_flow.enabled:
            from types import MethodType
            from .self_flow import distributed_probe_forward
            if len(self.transformer.transformer_blocks) < 8:
                raise ValueError('Self-Flow requires at least eight transformer blocks')
            d = self.transformer.inner_dim
            self.transformer.self_flow_projector = torch.nn.Sequential(
                torch.nn.Linear(d, 2*d), torch.nn.SiLU(), torch.nn.Linear(2*d, d)
            ).to(device=self.accelerator.device, dtype=self.dtype)
            self.groups.append(dict(params=list(self.transformer.self_flow_projector.parameters()),
                                    lr=cfg.optimizer.lr, weight_decay=0.0))
            self.transformer._probe_original_forward = self.transformer.forward
            self.transformer.forward = MethodType(distributed_probe_forward, self.transformer)

        # The reference is "this model with the adapter switched off", which only exists when there
        # is an adapter to switch off. A full finetune has no frozen copy to compare against, and
        # holding one would double the trunk's memory.
        self._micro = 0
        self.last_preserve = None
        self.preserver = None
        if cfg.preserve.enabled:
            if not cfg.is_lora:
                raise ValueError(
                    "[preserve] needs an adapter to disable for its reference pass, but "
                    "adapter.kind = 'none'. Concept preservation is not available for full "
                    "finetunes."
                )
            self.preserver = ConceptPreserver(cfg.preserve, self)

    def _streaming_quant_factories(
        self,
        *,
        include_transformer: bool,
        include_text_encoder: bool,
        text_encoder_dtype: torch.dtype | None = None,
        offload_text_encoder: bool | None = None,
    ):
        """Build per-layer streaming SDNQ quantizers for eligible frozen storage-only runs.

        Quantizing weights on the fly as they stream from safetensors keeps peak CPU RAM
        near ~1 GB instead of materializing the full unquantized checkpoint in system RAM
        (crucial for 12.7 GB Colab T4 runtimes).
        """
        qcfg = self.cfg.quant
        device = self.accelerator.device
        tf_factory = None
        if include_transformer and qcfg.mode != "none":
            tokens = [
                tokens_for_bucket(b)
                for b, idx in self.sampler.bucket_indices.items()
                for _ in idx
            ]
            use_qmm = resolve_quantized_matmul(qcfg, tokens)
            if can_stream_quantize(qcfg, use_qmm, rti_enabled=self.cfg.rti.enabled):
                tf_factory = lambda mod: StreamingSDNQQuantizer(mod, qcfg, device, self.dtype)

        te_factory = None
        if include_text_encoder:
            te_cfg = text_encoder_quant_config(qcfg)
            if can_stream_quantize(te_cfg, False):
                te_dt = text_encoder_dtype if text_encoder_dtype is not None else self.dtype
                te_offload = (
                    bool(self.cfg.train.offload_text_encoder and not self.cfg.train.cache_text_embeddings)
                    if offload_text_encoder is None
                    else bool(offload_text_encoder)
                )
                te_factory = lambda mod: StreamingSDNQQuantizer(
                    mod, te_cfg, device, te_dt, offload_to_cpu=te_offload
                )
        return tf_factory, te_factory

    def _quantize(self) -> None:
        """Quantize before adapters are injected, so LoRA layers wrap quantized bases rather than
        being quantized themselves."""
        qcfg = self.cfg.quant
        device = self.accelerator.device
        te_cfg = text_encoder_quant_config(qcfg)
        if te_cfg is not None and self.text_encoder is not None:
            self.text_encoder = quantize_module(self.text_encoder, te_cfg, device, self.dtype, False)
            self.components.text_encoder = self.text_encoder
        if qcfg.mode == "none":
            self.quant_info = None
            return

        device = self.accelerator.device
        # One token count per sample, so `auto` weights buckets by how much of the run they are,
        # not by which is biggest. Under a multi-resolution ladder those differ sharply.
        tokens = [
            tokens_for_bucket(b)
            for b, idx in self.sampler.bucket_indices.items()
            for _ in idx
        ]
        max_tokens = max(tokens)
        use_qmm = resolve_quantized_matmul(qcfg, tokens)

        # The crossover only governs frozen weights, so a straddle warning in training mode would
        # point at a threshold that no longer decides anything.
        self.transformer = quantize_module(self.transformer, qcfg, device, self.dtype, use_qmm)
        nq, ntotal, _ = quantized_layer_report(self.transformer)
        wmean = sum(t * t for t in tokens) / sum(tokens)
        self.quant_info = (nq, ntotal, use_qmm, max_tokens, wmean)

    def _all_modules_params(self):
        for m in (self.transformer, self.text_encoder):
            if m is not None:
                yield from m.parameters()

    # ----------------------------------------------------------- optimizer

    def _build_optimizer(self) -> None:
        cfg = self.cfg
        transformer = getattr(self, "transformer", None)
        param_order = (
            list(transformer.parameters())
            if transformer is not None
            else None
        )
        self.optimizer = build_optimizer(
            self.groups,
            cfg.optimizer,
            param_order=param_order,
            model=transformer,
        )
        # Accelerate's scheduler wrapper advances the inner scheduler `num_processes` times per
        # `step()` call (accelerate/scheduler.py: it assumes the dataloader batch was multiplied by
        # world size). Our horizon is counted in optimizer steps, so without this the schedule
        # burns through `num_processes`x too fast -- on 2 GPUs a cosine decay reached its floor at
        # the halfway point and trained the rest of the run at lr 0.
        scale = self.accelerator.num_processes
        if cfg.resolution_schedule.enabled and cfg.resolution_schedule.restart_lr_each_stage:
            self.stage_lr_scheduler = StageLRScheduler(self.optimizer, cfg.schedule, self.sampler.budgets, scale)
            self.scheduler = self.stage_lr_scheduler
        else:
            self.scheduler = build_scheduler(self.optimizer, cfg.schedule, self.total_steps, ticks_per_update=scale)

    def _prepare(self):
        raw_optimizer = self.optimizer
        if (self.cfg.quant.mode == "training" or self.cfg.quant.backend == "convrot" or self.cfg.quant.frozen_matmul) and self.accelerator.num_processes > 1:
            from .distributed import sync_quantized_model
            sync_quantized_model(self.transformer)
        if self.text_encoder is not None:
            device = "cpu" if self.cfg.train.offload_text_encoder else self.accelerator.device
            self.text_encoder.to(device).eval()
            if self.cfg.train.compile_text_encoder:
                language_model = self.text_encoder.model.language_model
                for block in language_model.layers:
                    block.compile(dynamic=True)
                self.accelerator.print("Loaded Text Encoder: compiled decoder blocks (dynamic=True); first encoding includes compile time")
            if self.cfg.train.text_encoder_embedding_only:
                self.accelerator.print("Loaded Text Encoder: embedding-only output; first encoding verifies wrapper equivalence")
        fused_groups = self.cfg.optimizer.fused_optimizer_groups > 0
        manual_align_ddp = self.cfg.train.grad_align != "none" and not fused_groups
        self._manual_grad_sync_ddp = manual_align_ddp and self.accelerator.num_processes > 1
        if (fused_groups or manual_align_ddp) and self.accelerator.num_processes > 1:
            # Skip PyTorch DDP wrapping: DDP allocates persistent flat gradient buckets (~2 bytes
            # per trainable parameter, ~4.2 GiB on 2B full-FT) even under no_sync(). Both
            # FusedOptimizerGroups and GradientAligner (T³/Nexus) sync gradients explicitly in
            # bounded chunks, so DDP buckets are pure dead VRAM.
            from .distributed import sync_quantized_model

            self.transformer = self.accelerator.prepare_model(self.transformer, evaluation_mode=True)
            sync_quantized_model(self._unwrap(self.transformer))
            if self.cfg.resolution_schedule.enabled:
                self.optimizer, self.scheduler = self.accelerator.prepare(
                    self.optimizer, self.scheduler)
            else:
                self.optimizer, self.scheduler, self.loader = self.accelerator.prepare(
                    self.optimizer, self.scheduler, self.loader)
        elif self.cfg.resolution_schedule.enabled:
            # Staged batches are already sharded. The epoch loader supplies final
            # partial-group sync; Accelerate must not shard or pad them again.
            self.transformer, self.optimizer, self.scheduler = self.accelerator.prepare(
                self.transformer, self.optimizer, self.scheduler)
        else:
            self.transformer, self.optimizer, self.scheduler, self.loader = self.accelerator.prepare(
                self.transformer, self.optimizer, self.scheduler, self.loader)
        if self.cfg.optimizer.gradient_release:
            from .optim import enable_gradient_release
            self._gradient_release_holder = enable_gradient_release(
                raw_optimizer, self.accelerator.num_processes)
        elif fused_groups:
            raw_optimizer.enable_hooks(
                world_size=self.accelerator.num_processes,
                device=self.accelerator.device,
                seed=self.cfg.train.seed,
            )
            self._fused_optimizer = raw_optimizer
        self._register_lora_state_hooks()
        _trim_host_memory()

    def _register_lora_state_hooks(self) -> None:
        """Store only compact adapter tensors (not frozen base weights) in LoRA full-state checkpoints."""
        cfg = self.cfg
        if not cfg.is_lora:
            return
        # Unquantized base-compensated LOI mutates base weights at step 0, so keep full model state there.
        base_modified_by_loi = (
            cfg.adapter.init == "riemann_loi"
            and not cfg.optimizer.riemann_loi_zero_offset
            and cfg.quant.mode != "frozen"
        )
        if base_modified_by_loi:
            return
        acc = getattr(self, "accelerator", None)
        if acc is None or not (
            hasattr(acc, "register_save_state_pre_hook")
            and hasattr(acc, "register_load_state_pre_hook")
        ):
            return

        def _save_lora_state_hook(models, weights, output_dir):
            from safetensors.torch import save_file

            target = self._unwrap(self.transformer)
            matched_idx = None
            for idx, m in enumerate(models):
                if self._unwrap(m) is target:
                    matched_idx = idx
                    break
            if matched_idx is None:
                return
            if matched_idx < len(weights):
                weights.pop(matched_idx)
            if acc.is_main_process:
                adapter_state = _adapter_checkpoint_state_dict(target)
                save_file(
                    adapter_state,
                    str(Path(output_dir) / "adapter_state.safetensors"),
                    metadata={"format": "bluflow_adapter_state_v1"},
                )

        def _load_lora_state_hook(models, input_dir):
            from safetensors.torch import load_file

            adapter_path = Path(input_dir) / "adapter_state.safetensors"
            if not adapter_path.is_file():
                # Legacy full-state checkpoint without adapter_state.safetensors:
                # fall back seamlessly to Accelerate's default model loading.
                return
            target = self._unwrap(self.transformer)
            matched_idx = None
            for idx, m in enumerate(models):
                if self._unwrap(m) is target:
                    matched_idx = idx
                    break
            if matched_idx is None:
                return
            state = load_file(str(adapter_path), device="cpu")
            incompatible = target.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(
                    f"Unexpected keys in lightweight adapter resume state {adapter_path}: "
                    f"{incompatible.unexpected_keys[:6]}"
                )
            expected_keys = set(_adapter_checkpoint_state_dict(target).keys())
            missing_adapter = sorted(expected_keys - set(state.keys()))
            if missing_adapter:
                raise ValueError(
                    f"Lightweight adapter resume state {adapter_path} is missing adapter tensor(s): "
                    f"{missing_adapter[:6]}"
                )
            models.pop(matched_idx)

        acc.register_save_state_pre_hook(_save_lora_state_hook)
        acc.register_load_state_pre_hook(_load_lora_state_hook)

    def _apply_riemann_loi(self) -> None:
        """Apply Section 5 Locally Optimal Initialization (LOI) from calibration batches."""
        from .flow_rng import FlowRNG
        from .riemannion import apply_riemann_loi

        cfg = self.cfg
        acc = self.accelerator
        n_batches = int(cfg.optimizer.riemann_loi_batches)
        zero_offset = bool(cfg.optimizer.riemann_loi_zero_offset) or (cfg.quant.mode == "frozen")

        unwrapped = self._unwrap(self.transformer)
        saved_block_forward = getattr(unwrapped, "block_forward", None)
        saved_compiled_main = getattr(unwrapped, "_compiled_main_blocks", None)
        saved_checkpoint_blocks = getattr(unwrapped, "checkpoint_blocks", None)
        if saved_block_forward is not None:
            for attr in ("blocks", "layers"):
                seq = getattr(unwrapped, attr, None)
                if seq is not None and len(seq) > 0:
                    unwrapped.block_forward = type(seq[0]).forward
                    if saved_compiled_main is not None:
                        unwrapped._compiled_main_blocks = False
                    break
            else:
                orig_fn = getattr(saved_block_forward, "_orig_mod", None)
                if orig_fn is not None:
                    unwrapped.block_forward = orig_fn
        if cfg.train.gradient_checkpointing and isinstance(saved_checkpoint_blocks, set):
            for attr in ("blocks", "layers", "transformer_blocks"):
                seq = getattr(unwrapped, attr, None)
                if seq is not None and len(seq) > 0:
                    unwrapped.checkpoint_blocks = set(range(len(seq)))
                    break

        saved_flow_rng = self.flow_rng
        saved_last_step_weight = getattr(self, "_last_step_weight", None)
        fork_devices = [acc.device] if acc.device.type == "cuda" else []
        loi_loss_scale = 1024.0 if self.dtype == torch.float16 else 1.0
        align_splits = (
            (2 if cfg.train.grad_align == "t3" else int(cfg.train.grad_align_steps))
            if (cfg.train.grad_align != "none" and cfg.train.gradient_accumulation_steps == 1)
            else 1
        )
        token_packing = bool(cfg.train.pack_resolutions and cfg.train.pack_mode == "tokens")

        def _calib_backward(batch: dict) -> None:
            if align_splits <= 1 or len(batch["captions"]) < align_splits:
                self._last_step_weight = None
                loss, _ = self._step(batch)
                (loss * loi_loss_scale if loi_loss_scale != 1.0 else loss).backward()
                return
            subs = _split_batch(batch, align_splits)
            if token_packing:
                sub_weights: list[float] = []
                for sub in subs:
                    if sub.get("mask") is not None:
                        sub_weights.append(
                            sum(float(m.clamp(min=0.0).sum().item()) for m in sub["mask"])
                        )
                    elif "latents" in sub:
                        sub_weights.append(
                            float(sum(x.shape[-2] * x.shape[-1] for x in sub["latents"]))
                        )
                    elif "pixels" in sub:
                        sub_weights.append(
                            float(sum(x.shape[-2] * x.shape[-1] for x in sub["pixels"]))
                        )
                    else:
                        sub_weights.append(float(len(sub["captions"])))
            else:
                sub_weights = [float(len(sub["captions"])) for sub in subs]
            total_w = sum(sub_weights)
            n_subs = float(len(subs))
            for sub, sub_w in zip(subs, sub_weights):
                self._last_step_weight = None
                loss, _ = self._step(sub)
                scale = (sub_w * n_subs / total_w) if total_w > 0.0 else 1.0
                (loss * (scale * loi_loss_scale)).backward()

        def _calib(_model=None):
            self.transformer.train()
            # Re-seed FlowRNG and PyTorch RNG on every pass so 2-pass low-RAM LOI
            # replays the exact same batches, captions, timesteps, and noise.
            self.flow_rng = FlowRNG(
                cfg.train.seed + 99991,
                acc.process_index,
                acc.num_processes,
                acc.device,
            )
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(cfg.train.seed + 99991)
                if self.loader is not None:
                    if hasattr(self.sampler, "set_epoch"):
                        self.sampler.set_epoch(0)
                    if hasattr(self.loader, "set_epoch"):
                        self.loader.set_epoch(0)
                    try:
                        with acc.no_sync(self.transformer):
                            for batch in islice(self.loader, n_batches):
                                _calib_backward(batch)
                    finally:
                        if hasattr(self.loader, "end"):
                            self.loader.end()
                        if hasattr(self.sampler, "set_epoch"):
                            self.sampler.set_epoch(0)
                else:
                    from ..data.packed import collate_native
                    if cfg.resolution_schedule.epoch_based:
                        self.sampler.configure_epoch(0, 0, 0)
                    else:
                        self.sampler.configure(0, 0, n_batches)
                    gen = torch.Generator().manual_seed(cfg.train.seed + 99991)
                    calib_loader = DataLoader(
                        self.dataset,
                        batch_sampler=self.sampler,
                        collate_fn=collate_native,
                        num_workers=0,
                        pin_memory=False,
                        generator=gen,
                    )
                    try:
                        with acc.no_sync(self.transformer):
                            for batch in islice(calib_loader, n_batches):
                                _calib_backward(batch)
                    finally:
                        self.stage_index = -1
                        self.stage_cursor = 0
                        self.stage_epoch = 0

        try:
            with torch.random.fork_rng(devices=fork_devices):
                summary = apply_riemann_loi(
                    self.transformer,
                    _calib,
                    rank=cfg.adapter.rank,
                    alpha=cfg.adapter.alpha,
                    scale_factor=cfg.optimizer.riemann_loi_scale,
                    compensate_base=not zero_offset,
                    zero_offset=zero_offset,
                    ddp_broadcast=True,
                    seed=cfg.train.seed,
                    low_ram="auto",
                    loss_scale=loi_loss_scale,
                )
        finally:
            if saved_block_forward is not None:
                unwrapped.block_forward = saved_block_forward
            if saved_compiled_main is not None:
                unwrapped._compiled_main_blocks = saved_compiled_main
            if saved_checkpoint_blocks is not None:
                unwrapped.checkpoint_blocks = saved_checkpoint_blocks
            self.flow_rng = saved_flow_rng
            self._last_step_weight = saved_last_step_weight
            self.optimizer.zero_grad(set_to_none=True)
            _trim_host_memory()

        self.riemann_loi_summary = summary
        if acc.is_main_process:
            mode_note = "zero-offset" if zero_offset else "base-compensated"
            ram_note = ", low-RAM 2-pass" if summary.get("low_ram") else ""
            acc.print(
                f"init     Riemannion LOI ({mode_note}{ram_note}, {n_batches} calib batch(es), "
                f"scale={cfg.optimizer.riemann_loi_scale:g}): "
                f"{summary['layers_initialized']} layer(s) initialized "
                f"(compensated={summary['compensated_layers']}, zero_offset={summary['zero_offset_layers']}, "
                f"skipped={summary['skipped_layers']})"
            )


    # ----------------------------------------------------------- one step

    def _text_cache_encoder_dtype(self) -> torch.dtype:
        """Run text-cache encoding in overflow-free FP32 under FP16 when memory permits."""
        if self.dtype != torch.float16:
            return self.dtype
        if (
            self.cfg.train.model_family == "anima"
            or bool(self.cfg.quant.quantize_text_encoder)
        ):
            return torch.float32
        return self.dtype

    def _build_text_cache(self):
        """Encode static captions before loading the transformer, then release Qwen3-VL."""
        import random
        from ..data.caption import build_caption
        from ..data.text_cache import TextEmbeddingCache, validate_static_captions
        cfg = self.cfg
        if cfg.slider.enabled:
            # Slider steps never read dataset captions, so only the slider's own prompts are
            # encoded; the encoder is released before the transformer loads, as usual.
            from .slider import ConceptSlider
            captions = ConceptSlider.cached_prompts(cfg.slider)
        else:
            validate_static_captions(cfg)
            if cfg.train.caption_variations:
                return self._build_variation_cache()
            captions = sorted({build_caption(e.tags, e.nl, cfg.dataset.caption, random.Random(0), getattr(e, "moss", None))
                               for e in self.dataset.entries})
            if any(p.mode == "texture" for p in cfg.curriculum.phases):
                captions = sorted(set(captions) | {cfg.dataset.texture.trigger})
        if not captions:
            raise ValueError("No captions available for text embedding caching")
        te_dtype = self._text_cache_encoder_dtype()
        _, stream_te_factory = self._streaming_quant_factories(
            include_transformer=False,
            include_text_encoder=True,
            text_encoder_dtype=te_dtype,
            offload_text_encoder=False,
        )
        load_extra = {"text_encoder_dtype": te_dtype} if te_dtype != self.dtype else {}
        encode_extra = {"dtype": self.dtype} if te_dtype != self.dtype else {}
        components = load_components(
            cfg.train.model_path,
            self.dtype,
            **model_load_kwargs(cfg.train),
            load_transformer=False,
            load_vae=False,
            text_encoder_quant_factory=stream_te_factory,
            **load_extra,
        )
        q = text_encoder_quant_config(cfg.quant)
        if q is not None:
            components.text_encoder = quantize_module(components.text_encoder, q,
                self.accelerator.device, te_dtype, False)
        components.text_encoder.to(self.accelerator.device).eval()
        if getattr(components, "llm_adapter", None) is not None:
            components.llm_adapter.to(self.accelerator.device).eval()
        cache = TextEmbeddingCache()
        batches = _text_cache_batches(captions, cfg.train.text_cache_batch_size)
        for batch in tqdm(batches, total=math.ceil(len(captions) / cfg.train.text_cache_batch_size),
                          desc="Caching text batches", disable=not self.accelerator.is_main_process):
            hidden, mask = encode_prompts(
                components,
                batch,
                self.accelerator.device,
                cfg.train.max_text_tokens,
                **encode_extra,
            )
            if cfg.train.model_family == "anima" and mask.ndim == 1:
                mask = torch.arange(hidden.shape[1], device=hidden.device)[None] < mask[:, None]
            hidden, mask = hidden.cpu(), mask.cpu()
            for i, caption in enumerate(batch):
                cache.add(caption, hidden[i:i + 1], mask[i:i + 1])
        del hidden, mask, components
        _trim_host_memory()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.text_cache = cache

    @staticmethod
    def _process_group_kwargs():
        from datetime import timedelta
        from accelerate.utils import InitProcessGroupKwargs

        return InitProcessGroupKwargs(timeout=timedelta(hours=1))

    def _build_variation_cache(self):
        from contextlib import nullcontext
        from accelerate.utils import broadcast_object_list
        from ..data.caption_variations import CaptionVariationCache, encoder_fingerprint, caption_cache_path
        cfg = self.cfg
        path = caption_cache_path(cfg)
        from filelock import FileLock
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        accelerator = self.accelerator
        # Rank 0 holds the job-level lock until all ranks finish. Workers in this
        # job coordinate through SQLite's short transactions, not this file lock.
        lock = FileLock(str(path) + ".lock") if accelerator.is_main_process else nullcontext()
        with lock:
            key = [encoder_fingerprint(cfg, path) if accelerator.is_main_process else None]
            if accelerator.num_processes > 1:
                broadcast_object_list(key)
            cache = CaptionVariationCache(path, key[0])
            if accelerator.is_main_process:
                cache.prepare(self.dataset.entries, cfg.dataset.caption, cfg.train.seed,
                              cfg.train.caption_variations,
                              extra_captions=([cfg.dataset.texture.trigger] if any(
                                  p.mode == "texture" for p in cfg.curriculum.phases) else []))
                self.accelerator.print(f"caption cache {cache.statistics}")
            accelerator.wait_for_everyone()
            if not accelerator.is_main_process:
                cache.prepare(self.dataset.entries, cfg.dataset.caption, cfg.train.seed,
                              cfg.train.caption_variations, write=False)
            iterator = iter(cache.pending(accelerator.process_index, accelerator.num_processes))
            first = next(iterator, None)
            if first is not None:
                from itertools import chain
                te_dtype = self._text_cache_encoder_dtype()
                _, stream_te_factory = self._streaming_quant_factories(
                    include_transformer=False,
                    include_text_encoder=True,
                    text_encoder_dtype=te_dtype,
                    offload_text_encoder=False,
                )
                load_extra = {"text_encoder_dtype": te_dtype} if te_dtype != self.dtype else {}
                encode_extra = {"dtype": self.dtype} if te_dtype != self.dtype else {}
                components = load_components(
                    cfg.train.model_path,
                    self.dtype,
                    **model_load_kwargs(cfg.train),
                    load_transformer=False,
                    load_vae=False,
                    text_encoder_quant_factory=stream_te_factory,
                    **load_extra,
                )
                q = text_encoder_quant_config(cfg.quant)
                if q is not None:
                    components.text_encoder = quantize_module(components.text_encoder, q,
                        self.accelerator.device, te_dtype, False)
                components.text_encoder.to(self.accelerator.device).eval()
                if getattr(components, "llm_adapter", None) is not None:
                    components.llm_adapter.to(self.accelerator.device).eval()
                with cache.writer() as db:
                    batches = _text_cache_batches(chain([first], iterator), cfg.train.text_cache_batch_size)
                    for batch in tqdm(batches,
                                      desc=f"Caching caption batches rank {accelerator.process_index}",
                                      position=accelerator.process_index):
                        hidden, mask = encode_prompts(
                            components,
                            [caption for _, caption in batch],
                            self.accelerator.device,
                            cfg.train.max_text_tokens,
                            **encode_extra,
                        )
                        if cfg.train.model_family == "anima" and mask.ndim == 1:
                            mask = torch.arange(hidden.shape[1], device=hidden.device)[None] < mask[:, None]
                        hidden, mask = hidden.cpu(), mask.cpu()
                        for i, (key, _) in enumerate(batch):
                            cache.add(key, hidden[i:i + 1], mask[i:i + 1], db=db)
                        # Commit the batch before the next GPU forward pass.
                        db.commit()
                db.close()
                del hidden, mask, components
                _trim_host_memory()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            accelerator.wait_for_everyone()
            if accelerator.is_main_process and next(cache.pending(), None) is not None:
                raise RuntimeError("Distributed caption cache is incomplete")
        cache.close()
        self.dataset.caption_variation_cache = cache
        self.text_cache = cache
        self.accelerator.print(f"text cache {path}: {cfg.train.caption_variations} slots/image; encoder removed")

    def _encode(self, captions):
        if self.text_cache is not None:
            return self.text_cache.get(captions, self.accelerator.device, self.dtype)
        offload = self.cfg.train.offload_text_encoder
        if offload:
            self.text_encoder.to(self.accelerator.device)
        try:
            extra = (
                {
                    "run_llm_adapter": not getattr(self, "_anima_train_llm_adapter", False),
                    "pad_to_512": False,
                }
                if self.cfg.train.model_family == "anima"
                else {}
            )
            return encode_prompts(
                self.components,
                captions,
                self.accelerator.device,
                self.cfg.train.max_text_tokens,
                embedding_only=self.cfg.train.text_encoder_embedding_only,
                **extra,
            )
        finally:
            if offload:
                self.text_encoder.to("cpu")
                torch.cuda.empty_cache()


    def _encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixels -> normalised latents, in chunks, with nothing left alive afterwards.

        Chunked so the encode's transient activations are bounded by `vae_encode_chunk` rather than
        by the training batch size. Because this runs under `no_grad` and everything but the (tiny)
        latents is freed before the transformer forward begins, the step's peak is
        `max(train_peak, encode_peak)` -- not their sum. That is the whole reason encode-on-the-fly
        does not force the batch size down to a couple of images.
        """
        chunk = max(1, self.cfg.train.vae_encode_chunk)
        out = [
            self.latent_encoder.encode_tensor(pixels[i:i + chunk])
            for i in range(0, pixels.shape[0], chunk)
        ]
        return torch.cat(out).float()

    def _keymask_forward(self, batch, context, **kwargs):
        """Use the normal forward on inactive steps and captions without matches."""
        self._keymask_stats = None
        matcher = getattr(self, "keymask_matcher", None)
        if matcher is None:
            return self.transformer(encoder_hidden_states=context, **kwargs)[0], None
        from .keymask import prepare_keymask
        cfg = self.cfg.keymask
        weight = cfg.weight(self.global_step / max(1, self.total_steps))
        self._keymask_weight = weight
        if not weight:
            return self.transformer(encoder_hidden_states=context, **kwargs)[0], None
        targets, indices, matched = prepare_keymask(batch, context, matcher, cfg)
        skipped = sum(map(len, batch.get("keymasks", ()))) - matched
        if targets is None:
            self._keymask_stats = (0.0, 0, skipped, 0.0)
            return self.transformer(encoder_hidden_states=context, **kwargs)[0], None
        pred, terms = self.transformer(
            encoder_hidden_states=context, keymask=targets, keymask_blocks=cfg.selected_blocks, **kwargs
        )
        # Unmatched examples still count in the batch denominator. Use
        # the same per-example weight as the accumulator for variable-size packs.
        if self.cfg.train.pack_resolutions and self.cfg.train.pack_mode == "tokens":
            if "mask" in batch:
                weights = torch.stack([m.sum() for m in batch["mask"]]).to(terms)
            else:
                weights = terms.new_tensor([x.shape[-2] * x.shape[-1] for x in pred])
            total = weights.sum()
            raw = (terms[:, 0] * weights[indices]).sum() / torch.where(total > 0, total, 1.0)
        else:
            raw = terms[:, 0].sum() / len(batch["captions"])
        term = raw * weight
        counts = terms.new_tensor([sample[-1].shape[1] for sample in targets.samples])
        self._keymask_stats = (term.detach(), matched, skipped, (terms[:, 1].detach() * counts).sum())
        return pred, term

    def _step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
        if getattr(self, "slider", None) is not None:
            return self._step_slider(batch)
        if self.self_flow_ema is not None:
            return self._step_self_flow(batch)
        if self.cfg.train.pack_resolutions:
            return self._step_packed(batch)
        device = self.accelerator.device
        if "pixels" in batch:
            latents = self._encode_pixels(batch["pixels"].to(device, torch.float32, non_blocking=True))
        else:
            latents = batch["latents"].to(device, torch.float32, non_blocking=True)

        stats: dict = {}
        noisy, timesteps, target, second_t, token_mask = prepare_training_flow_batch(
            latents, self.cfg.flow, stats=stats, t_range=self.phase.t_range if self.phase else None,
            patch_size=getattr(self, "_flow_patch_size", 1),
            **self.flow_rng.kwargs(),
        )
        self.last_stats = stats
        encoder_hidden_states = self._encode(batch["captions"])

        pred, keymask_loss = self._keymask_forward(
            batch, encoder_hidden_states,
            hidden_states=noisy.to(self.dtype),
            timestep=self._conditioning_timesteps(timesteps),
            return_dict=False,
            **({"second_timestep": second_t.to(self.dtype), "timestep_mask": token_mask}
               if second_t is not None else {}),
        )

        # (B,1,h,w) -> (B,1,1,h,w) to broadcast over the latent's channel and time axes. Texture
        # batches supervise only a feathered sub-region, and painted dataset masks weight it per
        # image; the rest is real context that conditions the forward pass but carries no target.
        mask = batch.get("mask")
        if mask is not None:
            mask = mask.to(device, torch.float32, non_blocking=True).unsqueeze(2)
            has_pos = (mask > 0).any()
            self._last_step_weight = torch.where(
                has_pos,
                mask.new_tensor(float(latents.shape[0])),
                mask.new_zeros(()),
            )

        loss = flow_loss(pred, target, mask=mask)
        if keymask_loss is not None:
            loss = loss + keymask_loss
        if self.paired_texture is not None:
            if mask is not None:
                raise ValueError('Paired texture loss does not support masked batches')
            loss, term = self.paired_texture.apply(loss,pred,latents,noisy,timesteps)
            self.last_stats['texture'] = term.item()
        loss = loss + self._preserve_term()
        if self.hf_patch is None:
            return loss, None

        # Reported separately and already scaled, like the optional keymask term.
        # The mask goes through here too: weighting unsupervised context by its detail content
        # would put a target back on exactly the region the mask exists to exclude.
        hf = self.cfg.flow.hf_scale * hf_loss(
            pred, noisy, latents, effective_timesteps(timesteps, second_t, token_mask),
            self.hf_patch, self.cfg.flow.hf_exponent, mask=mask,
            **self._hf_loss_kwargs(latents.shape[1]),
        )
        return loss + hf, hf

    def _conditioning_timesteps(self, timesteps):
        # MOSS scales normalized sigma by 1000 before computing sinusoids; Anima feeds raw
        # FP32 t in [0, 1] directly into Timesteps(2048). Keep FP32 to avoid BF16 rounding.
        dtype = (
            torch.float32
            if self.cfg.train.model_family in ("moss_image", "anima")
            else self.dtype
        )
        return timesteps.to(dtype)

    def _step_slider(self, batch: dict) -> tuple[torch.Tensor, None]:
        """Concept-slider step: the batch supplies noisy latents, the base model supplies targets.

        Latents, noise, timesteps (curriculum t-range and dual timestep included) and the packed
        layout are prepared exactly as in `_step` / `_step_packed`; every slider forward reuses
        them, so the reference and signed predictions see identical inputs. See `slider.py` for
        the objective and for why each signed pass gets its own backward.
        """
        from .slider import slider_step
        if batch.get("mask") is not None:
            raise ValueError("[slider] does not support masked batches")
        device = self.accelerator.device
        packed = self.cfg.train.pack_resolutions
        if "pixels" in batch:
            latents = ([self._encode_pixels(x.to(device, torch.float32, non_blocking=True)) for x in batch["pixels"]] if packed
                       else self._encode_pixels(batch["pixels"].to(device, torch.float32, non_blocking=True)))
        else:
            latents = ([x.to(device, torch.float32, non_blocking=True) for x in batch["latents"]] if packed
                       else batch["latents"].to(device, torch.float32, non_blocking=True))

        stats: dict = {}
        t_range = self.phase.t_range if self.phase else None
        if packed:
            prepared = [prepare_training_flow_batch(x, self.cfg.flow, t_range=t_range,
                                                    patch_size=getattr(self, "_flow_patch_size", 1),
                                                    **self.flow_rng.kwargs())
                        for x in latents]
            noisy, times, _, second_times, token_masks = zip(*prepared)
            hidden = [x.to(self.dtype) for x in noisy]
            call = {"timestep": self._conditioning_timesteps(torch.cat(times))}
            if self.cfg.flow.dual_timestep:
                call.update(second_timestep=torch.cat(second_times).to(self.dtype), timestep_mask=token_masks)
        else:
            noisy, timesteps, _, second_t, token_mask = prepare_training_flow_batch(
                latents, self.cfg.flow, stats=stats, t_range=t_range,
                patch_size=getattr(self, "_flow_patch_size", 1),
                **self.flow_rng.kwargs(),
            )
            hidden = noisy.to(self.dtype)
            call = {"timestep": self._conditioning_timesteps(timesteps), "return_dict": False}
            if second_t is not None:
                call.update(second_timestep=second_t.to(self.dtype), timestep_mask=token_mask)
        self.last_stats = stats

        samples = len(batch["captions"])
        contexts = {}

        def forward(role: str):
            if role not in contexts:
                contexts[role] = self.slider.context(role, samples)
            return self.transformer(hidden_states=hidden, encoder_hidden_states=contexts[role], **call)[0]

        acc = self.accelerator
        loss, slider_stats = slider_step(
            self.cfg.slider, self.slider.strength, forward,
            # Same per-image scaling as the trainer's own backward (gradient release is refused).
            early_backward=lambda term: acc.backward(
                term * samples * float(getattr(self, "fp16_loss_scale", 1.0))
            ),
            # Early passes accumulate locally; the final pass's backward reduces once under DDP.
            early_context=lambda: acc.no_sync(self.transformer),
        )
        self.last_stats.update(slider_stats)
        return loss, None

    def _step_self_flow(self, batch):
        from .self_flow import forward_probe
        from .flow import sample_timesteps
        if batch.get('mask') is not None:
            raise ValueError('Self-Flow requires unmasked cached latents')
        latents = [x.to(self.accelerator.device, torch.float32) for x in batch['latents']]
        context = self._encode(batch['captions'])
        noises, times, masks, noisy, teacher_images, clean_times = [], [], [], [], [], []
        for latent in latents:
            noise = torch.randn(latent.shape, device=latent.device, dtype=latent.dtype,
                                generator=self.flow_rng.noise)
            t = sample_timesteps(self.cfg.flow, 2, *latent.shape[-2:], latent.device,
                                 generator=self.flow_rng.timesteps)
            ids = (torch.rand(latent.shape[-2:], device=latent.device,
                              generator=self.flow_rng.mask) < self.cfg.flow.dual_timestep_mask_ratio).long()
            per_token_t = t[ids][None, None, None]
            noises.append(noise)
            times.append(t)
            masks.append(ids)
            noisy.append(((1-per_token_t)*latent + per_token_t*noise).to(self.dtype))
            clean_t = t.min().reshape(1)
            clean_times.append(clean_t)
            teacher_images.append(((1-clean_t)*latent + clean_t*noise).to(self.dtype))
        single = len(latents) == 1
        model = self.accelerator.unwrap_model(self.transformer)
        model.eval()
        with torch.no_grad():
            _, teacher = forward_probe(model, teacher_images[0] if single else teacher_images,
                                       torch.cat(clean_times), context, stop_at=8, ema=self.self_flow_ema)
        model.train()
        prediction, projected = self.transformer(noisy[0] if single else noisy, torch.cat(times), context,
                                                 token_ids=masks[0] if single else masks,
                                                 probe=True, project_features=True)
        if single:
            prediction, projected, teacher = [prediction], [projected], [teacher]
        # Equal image weighting for both objectives, not weighting by token count.
        alignment = torch.stack([1-torch.nn.functional.cosine_similarity(
            p.float(), t.float(), dim=-1, eps=1e-12).mean() for p,t in zip(projected, teacher)]).mean()
        fm = torch.stack([flow_loss(p, n-x) for p,n,x in zip(prediction, noises, latents)]).mean()
        self.last_stats = {'self_flow_alignment': alignment.detach().item()}
        return fm + self.cfg.self_flow.weight*alignment, None

    def _step_packed(self, batch):
        device = self.accelerator.device
        latents = ([self._encode_pixels(x.to(device, torch.float32, non_blocking=True)) for x in batch["pixels"]]
                   if "pixels" in batch else [x.to(device, torch.float32, non_blocking=True) for x in batch["latents"]])
        prepared = [
            prepare_training_flow_batch(
                x,
                self.cfg.flow,
                patch_size=getattr(self, "_flow_patch_size", 1),
                **self.flow_rng.kwargs(),
            )
            for x in latents
        ]
        noisy,times,targets,second_times,token_masks = zip(*prepared)
        ordinary_count = len(latents)
        dedicated = self.cfg.perceptual.enabled and self.cfg.perceptual.dedicated_low_noise
        captions = list(batch['captions'])
        paths = list(batch['paths'])
        if dedicated:
            from .perceptual import dedicated_flow_batch
            ordinal = self.eye_micro*self.accelerator.num_processes+self.accelerator.process_index
            sample = self.dataset[(self.eye_order[ordinal % len(self.eye_order)],
                                   self.eye_micro // len(self.loader))]
            extra = sample['latents'].unsqueeze(0).to(device,torch.float32)
            extra_noisy, extra_t, extra_target = dedicated_flow_batch(
                extra, self.cfg.train.seed, ordinal, self.cfg.perceptual.max_t)
            latents.append(extra)
            noisy, times, targets = (*noisy, extra_noisy), (*times, extra_t), (*targets, extra_target)
            captions.append(sample['caption']); paths.append(sample['path'])
            self.eye_micro += 1
        context = self._encode(captions)
        predictions, keymask_loss = self._keymask_forward(batch, context,
            hidden_states=[x.to(self.dtype) for x in noisy],
            timestep=self._conditioning_timesteps(torch.cat(times)),
            **({"second_timestep": torch.cat(second_times).to(self.dtype),
                "timestep_mask": token_masks} if self.cfg.flow.dual_timestep else {}),
            **({"keep_fraction": self.keep_fraction} if self.rti_interface is not None else {}))
        # Painted loss masks, (1,1,h,w) per sample -> (1,1,1,h,w).
        masks = (
            [m.to(device, torch.float32, non_blocking=True).unsqueeze(2) for m in batch["mask"]]
            if batch.get("mask") is not None
            else [None] * ordinary_count
        )
        if self.cfg.train.pack_mode == "tokens":
            # MOSS paper Eq. (3): per-token normalization across all valid image tokens in the pack,
            # preserving exact positive fractional mask weights and guarding only zero division.
            sq = sum(
                (((y.float() - t.float()) ** 2) * m).sum()
                if m is not None
                else ((y.float() - t.float()) ** 2).sum()
                for y, t, m in zip(predictions[:ordinary_count], targets[:ordinary_count], masks)
            )
            denom = sum(
                (m.expand_as(t).sum() if m is not None else t.numel())
                for y, t, m in zip(predictions[:ordinary_count], targets[:ordinary_count], masks)
            )
            if isinstance(denom, torch.Tensor):
                pos_denom = denom > 0
                safe_denom = torch.where(pos_denom, denom, denom.new_ones(()))
                loss = torch.where(pos_denom, sq / safe_denom, sq * 0.0)
            else:
                loss = sq / denom if denom > 0 else sq * 0.0
            # Weight this microbatch by its exact positive spatial mask/token mass so variable-length
            # packs and fractional masks maintain true Eq. (3) weighting across accumulation & DDP.
            if any(m is not None for m in masks):
                tok_w = sum(
                    m.sum().clamp(min=0.0)
                    if m is not None
                    else torch.tensor(float(t.shape[-2] * t.shape[-1]), device=device, dtype=torch.float32)
                    for t, m in zip(targets[:ordinary_count], masks)
                )
                self._last_step_weight = (
                    tok_w.clamp(min=0.0) if isinstance(tok_w, torch.Tensor) else max(0.0, float(tok_w))
                )
            else:
                self._last_step_weight = sum(t.shape[-2] * t.shape[-1] for t in targets[:ordinary_count])
        else:
            # Legacy equal sample weighting: a large image must not gain extra influence merely
            # because it contributes more tokens to the packed attention kernel.
            loss = torch.stack([flow_loss(y,t,mask=m) for y,t,m in
                                zip(predictions[:ordinary_count],targets[:ordinary_count],masks)]).mean()
            if any(m is not None for m in masks):
                has_pos = sum(
                    (m > 0).any().to(torch.int32)
                    if m is not None
                    else torch.ones((), device=device, dtype=torch.int32)
                    for m in masks
                ) > 0
                self._last_step_weight = torch.where(
                    has_pos,
                    torch.tensor(float(ordinary_count), device=device, dtype=torch.float32),
                    torch.zeros((), device=device, dtype=torch.float32),
                )
        if dedicated:
            # Keep ordinary loss unchanged; extra example has one full-batch sample's weight.
            denom_batch = (
                max(1, ordinary_count)
                if self.cfg.train.pack_mode == "tokens" or not isinstance(self.cfg.train.batch_size, int)
                else self.cfg.train.batch_size
            )
            loss = loss + flow_loss(predictions[-1],targets[-1])/denom_batch
        if keymask_loss is not None:
            loss = loss + keymask_loss
        self.last_stats = {}
        if self.paired_texture is not None:
            if batch.get('mask') is not None:
                raise ValueError('Paired texture loss does not support masked batches')
            terms = [self.paired_texture.apply(loss.new_zeros(()),y,x,n,t)[0]
                     for y,x,n,t in zip(predictions[:ordinary_count],latents[:ordinary_count],
                                        noisy[:ordinary_count],times[:ordinary_count])]
            texture = torch.stack(terms).mean()
            loss = loss + texture
            self.last_stats['texture'] = texture.detach().item()
        if self.adversarial is not None:
            loss = loss + self.adversarial.loss(predictions[-1],noisy[-1],latents[-1],times[-1],paths[-1])
            self.last_stats.update(self.adversarial.last_stats)
        if self.perceptual is not None:
            if dedicated:
                loss = loss + self.perceptual.loss(predictions[-1:],noisy[-1:],latents[-1:],times[-1:],paths[-1:])
            else:
                loss = loss + self.perceptual.loss(predictions, noisy, latents, times, paths)
            if self.perceptual.last_raw is not None:
                self.last_stats['lpips'] = self.perceptual.last_raw
        loss = loss + self._preserve_term()
        if self.hf_patch is None:
            return loss,None
        hf_masks = masks + [None] * (len(predictions) - ordinary_count)
        if self.cfg.train.pack_mode == "tokens":
            weights = [
                (lm.sum().clamp(min=0.0) if lm is not None else float(x.shape[-2] * x.shape[-1]))
                for x, lm in zip(latents, hf_masks)
            ]
            total_w = sum(weights)
            if isinstance(total_w, torch.Tensor):
                pos_w = total_w > 0
                safe_total_w = torch.where(pos_w, total_w, total_w.new_ones(()))
                hf_raw = sum(
                    (w / safe_total_w) * hf_loss(
                        y, n, x, effective_timesteps(t, s, m), self.hf_patch,
                        self.cfg.flow.hf_exponent, mask=lm, **self._hf_loss_kwargs(x.shape[1]),
                    )
                    for w, y, n, x, t, s, m, lm in zip(
                        weights, predictions, noisy, latents, times, second_times, token_masks, hf_masks
                    )
                )
                hf = self.cfg.flow.hf_scale * torch.where(pos_w, hf_raw, hf_raw * 0.0)
            elif total_w > 0:
                hf = self.cfg.flow.hf_scale * sum(
                    (w / total_w) * hf_loss(
                        y, n, x, effective_timesteps(t, s, m), self.hf_patch,
                        self.cfg.flow.hf_exponent, mask=lm, **self._hf_loss_kwargs(x.shape[1]),
                    )
                    for w, y, n, x, t, s, m, lm in zip(
                        weights, predictions, noisy, latents, times, second_times, token_masks, hf_masks
                    )
                )
            else:
                hf = loss * 0.0
        else:
            hf = self.cfg.flow.hf_scale * torch.stack([
                hf_loss(
                    y, n, x, effective_timesteps(t, s, m), self.hf_patch, self.cfg.flow.hf_exponent,
                    mask=lm, **self._hf_loss_kwargs(x.shape[1]),
                )
                for y, n, x, t, s, m, lm in zip(
                    predictions, noisy, latents, times, second_times, token_masks, hf_masks
                )
            ]).mean()
        return loss+hf,hf

    def _preserve_term(self) -> torch.Tensor | float:
        """Concept-preservation loss, or 0.0 when it is off or this is not an evaluation step.

        Gated on a micro-step counter rather than on `global_step`, which only advances on sync
        boundaries: under gradient accumulation every micro-step of a group shares one
        `global_step`, so gating on it would fire the probe `gradient_accumulation_steps` times per
        optimizer step instead of once.
        """
        self.last_preserve = None
        if self.preserver is None:
            return 0.0
        self._micro += 1
        term = self.preserver.loss(self._micro)
        if term is None:
            return 0.0
        self.last_preserve = term.detach()
        return term

    # ------------------------------------------------------------ curriculum

    def _set_phase(self) -> None:
        if not self.cfg.curriculum:
            return
        prev = self.phase
        self.phase = self.cfg.curriculum.resolve(self.global_step / max(1, self.total_steps))
        if prev is not self.phase and self.accelerator.is_main_process:
            _emit(self, f"phase   {self.phase.label()}  @ step {self.global_step}")

    def _set_rti_budget(self) -> None:
        if self.rti_budget is not None:
            self.keep_fraction, self.rti_phase = self.rti_budget.resolve(self.global_step)

    def _apply_lr_mul(self) -> None:
        """Scale the scheduler's current LR by the active stage/phase multiplier.

        Set absolutely from `get_last_lr()` rather than multiplied in place: this runs on every
        iteration but the scheduler only advances on sync boundaries, so an in-place multiply
        would compound `lr_mul` once per accumulation micro-step -- silently turning lr_mul=0.5
        into 0.5^accum.
        """
        if self.cfg.resolution_schedule.enabled:
            multiplier = self.cfg.resolution_schedule.stages[self.stage_index].lr_mul
        else:
            if not self.phase or self.phase.lr_mul == 1.0:
                return
            multiplier = self.phase.lr_mul
        last = getattr(self.scheduler, "get_last_lr", None)
        if last is None:
            return
        for pg, lr in zip(self.optimizer.param_groups, last()):
            pg["lr"] = lr * multiplier

    # ---------------------------------------------------------------- run

    def _training_passes(self):
        """Yield complete update groups. Dataset cycles never control staged duration."""
        cfg = self.cfg
        if not cfg.resolution_schedule.enabled:
            for epoch in range(self.start_epoch, cfg.train.epochs):
                if self.global_step >= self.total_steps:
                    break
                self.sampler.set_epoch(epoch)
                self.data_epoch = epoch
                self.data_cursor = self.resume_skip_batches if epoch == self.start_epoch else 0
                loader = self.loader
                if epoch == self.start_epoch and self.resume_skip_batches:
                    loader = self.accelerator.skip_first_batches(loader, self.resume_skip_batches)
                if hasattr(loader, 'set_epoch'):
                    loader.set_epoch(epoch)
                try:
                    yield epoch, loader
                finally:
                    # A hard step limit can stop at the final yielded batch before
                    # Accelerate's iterator reaches its normal end() cleanup.
                    if hasattr(loader, 'end'):
                        loader.end()
            return
        from ..data.packed import collate_native
        if cfg.resolution_schedule.epoch_based:
            from accelerate.data_loader import DataLoaderShard
            for stage, epochs in enumerate(self.sampler.epoch_counts):
                first = sum(self.sampler.epoch_counts[:stage])
                for epoch in range(first, first + epochs):
                    if stage < self.stage_index or (stage == self.stage_index and epoch < self.stage_epoch):
                        continue
                    cursor = self.stage_cursor if stage == self.stage_index and epoch == self.stage_epoch else 0
                    if cursor >= self.sampler.epoch_batch_count(stage, epoch):
                        continue
                    self.stage_index, self.stage_epoch, self.stage_cursor = stage, epoch, cursor
                    self.sampler.configure_epoch(stage, epoch, cursor)
                    generator = torch.Generator().manual_seed(cfg.train.seed + epoch)
                    # Already rank-sharded. This wrapper only supplies end-of-loader sync for
                    # partial accumulation; it must not shard the sampler a second time.
                    loader = DataLoaderShard(self.dataset, batch_sampler=self.sampler, collate_fn=collate_native,
                                             num_workers=cfg.train.num_workers, pin_memory=True, generator=generator,
                                             multiprocessing_context='spawn' if cfg.train.num_workers else None)
                    loader.set_epoch(epoch)
                    self.loader = loader
                    try:
                        yield epoch, loader
                    finally:
                        loader.end()
            return
        ends = list(accumulate(self.sampler.budgets))
        while self.global_step < self.total_steps:
            stage = next(i for i, end in enumerate(ends) if self.global_step < end)
            if stage != self.stage_index:
                self.stage_index, self.stage_cursor = stage, 0
                resolution = cfg.resolution_schedule.stages[stage].resolution
                effective = cfg.train.batch_size[resolution] * self.accelerator.num_processes * cfg.train.gradient_accumulation_steps
                if self.accelerator.is_main_process:
                    _emit(self, f'stage    {stage + 1}/{len(ends)}: {resolution}px, '
                               f'{self.sampler.budgets[stage]} successful updates, effective batch {effective}, '
                               f'LR x{cfg.resolution_schedule.stages[stage].lr_mul:g}')
            self.sampler.configure(stage, self.stage_cursor, ends[stage] - self.global_step)
            # A private worker RNG prevents loader construction from advancing model
            # RNG on transitions or resume. Captions are seeded per sample/cycle.
            generator = torch.Generator().manual_seed(cfg.train.seed + stage)
            loader = DataLoader(self.dataset, batch_sampler=self.sampler, collate_fn=collate_native,
                                num_workers=cfg.train.num_workers, pin_memory=True, generator=generator,
                                multiprocessing_context="spawn" if cfg.train.num_workers else None)
            self.loader = loader
            yield stage, loader
            # If nonfinite attempts were skipped, refill only this stage's remaining
            # successful-update budget, continuing after the consumed data cursor.

    def _resolution_state(self):
        if not self.cfg.resolution_schedule.enabled:
            return None
        state = dict(identity=self.sampler.identity, stage=self.stage_index, cursor=self.stage_cursor,
                    images=self.stage_images, attempts=self.stage_attempts, plan=self.sampler.plan,
                    lr_multipliers=[s.lr_mul for s in self.cfg.resolution_schedule.stages],
                    tier_collapse=self.cfg.dataset.tier_collapse)
        if self.cfg.resolution_schedule.restart_lr_each_stage:
            state['stage_lr_schedule'] = asdict(self.cfg.schedule)
        if self.cfg.resolution_schedule.epoch_based:
            state.update(version=2, unit=self.cfg.resolution_schedule.unit, epoch=self.stage_epoch)
        return state

    def _sampling_state(self):
        if not getattr(self, 'sampling_identity', None):
            return None
        return dict(version=2, identity=self.sampling_identity, epoch=self.data_epoch, cursor=self.data_cursor,
                    micro=getattr(self, '_micro', 0))

    def train(self) -> None:
        cfg = self.cfg
        acc = self.accelerator
        self._report()
        offloader = getattr(self._unwrap(self.transformer), '_activation_offloader', None)
        if offloader is not None:
            _emit(self, f"activation offload: {offloader.budget_bytes / 2**20:.0f} MiB live payload/rank, "
                       f"pin={offloader.pin_memory}, prefetch={offloader.prefetch}; excess inputs stay on GPU")

        fused_groups = getattr(cfg.optimizer, "fused_optimizer_groups", 0) > 0
        immediate_optim = cfg.optimizer.gradient_release or fused_groups
        if acc.is_main_process:
            if cfg.optimizer.gradient_release:
                _emit(self, "optim    gradient release enabled (single GPU; updates during backward)")
            elif fused_groups:
                _emit(
                    self,
                    f"optim    fused optimizer groups enabled ({self._fused_optimizer.num_groups} groups; "
                    f"updates during backward, DDP-synced)",
                )
        trainable = [p for p in self._all_modules_params() if p.requires_grad]
        done = False
        from .step_safety import (
            clip_gradients_with_norm,
            global_sample_scale,
            globally_finite,
            gradient_norm,
            scale_gradients,
        )
        local_weight = 0
        local_images = 0
        local_tokens = 0.0
        if not hasattr(self, "total_images_seen"):
            self.total_images_seen = 0
        if not hasattr(self, "total_supervised_tokens"):
            self.total_supervised_tokens = 0.0
        if not hasattr(self, "fp16_loss_scale"):
            self.fp16_loss_scale = 1024.0 if getattr(self, "dtype", None) == torch.float16 else 1.0
        if not hasattr(self, "_fp16_growth_tracker"):
            self._fp16_growth_tracker = 0
        if not hasattr(self, "_fp16_growth_interval"):
            self._fp16_growth_interval = 200
        if not hasattr(self, "_fp16_min_scale"):
            self._fp16_min_scale = 1.0
        if not hasattr(self, "_fp16_max_scale"):
            self._fp16_max_scale = 65536.0
        finite_losses = torch.ones((), dtype=torch.bool, device=acc.device)
        loss_sum = torch.zeros((), device=acc.device, dtype=torch.float64)
        hf_sum = torch.zeros((), device=acc.device, dtype=torch.float64)
        keymask_sums = hf_sum.new_zeros(4) if getattr(self, "keymask_matcher", None) else None
        hf_present = False
        aligner = getattr(self, "grad_aligner", None)
        align_needed = (
            (2 if cfg.train.grad_align == "t3" else cfg.train.grad_align_steps)
            if aligner is not None
            else 0
        )
        align_micro_idx = 0
        align_stage = 0
        align_stage_micros = 0

        def _record_step_metrics(sub_batch, loss_val, hf_val):
            nonlocal local_weight, local_images, local_tokens, hf_present
            samples = len(sub_batch["captions"])
            step_w = self._last_step_weight if self._last_step_weight is not None else samples
            local_weight = local_weight + step_w
            local_images += samples
            if getattr(cfg.train, "pack_resolutions", False) and getattr(cfg.train, "pack_mode", "samples") == "tokens":
                local_tokens = local_tokens + step_w
            elif "latents" in sub_batch:
                bl = sub_batch["latents"]
                if isinstance(bl, list):
                    local_tokens = local_tokens + sum(x.shape[-2] * x.shape[-1] for x in bl)
                else:
                    local_tokens = local_tokens + bl.shape[0] * bl.shape[-2] * bl.shape[-1]
            finite_losses.logical_and_(torch.isfinite(loss_val.detach()))
            w_f64 = (
                step_w.detach().to(device=loss_sum.device, dtype=torch.float64)
                if isinstance(step_w, torch.Tensor)
                else float(step_w)
            )
            loss_sum.add_(loss_val.detach().to(dtype=torch.float64) * w_f64)
            if keymask_sums is not None and self._keymask_stats is not None:
                km, matched, skipped, gap_sum = self._keymask_stats
                keymask_sums[0] += km * w_f64
                keymask_sums[1] += matched
                keymask_sums[2] += skipped
                keymask_sums[3] += gap_sum
            if hf_val is not None:
                hf_sum.add_(hf_val.detach().to(dtype=torch.float64) * w_f64)
                hf_present = True
            return step_w

        def _run_aligned_batch_split(cur_batch) -> bool:
            """Run T³/Nexus by splitting `cur_batch` into `align_needed` chunks when all ranks can.

            Returns True if aligned gradients were synced and populated in `p.grad`, or False if
            a trailing small batch (e.g. B < align_needed) fell back to normal unaligned training.
            """
            local_b = len(cur_batch["captions"])
            if acc.num_processes > 1:
                min_b = torch.tensor(local_b, device=acc.device, dtype=torch.int32)
                torch.distributed.all_reduce(min_b, op=torch.distributed.ReduceOp.MIN)
                global_min_b = int(min_b.item())
            else:
                global_min_b = local_b
            if global_min_b < align_needed:
                return False
            cur_loss_scale = float(self.fp16_loss_scale)
            splits = _split_batch(cur_batch, align_needed)
            try:
                with acc.no_sync(self.transformer):
                    if aligner.mode == "t3":
                        self.optimizer.zero_grad(set_to_none=True)
                        self._last_step_weight = None
                        loss_a, hf_a = self._step(splits[0])
                        _record_step_metrics(splits[0], loss_a, hf_a)
                        with aligner.overlap_backward_sync(self.transformer):
                            (loss_a * cur_loss_scale if cur_loss_scale != 1.0 else loss_a).backward()
                        if cur_loss_scale != 1.0:
                            scale_gradients(trainable, 1.0 / cur_loss_scale)
                        aligner.begin_t3_query(self.transformer)
                        self._last_step_weight = None
                        loss_q, hf_q = self._step(splits[1])
                        _record_step_metrics(splits[1], loss_q, hf_q)
                        with aligner.overlap_backward_sync(self.transformer):
                            (loss_q * cur_loss_scale if cur_loss_scale != 1.0 else loss_q).backward()
                        if cur_loss_scale != 1.0:
                            scale_gradients(trainable, 1.0 / cur_loss_scale)
                        info = aligner.finish_t3(self.transformer)
                        self.last_stats["align_cos"] = info["grad_cosine"]
                    else:
                        aligner.begin_nexus(self.transformer)
                        for sub in splits:
                            self.optimizer.zero_grad(set_to_none=True)
                            self._last_step_weight = None
                            loss_m, hf_m = self._step(sub)
                            _record_step_metrics(sub, loss_m, hf_m)
                            with aligner.overlap_backward_sync(self.transformer):
                                (loss_m * cur_loss_scale if cur_loss_scale != 1.0 else loss_m).backward()
                            if cur_loss_scale != 1.0:
                                scale_gradients(trainable, 1.0 / cur_loss_scale)
                            aligner.nexus_inner_step(self.transformer)
                        aligner.finish_nexus(self.transformer)
            except BaseException:
                aligner.abort(self.transformer)
                raise
            return True

        if self.progress_mode == "bar":
            self.bar = tqdm(
                total=self.total_steps, initial=self.global_step, unit="step",
                dynamic_ncols=True, smoothing=0.05,
            )

        try:
          for epoch, loader in self._training_passes():
            if cfg.resolution_schedule.enabled and cfg.resolution_schedule.restart_lr_each_stage:
                self.stage_lr_scheduler.begin_stage(self.stage_index)
            self.transformer.train()
            t0 = time.time()
            try:
                loader_len = len(loader)
            except TypeError:
                loader_len = None
            batches_in_epoch = 0
            broke_mid_loop = False
            for batch in loader:
                batches_in_epoch += 1
                if cfg.resolution_schedule.enabled:
                    self.stage_cursor += 1
                    self.stage_images[self.stage_index] += len(batch['captions']) * acc.num_processes
                else:
                    self.data_cursor = getattr(self, 'data_cursor', 0) + 1
                # Resolved before the step so the phase's t_range reaches `_step`. Progress is a
                # pure function of the step count, so every DDP rank picks the same phase without
                # communicating, and a resumed run lands in the right phase on its own.
                self._set_phase()
                self._set_rti_budget()
                with acc.accumulate(self.transformer):
                    zero_weight_update = False
                    aligned_synced = False
                    ran_aligned = False
                    if aligner is not None:
                        accum_steps = cfg.train.gradient_accumulation_steps
                        if accum_steps == 1 or (align_micro_idx == 0 and acc.sync_gradients):
                            if _run_aligned_batch_split(batch):
                                aligned_synced = True
                                ran_aligned = True
                        else:
                            ran_aligned = True
                            cur_loss_scale = float(self.fp16_loss_scale)
                            try:
                                with acc.no_sync(self.transformer):
                                    if aligner.mode == "nexus" and align_micro_idx == 0:
                                        aligner.begin_nexus(self.transformer)
                                    self._last_step_weight = None
                                    loss, hf = self._step(batch)
                                    _record_step_metrics(batch, loss, hf)
                                    stage_end = ((align_stage + 1) * accum_steps) // align_needed - 1
                                    is_stage_boundary = align_micro_idx >= stage_end or acc.sync_gradients
                                    scaled_loss = loss * cur_loss_scale if cur_loss_scale != 1.0 else loss
                                    if is_stage_boundary:
                                        with aligner.overlap_backward_sync(self.transformer):
                                            scaled_loss.backward()
                                    else:
                                        scaled_loss.backward()
                                    align_stage_micros += 1
                                    if is_stage_boundary:
                                        stage_div = float(align_stage_micros) * cur_loss_scale
                                        if stage_div != 1.0:
                                            scale_gradients(trainable, 1.0 / stage_div)
                                        if aligner.mode == "t3":
                                            if align_stage == 0 and not acc.sync_gradients:
                                                aligner.begin_t3_query(self.transformer)
                                                align_stage = 1
                                                align_stage_micros = 0
                                            elif aligner._active_phase == "t3":
                                                info = aligner.finish_t3(self.transformer)
                                                self.last_stats["align_cos"] = info["grad_cosine"]
                                            elif acc.num_processes > 1:
                                                aligner._sync_grads_ddp(trainable)
                                        else:
                                            aligner.nexus_inner_step(self.transformer)
                                            align_stage += 1
                                            align_stage_micros = 0
                                            if acc.sync_gradients:
                                                aligner.finish_nexus(self.transformer)
                            except BaseException:
                                aligner.abort(self.transformer)
                                align_micro_idx = align_stage = align_stage_micros = 0
                                raise
                            align_micro_idx += 1
                            if acc.sync_gradients:
                                align_micro_idx = align_stage = align_stage_micros = 0
                                aligned_synced = True
                    if not ran_aligned:
                        self._last_step_weight = None
                        loss, hf = self._step(batch)
                        step_weight = _record_step_metrics(batch, loss, hf)
                        if immediate_optim:
                            loss_ok = finite_losses.to(torch.int32)
                            if acc.num_processes > 1:
                                torch.distributed.all_reduce(loss_ok, op=torch.distributed.ReduceOp.MIN)
                            if not bool(loss_ok.item()):
                                raise FloatingPointError("Nonfinite loss before backward optimizer update")
                            if (
                                isinstance(step_weight, torch.Tensor)
                                or step_weight <= 0
                                or (fused_groups and acc.num_processes > 1)
                            ):
                                count = (
                                    step_weight.detach().to(device=acc.device, dtype=torch.float64)
                                    if isinstance(step_weight, torch.Tensor)
                                    else torch.tensor(float(step_weight), device=acc.device, dtype=torch.float64)
                                )
                                if acc.num_processes > 1:
                                    torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
                                total_weight = float(count.item())
                            else:
                                total_weight = float(step_weight)
                            if total_weight <= 0.0:
                                zero_weight_update = True
                            else:
                                self._apply_lr_mul()  # Hook updates happen inside backward.
                                self._last_update_lrs = [float(group["lr"]) for group in self.optimizer.param_groups]
                                if fused_groups:
                                    if acc.num_processes > 1:
                                        grad_scale = 1.0 / total_weight
                                        backward_loss = loss * step_weight
                                    else:
                                        grad_scale = 1.0
                                        backward_loss = loss
                                    self._fused_optimizer.begin_step(self.global_step, grad_scale=grad_scale)
                                else:
                                    backward_loss = loss
                        else:
                            cur_loss_scale = float(self.fp16_loss_scale)
                            backward_loss = loss * step_weight
                            if cur_loss_scale != 1.0:
                                backward_loss = backward_loss * cur_loss_scale
                        # Accelerate divides by accumulation_steps; DDP averages ranks.
                        # Restore an equal-per-image (or per-token for pack_mode='tokens') mean across the update.
                        if not (immediate_optim and zero_weight_update):
                            try:
                                acc.backward(backward_loss)
                                if fused_groups:
                                    self._fused_optimizer.finish_step()
                            finally:
                                if getattr(self, "slider", None) is not None:
                                    # The last slider pass ran at strength -1 and its backward (which may
                                    # recompute checkpointed blocks) has now finished, or raised; back to +1.
                                    self.slider.after_backward()
                    update_ok = False
                    if acc.sync_gradients:
                        if not immediate_optim:
                            if isinstance(local_weight, torch.Tensor) or local_weight <= 0:
                                global_w = (
                                    local_weight.detach().to(device=acc.device, dtype=torch.float64)
                                    if isinstance(local_weight, torch.Tensor)
                                    else torch.tensor(float(local_weight), device=acc.device, dtype=torch.float64)
                                )
                                if acc.num_processes > 1:
                                    torch.distributed.all_reduce(global_w, op=torch.distributed.ReduceOp.SUM)
                                if float(global_w.item()) <= 0.0:
                                    zero_weight_update = True
                                elif not aligned_synced:
                                    scale = (
                                        acc.num_processes * cfg.train.gradient_accumulation_steps / global_w
                                    ).to(torch.float32)
                            elif not aligned_synced:
                                scale = global_sample_scale(
                                    local_weight, cfg.train.gradient_accumulation_steps, acc.device
                                )
                            if not zero_weight_update:
                                if not aligned_synced:
                                    if getattr(self, "_manual_grad_sync_ddp", False) and aligner is not None:
                                        aligner._sync_grads_ddp(trainable)
                                    cur_loss_scale = float(self.fp16_loss_scale)
                                    if cur_loss_scale != 1.0:
                                        scale = scale / cur_loss_scale
                                    scale_gradients(trainable, scale)
                                align_nonfinite = bool(
                                    aligned_synced
                                    and aligner is not None
                                    and getattr(aligner, "had_nonfinite", False)
                                )
                                if aligned_synced and acc.num_processes > 1:
                                    nf_t = torch.tensor(
                                        1 if align_nonfinite else 0,
                                        device=acc.device,
                                        dtype=torch.int32,
                                    )
                                    torch.distributed.all_reduce(nf_t, op=torch.distributed.ReduceOp.MAX)
                                    align_nonfinite = bool(nf_t.item())
                                self.last_grad_norm = (
                                    torch.tensor(float("nan"), device=acc.device)
                                    if align_nonfinite
                                    else gradient_norm(trainable, acc.device).detach()
                                )
                                update_ok = (not align_nonfinite) and globally_finite(
                                    finite_losses, self.last_grad_norm
                                )
                        else:
                            update_ok = not zero_weight_update  # Per-parameter guards run before optimizer hooks.
                        if not zero_weight_update:
                            if update_ok:
                                if not immediate_optim:
                                    if cfg.optimizer.max_grad_norm > 0:
                                        clip_gradients_with_norm(trainable, cfg.optimizer.max_grad_norm, self.last_grad_norm)
                                    self._apply_lr_mul()
                                    self._last_update_lrs = [float(group["lr"]) for group in self.optimizer.param_groups]
                                    if acc.num_processes > 1:
                                        from .distributed import quantized_optimizer_rng
                                        with quantized_optimizer_rng(acc.device, cfg.train.seed, self.global_step):
                                            self.optimizer.step()
                                    else:
                                        self.optimizer.step()
                                self.scheduler.step()
                                self.successful_updates += 1
                                self.consecutive_nonfinite = 0
                                if getattr(self, "dtype", None) == torch.float16:
                                    self._fp16_growth_tracker += 1
                                    if self._fp16_growth_tracker >= self._fp16_growth_interval:
                                        self.fp16_loss_scale = min(
                                            self._fp16_max_scale,
                                            float(self.fp16_loss_scale) * 2.0,
                                        )
                                        self._fp16_growth_tracker = 0
                            else:
                                self.skipped_updates += 1
                                from .step_safety import nonfinite_names
                                bad_names = nonfinite_names(self._unwrap(self.transformer).named_parameters())
                                if (
                                    not bad_names
                                    and aligner is not None
                                    and getattr(aligner, "last_nonfinite_names", None)
                                ):
                                    bad_names = list(aligner.last_nonfinite_names)
                                reports = [None] * acc.num_processes
                                if acc.num_processes > 1:
                                    torch.distributed.all_gather_object(reports, bad_names)
                                else:
                                    reports[0] = bad_names
                                scale_note = ""
                                if getattr(self, "dtype", None) == torch.float16:
                                    loss_ok_t = finite_losses.to(torch.int32)
                                    if acc.num_processes > 1:
                                        torch.distributed.all_reduce(
                                            loss_ok_t, op=torch.distributed.ReduceOp.MIN
                                        )
                                    loss_was_finite = bool(loss_ok_t.item())
                                    prev_scale = float(self.fp16_loss_scale)
                                    self.fp16_loss_scale = max(self._fp16_min_scale, prev_scale * 0.5)
                                    self._fp16_growth_tracker = 0
                                    scale_note = f"; loss_scale={prev_scale:g}->{self.fp16_loss_scale:g}"
                                    if not (loss_was_finite and prev_scale > self._fp16_min_scale):
                                        self.consecutive_nonfinite += 1
                                else:
                                    self.consecutive_nonfinite += 1
                                _emit(self, f"Nonfinite gradients by rank (first eight names): {reports}")
                                _emit(
                                    self,
                                    f"Skipped nonfinite update {self.global_step + 1}; "
                                    f"consecutive={self.consecutive_nonfinite}{scale_note}",
                                )
                        self.optimizer.zero_grad(set_to_none=True)

                if not acc.sync_gradients:
                    continue

                if zero_weight_update:
                    hf_sum.zero_()
                    if keymask_sums is not None:
                        keymask_sums.zero_()
                    hf_present = False
                    local_weight = 0
                    local_images = 0
                    local_tokens = 0.0
                    finite_losses.fill_(True)
                    loss_sum.zero_()
                    if acc.is_main_process:
                        _emit(self, f"Skipped zero-weight masked update at step {self.global_step}")
                    continue

                if update_ok and self.self_flow_ema is not None and not acc.optimizer_step_was_skipped:
                    from .distributed import quantized_optimizer_rng
                    with quantized_optimizer_rng(acc.device, cfg.train.seed + 7919, self.global_step):
                        self.self_flow_ema.update()
                # Log the same global weight-averaged loss that supplies the gradients.
                weight_t = (
                    local_weight.detach().to(device=loss_sum.device, dtype=torch.float64)
                    if isinstance(local_weight, torch.Tensor)
                    else loss_sum.new_tensor(float(local_weight))
                )
                images_t = loss_sum.new_tensor(float(local_images))
                tokens_t = (
                    local_tokens.detach().to(device=loss_sum.device, dtype=torch.float64)
                    if isinstance(local_tokens, torch.Tensor)
                    else loss_sum.new_tensor(float(local_tokens))
                )
                totals = torch.stack((loss_sum, weight_t, hf_sum, images_t, tokens_t))
                if keymask_sums is not None:
                    totals = torch.cat((totals, keymask_sums))
                    keymask_sums.zero_()
                if acc.num_processes > 1:
                    torch.distributed.all_reduce(totals)
                loss = (totals[0] / totals[1]).float()
                hf = (totals[2] / totals[1]).float() if hf_present else None
                if keymask_sums is not None:
                    self._keymask_totals = (totals[5] / totals[1], totals[6], totals[7],
                                            totals[8] / totals[6].clamp_min(1))
                if update_ok:
                    self.total_images_seen += int(round(totals[3].item()))
                    self.total_supervised_tokens += float(totals[4].item())
                hf_sum.zero_()
                hf_present = False
                local_weight = 0
                local_images = 0
                local_tokens = 0.0
                finite_losses.fill_(True)
                loss_sum.zero_()
                if self.consecutive_nonfinite >= cfg.train.nonfinite_patience:
                    raise FloatingPointError("Repeated nonfinite updates; stopped before saving invalid training")

                if cfg.resolution_schedule.enabled:
                    self.stage_attempts[self.stage_index] += 1
                    if not update_ok and cfg.resolution_schedule.unit == 'steps':
                        continue
                self.global_step += 1
                if self.bar is not None:
                    self.bar.update(1)
                if self._eta_anchor is None:
                    self._eta_anchor = (time.time(), self.global_step)
                if self.global_step % cfg.train.log_every == 0:
                    self._log(loss, hf, epoch, t0)
                    t0 = time.time()

                periodic = cfg.train.save_every_steps and self.global_step % cfg.train.save_every_steps == 0
                stage_end = (cfg.resolution_schedule.enabled and cfg.resolution_schedule.save_stage_end
                             and self.global_step == sum(self.sampler.budgets[:self.stage_index + 1]))
                if periodic or (stage_end and self.global_step < self.total_steps):
                    self.save(f"step{self.global_step:06d}")

                if self.global_step >= self.total_steps:
                    done = True
                    broke_mid_loop = True
                    break

            epoch_completed = batches_in_epoch > 0 and (
                not broke_mid_loop or (loader_len is not None and batches_in_epoch >= loader_len)
            )
            if epoch_completed and not cfg.resolution_schedule.enabled:
                self.data_epoch = epoch + 1
                self.data_cursor = 0
            if (
                epoch_completed
                and (not cfg.resolution_schedule.enabled or cfg.resolution_schedule.epoch_based)
                and cfg.train.save_every_epochs
                and (epoch + 1) % cfg.train.save_every_epochs == 0
            ):
                self.save(f"epoch{epoch + 1:03d}")
            if done:
                break
        finally:
            if aligner is not None:
                if aligner._active_phase is not None:
                    aligner.abort(self.transformer)
                aligner.detach_overlap_hooks()

        if self.bar is not None:
            self.bar.close()
            self.bar = None

        if not cfg.train.skip_final_save:
            self.save("final")
        if self.perceptual is not None:
            p = self.perceptual
            stats = acc.gather(torch.tensor([[p.micro, p.applied, p.raw_sum]],
                                           device=acc.device, dtype=torch.float64)).tolist()
            acc.print(f'perceptual summary per rank [microbatches, applied, raw_loss_sum]: {stats}')
        if self.adversarial is not None:
            from safetensors.torch import save_file
            import hashlib
            state = {k:v.detach().cpu().contiguous() for k,v in self.adversarial.discriminator.state_dict().items()}
            digest = hashlib.sha256(b''.join(v.numpy().tobytes() for v in state.values())).hexdigest()
            gathered = [None]*acc.num_processes
            if acc.num_processes > 1:
                torch.distributed.all_gather_object(gathered,digest)
            else:
                gathered = [digest]
            if len(set(gathered)) != 1:
                raise RuntimeError('Discriminator replicas diverged')
            acc.print(f'adversarial discriminator synchronized: {digest}; updates/rank={self.adversarial.micro}')
            if acc.is_main_process:
                path = Path(cfg.train.output_dir)/cfg.train.run_name/'eye-discriminator.safetensors'
                save_file(state,str(path))
        if offloader is not None:
            stats = acc.gather(torch.tensor([[offloader.peak_bytes / 2**20,
                offloader.offloaded_tensors, offloader.budget_fallbacks]], device=acc.device))
            acc.print(f'activation offload per rank [peak host MiB, copies, budget fallbacks]: {stats.tolist()}')
        acc.end_training()

    def _log(
        self, loss: torch.Tensor, hf: torch.Tensor | None, epoch: int, t0: float
    ) -> None:
        acc = self.accelerator
        # `loss` and `hf` are already globally all_reduced before `_log()` is called.
        value = loss.detach().float().item()
        hf_value = hf.detach().float().item() if hf is not None else None

        # Peak memory must be gathered, not read locally: ranks are NOT symmetric. Rank 0 carries
        # NCCL buffers and does the checkpoint export, so reporting only its number both overstates
        # the typical rank and hides which rank is actually the batch-size ceiling.
        if torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info(acc.device)
                local_memory = [torch.cuda.max_memory_allocated(acc.device),
                                torch.cuda.memory_allocated(acc.device),
                                torch.cuda.memory_reserved(acc.device), total - free]
            except (ValueError, RuntimeError):
                if getattr(acc.device, "type", str(acc.device)).startswith("cuda"):
                    raise
                local_memory = [0, 0, 0, 0]
        else:
            local_memory = [0, 0, 0, 0]
        memory = acc.gather(torch.tensor([local_memory], device=acc.device,
                                         dtype=torch.float64)).tolist()

        if not acc.is_main_process or self.progress_mode == "off":
            return
        # Every group's LR, not just group 0's. With `[component_lr]` set, printing `get_last_lr()[0]`
        # showed only the first component -- so a run with self_attn 4e-5 / cross_attn 1e-5 /
        # mlp 8e-6 reported a flat 4e-5 and looked exactly like a run where per-component LR had
        # silently not applied. It had; only the log was blind. Slash-joined to match the `peak
        # A/B GB` convention already used for per-rank memory, and collapsed to one number when the
        # groups agree, so the common case reads as before. The startup report names the groups in
        # this same order.
        # The scheduler has already advanced to the next step's LR. Always prefer the
        # applied LR snapshot captured immediately before the optimizer update.
        lrs = (
            self._last_update_lrs
            if getattr(self, "_last_update_lrs", None) is not None
            else self.scheduler.get_last_lr()
        )
        lr = "/".join(f"{v:.2e}" for v in lrs) if len(set(lrs)) > 1 else f"{lrs[0]:.2e}"
        dt = (time.time() - t0) / max(1, self.cfg.train.log_every)
        def memory_field(column):
            return "/".join(f"{row[column] / 2**30:.2f}" for row in memory) + "GiB"
        mem = (f"peak_alloc {memory_field(0)}  allocated {memory_field(1)}  "
               f"reserved {memory_field(2)}  device_used {memory_field(3)}")
        # Keep the existing loss decomposition independent of keymask guidance.
        parts = f"loss {value:.4f}"
        keymask_value = 0.0
        if getattr(self, "_keymask_totals", None) is not None:
            keymask_value, matched, skipped, gap = torch.stack(self._keymask_totals).tolist()
            parts += (f"  keymask {keymask_value:.6g}  km_weight {self._keymask_weight:.6g}"
                      f"  km_matched {matched:.0f}  km_skipped {skipped:.0f}  km_margin {gap:.4g}")
        if 'texture' in getattr(self, 'last_stats', {}):
            parts += f"  texture {self.last_stats['texture']:.5f}"
        if 'd_loss' in getattr(self, 'last_stats', {}):
            parts += f"  D {self.last_stats['d_loss']:.4f}"
            if 'g_loss' in self.last_stats:
                parts += f"  adv {self.last_stats['g_loss']:.4f}"
        if 'lpips' in getattr(self, 'last_stats', {}):
            parts += f"  lpips {self.last_stats['lpips']:.4f}"
        if 'self_flow_alignment' in getattr(self, 'last_stats', {}):
            parts += f"  sf {self.last_stats['self_flow_alignment']:.4f}"
        if 'slider_pos' in getattr(self, 'last_stats', {}):
            # Weighted terms of `loss` for strength +1 / -1 (and the anchor, summed over both).
            parts += (f"  pos {float(self.last_stats['slider_pos']):.4f}"
                      f"  neg {float(self.last_stats['slider_neg']):.4f}")
            if 'slider_anchor' in self.last_stats:
                parts += f"  anchor {float(self.last_stats['slider_anchor']):.4f}"
        if hf_value is not None:
            parts += f" (mse {value - hf_value - keymask_value:.4f} + hf {hf_value:.4f})"
        if getattr(self, "last_grad_norm", None) is not None:
            grad_norm = self.last_grad_norm.item()
            clip_factor = (min(1.0, self.cfg.optimizer.max_grad_norm / (grad_norm + 1e-6))
                           if self.cfg.optimizer.max_grad_norm > 0 else 1.0)
            parts += f"  grad {grad_norm:.3g}  clip {clip_factor:.3f}"
        # Fraction of rows optimal transport actually reordered. 0.00 means it is doing nothing --
        # either the batch is 1, or the pairing happened to be optimal already.
        if "ot_moved" in getattr(self, "last_stats", {}):
            parts += f"  ot {self.last_stats['ot_moved']:.2f}"
        if "align_cos" in getattr(self, "last_stats", {}):
            parts += f"  cos {self.last_stats['align_cos']:.3f}"
        # Already weighted, so it is the actual contribution to `loss`, not the raw cosine gap.
        # Printed only on steps the probe ran; a blank means "not evaluated", not "zero".
        if self.last_preserve is not None:
            parts += f"  pres {self.last_preserve.item():.4f}"

        if self.bar is not None:
            # tqdm already draws step/total, percentage, elapsed and its own ETA, so the postfix
            # carries only what it cannot know.
            self.bar.set_description_str(f"stage{self.stage_index + 1}" if self.cfg.resolution_schedule.enabled else f"e{epoch}")
            self.bar.set_postfix_str(f"{parts}  lr {lr}  {mem}", refresh=True)
            return

        eta = self._eta()
        print(
            f"{'stage' + str(self.stage_index + 1) if self.cfg.resolution_schedule.enabled else 'e' + str(epoch)} step {self.global_step}/{self.total_steps} ({self.progress_pct():.0f}%)  "
            f"{parts}  lr {lr}  {dt:.2f}s/it  {mem}"
            + (f"  eta {eta}" if eta else ""),
            flush=True,
        )

        if self.cfg.resolution_schedule.enabled:
            stage = self.stage_index
            info = dict(stage=stage + 1, resolution=self.cfg.resolution_schedule.stages[stage].resolution,
                        completed=self.global_step - sum(self.sampler.budgets[:stage]),
                        total=self.sampler.budgets[stage], images=self.stage_images[stage],
                        attempts=self.stage_attempts[stage],
                        lr_mul=self.cfg.resolution_schedule.stages[stage].lr_mul,
                        effective_batch=self.cfg.train.batch_size[self.cfg.resolution_schedule.stages[stage].resolution]
                        * acc.num_processes * self.cfg.train.gradient_accumulation_steps)
            if self.cfg.resolution_schedule.epoch_based:
                first = sum(self.sampler.epoch_counts[:stage])
                info.update(unit=self.cfg.resolution_schedule.unit, epoch=self.stage_epoch + 1,
                            stage_epoch=min(self.stage_epoch - first + 1, self.sampler.epoch_budgets[stage]),
                            epochs=self.sampler.epoch_budgets[stage])
            _emit(self, 'BLUFLOW_STAGE ' + json.dumps(info))

    # ---------------------------------------------------------------- progress

    def progress_pct(self) -> float:
        return 100.0 * self.global_step / max(1, self.total_steps)

    def _eta(self) -> str | None:
        """Remaining wall clock, from the mean step time since the anchor.

        Deliberately a cumulative mean rather than the instantaneous `dt`: with bucketing -- and
        far more so with multi-resolution -- step cost swings with the bucket that happened to come
        up, so an ETA off the last interval would jump by several-fold between log lines. The mean
        over many steps sees the bucket mix in its true proportion. Returns None until at least one
        step has elapsed past the anchor.
        """
        if self._eta_anchor is None:
            return None
        t_anchor, s_anchor = self._eta_anchor
        done = self.global_step - s_anchor
        remaining = self.total_steps - self.global_step
        if done <= 0 or remaining <= 0:
            return None
        return _fmt_duration((time.time() - t_anchor) / done * remaining)

    def _report(self) -> None:
        if not self.accelerator.is_main_process:
            return
        cfg = self.cfg
        trainable, total = count_parameters(
            self.transformer,
        )
        sample_total = (len(self.dataset.epoch_indices(0)) if getattr(self.dataset, 'weighted', False)
                        else len(self.dataset))
        print(f"\ndataset  {sample_total} samples/epoch, {len(self.sampler.bucket_indices)} buckets")
        if getattr(self.dataset, "masked", False):
            d = cfg.dataset
            if getattr(self.dataset, "weighted", False):
                indices = self.dataset.epoch_indices(0)
                n_masked = sum(self.dataset.entries[i].mask is not None for i in indices)
                denom_masked = len(indices)
            else:
                n_masked = sum(e.mask is not None for e in self.dataset.entries)
                denom_masked = len(self.dataset)
            print(f"masks    {n_masked}/{denom_masked} samples painted, outside weight "
                  f"{d.mask_outside_weight:g}, dilate {d.mask_dilate_px}px, feather "
                  f"{d.mask_feather_px:g}px")
        subsets = getattr(self.dataset, "subset_report", [])
        if len(subsets) > 1:
            # Worth printing even though it is configured: a subset's share of the epoch is
            # `entries x num_repeats`, not its file count, and that is the number that decides how
            # hard a regularization set actually pulls.
            sample_total = max(1, sample_total)
            for sub, n in subsets:
                flag = "" if sub.texture else "  [fullres only -- keeps its captions]"
                if sub.mask_path and cfg.dataset.use_masks:
                    flag += "  [masked]"
                weighting = f'target {sub.target_images}' if sub.target_images is not None else f'x{sub.num_repeats:g}'
                print(f"         {Path(sub.path).name:<24} {n:>6} entries  {100 * n / sample_total:4.1f}% "
                      f"of the {'dataset' if cfg.resolution_schedule.enabled else 'epoch'}  {weighting}{flag}")
        if self.dataset.tier_report is not None:
            summary = self.dataset.tier_report.summary()
            if summary:
                print(summary)
        if cfg.resolution_schedule.enabled:
            clock = 'planned updates' if cfg.resolution_schedule.epoch_based else 'successful updates'
            print(f"steps    {self.total_steps} {clock}, {self.accelerator.num_processes} process(es)")
            from .stage_plan import format_stage_plan
            print(format_stage_plan(self.sampler.plan, cfg.schedule if cfg.resolution_schedule.restart_lr_each_stage else None))
            for i, (stage, budget) in enumerate(zip(cfg.resolution_schedule.stages, self.sampler.budgets)):
                duration = f'{self.sampler.epoch_budgets[i]} epochs, ' if cfg.resolution_schedule.epoch_based else ''
                print(f"         stage {i + 1}: {stage.resolution}px, {duration}{budget} updates, batch/GPU {cfg.train.batch_size[stage.resolution]}, LR x{stage.lr_mul:g}")
        else:
            print(f"steps    {self.total_steps} total, {self.steps_per_epoch}/epoch, "
                  f"{self.accelerator.num_processes} process(es)")
        n_proc = self.accelerator.num_processes
        if n_proc > 1 and not cfg.resolution_schedule.enabled:
            # The trap this exists for: the same config on N GPUs takes N times FEWER optimizer
            # steps, because each rank consumes whole batches. The number is right there in the
            # line above and still reads as "it is running", so it is spelled out.
            print(f"         ^ {n_proc} GPUs means {n_proc}x FEWER optimizer steps than the same "
                  f"config on one ({self.total_steps * n_proc} single-GPU), at {n_proc}x the "
                  f"effective batch. Multiply `epochs` by {n_proc} to match a single-GPU run.")
            if any(p.mode == "texture" for p in cfg.curriculum.phases):
                # Only reachable with the override on -- the constructor refuses otherwise.
                print("         ^ WARNING: texture mode under DDP, override ON. This produced "
                      "progressively worsening anatomy twice. You are re-testing an unproven fix; "
                      "compare against a single-GPU control at matched steps.")
        if cfg.train.model_family == "anima":
            llm_note = "trainable" if getattr(self, "_anima_train_llm_adapter", False) else "frozen"
            print(f"model    anima (28 DiT blocks, llm_adapter={llm_note})")
        print(f"mode     {'LoRA/' + cfg.adapter.kind if cfg.is_lora else 'full finetune'}")
        seed_note = (
            " (randomized from -1)"
            if getattr(self, "_seed_source", "fixed") == "random"
            else " (restored from resume state)"
            if getattr(self, "_seed_source", "fixed") == "resumed"
            else ""
        )
        print(f"seed     {cfg.train.seed}{seed_note}")
        if getattr(self, "slider", None) is not None:
            print(self.slider.describe())
        if cfg.adapter.kind == "lora" and cfg.adapter.loraplus_lr_ratio != 1.0:
            print(f"loraplus lora_B LR x{cfg.adapter.loraplus_lr_ratio:g} (PEFT LoRA+)")
        if getattr(self, "grad_aligner", None) is not None:
            extra_steps = f", K={cfg.train.grad_align_steps}" if cfg.train.grad_align == "nexus" else ""
            print(f"align    {cfg.train.grad_align} (eta={cfg.train.grad_align_eta:g}{extra_steps}, targets={cfg.train.grad_align_targets})")
        print(f"params   {trainable / 1e6:.2f}M trainable / {total / 1e6:.2f}M total")
        if self.param_report is not None:
            print(self.param_report.summary())
        if cfg.block_lr.enabled:
            aux = "LLM adapter" if cfg.train.model_family == "anima" else "text refiner"
            print(cfg.block_lr.summary(self._block_lr_count(), aux_label=aux))
        if self.quant_info is not None:
            nq, ntotal, use_qmm, max_tokens, wmean = self.quant_info
            how = "auto" if cfg.quant.use_quantized_matmul == "auto" else "explicit"
            if cfg.quant.frozen_matmul:
                rotation = "Hadamard group 256" if cfg.quant.use_hadamard else "no rotation"
                print(f"quant    {cfg.quant.preset}: frozen INT8 storage + INT8 matmul, "
                      f"{nq}/{ntotal} Linear quantized; {rotation}; BF16 adapters/attention")
                from .int8_calibration import has_profile
                from .frozen_matmul import uses_fixed_ada_tile
                if has_profile(self.accelerator.device):
                    print("         calibrated INT8 kernels; per-shape autotuning disabled for profiled projections")
                elif uses_fixed_ada_tile(self.accelerator.device):
                    print("         Ada INT8 tile 128x128x128; per-shape matmul autotuning disabled")
            elif cfg.quant.backend == "convrot":
                print(f"quant    ConvRot frozen/int8, {nq}/{ntotal} Linear quantized, "
                      f"skip={cfg.quant.skip_policy}; INT8 matmul ON, rotation group 256")
            else:
                print(f"quant    {cfg.quant.mode}/{cfg.quant.weights_dtype}, {nq}/{ntotal} Linear "
                      f"quantized, skip={cfg.quant.skip_policy}")
                print(f"         quantized matmul {'ON' if use_qmm else 'OFF'} ({how}; auto defaults to off)")
        f = cfg.flow
        flow_bits = [f.timestep_sample_method]
        if f.timestep_sample_method == "logit_normal":
            flow_bits.append(f"mean {f.logit_mean:g}, std {f.sigmoid_scale:g}")
        elif f.timestep_sample_method == "moss":
            mode_label = "resolution-aware" if f.res_shift else "static"
            flow_bits.append(f"MOSS {mode_label} recipe mu={f.moss_mu:g}, std={f.moss_std:g}, "
                             f"cutoff={f.moss_cutoff:g}, uniform={f.moss_uniform_mix:g}, "
                             f"p_full={f.moss_p_full:g}, grid={f.moss_steps}")
        flow_bits.append(f"cabal_shift (1024px anchor={f.shift:g}, offset={f.cabal_shift_offset:g})"
                         if f.cabal_shift else "flux_shift" if f.flux_shift
                         else (f"res_shift (1024px anchor={'mu=' + format(f.moss_mu, 'g') if f.timestep_sample_method == 'moss' else format(f.shift, 'g')})"
                               if f.res_shift
                               else f"shift {f.shift if f.shift else 'none'}"))
        if f.normal_low_snr:
            flow_bits.append('normal_low_snr ON')
        if f.dual_timestep:
            teacher_label = 'Self-Flow EMA teacher' if cfg.self_flow.enabled else 'no teacher'
            flow_bits.append(f"dual timestep ON (mask={f.dual_timestep_mask_ratio:g}; {teacher_label})")
        if cfg.rti.enabled:
            print(f"rti      keep {self.keep_fraction:.3f}, {cfg.rti.dense_prefix_blocks} dense prefix / "
                  f"{cfg.rti.dense_suffix_blocks} dense suffix, {cfg.rti.size_buckets} size buckets")
        if f.use_ot:
            # Batch size 1 makes OT a no-op, and the per-bucket map can produce one silently.
            ones = [b for b in self.sampler.bucket_indices
                    if self.sampler.batch_size_for(b) < 2]
            note = f" -- NO-OP in {len(ones)} bucket(s) at batch size 1" if ones else ""
            flow_bits.append(f"optimal transport ON{note}")
        print(f"flow     {', '.join(flow_bits)}")
        if cfg.train.pack_resolutions and not cfg.resolution_schedule.enabled:
            if cfg.train.pack_mode == "tokens" and hasattr(self.sampler, "pack_stats"):
                avg_imgs, avg_toks, oversized = self.sampler.pack_stats()
                extra = f", {oversized} oversized singleton(s)" if oversized else ""
                print(f"packing  MOSS token budget <= {cfg.train.pack_token_budget} tokens "
                      f"(per-token Eq.3 loss, ~{avg_imgs:.2f} imgs/pack, ~{avg_toks:.0f} est tok/pack{extra})")
            else:
                print("packing  legacy fixed sample count (per-sample loss)")
        if cfg.train.compile:
            print(f"compile  {cfg.train.compile} (dynamic={cfg.train.compile_dynamic}, "
                  f"regional={cfg.train.compile_regional}); first steps include compile time")
            if cfg.train.model_family == "moss_image" and cfg.train.gradient_checkpointing:
                boundary = ("inside compile (experimental)" if cfg.train.moss_checkpoint_inside_compile
                            else "outside compile (lower VRAM)")
                print(f"         MOSS checkpoint boundary: {boundary}")
        sched = f"{cfg.schedule.kind}, warmup {cfg.schedule.warmup_steps}, floor {cfg.schedule.min_lr_ratio}"
        if cfg.schedule.kind == "rex":
            sched += f", d={cfg.schedule.d}"
        elif cfg.schedule.kind == "rerex":
            sched += (f", global_d={cfg.schedule.global_d}, local_d={cfg.schedule.local_d}, "
                      f"{cfg.schedule.num_segments} segments, weight_power={cfg.schedule.weight_power}")
        print(f"sched    {sched}")
        if self.hf_patch is not None:
            extra = ""
            if getattr(self, "hf_unpack_2x2", False):
                bn_note = "with FLUX.2 BN stats" if getattr(self, "hf_flux2_bn", None) is not None else "no BN stats"
                extra = f", unpacked 8x ({bn_note})"
            print(f"hf loss  scale {cfg.flow.hf_scale}, exponent {cfg.flow.hf_exponent}, "
                  f"patch {self.hf_patch}{extra}")
        if cfg.curriculum:
            print(cfg.curriculum.report(self.total_steps)
                  + f"\n        mapping {cfg.flow.phase_mapping}")
        if any(p.mode == "texture" for p in cfg.curriculum.phases):
            # Printed because texture mode degrades *silently*: with no slack between source and
            # canvas the crop is forced, energy selection chooses from one candidate, and the run
            # is indistinguishable from one that is actually choosing. Header-only reads, so this
            # costs milliseconds even on thousands of files.
            from PIL import Image as _Image

            from ..data.texture import describe_feasibility
            sizes = []
            # Texture-exempt subsets are never cropped, so including them would describe the crop
            # freedom of images that will never be cropped -- and a regularization set of small
            # flat squares would drag every "fits %" down and invent a "no room to choose" warning
            # about a canvas that is in fact fine for everything it will actually see.
            for p in {e.path for e in self.dataset.entries if e.texture_ok}:
                try:
                    with _Image.open(p) as im:
                        sizes.append(im.size)
                except OSError:
                    continue
            print(describe_feasibility(sizes, cfg.dataset.texture))
        est = estimate_optimizer_bytes(trainable, cfg.optimizer) / 1e9
        if cfg.optimizer.kind == "sinkgd":
            print(f"optim    standalone SinkGD, {cfg.optimizer.sinkhorn_iterations} normalization passes; "
                  "no momentum, vector RMS normalization")
        elif cfg.optimizer.kind == "mnd":
            print(
                f"optim    MND (beta={cfg.optimizer.betas[0]:g}, beta2={cfg.optimizer.mnd_beta2}, "
                f"centered={cfg.optimizer.mnd_centered}, sweeps={cfg.optimizer.mnd_num_sweeps}, "
                f"angular_ball={cfg.optimizer.mnd_angular_ball}, cautious={cfg.optimizer.mnd_cautious})"
            )
        elif cfg.optimizer.kind == "riemannion":
            print(f"optim    Riemannion (betas={cfg.optimizer.betas}, fixed-rank LoRA manifold + FP32/Kahan AdamW fallback)")
        if cfg.optimizer.kind in ("adafactor", "came"):
            norm_mode = self.optimizer.param_groups[0]["norm_mode"]
            print(f"optim    update normalization={norm_mode}")
            if cfg.optimizer.kind == "adafactor":
                group = self.optimizer.param_groups[0]
                print(f"optim    first moment={'ON' if group['use_first_moment'] else 'OFF'} "
                      f"(second beta={group['betas'][1]})")
            if cfg.optimizer.kind == "adafactor" and cfg.adapter.kind != "none" and norm_mode == "relative":
                print("note: Adafactor relative normalization can nearly stall zero-initialized LoRA "
                      "projections at small learning rates. Consider optimizer.norm_mode='rms_clip' "
                      "and tune the learning rate; max_grad_norm is separate.")
        fused = (
            f", fused_groups={self._fused_optimizer.num_groups}"
            if getattr(cfg.optimizer, "fused_optimizer_groups", 0)
            else ""
        )
        print(f"optim    {cfg.optimizer.kind}, state ~{est:.1f}GB "
              f"(quantized={cfg.optimizer.quantize_state}, offload={cfg.optimizer.offload_state}{fused})\n",
              flush=True)

    # -------------------------------------------------------- checkpoints

    def _block_lr_count(self) -> int:
        from .block_lr import block_count_for_family
        return block_count_for_family(getattr(self.cfg.train, "model_family", None))

    def _unwrap(self, module):
        """Strip DDP and torch.compile wrappers before reading a state dict.

        `keep_torch_compile=False` matters: Accelerate defaults it to True, and `compile_regions`
        stamps `_orig_mod` on the root object it returns -- which, because regional compilation
        runs after the DDP wrap, is the DDP module. `extract_model_from_parallel` then sees that
        stamp on the way out and re-attaches the wrapper it had just removed.
        """
        return self.accelerator.unwrap_model(module, keep_torch_compile=False)

    def save(self, tag: str) -> None:
        acc = self.accelerator
        acc.wait_for_everyone()

        # `save_state` is collective -- every rank must call it -- so it happens before the
        # main-process-only export below, not after.
        if self.cfg.train.save_optimizer_state:
            self.save_full_state(tag)

        if not acc.is_main_process:
            return

        cfg = self.cfg
        # sd-scripts' convention: one file per checkpoint, named `<run>-stepNNNNNN.safetensors`,
        # sitting directly in the run directory. A folder per checkpoint made every LoRA in a run
        # share the same filename, so twenty of them could not live in one ComfyUI models folder
        # without being renamed by hand.
        #
        # Only exports that are genuinely ONE file get flattened. A full finetune without
        # `save_native` writes `transformer/` and `text_conditioner/` as diffusers directories, so
        # it keeps a directory -- that is the format's shape, not a naming choice.
        stem = cfg.train.run_name if tag == "final" else f"{cfg.train.run_name}-{tag}"
        single_file = cfg.is_lora or cfg.train.save_native
        dest = self.out_dir if single_file else self.out_dir / stem
        dest.mkdir(parents=True, exist_ok=True)

        # `keep_torch_compile=False` is load-bearing, not tidiness. Accelerate's default is True,
        # and under regional compilation that makes `unwrap_model` re-attach the compiled wrapper
        # it just removed -- returning keys with `module.` at the root and `_orig_mod` inside every
        # block. The export then failed with 560 unmapped keys, at the first checkpoint rather than
        # at startup. `convert.strip_wrappers` catches it too; this stops it happening at all.
        transformer = self._unwrap(self.transformer)
        from ..modeling.export import export_checkpoint
        from ..modeling.checkpoint_metadata import optimizer_snapshot

        # Batch size may vary by resolution tier. Keep that mapping in metadata
        # rather than pretending all updates have a single effective batch size.
        # These are configured full-batch sizes; partial/mixed-tier accumulation
        # groups can contain different actual sample counts.
        batch_scale = cfg.train.gradient_accumulation_steps * acc.num_processes
        batch_size = cfg.train.batch_size
        token_packing = bool(
            getattr(cfg.train, "pack_resolutions", False)
            and getattr(cfg.train, "pack_mode", "samples") == "tokens"
        )
        total_images_seen = int(getattr(self, "total_images_seen", 0))
        total_supervised_tokens = float(getattr(self, "total_supervised_tokens", 0.0))
        if token_packing:
            effective_batch_size = {
                "pack_mode": "tokens",
                "token_budget": cfg.train.pack_token_budget,
                "effective_token_budget": cfg.train.pack_token_budget * batch_scale,
                "measured_avg_images_per_update": (
                    total_images_seen / self.successful_updates if self.successful_updates > 0 else None
                ),
            }
        else:
            effective_batch_size = (
                {tier: size * batch_scale for tier, size in batch_size.items()}
                if isinstance(batch_size, dict) else batch_size * batch_scale
            )
        checkpoint_id = str(uuid.uuid4())
        runtime = optimizer_snapshot(self.optimizer)
        applied_lrs = getattr(self, "_last_update_lrs", None)
        if applied_lrs is not None:
            runtime["last_applied_lrs"] = [float(v) for v in applied_lrs]
            runtime["next_scheduled_lrs"] = [
                g["settings"].get("lr") for g in runtime.get("optimizer_groups", [])
            ]
            if len(applied_lrs) == len(runtime.get("optimizer_groups", [])):
                for group_meta, applied_lr in zip(runtime["optimizer_groups"], applied_lrs):
                    group_meta["settings"]["lr"] = float(applied_lr)
        runtime["checkpoint_id"] = checkpoint_id
        runtime['block_lr_multipliers'] = cfg.block_lr.expanded(self._block_lr_count())
        timing = self.timing.snapshot()
        runtime.update(timing)
        if cfg.resolution_schedule.enabled:
            runtime['resolution_schedule_state'] = self._resolution_state()
        runtime.update(
            save_tag=tag,
            seed=cfg.train.seed,
            seed_randomized=getattr(self, "_seed_source", "fixed") == "random",
            successful_updates=self.successful_updates, skipped_updates=self.skipped_updates,
            source_checkpoint=self.source_checkpoint,
            world_size=acc.num_processes,
            effective_batch_size=effective_batch_size,
            total_images_seen=total_images_seen,
            total_supervised_tokens=total_supervised_tokens,
        )
        if token_packing:
            runtime["pack_mode"] = "tokens"
            runtime["pack_token_budget"] = cfg.train.pack_token_budget
            sampler = getattr(self, "sampler", None)
            if sampler is not None and hasattr(sampler, "pack_stats"):
                avg_imgs, avg_toks, oversized = sampler.pack_stats()
                runtime["token_pack_stats"] = {
                    "avg_images_per_pack": avg_imgs,
                    "avg_tokens_per_pack": avg_toks,
                    "oversized_singletons": oversized,
                }
        if getattr(self, "adapter_initialization", None) is not None:
            runtime['adapter_initialization'] = self.adapter_initialization
        offloader = getattr(transformer, '_activation_offloader', None)
        if offloader is not None:
            runtime['activation_offload_peak_host_bytes_rank0'] = offloader.peak_bytes
        if self.rti_interface is not None:
            runtime.update(rti_keep_fraction=self.keep_fraction, rti_phase=self.rti_phase)
        export_dtype = _DTYPES[cfg.train.save_dtype] if cfg.train.save_dtype else self.dtype
        n = export_checkpoint(transformer, dest, stem, cfg, export_dtype, self.global_step,
                              runtime=runtime)

        written = dest / f"{stem}.safetensors" if single_file else dest
        # `state.json` lives beside the optimizer state, which is the only thing that reads it.
        # A flat single-file checkpoint carries its step in the safetensors metadata instead, so an
        # inference-only export is one file with nothing to keep in sync alongside it.
        if cfg.train.save_optimizer_state:
            (self.out_dir / f"{stem}-state" / "state.json").write_text(
                json.dumps({
                    "checkpoint_id": checkpoint_id,
                    "run_name": cfg.train.run_name,
                    "seed": cfg.train.seed,
                    "global_step": self.global_step,
                    "tensors": n,
                    "successful_updates": self.successful_updates,
                    "skipped_updates": self.skipped_updates,
                    "consecutive_nonfinite": getattr(self, "consecutive_nonfinite", 0),
                    "fp16_loss_scale": float(
                        getattr(self, "fp16_loss_scale", 1024.0 if self.dtype == torch.float16 else 1.0)
                    ),
                    "fp16_growth_tracker": int(getattr(self, "_fp16_growth_tracker", 0)),
                    "total_images_seen": total_images_seen,
                    "total_supervised_tokens": total_supervised_tokens,
                    "last_update_lrs": [float(v) for v in applied_lrs] if applied_lrs is not None else None,
                    "source_checkpoint": self.source_checkpoint,
                    "adapter_initialization": getattr(self, "adapter_initialization", None),
                    "training_timing": timing,
                    "flow_rng_version": self.flow_rng.version,
                    "block_lr_multipliers": cfg.block_lr.expanded(self._block_lr_count()),
                    "quant_state": self._quant_resume_state(),
                    "adapter_state": self._adapter_resume_state(),
                    "optimizer_groups_state": self._optimizer_resume_state(),
                    "resolution_schedule_state": self._resolution_state(),
                    "sampling_state": self._sampling_state(),
                }, indent=2)
            )
        _emit(self, f"saved {written} ({n} tensors)")
        if tag == "final":
            # GUI queue snapshots only after a successful final checkpoint write.
            _emit(self, "BLUFLOW_FINAL_SAVE " + json.dumps({
                "output_dir": str(self.out_dir.resolve()), "step": self.global_step,
            }))
        self._prune_checkpoints()

    @staticmethod
    def _quantized_layer_names(module) -> list[str]:
        if module is None:
            return []
        try:
            from sdnq.layers import SDNQLayer, SDNQLinear
            sdnq_types = (SDNQLinear, SDNQLayer)
        except Exception:
            sdnq_types = ()
        try:
            from sdnq.training import SDNQTensor
        except Exception:
            SDNQTensor = ()
        names = []
        for name, m in module.named_modules():
            w = getattr(m, "weight", None)
            if (
                (sdnq_types and isinstance(m, sdnq_types))
                or getattr(m, "_trainer_convrot", False)
                or getattr(m, "_trainer_sdnq_matmul", False)
                or (SDNQTensor and w is not None and isinstance(w, SDNQTensor))
            ):
                names.append(name)
        return names

    def _quant_resume_state(self) -> dict | None:
        qcfg = getattr(self.cfg, "quant", None)
        if qcfg is None:
            return None
        transformer = (
            self._unwrap(self.transformer)
            if getattr(self, "transformer", None) is not None
            else None
        )
        names = self._quantized_layer_names(transformer)
        return {
            "mode": qcfg.mode,
            "backend": getattr(qcfg, "backend", "sdnq"),
            "weights_dtype": getattr(qcfg, "weights_dtype", None),
            "group_size": getattr(qcfg, "group_size", None),
            "use_hadamard": bool(getattr(qcfg, "use_hadamard", False)),
            "skip_policy": getattr(qcfg, "skip_policy", "default"),
            "extra_skip": list(getattr(qcfg, "extra_skip", []) or []),
            "quantized_layer_count": len(names),
            "quantized_layer_names": names,
        }

    def _check_quant_resume(self, saved_quant: dict | None) -> None:
        if saved_quant is None:
            return
        current = self._quant_resume_state()
        if current is None:
            return
        always_keys = ("mode", "quantized_layer_count", "quantized_layer_names")
        quant_keys = (
            "mode",
            "backend",
            "weights_dtype",
            "group_size",
            "use_hadamard",
            "skip_policy",
            "extra_skip",
            "quantized_layer_count",
            "quantized_layer_names",
        )
        keys = quant_keys if (saved_quant.get("mode") != "none" or current.get("mode") != "none") else always_keys
        diffs = []
        for k in keys:
            if saved_quant.get(k) != current.get(k):
                if k == "quantized_layer_names":
                    diffs.append(
                        f"{k} ({len(saved_quant.get(k) or [])} saved vs {len(current.get(k) or [])} current)"
                    )
                else:
                    diffs.append(f"{k}: saved={saved_quant.get(k)!r} vs current={current.get(k)!r}")
        if diffs:
            raise ValueError(
                "Full-state resume quantization layout changed ("
                + "; ".join(diffs)
                + "). Reloading quantized state across incompatible layouts corrupts weights; "
                "use weights-only continuation (train.resume_mode='weights' for adapters, or start "
                "a fresh run with train.transformer_path set to the exported checkpoint for full finetuning)."
            )

    def _adapter_resume_state(self) -> dict | None:
        acfg = getattr(self.cfg, "adapter", None)
        if acfg is None:
            return None
        kind = acfg.kind
        if kind == "none":
            return {"kind": "none"}
        is_lyc = kind == "lycoris_lora"
        is_lokr = kind == "lokr" or (is_lyc and acfg.lycoris_algo == "lokr")
        return {
            "kind": kind,
            "lycoris_algo": acfg.lycoris_algo if is_lyc else None,
            "rank": int(acfg.rank),
            "alpha": float(acfg.alpha),
            "lycoris_wd_on_output": bool(acfg.lycoris_wd_on_output) if is_lyc else None,
            "loraplus_lr_ratio": float(acfg.loraplus_lr_ratio) if kind == "lora" else 1.0,
            "lycoris_bypass": bool(acfg.lycoris_bypass) if is_lyc else None,
            "lokr_factor": int(acfg.lokr_factor) if is_lokr else None,
            "lokr_decompose_both": bool(acfg.lokr_decompose_both) if is_lokr else None,
            "moss_train_text_refiner": bool(acfg.moss_train_text_refiner),
            "anima_train_llm_adapter": bool(acfg.anima_train_llm_adapter),
        }

    def _check_adapter_resume(self, saved_adapter: dict | None) -> None:
        if saved_adapter is None:
            return
        current = self._adapter_resume_state()
        if current is None:
            return
        if saved_adapter.get("kind") != current.get("kind"):
            raise ValueError(
                f"Full-state resume adapter kind changed (saved={saved_adapter.get('kind')!r} "
                f"vs current={current.get('kind')!r}); use weights-only continuation "
                f"(train.resume_mode='weights') to start a new phase."
            )
        if current.get("kind") == "none":
            return
        diffs = []
        for k in (
            "lycoris_algo",
            "rank",
            "alpha",
            "lycoris_wd_on_output",
            "loraplus_lr_ratio",
            "lycoris_bypass",
            "lokr_factor",
            "lokr_decompose_both",
            "moss_train_text_refiner",
            "anima_train_llm_adapter",
        ):
            sv = False if (k == "anima_train_llm_adapter" and k not in saved_adapter) else saved_adapter.get(k)
            cv = current.get(k)
            if isinstance(sv, (int, float)) and isinstance(cv, (int, float)) and not isinstance(sv, bool) and not isinstance(cv, bool):
                same = math.isclose(float(sv), float(cv), rel_tol=1e-12, abs_tol=0.0)
            else:
                same = sv == cv
            if not same:
                diffs.append(f"{k}: saved={sv!r} vs current={cv!r}")
        if diffs:
            raise ValueError(
                "Full-state resume adapter settings changed ("
                + "; ".join(diffs)
                + "); use weights-only continuation (train.resume_mode='weights') to start a new phase."
            )

    def _optimizer_resume_state(self) -> dict | None:
        opt_cfg = getattr(self.cfg, "optimizer", None)
        opt = getattr(self, "optimizer", None)
        if opt_cfg is None or opt is None:
            return None
        while hasattr(opt, "optimizer"):
            opt = opt.optimizer
        transformer = (
            self._unwrap(self.transformer)
            if getattr(self, "transformer", None) is not None
            else None
        )
        name_by_id: dict[int, str] = {}
        if transformer is not None:
            name_by_id = {id(p): n for n, p in transformer.named_parameters()}
        if getattr(self, "text_encoder", None) is not None:
            for n, p in self.text_encoder.named_parameters():
                name_by_id.setdefault(id(p), f"text_encoder.{n}")
        groups = []
        for g_idx, g in enumerate(opt.param_groups):
            params = [
                [name_by_id.get(id(p), f"<unnamed:{g_idx}:{p_idx}>"), [int(d) for d in p.shape]]
                for p_idx, p in enumerate(g["params"])
            ]
            peak_lr = g.get("initial_lr", g.get("lr", opt_cfg.lr))
            wd = g.get("weight_decay", opt_cfg.weight_decay)
            groups.append({
                "params": params,
                "lr": float(peak_lr) if peak_lr is not None else None,
                "weight_decay": float(wd) if wd is not None else None,
            })
        return {
            "kind": opt_cfg.kind,
            "fused_optimizer_groups": int(getattr(opt_cfg, "fused_optimizer_groups", 0)),
            "gradient_release": bool(getattr(opt_cfg, "gradient_release", False)),
            "groups": groups,
        }

    def _check_optimizer_resume(self, saved_opt: dict | None) -> None:
        if saved_opt is None:
            return
        current = self._optimizer_resume_state()
        if current is None:
            return
        for key in ("kind", "fused_optimizer_groups", "gradient_release"):
            if saved_opt.get(key) != current.get(key):
                raise ValueError(
                    f"Full-state resume optimizer {key} changed "
                    f"(saved={saved_opt.get(key)!r} vs current={current.get(key)!r}); "
                    "use weights-only continuation (train.resume_mode='weights' for adapters, or "
                    "a fresh run from the exported checkpoint for full finetuning)."
                )
        saved_groups = saved_opt.get("groups") or []
        curr_groups = current.get("groups") or []
        if len(saved_groups) != len(curr_groups):
            raise ValueError(
                f"Full-state resume optimizer group count changed "
                f"(saved={len(saved_groups)} vs current={len(curr_groups)}); "
                "use weights-only continuation (train.resume_mode='weights') to change LR/group structure."
            )
        for idx, (sg, cg) in enumerate(zip(saved_groups, curr_groups)):
            if sg.get("params") != cg.get("params"):
                raise ValueError(
                    f"Full-state resume optimizer group {idx} parameter order/shapes changed "
                    f"(saved {len(sg.get('params') or [])} params vs current {len(cg.get('params') or [])}); "
                    "use weights-only continuation (train.resume_mode='weights') to avoid corrupting optimizer moments."
                )
            for field_name in ("lr", "weight_decay"):
                sv, cv = sg.get(field_name), cg.get(field_name)
                if sv is None or cv is None:
                    same = sv == cv
                else:
                    same = math.isclose(float(sv), float(cv), rel_tol=1e-12, abs_tol=0.0)
                if not same:
                    raise ValueError(
                        f"Full-state resume optimizer group {idx} peak {field_name} changed "
                        f"(saved={sv!r} vs current={cv!r}); "
                        "use weights-only continuation (train.resume_mode='weights') to start a new LR/decay plan."
                    )

    @staticmethod
    def _verify_legacy_run_ownership(paths: list[Path], run_name: str) -> bool:
        """Confirm unprefixed legacy entries belong to `run_name` before pruning."""
        verified = False
        for p in paths:
            if p.is_dir():
                state_path = p / "state.json"
                if state_path.is_file():
                    try:
                        data = json.loads(state_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError):
                        continue
                    recorded = data.get("run_name") if isinstance(data, dict) else None
                    if recorded is not None:
                        if recorded != run_name:
                            return False
                        verified = True
                candidates = [p / "transformer" / "diffusion_pytorch_model.safetensors"]
            elif p.is_file() and p.suffix == ".safetensors":
                candidates = [p]
            else:
                candidates = []
            for sf in candidates:
                if not sf.is_file():
                    continue
                try:
                    from safetensors import safe_open
                    with safe_open(str(sf), framework="pt") as f:
                        meta = f.metadata() or {}
                except Exception:
                    continue
                recorded = meta.get("run")
                if recorded is not None:
                    if recorded != run_name:
                        return False
                    verified = True
        return verified

    def _prune_checkpoints(self) -> None:
        """Keep only the newest `keep_last_n` periodic checkpoints.

        Deliberately narrow, because this deletes. A candidate must carry THIS run's name and a
        periodic tag (`-epochNNN` / `-stepNNNNNN`); `final` -- which is the bare run name, with no
        tag -- and anything else in the directory are never candidates. Unprefixed legacy entries
        are only pruned when sibling `state.json` or safetensors metadata verifies ownership by
        this run. Ordering is by the recorded step rather than mtime, so a resumed run cannot
        delete the wrong one, and epoch-tagged and step-tagged checkpoints order correctly against
        each other.

        Everything belonging to one checkpoint is removed together: the file, its `_te` sibling,
        and its `-state` directory. Directory-form checkpoints (a full finetune without
        `save_native`, and anything written before the layout was flattened) are still recognised,
        so `keep_last_n` does not quietly stop pruning an existing run.
        """
        keep = self.cfg.train.keep_last_n
        if not keep or keep < 1:
            return

        run_name = self.cfg.train.run_name
        run = re.escape(run_name)
        prefixed = re.compile(rf"{run}-(epoch|step)(\d+)$")
        legacy = re.compile(r"(epoch|step)(\d+)$")
        prefixed_groups: dict[tuple[str, int], list[Path]] = {}
        legacy_groups: dict[tuple[str, int], list[Path]] = {}
        for entry in self.out_dir.iterdir():
            name = entry.name
            if entry.is_file():
                if entry.suffix not in (".safetensors", ".json"):
                    continue
                name = entry.stem.removesuffix("_te")
            elif name.endswith("-state"):
                name = name[: -len("-state")]
            # Never prune the final checkpoint stem (or its _te/.json/-state siblings),
            # even when run_name itself looks like `epoch001` or `step001`.
            if name == run_name:
                continue
            m = prefixed.fullmatch(name)
            if m:
                prefixed_groups.setdefault((m.group(1), int(m.group(2))), []).append(entry)
                continue
            m_leg = legacy.fullmatch(name)
            if m_leg:
                legacy_groups.setdefault((m_leg.group(1), int(m_leg.group(2))), []).append(entry)

        groups: dict[tuple[str, str, int], list[Path]] = {
            ("prefixed", k, n): ps for (k, n), ps in prefixed_groups.items()
        }
        for (k, n), ps in legacy_groups.items():
            if self._verify_legacy_run_ownership(ps, run_name):
                groups[("legacy", k, n)] = ps

        # An epoch tag counts epochs and a step tag counts steps, so the two are not comparable as
        # raw numbers. `state.json` carries the true global_step where it exists; otherwise the
        # safetensors metadata does; otherwise fall back to the tag number, which is correct within
        # a single tag kind and is the only case that can mix.
        def ordinal(kind: str, num: int, paths: list[Path]) -> int:
            for p in paths:
                state = (p / "state.json") if p.is_dir() else None
                if state is not None and state.exists():
                    try:
                        return int(json.loads(state.read_text())["global_step"])
                    except (ValueError, KeyError, TypeError):
                        pass
                sf = (
                    p
                    if p.is_file() and p.suffix == ".safetensors"
                    else (p / "transformer" / "diffusion_pytorch_model.safetensors" if p.is_dir() else None)
                )
                if sf is not None and sf.is_file():
                    try:
                        from safetensors import safe_open
                        with safe_open(str(sf), framework="pt") as f:
                            step = (f.metadata() or {}).get("step")
                        if step is not None:
                            return int(step)
                    except Exception:
                        pass
            return num if kind == "step" else num * max(1, self.steps_per_epoch)

        ranked = sorted(
            (ordinal(k, n, ps), (src, k, n), ps)
            for (src, k, n), ps in groups.items()
        )
        for _, _, paths in ranked[:-keep]:
            for p in paths:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                _emit(self, f"pruned {p} (keep_last_n={keep})")

    def save_full_state(self, tag: str) -> None:
        """Optimizer + scheduler + weights, for resuming. Separate from `save` because the
        exported checkpoint deliberately drops optimizer state -- it is for inference -- and a
        resume that silently restarted the moments would quietly change the training dynamics.

        Sits in `<run>-<tag>-state/` beside the flat checkpoint rather than inside it: accelerate
        writes a directory, and a directory cannot live inside a `.safetensors` file.
        """
        stem = self.cfg.train.run_name if tag == "final" else f"{self.cfg.train.run_name}-{tag}"
        dest = self.out_dir / f"{stem}-state" / "accelerator"
        # SDNQTensor is a wrapper without ordinary tensor storage. Native
        # torch serialization preserves its quantized payload and metadata.
        self.accelerator.save_state(str(dest), safe_serialization=self.cfg.quant.mode != 'training')
        # Accelerate custom-object files are main-rank saves; these streams differ
        # per rank, so each process writes its own state explicitly.
        self.flow_rng.save(dest)
        self.accelerator.wait_for_everyone()

    def _resume(self, path: str) -> None:
        p = Path(path)
        resolved_from_file = None
        expected_checkpoint_id = None
        # Accept the checkpoint FILE as well as its state directory. Under the flat layout the
        # thing a user has in hand is `<run>-step000060.safetensors`, and pointing `resume_from` at
        # it is the obvious move -- so it resolves to the sibling `-state` directory rather than
        # erroring about a state.json that was never meant to sit next to it.
        if p.is_file() and p.suffix == ".safetensors":
            resolved_from_file = p
            from safetensors import safe_open
            with safe_open(str(p), framework="pt") as handle:
                file_meta = handle.metadata() or {}
            ts_raw = file_meta.get("training_state")
            if ts_raw:
                try:
                    expected_checkpoint_id = json.loads(ts_raw).get("checkpoint_id")
                except (ValueError, TypeError):
                    expected_checkpoint_id = None
            sibling = p.with_name(p.stem.removesuffix("_te") + "-state")
            if not sibling.exists():
                raise FileNotFoundError(
                    f"{p} has no optimizer state beside it (expected {sibling}). It was written "
                    f"with save_optimizer_state disabled, so it can be used for inference but not "
                    f"resumed."
                )
            p = sibling

        state_file = p / "state.json"
        if not state_file.exists():
            raise FileNotFoundError(f"no state.json in {p}; not a checkpoint directory")

        acc_dir = p / "accelerator"
        if not acc_dir.exists():
            raise FileNotFoundError(
                f"{p} has no saved optimizer state (expected {acc_dir}). It was written with "
                f"save_full_state disabled, so it can be used for inference but not resumed."
            )
        saved_state = json.loads(state_file.read_text())
        if resolved_from_file is not None:
            saved_checkpoint_id = saved_state.get("checkpoint_id")
            if (expected_checkpoint_id is not None or saved_checkpoint_id is not None) and (
                expected_checkpoint_id != saved_checkpoint_id
            ):
                raise ValueError(
                    f"Checkpoint mismatch: {resolved_from_file} has checkpoint_id={expected_checkpoint_id!r}, "
                    f"but sibling state directory {p} has checkpoint_id={saved_checkpoint_id!r}. "
                    f"The -state directory is stale (likely from an earlier run or overwrite with "
                    f"save_optimizer_state=false). Use weights-only continuation (train.resume_mode='weights') "
                    f"or point train.resume_from at a matching checkpoint pair."
                )
        self.cfg.block_lr.check_resume(
            saved_state.get('block_lr_multipliers'), block_count=self._block_lr_count()
        )
        self._check_quant_resume(saved_state.get("quant_state"))
        self._check_adapter_resume(saved_state.get("adapter_state"))
        self._check_optimizer_resume(saved_state.get("optimizer_groups_state"))
        sampling = saved_state.get('sampling_state')
        current_sampling_id = getattr(self, 'sampling_identity', None)
        requires_sampling_state = (
            getattr(getattr(self, 'dataset', None), 'weighted', False)
            or (
                getattr(self.cfg.train, 'pack_resolutions', False)
                and getattr(self.cfg.train, 'pack_mode', 'samples') == 'tokens'
            )
        ) and not self.cfg.resolution_schedule.enabled
        if sampling is not None:
            if not current_sampling_id:
                raise ValueError(
                    'Full-state resume must preserve sampling/packing mode; use weights-only for a new plan'
                )
            if sampling['identity'] != current_sampling_id:
                raise ValueError(
                    'Resume dataset weighting/data/batching changed; use weights-only for a new plan'
                )
        elif requires_sampling_state:
            raise ValueError(
                'Full-state resume must preserve dataset weighting and token-packing mode; use weights-only for a new plan'
            )
        staged = saved_state.get('resolution_schedule_state')
        if bool(staged) != self.cfg.resolution_schedule.enabled:
            raise ValueError('Full-state resume must preserve staged-resolution mode; use weights-only to start a new plan')
        if staged:
            saved_tc = staged.get('tier_collapse')
            if saved_tc is not None and saved_tc != self.cfg.dataset.tier_collapse:
                raise ValueError(
                    f"Staged resume dataset.tier_collapse changed ({saved_tc!r} -> "
                    f"{self.cfg.dataset.tier_collapse!r}); use weights-only for a new plan"
                )
            if staged['identity'] != self.sampler.identity:
                raise ValueError('Staged resume plan/data/batch size/GPU count changed; use weights-only for a new plan')
            expected_curve = asdict(self.cfg.schedule) if self.cfg.resolution_schedule.restart_lr_each_stage else None
            if staged.get('stage_lr_schedule') != expected_curve:
                raise ValueError('Staged resume LR restart settings changed; use weights-only for a new plan')
            multipliers = [s.lr_mul for s in self.cfg.resolution_schedule.stages]
            if staged.get('lr_multipliers', [1.0] * len(multipliers)) != multipliers:
                raise ValueError('Staged resume LR multipliers changed; use weights-only for a new plan')
            self.stage_index, self.stage_cursor = staged['stage'], staged['cursor']
            self.stage_epoch = staged.get('epoch', 0)
            self.stage_images, self.stage_attempts = staged['images'], staged['attempts']
        self.timing.resume(saved_state.get("training_timing"))
        self.adapter_initialization = saved_state.get("adapter_initialization")
        self.flow_rng.load(acc_dir, required='flow_rng_version' in saved_state)
        from sdnq.training import SDNQTensor
        from sdnq.dequantizer import SDNQDequantizer
        with torch.serialization.safe_globals([SDNQTensor, SDNQDequantizer]):
            self.accelerator.load_state(str(acc_dir))

        self.global_step = saved_state["global_step"]
        self.skipped_updates = saved_state.get("skipped_updates", 0)
        self.successful_updates = saved_state.get("successful_updates", self.global_step - self.skipped_updates)
        self.consecutive_nonfinite = int(saved_state.get("consecutive_nonfinite", 0))
        default_fp16_scale = 1024.0 if getattr(self, "dtype", None) == torch.float16 else 1.0
        saved_fp16_scale = saved_state.get("fp16_loss_scale", default_fp16_scale)
        if (
            getattr(self, "dtype", None) == torch.float16
            and not isinstance(saved_fp16_scale, bool)
            and isinstance(saved_fp16_scale, (int, float))
            and math.isfinite(float(saved_fp16_scale))
            and float(saved_fp16_scale) > 0.0
        ):
            self.fp16_loss_scale = float(saved_fp16_scale)
        else:
            self.fp16_loss_scale = default_fp16_scale
        saved_fp16_tracker = saved_state.get("fp16_growth_tracker", 0)
        self._fp16_growth_tracker = (
            int(saved_fp16_tracker)
            if (
                getattr(self, "dtype", None) == torch.float16
                and not isinstance(saved_fp16_tracker, bool)
                and isinstance(saved_fp16_tracker, int)
                and saved_fp16_tracker >= 0
            )
            else 0
        )
        self.total_images_seen = int(saved_state.get("total_images_seen", 0))
        self.total_supervised_tokens = float(saved_state.get("total_supervised_tokens", 0.0))
        self._last_update_lrs = saved_state.get("last_update_lrs")
        if saved_state.get('source_checkpoint') is not None:
            self.source_checkpoint = saved_state['source_checkpoint']
        elif self.source_checkpoint is not None:
            # Old resume states cannot establish the original training source.
            self.source_checkpoint = dict(self.source_checkpoint,
                role='initialization_before_legacy_resume',
                original_training_source_verified=False, resume_from=str(p.resolve()))
        if self.cfg.resolution_schedule.enabled:
            self.start_epoch = self.resume_skip_batches = 0
            self._micro = self.global_step * self.cfg.train.gradient_accumulation_steps
            unit = 'planned update' if self.cfg.resolution_schedule.epoch_based else 'successful update'
            self.accelerator.print(f'resumed at {unit} {self.global_step}; staged data cursor {self.stage_cursor}')
            return
        if sampling:
            self.start_epoch, self.resume_skip_batches = sampling['epoch'], sampling['cursor']
            self.data_epoch, self.data_cursor = sampling['epoch'], sampling['cursor']
            self._micro = sampling.get('micro', self.global_step * self.cfg.train.gradient_accumulation_steps)
            self.accelerator.print(
                f"resumed at step {self.global_step} (epoch {self.start_epoch}, cursor {self.resume_skip_batches})"
            )
            return
        self.start_epoch = self.global_step // max(1, self.steps_per_epoch)
        self.resume_skip_batches = ((self.global_step % max(1, self.steps_per_epoch))
                                    * self.cfg.train.gradient_accumulation_steps)
        self.data_epoch = self.start_epoch
        self.data_cursor = self.resume_skip_batches
        self._micro = self.global_step * self.cfg.train.gradient_accumulation_steps
        self.accelerator.print(f"resumed at step {self.global_step} (epoch {self.start_epoch})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Mage-Flow")
    ap.add_argument("config", help="path to a TOML config")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and run one step (one per resolution stage in staged mode), then exit without saving")
    ap.add_argument("--max-steps", type=int, default=None, help="override train.max_steps")
    ap.add_argument("--no-save", action="store_true", help="benchmark without writing checkpoints")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_steps is not None:
        if cfg.resolution_schedule.enabled and cfg.resolution_schedule.unit == 'stage_epochs':
            ap.error('--max-steps cannot override explicit stage epochs; choose a step-share plan instead')
        cfg.train.max_steps = args.max_steps
        cfg.resolution_schedule.unit = 'steps'
    if args.dry_run:
        if cfg.resolution_schedule.enabled:
            count = len(cfg.resolution_schedule.stages)
            cfg.train.max_steps = count
            cfg.resolution_schedule.unit = 'steps'
            cfg.resolution_schedule.stages = [replace(s, share=1 / count, epochs=None) for s in cfg.resolution_schedule.stages]
        else:
            cfg.train.max_steps = 1
            cfg.train.epochs = 1
    if args.dry_run or args.no_save:
        cfg.resolution_schedule.save_stage_end = False
        cfg.train.save_every_epochs = None
        cfg.train.save_every_steps = None
        cfg.train.skip_final_save = True

    cfg.resolution_schedule.validate(cfg)
    Trainer(cfg, config_path=args.config).train()


if __name__ == "__main__":
    main()
