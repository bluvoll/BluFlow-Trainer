"""Comprehensive unit tests for Colab Tesla T4 (SM 7.5) FP16 training, guards,
dynamic loss scaling, lightweight LoRA checkpointing, and Workstreams A/B/C/D fixes.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from torch import nn

from trainer.data.caption import CaptionConfig
from trainer.data.caption_variations import CaptionVariationCache, _encoder_fingerprint_payload
from trainer.data.dataset import DatasetConfig
from trainer.gui import bridge
from trainer.modeling.anima import FinalLayer
from trainer.modeling.moss_image import MOSSImage, MOSSParams
from trainer.tools import cache_latents
from trainer.training import attention_check
from trainer.training.config import (
    Config,
    OptimizerConfig,
    SelfFlowConfig,
    TrainConfig,
    load_config,
    validate_model_options,
)
from trainer.training.gradient_alignment import GradientAligner
from trainer.training.optim import _SDNQ_KINDS, build_optimizer
from trainer.training.params import AdapterConfig
from trainer.training.quant import QuantConfig
from trainer.training.resolution_schedule import ResolutionSchedule, ResolutionStage
from trainer.training.riemannion import apply_riemann_loi
from trainer.training.train import (
    Trainer,
    _adapter_checkpoint_state_dict,
    _trim_host_memory,
    _validate_gpu_precision_support,
)
from trainer.ui_core.simple_mode import (
    _gpu_supports_ampere_features,
    default_bucketing_attention,
    default_packed_attention,
    simple_defaults,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_cuda_device(
    monkeypatch,
    *,
    capability: tuple[int, int],
    name: str,
    bf16_hw: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev=None: name)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: bf16_hw if not including_emulation else True,
    )


class _ToyLoRALinear(nn.Module):
    """Minimal PEFT-compatible LoRA linear layer with a frozen base weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 4.0,
        *,
        base_dtype: torch.dtype = torch.float32,
        adapter_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=base_dtype)
        self.base_layer.weight.requires_grad_(False)
        self.r = {"default": rank}
        self.lora_alpha = {"default": alpha}
        self.scaling = {"default": float(alpha) / float(rank)}
        self.lora_A = nn.ModuleDict(
            {"default": nn.Linear(in_features, rank, bias=False, dtype=adapter_dtype)}
        )
        self.lora_B = nn.ModuleDict(
            {"default": nn.Linear(rank, out_features, bias=False, dtype=adapter_dtype)}
        )
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x.to(self.base_layer.weight.dtype))
        x_a = x.to(self.lora_A["default"].weight.dtype)
        delta = self.lora_B["default"](self.lora_A["default"](x_a))
        return base.float() + self.scaling["default"] * delta.float()


class _ToyLoRAModel(nn.Module):
    def __init__(
        self,
        dim: int = 16,
        rank: int = 4,
        *,
        base_dtype: torch.dtype = torch.float32,
        adapter_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.proj1 = _ToyLoRALinear(
            dim, dim, rank=rank, alpha=float(rank), base_dtype=base_dtype, adapter_dtype=adapter_dtype
        )
        self.proj2 = _ToyLoRALinear(
            dim, dim, rank=rank, alpha=float(rank), base_dtype=base_dtype, adapter_dtype=adapter_dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(torch.relu(self.proj1(x)))


def _make_stub_trainer(
    *,
    model: nn.Module,
    batches: list[dict],
    dtype: torch.dtype = torch.float16,
    grad_align: str = "none",
    grad_align_steps: int = 2,
    grad_accum: int = 1,
    max_steps: int = 2,
    nonfinite_patience: int = 3,
    lr: float = 1e-2,
    max_grad_norm: float = 0.0,
    step_fn=None,
) -> Trainer:
    """Build a minimal real-Accelerator CPU Trainer stub to exercise Trainer.train() end to end."""
    t = Trainer.__new__(Trainer)
    dtype_name = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}[dtype]
    t.cfg = Config(
        train=TrainConfig(
            dtype=dtype_name,
            epochs=1,
            max_steps=max_steps,
            batch_size=len(batches[0]["captions"]),
            gradient_accumulation_steps=grad_accum,
            grad_align=grad_align,
            grad_align_eta=0.1,
            grad_align_steps=grad_align_steps,
            grad_align_targets="lora" if grad_align != "none" else "all",
            nonfinite_patience=nonfinite_patience,
            skip_final_save=True,
            save_every_epochs=None,
            save_every_steps=None,
            progress="off",
        ),
        adapter=AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32"),
        optimizer=OptimizerConfig(kind="adamw", lr=lr, weight_decay=0.0, max_grad_norm=max_grad_norm),
        dataset=DatasetConfig(path="/unused"),
        quant=QuantConfig(mode="none"),
    )
    t.dtype = dtype
    t.accelerator = Accelerator(gradient_accumulation_steps=grad_accum, mixed_precision="no", cpu=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(trainable, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
    t.transformer, t.optimizer, t.scheduler = t.accelerator.prepare(model, opt, sched)
    t.text_encoder = None
    t.loader = batches
    t.sampler = SimpleNamespace(set_epoch=lambda _e: None)
    t.dataset = SimpleNamespace(entries=[])
    t.grad_aligner = (
        GradientAligner(
            mode=grad_align,
            eta=0.1,
            inner_steps=grad_align_steps,
            targets="lora",
            model=t.transformer,
            sync_grads=False,
        )
        if grad_align != "none"
        else None
    )
    t.phase = None
    t.rti_budget = None
    t.rti_interface = None
    t.keep_fraction = 1.0
    t.rti_phase = None
    t.self_flow_ema = None
    t.perceptual = None
    t.adversarial = None
    t.paired_texture = None
    t.preserver = None
    t.slider = None
    t.keymask_matcher = None
    t.last_stats = {}
    t.last_preserve = None
    t.last_grad_norm = None
    t.successful_updates = 0
    t.skipped_updates = 0
    t.consecutive_nonfinite = 0
    t.total_images_seen = 0
    t.total_supervised_tokens = 0.0
    t.global_step = 0
    t.start_epoch = 0
    t.resume_skip_batches = 0
    t.total_steps = max_steps
    t.steps_per_epoch = max_steps
    t._last_update_lrs = None
    t._eta_anchor = None
    t.bar = None
    t.progress_mode = "off"
    t.fp16_loss_scale = 1024.0 if dtype == torch.float16 else 1.0
    t._fp16_growth_tracker = 0
    t._fp16_growth_interval = 200
    t._fp16_min_scale = 1.0
    t._fp16_max_scale = 65536.0
    t._report = lambda: None
    t._log = lambda *a, **k: None
    t.save = lambda *a, **k: None
    if step_fn is not None:
        t._step = step_fn
    else:
        def _default_step(batch: dict):
            x = batch["x"]
            y = batch["y"]
            pred = t.transformer(x)
            return (pred - y).square().mean(), None

        t._step = _default_step
    return t


# ---------------------------------------------------------------------------
# 1. SM 7.5 BF16 guard (_validate_gpu_precision_support)
# ---------------------------------------------------------------------------


def test_sm75_bf16_guard_rejects_all_bf16_fields_and_allows_fp16(monkeypatch):
    _mock_cuda_device(monkeypatch, capability=(7, 5), name="Tesla T4", bf16_hw=False)

    # 1) train.dtype = bfloat16
    cfg_train_bf16 = Config(
        train=TrainConfig(dtype="bfloat16"),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match=r"Tesla T4.*SM 7\.5") as exc_info:
        _validate_gpu_precision_support(cfg_train_bf16, "cuda:0")
    msg = str(exc_info.value)
    assert "train.dtype = 'bfloat16'" in msg
    assert "float16" in msg and "float32" in msg and "sdpa" in msg

    # 2) adapter.dtype = bfloat16 (when is_lora)
    cfg_adapter_bf16 = Config(
        train=TrainConfig(dtype="float16"),
        adapter=AdapterConfig(kind="lora", dtype="bfloat16"),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match=r"adapter\.dtype = 'bfloat16'"):
        _validate_gpu_precision_support(cfg_adapter_bf16, "cuda:0")

    # 3) train.compressed_adaln_dtype = bfloat16
    cfg_adaln_bf16 = Config(
        train=TrainConfig(dtype="float16", compressed_adaln_dtype="bfloat16"),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match=r"compressed_adaln_dtype = 'bfloat16'"):
        _validate_gpu_precision_support(cfg_adaln_bf16, "cuda:0")

    # 4) self_flow.ema_dtype = bfloat16 when self_flow.enabled
    cfg_sf_bf16 = Config(
        train=TrainConfig(dtype="float16"),
        adapter=AdapterConfig(kind="none"),
        self_flow=SelfFlowConfig(enabled=True, ema_dtype="bfloat16"),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match=r"self_flow\.ema_dtype = 'bfloat16'"):
        _validate_gpu_precision_support(cfg_sf_bf16, "cuda:0")

    # 5) T4-safe FP16 + FP32 LoRA passes cleanly
    cfg_ok = Config(
        train=TrainConfig(dtype="float16", compressed_adaln_dtype="float32"),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        self_flow=SelfFlowConfig(enabled=False, ema_dtype="bfloat16"),
        dataset=DatasetConfig(path="/unused"),
    )
    _validate_gpu_precision_support(cfg_ok, "cuda:0")

    # 6) Full-FT ignores unused adapter.dtype='bfloat16'
    cfg_fft_ok = Config(
        train=TrainConfig(dtype="float16"),
        adapter=AdapterConfig(kind="none", dtype="bfloat16"),
        dataset=DatasetConfig(path="/unused"),
    )
    _validate_gpu_precision_support(cfg_fft_ok, "cuda:0")

    # 7) Ampere SM 8.6 with native BF16 allows BF16 cleanly
    _mock_cuda_device(monkeypatch, capability=(8, 6), name="RTX 3090", bf16_hw=True)
    _validate_gpu_precision_support(cfg_train_bf16, "cuda:0")


# ---------------------------------------------------------------------------
# 2. attention_check SM < 8.0 and SM < 9.0 guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["torch_varlen", "flash_attn_2"])
def test_attention_check_fails_fast_before_probe_on_sm75(monkeypatch, backend):
    _mock_cuda_device(monkeypatch, capability=(7, 5), name="Tesla T4", bf16_hw=False)
    monkeypatch.setattr(attention_check, "_probe_varlen", lambda *a: pytest.fail("must not probe"))
    monkeypatch.setattr(attention_check, "_probe_flash_varlen", lambda *a: pytest.fail("must not probe"))

    with pytest.raises(RuntimeError, match=r"Tesla T4.*SM 7\.5") as caught:
        attention_check.check_attention_backend(backend, "cuda:0", torch.float16)
    text = str(caught.value)
    assert "SM 8.0" in text
    assert "train.attention_backend = 'sdpa'" in text
    assert "Anima" in text and "MOSS" in text


def test_attention_check_flash_attn_3_sm_guards_and_hopper_probe(monkeypatch):
    # SM 7.5 and SM 8.9 fail fast before probing
    for cap, name in (((7, 5), "Tesla T4"), ((8, 9), "RTX 4090")):
        _mock_cuda_device(monkeypatch, capability=cap, name=name, bf16_hw=(cap >= (8, 0)))
        monkeypatch.setattr(
            attention_check, "_probe_flash_attn_3", lambda *a: pytest.fail("must not probe")
        )
        with pytest.raises(RuntimeError, match=rf"{name}.*SM {cap[0]}\.{cap[1]}") as caught:
            attention_check.check_attention_backend("flash_attn_3", "cuda:0", torch.bfloat16)
        assert "SM 9.0" in str(caught.value)
        assert "sdpa" in str(caught.value)

    # SM 9.0 probes flash_attn_interface and wraps ImportError cleanly
    _mock_cuda_device(monkeypatch, capability=(9, 0), name="H100", bf16_hw=True)
    probed = []
    monkeypatch.setattr(attention_check, "_probe_flash_attn_3", lambda *a: probed.append(a))
    attention_check.check_attention_backend("flash_attn_3", "cuda:0", torch.bfloat16)
    assert len(probed) == 1

    err = ImportError("No module named 'flash_attn_interface'")
    monkeypatch.setattr(attention_check, "_probe_flash_attn_3", lambda *a: (_ for _ in ()).throw(err))
    with pytest.raises(RuntimeError, match="flash_attn_3") as caught:
        attention_check.check_attention_backend("flash_attn_3", "cuda:0", torch.bfloat16)
    assert caught.value.__cause__ is err


# ---------------------------------------------------------------------------
# 3. resolution_schedule allows sdpa
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["anima", "moss_image"])
def test_resolution_schedule_allows_sdpa_packing(family):
    cfg = Config(
        train=TrainConfig(
            model_family=family,
            dtype="float16",
            attention_backend="sdpa",
            pack_resolutions=True,
            pack_mode="samples",
            batch_size={512: 2, 1024: 1},
            max_steps=20,
        ),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        dataset=DatasetConfig(path="/unused", resolutions=[512, 1024], source="latents"),
        resolution_schedule=ResolutionSchedule(
            enabled=True,
            unit="steps",
            stages=[
                ResolutionStage(resolution=512, share=0.5),
                ResolutionStage(resolution=1024, share=0.5),
            ],
        ),
    )
    cfg.resolution_schedule.validate(cfg)

    cfg.train.attention_backend = "flash_attn_3"
    with pytest.raises(ValueError, match="sdpa"):
        cfg.resolution_schedule.validate(cfg)


# ---------------------------------------------------------------------------
# 4. optim.py dense FP16 rejection vs FP32 LoRA & MND
# ---------------------------------------------------------------------------


def test_optim_rejects_dense_fp16_for_adamw_optimi_and_sdnq_while_allowing_fp32_lora():
    p16 = nn.Parameter(torch.randn(8, 8, dtype=torch.float16))
    p32 = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))

    # Plain AdamW rejects FP16 and does NOT falsely recommend Optimi/SDNQ
    with pytest.raises(ValueError, match="FP16") as caught:
        build_optimizer([{"params": [p16]}], OptimizerConfig(kind="adamw"))
    assert "Optimi/SDNQ" not in str(caught.value)
    assert "MND" in str(caught.value)

    # All SDNQ optimizers reject dense FP16
    for kind in sorted(_SDNQ_KINDS):
        with pytest.raises(ValueError, match="dense FP16") as caught:
            build_optimizer([{"params": [p16]}], OptimizerConfig(kind=kind))
        assert "adapter.dtype = 'float32'" in str(caught.value)
        assert "'mnd'" in str(caught.value)

    # Optimi optimizers reject dense FP16
    for kind in ("optimi_adamw", "optimi_lion", "optimi_sgd", "optimi_adan", "optimi_ranger"):
        with pytest.raises(ValueError, match="dense FP16"):
            build_optimizer([{"params": [p16]}], OptimizerConfig(kind=kind))

    # FP32 LoRA parameters are allowed for AdamW, SDNQ, Optimi (if installed), Riemannion, and MND
    import importlib.util

    fp32_kinds = ["adamw", "adamw8bit", "adafactor", "riemannion", "mnd"]
    if importlib.util.find_spec("optimi") is not None:
        fp32_kinds.append("optimi_adamw")
    for kind in fp32_kinds:
        opt = build_optimizer([{"params": [p32]}], OptimizerConfig(kind=kind))
        assert opt is not None

    # MND supports dense FP16 full finetuning with Kahan summation
    mnd_opt = build_optimizer([{"params": [p16]}], OptimizerConfig(kind="mnd"))
    p16.grad = torch.ones_like(p16) * 0.01
    mnd_opt.step()
    assert torch.isfinite(p16).all()


# ---------------------------------------------------------------------------
# 5. config.py FP16 + gradient_release / fused_optimizer_groups & lycoris compile
# ---------------------------------------------------------------------------


def test_config_rejects_fp16_with_backward_hook_optimizers(tmp_path):
    base_cfg = Config(
        train=TrainConfig(dtype="float16", attention_backend="sdpa"),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        optimizer=OptimizerConfig(kind="optimi_adamw", gradient_release=True, max_grad_norm=0),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match="gradient_release"):
        validate_model_options(base_cfg)

    fused_cfg = Config(
        train=TrainConfig(dtype="float16", attention_backend="sdpa"),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        optimizer=OptimizerConfig(kind="adamw8bit", fused_optimizer_groups=2, max_grad_norm=0),
        dataset=DatasetConfig(path="/unused"),
    )
    with pytest.raises(ValueError, match="fused_optimizer_groups"):
        validate_model_options(fused_cfg)

    # Empty string or unsupported compile mode rejected cleanly
    with pytest.raises(ValueError, match="Compile requires"):
        TrainConfig(compile="")
    with pytest.raises(ValueError, match="Compile requires"):
        TrainConfig(compile="reduce-overhead")


def test_config_lycoris_does_not_inject_compile_for_fp16_or_activation_offload(tmp_path):
    # 1) FP16 lycoris_lora must NOT auto-inject compile='default'
    fp16_toml = tmp_path / "lyc_fp16.toml"
    fp16_toml.write_text(
        """
[train]
model_family = "anima"
dtype = "float16"
attention_backend = "sdpa"
[adapter]
kind = "lycoris_lora"
lycoris_algo = "locon"
dtype = "float32"
[dataset]
path = "/unused"
bucket_reso_steps = 16
""",
        encoding="utf-8",
    )
    cfg_fp16 = load_config(fp16_toml)
    assert cfg_fp16.train.compile is None

    # 2) activation_offload=true lycoris_lora must NOT auto-inject compile='default' (which would crash!)
    offload_toml = tmp_path / "lyc_offload.toml"
    offload_toml.write_text(
        """
[train]
model_family = "anima"
dtype = "bfloat16"
attention_backend = "sdpa"
gradient_checkpointing = true
activation_offload = true
[adapter]
kind = "lycoris_lora"
lycoris_algo = "locon"
dtype = "bfloat16"
[dataset]
path = "/unused"
bucket_reso_steps = 16
""",
        encoding="utf-8",
    )
    cfg_off = load_config(offload_toml)
    assert cfg_off.train.compile is None
    assert cfg_off.train.activation_offload is True

    # 3) Normal BF16 lycoris_lora without activation_offload still defaults compile='default'
    bf16_toml = tmp_path / "lyc_bf16.toml"
    bf16_toml.write_text(
        """
[train]
model_family = "anima"
dtype = "bfloat16"
attention_backend = "sdpa"
[adapter]
kind = "lycoris_lora"
lycoris_algo = "locon"
dtype = "bfloat16"
[dataset]
path = "/unused"
bucket_reso_steps = 16
""",
        encoding="utf-8",
    )
    cfg_bf16 = load_config(bf16_toml)
    assert cfg_bf16.train.compile == "default"


# ---------------------------------------------------------------------------
# 6. simple_mode SM 7.5 defaults
# ---------------------------------------------------------------------------


def test_simple_mode_sm75_defaults_and_load_config_roundtrip(tmp_path, monkeypatch):
    # Without CUDA, helper returns True so existing CPU GUI defaults stay unchanged
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _gpu_supports_ampere_features() is True

    assert default_packed_attention("linux", sm_capability=(7, 5)) == "sdpa"
    assert default_packed_attention("win32", sm_capability=(7, 5)) == "sdpa"
    assert default_bucketing_attention("linux", sm_capability=(7, 5)) == "sdpa"
    assert default_packed_attention("linux", sm_capability=(8, 6)) == "torch_varlen"

    images = tmp_path / "images"
    images.mkdir()
    for family in ("moss_image", "anima"):
        flat = simple_defaults("linux", model_family=family, sm_capability=(7, 5))
        assert flat["train.attention_backend"] == "sdpa"
        assert flat["train.dtype"] == "float16"
        assert flat["train.save_dtype"] == "bfloat16"
        assert flat["adapter.dtype"] == "float32"
        assert flat["train.compile"] is None
        assert flat["quant.preset"] == "standard"
        assert flat["quant.mode"] == "frozen"
        assert flat["quant.quantize_text_encoder"] is True
        assert flat["optimizer.use_kahan"] is False

        p = tmp_path / f"t4_{family}.toml"
        bridge.write_toml(p, bridge.prune_defaults(flat | {"dataset.path": str(images)}))
        cfg = load_config(p)
        assert cfg.train.dtype == "float16"
        assert cfg.train.save_dtype == "bfloat16"
        assert cfg.adapter.dtype == "float32"
        assert cfg.train.attention_backend == "sdpa"
        assert cfg.train.compile is None
        assert cfg.quant.preset == "standard"
        assert cfg.quant.quantize_text_encoder is True
        assert cfg.optimizer.use_kahan is False


# ---------------------------------------------------------------------------
# 7. Dynamic FP16 loss scaling, Nexus/T³ alignment & nonfinite handling, resume
# ---------------------------------------------------------------------------


def test_fp16_dynamic_loss_scaling_matches_unscaled_and_grows():
    torch.manual_seed(7)
    base_model = _ToyLoRAModel(dim=12, rank=4)
    model_scaled = copy.deepcopy(base_model)
    model_ref = copy.deepcopy(base_model)

    batches = [
        {
            "captions": ["a", "b"],
            "x": torch.randn(2, 12),
            "y": torch.randn(2, 12),
        }
        for _ in range(3)
    ]

    t_scaled = _make_stub_trainer(model=model_scaled, batches=batches, dtype=torch.float16, max_steps=3)
    t_scaled.fp16_loss_scale = 1024.0
    t_scaled._fp16_growth_interval = 2

    t_ref = _make_stub_trainer(model=model_ref, batches=batches, dtype=torch.float32, max_steps=3)
    t_ref.fp16_loss_scale = 1.0

    t_scaled.train()
    t_ref.train()

    for (_, p_s), (_, p_r) in zip(model_scaled.named_parameters(), model_ref.named_parameters()):
        torch.testing.assert_close(p_s, p_r, rtol=1e-5, atol=1e-6)
    assert t_scaled.successful_updates == 3
    assert t_scaled.skipped_updates == 0
    # Grew once after step 2 (1024 -> 2048), tracker == 1 after step 3
    assert t_scaled.fp16_loss_scale == 2048.0
    assert t_scaled._fp16_growth_tracker == 1


def test_fp16_backoff_recovers_from_grad_overflow_without_patience_abort():
    torch.manual_seed(11)
    model = _ToyLoRAModel(dim=8, rank=2)
    batches = [{"captions": ["a"], "x": torch.randn(1, 8), "y": torch.randn(1, 8)} for _ in range(5)]

    step_idx = {"n": 0}
    emitted: list[str] = []

    def step_fn(batch):
        step_idx["n"] += 1
        out = model(batch["x"])
        loss = (out - batch["y"]).square().mean()
        # Simulate FP16 backward grad overflow on first 4 steps (exceeds nonfinite_patience=2!)
        if step_idx["n"] <= 4:
            loss.register_hook(lambda g: torch.full_like(g, float("inf")))
        return loss, None

    t = _make_stub_trainer(
        model=model,
        batches=batches,
        dtype=torch.float16,
        max_steps=5,
        nonfinite_patience=2,
        step_fn=step_fn,
    )
    t.fp16_loss_scale = 1024.0

    with patch("trainer.training.train._emit", side_effect=lambda _obj, msg: emitted.append(msg)):
        t.train()

    assert t.skipped_updates == 4
    assert t.successful_updates == 1
    assert t.consecutive_nonfinite == 0
    # 1024 -> 512 -> 256 -> 128 -> 64
    assert t.fp16_loss_scale == 64.0
    assert any("loss_scale=1024->512" in m for m in emitted)


def test_fp16_real_forward_nan_still_aborts_at_nonfinite_patience():
    torch.manual_seed(13)
    model = _ToyLoRAModel(dim=8, rank=2)
    batches = [{"captions": ["a"], "x": torch.randn(1, 8), "y": torch.randn(1, 8)} for _ in range(4)]

    def nan_forward_step(batch):
        out = model(batch["x"])
        return out.sum() * float("nan"), None

    t = _make_stub_trainer(
        model=model,
        batches=batches,
        dtype=torch.float16,
        max_steps=4,
        nonfinite_patience=2,
        step_fn=nan_forward_step,
    )
    t.fp16_loss_scale = 1024.0

    with pytest.raises(FloatingPointError, match="Repeated nonfinite updates"):
        t.train()
    assert t.consecutive_nonfinite == 2
    assert t.skipped_updates == 2
    assert t.fp16_loss_scale == 256.0


@pytest.mark.parametrize("mode,accum", [("nexus", 1), ("nexus", 2), ("t3", 1), ("t3", 2)])
def test_fp16_loss_scaling_parity_and_nonfinite_reporting_for_nexus_and_t3(mode, accum):
    torch.manual_seed(29)
    base_model = _ToyLoRAModel(dim=8, rank=2)
    m_scaled = copy.deepcopy(base_model)
    m_ref = copy.deepcopy(base_model)

    if accum == 1:
        batches = [{"captions": ["a", "b"], "x": torch.randn(2, 8), "y": torch.randn(2, 8)}]
    else:
        batches = [
            {"captions": ["a"], "x": torch.randn(1, 8), "y": torch.randn(1, 8)},
            {"captions": ["b"], "x": torch.randn(1, 8), "y": torch.randn(1, 8)},
        ]

    t_scaled = _make_stub_trainer(
        model=m_scaled, batches=batches, dtype=torch.float16, grad_align=mode, grad_accum=accum, max_steps=1
    )
    t_scaled.fp16_loss_scale = 1024.0
    t_ref = _make_stub_trainer(
        model=m_ref, batches=batches, dtype=torch.float32, grad_align=mode, grad_accum=accum, max_steps=1
    )
    t_ref.fp16_loss_scale = 1.0

    t_scaled.train()
    t_ref.train()

    for (_, ps), (_, pr) in zip(m_scaled.named_parameters(), m_ref.named_parameters()):
        torch.testing.assert_close(ps, pr, rtol=1e-5, atol=1e-6)
    assert t_scaled.successful_updates == 1

    # Now inject an inner-step gradient overflow and verify:
    # 1) update is skipped (weights untouched, NOT stepped on zeroed grads!)
    # 2) aligner.last_nonfinite_names is reported instead of [[]]
    # 3) fp16_loss_scale halves cleanly
    m_ovf = copy.deepcopy(base_model)
    w_init = {n: p.detach().clone() for n, p in m_ovf.named_parameters()}
    call_count = {"n": 0}
    emitted: list[str] = []

    def overflow_inner(batch):
        call_count["n"] += 1
        loss = (m_ovf(batch["x"]) - batch["y"]).square().mean()
        if call_count["n"] == 1:
            loss.register_hook(lambda g: torch.full_like(g, float("inf")))
        return loss, None

    t_ovf = _make_stub_trainer(
        model=m_ovf,
        batches=batches,
        dtype=torch.float16,
        grad_align=mode,
        grad_accum=accum,
        max_steps=1,
        step_fn=overflow_inner,
    )
    t_ovf.fp16_loss_scale = 1024.0
    with patch("trainer.training.train._emit", side_effect=lambda _obj, msg: emitted.append(msg)):
        t_ovf.train()

    assert t_ovf.successful_updates == 0
    assert t_ovf.skipped_updates == 1
    assert t_ovf.consecutive_nonfinite == 0
    assert t_ovf.fp16_loss_scale == 512.0
    assert t_ovf.grad_aligner.had_nonfinite is True
    assert len(t_ovf.grad_aligner.last_nonfinite_names) > 0
    for n, p in m_ovf.named_parameters():
        torch.testing.assert_close(p, w_init[n], rtol=0, atol=0)
    grad_report_lines = [m for m in emitted if "Nonfinite gradients by rank" in m]
    assert grad_report_lines and "[[]]" not in grad_report_lines[0]
    assert "lora_" in grad_report_lines[0]


# ---------------------------------------------------------------------------
# 8. Lightweight LoRA save_full_state / load_state & state.json FP16 resume
# ---------------------------------------------------------------------------


def test_lightweight_lora_save_full_state_and_resume_roundtrip(tmp_path):
    torch.manual_seed(42)
    model = _ToyLoRAModel(dim=16, rank=4)
    # Give frozen base weights a distinct fingerprint to verify they are NOT written
    with torch.no_grad():
        model.proj1.base_layer.weight.fill_(7.25)

    t = Trainer.__new__(Trainer)
    t.cfg = Config(
        train=TrainConfig(
            dtype="float16",
            run_name="t4-lora",
            output_dir=str(tmp_path),
            save_optimizer_state=True,
        ),
        adapter=AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", init="random"),
        optimizer=OptimizerConfig(kind="adamw", lr=1e-2),
        dataset=DatasetConfig(path="/unused"),
        quant=QuantConfig(mode="none"),
    )
    t.dtype = torch.float16
    t.out_dir = tmp_path / "t4-lora"
    t.out_dir.mkdir(parents=True, exist_ok=True)
    t.accelerator = Accelerator(mixed_precision="no", cpu=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    t.transformer, t.optimizer, t.scheduler = t.accelerator.prepare(model, opt, sched)
    t.text_encoder = None
    from trainer.training.flow_rng import FlowRNG

    t.flow_rng = FlowRNG(42, 0, 1, t.accelerator.device)
    t._register_lora_state_hooks()

    # Take 2 optimizer steps so AdamW moments are populated
    x = torch.randn(3, 16)
    y = torch.randn(3, 16)
    for _ in range(2):
        t.optimizer.zero_grad(set_to_none=True)
        (t.transformer(x) - y).square().mean().backward()
        t.optimizer.step()
        t.scheduler.step()

    saved_adapter = {
        k: v.detach().clone() for k, v in _adapter_checkpoint_state_dict(t._unwrap(t.transformer)).items()
    }
    assert saved_adapter and all("base_layer" not in k for k in saved_adapter)

    t.save_full_state("step000002")
    acc_dir = t.out_dir / "t4-lora-step000002-state" / "accelerator"
    files = {p.name for p in acc_dir.iterdir()}
    assert "adapter_state.safetensors" in files
    assert "model.safetensors" not in files
    assert "pytorch_model.bin" not in files
    disk_tensors = load_file(str(acc_dir / "adapter_state.safetensors"), device="cpu")
    assert set(disk_tensors.keys()) == set(saved_adapter.keys())
    assert all("base_layer" not in k for k in disk_tensors)

    # Also write state.json with custom fp16_loss_scale & fp16_growth_tracker and verify _resume()
    state_dir = t.out_dir / "t4-lora-step000002-state"
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "global_step": 2,
                "successful_updates": 2,
                "skipped_updates": 1,
                "consecutive_nonfinite": 0,
                "fp16_loss_scale": 512.0,
                "fp16_growth_tracker": 37,
                "flow_rng_version": t.flow_rng.version,
            }
        ),
        encoding="utf-8",
    )

    # Corrupt adapter weights + optimizer state, then resume and verify bit-identical parity
    with torch.no_grad():
        for p in trainable:
            p.zero_()
    t.optimizer.state.clear()
    t.steps_per_epoch = 10
    t.timing = SimpleNamespace(resume=lambda _d: None)
    t.source_checkpoint = None
    t._resume(str(state_dir))

    assert t.fp16_loss_scale == 512.0
    assert t._fp16_growth_tracker == 37
    assert t.global_step == 2
    for k, expected in saved_adapter.items():
        actual = t._unwrap(t.transformer).state_dict()[k]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(t.optimizer.state) == len(trainable)

    # Old state.json without fp16_loss_scale defaults cleanly to 1024.0 / 0
    (state_dir / "state.json").write_text(
        json.dumps({"global_step": 2, "flow_rng_version": t.flow_rng.version}),
        encoding="utf-8",
    )
    t._resume(str(state_dir))
    assert t.fp16_loss_scale == 1024.0
    assert t._fp16_growth_tracker == 0

    # Legacy checkpoint fallback: directory without adapter_state.safetensors loads model.safetensors
    legacy_dir = tmp_path / "legacy_acc"
    legacy_dir.mkdir()
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in t._unwrap(t.transformer).state_dict().items()},
        str(legacy_dir / "model.safetensors"),
    )
    for fn in ("optimizer.bin", "scheduler.bin", "random_states_0.pkl"):
        (legacy_dir / fn).write_bytes((acc_dir / fn).read_bytes())
    with torch.no_grad():
        for p in trainable:
            p.fill_(99.0)
    t.accelerator.load_state(str(legacy_dir))
    for k, expected in saved_adapter.items():
        actual = t._unwrap(t.transformer).state_dict()[k]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 9. Workstream A / B / C integration tests
# ---------------------------------------------------------------------------


def test_low_ram_2pass_riemann_loi_determinism_parity_and_loss_scale():
    torch.manual_seed(123)
    base = _ToyLoRAModel(dim=24, rank=2)
    # Zero lora_B for clean LOI init
    with torch.no_grad():
        base.proj1.lora_B["default"].weight.zero_()
        base.proj2.lora_B["default"].weight.zero_()

    x = torch.randn(6, 24)
    y = torch.randn(6, 24)

    def _run(low_ram: bool, loss_scale: float):
        m = copy.deepcopy(base)

        def calib(mod):
            loss = (mod(x) - y).square().mean()
            (loss * loss_scale).backward()

        summary = apply_riemann_loi(
            m,
            calib,
            rank=2,
            alpha=2.0,
            scale_factor=1e-2,
            compensate_base=False,
            zero_offset=True,
            ddp_broadcast=False,
            seed=99,
            low_ram=low_ram,
            loss_scale=loss_scale,
        )
        return m, summary

    m_dense, s_dense = _run(False, 1.0)
    m_low1, s_low1 = _run(True, 1.0)
    m_low2, s_low2 = _run(True, 1.0)
    m_scaled, s_scaled = _run(True, 1024.0)

    assert s_dense["low_ram"] is False
    assert s_low1["low_ram"] is True
    assert s_low1["layers_initialized"] == 2
    assert s_scaled["low_ram"] is True

    for name in ("proj1", "proj2"):
        a_l1 = getattr(m_low1, name).lora_A["default"].weight.detach()
        b_l1 = getattr(m_low1, name).lora_B["default"].weight.detach()
        a_l2 = getattr(m_low2, name).lora_A["default"].weight.detach()
        b_l2 = getattr(m_low2, name).lora_B["default"].weight.detach()
        a_sc = getattr(m_scaled, name).lora_A["default"].weight.detach()
        b_sc = getattr(m_scaled, name).lora_B["default"].weight.detach()
        a_dn = getattr(m_dense, name).lora_A["default"].weight.detach()
        b_dn = getattr(m_dense, name).lora_B["default"].weight.detach()

        # Bit-identical determinism across repeated 2-pass runs
        torch.testing.assert_close(a_l1, a_l2, rtol=0, atol=0)
        torch.testing.assert_close(b_l1, b_l2, rtol=0, atol=0)
        # Invariance to FP16 loss_scale=1024.0
        torch.testing.assert_close(a_l1, a_sc, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b_l1, b_sc, rtol=1e-4, atol=1e-5)
        # Subspace parity vs dense 1-pass SVD
        torch.testing.assert_close(a_l1.T @ a_l1, a_dn.T @ a_dn, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(b_l1 @ b_l1.T, b_dn @ b_dn.T, rtol=1e-2, atol=1e-2)


def test_trainer_apply_riemann_loi_replays_identical_2pass_draws_and_scales_fp16():
    torch.manual_seed(77)
    model = _ToyLoRAModel(dim=16, rank=2)
    with torch.no_grad():
        model.proj1.lora_B["default"].weight.zero_()
        model.proj2.lora_B["default"].weight.zero_()

    batches = [{"captions": ["a", "b"], "x": torch.randn(2, 16), "y": torch.randn(2, 16)}]
    t = _make_stub_trainer(model=model, batches=batches, dtype=torch.float16, max_steps=1)
    t.cfg.adapter.init = "riemann_loi"
    t.cfg.optimizer.riemann_loi_batches = 1
    t.cfg.optimizer.riemann_loi_zero_offset = True
    from trainer.training.flow_rng import FlowRNG

    t.flow_rng = FlowRNG(42, 0, 1, torch.device("cpu"))
    printed: list[str] = []
    t.accelerator.print = lambda msg: printed.append(str(msg))

    pass_draws: list[tuple[torch.Tensor, torch.Tensor]] = []

    def step_with_rng(batch):
        noise = torch.randn((2, 16), generator=t.flow_rng.noise)
        global_r = torch.randn((2, 16))
        pass_draws.append((noise.clone(), global_r.clone()))
        pred = t.transformer(batch["x"] + 0.05 * noise + 0.01 * global_r)
        return (pred - batch["y"]).square().mean(), None

    t._step = step_with_rng

    # Force low_ram=True inside apply_riemann_loi to verify 2-pass replay + FP16 loss_scale=1024
    seen_loi_kwargs: list[dict] = []
    orig_apply = apply_riemann_loi

    def spy_apply(*args, **kwargs):
        seen_loi_kwargs.append(dict(kwargs))
        kwargs["low_ram"] = True
        return orig_apply(*args, **kwargs)

    with patch("trainer.training.riemannion.apply_riemann_loi", side_effect=spy_apply):
        t._apply_riemann_loi()

    assert seen_loi_kwargs[0]["low_ram"] == "auto"
    assert seen_loi_kwargs[0]["loss_scale"] == 1024.0
    assert len(pass_draws) == 2
    torch.testing.assert_close(pass_draws[0][0], pass_draws[1][0], rtol=0, atol=0)
    torch.testing.assert_close(pass_draws[0][1], pass_draws[1][1], rtol=0, atol=0)
    assert t.riemann_loi_summary["low_ram"] is True
    assert t.riemann_loi_summary["layers_initialized"] == 2
    assert any("low-RAM 2-pass" in line for line in printed)


def test_anima_final_layer_fp32_norm_handles_values_above_fp16_max():
    torch.manual_seed(5)
    layer = FinalLayer(
        hidden_size=32,
        spatial_patch_size=2,
        temporal_patch_size=1,
        out_channels=4,
        adaln_lora_dim=16,
    ).to(dtype=torch.float16)

    # Residual activations > 65504 (FP16 max) in FP32 must stay finite through FinalLayer
    x = torch.randn(1, 4, 32, dtype=torch.float32) * 100000.0
    assert not torch.isfinite(x.half()).all()
    t_emb = torch.randn(1, 1, 32, dtype=torch.float16) * 0.1
    adaln = torch.randn(1, 1, 64, dtype=torch.float16) * 0.1

    out = layer(x, t_emb, adaln, use_kernels=False)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()


def test_moss_fp16_uses_fp32_residual_stream_above_fp16_max():
    torch.manual_seed(6)
    model = MOSSImage(
        MOSSParams(dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=16, latent_channels=8)
    ).to(dtype=torch.float16)
    model.configure_execution(False)

    # Direct _Block test with FP32 residual > 65504 and FP16 modulation
    block = model.layers[0]
    x_big = torch.randn(1, 6, 32, dtype=torch.float32) * 100000.0
    x_big.requires_grad_(True)
    mod = torch.randn(1, 6, 32, dtype=torch.float16) * 0.05
    rope = model.rope(2, 2, 2, torch.device("cpu")).to(torch.float16)
    packed_meta = ([6], None, 6, "sdpa")
    out = block(x_big, rope, mod, packed_meta)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert x_big.grad is not None and torch.isfinite(x_big.grad).all()

    # Full MOSSImage FP16 forward/backward stays finite
    xs = [torch.randn(1, 8, 1, 2, 2, dtype=torch.float16)]
    t = torch.tensor([0.5], dtype=torch.float32)
    text = torch.randn(1, 4, 16, dtype=torch.float16)
    mask = torch.ones(1, 4, dtype=torch.bool)
    pred = model(xs, t, (text, mask))[0][0]
    assert pred.dtype == torch.float16
    assert torch.isfinite(pred).all()
    pred.float().square().mean().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_cache_latents_pending_filter_and_tiling_helpers(tmp_path):
    assert cache_latents._should_enable_vae_tiling("on", "cpu") is True
    assert cache_latents._should_enable_vae_tiling("off", "cpu") is False
    assert cache_latents._should_enable_vae_tiling("auto", "cpu") is False
    with pytest.raises(ValueError, match="tiling"):
        cache_latents._should_enable_vae_tiling("bogus", "cpu")

    called = []

    class _FakeVAE:
        def enable_tiling(self):
            called.append("tiling")

        def enable_slicing(self):
            called.append("slicing")

    assert cache_latents._configure_vae_tiling(_FakeVAE(), "on", "cpu") is True
    assert called == ["tiling", "slicing"]

    # Verify cmd_cache pending filter skips already-cached images
    from trainer.data.cache import cache_path

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    from PIL import Image

    for img in (img1, img2):
        Image.new("RGB", (64, 64), color=(128, 64, 32)).save(img)
        img.with_suffix(".txt").write_text("1girl", encoding="utf-8")

    # Pre-create cached latent for img1 at 64x64
    cached_p1 = cache_path(img1, (64, 64), model_family="anima")
    save_file({"latents": torch.zeros(16, 1, 8, 8)}, str(cached_p1))

    seen_batches: list[list[Path]] = []

    class _FakeCacher:
        vae = _FakeVAE()

        def cache_batch(self, paths, manager, overwrite=False):
            seen_batches.append(list(paths))
            return list(paths)

    fake_vae_path = tmp_path / "fake_vae.safetensors"
    fake_vae_path.write_bytes(b"fake")
    args = SimpleNamespace(
        path=str(tmp_path),
        model_path=str(tmp_path),
        model_family="anima",
        vae_path=str(fake_vae_path),
        flux2_vae=False,
        resolution=[64],
        min_bucket_reso=64,
        max_bucket_reso=64,
        bucket_reso_steps=16,
        upscale=False,
        multires=False,
        allow_missing_captions=False,
        overwrite=False,
        dry_run=False,
        device="cpu",
        tiling="off",
        batch_size=4,
        devices="",
        shard_index=0,
        num_shards=1,
        cache_validation="warn",
    )
    with patch("trainer.tools.cache_latents.vae_identity", return_value={"id": "test"}), \
         patch("trainer.tools.cache_latents.LatentCacher", return_value=_FakeCacher()), \
         patch("trainer.modeling.wan_vae_loader.load_wan_vae", return_value=_FakeVAE()):
        rc = cache_latents.cmd_cache(args)
    assert rc == 0
    # Only img2 was pending; img1 was already cached and filtered out!
    assert seen_batches == [[img2]]


def test_caption_variation_cache_wal_fallback_and_anima_fingerprint(tmp_path):
    db_path = tmp_path / "cap.sqlite"
    real_connect = sqlite3.connect

    class _NoWalConn:
        def __init__(self, inner):
            self._inner = inner
            self.pragmas: list[str] = []

        def execute(self, sql, *args, **kwargs):
            if "PRAGMA" in sql.upper():
                self.pragmas.append(sql)
                if "JOURNAL_MODE=WAL" in sql.upper():
                    raise sqlite3.OperationalError("database is locked (FUSE)")
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

    wrapped_conns: list[_NoWalConn] = []

    def _fake_connect(*a, **k):
        w = _NoWalConn(real_connect(*a, **k))
        wrapped_conns.append(w)
        return w

    cache = CaptionVariationCache(str(db_path), "fp-test")
    with patch("trainer.data.caption_variations.sqlite3.connect", side_effect=_fake_connect):
        with cache.writer() as db:
            db.commit()
    assert wrapped_conns
    assert any("journal_mode=DELETE" in p for p in wrapped_conns[0].pragmas)
    cache.close()

    # Anima encoder fingerprint includes Anima metadata & text_encoder/transformer files
    te_file = tmp_path / "qwen_3_06b.safetensors"
    dit_file = tmp_path / "anima_dit.safetensors"
    te_file.write_bytes(b"te-v1")
    dit_file.write_bytes(b"dit-v1")
    cfg = Config(
        train=TrainConfig(
            model_family="anima",
            model_path=str(tmp_path),
            transformer_path=str(dit_file),
            text_encoder_path=str(te_file),
        ),
        dataset=DatasetConfig(path=str(tmp_path), bucket_reso_steps=16),
    )
    payload = _encoder_fingerprint_payload(cfg)
    assert payload["model_family"] == "anima"
    assert payload["layers"] == "llm_adapter"
    assert any(str(te_file.resolve()) == f[0] for f in payload["files"])
    assert any(str(dit_file.resolve()) == f[0] for f in payload["files"])


def test_text_cache_fp32_dtype_and_streaming_te_offload_wiring():
    # 1) _streaming_quant_factories passes offload_to_cpu when offload_text_encoder=True & not caching
    t = Trainer.__new__(Trainer)
    t.cfg = Config(
        train=TrainConfig(
            model_family="anima",
            dtype="float16",
            offload_text_encoder=True,
            cache_text_embeddings=False,
        ),
        adapter=AdapterConfig(kind="lora", dtype="float32"),
        quant=QuantConfig(preset="standard", quantize_text_encoder=True),
        dataset=DatasetConfig(path="/unused", bucket_reso_steps=16),
    )
    t.dtype = torch.float16
    t.accelerator = SimpleNamespace(device=torch.device("cpu"), is_main_process=True)
    _, te_factory = t._streaming_quant_factories(include_transformer=False, include_text_encoder=True)
    assert te_factory is not None
    captured: list[tuple] = []
    with patch(
        "trainer.training.train.StreamingSDNQQuantizer",
        side_effect=lambda mod, cfg, dev, dt, offload_to_cpu=False: captured.append(
            (dt, offload_to_cpu)
        ),
    ):
        te_factory(nn.Identity())
    assert captured == [(torch.float16, True)]

    # 2) _build_text_cache uses text_encoder_dtype=float32 under FP16 for Anima & quantized MOSS
    for family, q_te, expected_fp32 in (
        ("anima", False, True),
        ("moss_image", True, True),
        ("moss_image", False, False),
    ):
        t2 = Trainer.__new__(Trainer)
        t2.cfg = Config(
            train=TrainConfig(
                model_family=family,
                dtype="float16",
                cache_text_embeddings=True,
                text_cache_batch_size=2,
            ),
            adapter=AdapterConfig(kind="lora", dtype="float32"),
            quant=QuantConfig(preset="standard", quantize_text_encoder=q_te),
            dataset=DatasetConfig(path="/unused", bucket_reso_steps=16),
        )
        t2.dtype = torch.float16
        t2.dataset = SimpleNamespace(entries=[SimpleNamespace(tags="1girl", nl=None)])
        t2.accelerator = SimpleNamespace(device=torch.device("cpu"), is_main_process=True)

        load_kwargs_seen: list[dict] = []
        encode_kwargs_seen: list[dict] = []

        def fake_load(*args, **kwargs):
            load_kwargs_seen.append(kwargs)
            return SimpleNamespace(text_encoder=nn.Identity())

        def fake_encode(components, captions, device, max_length, **kwargs):
            encode_kwargs_seen.append(kwargs)
            dt = kwargs.get("dtype", torch.float16)
            return torch.ones((len(captions), 3, 4), dtype=dt), torch.ones((len(captions), 3), dtype=torch.bool)

        with patch("trainer.training.train.load_components", side_effect=fake_load), \
             patch("trainer.training.train.encode_prompts", side_effect=fake_encode), \
             patch("trainer.training.train.quantize_module", side_effect=lambda m, *a, **k: m):
            t2._build_text_cache()

        if expected_fp32:
            assert load_kwargs_seen[0].get("text_encoder_dtype") == torch.float32
            assert encode_kwargs_seen[0].get("dtype") == torch.float16
        else:
            assert "text_encoder_dtype" not in load_kwargs_seen[0]
            assert "dtype" not in encode_kwargs_seen[0]

    # Smoke-test _trim_host_memory() runs cleanly without error
    _trim_host_memory()


def test_colab_requirements_notebook_and_t4_configs_validate():
    # requirements-colab.txt
    req_path = REPO_ROOT / "requirements-colab.txt"
    assert req_path.is_file()
    req_lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    joined = "\n".join(req_lines)
    for required in ("sdnq", "diffusers", "peft", "accelerate", "transformers", "safetensors"):
        assert required in joined, f"Missing {required} in requirements-colab.txt"
    assert "pyside6" not in joined
    assert "openvino" not in joined

    # colab/BluFlow_Anima_T4_LoRA.ipynb
    nb_path = REPO_ROOT / "colab" / "BluFlow_Anima_T4_LoRA.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 8
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "requirements-colab.txt" in all_src
    assert "SDNQ_USE_OPENVINO_MM" in all_src
    assert "trainer.tools.cache_latents" in all_src
    assert "trainer.training.train" in all_src

    # configs/*-colab-t4.toml load cleanly via load_config()
    for name, expected_family in (
        ("anima-lora-colab-t4.toml", "anima"),
        ("moss-lora-colab-t4.toml", "moss_image"),
    ):
        cfg_path = REPO_ROOT / "configs" / name
        assert cfg_path.is_file(), f"Missing {cfg_path}"
        cfg = load_config(cfg_path)
        assert cfg.train.model_family == expected_family
        assert cfg.train.dtype == "float16"
        assert cfg.train.save_dtype == "bfloat16"
        assert cfg.adapter.dtype == "float32"
        assert cfg.train.attention_backend == "sdpa"
        assert cfg.quant.preset == "standard"
        assert cfg.quant.quantize_text_encoder is True
        assert cfg.train.num_workers == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_fp16_dynamic_loss_scaling_smoke():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    lin = nn.Linear(16, 16, bias=False, device=dev, dtype=torch.float32)
    x = torch.randn(4, 16, device=dev, dtype=torch.float16)
    y = torch.randn(4, 16, device=dev, dtype=torch.float32)
    scale = 1024.0
    loss = (lin(x.float()) - y).square().mean()
    (loss * scale).backward()
    lin.weight.grad.mul_(1.0 / scale)
    assert torch.isfinite(lin.weight.grad).all()


def test_fp16_training_exports_bf16_lora_on_cpu_while_keeping_fp32_resume_state(tmp_path, monkeypatch):
    # 1) Invalid save_dtype rejected cleanly
    with pytest.raises(ValueError, match="train.save_dtype"):
        TrainConfig(save_dtype="fp8")

    # 2) SM 7.5 precision guard allows train.dtype='float16' + save_dtype='bfloat16' (cast runs on CPU)
    _mock_cuda_device(monkeypatch, capability=(7, 5), name="Tesla T4", bf16_hw=False)
    cfg = Config(
        train=TrainConfig(
            model_family="anima",
            dtype="float16",
            save_dtype="bfloat16",
            run_name="t4-bf16-export",
            output_dir=str(tmp_path),
            save_optimizer_state=True,
        ),
        adapter=AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", init="random"),
        optimizer=OptimizerConfig(kind="adamw", lr=1e-2),
        dataset=DatasetConfig(path="/unused", bucket_reso_steps=16),
        quant=QuantConfig(mode="none"),
    )
    _validate_gpu_precision_support(cfg, "cuda:0")

    # 3) Build a tiny PEFT LoRA model with FP32 adapter weights and run Trainer.save("final")
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    from trainer.training.flow_rng import FlowRNG

    class _MiniDiT(nn.Module):
        model_family = "anima"

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False)])

        def forward(self, x):
            return self.blocks[0](x)

    torch.manual_seed(19)
    base = _MiniDiT().to(torch.float16)
    for p in base.parameters():
        p.requires_grad_(False)
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=["0"]))
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            with torch.no_grad():
                p.normal_(0.0, 0.05)

    t = Trainer.__new__(Trainer)
    t.cfg = cfg
    t.dtype = torch.float16
    t.out_dir = tmp_path / "t4-bf16-export"
    t.out_dir.mkdir(parents=True, exist_ok=True)
    t.accelerator = Accelerator(mixed_precision="no", cpu=True)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    t.transformer, t.optimizer, t.scheduler = t.accelerator.prepare(peft_model, opt, sched)
    t.text_encoder = None
    t.flow_rng = FlowRNG(42, 0, 1, t.accelerator.device)
    t.timing = SimpleNamespace(snapshot=lambda: {})
    t.global_step = 10
    t.successful_updates = 10
    t.skipped_updates = 0
    t.total_images_seen = 20
    t.total_supervised_tokens = 0.0
    t.source_checkpoint = None
    t.rti_interface = None
    t.fp16_loss_scale = 1024.0
    t._fp16_growth_tracker = 10
    t._prune_checkpoints = lambda: None
    t._quant_resume_state = lambda: {}
    t._adapter_resume_state = lambda: {}
    t._optimizer_resume_state = lambda: {}
    t._resolution_state = lambda: {}
    t._sampling_state = lambda: {}
    t._register_lora_state_hooks()

    t.save("final")

    # Exported LoRA weight tensors must be BF16 (half FP32 size), alpha scalar FP32, metadata records export_dtype
    lora_file = t.out_dir / "t4-bf16-export.safetensors"
    assert lora_file.is_file()
    exported = load_file(str(lora_file), device="cpu")
    weight_tensors = {k: v for k, v in exported.items() if not k.endswith(".alpha")}
    assert weight_tensors
    assert all(v.dtype == torch.bfloat16 for v in weight_tensors.values())
    with safe_open(str(lora_file), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
    state_meta = json.loads(meta["training_state"])
    assert state_meta["export_dtype"] == "torch.bfloat16"

    # Resume state adapter_state.safetensors must keep full FP32 weights (no precision loss on resume)
    resume_adapter = load_file(
        str(t.out_dir / "t4-bf16-export-state" / "accelerator" / "adapter_state.safetensors"),
        device="cpu",
    )
    assert resume_adapter
    assert all(v.dtype == torch.float32 for v in resume_adapter.values())
