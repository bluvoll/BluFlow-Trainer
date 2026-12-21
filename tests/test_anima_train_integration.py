"""Phase 4 integration tests: Anima + MND + Riemannion/LOI + T3/Nexus in Trainer core."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from trainer.data.cache import ANIMA_CACHE_SUFFIX, ANIMA_CACHE_VERSION
from trainer.data.dataset import DatasetConfig
from trainer.modeling.anima import AnimaParams, AnimaTransformer
from trainer.modeling.anima_loader import load_transformer as load_anima_transformer
from trainer.modeling.export import export_checkpoint
from trainer.modeling.loader import (
    MageFlowComponents,
    load_components,
    model_load_kwargs,
    resolve_model_family,
)
from trainer.training.adapter_loading import load_adapter_weights
from trainer.training.block_lr import ANIMA_BLOCK_COUNT, BlockLRConfig, block_count_for_family
from trainer.training.config import (
    Config,
    OptimizerConfig,
    TrainConfig,
    load_config,
    validate_model_options,
)
from trainer.training.flow import FlowConfig, hf_loss, prepare_flow_batch
from trainer.training.gradient_alignment import GradientAligner
from trainer.training.optim import build_optimizer
from trainer.training.params import (
    AdapterConfig,
    ComponentLRs,
    adapter_target_names,
    apply_adapter,
    build_adapter_param_groups,
    build_param_groups,
    classify,
)
from trainer.training.quant import QuantConfig, quantize_module, quantized_layer_report
from trainer.training.riemannion import apply_riemann_loi
from trainer.training.train import Trainer, _split_batch, _stabilize_compile_checkpoint_threads


@pytest.fixture(autouse=True)
def _reset_accelerate_singleton():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


# ---------------------------------------------------------------------------
# Helpers: tiny real AnimaTransformer + lightweight fake Qwen/T5 encoders
# ---------------------------------------------------------------------------


def tiny_anima_params(num_blocks: int = 4, llm_num_layers: int = 2) -> AnimaParams:
    return AnimaParams(
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=64,
        num_blocks=num_blocks,
        num_heads=4,
        mlp_ratio=2.0,
        crossattn_emb_channels=32,
        adaln_lora_dim=16,
        concat_padding_mask=True,
        has_llm_adapter=True,
        llm_adapter_vocab_size=128,
        llm_adapter_source_dim=32,
        llm_adapter_target_dim=32,
        llm_adapter_model_dim=32,
        llm_adapter_num_layers=llm_num_layers,
        llm_adapter_num_heads=4,
        llm_adapter_use_self_attn=True,
        context_pad_length=16,
    )


def tiny_anima(num_blocks: int = 4, llm_num_layers: int = 2, seed: int = 123) -> AnimaTransformer:
    torch.manual_seed(seed)
    model = AnimaTransformer(tiny_anima_params(num_blocks=num_blocks, llm_num_layers=llm_num_layers))
    model.configure_execution(gradient_checkpointing=False)
    return model


class _FakeTokenizer:
    def __init__(self, pad_token_id: int = 0, eos_token_id: int = 1, vocab_size: int = 128):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size

    def __call__(self, prompts, add_special_tokens=False, truncation=True, max_length=64):
        seqs = []
        for p in prompts:
            words = p.split() or ["empty"]
            ids = [2 + (sum(ord(ch) for ch in w) % (self.vocab_size - 4)) for w in words]
            if add_special_tokens:
                ids.append(self.eos_token_id)
            if truncation and max_length:
                ids = ids[:max_length]
            seqs.append(ids)
        return {"input_ids": seqs}


class _FakeQwenEncoder(torch.nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32):
        super().__init__()
        torch.manual_seed(7)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        h = self.proj(self.embed(input_ids))
        return SimpleNamespace(last_hidden_state=h)


def _write_fake_anima_dataset(
    root: Path,
    count: int = 6,
    *,
    bucket: tuple[int, int] = (64, 64),
    buckets: list[tuple[int, int]] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(99)
    for i in range(count):
        w, h = buckets[i % len(buckets)] if buckets else bucket
        stem = f"img_{i:03d}"
        latent = torch.randn(16, 1, h // 8, w // 8, dtype=torch.float32)
        cache_file = root / f"{stem}_{w:04d}x{h:04d}{ANIMA_CACHE_SUFFIX}"
        save_file(
            {"latents": latent},
            str(cache_file),
            metadata={
                "version": ANIMA_CACHE_VERSION,
                "bucket": f"{w}x{h}",
                "original_size": f"{w}x{h}",
                "crop_ltrb": f"0,0,{w},{h}",
            },
        )
        (root / f"{stem}.txt").write_text(f"1girl anime style sample {i}", encoding="utf-8")
    return root


def _save_tiny_anima_checkpoint(path: Path, model: AnimaTransformer | None = None) -> Path:
    m = model if model is not None else tiny_anima()
    state = {"net." + k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}
    save_file(state, str(path))
    return path


def _make_anima_trainer(
    monkeypatch,
    tmp_path: Path,
    *,
    dataset_dir: Path,
    ckpt_path: Path,
    adapter: AdapterConfig | None = None,
    optimizer: OptimizerConfig | None = None,
    flow: FlowConfig | None = None,
    block_lr: BlockLRConfig | None = None,
    train_overrides: dict | None = None,
    num_blocks: int = 4,
) -> Trainer:
    monkeypatch.setenv("MAGE_FLOW_ALLOW_CPU", "1")
    te = _FakeQwenEncoder()
    te.requires_grad_(False).eval()
    tok_qwen = _FakeTokenizer(pad_token_id=0, eos_token_id=1)
    tok_t5 = _FakeTokenizer(pad_token_id=0, eos_token_id=1)

    def _fake_load_components(
        path,
        dtype=torch.float32,
        load_text_encoder=True,
        load_vae=True,
        load_tokenizers=True,
        load_transformer=True,
        **kwargs,
    ):
        tr = None
        llm_ad = None
        if load_transformer:
            tr = load_anima_transformer(path, kwargs.get("transformer_path"), dtype=dtype)
            tr.params.context_pad_length = 16
            llm_ad = tr.llm_adapter
        elif load_text_encoder:
            tmp_tr = load_anima_transformer(path, kwargs.get("transformer_path"), dtype=dtype)
            llm_ad = tmp_tr.llm_adapter
        return MageFlowComponents(
            transformer=tr,
            text_encoder=te if load_text_encoder else None,
            vae=None,
            tokenizer=tok_qwen if load_tokenizers else None,
            model_family="anima",
            tokenizer_2=tok_t5 if load_tokenizers else None,
            llm_adapter=llm_ad,
        )

    monkeypatch.setattr("trainer.training.train.load_components", _fake_load_components)

    train_kwargs = dict(
        model_family="anima",
        model_path=str(ckpt_path),
        output_dir=str(tmp_path / "out"),
        run_name="anima-test",
        epochs=1,
        max_steps=2,
        batch_size=2,
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
        dtype="float32",
        num_workers=0,
        progress="off",
        save_every_epochs=None,
        save_every_steps=None,
        skip_final_save=True,
        seed=42,
    )
    if train_overrides:
        train_kwargs.update(train_overrides)

    cfg = Config(
        train=TrainConfig(**train_kwargs),
        dataset=DatasetConfig(
            path=str(dataset_dir),
            resolution=64,
            min_bucket_reso=32,
            max_bucket_reso=128,
            bucket_reso_steps=16,
            source="latents",
            cache_validation="off",
        ),
        flow=flow or FlowConfig(shift=1.0),
        optimizer=optimizer or OptimizerConfig(kind="adamw", lr=1e-3),
        adapter=adapter or AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32"),
        block_lr=block_lr or BlockLRConfig(),
    )
    return Trainer(cfg)


# ---------------------------------------------------------------------------
# 1. Loader & auto-detection
# ---------------------------------------------------------------------------


def test_resolve_model_family_anima_detection(tmp_path):
    # Synthetic filename detection
    assert resolve_model_family(tmp_path / "anima-base-v1.0.safetensors") == "anima"
    assert resolve_model_family(tmp_path / "generic", transformer_path=tmp_path / "Anima_v2.safetensors") == "anima"

    # Renamed single-file checkpoint detected by llm_adapter keys in header
    renamed = tmp_path / "custom_weights.safetensors"
    _save_tiny_anima_checkpoint(renamed)
    assert resolve_model_family(renamed) == "anima"
    assert resolve_model_family(tmp_path / "unused_root", transformer_path=renamed) == "anima"

    # Diffusers directory via model_index.json
    d1 = tmp_path / "diff_anima"
    d1.mkdir()
    (d1 / "model_index.json").write_text(json.dumps({"_class_name": "AnimaPipeline"}))
    assert resolve_model_family(d1) == "anima"

    # Diffusers directory via transformer/config.json
    d2 = tmp_path / "diff_cosmos"
    (d2 / "transformer").mkdir(parents=True)
    (d2 / "transformer" / "config.json").write_text(json.dumps({"_class_name": "CosmosTransformer3DModel"}))
    assert resolve_model_family(d2) == "anima"

    # model_load_kwargs forwards tokenizer_2_path
    tc = TrainConfig(model_family="anima", tokenizer_2_path="/tmp/t5")
    kw = model_load_kwargs(tc)
    assert kw["tokenizer_2_path"] == "/tmp/t5"
    assert kw["model_family"] == "anima"

    # load_components loads tiny checkpoint + offline bundled tokenizers
    comps = load_components(
        renamed,
        dtype=torch.float32,
        load_text_encoder=False,
        load_vae=False,
        load_tokenizers=True,
        load_transformer=True,
    )
    assert comps.model_family == "anima"
    assert isinstance(comps.transformer, AnimaTransformer)
    assert comps.llm_adapter is comps.transformer.llm_adapter
    assert comps.tokenizer is not None and comps.tokenizer_2 is not None


# ---------------------------------------------------------------------------
# 2. Config & validation rules (locked #94 schema + Anima/MND/LOI/T3/Nexus)
# ---------------------------------------------------------------------------


def test_toml_roundtrip_all_phase4_fields(tmp_path):
    toml_path = tmp_path / "phase4.toml"
    toml_path.write_text(
        """
[train]
model_family = "anima"
model_path = "/models/anima-base-v1.0.safetensors"
tokenizer_2_path = "/models/t5_tokenizer"
batch_size = 4
grad_align = "nexus"
grad_align_eta = 0.25
grad_align_steps = 3
grad_align_targets = "lora"
pack_resolutions = true
attention_backend = "sdpa"
compile = "default"

[dataset]
path = "/images"
bucket_reso_steps = 16

[adapter]
kind = "lora"
rank = 16
alpha = 16.0
init = "riemann_loi"
anima_train_llm_adapter = true

[optimizer]
kind = "mnd"
lr = 2e-5
mnd_beta2 = 0.99
mnd_centered = false
mnd_num_sweeps = 2
mnd_angular_ball = true
mnd_angular_ball_clip = 0.5
mnd_cautious = true
mnd_lr_1d = 1e-4
mnd_compile_step = false
riemann_loi_batches = 6
riemann_loi_scale = 0.002
riemann_loi_zero_offset = true

[component_lr]
text_attn = 1e-5
""",
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.train.model_family == "anima"
    assert cfg.train.tokenizer_2_path == "/models/t5_tokenizer"
    assert cfg.train.grad_align == "nexus"
    assert cfg.train.grad_align_eta == pytest.approx(0.25)
    assert cfg.train.grad_align_steps == 3
    assert cfg.train.grad_align_targets == "lora"
    assert cfg.adapter.anima_train_llm_adapter is True
    assert cfg.adapter.init == "riemann_loi"
    assert cfg.optimizer.kind == "mnd"
    assert cfg.optimizer.mnd_beta2 == pytest.approx(0.99)
    assert cfg.optimizer.mnd_centered is False
    assert cfg.optimizer.mnd_num_sweeps == 2
    assert cfg.optimizer.mnd_angular_ball is True
    assert cfg.optimizer.mnd_angular_ball_clip == pytest.approx(0.5)
    assert cfg.optimizer.mnd_cautious is True
    assert cfg.optimizer.mnd_lr_1d == pytest.approx(1e-4)
    assert cfg.optimizer.riemann_loi_batches == 6
    assert cfg.optimizer.riemann_loi_scale == pytest.approx(0.002)
    assert cfg.optimizer.riemann_loi_zero_offset is True


def test_config_validation_guards():
    # Riemannion rejects fused_optimizer_groups > 0
    with pytest.raises(ValueError, match="fused_optimizer_groups"):
        OptimizerConfig(kind="riemannion", max_grad_norm=0.0, fused_optimizer_groups=2)

    # MND options rejected for non-MND optimizer
    with pytest.raises(ValueError, match="mnd_"):
        OptimizerConfig(kind="adamw", mnd_cautious=True)
    with pytest.raises(ValueError, match="mnd_"):
        OptimizerConfig(kind="riemannion", mnd_num_sweeps=2)

    # Invalid MND / LOI values rejected
    with pytest.raises(ValueError, match="mnd_beta2"):
        OptimizerConfig(kind="mnd", mnd_beta2=1.0)
    with pytest.raises(ValueError, match="riemann_loi_batches"):
        OptimizerConfig(kind="riemannion", riemann_loi_batches=0)
    with pytest.raises(ValueError, match="riemann_loi_scale"):
        OptimizerConfig(kind="riemannion", riemann_loi_scale=0.0)

    # riemann_loi only allowed on kind='lora'
    with pytest.raises(ValueError, match="kind='lora'"):
        AdapterConfig(kind="lokr", init="riemann_loi")

    # Anima rejects flux2_vae
    cfg = Config(
        train=TrainConfig(model_family="anima", flux2_vae=True),
        dataset=DatasetConfig(path="/images"),
    )
    with pytest.raises(ValueError, match="flux2_vae"):
        validate_model_options(cfg)

    # Anima rejects cache_text_embeddings with anima_train_llm_adapter=True or Full-FT
    cfg_cache_llm = Config(
        train=TrainConfig(model_family="anima", cache_text_embeddings=True),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="lora", anima_train_llm_adapter=True),
    )
    with pytest.raises(ValueError, match="anima_train_llm_adapter"):
        validate_model_options(cfg_cache_llm)

    # Anima Full-FT freezes llm_adapter by default (so cache_text_embeddings is allowed),
    # and rejects cache_text_embeddings only when anima_train_llm_adapter=True.
    cfg_cache_ft_default = Config(
        train=TrainConfig(model_family="anima", cache_text_embeddings=True),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="none"),
    )
    validate_model_options(cfg_cache_ft_default)

    cfg_cache_ft_llm = Config(
        train=TrainConfig(model_family="anima", cache_text_embeddings=True),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="none", anima_train_llm_adapter=True),
    )
    with pytest.raises(ValueError, match="anima_train_llm_adapter"):
        validate_model_options(cfg_cache_ft_llm)

    # Anima LoRA with anima_train_llm_adapter=False STILL has text_attn targets (cross_attn!)
    cfg_text_lr = Config(
        train=TrainConfig(model_family="anima", cache_text_embeddings=True),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="lora", anima_train_llm_adapter=False),
        component_lr=ComponentLRs(text_attn=5e-5),
    )
    validate_model_options(cfg_text_lr)

    # Anima block_lr enforces 28 blocks (0..27)
    cfg_blr_ok = Config(
        train=TrainConfig(model_family="anima"),
        dataset=DatasetConfig(path="/images"),
        block_lr=BlockLRConfig(enabled=True, ranges=[dict(start=0, end=27, lr_mul=0.5)]),
    )
    validate_model_options(cfg_blr_ok)
    assert len(cfg_blr_ok.block_lr.expanded(ANIMA_BLOCK_COUNT)) == 28

    cfg_blr_bad = Config(
        train=TrainConfig(model_family="anima"),
        dataset=DatasetConfig(path="/images"),
        block_lr=BlockLRConfig(enabled=True, ranges=[dict(start=0, end=28, lr_mul=0.5)]),
    )
    with pytest.raises(ValueError, match="28-block"):
        validate_model_options(cfg_blr_bad)

    # grad_align guards
    cfg_ga_small = Config(
        train=TrainConfig(model_family="anima", grad_align="t3", batch_size=1, gradient_accumulation_steps=1),
        dataset=DatasetConfig(path="/images"),
    )
    with pytest.raises(ValueError, match="at least 2 splits"):
        validate_model_options(cfg_ga_small)

    cfg_ga_mid_accum = Config(
        train=TrainConfig(model_family="anima", grad_align="nexus", grad_align_steps=3, batch_size=4, gradient_accumulation_steps=2),
        dataset=DatasetConfig(path="/images"),
    )
    with pytest.raises(ValueError, match="gradient_accumulation_steps >= 3"):
        validate_model_options(cfg_ga_mid_accum)

    cfg_ga_fused = Config(
        train=TrainConfig(model_family="anima", grad_align="t3", batch_size=2),
        dataset=DatasetConfig(path="/images"),
        optimizer=OptimizerConfig(kind="adamw8bit", max_grad_norm=0.0, fused_optimizer_groups=2),
    )
    with pytest.raises(ValueError, match="fused_optimizer_groups"):
        validate_model_options(cfg_ga_fused)

    cfg_ga_lora_ft = Config(
        train=TrainConfig(model_family="anima", grad_align="t3", batch_size=2, grad_align_targets="lora"),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="none"),
    )
    with pytest.raises(ValueError, match="grad_align_targets='lora'"):
        validate_model_options(cfg_ga_lora_ft)

    # Anima unlocks standard / balanced / fast SDNQ presets for BF16 adapters
    for preset in ("standard", "balanced", "fast"):
        cfg_q = Config(
            train=TrainConfig(model_family="anima", dtype="bfloat16"),
            dataset=DatasetConfig(path="/images"),
            adapter=AdapterConfig(kind="lora", rank=16, alpha=16.0, dtype="bfloat16"),
            quant=QuantConfig(preset=preset),
        )
        validate_model_options(cfg_q)

    # Anima staged resolution schedule allowed
    from trainer.training.resolution_schedule import ResolutionSchedule, ResolutionStage

    cfg_staged = Config(
        train=TrainConfig(
            model_family="anima",
            pack_resolutions=True,
            attention_backend="torch_varlen",
            batch_size={512: 4, 1024: 2},
            max_steps=10,
        ),
        dataset=DatasetConfig(path="/images", resolutions=[512, 1024], source="latents"),
        resolution_schedule=ResolutionSchedule(
            enabled=True,
            stages=[ResolutionStage(512, share=0.5), ResolutionStage(1024, share=0.5)],
        ),
    )
    cfg_staged.resolution_schedule.validate(cfg_staged)


# ---------------------------------------------------------------------------
# 3. Full 685-key classification, targets, block_lr, export & reload
# ---------------------------------------------------------------------------


def test_full_28_block_anima_classify_and_target_counts():
    with torch.device("meta"):
        full = AnimaTransformer(AnimaParams())
    names = [n for n, _ in full.named_parameters()]
    assert len(names) == 685
    counts: dict[str, int] = {}
    for n in names:
        c = classify(n)
        counts[c] = counts.get(c, 0) + 1
    assert set(counts) == {"image_attn", "text_attn", "mlp", "adaln", "base"}
    assert block_count_for_family("anima") == 28

    t_dit_only = adapter_target_names(full, ["image_attn", "text_attn", "mlp"], anima_train_llm_adapter=False)
    t_with_llm = adapter_target_names(full, ["image_attn", "text_attn", "mlp"], anima_train_llm_adapter=True)
    assert len(t_dit_only) == 280
    assert len(t_with_llm) == 341
    assert all(t.startswith("blocks.") for t in t_dit_only)
    assert len([t for t in t_with_llm if t.startswith("llm_adapter.")]) == 61


@pytest.mark.parametrize(
    "kind,algo",
    [
        ("lora", "locon"),
        ("lokr", "locon"),
        ("lycoris_lora", "locon"),
        ("lycoris_lora", "lokr"),
        ("lycoris_lora", "dora"),
    ],
)
@pytest.mark.parametrize("train_llm", [False, True])
def test_anima_adapter_inject_block_lr_export_and_reload(tmp_path, kind, algo, train_llm):
    model = tiny_anima(num_blocks=4, llm_num_layers=2)
    acfg = AdapterConfig(
        kind=kind,
        lycoris_algo=algo,
        rank=4,
        alpha=4.0,
        dtype="float32",
        anima_train_llm_adapter=train_llm,
    )
    apply_adapter(model, acfg)

    # Verify block_lr scales blocks.0..3 and leaves llm_adapter untouched
    blr = BlockLRConfig(
        enabled=True,
        ranges=[dict(start=0, end=1, lr_mul=0.5), dict(start=2, end=3, lr_mul=1.5)],
    )
    report = build_adapter_param_groups(model, ComponentLRs(), default_lr=1e-3, block_lr=blr)
    lr_by_id = {id(p): g["lr"] for g in report.groups for p in g["params"]}
    llm_params = [(n, p) for n, p in model.named_parameters() if n.startswith("llm_adapter.") and p.requires_grad]
    if train_llm:
        assert len(llm_params) > 0
        assert all(lr_by_id[id(p)] == pytest.approx(1e-3) for _, p in llm_params)
    else:
        assert len(llm_params) == 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("blocks.0.", "blocks.1.")):
            assert lr_by_id[id(p)] == pytest.approx(5e-4)
        elif n.startswith(("blocks.2.", "blocks.3.")):
            assert lr_by_id[id(p)] == pytest.approx(1.5e-3)

    # Nonzero update before export so reload verifies actual weights
    for p in model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.add_(torch.randn_like(p) * 0.05)

    cfg = Config(
        train=TrainConfig(model_family="anima", run_name="anima-exp"),
        dataset=DatasetConfig(path="/images"),
        adapter=acfg,
    )
    export_checkpoint(model, tmp_path, "test_adapter", cfg, torch.float32, step=5)
    out_file = tmp_path / "test_adapter.safetensors"
    with safe_open(str(out_file), framework="pt") as f:
        keys = set(f.keys())
        meta = f.metadata() or {}
    assert meta["model"] == "anima"
    assert all(k.startswith("diffusion_model.") for k in keys)
    assert any(k.startswith("diffusion_model.blocks.0.") for k in keys)
    assert any(k.startswith("diffusion_model.llm_adapter.") for k in keys) == train_llm

    # Strict weights-only reload into fresh model
    fresh = tiny_anima(num_blocks=4, llm_num_layers=2)
    apply_adapter(fresh, acfg)
    info = load_adapter_weights(fresh, str(out_file))
    assert info["mode"] == "weights"
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), fresh.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)


def test_anima_full_finetune_native_export_and_reload(tmp_path):
    model = tiny_anima(num_blocks=4, llm_num_layers=2)
    cfg = Config(
        train=TrainConfig(model_family="anima", run_name="anima-ft", save_native=True),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="none"),
    )
    export_checkpoint(model, tmp_path, "custom_ft", cfg, torch.float32, step=3)
    out_file = tmp_path / "custom_ft.safetensors"
    state = load_file(str(out_file))
    assert all(k.startswith("net.") for k in state)
    assert resolve_model_family(out_file) == "anima"
    reloaded = load_anima_transformer(out_file, dtype=torch.float32)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[k], v, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 4. SDNQ quantization on AnimaTransformer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["frozen", "training"])
def test_anima_sdnq_quantization_skip_keys_and_backward(tmp_path, mode):
    torch.manual_seed(123)
    # SDNQ group_size=0 requires weight dims >= 128 to quantize Linear layers.
    model = AnimaTransformer(
        AnimaParams(
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            model_channels=128,
            num_blocks=6,
            num_heads=4,
            mlp_ratio=2.0,
            crossattn_emb_channels=128,
            adaln_lora_dim=128,
            concat_padding_mask=True,
            has_llm_adapter=True,
            llm_adapter_vocab_size=128,
            llm_adapter_source_dim=128,
            llm_adapter_target_dim=128,
            llm_adapter_model_dim=128,
            llm_adapter_num_layers=2,
            llm_adapter_num_heads=4,
            llm_adapter_use_self_attn=True,
            context_pad_length=16,
        )
    )
    model.configure_execution(gradient_checkpointing=False)
    qcfg = QuantConfig(
        mode=mode,
        weights_dtype="int8",
        group_size=0,
        use_quantized_matmul=False,
        use_stochastic_rounding=False,
    )
    model = quantize_module(model, qcfg, torch.device("cpu"), torch.float32, use_qmm=False)
    nq, ntotal, skipped = quantized_layer_report(model)
    assert nq > 0 and nq < ntotal

    # Protected modules MUST remain unquantized
    for protected_prefix in (
        "x_embedder",
        "t_embedder",
        "final_layer",
        "llm_adapter",
        "blocks.0.",
        "blocks.4.",
        "blocks.5.",
    ):
        assert any(s.startswith(protected_prefix) for s in skipped), f"{protected_prefix} not skipped"

    # Middle blocks (1, 2, 3) MUST be quantized
    for mid in ("blocks.1.self_attn.q_proj", "blocks.2.mlp.layer1", "blocks.3.cross_attn.output_proj"):
        assert mid not in skipped, f"{mid} unexpectedly skipped"

    if mode == "frozen":
        acfg = AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32")
        apply_adapter(model, acfg)
        groups = build_adapter_param_groups(model, ComponentLRs(), 1e-3).groups
        opt = build_optimizer(groups, OptimizerConfig(kind="adamw", lr=1e-3), model=model)
    else:
        groups = build_param_groups(model, ComponentLRs(), 1e-3).groups
        opt = build_optimizer(groups, OptimizerConfig(kind="adamw8bit", lr=1e-3), model=model)

    x = torch.randn(2, 16, 1, 8, 8)
    t = torch.tensor([0.3, 0.7])
    ctx = torch.randn(2, 10, 128)
    lengths = torch.tensor([6, 10], dtype=torch.int32)
    pred = model(x, t, (ctx, lengths), return_dict=False)[0]
    loss = pred.square().mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    opt.step()

    if mode == "training":
        cfg = Config(
            train=TrainConfig(model_family="anima", run_name="qft", save_native=True),
            dataset=DatasetConfig(path="/images"),
            adapter=AdapterConfig(kind="none"),
            quant=qcfg,
        )
        n_exported = export_checkpoint(model, tmp_path, "qft_out", cfg, torch.float32, step=1)
        assert n_exported == len(model.state_dict())


# ---------------------------------------------------------------------------
# 5. Flow 8x / patch_size=2 parity & HF loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flow_kwargs",
    [
        dict(shift=3.0, res_shift=True),
        dict(shift=None, flux_shift=True),
        dict(shift=3.0, cabal_shift=True),
        dict(timestep_sample_method="moss", shift=1.0, res_shift=True),
    ],
)
def test_flow_patch_size_2_matches_16x_token_grid(flow_kwargs):
    fcfg = FlowConfig(**flow_kwargs)
    lat_16x = torch.zeros(4, 128, 1, 64, 64)
    lat_8x = torch.zeros(4, 16, 1, 128, 128)
    g1 = torch.Generator().manual_seed(1234)
    g2 = torch.Generator().manual_seed(1234)
    _, t1, _ = prepare_flow_batch(lat_16x, fcfg, timestep_generator=g1, patch_size=1)
    _, t2, _ = prepare_flow_batch(lat_8x, fcfg, timestep_generator=g2, patch_size=2)
    torch.testing.assert_close(t1, t2, rtol=0, atol=0)


def test_hf_loss_anima_8x_patch2():
    clean = torch.randn(2, 16, 1, 16, 16)
    noisy = torch.randn_like(clean)
    pred = torch.randn_like(clean, requires_grad=True)
    t = torch.tensor([0.2, 0.8])
    loss = hf_loss(pred, noisy, clean, t, patch=2, exponent=1.0, unpack_2x2=False)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# 6. End-to-end Trainer runs: MND, Riemannion + LOI, TextCache, T3, Nexus, Packed
# ---------------------------------------------------------------------------


def test_trainer_anima_mnd_block_lr_hf_and_save(monkeypatch, tmp_path):
    ds = _write_fake_anima_dataset(tmp_path / "ds", count=6)
    ckpt = _save_tiny_anima_checkpoint(tmp_path / "anima-base-v1.0.safetensors")
    trainer = _make_anima_trainer(
        monkeypatch,
        tmp_path,
        dataset_dir=ds,
        ckpt_path=ckpt,
        optimizer=OptimizerConfig(
            kind="mnd",
            lr=1e-3,
            mnd_beta2=0.98,
            mnd_num_sweeps=2,
            mnd_cautious=True,
        ),
        flow=FlowConfig(shift=1.0, hf_scale=0.1),
        block_lr=BlockLRConfig(enabled=True, ranges=[dict(start=0, end=1, lr_mul=0.5), dict(start=2, end=3, lr_mul=1.5)]),
        train_overrides=dict(skip_final_save=False, max_steps=2),
    )
    assert trainer._flow_patch_size == 2
    assert trainer.hf_patch == 2 and trainer.hf_unpack_2x2 is False
    before = {n: p.detach().clone() for n, p in trainer.transformer.named_parameters() if p.requires_grad}
    trainer.train()
    assert trainer.global_step == 2
    assert trainer.successful_updates == 2
    assert any(not torch.equal(before[n], p) for n, p in trainer.transformer.named_parameters() if n in before)
    saved = tmp_path / "out" / "anima-test" / "anima-test.safetensors"
    assert saved.is_file()


def test_trainer_anima_text_cache_and_riemannion_loi(monkeypatch, tmp_path):
    ds = _write_fake_anima_dataset(tmp_path / "ds", count=6)
    ckpt = _save_tiny_anima_checkpoint(tmp_path / "anima-base-v1.0.safetensors")
    trainer = _make_anima_trainer(
        monkeypatch,
        tmp_path,
        dataset_dir=ds,
        ckpt_path=ckpt,
        adapter=AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", init="riemann_loi"),
        optimizer=OptimizerConfig(kind="riemannion", lr=1e-3, riemann_loi_batches=2, riemann_loi_scale=1e-3),
        train_overrides=dict(cache_text_embeddings=True, max_steps=2),
    )
    assert trainer.text_cache is not None
    assert trainer.riemann_loi_summary is not None
    assert trainer.riemann_loi_summary["layers_initialized"] > 0
    assert trainer.riemann_loi_summary["compensated_layers"] > 0
    # Verify LOI produced non-zero lora_B weights before step 1
    assert any(
        p.abs().max().item() > 0
        for n, p in trainer.transformer.named_parameters()
        if ".lora_B." in n
    )
    trainer.train()
    assert trainer.global_step == 2
    assert trainer.successful_updates == 2


@pytest.mark.parametrize(
    "grad_align,steps,batch_size,grad_accum,train_llm,pack",
    [
        ("t3", 2, 2, 1, True, False),     # batch-split T3 + trainable llm_adapter + trailing B=1 fallback (count=5)
        ("t3", 2, 1, 2, False, False),    # micro-batch T3 at batch_size=1
        ("nexus", 2, 2, 1, False, True),  # batch-split Nexus on packed variable-resolution batches
        ("nexus", 3, 1, 3, True, False),  # micro-batch Nexus K=3 + trainable llm_adapter
    ],
)
def test_trainer_anima_grad_align_modes(
    monkeypatch, tmp_path, grad_align, steps, batch_size, grad_accum, train_llm, pack
):
    buckets = [(64, 64), (64, 48), (48, 64)] if pack else None
    # Use odd count=5 for batch_size=2, grad_accum=1 so trailing B=1 fallback is also exercised if reached
    count = 5 if (batch_size == 2 and grad_accum == 1 and not pack) else 6
    ds = _write_fake_anima_dataset(tmp_path / "ds", count=count, buckets=buckets)
    ckpt = _save_tiny_anima_checkpoint(tmp_path / "anima-base-v1.0.safetensors")
    trainer = _make_anima_trainer(
        monkeypatch,
        tmp_path,
        dataset_dir=ds,
        ckpt_path=ckpt,
        adapter=AdapterConfig(
            kind="lora",
            rank=4,
            alpha=4.0,
            dtype="float32",
            anima_train_llm_adapter=train_llm,
        ),
        optimizer=OptimizerConfig(kind="riemannion", lr=1e-3),
        train_overrides=dict(
            grad_align=grad_align,
            grad_align_eta=0.1,
            grad_align_steps=steps,
            grad_align_targets="lora",
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            pack_resolutions=pack,
            epochs=1,
            max_steps=3 if count == 5 else 2,
        ),
    )
    before = {n: p.detach().clone() for n, p in trainer.transformer.named_parameters() if p.requires_grad}
    trainer.train()
    assert trainer.successful_updates >= 2
    assert trainer.grad_aligner._active_phase is None
    assert any(not torch.equal(before[n], p) for n, p in trainer.transformer.named_parameters() if n in before)
    if train_llm:
        assert any(
            not torch.equal(before[n], p)
            for n, p in trainer.transformer.named_parameters()
            if n.startswith("llm_adapter.") and n in before
        )


def test_stabilize_compile_checkpoint_threads(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(n))

    cfg_compile = Config(
        train=TrainConfig(model_family="anima", compile="default", gradient_checkpointing=True),
        dataset=DatasetConfig(path="/images"),
    )
    # CPU untouched
    assert _stabilize_compile_checkpoint_threads(cfg_compile, torch.device("cpu")) is False
    assert calls == []
    # CUDA + compile + GC -> pins num_threads=1
    assert _stabilize_compile_checkpoint_threads(cfg_compile, torch.device("cuda")) is True
    assert calls == [1]
    # Non-compile untouched
    cfg_eager = Config(
        train=TrainConfig(model_family="anima", compile=None, gradient_checkpointing=True),
        dataset=DatasetConfig(path="/images"),
    )
    assert _stabilize_compile_checkpoint_threads(cfg_eager, torch.device("cuda")) is False
    assert calls == [1]


def test_split_batch_regular_and_packed():
    reg = {
        "latents": torch.arange(5 * 2).reshape(5, 2),
        "captions": ["a", "b", "c", "d", "e"],
        "bucket": (64, 64),
        "paths": ["0", "1", "2", "3", "4"],
    }
    parts = _split_batch(reg, 2)
    assert [len(p["captions"]) for p in parts] == [3, 2]
    assert parts[0]["bucket"] == (64, 64) and parts[1]["bucket"] == (64, 64)
    assert parts[0]["latents"].shape == (3, 2) and parts[1]["latents"].shape == (2, 2)

    packed = {
        "latents": [torch.ones(1, 2) * i for i in range(4)],
        "captions": ["a", "b", "c", "d"],
        "bucket": [(64, 64), (80, 64), (64, 80), (64, 64)],
        "paths": ["0", "1", "2", "3"],
    }
    p_parts = _split_batch(packed, 3)
    assert [len(p["captions"]) for p in p_parts] == [2, 1, 1]
    assert [len(p["latents"]) for p in p_parts] == [2, 1, 1]


# ---------------------------------------------------------------------------
# 7. Real 2-rank gloo DDP parity: LOI + Riemannion + MND + T3 + Nexus
# ---------------------------------------------------------------------------


def _ddp_worker(rank: int, world_size: int, init_file: str, mode: str, opt_kind: str, out_dir: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = tiny_anima(num_blocks=2, llm_num_layers=1, seed=123)
        acfg = AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", init="riemann_loi")
        apply_adapter(model, acfg)
        ddp = torch.nn.parallel.DistributedDataParallel(model)

        groups = build_adapter_param_groups(ddp.module, ComponentLRs(), 1e-3).groups
        opt = build_optimizer(groups, OptimizerConfig(kind=opt_kind, lr=1e-3), model=ddp)

        # Distinct per-rank calibration inputs -> LOI must sync & broadcast identically
        def _calib(_m=None):
            g = torch.Generator().manual_seed(1000 + rank)
            with ddp.no_sync():
                x = torch.randn(2, 16, 1, 8, 8, generator=g)
                t = torch.tensor([0.25, 0.75])
                ctx = torch.randn(2, 8, 32, generator=g)
                lens = torch.tensor([6, 8], dtype=torch.int32)
                loss = ddp(x, t, (ctx, lens), return_dict=False)[0].square().mean()
                loss.backward()

        summary = apply_riemann_loi(
            ddp,
            _calib,
            rank=4,
            alpha=4.0,
            scale_factor=1e-3,
            compensate_base=True,
            ddp_broadcast=True,
            seed=42,
        )
        assert summary["layers_initialized"] > 0

        # Snapshot post-LOI weights to assert rank0 == rank1
        post_loi = {k: v.detach().cpu().clone() for k, v in ddp.module.state_dict().items()}
        torch.save(post_loi, Path(out_dir) / f"post_loi_r{rank}.pt")

        aligner = GradientAligner(mode=mode, eta=0.1, inner_steps=2, targets="lora", model=ddp, sync_grads=True)
        for step in range(2):
            g = torch.Generator().manual_seed(5000 + step * 17 + rank)
            xs = [torch.randn(1, 16, 1, 8, 8, generator=g) for _ in range(2)]
            ctxs = [torch.randn(1, 8, 32, generator=g) for _ in range(2)]
            lens = torch.tensor([6], dtype=torch.int32)
            t = torch.tensor([0.5])

            with ddp.no_sync():
                if mode == "t3":
                    opt.zero_grad(set_to_none=True)
                    ddp(xs[0], t, (ctxs[0], lens), return_dict=False)[0].square().mean().backward()
                    aligner.begin_t3_query(ddp)
                    ddp(xs[1], t, (ctxs[1], lens), return_dict=False)[0].square().mean().backward()
                    aligner.finish_t3(ddp)
                else:
                    aligner.begin_nexus(ddp)
                    for i in range(2):
                        opt.zero_grad(set_to_none=True)
                        ddp(xs[i], t, (ctxs[i], lens), return_dict=False)[0].square().mean().backward()
                        aligner.nexus_inner_step(ddp)
                    aligner.finish_nexus(ddp)
            opt.step()
            opt.zero_grad(set_to_none=True)

        post_train = {k: v.detach().cpu().clone() for k, v in ddp.module.state_dict().items()}
        torch.save(post_train, Path(out_dir) / f"post_train_r{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode,opt_kind", [("t3", "riemannion"), ("nexus", "mnd")])
def test_ddp_2rank_anima_loi_and_grad_align_weight_parity(tmp_path, mode, opt_kind):
    init_file = str(tmp_path / f"ddp_{mode}_{opt_kind}.init")
    out_dir = tmp_path / f"out_{mode}_{opt_kind}"
    out_dir.mkdir()
    mp.spawn(
        _ddp_worker,
        args=(2, init_file, mode, opt_kind, str(out_dir)),
        nprocs=2,
        join=True,
    )
    for stage in ("post_loi", "post_train"):
        r0 = torch.load(out_dir / f"{stage}_r0.pt", weights_only=True)
        r1 = torch.load(out_dir / f"{stage}_r1.pt", weights_only=True)
        assert set(r0) == set(r1)
        for k in r0:
            torch.testing.assert_close(r0[k], r1[k], rtol=0, atol=1e-6, msg=f"{stage} diverged on {k}")


def test_anima_int8_mm_skip_policy_and_frozen_llm_adapter_full_ft():
    from trainer.training.quant import QuantConfig, SKIP_POLICIES, _ANIMA_INT8_MM

    assert "anima_int8_mm" in SKIP_POLICIES
    qcfg = QuantConfig(
        mode="training",
        weights_dtype="int8",
        group_size=-1,
        use_quantized_matmul=True,
        skip_policy="anima_int8_mm",
        use_stochastic_rounding=True,
    )
    keys = set(qcfg.skip_keys())
    assert len(_ANIMA_INT8_MM) == 33
    for k in _ANIMA_INT8_MM:
        assert k in keys

    # Full-FT build_param_groups freezes llm_adapter by default on Anima.
    model = tiny_anima(num_blocks=2, llm_num_layers=1, seed=7)
    report = build_param_groups(model, ComponentLRs(), default_lr=1e-5)
    llm_params = [p for n, p in model.named_parameters() if n.startswith("llm_adapter.")]
    assert llm_params
    assert all(not p.requires_grad for p in llm_params)
    grouped_ids = {id(p) for g in report.groups for p in g["params"]}
    assert all(id(p) not in grouped_ids for p in llm_params)

    # OptimizerConfig + validate_model_options allow MND + SDNQ training + quantize_state/use_kahan.
    cfg = Config(
        train=TrainConfig(model_family="anima", grad_align="nexus", grad_align_eta=6.0, batch_size=4),
        dataset=DatasetConfig(path="/images"),
        adapter=AdapterConfig(kind="none"),
        quant=qcfg,
        optimizer=OptimizerConfig(kind="mnd", lr=1e-5, quantize_state=True, use_kahan=True, mnd_angular_ball=True),
    )
    validate_model_options(cfg)
