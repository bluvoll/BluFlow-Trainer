"""Keymask wiring against small synthetic inputs, without taking optimizer steps."""

import os
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from trainer.data.cache import audit_cache, cache_path
from trainer.data.cache_provenance import atomic_save
from trainer.data.dataset import (
    IMAGE_EXTENSIONS,
    DatasetConfig,
    MageFlowDataset,
    collate,
)
from trainer.data.keymasks import PhraseMatcher
from trainer.data.packed import collate_native
from trainer.tools.cache_latents import _images
from trainer.training.keymask import KeymaskConfig, phrase_loss, prepare_keymask

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def matcher():
    from transformers import AutoTokenizer

    from trainer.modeling.moss_loader import ASSETS

    return PhraseMatcher(
        AutoTokenizer.from_pretrained(ASSETS, local_files_only=True), 128
    )


def test_final_caption_spans(matcher):
    from trainer.modeling.moss_loader import format_prompt

    text = "veloriq, glasses, RED hair. A girl with red hair."
    hits = matcher(text, ["veloriq", "red hair", "lass", "user", "glasses"])
    assert set(hits) == {"veloriq", "red hair", "glasses"}
    assert len(hits["veloriq"]) > 1
    ids = matcher.tokenizer(format_prompt(matcher.tokenizer, text)).input_ids
    decode = matcher.tokenizer.decode
    assert (
        decode([ids[i] for i in hits["red hair"]]).strip().lower()
        == "red hair red hair"
    )
    assert matcher("", hits) == {}
    assert not matcher("a red hairband", ["red hair"])
    assert not matcher("hair, glasses", ["red hair"])
    assert matcher("glasses. A girl with red   hair.", ["red hair"])
    truncated = PhraseMatcher(matcher.tokenizer, hits["veloriq"][-1])
    assert not truncated(text, ["veloriq"])
    assert matcher("veloriq", ["veloriq"])["veloriq"] == hits["veloriq"]


def test_sidecars_and_latents(tmp_path, matcher):
    from trainer.training.train import Trainer

    painted = tmp_path / "normal"
    painted.mkdir()
    mask = Image.new("L", (320, 200))
    ImageDraw.Draw(mask).rectangle((40, 36, 200, 100), fill=255)
    for stem in ("a", "b.art"):
        mask.convert("RGB").save(tmp_path / f"{stem}.png")
        (tmp_path / f"{stem}.txt").write_text("red hair, braid", encoding="utf8")
        Image.new("L", mask.size, 255).save(painted / f"{stem}.png")
    for key in ("red hair", "braid"):
        mask.save(tmp_path / f"b.art.keymask.{key}.png")
    cfg = DatasetConfig(
        path=str(tmp_path), mask_path=str(painted), source="encode", resolution=256
    )
    assert len(_images(tmp_path)) == len(MageFlowDataset(cfg)) == 2
    assert len(audit_cache(tmp_path, IMAGE_EXTENSIONS).uncached_images) == 2
    ds = MageFlowDataset(cfg, keymasks=True)
    assert all(ds[i]["mask"].min() == 1 for i in range(2))
    assert "keymasks" not in ds[0]
    coverage = ds[1]["keymasks"]["red hair"]
    expected = (
        ((ds[1]["pixels"][0, 0] + 1) / 2).view(12, 16, 20, 16).mean((1, 3)).flatten()
    )
    torch.testing.assert_close(coverage, expected)
    for fn in (collate, collate_native):
        batch = fn([ds[0], ds[1]])
        assert batch["keymasks"][0] == {}
        assert set(batch["keymasks"][1]) == {"red hair", "braid"}

    # Cached variants are the authority even when the original .txt has both tags.
    ds.caption_variation_cache = SimpleNamespace(caption=lambda *a, **kw: "A braid.")
    assert set(matcher(ds[1]["caption"], ds[1]["keymasks"])) == {"braid"}
    ds.caption_variation_cache.caption = lambda *a, **kw: ""
    assert not matcher(ds[1]["caption"], ds[1]["keymasks"])
    for entry in ds.entries:
        w, h = entry.bucket
        atomic_save(
            {"latents": torch.zeros(128, 1, h // 16, w // 16)},
            cache_path(entry.path, entry.bucket),
            {
                "original_size": "320x200",
                "bucket": f"{w}x{h}",
                "crop_ltrb": "0,4,320,196",
            },
        )
        entry.path.unlink()
    cfg.source = "auto"
    cached = MageFlowDataset(cfg, keymasks=True)
    torch.testing.assert_close(cached[1]["keymasks"]["red hair"], coverage)
    # Match a recorded non-central crop. The first four rows differ from the center crop.
    entry = ds.entries[1]
    atomic_save(
        {"latents": torch.zeros(128, 1, 12, 20)},
        cache_path(entry.path, entry.bucket),
        {"original_size": "320x200", "bucket": "320x192", "crop_ltrb": "0,0,320,192"},
    )
    shifted = MageFlowDataset(cfg, keymasks=True)
    top = torch.tensor(list(mask.getdata())).float().view(200, 320)[:192] / 255
    top = top.view(12, 16, 20, 16).mean((1, 3)).flatten()
    assert not torch.equal(coverage, top)
    torch.testing.assert_close(shifted[1]["keymasks"]["red hair"], top)
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = SimpleNamespace(keymask=KeymaskConfig(mode="positive"))
    trainer.dataset = cached
    identity = trainer._with_keymask_identity("base")
    cached.entries[1].keymasks["red hair"][0] += 0.1
    assert identity != trainer._with_keymask_identity("base")


def test_invalid_and_empty_masks(tmp_path):
    Image.new("RGB", (256, 256)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("red hair")
    cfg = DatasetConfig(path=str(tmp_path), resolution=256, source="encode")
    path = tmp_path / "a.keymask.red hair.png"
    Image.new("L", (256, 256)).save(path)
    with pytest.warns(UserWarning, match="no spatial contrast"):
        assert not MageFlowDataset(cfg, keymasks=True).entries[0].keymasks
    Image.new("L", (300, 256)).save(path)
    with pytest.raises(ValueError, match="aspect"):
        MageFlowDataset(cfg, keymasks=True)
    Image.new("L", (256, 256)).save(tmp_path / "a.keymask.red  hair.png")
    with pytest.raises(ValueError, match="Duplicate"):
        MageFlowDataset(cfg, keymasks=True)


@pytest.mark.parametrize("competitive", [True, False])
def test_hinge_gradients(competitive):
    logits = torch.tensor([[0.1, 0.5], [0.2, 0.4], [0.9, 0.7]], requires_grad=True)
    coverage = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    loss, _ = phrase_loss(logits, coverage, 5.0, competitive)
    (grad,) = torch.autograd.grad(loss, logits)
    assert (grad[coverage.bool()] < 0).all()
    outside = grad[~coverage.bool()]
    assert (outside > 0).all() if competitive else (outside == 0).all()
    assert phrase_loss(coverage, coverage, 0.4, competitive)[0] == 0


@pytest.mark.parametrize(
    ("kind", "checkpoint", "compile_block"),
    [
        ("lora", False, False),
        ("lora", True, False),
        ("lora", True, True),
        ("lycoris_lora", True, False),
    ],
)
def test_packed_forward_and_gradients(kind, checkpoint, compile_block, matcher):
    from trainer.modeling.moss_image import MOSSImage, MOSSParams
    from trainer.modeling.moss_loader import format_prompt
    from trainer.training.params import AdapterConfig, apply_adapter

    torch.manual_seed(27)
    model = MOSSImage(
        MOSSParams(
            dim=32,
            ffn_dim=48,
            num_heads=2,
            num_layers=2,
            text_dim=16,
            latent_channels=8,
        )
    )
    apply_adapter(model, AdapterConfig(kind=kind, rank=4, alpha=4, dtype="float32"))
    model.configure_execution(gradient_checkpointing=checkpoint)
    if compile_block:
        model.block_forward = torch.compile(
            model.block_forward, backend="eager", fullgraph=True, dynamic=True
        )
    model.train()
    x = [torch.randn(1, 8, 1, 2, 2), torch.randn(1, 8, 1, 3, 2)]
    captions = ["", "red hair, veloriq"]
    lengths = [
        len(matcher.tokenizer(format_prompt(matcher.tokenizer, c)).input_ids)
        for c in captions
    ]
    context = (
        torch.randn(2, max(lengths), 16),
        torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None],
    )
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    masks = [{"absent": mask[:4]}, {"red hair": mask, "veloriq": mask.roll(1)}]
    batch = {"captions": captions, "latents": x, "keymasks": masks}
    config = KeymaskConfig(mode="positive", margin=10, blocks=[1])
    target, indices, count = prepare_keymask(batch, context, matcher, config)
    assert indices == [1] and count == 2
    t = torch.tensor([0.35, 0.5])
    normal = model(x, t, context)
    assert len(normal) == 1
    pred, aux = model(x, t, context, keymask=target, keymask_blocks=(1,))
    assert all(torch.equal(a, b) for a, b in zip(normal[0], pred))
    assert aux.shape == (1, 2)
    # Disturbing the unsupervised sample must not change this example's scores.
    _, other = model([x[0] * 11, x[1]], t, context, keymask=target, keymask_blocks=(1,))
    torch.testing.assert_close(aux, other)
    aux[0, 0].backward()
    for proj in ("q", "k"):
        layer = model.layers[1].proj[proj]
        up = (
            layer.lycoris_adapter.lora_up
            if kind == "lycoris_lora"
            else layer.lora_B.default
        )
        grad = up.weight.grad
        assert grad.isfinite().all() and grad.norm() > 0


def test_schedule_config_and_metrics(tmp_path):
    from trainer.gui import bridge
    from trainer.training.config import load_config
    from trainer.ui_core.config import evaluate
    from trainer.ui_core.metrics import parse_step

    cfg = KeymaskConfig(mode="competitive", blocks=[3, 6])
    for progress, factor in [
        (0, 0.5),
        (0.1, 1),
        (0.35, 1),
        (0.475, 0.5),
        (0.6, 0),
        (1, 0),
    ]:
        assert cfg.weight(progress) == pytest.approx(cfg.scale * factor)
    assert KeymaskConfig(fade_end=0.5, mode="positive").weight(0.5) == 0
    assert not KeymaskConfig().enabled
    for invalid in (
        {"blocks": [0, 42]},
        {"blocks": [2, 2]},
        {"margin": -1},
        {"fade_end": 0},
        {"mode": "bad"},
    ):
        with pytest.raises(ValueError):
            KeymaskConfig(**invalid)
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "train.model_family": "moss_image",
    }
    flat.update({f"keymask.{k}": v for k, v in asdict(cfg).items()})
    path = tmp_path / "moss.toml"
    bridge.write_toml(path, bridge.prune_defaults(flat))
    assert load_config(path).keymask == cfg
    state = evaluate(flat)
    assert state["experimental"] and state["enabled"]["keymask.scale"]
    rec = parse_step(
        "e0 step 1/4 loss 0.20  keymask 0.015  km_weight 0.01  km_matched 3  km_skipped 1  km_margin -0.2  lr 1e-4 1.0s/it peak 2.0GB"
    )
    assert (
        rec["mse"] == pytest.approx(0.185)
        and rec["km_matched"] == 3
        and rec["km_margin"] == -0.2
    )


@pytest.mark.parametrize("mode", ["bucket", "samples", "tokens"])
def test_trainer_integration_and_fade(mode, matcher, monkeypatch):
    from trainer.modeling.moss_image import MOSSImage, MOSSParams
    from trainer.training.config import Config
    from trainer.training.flow_rng import FlowRNG
    from trainer.training.train import Trainer

    torch.manual_seed(11)
    cfg = Config(dataset=DatasetConfig(path="unused"))
    cfg.train.model_family = "moss_image"
    cfg.train.pack_resolutions = mode != "bucket"
    cfg.train.pack_mode = "tokens" if mode == "tokens" else "samples"
    cfg.keymask = KeymaskConfig(mode="competitive", margin=6, blocks=[0, 1])
    tr = Trainer.__new__(Trainer)
    tr.cfg = cfg
    tr.keymask_matcher = matcher
    tr.flow_rng = FlowRNG(42, 0, 1, "cpu")
    tr.phase = tr.self_flow_ema = tr.rti_interface = tr.hf_patch = None
    tr.adversarial = tr.perceptual = tr.paired_texture = tr.slider = None
    tr.accelerator = SimpleNamespace(device=torch.device("cpu"))
    tr.dtype = torch.float32
    tr._preserve_term = lambda: 0.0
    tr.global_step, tr.total_steps = 20, 100
    model = MOSSImage(
        MOSSParams(
            dim=32,
            ffn_dim=48,
            num_heads=2,
            num_layers=2,
            text_dim=16,
            latent_channels=8,
        )
    )
    model.eval()
    tr.transformer = model
    context = torch.randn(2, 16, 16), torch.ones(2, 16, dtype=torch.bool)
    tr._encode = lambda captions: context
    calls = []

    def note(module, args, kwargs, output):
        calls.append(output)

    model.register_forward_hook(note, with_kwargs=True)

    def prepare(x, *args, **kwargs):
        return x * 0.5, x.new_full((x.shape[0],), 0.6), -x, None, None

    monkeypatch.setattr("trainer.training.train.prepare_training_flow_batch", prepare)
    xs = [
        torch.randn(1, 8, 1, 2, 2),
        torch.randn(1, 8, 1, 3 if mode != "bucket" else 2, 2),
    ]
    mask = torch.arange(xs[1].shape[-2] * 2).float() % 2
    batch = {
        "captions": ["", "red hair"],
        "paths": ["a", "b"],
        "latents": xs if mode != "bucket" else torch.cat(xs),
        "keymasks": [{"hat": torch.ones(4)}, {"red hair": mask}],
    }
    active = tr._step(batch)[0]
    assert len(calls[0]) == 2
    assert tr._keymask_stats[1:3] == (1, 1)
    tr.global_step = 60
    off = tr._step(batch)[0]
    assert len(calls[1]) == 1 and tr._keymask_stats is None
    factor = 0.6 if mode == "tokens" else 0.5
    torch.testing.assert_close(
        active, off + factor * cfg.keymask.scale * calls[0][1][0, 0]
    )
    tr.global_step = 10
    batch["captions"] = ["", ""]
    assert torch.equal(tr._step(batch)[0], off)
    assert len(calls[2]) == 1 and tr._keymask_stats[1:3] == (0, 2)


def test_simple_mode_flags_keymask_as_an_expert_setting():
    from trainer.ui_core.simple_mode import derive_simple_view, simple_defaults

    flat = simple_defaults()
    assert not derive_simple_view(flat)["hasExpertSettings"]
    for mode in ("positive", "competitive"):
        view = derive_simple_view(flat | {"keymask.mode": mode})
        assert view["hasExpertSettings"]
        assert any(
            "keymask.mode" in reason and mode in reason
            for reason in view["expertReasons"]
        )


def test_presets_and_gui(tmp_path, monkeypatch):
    from pathlib import Path

    from PySide6 import QtWidgets

    from trainer.gui import bridge
    from trainer.gui.app import TrainingGUI
    from trainer.gui.preferences import Preferences
    from trainer.training.config import load_config

    root = Path(__file__).resolve().parents[1] / "configs"
    control, positive = [
        load_config(root / f"moss-image-keymask-{name}-experimental.toml")
        for name in ("control", "positive")
    ]
    assert not control.keymask.enabled and positive.keymask.enabled
    control.keymask.mode = "positive"
    control.train.run_name = positive.train.run_name
    assert asdict(control) == asdict(positive)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(TrainingGUI, "_load_presets", lambda self: None)
    gui = TrainingGUI(preferences=Preferences(tmp_path / "prefs.json"))
    try:
        flat = bridge.defaults() | {
            "train.model_family": "moss_image",
            "dataset.path": "/images",
            "keymask.mode": "positive",
            "keymask.blocks": [4, 13, 22],
        }
        gui._apply(flat)
        assert gui.tab_bar.isTabVisible(gui.experimental_tab)
        assert gui.editors["keymask.blocks"].widget.isEnabled()
        path = tmp_path / "gui.toml"
        bridge.write_toml(path, bridge.prune_defaults(gui.collect()))
        assert load_config(path).keymask.blocks == [4, 13, 22]
    finally:
        gui.deleteLater()
        app.processEvents()
