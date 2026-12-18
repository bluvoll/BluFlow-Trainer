"""`dataset.allow_missing_captions`: caching and training images that have no `.txt` caption.

Off by default, because a missing caption is usually a mistake. On (or implied by a slider, whose
steps never read dataset captions) the cache tool, the GUI's cache step and latents-only datasets
accept uncaptioned images, which then train with an empty caption.
"""
import sys
from types import SimpleNamespace

import pytest
import toml
import torch

from trainer.data.caption import CaptionConfig, read_caption_files
from trainer.data.dataset import IMAGE_EXTENSIONS, DatasetConfig, MageFlowDataset
from trainer.training.config import load_config


def _images(root, *, captioned=("a",), uncaptioned=("b", "c")):
    from PIL import Image
    for stem in (*captioned, *uncaptioned):
        Image.new("RGB", (512, 512), (128, 64, 32)).save(root / f"{stem}.png")
    for stem in captioned:
        (root / f"{stem}.txt").write_text("a tag", encoding="utf-8")


def _latents(root, *, captioned=("a",), uncaptioned=("b",)):
    from safetensors.torch import save_file
    for stem in (*captioned, *uncaptioned):
        save_file({"latents": torch.zeros(1)}, str(root / f"{stem}_0512x0512_trainer.safetensors"),
                  metadata={"original_size": "512x512"})
    for stem in captioned:
        (root / f"{stem}.txt").write_text("a tag", encoding="utf-8")


def _config(tmp_path, dataset=None, slider=False):
    data = {
        "train": {"model_family": "mage_flow"},
        "dataset": {"path": str(tmp_path), **(dataset or {})},
        "adapter": {"kind": "lora"},
    }
    if slider:
        data["slider"] = {"enabled": True, "target_class": "person",
                          "positive_prompt": "happy person", "negative_prompt": "sad person"}
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(data), encoding="utf-8")
    return path


def _cache_cli(monkeypatch, *argv):
    from trainer.tools import cache_latents
    monkeypatch.setattr(sys, "argv", ["cache_latents", *argv])
    return cache_latents.main()


def test_config_default_is_off(tmp_path):
    assert load_config(_config(tmp_path)).dataset.allow_missing_captions is False
    assert load_config(_config(tmp_path, {"allow_missing_captions": True})).dataset.allow_missing_captions


@pytest.mark.parametrize("suffix", ["_nl.txt", ".nl.txt"])
@pytest.mark.parametrize("source", ["encode", "images", "latents"])
def test_nl_sidecar_without_tags_is_a_training_caption(tmp_path, source, suffix):
    from safetensors.torch import save_file

    from trainer.data.cache import audit_cache

    if source != "latents":
        _images(tmp_path, captioned=(), uncaptioned=("photo.v2",))
    if source != "encode":
        save_file({"latents": torch.zeros(128, 1, 32, 32)}, str(tmp_path / "photo.v2_0512x0512_trainer.safetensors"),
                  metadata={"original_size": "512x512"})
    (tmp_path / f"photo.v2{suffix}").write_text("A red kite.", encoding="utf-8")
    cfg = DatasetConfig(path=str(tmp_path), resolution=512, source=source, caption=CaptionConfig(caption_mode="nl"))
    ds = MageFlowDataset(cfg)
    assert ds[0]["caption"] == "A red kite."
    assert ds.entries[0].tags == ""
    if source == "latents":
        assert audit_cache(tmp_path, IMAGE_EXTENSIONS).missing_caption == ["photo.v2"]
        assert audit_cache(tmp_path, IMAGE_EXTENSIONS, allow_nl_only=True).trainable == ["photo.v2"]


def test_mixed_caption_file_priority_and_fallback(tmp_path):
    _images(tmp_path, captioned=("a",), uncaptioned=())
    (tmp_path / "a.other.txt").write_text("Unrelated text.", encoding="utf-8")
    cfg = DatasetConfig(path=str(tmp_path), resolution=512, source="encode",
                        caption=CaptionConfig(caption_mode="mixed", mixed_weights={"tags_nl": 100}))
    assert MageFlowDataset(cfg)[0]["caption"] == "a tag"
    (tmp_path / "a.nl.txt").write_text("A red kite.", encoding="utf-8")
    assert MageFlowDataset(cfg)[0]["caption"] == "a tag. A red kite."
    cfg.caption = CaptionConfig(caption_mode="mixed", mixed_weights={"nl_tags": 100})
    assert MageFlowDataset(cfg)[0]["caption"] == "A red kite. a tag"
    (tmp_path / "a_nl.txt").write_text("Original.", encoding="utf-8")
    assert MageFlowDataset(cfg)[0]["caption"] == "Original. a tag"
    assert read_caption_files(tmp_path / "a.png", read_nl=False) == ("a tag", None)


def test_tags_ignore_dotted_prose_and_keep_existing_cache_identity(tmp_path):
    _images(tmp_path, captioned=("a",), uncaptioned=())
    cfg = DatasetConfig(path=str(tmp_path), resolution=512, source="encode")
    (tmp_path / "a.nl.txt").write_bytes(b"\xff")
    assert MageFlowDataset(cfg).entries[0].nl is None
    (tmp_path / "a_nl.txt").write_text("Original.", encoding="utf-8")
    assert MageFlowDataset(cfg).entries[0].nl == "Original."


@pytest.mark.parametrize("mode,weights,accepted", [
    ("nl", None, True),
    ("tags", None, False),
    ("mixed", None, False),
    ("mixed", {"tags_nl": 100}, True),
    ("mixed_json", None, False),
])
def test_cache_and_encode_preflight_agree_on_nl_only(tmp_path, monkeypatch, mode, weights, accepted):
    from trainer.gui import bridge
    from trainer.tools.cache_latents import config_cache_commands
    from trainer.ui_core.preferences import Preferences
    from trainer.ui_core.session import Session

    _images(tmp_path, captioned=(), uncaptioned=("a",))
    (tmp_path / "a.nl.txt").write_text("A red kite.", encoding="utf-8")
    flat = bridge.defaults() | {
        "train.model_family": "moss_image", "dataset.path": str(tmp_path), "dataset.source": "encode",
        "dataset.caption.caption_mode": mode, "dataset.caption.mixed_weights": CaptionConfig(mode, weights).mixed_weights,
    }
    path = tmp_path / "recipe.toml"
    bridge.write_toml(path, flat)
    args = SimpleNamespace(config=str(path), resolution=None, batch_size=1, devices="", overwrite=False,
                           dry_run=True, allow_missing_captions=False)
    (command,) = config_cache_commands(args)
    assert _cache_cli(monkeypatch, *command[4:]) == (0 if accepted else 1)
    session = Session(root=tmp_path, preferences=Preferences(tmp_path / "prefs.json"),
                      config_dir=tmp_path, gpus=[{"index": 0, "name": "test"}])
    try:
        assert ("--allow-nl-only" in session.cache_jobs(flat)[0].launch.argv) is accepted
        if accepted:
            session._check_encode_captions(flat)
            assert MageFlowDataset(load_config(path).dataset)[0]["caption"] == "A red kite."
        else:
            with pytest.raises(ValueError, match="allow_missing_captions"):
                session._check_encode_captions(flat)
            with pytest.raises(RuntimeError, match="allow_missing_captions"):
                MageFlowDataset(load_config(path).dataset)
    finally:
        session.close()


def test_cache_stops_on_uncaptioned_images_unless_allowed(tmp_path, monkeypatch, capsys):
    _images(tmp_path)
    args = ("cache", str(tmp_path), "--resolution", "512", "--dry-run")

    assert _cache_cli(monkeypatch, *args) == 1
    out = capsys.readouterr().out
    assert "2 images have no .txt caption" in out
    assert "Allow missing captions" in out and "--dry-run: nothing written" not in out

    assert _cache_cli(monkeypatch, *args, "--allow-missing-captions") == 0
    out = capsys.readouterr().out
    assert "caching them anyway" in out and "--dry-run: nothing written" in out


def test_cache_treats_a_latents_only_folder_as_done(tmp_path, monkeypatch, capsys):
    # The GUI caches before every Start; a folder whose images were deleted after caching must
    # not stop that chain. No --dry-run: it has to return before any model is loaded.
    _latents(tmp_path)
    assert _cache_cli(monkeypatch, "cache", str(tmp_path), "--resolution", "512") == 0
    assert "only cached latents" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _cache_cli(monkeypatch, "cache", str(empty), "--resolution", "512") == 1


@pytest.mark.parametrize("dataset,slider,flag,expected", [
    ({}, False, False, False),
    ({}, False, True, True),
    ({"allow_missing_captions": True}, False, False, True),
    ({}, True, False, True),
])
def test_cache_config_passes_the_flag(tmp_path, dataset, slider, flag, expected):
    from trainer.tools.cache_latents import config_cache_commands
    args = SimpleNamespace(config=str(_config(tmp_path, dataset, slider)), resolution=None,
                           batch_size=1, devices="", overwrite=False, dry_run=False,
                           allow_missing_captions=flag)
    (command,) = config_cache_commands(args)
    assert ("--allow-missing-captions" in command) is expected
    assert command.count("--allow-missing-captions") <= 1


def test_images_dataset_trains_uncaptioned_with_empty_caption(tmp_path):
    _images(tmp_path, captioned=("a",), uncaptioned=("b",))
    ds = MageFlowDataset(DatasetConfig(path=str(tmp_path), resolution=512, source="images"),
                         require_cache=False)
    assert {e.path.stem: e.tags for e in ds.entries} == {"a": "a tag", "b": ""}


def test_latents_only_dataset_refuses_uncaptioned_unless_allowed(tmp_path):
    _latents(tmp_path)
    with pytest.raises(RuntimeError, match="allow_missing_captions"):
        MageFlowDataset(DatasetConfig(path=str(tmp_path), resolution=512, source="latents"))

    ds = MageFlowDataset(DatasetConfig(path=str(tmp_path), resolution=512, source="latents",
                                       allow_missing_captions=True))
    tags = {e.latent_path.name.split("_")[0]: e.tags for e in ds.entries}
    assert tags == {"a": "a tag", "b": ""}


def test_latents_only_dataset_with_no_captions_at_all(tmp_path):
    _latents(tmp_path, captioned=(), uncaptioned=("a", "b"))
    with pytest.raises(ValueError, match="allow_missing_captions"):
        MageFlowDataset(DatasetConfig(path=str(tmp_path), resolution=512, source="latents"))
    ds = MageFlowDataset(DatasetConfig(path=str(tmp_path), resolution=512, source="latents",
                                       allow_missing_captions=True))
    assert [e.tags for e in ds.entries] == ["", ""]


@pytest.mark.parametrize("slider,expected", [(False, False), (True, True)])
def test_trainer_dataset_allows_missing_captions_in_slider_mode(tmp_path, monkeypatch, slider, expected):
    from trainer.training import train

    class Built(Exception):
        pass

    seen = []

    def fake_dataset(config, **kwargs):
        seen.append(config)
        raise Built

    monkeypatch.setattr(train, "MageFlowDataset", fake_dataset)
    cfg = load_config(_config(tmp_path, slider=slider))
    with pytest.raises(Built):
        train.Trainer._build_data(SimpleNamespace(cfg=cfg))
    assert seen[0].allow_missing_captions is expected
    if slider:
        assert seen[0].caption.caption_mode == "tags"
    assert cfg.dataset.allow_missing_captions is False   # the loaded config itself is untouched


def test_trainer_dataset_slider_ignores_moss_json_caption_mode(tmp_path, monkeypatch):
    # Reusing a MOSS JSON-caption config for a slider must not run attach_moss_captions.
    from trainer.training import train
    _latents(tmp_path, captioned=(), uncaptioned=("a",))
    data = {
        "train": {"model_family": "moss_image"},
        "dataset": {
            "path": str(tmp_path),
            "source": "latents",
            "resolution": 512,
            "caption": {"caption_mode": "moss_short"},
        },
        "adapter": {"kind": "lora"},
        "slider": {"enabled": True, "target_class": "person",
                   "positive_prompt": "happy person", "negative_prompt": "sad person"},
    }
    path = tmp_path / "moss_slider.toml"
    path.write_text(toml.dumps(data), encoding="utf-8")
    cfg = load_config(path)
    t = SimpleNamespace(cfg=cfg)
    # Minimal stubs beyond MageFlowDataset creation are not needed if we stop after dataset build.
    monkeypatch.setattr("trainer.data.cache_provenance.validate_dataset_caches", lambda *a, **k: None)
    monkeypatch.setattr("trainer.data.moss_captions.attach_moss_captions",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not attach MOSS captions")))
    try:
        train.Trainer._build_data(t)
    except AttributeError:
        pass  # fails later at self.accelerator when constructing sampler, after MageFlowDataset succeeded
    assert [e.tags for e in t.dataset.entries] == [""]


def test_gui_cache_launch_schema_and_electron_session(tmp_path, monkeypatch):
    from trainer.gui.process import cache_launch
    from trainer.ui_core.rules import captions_optional
    from trainer.ui_core.session import Session
    kwargs = dict(min_bucket_reso=256, max_bucket_reso=4096, bucket_reso_steps=64,
                  upscale=False, multires_training=False)
    assert "--allow-missing-captions" not in cache_launch("/d", "/m", [512], **kwargs).argv
    assert "--allow-missing-captions" in cache_launch("/d", "/m", [512], allow_missing_captions=True,
                                                      **kwargs).argv

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from trainer.gui import bridge
    from trainer.gui.app import _captions_optional
    from trainer.gui.schema import SPEC, layout_keys

    key = "dataset.allow_missing_captions"
    assert key in SPEC and key in layout_keys() and bridge.defaults()[key] is False
    for fn in (_captions_optional, captions_optional):
        assert not fn({key: False, "slider.enabled": False})
        assert fn({key: True, "slider.enabled": False})
        assert fn({key: False, "slider.enabled": True})

    sess = Session(config_dir=tmp_path)
    jobs = sess.cache_jobs(bridge.defaults() | {"dataset.path": str(tmp_path), "slider.enabled": True})
    assert "--allow-missing-captions" in jobs[0].launch.argv

    flat = bridge.defaults() | {"dataset.path": str(tmp_path), key: True}
    path = tmp_path / "gui.toml"
    bridge.write_toml(path, flat)
    assert bridge.flatten(bridge.read_toml(path))[key] is True
    assert load_config(path).dataset.allow_missing_captions is True
