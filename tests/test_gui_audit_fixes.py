"""Regression tests for GUI & TOML QoL fixes (Workstreams A–D)."""
from __future__ import annotations

import os
import tempfile
import threading
import unittest
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import pytest
except ImportError:  # pragma: no cover - allow running unittest directly without pytest
    pytest = None
from PySide6 import QtWidgets

from trainer.gui import bridge
from trainer.training.config import load_config
from trainer.ui_core.config import descriptors, evaluate, normalize
from trainer.ui_core.preferences import Preferences
from trainer.ui_core.process import cache_launch, train_launch
from trainer.ui_core.rules import _RULES
from trainer.ui_core.session import Session


def test_flow_shift_cleared_serializes_identity_one(tmp_path):
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "train.model_family": "moss_image",
        "flow.timestep_sample_method": "logit_normal",
        "flow.cabal_shift": False,
        "flow.flux_shift": False,
        "flow.shift": None,
    }
    p = tmp_path / "no_shift.toml"
    bridge.write_toml(p, flat)
    cfg = load_config(p)
    assert cfg.flow.shift == 1.0
    ev = evaluate(flat)
    assert ev["distribution"]["shift"] == 1.0


def test_save_every_epochs_cleared_roundtrips_zero_to_none(tmp_path):
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "train.model_family": "moss_image",
        "train.save_every_epochs": None,
    }
    p = tmp_path / "only_final.toml"
    bridge.write_toml(p, flat)
    cfg = load_config(p)
    assert cfg.train.save_every_epochs == 0
    reloaded = bridge.flatten(bridge.read_toml(p))
    assert reloaded["train.save_every_epochs"] is None


def test_flux_shift_toml_clears_default_shift_for_previews(tmp_path):
    raw = {
        "dataset": {"path": "/images"},
        "train": {"model_family": "moss_image"},
        "flow": {"flux_shift": True},
    }
    merged = normalize(bridge.defaults() | bridge.flatten(raw))
    assert merged["flow.flux_shift"] is True
    assert merged["flow.shift"] is None
    ev = evaluate(merged)
    assert ev["timestepError"] == ""
    assert ev["distribution"] is not None


def test_disabled_resolution_schedule_pruned_and_rebuilt(tmp_path):
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "train.model_family": "moss_image",
        "dataset.resolutions": [512, 1024, 1280],
        "resolution_schedule.enabled": False,
        "resolution_schedule.unit": "stage_epochs",
        "resolution_schedule.stages": [{"resolution": 512, "epochs": 2, "lr_mul": 1.0}],
    }
    notes = bridge.advisories(flat)
    assert any("resolution_schedule.stages" in msg for _, msg in notes)
    pruned = bridge.prune_defaults(flat)
    assert "resolution_schedule.stages" not in pruned
    assert "resolution_schedule.unit" not in pruned

    # Re-enabling with mismatched stage resolutions rebuilds stages for dataset.resolutions.
    enabled = normalize(flat | {"resolution_schedule.enabled": True}, flat)
    assert [s["resolution"] for s in enabled["resolution_schedule.stages"]] == [512, 1024, 1280]


def test_disabled_dependent_controls_reset_and_min_source_area_enabled():
    base = bridge.defaults() | {
        "dataset.path": "/images",
        "train.model_family": "moss_image",
        "adapter.kind": "lora",
        "train.resume_from": "/ckpt",
        "train.resume_mode": "weights",
        "train.cache_text_embeddings": True,
        "train.caption_variations": 3,
        "component_lr.adaln": 1e-4,
    }
    # Single-tier mode still allows dataset.min_source_area.
    assert _RULES["dataset.min_source_area"](base | {"dataset.resolutions": []}) is True

    prev = dict(base)
    updated = normalize(
        base | {"train.resume_from": None, "train.cache_text_embeddings": False},
        prev,
    )
    assert updated["train.resume_mode"] == "exact"
    assert updated["train.caption_variations"] == 0
    assert updated["component_lr.adaln"] is None
    pruned = bridge.prune_defaults(updated)
    assert "component_lr.adaln" not in pruned


def test_flatten_handles_curriculum_asdict_and_protected_tags_file(tmp_path):
    p = tmp_path / "cfg.toml"
    tags_file = tmp_path / "protected.txt"
    tags_file.write_text("1girl\n", encoding="utf-8")
    p.write_text(
        f"""
[train]
model_family = "moss_image"
[dataset]
path = "/images"
source = "encode"
[dataset.caption]
protected_tags_file = "{tags_file}"
[[curriculum]]
at = 0.0
t_range = [0.0, 1.0]
mode = "texture"
""",
        encoding="utf-8",
    )
    raw = bridge.read_toml(p)
    flat_raw = bridge.flatten(raw)
    assert flat_raw["dataset.caption.protected_tags_file"] == str(tags_file)
    assert isinstance(flat_raw["curriculum"], list) and len(flat_raw["curriculum"]) == 1

    cfg = load_config(p)
    flat_dc = bridge.flatten(asdict(cfg))
    assert isinstance(flat_dc["curriculum"], list) and len(flat_dc["curriculum"]) == 1
    assert flat_dc["curriculum"][0]["mode"] == "texture"

    # protected_tags = [] matches empty set default and is pruned cleanly.
    out = bridge.prune_defaults(bridge.defaults() | {"dataset.path": "/images", "dataset.caption.protected_tags": []})
    assert "dataset.caption.protected_tags" not in out


def test_float_editor_specs_steps_and_decimals():
    fields = descriptors()["fields"]
    assert fields["perceptual.weight"]["kwargs"] == {"step": 0.01, "decimals": 6}
    assert fields["perceptual.max_t"]["kwargs"] == {"step": 0.01, "decimals": 3}
    assert fields["self_flow.decay"]["kwargs"] == {"step": 0.001, "decimals": 6}
    assert fields["self_flow.weight"]["kwargs"] == {"step": 0.01, "decimals": 4}
    assert fields["rti.start_keep"]["kwargs"] == {"step": 0.01, "decimals": 4}
    assert fields["rti.target_keep"]["kwargs"] == {"step": 0.01, "decimals": 4}
    assert fields["dataset.resolution"]["args"] == [128, 8192, 64]


def test_train_launch_and_cache_jobs_ddp_and_source_skip(tmp_path, monkeypatch):
    launch1 = train_launch("cfg.toml", num_processes=1)
    assert "--num_machines" in launch1.argv and "--mixed_precision" in launch1.argv
    assert "--gpu_ids" in launch1.argv and "--multi_gpu" not in launch1.argv

    launch2 = train_launch("cfg.toml", num_processes=2)
    assert "--multi_gpu" in launch2.argv and "--num_processes" in launch2.argv

    c_launch = cache_launch("/images", "moss-image", [512, 1024],
                            min_bucket_reso=256, max_bucket_reso=4096,
                            bucket_reso_steps=64, upscale=False, multires_training=True,
                            gpus="", devices="0,1")
    assert "--devices" in c_launch.argv and "0,1" in c_launch.argv
    assert "CUDA_VISIBLE_DEVICES" not in c_launch.env

    s = Session(
        root=tmp_path,
        config_dir=tmp_path / "configs",
        preferences=Preferences(tmp_path / "prefs.json"),
        gpus=[dict(index=0, name="GPU 0"), dict(index=1, name="GPU 1")],
    )
    try:
        s.flat = normalize(
            bridge.defaults()
            | {
                "dataset.path": str(tmp_path / "images"),
                "dataset.source": "latents",
                "train.model_family": "moss_image",
                "train.output_dir": str(tmp_path / "out"),
                "adapter.kind": "lora",
            }
        )
        assert "--devices" in s.cache_jobs(s.flat)[0].launch.argv
        captured = []
        monkeypatch.setattr(s, "_launch_thread", lambda op: op())
        monkeypatch.setattr(s, "_sequence", lambda jobs, *a: captured.extend(jobs))
        # dataset.source = "latents" still runs cache_latents before training ("just in case";
        # warm caches are a fast no-op and uncached folders, including sliders, cache automatically).
        s.start("train")
        assert any("trainer.tools.cache_latents" in j.launch.argv for j in captured)
        assert any("trainer.training.train" in j.launch.argv for j in captured)

        # Slider training with default dataset.source = "latents" auto-caches with --allow-missing-captions.
        s.flat = normalize(
            bridge.defaults()
            | {
                "dataset.path": str(tmp_path / "images"),
                "dataset.source": "latents",
                "train.model_family": "moss_image",
                "train.output_dir": str(tmp_path / "out"),
                "adapter.kind": "lora",
                "slider.enabled": True,
                "slider.target_class": "person",
                "slider.positive_prompt": "happy person",
                "slider.negative_prompt": "sad person",
            }
        )
        captured.clear()
        s.start("train")
        cache_steps = [j for j in captured if "trainer.tools.cache_latents" in j.launch.argv]
        assert len(cache_steps) == 1
        assert "--allow-missing-captions" in cache_steps[0].launch.argv
        assert any("trainer.training.train" in j.launch.argv for j in captured)

        # dataset.source = "encode" trains from raw pixels without pre-caching.
        s.flat = normalize(
            bridge.defaults()
            | {
                "dataset.path": str(tmp_path / "images"),
                "dataset.source": "encode",
                "train.model_family": "moss_image",
                "train.output_dir": str(tmp_path / "out"),
                "adapter.kind": "lora",
            }
        )
        captured.clear()
        s.start("train")
        assert not any("trainer.tools.cache_latents" in j.launch.argv for j in captured)
        assert any("trainer.training.train" in j.launch.argv for j in captured)

        captured.clear()
        s.start("cache")
        assert any("trainer.tools.cache_latents" in j.launch.argv for j in captured)
    finally:
        s.close()


def test_session_preserves_single_path_across_subset_toggle(tmp_path):
    s = Session(
        root=tmp_path,
        config_dir=tmp_path / "configs",
        preferences=Preferences(tmp_path / "prefs.json"),
        gpus=[dict(index=0, name="GPU 0")],
    )
    try:
        s.edit({"dataset.path": "/my/dataset"})
        res1 = s.edit({"dataset.subsets": [{"path": "/sub/a", "num_repeats": 1, "texture": False}]})
        assert res1["flat"]["dataset.path"] is None
        res2 = s.edit({"dataset.subsets": []})
        assert res2["flat"]["dataset.path"] == "/my/dataset"
    finally:
        s.close()


def test_qt_editors_typos_curriculum_insert_and_gpu_refresh(monkeypatch, tmp_path):
    from trainer.gui.app import TrainingGUI, detect_gpus
    from trainer.gui.fields import (
        BucketMapEditor,
        CanvasListEditor,
        CurriculumEditor,
        NumListEditor,
        OptIntEditor,
        PathEditor,
        ResolutionStagesEditor,
        SciEditor,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    pe = PathEditor()
    pe.widget.findChild(QtWidgets.QLineEdit).setText("   ")
    assert pe.get() is None
    pe.widget.deleteLater()

    pe_req = PathEditor("folder", optional=False)
    pe_req.widget.findChild(QtWidgets.QLineEdit).setText("   ")
    assert pe_req.get() == ""
    pe_req.widget.deleteLater()

    oie = OptIntEditor()
    oie.widget.setText("bad")
    assert oie.get() == "bad"
    oie.widget.deleteLater()

    se = SciEditor()
    se.widget.setText("1e-x")
    assert se.get() == "1e-x"
    se.widget.deleteLater()

    nle = NumListEditor()
    nle.widget.setText("512, oops")
    assert nle.get() == "512, oops"
    nle.widget.deleteLater()

    bme = BucketMapEditor()
    bme.widget.setText("512=oops")
    assert bme.get() == "512=oops"
    bme.widget.setText("")
    assert bme.get() == ""
    bme.widget.deleteLater()

    cle = CanvasListEditor()
    cle.widget.setPlainText("1024x1024, bad")
    assert cle.get() == "1024x1024, bad"
    cle.widget.deleteLater()

    ce = CurriculumEditor()
    ce._add_row()
    ce._add_row()
    assert ce.enable.isChecked()
    assert len(ce.get()) == 2
    ce.widget.deleteLater()

    rse = ResolutionStagesEditor()
    rse.set_unit("stage_epochs")
    assert rse.explicit_epochs is True
    assert rse.table.horizontalHeaderItem(1).text() == "Epochs"
    rse.widget.deleteLater()

    monkeypatch.setattr(TrainingGUI, "_load_presets", lambda self: None)
    monkeypatch.setattr("trainer.gui.app.detect_gpus", lambda: [(0, "GPU 0"), (1, "GPU 1")])
    gui = TrainingGUI(preferences=Preferences(tmp_path / "gui.json"))
    try:
        gui._apply(bridge.defaults() | {
            "dataset.path": "/images",
            "train.model_family": "moss_image",
            "curriculum": [{"at": 0.0, "t_range": [0.0, 1.0], "mode": "texture"}],
            "dataset.source": "encode",
        })
        assert not gui.start_btn.isEnabled()
        gui.gpu_boxes[1].setChecked(False)
        assert gui.num_processes() == 1
        assert gui.start_btn.isEnabled()
    finally:
        gui.close()
        gui.deleteLater()
        app.processEvents()


def test_windows_subprocesses_hide_console_window(monkeypatch):
    import subprocess
    from trainer.gui import startup
    from trainer.ui_core import process as ui_process
    from trainer.ui_core.process import Launch, ProcessWorker

    seen_flags = []

    def fake_run(*args, **kwargs):
        seen_flags.append(kwargs.get("creationflags"))

        class _Res:
            stdout = "ok"
            returncode = 0

        return _Res()

    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert startup.git("/tmp", "status") == "ok"
    assert seen_flags[-1] == 0x08000000

    class _FakeStartupInfo:
        def __init__(self):
            self.dwFlags = 0
            self.wShowWindow = 0

    popen_kwargs = {}

    class _FakeProc:
        stdout = iter(())

        def wait(self):
            return 0

    def fake_popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return _FakeProc()

    monkeypatch.setattr(ui_process, "IS_WINDOWS", True)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200, raising=False)
    monkeypatch.setattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001, raising=False)
    monkeypatch.setattr(subprocess, "SW_HIDE", 0, raising=False)
    monkeypatch.setattr(subprocess, "STARTUPINFO", _FakeStartupInfo, raising=False)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    worker = ProcessWorker(Launch(["python", "-c", "pass"], "test"), "/tmp")
    worker.run()
    assert popen_kwargs["creationflags"] == (0x00000200 | 0x08000000)
    assert popen_kwargs["startupinfo"].dwFlags & 0x00000001
    assert popen_kwargs["startupinfo"].wShowWindow == 0


class _StubWorker:
    launches = []
    on_run = None
    exit_code = 0

    def __init__(self, launch, cwd, env):
        from trainer.ui_core.process import CallbackSignal

        self.launch, self.env = launch, env
        self.stop_requested = False
        for name in (
            "logSignal",
            "progressSignal",
            "errorSignal",
            "metricsSignal",
            "finishedSignal",
        ):
            setattr(self, name, CallbackSignal())

    def run(self):
        type(self).launches.append(self.launch)
        if type(self).on_run:
            type(self).on_run(self)
        self.finishedSignal.emit(-1 if self.stop_requested else type(self).exit_code)

    def stop(self):
        self.stop_requested = True


class TestMossAuditGuiFixes(unittest.TestCase):
    """Regression tests for MOSS-Image 5.08B audit fixes (P1, B22, B27, B28, B43)."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _make_gui(self, tmp_path: Path):
        from trainer.gui.app import TrainingGUI

        orig_load = TrainingGUI._load_presets
        TrainingGUI._load_presets = lambda self, **kw: None
        try:
            gui = TrainingGUI(preferences=Preferences(tmp_path / "gui.json"), config_dir=str(tmp_path))
        finally:
            TrainingGUI._load_presets = orig_load
        return gui

    def _close_gui(self, gui):
        gui.close()
        gui.deleteLater()
        self.app.processEvents()

    def _make_session(self, tmp_path: Path):
        s = Session(
            root=tmp_path,
            config_dir=tmp_path / "configs",
            preferences=Preferences(tmp_path / "prefs.json"),
            gpus=[dict(index=0, name="Test GPU")],
        )
        s.flat = normalize(
            bridge.defaults("adamw8bit")
            | {
                "dataset.path": str(tmp_path / "images"),
                "train.model_family": "moss_image",
                "train.run_name": "audit-run",
                "train.output_dir": str(tmp_path / "output"),
                "adapter.kind": "lora",
                "optimizer.kind": "adamw8bit",
            }
        )
        return s

    # ------------------------------------------------------------------ P1

    def test_p1_stochastic_rounding_auto_reset_normalize_and_session(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1) Direct normalize transitions
            base = normalize(
                bridge.defaults("adamw8bit")
                | {
                    "dataset.path": "/images",
                    "train.model_family": "moss_image",
                    "adapter.kind": "none",
                    "optimizer.kind": "adamw8bit",
                    "quant.preset": "balanced",
                }
            )
            self.assertEqual(base["quant.mode"], "frozen")
            self.assertFalse(base["quant.use_stochastic_rounding"])

            # Switching preset -> custom keeps frozen mode and SR=False
            custom_frozen = normalize(base | {"quant.preset": "custom"}, base)
            self.assertEqual(custom_frozen["quant.mode"], "frozen")
            self.assertFalse(custom_frozen["quant.use_stochastic_rounding"])

            # Switching mode -> training auto-enables SR
            training_auto = normalize(custom_frozen | {"quant.mode": "training"}, custom_frozen)
            self.assertTrue(training_auto["quant.use_stochastic_rounding"])

            # Direct combined transition from frozen preset -> custom + training auto-enables SR
            direct = normalize(base | {"quant.preset": "custom", "quant.mode": "training"}, base)
            self.assertTrue(direct["quant.use_stochastic_rounding"])

            # Transition from mode="none" with SR=False -> mode="training" auto-enables SR
            none_off = custom_frozen | {"quant.mode": "none", "quant.use_stochastic_rounding": False}
            from_none = normalize(none_off | {"quant.mode": "training"}, none_off)
            self.assertTrue(from_none["quant.use_stochastic_rounding"])

            # Explicit toggle off while ALREADY in training preserves False and emits warning
            explicit_off = normalize(
                training_auto | {"quant.use_stochastic_rounding": False},
                training_auto,
            )
            self.assertFalse(explicit_off["quant.use_stochastic_rounding"])
            unrelated = normalize(explicit_off | {"optimizer.lr": 2e-5}, explicit_off)
            self.assertFalse(unrelated["quant.use_stochastic_rounding"])
            notes = bridge.advisories(explicit_off)
            self.assertTrue(
                any(lvl == "warn" and "use_stochastic_rounding" in msg for lvl, msg in notes),
                f"Expected strong SR warning, got: {notes}",
            )
            # No SR warning when SR is enabled or when mode is frozen
            self.assertFalse(
                any("use_stochastic_rounding" in msg for _, msg in bridge.advisories(training_auto))
            )
            self.assertFalse(
                any("use_stochastic_rounding" in msg for _, msg in bridge.advisories(custom_frozen))
            )

            # Loading a TOML (previous=None) with explicit SR=False preserves False + warns
            loaded = normalize(
                bridge.defaults("adamw8bit")
                | {
                    "dataset.path": "/images",
                    "train.model_family": "moss_image",
                    "adapter.kind": "none",
                    "optimizer.kind": "adamw8bit",
                    "quant.preset": "custom",
                    "quant.mode": "training",
                    "quant.use_stochastic_rounding": False,
                }
            )
            self.assertFalse(loaded["quant.use_stochastic_rounding"])
            self.assertTrue(
                any(lvl == "warn" and "use_stochastic_rounding" in msg for lvl, msg in evaluate(loaded)["advisories"])
            )

            # 2) Electron Session end-to-end
            s = self._make_session(tmp)
            try:
                s.edit({"adapter.kind": "lora", "adapter.dtype": "bfloat16", "quant.preset": "fast"})
                self.assertFalse(s.flat["quant.use_stochastic_rounding"])
                s.edit({"quant.preset": "custom", "adapter.kind": "none"})
                self.assertFalse(s.flat["quant.use_stochastic_rounding"])
                st = s.edit({"quant.mode": "training"})
                self.assertTrue(st["flat"]["quant.use_stochastic_rounding"])
                self.assertFalse(
                    any("use_stochastic_rounding" in m for _, m in st["validation"]["advisories"])
                )
                st_off = s.edit({"quant.use_stochastic_rounding": False})
                self.assertFalse(st_off["flat"]["quant.use_stochastic_rounding"])
                self.assertTrue(
                    any(
                        lvl == "warn" and "use_stochastic_rounding" in m
                        for lvl, m in st_off["validation"]["advisories"]
                    )
                )
            finally:
                s.close()

    def test_p1_stochastic_rounding_auto_reset_qt_gui(self):
        with tempfile.TemporaryDirectory() as td:
            gui = self._make_gui(Path(td))
            try:
                gui._apply(
                    bridge.defaults("adamw8bit")
                    | {
                        "dataset.path": "/images",
                        "train.model_family": "moss_image",
                        "adapter.kind": "lora",
                        "adapter.dtype": "bfloat16",
                        "optimizer.kind": "adamw8bit",
                        "quant.preset": "balanced",
                    }
                )
                self.assertFalse(gui.collect()["quant.use_stochastic_rounding"])
                gui.editors["quant.preset"].set("custom")
                gui._on_edit()
                self.assertFalse(gui.collect()["quant.use_stochastic_rounding"])
                gui.editors["adapter.kind"].set("none")
                gui._on_edit()
                gui.editors["quant.mode"].set("training")
                gui._on_edit()
                self.assertTrue(gui.collect()["quant.use_stochastic_rounding"])
                # Explicit uncheck in training mode is preserved and warns
                gui.editors["quant.use_stochastic_rounding"].set(False)
                gui._on_edit()
                self.assertFalse(gui.collect()["quant.use_stochastic_rounding"])
                self.assertTrue(
                    any(
                        lvl == "warn" and "use_stochastic_rounding" in msg
                        for lvl, msg in bridge.advisories(gui.collect())
                    )
                )
            finally:
                self._close_gui(gui)

    # ------------------------------------------------------------------ B27

    def test_b27_preserve_moss_qkv_and_checkpoint_under_auto_family(self):
        flat = bridge.defaults() | {
            "dataset.path": "/images",
            "train.model_family": "auto",
            "train.compile": "default",
            "train.gradient_checkpointing": True,
            "train.moss_qkv_format": "separated",
            "train.moss_checkpoint_inside_compile": True,
        }
        norm = normalize(flat)
        self.assertEqual(norm["train.moss_qkv_format"], "separated")
        self.assertTrue(norm["train.moss_checkpoint_inside_compile"])

        # Partial flat (as returned by bridge.flatten when model_family is omitted -> "auto")
        raw = {
            "dataset": {"path": "/images"},
            "train": {
                "compile": "default",
                "moss_qkv_format": "separated",
                "moss_checkpoint_inside_compile": True,
            },
        }
        dumped = bridge.dump_toml(bridge.flatten(raw))
        self.assertIn('moss_qkv_format = "separated"', dumped)
        self.assertIn("moss_checkpoint_inside_compile = true", dumped)

        # Explicitly switching to a non-MOSS family resets both
        for non_moss in ("mage_flow", "flux3"):
            reset = normalize(norm | {"train.model_family": non_moss}, norm)
            self.assertEqual(reset["train.moss_qkv_format"], "auto")
            self.assertFalse(reset["train.moss_checkpoint_inside_compile"])

    def test_b27_unknown_toml_sections_and_block_lr_typos_surface_errors(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1) Unknown top-level section [block_lrs]
            bad_sec = tmp / "bad_section.toml"
            bad_sec.write_text(
                """
[train]
model_family = "moss_image"
[dataset]
path = "/images"
[block_lrs]
enabled = true
""",
                encoding="utf-8",
            )
            flat_sec = bridge.defaults() | bridge.flatten(bridge.read_toml(bad_sec))
            ok, err = bridge.validate(flat_sec)
            self.assertFalse(ok)
            self.assertIn("block_lrs", err)

            # Electron Session.open surfaces the error
            s = self._make_session(tmp)
            try:
                st = s.open(bad_sec)
                self.assertFalse(st["validation"]["valid"])
                self.assertIn("block_lrs", st["validation"]["error"])
            finally:
                s.close()

            # Qt TrainingGUI preserves [block_lrs] across _apply -> collect -> validate
            gui = self._make_gui(tmp)
            try:
                gui._apply(flat_sec)
                ok_qt, err_qt = bridge.validate(gui.collect())
                self.assertFalse(ok_qt)
                self.assertIn("block_lrs", err_qt)
                self.assertFalse(gui.start_btn.isEnabled())
            finally:
                self._close_gui(gui)

            # 2) Unknown key in block_lr.ranges (scale_by_dept)
            bad_range = tmp / "bad_range.toml"
            bad_range.write_text(
                """
[train]
model_family = "moss_image"
[dataset]
path = "/images"
[block_lr]
enabled = true
[[block_lr.ranges]]
start = 0
end = 24
lr_mul = 0.5
scale_by_dept = true
""",
                encoding="utf-8",
            )
            flat_range = bridge.defaults() | bridge.flatten(bridge.read_toml(bad_range))
            ok_r, err_r = bridge.validate(flat_range)
            self.assertFalse(ok_r)
            self.assertIn("scale_by_depth", err_r)

            gui2 = self._make_gui(tmp)
            try:
                gui2._apply(flat_range)
                collected_ranges = gui2.collect()["block_lr.ranges"]
                self.assertEqual(collected_ranges[0].get("scale_by_dept"), True)
                ok_qt2, err_qt2 = bridge.validate(gui2.collect())
                self.assertFalse(ok_qt2)
                self.assertIn("scale_by_depth", err_qt2)
                self.assertFalse(gui2.start_btn.isEnabled())
            finally:
                self._close_gui(gui2)

            # 3) Unknown key inside a known section
            bad_key = tmp / "bad_key.toml"
            bad_key.write_text(
                """
[train]
model_family = "moss_image"
[dataset]
path = "/images"
[block_lr]
enabled = true
min_lr_mult = 0.2
""",
                encoding="utf-8",
            )
            flat_key = bridge.defaults() | bridge.flatten(bridge.read_toml(bad_key))
            gui3 = self._make_gui(tmp)
            try:
                gui3._apply(flat_key)
                ok_qt3, err_qt3 = bridge.validate(gui3.collect())
                self.assertFalse(ok_qt3)
                self.assertIn("min_lr_mult", err_qt3)
            finally:
                self._close_gui(gui3)

    def test_b27_batch_size_no_truncation_in_fields_and_bridge(self):
        from trainer.gui.fields import BucketMapEditor

        bme = BucketMapEditor()
        try:
            bme.widget.setText("2.5")
            self.assertEqual(bme.get(), "2.5")
            bme.widget.setText("512=2.5")
            self.assertEqual(bme.get(), "512=2.5")
            bme.widget.setText("512.5=2")
            self.assertEqual(bme.get(), "512.5=2")
            bme.widget.setText("512=4, 1024=2")
            self.assertEqual(bme.get(), {512: 4, 1024: 2})
            bme.widget.setText("4")
            self.assertEqual(bme.get(), 4)
            bme.set(0)
            self.assertEqual(bme.get(), 0)
            bme.set(-1)
            self.assertEqual(bme.get(), -1)
            bme.set(2.5)
            self.assertEqual(bme.get(), "2.5")
            bme.set({512: 2.5})
            self.assertEqual(bme.get(), "512=2.5")
            bme.set(True)
            self.assertEqual(bme.get(), "True")
        finally:
            bme.widget.deleteLater()
            self.app.processEvents()

        # bridge.flatten must not truncate float/bool batch sizes inside a map
        flat_float = bridge.flatten({"train": {"batch_size": {"512": 2.5, "1024": 4}}})
        self.assertEqual(flat_float["train.batch_size"], {512: 2.5, 1024: 4})
        flat_bool = bridge.flatten({"train": {"batch_size": {"512": True}}})
        self.assertIs(flat_bool["train.batch_size"][512], True)

    def test_b27_loraplus_bounds_and_negative_block_lr_min_not_clamped(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gui = self._make_gui(tmp)
            try:
                # Valid LoRA+ values previously clamped by [0.1, 64.0]
                for ratio in (0.05, 128.0, 1e-8):
                    gui._apply(
                        bridge.defaults()
                        | {
                            "dataset.path": "/images",
                            "train.model_family": "moss_image",
                            "adapter.kind": "lora",
                            "adapter.loraplus_lr_ratio": ratio,
                        }
                    )
                    self.assertEqual(gui.collect()["adapter.loraplus_lr_ratio"], ratio)
                    ok, err = bridge.validate(gui.collect())
                    self.assertTrue(ok, f"ratio={ratio} should validate, got: {err}")

                # Invalid LoRA+ value (0.0 / negative) preserved for validation
                gui._apply(
                    bridge.defaults()
                    | {
                        "dataset.path": "/images",
                        "train.model_family": "moss_image",
                        "adapter.kind": "lora",
                        "adapter.loraplus_lr_ratio": 0.0,
                    }
                )
                self.assertEqual(gui.collect()["adapter.loraplus_lr_ratio"], 0.0)
                self.assertFalse(bridge.validate(gui.collect())[0])

                # Negative block_lr.min_lr_mul must NOT clamp to 0 on load
                gui._apply(
                    bridge.defaults()
                    | {
                        "dataset.path": "/images",
                        "train.model_family": "moss_image",
                        "block_lr.enabled": True,
                        "block_lr.min_lr_mul": -0.25,
                    }
                )
                self.assertEqual(gui.collect()["block_lr.min_lr_mul"], -0.25)
                ok_neg, err_neg = bridge.validate(gui.collect())
                self.assertFalse(ok_neg)
                self.assertIn("min_lr_mul", err_neg)

                # Once user interactively edits the spinbox away and back to 0.0, it does not resurrect -0.25
                ed = gui.editors["block_lr.min_lr_mul"]
                ed.widget.setValue(0.2)
                self.assertEqual(ed.get(), 0.2)
                ed.widget.setValue(0.0)
                self.assertEqual(ed.get(), 0.0)
            finally:
                self._close_gui(gui)

    def test_b27_session_single_run_immutable_snapshot_and_tamper_guard(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            s = self._make_session(tmp)
            try:
                s.preferences.set("autosave", True)
                _StubWorker.launches = []
                _StubWorker.exit_code = 0
                s.worker_factory = _StubWorker

                saved_file = s.config_dir / "audit-run.toml"

                def mutate_active_during_cache(worker):
                    if "trainer.tools.cache_latents" in worker.launch.argv:
                        # Edit and overwrite the active config on disk while caching runs!
                        s.edit({"optimizer.lr": 9.9e-3})
                        s.save(overwrite=True)

                _StubWorker.on_run = mutate_active_during_cache
                s.start("train")
                s.thread.join(timeout=10)
                self.assertFalse(s.busy)

                train_launches = [l for l in _StubWorker.launches if "trainer.training.train" in l.argv]
                self.assertEqual(len(train_launches), 1)
                launched_toml = Path(train_launches[0].argv[-1]).resolve()
                self.assertTrue(saved_file.is_file())
                # Launched path must be an immutable snapshot inside storage, NOT the mutable saved file
                self.assertNotEqual(launched_toml, saved_file.resolve())
                self.assertEqual(launched_toml.parent.resolve(), Path(s.storage.name).resolve())
                # Saved file got mutated to 9.9e-3, while the launched snapshot kept original LR
                self.assertAlmostEqual(load_config(saved_file).optimizer.lr, 9.9e-3)
                self.assertNotAlmostEqual(load_config(launched_toml).optimizer.lr, 9.9e-3)

                # Tampering with the snapshot between cache and train must block training
                _StubWorker.launches = []
                s.edit({"optimizer.lr": 1e-5})

                def tamper_snapshot(worker):
                    if "trainer.tools.cache_latents" in worker.launch.argv:
                        for snap in Path(s.storage.name).glob("run-*.toml"):
                            snap.write_text("tampered = true\n", encoding="utf-8")

                _StubWorker.on_run = tamper_snapshot
                s.start("train")
                s.thread.join(timeout=10)
                self.assertFalse(any("trainer.training.train" in l.argv for l in _StubWorker.launches))
                self.assertIn("modified", s.console_text())
            finally:
                _StubWorker.on_run = None
                s.close()

    def test_b27_session_encode_mode_caption_preflight(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img_dir = tmp / "images"
            img_dir.mkdir()
            Image.new("RGB", (64, 64), (10, 20, 30)).save(img_dir / "a.png")
            Image.new("RGB", (64, 64), (40, 50, 60)).save(img_dir / "b.png")
            (img_dir / "a.txt").write_text("1girl", encoding="utf-8")

            s = self._make_session(tmp)
            try:
                _StubWorker.launches = []
                _StubWorker.on_run = None
                _StubWorker.exit_code = 0
                s.worker_factory = _StubWorker

                s.edit({"dataset.source": "encode", "dataset.allow_missing_captions": False})
                with self.assertRaisesRegex(ValueError, "allow_missing_captions"):
                    s.start("train")

                # Queued encode run also runs caption preflight
                cfg_path = tmp / "encode_missing.toml"
                bridge.write_toml(cfg_path, s.flat)
                s.add_queue([cfg_path])
                s.start_queue()
                self.assertEqual(s.entries[0].status, "Failed")
                self.assertIn("allow_missing_captions", s.entries[0].error)
                s.queue_edit("remove", [s.entries[0].id])

                # _nl.txt alone satisfies caption_mode="nl", but NOT "mixed" (which draws tags)
                (img_dir / "b_nl.txt").write_text("A portrait.", encoding="utf-8")
                s.edit({"dataset.caption.caption_mode": "mixed"})
                with self.assertRaisesRegex(ValueError, "allow_missing_captions"):
                    s.start("train")

                s.edit({"dataset.caption.caption_mode": "nl"})
                s.start("train")
                s.thread.join(timeout=10)
                self.assertTrue(any("trainer.training.train" in l.argv for l in _StubWorker.launches))
                self.assertFalse(any("trainer.tools.cache_latents" in l.argv for l in _StubWorker.launches))

                # allow_missing_captions=True permits missing .txt even in tags mode
                _StubWorker.launches = []
                s.edit({"dataset.caption.caption_mode": "tags", "dataset.allow_missing_captions": True})
                s.start("train")
                s.thread.join(timeout=10)
                self.assertTrue(any("trainer.training.train" in l.argv for l in _StubWorker.launches))

                # Adding b.txt lets tags mode pass with allow_missing_captions=False
                _StubWorker.launches = []
                (img_dir / "b.txt").write_text("1boy", encoding="utf-8")
                s.edit({"dataset.allow_missing_captions": False})
                s.start("train")
                s.thread.join(timeout=10)
                self.assertTrue(any("trainer.training.train" in l.argv for l in _StubWorker.launches))
            finally:
                s.close()

    # ------------------------------------------------------------------ B22 + B28 + B43

    def test_b22_and_b43_schema_bucket_steps_and_tooltips(self):
        fields = descriptors()["fields"]

        # B22: bucket_reso_steps min/step = 16
        self.assertEqual(fields["dataset.bucket_reso_steps"]["args"], [16, 256, 16])

        # Qt IntEditor preserves loaded invalid value 8 instead of clamping to 16
        from trainer.gui.fields import IntEditor

        ie = IntEditor(16, 256, 16)
        try:
            ie.set(8)
            self.assertEqual(ie.get(), 8)
            ie.widget.setValue(32)
            self.assertEqual(ie.get(), 32)
        finally:
            ie.widget.deleteLater()
            self.app.processEvents()

        # B43: Accurate help text
        max_tok_tip = fields["train.max_text_tokens"]["tooltip"]
        self.assertIn("MOSS-Image", max_tok_tip)
        self.assertIn("chat-templated", max_tok_tip)

        hf_exp_tip = fields["flow.hf_exponent"]["tooltip"]
        self.assertNotIn("has no effect", hf_exp_tip.lower())
        self.assertIn("Laplacian", hf_exp_tip)

        adaln_tip = fields["component_lr.adaln"]["tooltip"]
        self.assertIn("final_norm_video", adaln_tip)
        self.assertIn("base", adaln_tip)

        gs_tip = fields["quant.group_size"]["tooltip"]
        self.assertIn("1024", gs_tip)
        self.assertIn("3072", gs_tip)

    def test_b28_rules_dropout_text_attn_and_pack_mode_incompatibility(self):
        base = bridge.defaults() | {
            "dataset.path": "/images",
            "train.model_family": "moss_image",
        }

        # 1) adapter.dropout enablement
        self.assertTrue(_RULES["adapter.dropout"](base | {"adapter.kind": "lora"}))
        self.assertTrue(_RULES["adapter.dropout"](base | {"adapter.kind": "lokr"}))
        self.assertFalse(_RULES["adapter.dropout"](base | {"adapter.kind": "none"}))
        self.assertTrue(
            _RULES["adapter.dropout"](
                base
                | {
                    "adapter.kind": "lycoris_lora",
                    "adapter.lycoris_algo": "locon",
                    "adapter.lycoris_bypass": True,
                }
            )
        )
        self.assertFalse(
            _RULES["adapter.dropout"](
                base
                | {
                    "adapter.kind": "lycoris_lora",
                    "adapter.lycoris_algo": "locon",
                    "adapter.lycoris_bypass": False,
                }
            )
        )
        self.assertFalse(
            _RULES["adapter.dropout"](
                base
                | {
                    "adapter.kind": "lycoris_lora",
                    "adapter.lycoris_algo": "lokr",
                    "adapter.lycoris_bypass": True,
                }
            )
        )
        self.assertFalse(
            _RULES["adapter.dropout"](
                base
                | {
                    "adapter.kind": "lycoris_lora",
                    "adapter.lycoris_algo": "dora",
                    "adapter.lycoris_bypass": False,
                }
            )
        )

        # 2) component_lr.text_attn aligned with adapter.moss_train_text_refiner
        moss_lora = base | {
            "adapter.kind": "lora",
            "adapter.components": ["image_attn", "text_attn", "mlp"],
        }
        self.assertTrue(_RULES["component_lr.text_attn"](moss_lora | {"adapter.moss_train_text_refiner": True}))
        self.assertFalse(_RULES["component_lr.text_attn"](moss_lora | {"adapter.moss_train_text_refiner": False}))
        # Full FT always trains text refiner regardless of adapter.moss_train_text_refiner
        self.assertTrue(
            _RULES["component_lr.text_attn"](
                moss_lora | {"adapter.kind": "none", "adapter.moss_train_text_refiner": False}
            )
        )
        # Non-MOSS (Mage-Flow) adapters still inject text_attn in joint blocks
        self.assertTrue(
            _RULES["component_lr.text_attn"](
                moss_lora
                | {"train.model_family": "mage_flow", "adapter.moss_train_text_refiner": False}
            )
        )
        # Advisory error when component_lr.text_attn > 0 with refiner disabled on MOSS adapter
        bad_text_lr = moss_lora | {
            "adapter.moss_train_text_refiner": False,
            "component_lr.text_attn": 1e-5,
        }
        self.assertTrue(
            any(
                lvl == "error" and "component_lr.text_attn" in msg
                for lvl, msg in bridge.advisories(bad_text_lr)
            )
        )

        # 3) pack_mode == "tokens" without pack_resolutions surfaces incompatibility instead of vanishing
        bad_tokens = normalize(
            base | {"train.pack_resolutions": False, "train.pack_mode": "tokens"}
        )
        self.assertEqual(bad_tokens["train.pack_mode"], "tokens")
        self.assertIn('pack_mode = "tokens"', bridge.dump_toml(bad_tokens))
        self.assertTrue(_RULES["train.pack_mode"](bad_tokens))
        self.assertTrue(
            any(
                lvl == "error" and "pack_mode" in msg
                for lvl, msg in bridge.advisories(bad_tokens)
            )
        )

        # Staged resolutions + pack_mode == "tokens" is NOT erased on load -> rejected by load_config & advisories
        staged_tokens = normalize(
            base
            | {
                "train.pack_resolutions": True,
                "train.pack_mode": "tokens",
                "train.attention_backend": "torch_varlen",
                "dataset.resolutions": [512, 1024],
                "train.batch_size": {512: 4, 1024: 2},
                "train.max_steps": 20,
                "resolution_schedule.enabled": True,
                "resolution_schedule.unit": "steps",
                "resolution_schedule.stages": [
                    {"resolution": 512, "share": 0.5, "lr_mul": 1.0},
                    {"resolution": 1024, "share": 0.5, "lr_mul": 1.0},
                ],
            }
        )
        self.assertEqual(staged_tokens["train.pack_mode"], "tokens")
        ok_st, err_st = bridge.validate(staged_tokens)
        self.assertFalse(ok_st)
        self.assertIn("pack_mode", err_st)
        self.assertTrue(
            any(lvl == "error" and "pack_mode" in msg for lvl, msg in bridge.advisories(staged_tokens))
        )

        # Interactive unchecking of pack_resolutions cleanly resets pack_mode to "samples"
        packed = normalize(base | {"train.pack_resolutions": True, "train.pack_mode": "tokens"})
        unpacked = normalize(packed | {"train.pack_resolutions": False}, packed)
        self.assertEqual(unpacked["train.pack_mode"], "samples")
        self.assertFalse(_RULES["train.pack_mode"](unpacked))

    def test_staged_resolution_schedule_enables_tier_collapse_and_roundtrips(self):
        base = bridge.defaults() | {
            "dataset.path": "/images",
            "dataset.source": "latents",
            "train.model_family": "moss_image",
            "train.attention_backend": "torch_varlen",
            "train.pack_resolutions": True,
            "train.max_steps": 100,
        }
        # Single-tier mode keeps tier_collapse disabled
        self.assertFalse(_RULES["dataset.tier_collapse"](base | {"dataset.resolutions": []}))

        # Multi-tier mode enables tier_collapse for BOTH simultaneous and staged schedules
        staged_base = base | {
            "dataset.resolutions": [512, 1024],
            "train.batch_size": {512: 4, 1024: 2},
            "resolution_schedule.enabled": True,
            "resolution_schedule.unit": "steps",
            "resolution_schedule.stages": [
                {"resolution": 512, "share": 0.4, "lr_mul": 1.0},
                {"resolution": 1024, "share": 0.6, "lr_mul": 1.0},
            ],
        }
        self.assertTrue(_RULES["dataset.tier_collapse"](staged_base | {"resolution_schedule.enabled": False}))
        self.assertTrue(_RULES["dataset.tier_collapse"](staged_base))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for policy in ("dedup", "repeat"):
                cfg_flat = normalize(staged_base | {"dataset.tier_collapse": policy})
                ev = evaluate(cfg_flat)
                self.assertTrue(ev["valid"], ev["error"])
                self.assertTrue(ev["enabled"]["dataset.tier_collapse"])
                p = tmp / f"staged_{policy}.toml"
                bridge.write_toml(p, cfg_flat)
                loaded = load_config(p)
                self.assertEqual(loaded.dataset.tier_collapse, policy)
                reloaded_flat = bridge.defaults() | bridge.flatten(bridge.read_toml(p))
                self.assertEqual(reloaded_flat["dataset.tier_collapse"], policy)

        tip = descriptors()["fields"]["dataset.tier_collapse"]["tooltip"].lower()
        self.assertIn("staged", tip)
        self.assertIn("dedup", tip)
        self.assertIn("repeat", tip)


if __name__ == "__main__":
    unittest.main()
