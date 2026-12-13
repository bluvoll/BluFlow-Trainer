"""Tests for train.seed = -1 random-per-start seed support."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from trainer.data.dataset import DatasetConfig
from trainer.gui import bridge
from trainer.training.config import Config, TrainConfig, load_config
from trainer.training.train import resolve_training_seed
from trainer.ui_core.metrics import REPORT_RE


def _cfg(**train_kwargs):
    return Config(train=TrainConfig(**train_kwargs), dataset=DatasetConfig(path="/images"))


@pytest.mark.parametrize("seed", [-1, 0, 42, 2**31 - 1, 2**32 - 1])
def test_train_config_accepts_valid_seeds(seed):
    cfg = TrainConfig(seed=seed)
    assert cfg.seed == seed


@pytest.mark.parametrize("seed", [-2, -100, 2**32, True, False, 1.5, "42"])
def test_train_config_rejects_invalid_seeds(seed):
    with pytest.raises(ValueError, match="train.seed"):
        TrainConfig(seed=seed)


def test_bridge_and_load_config_roundtrip_random_seed(tmp_path):
    flat = bridge.defaults() | {
        "dataset.path": str(tmp_path / "images"),
        "train.model_family": "moss_image",
        "adapter.kind": "lora",
        "train.seed": -1,
    }
    ok, err = bridge.validate(flat)
    assert ok, err
    path = tmp_path / "random-seed.toml"
    bridge.write_toml(path, flat)
    assert "seed = -1" in path.read_text(encoding="utf-8")
    loaded = load_config(path)
    assert loaded.train.seed == -1


def test_resolve_training_seed_fixed_and_random():
    fixed = _cfg(seed=12345)
    assert resolve_training_seed(fixed) == (12345, "fixed")

    draws = set()
    for _ in range(16):
        cfg = _cfg(seed=-1)
        resolved, source = resolve_training_seed(cfg)
        assert source == "random"
        assert type(resolved) is int
        assert 0 <= resolved < 2**31
        draws.add(resolved)
    assert len(draws) > 1


def test_resolve_training_seed_broadcasts_across_ddp(monkeypatch):
    import accelerate.utils as acc_utils

    broadcasted = []

    def fake_broadcast(obj_list):
        if obj_list[0] is not None:
            broadcasted[:] = list(obj_list)
        else:
            obj_list[:] = list(broadcasted)
        return obj_list

    monkeypatch.setattr(acc_utils, "broadcast_object_list", fake_broadcast)

    rank0 = SimpleNamespace(is_main_process=True, num_processes=2)
    rank1 = SimpleNamespace(is_main_process=False, num_processes=2)

    s0, src0 = resolve_training_seed(_cfg(seed=-1), rank0)
    s1, src1 = resolve_training_seed(_cfg(seed=-1), rank1)
    assert (s0, src0) == (s1, src1)
    assert src0 == "random"
    assert 0 <= s0 < 2**31


def test_resolve_training_seed_exact_resume_restores_saved_seed(tmp_path):
    state_dir = tmp_path / "run-step000010-state"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(
        json.dumps({"global_step": 10, "seed": 987654321}), encoding="utf-8"
    )
    ckpt = tmp_path / "run-step000010.safetensors"
    save_file({"w": torch.zeros(1)}, str(ckpt))

    for target in (state_dir, ckpt):
        cfg = _cfg(seed=-1, resume_from=str(target), resume_mode="exact")
        assert resolve_training_seed(cfg) == (987654321, "resumed")

    # Weights-only continuation starts a new phase with a fresh random seed.
    weights_cfg = _cfg(seed=-1, resume_from=str(ckpt), resume_mode="weights")
    resolved, source = resolve_training_seed(weights_cfg)
    assert source == "random"
    assert 0 <= resolved < 2**31


def test_resolve_training_seed_exact_resume_falls_back_to_safetensors_metadata(tmp_path):
    state_dir = tmp_path / "legacy-step000010-state"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(json.dumps({"global_step": 10}), encoding="utf-8")
    ckpt = tmp_path / "legacy-step000010.safetensors"
    save_file(
        {"w": torch.zeros(1)},
        str(ckpt),
        metadata={"training_config": json.dumps({"train": {"seed": 777777}})},
    )

    # Pointing at the safetensors file recovers the original seed from metadata.
    cfg = _cfg(seed=-1, resume_from=str(ckpt), resume_mode="exact")
    assert resolve_training_seed(cfg) == (777777, "resumed")

    # Pointing directly at a legacy state dir with no recorded seed raises a clear error.
    dir_cfg = _cfg(seed=-1, resume_from=str(state_dir), resume_mode="exact")
    with pytest.raises(ValueError, match="original seed"):
        resolve_training_seed(dir_cfg)


def test_metrics_report_captures_seed_line():
    assert REPORT_RE.match("seed     123456789 (randomized from -1)") is not None
    assert REPORT_RE.match("seed     42") is not None
