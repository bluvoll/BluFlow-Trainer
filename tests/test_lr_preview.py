"""Tests for LR schedule preview parity with runtime schedulers."""

import pytest
import torch

from trainer.gui import bridge
from trainer.training.config import ScheduleConfig
from trainer.training.optim import StageLRScheduler, build_scheduler
from trainer.ui_core.config import evaluate
from trainer.ui_core.lr_preview import lr_schedule_preview


@pytest.mark.parametrize("kind", ["constant", "linear", "cosine", "rex", "rerex"])
def test_lr_preview_matches_build_scheduler_exactly(kind):
    base_lr = 2e-4
    total_steps = 120
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "optimizer.lr": base_lr,
        "train.max_steps": total_steps,
        "schedule.kind": kind,
        "schedule.warmup_steps": 15,
        "schedule.min_lr_ratio": 0.1,
        "schedule.d": 0.8,
        "schedule.global_d": 0.78,
        "schedule.local_d": 0.85,
        "schedule.weight_power": 1.5,
        "schedule.num_segments": 6,
    }
    preview = lr_schedule_preview(flat)
    assert preview["axis"] == "steps"
    assert preview["exact"] is True
    assert preview["total"] == total_steps
    assert len(preview["points"]) == total_steps

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base_lr)
    sched_cfg = ScheduleConfig(
        kind=kind,
        warmup_steps=15,
        min_lr_ratio=0.1,
        d=0.8,
        global_d=0.78,
        local_d=0.85,
        weight_power=1.5,
        num_segments=6,
    )
    sched = build_scheduler(opt, sched_cfg, total_steps)
    expected = []
    for _ in range(total_steps):
        expected.append(sched.get_last_lr()[0])
        sched.step()

    actual = [pt["lr"] for pt in preview["points"]]
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("restart", [False, True])
def test_lr_preview_matches_staged_and_restarted_scheduler(restart):
    base_lr = 4e-4
    total_steps = 200
    stages = [
        {"resolution": 512, "share": 0.2, "lr_mul": 0.7},
        {"resolution": 768, "share": 0.3, "lr_mul": 0.9},
        {"resolution": 1024, "share": 0.5, "lr_mul": 1.5},
    ]
    flat = bridge.defaults() | {
        "dataset.path": "/images",
        "dataset.source": "latents",
        "dataset.resolutions": [512, 768, 1024],
        "train.batch_size": {512: 8, 768: 4, 1024: 2},
        "train.max_steps": total_steps,
        "optimizer.lr": base_lr,
        "schedule.kind": "rex",
        "schedule.warmup_steps": 20,
        "schedule.min_lr_ratio": 0.05,
        "schedule.d": 0.8,
        "resolution_schedule.enabled": True,
        "resolution_schedule.unit": "steps",
        "resolution_schedule.stages": stages,
        "resolution_schedule.restart_lr_each_stage": restart,
    }
    preview = lr_schedule_preview(flat)
    assert preview["axis"] == "steps"
    assert preview["exact"] is True
    assert preview["restartEachStage"] is restart
    assert [s["label"] for s in preview["segments"]] == ["512px", "768px", "1024px"]
    assert [(s["start"], s["end"]) for s in preview["segments"]] == [
        (1, 40),
        (41, 100),
        (101, 200),
    ]

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base_lr)
    sched_cfg = ScheduleConfig(kind="rex", warmup_steps=20, min_lr_ratio=0.05, d=0.8)
    budgets = [40, 60, 100]
    sched = (
        StageLRScheduler(opt, sched_cfg, budgets, 1)
        if restart
        else build_scheduler(opt, sched_cfg, total_steps)
    )
    expected = []
    for stage_idx, (stage, budget) in enumerate(zip(stages, budgets)):
        if restart:
            sched.begin_stage(stage_idx)
        for _ in range(budget):
            expected.append(sched.get_last_lr()[0] * stage["lr_mul"])
            sched.step()

    actual = [pt["lr"] for pt in preview["points"]]
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert preview["peakLr"] == pytest.approx(max(expected), rel=1e-9)
    assert preview["endLr"] == pytest.approx(expected[-1], rel=1e-9)


def test_lr_preview_epoch_modes_and_curriculum():
    # Staged epochs mode
    staged_ep = bridge.defaults() | {
        "dataset.path": "/images",
        "dataset.resolutions": [512, 1024],
        "train.epochs": 40,
        "optimizer.lr": 1e-4,
        "schedule.kind": "cosine",
        "schedule.warmup_steps": 10,
        "resolution_schedule.enabled": True,
        "resolution_schedule.unit": "epochs",
        "resolution_schedule.stages": [
            {"resolution": 512, "share": 0.25, "lr_mul": 0.8},
            {"resolution": 1024, "share": 0.75, "lr_mul": 1.0},
        ],
        "resolution_schedule.restart_lr_each_stage": True,
    }
    ep_preview = lr_schedule_preview(staged_ep)
    assert ep_preview["axis"] == "epochs"
    assert ep_preview["total"] == 40
    assert [(s["start"], s["end"]) for s in ep_preview["segments"]] == [(0.0, 10.0), (10.0, 40.0)]
    assert "warmup" in ep_preview["note"].lower()

    # Curriculum phases scale LR multiplier at phase boundaries
    cur = bridge.defaults() | {
        "dataset.path": "/images",
        "train.max_steps": 100,
        "optimizer.lr": 1e-4,
        "schedule.kind": "constant",
        "curriculum": [
            {"at": 0.0, "t_range": [0.0, 1.0], "mode": "fullres", "lr_mul": 1.0},
            {"at": 0.5, "t_range": [0.0, 0.5], "mode": "texture", "lr_mul": 0.4},
        ],
    }
    cur_preview = lr_schedule_preview(cur)
    assert [s["label"] for s in cur_preview["segments"]] == ["fullres", "texture"]
    assert cur_preview["points"][0]["lr"] == pytest.approx(1e-4)
    assert cur_preview["points"][-1]["lr"] == pytest.approx(4e-5)


def test_evaluate_surfaces_lr_preview_errors_gracefully():
    bad = bridge.defaults() | {
        "dataset.path": "/images",
        "schedule.kind": "rex",
        "schedule.d": 1.0,
    }
    ev = evaluate(bad)
    assert ev["lrSchedulePreview"]["points"] is None
    assert "schedule.d" in ev["lrSchedulePreview"]["error"]
