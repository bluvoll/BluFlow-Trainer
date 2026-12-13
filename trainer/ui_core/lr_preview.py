"""Exact LR schedule curve sampling for the Electron Optimizer preview.

Evaluates the trainer's own `_schedule_curve` and `stage_warmup_steps` so the
plotted curve matches runtime LR behavior across constant, linear, cosine, REX,
ReREX, curriculum multipliers, and staged resolutions (with or without restarts).
"""

from __future__ import annotations

import math
from dataclasses import replace

from ..training.config import ScheduleConfig
from ..training.curriculum import Curriculum, Phase
from ..training.optim import _schedule_curve
from ..training.resolution_schedule import ResolutionSchedule, stage_warmup_steps

MAX_BASE_SAMPLES = 240
MAX_REF_STEPS = 10000


def _validate_finite_nonneg(value, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _validate_int(value, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _build_schedule_config(flat: dict) -> ScheduleConfig:
    warmup = _validate_int(flat.get("schedule.warmup_steps", 0), "schedule.warmup_steps", 0)
    min_lr_ratio = _validate_finite_nonneg(
        flat.get("schedule.min_lr_ratio", 0.0), "schedule.min_lr_ratio"
    )
    d = _validate_finite_nonneg(flat.get("schedule.d", 0.9), "schedule.d")
    global_d = _validate_finite_nonneg(flat.get("schedule.global_d", 0.78), "schedule.global_d")
    local_d = _validate_finite_nonneg(flat.get("schedule.local_d", 0.85), "schedule.local_d")
    weight_power = _validate_finite_nonneg(
        flat.get("schedule.weight_power", 1.5), "schedule.weight_power"
    )
    num_segments = _validate_int(
        flat.get("schedule.num_segments", 8), "schedule.num_segments", 1
    )
    return ScheduleConfig(
        kind=str(flat.get("schedule.kind") or "constant"),
        warmup_steps=warmup,
        min_lr_ratio=min_lr_ratio,
        d=d,
        global_d=global_d,
        local_d=local_d,
        weight_power=weight_power,
        num_segments=num_segments,
    )


def _sample_indices(total_steps: int, critical: set[int]) -> list[int]:
    if total_steps <= MAX_BASE_SAMPLES:
        return list(range(total_steps))
    indices = {0, total_steps - 1}
    for i in range(MAX_BASE_SAMPLES):
        idx = round(i * (total_steps - 1) / (MAX_BASE_SAMPLES - 1))
        indices.add(idx)
    for idx in critical:
        if 0 <= idx < total_steps:
            indices.add(idx)
    return sorted(indices)


def _proportional_budgets(weights: list[float], total: int) -> list[int]:
    total_w = sum(weights)
    exact = [total * w / total_w for w in weights]
    counts = [max(3, math.floor(x)) for x in exact]
    diff = total - sum(counts)
    if diff > 0:
        order = sorted(range(len(counts)), key=lambda i: (-(exact[i] - math.floor(exact[i])), i))
        for i in order[:diff]:
            counts[i] += 1
    elif diff < 0:
        # Trim largest stages without dropping below 3 updates per stage.
        for _ in range(-diff):
            widest = max(range(len(counts)), key=lambda i: counts[i])
            if counts[widest] <= 3:
                break
            counts[widest] -= 1
    return counts


def lr_schedule_preview(flat: dict) -> dict:
    """Compute sampled LR schedule points and stage/phase bands from flat GUI state."""
    base_lr = _validate_finite_nonneg(flat.get("optimizer.lr", 1e-5), "optimizer.lr")
    sched_cfg = _build_schedule_config(flat)
    staged = bool(flat.get("resolution_schedule.enabled"))

    if staged:
        unit = flat.get("resolution_schedule.unit", "steps")
        restart = bool(flat.get("resolution_schedule.restart_lr_each_stage"))
        rs = ResolutionSchedule(
            enabled=True,
            stages=flat.get("resolution_schedule.stages") or [],
            unit=unit,
            restart_lr_each_stage=restart,
        )
        budget_arg = flat.get("train.epochs" if unit == "epochs" else "train.max_steps")
        budgets = rs.budgets(budget_arg)

        if unit == "steps":
            step_budgets = [int(b) for b in budgets]
            total_steps = sum(step_budgets)
            axis = "steps"
            exact = True
            total_axis: int | float = total_steps
            axis_spans = []
            cursor = 0
            for b in step_budgets:
                axis_spans.append((cursor + 1, cursor + b))
                cursor += b
            note = (
                f"{total_steps} updates · per-stage LR restart"
                if restart
                else f"{total_steps} updates · continuous schedule"
            )
        else:
            epoch_budgets = [float(b) for b in budgets]
            total_epochs = sum(epoch_budgets)
            ref_total = min(
                MAX_REF_STEPS,
                max(
                    1000,
                    sched_cfg.warmup_steps * (len(epoch_budgets) * 4 if restart else 4),
                    len(epoch_budgets) * 16,
                ),
            )
            step_budgets = _proportional_budgets(epoch_budgets, ref_total)
            total_steps = sum(step_budgets)
            axis = "epochs"
            exact = sched_cfg.warmup_steps == 0
            total_axis = round(total_epochs, 6)
            axis_spans = []
            ep_cursor = 0.0
            for eb in epoch_budgets:
                axis_spans.append((ep_cursor, ep_cursor + eb))
                ep_cursor += eb
            if sched_cfg.warmup_steps > 0:
                note = "Epoch-based schedule: warmup width scales with dataset steps/epoch."
            else:
                note = "Epoch-based schedule · exact curve shape across stage epochs."

        # Build curves and segment boundaries in step coordinates.
        stage_starts: list[int] = []
        stage_curves = []
        critical: set[int] = {0, total_steps - 1}
        global_curve = None if restart else _schedule_curve(sched_cfg, total_steps, 1)
        if not restart and sched_cfg.warmup_steps > 0:
            critical.update({sched_cfg.warmup_steps - 1, sched_cfg.warmup_steps})

        cursor = 0
        segments = []
        for idx, (stage, count, (ax_start, ax_end)) in enumerate(
            zip(rs.stages, step_budgets, axis_spans)
        ):
            stage_starts.append(cursor)
            critical.update({cursor - 1, cursor, cursor + count - 1})
            if restart:
                w = stage_warmup_steps(sched_cfg.warmup_steps, count)
                stage_curves.append(
                    _schedule_curve(replace(sched_cfg, warmup_steps=w), count, 1)
                )
                if w > 0:
                    critical.update({cursor + w - 1, cursor + w})
            else:
                w = sched_cfg.warmup_steps if idx == 0 else 0
            segments.append(
                {
                    "label": f"{stage.resolution}px",
                    "start": ax_start,
                    "end": ax_end,
                    "lr_mul": float(stage.lr_mul),
                    "warmup": int(w),
                }
            )
            cursor += count

        sampled = _sample_indices(total_steps, critical)
        points = []
        seg_idx = 0
        for u in sampled:
            while seg_idx + 1 < len(stage_starts) and u >= stage_starts[seg_idx + 1]:
                seg_idx += 1
            local_u = u - stage_starts[seg_idx]
            count = step_budgets[seg_idx]
            base_mul = (
                float(stage_curves[seg_idx](local_u))
                if restart
                else float(global_curve(u))
            )
            stage_mul = float(rs.stages[seg_idx].lr_mul)
            total_mul = base_mul * stage_mul
            if axis == "steps":
                x_val: int | float = u + 1
                step_val: int | None = u + 1
            else:
                ax_start, ax_end = axis_spans[seg_idx]
                frac = local_u / max(1, count - 1) if count > 1 else 1.0
                x_val = ax_start + frac * (ax_end - ax_start)
                step_val = None
            points.append(
                {
                    "x": round(float(x_val), 6),
                    "step": step_val,
                    "lr": base_lr * total_mul,
                    "mul": total_mul,
                    "segment": seg_idx,
                }
            )
    else:
        raw_curriculum = flat.get("curriculum") or []
        curriculum = Curriculum([Phase(**p) for p in raw_curriculum]) if raw_curriculum else None

        max_steps = flat.get("train.max_steps")
        if max_steps is not None:
            total_steps = _validate_int(max_steps, "train.max_steps", 1)
            axis = "steps"
            exact = True
            total_axis = total_steps
            note = f"{total_steps} updates"
        else:
            epochs = _validate_int(flat.get("train.epochs", 1), "train.epochs", 1)
            total_steps = min(MAX_REF_STEPS, max(1000, sched_cfg.warmup_steps * 5))
            axis = "epochs"
            exact = sched_cfg.warmup_steps == 0
            total_axis = epochs
            note = (
                "Epoch-based schedule: warmup width scales with dataset steps/epoch."
                if sched_cfg.warmup_steps > 0
                else ""
            )

        curve = _schedule_curve(sched_cfg, total_steps, 1)
        critical = {0, total_steps - 1}
        if sched_cfg.warmup_steps > 0:
            critical.update({sched_cfg.warmup_steps - 1, sched_cfg.warmup_steps})

        segments = []
        phase_starts: list[int] = []
        if curriculum and curriculum.phases:
            phases = curriculum.phases
            for i, phase in enumerate(phases):
                start_step = math.ceil(phase.at * total_steps - 1e-12)
                start_step = max(0, min(total_steps - 1, start_step))
                phase_starts.append(start_step)
                critical.update({start_step - 1, start_step})
                end_at = phases[i + 1].at if i + 1 < len(phases) else 1.0
                if axis == "steps":
                    ax_start = start_step + 1
                    ax_end = (
                        max(ax_start, math.ceil(end_at * total_steps - 1e-12))
                        if i + 1 < len(phases)
                        else total_steps
                    )
                else:
                    ax_start = round(phase.at * float(total_axis), 6)
                    ax_end = round(end_at * float(total_axis), 6)
                segments.append(
                    {
                        "label": phase.mode,
                        "start": ax_start,
                        "end": ax_end,
                        "lr_mul": float(phase.lr_mul),
                        "warmup": sched_cfg.warmup_steps if i == 0 else 0,
                    }
                )

        sampled = _sample_indices(total_steps, critical)
        points = []
        for u in sampled:
            base_mul = float(curve(u))
            seg_idx = 0
            phase_mul = 1.0
            if curriculum and curriculum.phases:
                progress = u / total_steps
                for i, phase in enumerate(curriculum.phases):
                    if phase.at <= progress:
                        seg_idx = i
                        phase_mul = float(phase.lr_mul)
            total_mul = base_mul * phase_mul
            if axis == "steps":
                x_val = u + 1
                step_val = u + 1
            else:
                x_val = (u / max(1, total_steps - 1)) * float(total_axis)
                step_val = None
            points.append(
                {
                    "x": round(float(x_val), 6),
                    "step": step_val,
                    "lr": base_lr * total_mul,
                    "mul": total_mul,
                    "segment": seg_idx,
                }
            )

    peak_lr = max((p["lr"] for p in points), default=base_lr)
    end_lr = points[-1]["lr"] if points else base_lr
    return {
        "kind": sched_cfg.kind,
        "baseLr": base_lr,
        "peakLr": peak_lr,
        "endLr": end_lr,
        "warmup": sched_cfg.warmup_steps,
        "restartEachStage": bool(staged and flat.get("resolution_schedule.restart_lr_each_stage")),
        "axis": axis,
        "exact": exact,
        "total": total_axis,
        "segments": segments,
        "points": points,
        "note": note,
        "error": "",
    }
