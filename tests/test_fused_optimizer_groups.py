"""Unit and DDP tests for fused backward-pass optimizer groups."""

from __future__ import annotations

import copy
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist

from trainer.modeling.checkpoint_metadata import optimizer_snapshot
from trainer.tools.probe_gradient_release import ProbeModel
from trainer.training.config import OptimizerConfig, ScheduleConfig, load_config
from trainer.training.optim import build_optimizer, build_scheduler
from trainer.training.optimizer_specs import OPTIMIZERS, optimizer_defaults, supports


def test_fused_optimizer_groups_config_guards(tmp_path: Path):
    with pytest.raises(ValueError, match="nonnegative integer"):
        OptimizerConfig(kind="adafactor", fused_optimizer_groups=-1, max_grad_norm=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        OptimizerConfig(kind="adafactor", fused_optimizer_groups=True, max_grad_norm=0)
    with pytest.raises(ValueError, match="cannot both be enabled"):
        OptimizerConfig(
            kind="optimi_adamw", gradient_release=True, fused_optimizer_groups=4, max_grad_norm=0
        )
    with pytest.raises(ValueError, match="max_grad_norm=0"):
        OptimizerConfig(kind="adafactor", fused_optimizer_groups=4, max_grad_norm=1.0)

    toml = tmp_path / "bad_accum.toml"
    toml.write_text(
        '[dataset]\npath="/images"\n[train]\ngradient_accumulation_steps=2\n'
        '[optimizer]\nkind="adafactor"\nfused_optimizer_groups=4\nmax_grad_norm=0\n'
    )
    with pytest.raises(ValueError, match="gradient_accumulation_steps=1"):
        load_config(toml)

    toml_slider = tmp_path / "bad_slider.toml"
    toml_slider.write_text(
        '[dataset]\npath="/images"\n[adapter]\nkind="lora"\n'
        '[slider]\nenabled=true\ntarget_class="a"\npositive_prompt="b"\nnegative_prompt="c"\n'
        '[optimizer]\nkind="adafactor"\nfused_optimizer_groups=4\nmax_grad_norm=0\n'
    )
    with pytest.raises(ValueError, match="fused_optimizer_groups"):
        load_config(toml_slider)

    for kind in OPTIMIZERS:
        assert optimizer_defaults(kind)["fused_optimizer_groups"] == 0
        assert supports(kind, "fused_optimizer_groups") is (kind != "riemannion")


def test_fused_partition_balances_numel_and_respects_param_order():
    model = torch.nn.Module()
    model.a = torch.nn.Linear(64, 64, bias=False)   # 4096
    model.b = torch.nn.Linear(64, 64, bias=False)   # 4096
    model.c = torch.nn.Linear(64, 64, bias=False)   # 4096
    model.d = torch.nn.Linear(64, 64, bias=False)   # 4096

    # Deliberately scramble group order relative to module execution order
    groups = [
        {"params": [model.c.weight, model.a.weight], "lr": 2e-4, "weight_decay": 0.0, "component": "base"},
        {"params": [model.d.weight, model.b.weight], "lr": 1e-4, "weight_decay": 0.01, "component": "mlp"},
    ]
    cfg = OptimizerConfig(kind="adamw", lr=1e-4, max_grad_norm=0, fused_optimizer_groups=2)
    opt = build_optimizer(groups, cfg, param_order=list(model.parameters()))

    assert opt.num_groups == 2
    assert opt._group_params[0] == [model.a.weight, model.b.weight]
    assert opt._group_params[1] == [model.c.weight, model.d.weight]
    assert len(opt.param_groups) == 4
    assert [g["lr"] for g in opt.param_groups] == [2e-4, 1e-4, 2e-4, 1e-4]

    snap = optimizer_snapshot(opt)
    assert snap["fused_optimizer_groups"] == 2
    assert snap["sub_optimizer_class"] == "torch.optim.adamw.AdamW"


@pytest.mark.parametrize("kind", ["adamw", "optimi_adamw"])
def test_fused_matches_standard_and_resumes(kind):
    torch.manual_seed(17)
    ref_model = ProbeModel("cpu", torch.float32)
    fused_model = copy.deepcopy(ref_model)

    def make_groups(m):
        return [
            {"params": list(m.shared.parameters()), "lr": 2e-3, "weight_decay": 0.0, "component": "adaln"},
            {"params": list(m.blocks.parameters()), "lr": 1e-3, "weight_decay": 0.01, "component": "mlp"},
        ]

    cfg = OptimizerConfig(kind=kind, lr=1e-3, max_grad_norm=0)
    opt_ref = build_optimizer(make_groups(ref_model), cfg)
    opt_fused = build_optimizer(
        make_groups(fused_model),
        replace(cfg, fused_optimizer_groups=2),
        param_order=list(fused_model.parameters()),
    )
    for opt in (opt_ref, opt_fused):
        for g in opt.param_groups:
            if "triton" in g:
                g["triton"] = False

    sched_ref = build_scheduler(opt_ref, ScheduleConfig(kind="linear", warmup_steps=2), 5)
    sched_fused = build_scheduler(opt_fused, ScheduleConfig(kind="linear", warmup_steps=2), 5)
    opt_fused.enable_hooks(world_size=1, device="cpu", seed=42)

    for step in range(4):
        x = torch.randn(3, 32)
        # Apply phase LR multiplier before backward on fused (mirrors Trainer loop)
        mul = 0.5 if step >= 2 else 1.0
        for pg, lr in zip(opt_fused.param_groups, sched_fused.get_last_lr()):
            pg["lr"] = lr * mul
        opt_fused.begin_step(step, grad_scale=1.0)
        fused_model(x).square().mean().backward()
        opt_fused.finish_step()
        assert all(p.grad is None for p in fused_model.parameters())
        sched_fused.step()
        opt_fused.zero_grad(set_to_none=True)

        ref_model(x).square().mean().backward()
        for pg, lr in zip(opt_ref.param_groups, sched_ref.get_last_lr()):
            pg["lr"] = lr * mul
        opt_ref.step()
        sched_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        for p, q in zip(ref_model.parameters(), fused_model.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)

        if step == 1:
            saved_opt = copy.deepcopy(opt_fused.state_dict())
            saved_sched = copy.deepcopy(sched_fused.state_dict())

            # Rebuild and enable hooks BEFORE load_state_dict (Trainer.__init__ order)
            opt_fused.remove_hooks()
            opt_fused = build_optimizer(
                make_groups(fused_model),
                replace(cfg, fused_optimizer_groups=2),
                param_order=list(fused_model.parameters()),
            )
            for g in opt_fused.param_groups:
                if "triton" in g:
                    g["triton"] = False
            sched_fused = build_scheduler(opt_fused, ScheduleConfig(kind="linear", warmup_steps=2), 5)
            opt_fused.enable_hooks(world_size=1, device="cpu", seed=42)
            opt_fused.load_state_dict(saved_opt)
            sched_fused.load_state_dict(saved_sched)

            # Group mismatch error must be explicit
            bad_opt = build_optimizer(
                make_groups(fused_model),
                replace(cfg, fused_optimizer_groups=3),
                param_order=list(fused_model.parameters()),
            )
            with pytest.raises(ValueError, match="group count mismatch"):
                bad_opt.load_state_dict(saved_opt)


def test_fused_nonfinite_gradient_raises():
    model = ProbeModel("cpu", torch.float32)
    opt = build_optimizer(
        [{"params": list(model.parameters()), "lr": 1e-3}],
        OptimizerConfig(kind="adamw", lr=1e-3, max_grad_norm=0, fused_optimizer_groups=2),
        param_order=list(model.parameters()),
    )
    opt.enable_hooks(world_size=1, device="cpu", seed=0)
    opt.begin_step(0, grad_scale=1.0)
    x = torch.randn(2, 32)
    loss = model(x).square().mean() * float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite gradient"):
        loss.backward()
    opt._step_active = False


def test_accelerate_load_state_trainer_order():
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset

    acc = Accelerator(cpu=True, mixed_precision="no", gradient_accumulation_steps=1)
    model = ProbeModel("cpu", torch.float32)
    raw = build_optimizer(
        [{"params": list(model.parameters()), "lr": 1e-3}],
        OptimizerConfig(kind="adamw", lr=1e-3, max_grad_norm=0, fused_optimizer_groups=2),
        param_order=list(model.parameters()),
    )
    sched = build_scheduler(raw, ScheduleConfig(kind="linear"), 4)
    loader = DataLoader(TensorDataset(torch.randn(4, 32)), batch_size=1)
    model, opt, sched, loader = acc.prepare(model, raw, sched, loader)
    raw.enable_hooks(world_size=1, device="cpu", seed=7)

    with tempfile.TemporaryDirectory() as tmp:
        for step, (x,) in enumerate(islice_one(loader)):
            raw.begin_step(step, grad_scale=1.0)
            acc.backward(model(x).square().mean())
            raw.finish_step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        acc.save_state(tmp)

        acc2 = Accelerator(cpu=True, mixed_precision="no", gradient_accumulation_steps=1)
        model2 = ProbeModel("cpu", torch.float32)
        raw2 = build_optimizer(
            [{"params": list(model2.parameters()), "lr": 1e-3}],
            OptimizerConfig(kind="adamw", lr=1e-3, max_grad_norm=0, fused_optimizer_groups=2),
            param_order=list(model2.parameters()),
        )
        sched2 = build_scheduler(raw2, ScheduleConfig(kind="linear"), 4)
        loader2 = DataLoader(TensorDataset(torch.randn(4, 32)), batch_size=1)
        model2, opt2, sched2, loader2 = acc2.prepare(model2, raw2, sched2, loader2)
        # Matches Trainer.__init__: enable_hooks during _prepare(), then load_state in _resume()
        raw2.enable_hooks(world_size=1, device="cpu", seed=7)
        acc2.load_state(tmp)

        for p1, p2 in zip(model.parameters(), model2.parameters()):
            torch.testing.assert_close(p1, p2, rtol=0, atol=0)


def islice_one(it):
    for i, item in enumerate(it):
        if i >= 2:
            break
        yield item


def _ddp_worker():
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset
    from trainer.training.distributed import sync_quantized_model

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    acc = Accelerator(mixed_precision="bf16")
    device = acc.device

    try:
        torch.manual_seed(777)
        model = ProbeModel(device, torch.bfloat16)
        raw_opt = build_optimizer(
            [
                {"params": list(model.shared.parameters()), "lr": 2e-4, "weight_decay": 0.0},
                {"params": list(model.blocks.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            ],
            OptimizerConfig(
                kind="adafactor",
                lr=1e-4,
                quantize_state=True,
                max_grad_norm=0,
                fused_optimizer_groups=3,
            ),
            param_order=list(model.parameters()),
        )
        sched = build_scheduler(
            raw_opt, ScheduleConfig(kind="cosine", warmup_steps=1), 6, ticks_per_update=acc.num_processes
        )
        loader = DataLoader(TensorDataset(torch.randn(16, 32)), batch_size=2)
        model = acc.prepare_model(model, evaluation_mode=True)
        sync_quantized_model(acc.unwrap_model(model))
        opt, sched, loader = acc.prepare(raw_opt, sched, loader)
        raw_opt.enable_hooks(world_size=acc.num_processes, device=device, seed=1234)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = [str(Path(tmp) / "ckpt") if acc.is_main_process else None]
            from accelerate.utils import broadcast_object_list
            broadcast_object_list(ckpt)

            for step in range(3):
                n_local = 3 if rank == 0 else 5
                torch.manual_seed(9000 + step * 10 + rank)
                x = torch.randn(n_local, 32, device=device, dtype=torch.bfloat16)
                w_sum = torch.tensor(float(n_local), device=device, dtype=torch.float64)
                dist.all_reduce(w_sum)
                raw_opt.begin_step(step, grad_scale=1.0 / float(w_sum.item()))
                acc.backward(model(x).float().square().mean() * n_local)
                raw_opt.finish_step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                assert all(p.grad is None for p in model.parameters())

            # Replicas must stay bit-exact across ranks
            vec = torch.cat([p.detach().float().flatten() for p in model.parameters()])
            root = vec.clone()
            dist.broadcast(root, 0)
            drift = (root - vec).abs().max()
            dist.all_reduce(drift, op=dist.ReduceOp.MAX)
            assert drift.item() == 0.0, f"rank drift {drift.item()}"

            acc.save_state(ckpt[0])
            acc.wait_for_everyone()

            acc2 = Accelerator(mixed_precision="bf16")
            torch.manual_seed(777)
            model2 = ProbeModel(device, torch.bfloat16)
            raw_opt2 = build_optimizer(
                [
                    {"params": list(model2.shared.parameters()), "lr": 2e-4, "weight_decay": 0.0},
                    {"params": list(model2.blocks.parameters()), "lr": 1e-4, "weight_decay": 0.01},
                ],
                OptimizerConfig(
                    kind="adafactor",
                    lr=1e-4,
                    quantize_state=True,
                    max_grad_norm=0,
                    fused_optimizer_groups=3,
                ),
                param_order=list(model2.parameters()),
            )
            sched2 = build_scheduler(
                raw_opt2, ScheduleConfig(kind="cosine", warmup_steps=1), 6, ticks_per_update=acc2.num_processes
            )
            loader2 = DataLoader(TensorDataset(torch.randn(16, 32)), batch_size=2)
            model2 = acc2.prepare_model(model2, evaluation_mode=True)
            sync_quantized_model(acc2.unwrap_model(model2))
            opt2, sched2, loader2 = acc2.prepare(raw_opt2, sched2, loader2)
            raw_opt2.enable_hooks(world_size=acc2.num_processes, device=device, seed=1234)
            acc2.load_state(ckpt[0])

            torch.manual_seed(9500 + rank)
            x2 = torch.randn(2, 32, device=device, dtype=torch.bfloat16)
            for r_opt, mod, w_opt, w_sched in ((raw_opt, model, opt, sched), (raw_opt2, model2, opt2, sched2)):
                r_opt.begin_step(3, grad_scale=1.0 / (2.0 * acc.num_processes))
                acc.backward(mod(x2).float().square().mean() * 2.0)
                r_opt.finish_step()
                w_sched.step()
                w_opt.zero_grad(set_to_none=True)

            for p1, p2 in zip(model.parameters(), model2.parameters()):
                torch.testing.assert_close(p1, p2, rtol=0, atol=0)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_fused_ddp_sdnq_rank_sync_and_resume():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "BLUFLOW_FUSED_DDP_WORKER": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).resolve()),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


if __name__ == "__main__" and os.environ.get("BLUFLOW_FUSED_DDP_WORKER") == "1":
    _ddp_worker()
