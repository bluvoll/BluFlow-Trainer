"""Comprehensive unit, mathematical, and DDP tests for MND, Riemannion (+ LOI), T³, and Nexus."""

from __future__ import annotations

import copy
import importlib.util
import math
import os
from pathlib import Path
import socket
import tempfile
import unittest

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from trainer.modeling.checkpoint_metadata import optimizer_snapshot
from trainer.training.config import OptimizerConfig
from trainer.training.gradient_alignment import GradientAligner, select_target_parameters
from trainer.training.mnd import MND
from trainer.training.optim import build_optimizer, estimate_optimizer_bytes
from trainer.training.riemannion import (
    Riemannion,
    apply_riemann_loi,
    discover_lora_pairs,
    ortho_lr,
    project_lr,
    retract_svd_lr,
    tangent_to_factors,
)


def _load_reference_mnd():
    ref_path = Path(__file__).resolve().parents[1] / "MND.py"
    spec = importlib.util.spec_from_file_location("_ref_mnd_module", str(ref_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MND


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ToyLoRALinear(nn.Module):
    """Minimal PEFT-compatible LoRA Linear layer for deterministic unit tests."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        *,
        bias: bool = False,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.r = {"default": rank}
        self.lora_alpha = {"default": alpha}
        self.scaling = {"default": float(alpha) / float(rank)}
        self.lora_A = nn.ModuleDict(
            {"default": nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)}
        )
        self.lora_B = nn.ModuleDict(
            {"default": nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)}
        )
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B["default"].weight)

    def effective_delta_w(self) -> torch.Tensor:
        s = self.scaling["default"]
        w_b = self.lora_B["default"].weight
        w_a = self.lora_A["default"].weight
        dt = torch.float64 if w_b.dtype == torch.float64 else torch.float32
        return s * (w_b.to(dtype=dt) @ w_a.to(dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = self.lora_B["default"](self.lora_A["default"](x))
        return base_out + self.scaling["default"] * lora_out


class ToyTransformerBlock(nn.Module):
    """Small block with named attention + MLP LoRA layers and a trainable 1D norm."""

    def __init__(self, dim: int = 24, hidden: int = 32, rank: int = 4, alpha: float = 8.0,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = ToyLoRALinear(dim, dim, rank=rank, alpha=alpha, dtype=dtype)
        self.self_attn.output_proj = ToyLoRALinear(dim, dim, rank=rank, alpha=alpha, dtype=dtype)
        self.mlp = nn.Module()
        self.mlp.fc1 = ToyLoRALinear(dim, hidden, rank=rank, alpha=alpha, dtype=dtype)
        self.mlp.fc2 = ToyLoRALinear(hidden, dim, rank=rank, alpha=alpha, dtype=dtype)
        self.norm = nn.LayerNorm(dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.output_proj(torch.tanh(self.self_attn.q_proj(self.norm(x))))
        x = x + h
        m = self.mlp.fc2(torch.nn.functional.gelu(self.mlp.fc1(x)))
        return x + m


# ---------------------------------------------------------------------------
# DDP worker entrypoints (top-level for mp.spawn pickling)
# ---------------------------------------------------------------------------


def _ddp_mnd_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        model = nn.Sequential(
            nn.Linear(16, 24, bias=True, dtype=torch.bfloat16),
            nn.GELU(),
            nn.Linear(24, 8, bias=True, dtype=torch.bfloat16),
        )
        ddp = DistributedDataParallel(model)
        opt = MND(ddp.parameters(), lr=2e-5, weight_decay=0.01, use_kahan=True)

        for step in range(5):
            g = torch.Generator().manual_seed(1000 + step * 10 + rank)
            x = torch.randn(4, 16, generator=g, dtype=torch.bfloat16)
            y = torch.randn(4, 8, generator=g, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            loss = (ddp(x) - y).float().square().mean()
            loss.backward()
            opt.step()

        weights = [p.detach().cpu().clone() for p in model.parameters()]
        kahan = [opt.state[p]["kahan_comp"].detach().cpu().clone() for p in model.parameters()]
        torch.save({"weights": weights, "kahan": kahan}, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _ddp_riemannion_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(77)
        model = ToyTransformerBlock(dim=20, hidden=28, rank=4, alpha=8.0, dtype=torch.float32)

        # Run LOI with different per-rank calibration batches + DDP broadcast
        def calib_fn(m):
            gen = torch.Generator().manual_seed(500 + rank)
            x = torch.randn(4, 20, generator=gen)
            target = torch.randn(4, 20, generator=gen)
            return (m(x) - target).square().mean()

        apply_riemann_loi(model, calib_fn, rank=4, alpha=8.0, scale_factor=1e-2, ddp_broadcast=True)
        loi_snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}

        ddp = DistributedDataParallel(model)
        opt = Riemannion.from_model(ddp, lr=1e-2, beta=0.9, weight_decay=0.01)

        for step in range(4):
            gen = torch.Generator().manual_seed(900 + step * 10 + rank)
            x = torch.randn(4, 20, generator=gen)
            target = torch.randn(4, 20, generator=gen)
            opt.zero_grad(set_to_none=True)
            (ddp(x) - target).square().mean().backward()
            opt.step()

        final_snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        torch.save({"loi": loi_snap, "final": final_snap}, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _ddp_alignment_worker(rank: int, world_size: int, port: int, mode: str, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        base_model = ToyTransformerBlock(dim=16, hidden=24, rank=4, alpha=8.0, dtype=torch.float32)
        ddp = DistributedDataParallel(base_model)
        aligner = GradientAligner(mode=mode, eta=0.25, inner_steps=2, targets="lora")

        # Per-rank split A and Q (different across ranks!)
        gen = torch.Generator().manual_seed(2000 + rank)
        x_a = torch.randn(4, 16, generator=gen)
        y_a = torch.randn(4, 16, generator=gen)
        x_q = torch.randn(4, 16, generator=gen)
        y_q = torch.randn(4, 16, generator=gen)

        info = aligner.compute_aligned_grads(
            ddp,
            [
                lambda: (ddp(x_a) - y_a).square().mean(),
                lambda: (ddp(x_q) - y_q).square().mean(),
            ],
        )
        grads = {
            n: p.grad.detach().cpu().clone()
            for n, p in base_model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        opt = MND([p for p in ddp.parameters() if p.requires_grad], lr=1e-2)
        opt.step()
        weights = {n: p.detach().cpu().clone() for n, p in base_model.named_parameters() if p.requires_grad}
        torch.save(
            {"info": info, "grads": grads, "weights": weights},
            Path(out_dir) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _ddp_nosync_alignment_worker(rank: int, world_size: int, port: int, mode: str, out_dir: str) -> None:
    """Verify GradientAligner(sync_grads='auto') syncs gradients even under DDP.no_sync()."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        base_model = ToyTransformerBlock(dim=16, hidden=24, rank=4, alpha=8.0, dtype=torch.float32)
        ddp = DistributedDataParallel(base_model)
        aligner = GradientAligner(mode=mode, eta=0.25, inner_steps=2, targets="lora", sync_grads="auto")

        gen = torch.Generator().manual_seed(2000 + rank)
        x_a = torch.randn(4, 16, generator=gen)
        y_a = torch.randn(4, 16, generator=gen)
        x_q = torch.randn(4, 16, generator=gen)
        y_q = torch.randn(4, 16, generator=gen)

        with ddp.no_sync():
            info = aligner.compute_aligned_grads(
                ddp,
                [
                    lambda: (ddp(x_a) - y_a).square().mean(),
                    lambda: (ddp(x_q) - y_q).square().mean(),
                ],
            )
        grads = {
            n: p.grad.detach().cpu().clone()
            for n, p in base_model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        torch.save({"info": info, "grads": grads}, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 1. MND Tests
# ---------------------------------------------------------------------------


class TestMND(unittest.TestCase):
    def test_exact_parity_with_reference_mnd_py(self):
        RefMND = _load_reference_mnd()
        configs = [
            dict(lr=3e-3, beta=0.925, beta2=None, eps=1e-9, weight_decay=0.01, centered=True, num_sweeps=1),
            dict(lr=1e-2, beta=0.9, beta2=0.98, eps=1e-8, weight_decay=0.0, centered=False, num_sweeps=3),
            dict(lr=5e-3, beta=0.925, weight_decay=0.5, angular_ball=True, angular_ball_clip=1.0, cautious=False),
            dict(lr=5e-3, beta=0.925, weight_decay=0.2, angular_ball=True, angular_ball_clip=0.5, cautious=True, lr_1d=1e-3),
            dict(lr=2e-3, beta=0.925, weight_decay=0.05, angular_ball=False, cautious=True),
        ]
        for dtype in (torch.float32, torch.float64):
            for cfg in configs:
                with self.subTest(dtype=dtype, cfg=cfg):
                    torch.manual_seed(7)
                    p_ref = [
                        nn.Parameter(torch.randn(16, 24, dtype=dtype)),
                        nn.Parameter(torch.randn(16, dtype=dtype)),
                        nn.Parameter(torch.randn(4, 3, 3, 3, dtype=dtype)),
                        nn.Parameter(torch.zeros(12, 8, dtype=dtype)),
                    ]
                    p_new = [nn.Parameter(p.detach().clone()) for p in p_ref]

                    opt_ref = RefMND(p_ref, **cfg)
                    opt_new = MND(p_new, **cfg)
                    sched_ref = torch.optim.lr_scheduler.StepLR(opt_ref, step_size=3, gamma=0.5)
                    sched_new = torch.optim.lr_scheduler.StepLR(opt_new, step_size=3, gamma=0.5)

                    for step in range(8):
                        for pr, pn in zip(p_ref, p_new):
                            g = torch.randn_like(pr)
                            pr.grad = g.clone()
                            pn.grad = g.clone()
                        opt_ref.step()
                        opt_new.step()
                        sched_ref.step()
                        sched_new.step()

                    for pr, pn in zip(p_ref, p_new):
                        torch.testing.assert_close(pn.detach(), pr.detach(), rtol=0, atol=0)

    def test_bf16_kahan_prevents_stalling_at_lr_2e_5(self):
        # At weight magnitude 1.0, BF16 half-ULP is ~3.9e-3, nearly 200x larger than lr=2e-5.
        for angular_ball in (False, True):
            with self.subTest(angular_ball=angular_ball):
                torch.manual_seed(11)
                p_fp32 = nn.Parameter(torch.ones(32, 32, dtype=torch.float32))
                p_bf16_kahan = nn.Parameter(torch.ones(32, 32, dtype=torch.bfloat16))
                p_bf16_no_kahan = nn.Parameter(torch.ones(32, 32, dtype=torch.bfloat16))

                kw = dict(lr=2e-5, beta=0.925, weight_decay=0.0, angular_ball=angular_ball)
                opt_fp32 = MND([p_fp32], **kw)
                opt_kahan = MND([p_bf16_kahan], use_kahan=True, **kw)
                opt_no_kahan = MND([p_bf16_no_kahan], use_kahan=False, **kw)

                # Consistent gradient direction so accumulated displacement crosses BF16 ULP (~7.8e-3).
                base_g = torch.ones(32, 32, dtype=torch.float32)
                for step in range(400):
                    noise = 0.05 * torch.randn(32, 32)
                    g_f = base_g + noise
                    g_bf = g_f.to(torch.bfloat16)
                    p_fp32.grad = g_bf.float()
                    p_bf16_kahan.grad = g_bf.clone()
                    p_bf16_no_kahan.grad = g_bf.clone()
                    opt_fp32.step()
                    opt_kahan.step()
                    opt_no_kahan.step()

                # Without Kahan, BF16 stalls completely at all ones.
                self.assertTrue(torch.equal(p_bf16_no_kahan.detach(), torch.ones_like(p_bf16_no_kahan)))
                # With Kahan, BF16 parameter genuinely moves and reconstructed master matches FP32.
                self.assertFalse(torch.equal(p_bf16_kahan.detach(), torch.ones_like(p_bf16_kahan)))
                reconstructed = p_bf16_kahan.detach().float() + opt_kahan.state[p_bf16_kahan]["kahan_comp"]
                torch.testing.assert_close(reconstructed, p_fp32.detach(), atol=5e-5, rtol=1e-4)

    def test_angular_ball_radius_ceiling_and_origin_fallback(self):
        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(16, 16) * 0.5)
        p_zero = nn.Parameter(torch.zeros(16, 8))
        opt = MND([p, p_zero], lr=0.5, weight_decay=2.0, angular_ball=True, angular_ball_clip=1.0)
        for _ in range(15):
            p.grad = torch.randn_like(p) * 10.0
            p_zero.grad = torch.randn_like(p_zero)
            opt.step()

        r_ref = opt.state[p]["r_ref"].item()
        r_max = (r_ref * math.sqrt(p.numel())) / 2.0
        self.assertLessEqual(p.detach().norm().item(), r_max + 1e-4)
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue(torch.isfinite(p_zero).all())
        self.assertGreater(p_zero.detach().norm().item(), 0.0)

    def test_cautious_masks_disagreeing_signs(self):
        torch.manual_seed(1)
        p = nn.Parameter(torch.zeros(8, 8))
        opt = MND([p], lr=0.1, beta=0.9, cautious=True, weight_decay=0.0)
        # Step 1: positive gradient builds positive momentum
        p.grad = torch.ones(8, 8)
        opt.step()
        after_step1 = p.detach().clone()
        # Step 2: flip half of gradient signs; momentum still positive, so flipped half must not move
        g2 = torch.ones(8, 8)
        g2[:4, :] = -0.1
        p.grad = g2
        opt.step()
        delta = p.detach() - after_step1
        torch.testing.assert_close(delta[:4, :], torch.zeros(4, 8), atol=0, rtol=0)
        self.assertTrue((delta[4:, :] < 0).all())

    def test_state_dict_resume_preserves_fp32_state_on_bf16(self):
        torch.manual_seed(5)
        p1 = nn.Parameter(torch.randn(16, 12, dtype=torch.bfloat16))
        p2 = nn.Parameter(p1.detach().clone())

        opt1 = MND([p1], lr=2e-5, weight_decay=0.01, angular_ball=True, use_kahan=True)
        for _ in range(4):
            p1.grad = torch.randn_like(p1)
            opt1.step()

        saved = copy.deepcopy(opt1.state_dict())
        p2.data.copy_(p1.detach())
        opt2 = MND([p2], lr=2e-5, weight_decay=0.01, angular_ball=True, use_kahan=True)
        opt2.load_state_dict(saved)

        # Verify PyTorch did not silently downcast FP32 buffers to BF16.
        for key in ("exp_avg", "row_factor", "col_factor", "r_ref", "kahan_comp"):
            self.assertEqual(opt2.state[p2][key].dtype, torch.float32, f"{key} was downcast!")

        for _ in range(6):
            g = torch.randn_like(p1)
            p1.grad = g.clone()
            p2.grad = g.clone()
            opt1.step()
            opt2.step()

        torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=0)
        torch.testing.assert_close(
            opt1.state[p1]["kahan_comp"], opt2.state[p2]["kahan_comp"], rtol=0, atol=0
        )

    def test_registry_build_optimizer_and_snapshot(self):
        p = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
        cfg = OptimizerConfig(kind="mnd", lr=2e-5)
        opt = build_optimizer([{"params": [p]}], cfg)
        self.assertIsInstance(opt, MND)
        self.assertTrue(opt.param_groups[0]["use_kahan"])
        self.assertEqual(opt.param_groups[0]["beta"], 0.925)
        self.assertEqual(opt.param_groups[0]["eps"], 1e-9)
        self.assertGreater(estimate_optimizer_bytes(1000, cfg), 0)
        snap = optimizer_snapshot(opt)
        self.assertIn("MND", snap["optimizer_class"])


class TestMNDDDP(unittest.TestCase):
    def test_ddp_two_ranks_stay_bit_identical(self):
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_ddp_mnd_worker, args=(2, port, tmp), nprocs=2, join=True)
            r0 = torch.load(Path(tmp) / "rank0.pt", weights_only=True)
            r1 = torch.load(Path(tmp) / "rank1.pt", weights_only=True)
        for w0, w1 in zip(r0["weights"], r1["weights"]):
            self.assertTrue(torch.equal(w0, w1))
        for k0, k1 in zip(r0["kahan"], r1["kahan"]):
            self.assertTrue(torch.equal(k0, k1))


# ---------------------------------------------------------------------------
# 2. Riemannion & LOI Tests
# ---------------------------------------------------------------------------


class TestRiemannion(unittest.TestCase):
    def _random_manifold_point(self, m: int, n: int, r: int, dtype=torch.float64):
        A_L, _ = torch.linalg.qr(torch.randn(m, r, dtype=dtype), mode="reduced")
        B_R, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype), mode="reduced")
        M = torch.randn(r, r, dtype=dtype)
        U_p = torch.randn(m, r, dtype=dtype)
        U_p = U_p - A_L @ (A_L.T @ U_p)
        V_p = torch.randn(n, r, dtype=dtype)
        V_p = V_p - B_R @ (B_R.T @ V_p)
        return A_L, B_R, M, U_p, V_p

    def test_ortho_lr_singular_values_approx_one_and_rank_deficient_safe(self):
        torch.manual_seed(0)
        m, n, r = 48, 64, 6
        A_L, B_R, M, U_p, V_p = self._random_manifold_point(m, n, r, dtype=torch.float64)

        U_orth, V_orth = ortho_lr(A_L, B_R, M, U_p, V_p)
        orth_dense = U_orth @ V_orth.T

        xi_dense = A_L @ M @ B_R.T + U_p @ B_R.T + A_L @ V_p.T
        U_ref, S_ref, Vh_ref = torch.linalg.svd(xi_dense, full_matrices=False)
        active = S_ref > 1e-10
        ref_orth = (U_ref[:, active]) @ Vh_ref[active, :]

        torch.testing.assert_close(orth_dense, ref_orth, atol=1e-10, rtol=1e-10)
        sv = torch.linalg.svdvals(orth_dense)
        torch.testing.assert_close(sv[: 2 * r], torch.ones(2 * r, dtype=torch.float64), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(sv[2 * r :], torch.zeros_like(sv[2 * r :]), atol=1e-10, rtol=0)

        # Rank-deficient case: U_p == 0, V_p == 0 -> exact rank r, zero noise in null modes.
        U_rd, V_rd = ortho_lr(A_L, B_R, M, torch.zeros_like(U_p), torch.zeros_like(V_p))
        sv_rd = torch.linalg.svdvals(U_rd @ V_rd.T)
        torch.testing.assert_close(sv_rd[:r], torch.ones(r, dtype=torch.float64), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(sv_rd[r:], torch.zeros_like(sv_rd[r:]), atol=1e-10, rtol=0)

    def test_project_lr_exactness_and_tangent_invariance(self):
        torch.manual_seed(1)
        m, n, r = 40, 52, 5
        A_L, B_R, M, U_p, V_p = self._random_manifold_point(m, n, r, dtype=torch.float64)

        # 1. Exact agreement with dense projection P_A Z + Z P_B - P_A Z P_B on arbitrary rank-k matrix
        P = torch.randn(m, 9, dtype=torch.float64)
        Q = torch.randn(n, 9, dtype=torch.float64)
        Z = P @ Q.T
        M_p, U_pp, V_pp = project_lr(P, Q, A_L, B_R)
        proj_lr_dense = A_L @ M_p @ B_R.T + U_pp @ B_R.T + A_L @ V_pp.T

        P_A = A_L @ A_L.T
        P_B = B_R @ B_R.T
        proj_dense = P_A @ Z + Z @ P_B - P_A @ Z @ P_B
        torch.testing.assert_close(proj_lr_dense, proj_dense, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(A_L.T @ U_pp, torch.zeros(r, r, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(B_R.T @ V_pp, torch.zeros(r, r, dtype=torch.float64), atol=1e-12, rtol=0)

        # 2. Idempotence (tangent invariance): projecting an already-tangent vector leaves it unchanged
        P_t, Q_t = tangent_to_factors(A_L, B_R, M, U_p, V_p)
        M2, U2, V2 = project_lr(P_t, Q_t, A_L, B_R)
        torch.testing.assert_close(M2, M, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(U2, U_p, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(V2, V_p, atol=1e-11, rtol=1e-11)

    def test_retract_svd_lr_matches_dense_svd_r(self):
        torch.manual_seed(2)
        m, n, r = 36, 44, 4
        A_L, B_R, M, U_p, V_p = self._random_manifold_point(m, n, r, dtype=torch.float64)
        A_next, s_next, B_next = retract_svd_lr(A_L, B_R, M, U_p, V_p, r)

        dense = A_L @ M @ B_R.T + U_p @ B_R.T + A_L @ V_p.T
        U, S, Vh = torch.linalg.svd(dense, full_matrices=False)
        dense_r = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]

        torch.testing.assert_close(
            (A_next * s_next.unsqueeze(0)) @ B_next.T, dense_r, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(A_next.T @ A_next, torch.eye(r, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(B_next.T @ B_next, torch.eye(r, dtype=torch.float64), atol=1e-12, rtol=0)

    def test_manifold_rank_preservation_and_zero_lora_b_cold_start(self):
        torch.manual_seed(3)
        m, n, r = 32, 48, 4
        layer = ToyLoRALinear(n, m, rank=r, alpha=16.0)
        self.assertTrue(torch.equal(layer.lora_B["default"].weight, torch.zeros(m, r)))

        opt = Riemannion.from_model(layer, lr=5e-2, beta=0.9, weight_decay=0.0)
        self.assertEqual(opt.num_lora_pairs, 1)

        target = torch.randn(m, r) @ torch.randn(r, n)
        x_eval = torch.randn(32, n)
        y_eval = x_eval @ (layer.base_layer.weight + target).T
        losses = []
        for step in range(12):
            opt.zero_grad(set_to_none=True)
            loss = (layer(x_eval) - y_eval).square().mean()
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()

            st = opt.state[layer.lora_B["default"].weight]
            A_L, sigma, B_R = st["A_L"], st["sigma"], st["B_R"]
            torch.testing.assert_close(A_L.T @ A_L, torch.eye(r), atol=1e-5, rtol=0)
            torch.testing.assert_close(B_R.T @ B_R, torch.eye(r), atol=1e-5, rtol=0)
            dw = layer.effective_delta_w()
            dw_gauge = (A_L * sigma.unsqueeze(0)) @ B_R.T
            torch.testing.assert_close(dw, dw_gauge, atol=1e-5, rtol=1e-5)
            sv = torch.linalg.svdvals(dw)
            self.assertLess(sv[r:].max().item(), 1e-5)

        self.assertGreater(layer.lora_B["default"].weight.norm().item(), 0.0)
        self.assertLess(losses[-1], losses[0])

    def test_peft_alpha_over_r_scaling_invariance(self):
        torch.manual_seed(4)
        m, n, r = 32, 40, 4
        # Case A: nonzero rank-r initialization with identical effective Delta W_0 = s * B_0 @ A_0
        l1 = ToyLoRALinear(n, m, rank=r, alpha=4.0, dtype=torch.float64)   # s = 1.0
        l2 = ToyLoRALinear(n, m, rank=r, alpha=32.0, dtype=torch.float64)  # s = 8.0
        l2.base_layer.weight.data.copy_(l1.base_layer.weight.data)

        B0 = torch.randn(m, r, dtype=torch.float64) * 0.1
        A0 = torch.randn(r, n, dtype=torch.float64) * 0.1
        l1.lora_B["default"].weight.data.copy_(B0)
        l1.lora_A["default"].weight.data.copy_(A0)
        # Scale factors differently (even asymmetrically!) while preserving s2 * B2 @ A2 == s1 * B1 @ A1
        l2.lora_B["default"].weight.data.copy_(B0 * 0.5)
        l2.lora_A["default"].weight.data.copy_(A0 * 0.25)  # 8 * 0.5 * 0.25 == 1.0
        torch.testing.assert_close(l1.effective_delta_w(), l2.effective_delta_w(), atol=1e-12, rtol=1e-12)

        opt1 = Riemannion.from_model(l1, lr=2e-2, beta=0.9, weight_decay=0.01)
        opt2 = Riemannion.from_model(l2, lr=2e-2, beta=0.9, weight_decay=0.01)
        W_star = torch.randn(m, n, dtype=torch.float64)

        for _ in range(10):
            x = torch.randn(12, n, dtype=torch.float64)
            y = x @ W_star.T
            for layer, opt in ((l1, opt1), (l2, opt2)):
                opt.zero_grad(set_to_none=True)
                (layer(x) - y).square().mean().backward()
                opt.step()
            torch.testing.assert_close(
                l1.effective_delta_w(), l2.effective_delta_w(), atol=1e-10, rtol=1e-10
            )

        # Case B: zero-lora_B cold start with different alpha/r and rescaled lora_A
        c1 = ToyLoRALinear(n, m, rank=r, alpha=4.0, dtype=torch.float64)   # s = 1.0
        c2 = ToyLoRALinear(n, m, rank=r, alpha=20.0, dtype=torch.float64)  # s = 5.0
        c2.base_layer.weight.data.copy_(c1.base_layer.weight.data)
        c2.lora_A["default"].weight.data.copy_(c1.lora_A["default"].weight.data * 3.7)
        c2.lora_B["default"].weight.data.zero_()
        opt_c1 = Riemannion.from_model(c1, lr=2e-2, beta=0.9, weight_decay=0.01)
        opt_c2 = Riemannion.from_model(c2, lr=2e-2, beta=0.9, weight_decay=0.01)

        for _ in range(8):
            x = torch.randn(12, n, dtype=torch.float64)
            y = x @ W_star.T
            for layer, opt in ((c1, opt_c1), (c2, opt_c2)):
                opt.zero_grad(set_to_none=True)
                (layer(x) - y).square().mean().backward()
                opt.step()
            torch.testing.assert_close(
                c1.effective_delta_w(), c2.effective_delta_w(), atol=1e-10, rtol=1e-10
            )

    def test_synthetic_low_rank_matrix_recovery_vs_adamw(self):
        torch.manual_seed(12)
        m, n, r = 48, 64, 4
        U_star, _ = torch.linalg.qr(torch.randn(m, r), mode="reduced")
        V_star, _ = torch.linalg.qr(torch.randn(n, r), mode="reduced")
        # Ill-conditioned rank-r ground truth where spectral orthogonalization excels
        sigmas = torch.tensor([10.0, 3.0, 1.0, 0.3])
        W_star = (U_star * sigmas.unsqueeze(0)) @ V_star.T

        def make_layer():
            torch.manual_seed(99)
            layer = ToyLoRALinear(n, m, rank=r, alpha=float(r))
            layer.base_layer.weight.data.zero_()
            return layer

        l_riem = make_layer()
        l_adam = make_layer()

        opt_riem = Riemannion.from_model(l_riem, lr=0.25, beta=0.85, weight_decay=0.0)
        sched_riem = torch.optim.lr_scheduler.CosineAnnealingLR(opt_riem, T_max=150, eta_min=1e-4)
        opt_adam = torch.optim.AdamW([p for p in l_adam.parameters() if p.requires_grad], lr=0.05, weight_decay=0.0)
        sched_adam = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adam, T_max=150, eta_min=1e-4)

        for _ in range(150):
            for layer, opt, sched in ((l_riem, opt_riem, sched_riem), (l_adam, opt_adam, sched_adam)):
                opt.zero_grad(set_to_none=True)
                dw = layer.scaling["default"] * (layer.lora_B["default"].weight @ layer.lora_A["default"].weight)
                loss = 0.5 * (dw - W_star).square().sum()
                loss.backward()
                opt.step()
                sched.step()

        err_riem = (l_riem.effective_delta_w() - W_star).norm().item() / W_star.norm().item()
        err_adam = (l_adam.effective_delta_w() - W_star).norm().item() / W_star.norm().item()
        self.assertLess(err_riem, 2e-2, f"Riemannion recovery error too high: {err_riem}")
        self.assertLess(err_riem, err_adam, f"Expected Riemannion ({err_riem}) < AdamW ({err_adam})")

    def test_mixed_params_bf16_resume_and_registry(self):
        torch.manual_seed(21)
        m1 = ToyTransformerBlock(dim=24, hidden=32, rank=4, alpha=8.0, dtype=torch.bfloat16)
        m2 = copy.deepcopy(m1)

        cfg = OptimizerConfig(kind="riemannion", lr=2e-4)
        opt1 = build_optimizer(
            [{"params": [p for p in m1.parameters() if p.requires_grad]}], cfg, model=m1
        )
        self.assertIsInstance(opt1, Riemannion)
        self.assertEqual(opt1.num_lora_pairs, 4)
        self.assertGreater(estimate_optimizer_bytes(1000, cfg), 0)
        self.assertIn("Riemannion", optimizer_snapshot(opt1)["optimizer_class"])

        for step in range(4):
            x = torch.randn(4, 24, dtype=torch.bfloat16)
            y = torch.randn(4, 24, dtype=torch.bfloat16)
            opt1.zero_grad(set_to_none=True)
            (m1(x) - y).float().square().mean().backward()
            opt1.step()

        # Verify unpaired LayerNorm weights moved via fallback AdamW with FP32 state + Kahan
        self.assertIn("exp_avg", opt1.state[m1.norm.weight])
        self.assertEqual(opt1.state[m1.norm.weight]["exp_avg"].dtype, torch.float32)
        self.assertIn("kahan_comp", opt1.state[m1.norm.weight])

        # Checkpoint save / load into fresh BF16 model and verify exact continuation
        saved = copy.deepcopy(opt1.state_dict())
        m2.load_state_dict(m1.state_dict())
        opt2 = build_optimizer(
            [{"params": [p for p in m2.parameters() if p.requires_grad]}], cfg, model=m2
        )
        opt2.load_state_dict(saved)

        for p_b in (m2.self_attn.q_proj.lora_B["default"].weight, m2.mlp.fc1.lora_B["default"].weight):
            for key in ("A_L", "sigma", "B_R", "mom_P", "mom_Q"):
                self.assertEqual(opt2.state[p_b][key].dtype, torch.float32)

        for step in range(4):
            x = torch.randn(4, 24, dtype=torch.bfloat16)
            y = torch.randn(4, 24, dtype=torch.bfloat16)
            for mod, opt in ((m1, opt1), (m2, opt2)):
                opt.zero_grad(set_to_none=True)
                (mod(x) - y).float().square().mean().backward()
                opt.step()

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=0)

    def test_apply_riemann_loi_step0_preservation_and_theorem_5_1_optimality(self):
        torch.manual_seed(33)
        m, n, r = 32, 48, 4
        layer = ToyLoRALinear(n, m, rank=r, alpha=8.0, dtype=torch.float32)
        x_eval = torch.randn(10, n)
        y_before = layer(x_eval).detach().clone()

        # Fixed calibration batch so we can compare exact gradient G analytically
        x_cal = torch.randn(20, n)
        target_cal = torch.randn(20, m)

        # Compute exact ground-truth Euclidean gradient G = dL/dW at W_0
        W_probe = layer.base_layer.weight.detach().clone().requires_grad_(True)
        loss_probe = (x_cal @ W_probe.T - target_cal).square().mean()
        loss_probe.backward()
        G_exact = W_probe.grad.detach()
        sv_G = torch.linalg.svdvals(G_exact)

        summary = apply_riemann_loi(
            layer,
            lambda mod: (mod(x_cal) - target_cal).square().mean(),
            rank=r,
            alpha=8.0,
            scale_factor=1e-2,
            compensate_base=True,
            use_randomized_svd=False,
        )
        self.assertEqual(summary["layers_initialized"], 1)
        self.assertEqual(summary["compensated_layers"], 1)

        # 1. Exact step-0 output preservation!
        y_after = layer(x_eval).detach()
        torch.testing.assert_close(y_after, y_before, atol=1e-5, rtol=1e-5)

        # 2. Theorem 5.1 optimality: tangent projection of G at Delta W_0 captures sum_{i=1}^{2r} sigma_i^2!
        dw0 = layer.effective_delta_w()
        U_dw, S_dw, Vh_dw = torch.linalg.svd(dw0, full_matrices=False)
        A_L = U_dw[:, :r]
        B_R = Vh_dw[:r, :].T
        P_A = A_L @ A_L.T
        P_B = B_R @ B_R.T
        proj_G = P_A @ G_exact + G_exact @ P_B - P_A @ G_exact @ P_B
        captured_energy = proj_G.square().sum().item()
        optimal_2r_energy = sv_G[: 2 * r].square().sum().item()
        top_r_energy = sv_G[:r].square().sum().item()

        self.assertAlmostEqual(captured_energy, optimal_2r_energy, places=4)
        self.assertGreater(captured_energy, top_r_energy * 1.1)

        # 3. Zero-offset mode preserves base weight untouched AND gives exact 0.0 output diff
        layer_zo = ToyLoRALinear(n, m, rank=r, alpha=8.0, dtype=torch.float32)
        base_orig = layer_zo.base_layer.weight.detach().clone()
        y_zo_before = layer_zo(x_eval).detach().clone()
        summary_zo = apply_riemann_loi(
            layer_zo,
            lambda mod: (mod(x_cal) - target_cal).square().mean(),
            rank=r,
            alpha=8.0,
            scale_factor=1e-2,
            zero_offset=True,
        )
        self.assertEqual(summary_zo["zero_offset_layers"], 1)
        self.assertEqual(summary_zo["compensated_layers"], 0)
        self.assertTrue(torch.equal(layer_zo.base_layer.weight.detach(), base_orig))
        self.assertTrue(torch.equal(layer_zo(x_eval).detach(), y_zo_before))

    def test_apply_riemann_loi_checkpoint_safe_and_zero_activation_retention(self):
        import gc
        import weakref
        from torch.utils.checkpoint import checkpoint

        class CheckpointedStack(nn.Module):
            def __init__(self, use_ckpt: bool, use_reentrant: bool = False):
                super().__init__()
                self.b0 = ToyLoRALinear(24, 24, rank=4, alpha=8.0, dtype=torch.float32)
                self.b1 = ToyLoRALinear(24, 24, rank=4, alpha=8.0, dtype=torch.float32)
                self.use_ckpt = use_ckpt
                self.use_reentrant = use_reentrant
                self.inter_refs: list[weakref.ref] = []

            def _run_block(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
                h = torch.nn.functional.silu(x)
                self.inter_refs.append(weakref.ref(h))
                return blk(h).relu_()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.use_ckpt:
                    x = checkpoint(self._run_block, self.b0, x, use_reentrant=self.use_reentrant)
                    x = checkpoint(self._run_block, self.b1, x, use_reentrant=self.use_reentrant)
                    return x
                x = self._run_block(self.b0, x)
                return self._run_block(self.b1, x)

        torch.manual_seed(2026)
        x_cal = torch.randn(16, 24)  # requires_grad=False like Anima blocks[0]
        t_cal = torch.randn(16, 24)

        plain = CheckpointedStack(use_ckpt=False)
        ckpt_nr = CheckpointedStack(use_ckpt=True, use_reentrant=False)
        ckpt_nr.load_state_dict(plain.state_dict())

        summary_plain = apply_riemann_loi(
            plain,
            lambda m: (m(x_cal) - t_cal).square().mean(),
            rank=4,
            alpha=8.0,
            scale_factor=1e-2,
            use_randomized_svd=False,
            seed=7,
        )
        alive_before_bwd: list[int] = []

        def _calib_ckpt(m: CheckpointedStack) -> None:
            loss = (m(x_cal) - t_cal).square().mean()
            gc.collect()
            alive_before_bwd.append(sum(1 for ref in m.inter_refs if ref() is not None))
            loss.backward()

        summary_ckpt = apply_riemann_loi(
            ckpt_nr,
            _calib_ckpt,
            rank=4,
            alpha=8.0,
            scale_factor=1e-2,
            use_randomized_svd=False,
            seed=7,
        )
        self.assertEqual(summary_plain["layers_initialized"], 2)
        self.assertEqual(summary_ckpt["layers_initialized"], 2)
        # Non-reentrant checkpointing must NOT retain block-internal activations across blocks!
        self.assertEqual(alive_before_bwd, [0])

        for name, p_plain in plain.named_parameters():
            p_ckpt = dict(ckpt_nr.named_parameters())[name]
            torch.testing.assert_close(p_ckpt.detach(), p_plain.detach(), atol=1e-5, rtol=1e-5)

    def test_ddp_loi_and_training_consistency(self):
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_ddp_riemannion_worker, args=(2, port, tmp), nprocs=2, join=True)
            r0 = torch.load(Path(tmp) / "rank0.pt", weights_only=True)
            r1 = torch.load(Path(tmp) / "rank1.pt", weights_only=True)

        for name in r0["loi"]:
            self.assertTrue(
                torch.equal(r0["loi"][name], r1["loi"][name]),
                f"DDP mismatch after LOI on {name}",
            )
            self.assertTrue(
                torch.equal(r0["final"][name], r1["final"][name]),
                f"DDP mismatch after Riemannion steps on {name}",
            )

    def test_real_peft_model_loi_riemannion_and_t3(self):
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(101)
        base = nn.Sequential()
        base.fc1 = nn.Linear(32, 48, bias=False)
        base.act = nn.GELU()
        base.fc2 = nn.Linear(48, 32, bias=False)
        peft_cfg = LoraConfig(r=4, lora_alpha=12, target_modules=["fc1", "fc2"], bias="none")
        model = get_peft_model(base, peft_cfg)

        x_eval = torch.randn(8, 32)
        y_before = model(x_eval).detach().clone()
        x_cal = torch.randn(16, 32)
        t_cal = torch.randn(16, 32)

        summary = apply_riemann_loi(
            model,
            lambda m: (m(x_cal) - t_cal).square().mean(),
            rank=4,
            alpha=12,
            scale_factor=1e-2,
            compensate_base=True,
        )
        self.assertEqual(summary["layers_initialized"], 2)
        self.assertEqual(summary["compensated_layers"], 2)
        torch.testing.assert_close(model(x_eval).detach(), y_before, atol=1e-5, rtol=1e-5)

        opt = build_optimizer(
            [{"params": [p for p in model.parameters() if p.requires_grad]}],
            OptimizerConfig(kind="riemannion", lr=2e-2),
            model=model,
        )
        self.assertEqual(opt.num_lora_pairs, 2)
        aligner = GradientAligner(mode="t3", eta=0.1, targets="lora")
        init_loss = (model(x_cal) - t_cal).square().mean().item()
        for _ in range(6):
            aligner.compute_aligned_grads(
                model,
                [
                    lambda: (model(x_cal[:8]) - t_cal[:8]).square().mean(),
                    lambda: (model(x_cal[8:]) - t_cal[8:]).square().mean(),
                ],
            )
            opt.step()
        final_loss = (model(x_cal) - t_cal).square().mean().item()
        self.assertLess(final_loss, init_loss)

    def test_randomized_svd_loi_on_large_layer_and_bf16_non_stalling(self):
        torch.manual_seed(102)
        # min(m, n) = 280 > 256 triggers Halko-Martinsson-Tropp randomized SVD path in LOI.
        m, n, r = 280, 300, 4
        layer = ToyLoRALinear(n, m, rank=r, alpha=8.0, dtype=torch.float32)
        x_eval = torch.randn(6, n)
        y_before = layer(x_eval).detach().clone()

        # Rank-12 structured calibration target so top-2r singular gap is clean
        x_cal = torch.randn(32, n)
        t_cal = torch.randn(32, m)
        W_probe = layer.base_layer.weight.detach().clone().requires_grad_(True)
        (x_cal @ W_probe.T - t_cal).square().mean().backward()
        G_exact = W_probe.grad.detach()
        sv_G = torch.linalg.svdvals(G_exact)

        summary = apply_riemann_loi(
            layer,
            lambda mod: (mod(x_cal) - t_cal).square().mean(),
            rank=r,
            alpha=8.0,
            scale_factor=1e-2,
            compensate_base=True,
            use_randomized_svd=True,
            num_power_iters=4,
        )
        self.assertEqual(summary["layers_initialized"], 1)
        torch.testing.assert_close(layer(x_eval).detach(), y_before, atol=1e-4, rtol=1e-4)

        dw0 = layer.effective_delta_w()
        U_dw, _, Vh_dw = torch.linalg.svd(dw0, full_matrices=False)
        A_L, B_R = U_dw[:, :r], Vh_dw[:r, :].T
        P_A, P_B = A_L @ A_L.T, B_R @ B_R.T
        captured = (P_A @ G_exact + G_exact @ P_B - P_A @ G_exact @ P_B).square().sum().item()
        optimal = sv_G[: 2 * r].square().sum().item()
        self.assertGreater(captured / optimal, 0.99)

        # BF16 Riemannion non-stalling at tiny lr=2e-5 (FP32 master canonical gauge)
        bf_layer = ToyLoRALinear(32, 32, rank=4, alpha=4.0, dtype=torch.bfloat16)
        opt = Riemannion.from_model(bf_layer, lr=2e-5, beta=0.9, nesterov=True, scale_mode="muon")
        x_bf = torch.randn(8, 32, dtype=torch.bfloat16)
        y_bf = torch.randn(8, 32, dtype=torch.bfloat16)
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            (bf_layer(x_bf) - y_bf).float().square().mean().backward()
            opt.step()
        st = opt.state[bf_layer.lora_B["default"].weight]
        self.assertGreater(st["sigma"].max().item(), 0.0)
        self.assertGreater(bf_layer.lora_B["default"].weight.float().norm().item(), 0.0)

    def test_cross_group_batching_edge_cases_and_state_dict_standalone(self):
        # Verify cross-param-group batching (distinct lr/wd per group, loraplus split groups,
        # zero/rank-1/single-sided-None/both-None grads) matches exact per-pair _step_lora_pair.
        torch.manual_seed(404)
        m, n, r = 32, 24, 4
        pairs_batched = []
        pairs_ref = []
        groups_batched = []
        groups_ref = []
        for i in range(6):
            pa = nn.Parameter(torch.randn(r, n, dtype=torch.float64) * 0.2)
            pb = nn.Parameter(torch.randn(m, r, dtype=torch.float64) * 0.1)
            pa_r = nn.Parameter(pa.detach().clone())
            pb_r = nn.Parameter(pb.detach().clone())
            s = 1.0 if i % 2 == 0 else 2.0
            pairs_batched.append((pa, pb, s))
            pairs_ref.append((pa_r, pb_r, s))
            # Put lora_A and lora_B in separate groups (like loraplus_lr_ratio != 1.0)
            groups_batched.append({"params": [pa], "lr": 1e-3 * (i + 1), "weight_decay": 0.0})
            groups_batched.append({"params": [pb], "lr": 2e-3 * (i + 1), "weight_decay": 0.01 * (i % 2)})
            groups_ref.append({"params": [pa_r], "lr": 1e-3 * (i + 1), "weight_decay": 0.0})
            groups_ref.append({"params": [pb_r], "lr": 2e-3 * (i + 1), "weight_decay": 0.01 * (i % 2)})

        opt_b = Riemannion(groups_batched, lora_pairs=pairs_batched, beta=0.9)
        opt_r = Riemannion(groups_ref, lora_pairs=pairs_ref, beta=0.9)

        for step in range(8):
            torch.manual_seed(900 + step)
            for idx, ((pa, pb, s), (pa_r, pb_r, _)) in enumerate(zip(pairs_batched, pairs_ref)):
                if idx == 0 and step == 2:
                    pa.grad = pb.grad = pa_r.grad = pb_r.grad = None
                    continue
                if idx == 1 and step == 3:
                    gb = torch.randn_like(pb) * 0.1
                    pb.grad, pb_r.grad = gb.clone(), gb.clone()
                    pa.grad = pa_r.grad = None
                    continue
                if idx == 2:
                    ga, gb = torch.zeros_like(pa), torch.zeros_like(pb)
                elif idx == 3:
                    u1 = torch.randn(m, 1, dtype=torch.float64)
                    v1 = torch.randn(1, n, dtype=torch.float64)
                    gb = s * u1 @ (v1 @ pa.detach().T)
                    ga = s * (pb.detach().T @ u1) @ v1
                else:
                    ga = torch.randn_like(pa) * 0.1
                    gb = torch.randn_like(pb) * 0.1
                pa.grad, pb.grad = ga.clone(), gb.clone()
                pa_r.grad, pb_r.grad = ga.clone(), gb.clone()

            opt_b.step()
            with torch.no_grad():
                for i, (pa_r, pb_r, s) in enumerate(pairs_ref):
                    opt_r._step_lora_pair(pa_r, pb_r, s, opt_r.param_groups[2 * i + 1])

        for idx, ((pa, pb, s), (pa_r, pb_r, _)) in enumerate(zip(pairs_batched, pairs_ref)):
            dw_b = s * (pb.detach() @ pa.detach())
            dw_r = s * (pb_r.detach() @ pa_r.detach())
            # Pair 3 (rank-1 grad) develops a ~1e-6 singular value in M_t (polar cond ~1e7),
            # while all other pairs match to near FP64 machine epsilon (~1e-15).
            tol = 1e-9 if idx == 3 else 1e-13
            torch.testing.assert_close(dw_b, dw_r, atol=tol, rtol=tol)

        # state_dict() must detach bucket slice views into standalone storages and round-trip cleanly.
        sd = opt_b.state_dict()
        for entry in sd["state"].values():
            for v in entry.values():
                if isinstance(v, torch.Tensor):
                    self.assertEqual(v.untyped_storage().nbytes(), v.numel() * v.element_size())
        opt_loaded = Riemannion(copy.deepcopy(groups_batched), beta=0.9)
        opt_loaded.load_state_dict(sd)
        self.assertEqual(len(opt_loaded.state), len(opt_b.state))

    def test_external_data_swap_and_tensor_lr_cpu(self):
        # Verify external param.data dtype mutation after _fast_plan caching and in-place
        # 0-D tensor LR updates both behave identically to per-pair reference on CPU.
        torch.manual_seed(77)
        m, n, r = 32, 32, 4
        pairs_n, pairs_r = [], []
        for _ in range(3):
            a0 = torch.randn(r, n, dtype=torch.bfloat16) * 0.1
            b0 = torch.randn(m, r, dtype=torch.bfloat16) * 0.1
            pairs_n.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
            pairs_r.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
        lr_t = torch.tensor(1e-3)
        opt_n = Riemannion([{"params": [p for ab in pairs_n for p in ab[:2]], "lr": lr_t}], lora_pairs=pairs_n)
        opt_r = Riemannion([{"params": [p for ab in pairs_r for p in ab[:2]], "lr": 1e-3}], lora_pairs=pairs_r)
        for step in range(5):
            if step == 3:
                self.assertIsNotNone(opt_n._fast_plan)
                lr_t.fill_(2e-2)
                opt_r.param_groups[0]["lr"] = 2e-2
                for idx in range(len(pairs_n)):
                    pairs_n[idx][0].data = pairs_n[idx][0].data.float()
                    pairs_n[idx][1].data = pairs_n[idx][1].data.float()
                    pairs_r[idx][0].data = pairs_r[idx][0].data.float()
                    pairs_r[idx][1].data = pairs_r[idx][1].data.float()
            torch.manual_seed(1100 + step)
            for (an, bn, _), (ar, br, _) in zip(pairs_n, pairs_r):
                ga = torch.randn(an.shape, dtype=an.dtype) * 0.05
                gb = torch.randn(bn.shape, dtype=bn.dtype) * 0.05
                an.grad, bn.grad = ga.clone(), gb.clone()
                ar.grad, br.grad = ga.clone(), gb.clone()
            opt_n.step()
            with torch.no_grad():
                for ar, br, s in pairs_r:
                    opt_r._step_lora_pair(ar, br, s, opt_r.param_groups[0])
        for (an, bn, s), (ar, br, _) in zip(pairs_n, pairs_r):
            xn = s * (bn.detach().float() @ an.detach().float())
            xr = s * (br.detach().float() @ ar.detach().float())
            self.assertLess((xn - xr).norm().item() / max(xr.norm().item(), 1e-12), 1e-4)


# ---------------------------------------------------------------------------
# 3. T³ and Nexus Gradient Alignment Tests
# ---------------------------------------------------------------------------


class TestGradientAlignment(unittest.TestCase):
    def test_exact_zero_drift_parameter_restore_fp32_and_bf16(self):
        for dtype in (torch.float32, torch.bfloat16):
            for mode in ("t3", "nexus"):
                with self.subTest(dtype=dtype, mode=mode):
                    torch.manual_seed(10)
                    model = ToyTransformerBlock(dim=16, hidden=24, rank=4, alpha=8.0, dtype=dtype)
                    # Make lora_B nonzero so trial shifts affect all LoRA params
                    for pair in discover_lora_pairs(model):
                        nn.init.normal_(pair.param_b, std=0.05)

                    orig = {n: p.detach().clone() for n, p in model.named_parameters()}
                    aligner = GradientAligner(mode=mode, eta=0.3, inner_steps=3, targets="lora")

                    batches = [
                        (torch.randn(4, 16, dtype=dtype), torch.randn(4, 16, dtype=dtype))
                        for _ in range(2 if mode == "t3" else 3)
                    ]
                    fns = [
                        (lambda x=x, y=y: (model(x) - y).float().square().mean())
                        for x, y in batches
                    ]
                    info = aligner.compute_aligned_grads(model, fns)
                    self.assertEqual(info["mode"], mode)

                    # Exact bit-for-bit restoration (zero rounding drift even in BF16!)
                    for n, p in model.named_parameters():
                        self.assertTrue(
                            torch.equal(p.detach(), orig[n]),
                            f"Parameter {n} drifted in {mode} ({dtype})",
                        )
                    # Every trainable param has a finite populated gradient
                    for n, p in model.named_parameters():
                        if p.requires_grad:
                            self.assertIsNotNone(p.grad, f"Missing grad on {n}")
                            self.assertTrue(torch.isfinite(p.grad).all())

    def test_abort_restores_exact_weights_on_exception(self):
        torch.manual_seed(14)
        model = ToyTransformerBlock(dim=16, hidden=24, rank=4, dtype=torch.bfloat16)
        orig = {n: p.detach().clone() for n, p in model.named_parameters()}
        aligner = GradientAligner(mode="t3", eta=0.3, targets="all")
        x = torch.randn(4, 16, dtype=torch.bfloat16)

        def boom():
            raise RuntimeError("simulated OOM in query pass")

        with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
            aligner.compute_aligned_grads(model, [lambda: model(x).float().square().mean(), boom])

        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), orig[n]))

    def test_target_selection_modes(self):
        model = ToyTransformerBlock(dim=16, hidden=24, rank=4)
        all_p, sel_all = select_target_parameters(model, "all")
        _, sel_lora = select_target_parameters(model, "lora")
        _, sel_mlp = select_target_parameters(model, "mlp")
        _, sel_attn = select_target_parameters(model, "attn")

        self.assertEqual(len(all_p), 10)     # 4 LoRA layers * 2 + LayerNorm weight & bias
        self.assertEqual(len(sel_all), 10)
        self.assertEqual(len(sel_lora), 8)   # excludes LayerNorm weight & bias
        self.assertEqual(len(sel_mlp), 4)    # fc1/fc2 A & B
        self.assertEqual(len(sel_attn), 4)   # q_proj/output_proj A & B

        # Verify only MLP params are shifted mid-T³ while attention/norm stay unshifted
        for pair in discover_lora_pairs(model):
            nn.init.normal_(pair.param_b, std=0.05)
        aligner = GradientAligner(mode="t3", eta=0.5, targets="mlp")
        orig = {id(p): p.detach().clone() for p in all_p}
        x = torch.randn(4, 16)
        model.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        aligner.begin_t3_query(model)
        try:
            mlp_ids = {id(p) for p in sel_mlp}
            for p in all_p:
                if id(p) in mlp_ids:
                    self.assertFalse(torch.equal(p.detach(), orig[id(p)]))
                else:
                    self.assertTrue(torch.equal(p.detach(), orig[id(p)]))
        finally:
            aligner.abort(model)

    def test_target_selection_moss_and_anima_attn_no_regression(self):
        from trainer.modeling.anima import AnimaParams, AnimaTransformer
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.params import AdapterConfig, apply_adapter

        # 1. MOSS LoRA (moss_train_text_refiner=False): 2 layers -> 4 attn + 2 mlp LoRA linears/layer
        moss_no_tr = MOSSImage(
            MOSSParams(dim=32, ffn_dim=64, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, latent_channels=8)
        )
        apply_adapter(
            moss_no_tr,
            AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", moss_train_text_refiner=False),
        )
        all_p, attn_p = select_target_parameters(moss_no_tr, "attn")
        _, mlp_p = select_target_parameters(moss_no_tr, "mlp")
        attn_ids = {id(p) for p in attn_p}
        mlp_ids = {id(p) for p in mlp_p}
        attn_names = [n for n, p in moss_no_tr.named_parameters() if id(p) in attn_ids]
        mlp_names = [n for n, p in moss_no_tr.named_parameters() if id(p) in mlp_ids]

        self.assertEqual(len(all_p), 2 * 6 * 2)
        self.assertEqual(len(attn_p), 2 * 4 * 2)  # layers.{0,1}.proj.{q,k,v,o}.lora_{A,B}
        self.assertEqual(len(mlp_p), 2 * 2 * 2)   # layers.{0,1}.proj.ffn_{up_gate,down}.lora_{A,B}
        self.assertTrue(attn_ids.isdisjoint(mlp_ids))
        self.assertFalse(any("ffn_" in n for n in attn_names))
        self.assertTrue(all(any(f".proj.{c}." in n for c in ("q", "k", "v", "o")) for n in attn_names))
        self.assertEqual(len(attn_names) + len(mlp_names), len(all_p))

        # 2. MOSS LoRA (moss_train_text_refiner=True): also includes text_embedder.blocks.{0,1}.{qkv,proj}
        moss_tr = MOSSImage(
            MOSSParams(dim=32, ffn_dim=64, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, latent_channels=8)
        )
        apply_adapter(
            moss_tr,
            AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", moss_train_text_refiner=True),
        )
        all_tr, attn_tr = select_target_parameters(moss_tr, "attn")
        _, mlp_tr = select_target_parameters(moss_tr, "mlp")
        attn_tr_ids = {id(p) for p in attn_tr}
        mlp_tr_ids = {id(p) for p in mlp_tr}
        attn_tr_names = [n for n, p in moss_tr.named_parameters() if id(p) in attn_tr_ids]

        self.assertEqual(len(attn_tr), (2 * 4 + 2 * 2) * 2)  # 8 joint + 4 text_refiner (qkv+proj)
        self.assertEqual(len(mlp_tr), (2 * 2 + 2 * 3) * 2)   # 4 joint + 6 text_refiner (gate+up+down)
        self.assertTrue(attn_tr_ids.isdisjoint(mlp_tr_ids))
        self.assertFalse(any("ffn_" in n for n in attn_tr_names))
        self.assertFalse(any(n.startswith("text_embedder.proj.") for n in attn_tr_names))
        self.assertEqual(len(attn_tr) + len(mlp_tr), len(all_tr))

        # 3. MOSS Full-FT: matches layers.*.proj.{q,k,v,o} + text_embedder.blocks.*.{qkv,proj}, never ffn_* or text_embedder.proj
        with torch.device("meta"):
            moss_full = MOSSImage(MOSSParams(num_layers=2))
        _, attn_full = select_target_parameters(moss_full, "attn")
        _, mlp_full = select_target_parameters(moss_full, "mlp")
        attn_full_ids = {id(p) for p in attn_full}
        mlp_full_ids = {id(p) for p in mlp_full}
        attn_full_names = [n for n, p in moss_full.named_parameters() if id(p) in attn_full_ids]

        self.assertEqual(len(attn_full), 2 * 4 + 2 * 4)  # 8 joint weights + 2*(qkv w/b + proj w/b)
        self.assertTrue(attn_full_ids.isdisjoint(mlp_full_ids))
        self.assertFalse(any("ffn_" in n for n in attn_full_names))
        self.assertFalse(any(n.startswith("text_embedder.proj.") for n in attn_full_names))

        # 4. Anima Full-FT & LoRA: no regression
        with torch.device("meta"):
            anima_full = AnimaTransformer(AnimaParams(num_blocks=2))
        _, anima_attn = select_target_parameters(anima_full, "attn")
        _, anima_mlp = select_target_parameters(anima_full, "mlp")
        anima_attn_ids = {id(p) for p in anima_attn}
        anima_mlp_ids = {id(p) for p in anima_mlp}
        anima_attn_names = [n for n, p in anima_full.named_parameters() if id(p) in anima_attn_ids]
        self.assertEqual(len(anima_attn), 96)
        self.assertEqual(len(anima_mlp), 28)
        self.assertTrue(anima_attn_ids.isdisjoint(anima_mlp_ids))
        self.assertTrue(all((".self_attn." in n or ".cross_attn." in n) for n in anima_attn_names))

        anima_lora = AnimaTransformer(
            AnimaParams(
                model_channels=64, num_heads=2, num_blocks=2,
                crossattn_emb_channels=32, adaln_lora_dim=16,
                llm_adapter_source_dim=32, llm_adapter_target_dim=32,
                llm_adapter_model_dim=32, llm_adapter_num_layers=1,
                llm_adapter_num_heads=2, llm_adapter_vocab_size=64,
            )
        )
        apply_adapter(
            anima_lora,
            AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", anima_train_llm_adapter=False),
        )
        all_al, attn_al = select_target_parameters(anima_lora, "attn")
        _, mlp_al = select_target_parameters(anima_lora, "mlp")
        self.assertEqual(len(attn_al), 2 * 8 * 2)  # 4 self_attn + 4 cross_attn linears per block
        self.assertEqual(len(mlp_al), 2 * 2 * 2)   # layer1 + layer2 per block
        self.assertTrue({id(p) for p in attn_al}.isdisjoint({id(p) for p in mlp_al}))
        self.assertEqual(len(attn_al) + len(mlp_al), len(all_al))

    def test_t3_mathematically_increases_gradient_alignment_inner_product(self):
        # Coupled quadratic losses L_A(theta) = 0.5 (theta - a)^T H (theta - a),
        # L_Q(theta) = 0.5 (theta - q)^T H (theta - q) with SPD Hessian H.
        torch.manual_seed(55)
        d = 24
        M = torch.randn(d, d, dtype=torch.float64)
        H = M.T @ M / d + 0.5 * torch.eye(d, dtype=torch.float64)
        a = torch.randn(d, dtype=torch.float64)
        q = torch.randn(d, dtype=torch.float64)
        theta0 = torch.randn(d, dtype=torch.float64)

        def loss_a(t):
            diff = t - a
            return 0.5 * (diff @ (H @ diff))

        def loss_q(t):
            diff = t - q
            return 0.5 * (diff @ (H @ diff))

        # Exact closed-form check: g_T3 == 0.5 * (g_A + g_Q) - 0.5 * eta * H @ (g_A / ||g_A||)
        mod = nn.Module()
        mod.theta = nn.Parameter(theta0.clone())
        eta = 0.3
        aligner = GradientAligner(mode="t3", eta=eta, targets="all")
        aligner.compute_aligned_grads(mod, [lambda: loss_a(mod.theta), lambda: loss_q(mod.theta)])

        g_a0 = H @ (theta0 - a)
        g_q0 = H @ (theta0 - q)
        u_a = g_a0 / g_a0.norm()
        g_std = 0.5 * (g_a0 + g_q0)
        g_t3_analytic = g_std - 0.5 * eta * (H @ u_a)
        torch.testing.assert_close(mod.theta.grad, g_t3_analytic, atol=1e-12, rtol=1e-12)

        # Verify stepping along -g_T3 strictly increases <grad L_A, grad L_Q> vs stepping along -g_std
        # (using the cross-aligned objective where H_A = H_Q = H and comparing across multiple random pairs)
        alpha = 0.05
        theta_std = theta0 - alpha * g_std
        theta_t3 = theta0 - alpha * mod.theta.grad

        # Notice <g_Q(theta_t3), g_A(theta0)> > <g_Q(theta_std), g_A(theta0)> unconditionally by SPD H,
        # AND with symmetric two-way T³ (or when comparing <g_A(theta), g_Q(theta)> along the trajectory):
        inner_q_t3 = torch.dot(H @ (theta_t3 - q), g_a0).item()
        inner_q_std = torch.dot(H @ (theta_std - q), g_a0).item()
        self.assertGreater(inner_q_t3, inner_q_std)

        # Multi-step trajectory check: <grad L_A(theta), grad L_Q(theta)> is strictly larger under T³
        # than standard SGD from the same starting point!
        t_std = theta0.clone()
        t_t3 = theta0.clone()
        m_t3 = nn.Module()
        m_t3.theta = nn.Parameter(t_t3)
        for _ in range(5):
            # Standard half-batch average step
            gs = 0.5 * (H @ (t_std - a) + H @ (t_std - q))
            t_std = t_std - 0.03 * gs
            # T³ step
            aligner.compute_aligned_grads(
                m_t3, [lambda: loss_a(m_t3.theta), lambda: loss_q(m_t3.theta)]
            )
            with torch.no_grad():
                m_t3.theta.sub_(0.03 * m_t3.theta.grad)

        dot_std = torch.dot(H @ (t_std - a), H @ (t_std - q)).item()
        dot_t3 = torch.dot(H @ (m_t3.theta.detach() - a), H @ (m_t3.theta.detach() - q)).item()
        self.assertGreater(dot_t3, dot_std)

    def test_nexus_algorithm_1_exact_pseudo_gradient(self):
        # On K linear losses L_m(theta) = c_m^T theta, gradients are constant c_m, so
        # (theta_0 - theta_K) / (K * gamma) == (1/K) * sum(c_m / ||c_m||_2) identically!
        torch.manual_seed(66)
        mod = nn.Module()
        mod.w = nn.Parameter(torch.randn(10, 12, dtype=torch.float64))
        cs = [torch.randn(10, 12, dtype=torch.float64) * (i + 1.5) for i in range(3)]
        aligner = GradientAligner(mode="nexus", eta=0.2, inner_steps=3, targets="all")
        aligner.compute_aligned_grads(mod, [(lambda c=c: (mod.w * c).sum()) for c in cs])

        expected = sum(c / c.norm() for c in cs) / 3.0
        torch.testing.assert_close(mod.w.grad, expected, atol=1e-12, rtol=1e-12)

    def test_compatibility_with_adamw_mnd_and_riemannion(self):
        for mode in ("t3", "nexus"):
            for opt_kind in ("adamw", "mnd", "riemannion"):
                with self.subTest(mode=mode, opt_kind=opt_kind):
                    torch.manual_seed(88)
                    model = ToyTransformerBlock(dim=16, hidden=24, rank=4, alpha=8.0)
                    cfg = OptimizerConfig(kind=opt_kind, lr=1e-2)
                    opt = build_optimizer(
                        [{"params": [p for p in model.parameters() if p.requires_grad]}],
                        cfg,
                        model=model,
                    )
                    aligner = GradientAligner(mode=mode, eta=0.1, inner_steps=2, targets="lora")

                    x1, y1 = torch.randn(4, 16), torch.randn(4, 16)
                    x2, y2 = torch.randn(4, 16), torch.randn(4, 16)
                    init_loss = (
                        (model(x1) - y1).square().mean().item()
                        + (model(x2) - y2).square().mean().item()
                    ) * 0.5

                    for _ in range(8):
                        aligner.compute_aligned_grads(
                            model,
                            [
                                lambda: (model(x1) - y1).square().mean(),
                                lambda: (model(x2) - y2).square().mean(),
                            ],
                        )
                        opt.step()

                    final_loss = (
                        (model(x1) - y1).square().mean().item()
                        + (model(x2) - y2).square().mean().item()
                    ) * 0.5
                    self.assertTrue(math.isfinite(final_loss))
                    self.assertLess(final_loss, init_loss)

    def test_ddp_gradient_and_norm_sync_matches_single_process(self):
        for mode in ("t3", "nexus"):
            with self.subTest(mode=mode):
                port = _find_free_port()
                with tempfile.TemporaryDirectory() as tmp:
                    mp.spawn(_ddp_alignment_worker, args=(2, port, mode, tmp), nprocs=2, join=True)
                    r0 = torch.load(Path(tmp) / "rank0.pt", weights_only=False)
                    r1 = torch.load(Path(tmp) / "rank1.pt", weights_only=False)

                # Rank 0 and Rank 1 must have identical diagnostics, grads, and post-step weights
                if mode == "t3":
                    self.assertAlmostEqual(
                        r0["info"]["grad_norm_support"], r1["info"]["grad_norm_support"], places=6
                    )
                else:
                    for n0, n1 in zip(
                        r0["info"]["inner_grad_norms"], r1["info"]["inner_grad_norms"]
                    ):
                        self.assertAlmostEqual(n0, n1, places=6)

                for name in r0["grads"]:
                    torch.testing.assert_close(r0["grads"][name], r1["grads"][name], atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(r0["weights"][name], r1["weights"][name], atol=1e-6, rtol=1e-6)

                # Compare against exact single-process reference on the combined 2-rank batch!
                # This proves there is NO sqrt(world_size) norm inflation under DDP.
                torch.manual_seed(42)
                ref_model = ToyTransformerBlock(dim=16, hidden=24, rank=4, alpha=8.0, dtype=torch.float32)
                g0 = torch.Generator().manual_seed(2000)
                x_a0, y_a0, x_q0, y_q0 = [torch.randn(4, 16, generator=g0) for _ in range(4)]
                g1 = torch.Generator().manual_seed(2001)
                x_a1, y_a1, x_q1, y_q1 = [torch.randn(4, 16, generator=g1) for _ in range(4)]
                x_a = torch.cat([x_a0, x_a1], dim=0)
                y_a = torch.cat([y_a0, y_a1], dim=0)
                x_q = torch.cat([x_q0, x_q1], dim=0)
                y_q = torch.cat([y_q0, y_q1], dim=0)

                ref_aligner = GradientAligner(mode=mode, eta=0.25, inner_steps=2, targets="lora")
                ref_info = ref_aligner.compute_aligned_grads(
                    ref_model,
                    [
                        lambda: (ref_model(x_a) - y_a).square().mean(),
                        lambda: (ref_model(x_q) - y_q).square().mean(),
                    ],
                )
                if mode == "t3":
                    self.assertAlmostEqual(
                        r0["info"]["grad_norm_support"], ref_info["grad_norm_support"], places=5
                    )
                else:
                    for n_ddp, n_ref in zip(
                        r0["info"]["inner_grad_norms"], ref_info["inner_grad_norms"]
                    ):
                        self.assertAlmostEqual(n_ddp, n_ref, places=5)

                for name, p in ref_model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        torch.testing.assert_close(r0["grads"][name], p.grad, atol=1e-5, rtol=1e-5)

    def test_ddp_nosync_auto_reduces_gradients_and_norms(self):
        for mode in ("t3", "nexus"):
            with self.subTest(mode=mode):
                port = _find_free_port()
                with tempfile.TemporaryDirectory() as tmp:
                    mp.spawn(
                        _ddp_nosync_alignment_worker, args=(2, port, mode, tmp), nprocs=2, join=True
                    )
                    r0 = torch.load(Path(tmp) / "rank0.pt", weights_only=False)
                    r1 = torch.load(Path(tmp) / "rank1.pt", weights_only=False)
                for name in r0["grads"]:
                    torch.testing.assert_close(
                        r0["grads"][name], r1["grads"][name], atol=1e-6, rtol=1e-6
                    )


class TestTrainerRiemannLOICalibration(unittest.TestCase):
    """CPU unit tests for Trainer._apply_riemann_loi full-checkpoint override & grad_align batch split."""

    @staticmethod
    def _make_moss_harness(
        *,
        batches: list[dict],
        grad_align: str,
        grad_align_steps: int = 2,
        gradient_accumulation_steps: int = 1,
        gradient_checkpointing: bool = True,
        checkpoint_blocks: list[int] | None = None,
        pack_mode: str = "samples",
        zero_offset: bool = False,
        base_model: nn.Module | None = None,
    ):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from trainer.data.dataset import DatasetConfig
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.config import Config, FlowConfig, TrainConfig
        from trainer.training.flow import flow_loss
        from trainer.training.flow_rng import FlowRNG
        from trainer.training.params import AdapterConfig, apply_adapter
        from trainer.training.quant import QuantConfig
        from trainer.training.train import Trainer

        if base_model is None:
            torch.manual_seed(321)
            model = MOSSImage(
                MOSSParams(dim=32, ffn_dim=64, num_heads=4, num_layers=3, text_dim=32, freq_dim=16, latent_channels=8)
            )
            apply_adapter(
                model,
                AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32", init="riemann_loi", moss_train_text_refiner=False),
            )
        else:
            model = copy.deepcopy(base_model)
        model.configure_execution(
            gradient_checkpointing=gradient_checkpointing,
            checkpoint_blocks=checkpoint_blocks,
            compile_mode=None,
            attention_backend="sdpa",
        )

        trainer = Trainer.__new__(Trainer)
        trainer.cfg = Config(
            train=TrainConfig(
                model_family="moss_image",
                batch_size=max(len(b["captions"]) for b in batches),
                gradient_accumulation_steps=gradient_accumulation_steps,
                pack_resolutions=True,
                pack_mode=pack_mode,
                gradient_checkpointing=gradient_checkpointing,
                checkpoint_blocks=checkpoint_blocks,
                grad_align=grad_align,
                grad_align_steps=grad_align_steps,
                seed=42,
            ),
            dataset=DatasetConfig(path="/tmp"),
            flow=FlowConfig(timestep_sample_method="logit_normal", shift=1.0),
            optimizer=OptimizerConfig(
                kind="riemannion",
                lr=1e-3,
                riemann_loi_batches=len(batches),
                riemann_loi_scale=1e-3,
                riemann_loi_zero_offset=zero_offset,
            ),
            adapter=AdapterConfig(
                kind="lora", rank=4, alpha=4.0, dtype="float32", init="riemann_loi", moss_train_text_refiner=False
            ),
            quant=QuantConfig(mode="none"),
        )
        trainer.accelerator = SimpleNamespace(
            device=torch.device("cpu"),
            process_index=0,
            num_processes=1,
            is_main_process=False,
            no_sync=lambda _m: nullcontext(),
            print=lambda *_a, **_kw: None,
            unwrap_model=lambda m, keep_torch_compile=False: m,
        )
        trainer.transformer = model
        trainer.optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        trainer.flow_rng = FlowRNG(42, 0, 1, torch.device("cpu"))
        trainer.sampler = SimpleNamespace(set_epoch=lambda _e: None)
        trainer.loader = batches
        trainer._last_step_weight = None
        trainer.dtype = torch.float32
        trainer._flow_patch_size = 1
        trainer.hf_patch = None
        trainer.paired_texture = None
        trainer.adversarial = None
        trainer.perceptual = None
        trainer.preserver = None
        trainer.slider = None
        trainer.self_flow_ema = None
        trainer.rti_interface = None
        trainer.keymask_matcher = None
        trainer.phase = None

        seen_batch_sizes: list[int] = []
        seen_ckpt_blocks: list[set[int]] = []

        def _fake_encode(captions):
            rows = [trainer._caption_lookup[c] for c in captions]
            h = torch.stack(rows, dim=0)
            m = torch.ones((len(rows), h.shape[1]), dtype=torch.bool)
            return h, m

        trainer._encode = _fake_encode
        trainer._caption_lookup = {}
        for b in batches:
            for c, emb in zip(b["captions"], b["_embs"]):
                trainer._caption_lookup[c] = emb

        orig_step = Trainer._step.__get__(trainer, Trainer)

        def _recording_step(batch):
            seen_batch_sizes.append(len(batch["captions"]))
            seen_ckpt_blocks.append(set(model.checkpoint_blocks))
            return orig_step(batch)

        trainer._step = _recording_step
        return trainer, model, seen_batch_sizes, seen_ckpt_blocks

    @staticmethod
    def _make_packed_batches(n_batches: int, bs: int, hws: list[tuple[int, int]]):
        g = torch.Generator().manual_seed(777)
        batches = []
        for bi in range(n_batches):
            xs = [torch.randn((1, 8, 1, *hws[i % len(hws)]), generator=g) for i in range(bs)]
            embs = [torch.randn((6, 32), generator=g) for _ in range(bs)]
            caps = [f"b{bi}_s{i}" for i in range(bs)]
            batches.append({
                "latents": xs,
                "captions": caps,
                "paths": [f"/tmp/{c}.png" for c in caps],
                "_embs": embs,
            })
        return batches

    def test_loi_forces_full_checkpointing_and_splits_nexus_batches_with_exact_parity(self):
        # Odd batch size bs=7 (split 4+3 under Nexus K=2) with partial checkpoint_blocks=[0]
        batches = self._make_packed_batches(
            n_batches=2, bs=7, hws=[(4, 4), (4, 6), (6, 4), (4, 4), (4, 6), (6, 4), (4, 4)]
        )
        t_ref, m_ref, sizes_ref, ckpts_ref = self._make_moss_harness(
            batches=batches,
            grad_align="none",
            gradient_checkpointing=True,
            checkpoint_blocks=[0],
        )
        t_split, m_split, sizes_split, ckpts_split = self._make_moss_harness(
            batches=batches,
            grad_align="nexus",
            grad_align_steps=2,
            gradient_checkpointing=True,
            checkpoint_blocks=[0],
            base_model=m_ref,
        )

        t_ref._apply_riemann_loi()
        t_split._apply_riemann_loi()

        # Full checkpointing was forced during LOI (all 3 blocks) and restored to {0} afterward
        self.assertEqual(ckpts_ref, [{0, 1, 2}, {0, 1, 2}])
        self.assertEqual(ckpts_split, [{0, 1, 2}] * 4)
        self.assertEqual(m_ref.checkpoint_blocks, {0})
        self.assertEqual(m_split.checkpoint_blocks, {0})

        # Unsplit ran [7, 7]; Nexus K=2 split ran [4, 3, 4, 3]
        self.assertEqual(sizes_ref, [7, 7])
        self.assertEqual(sizes_split, [4, 3, 4, 3])
        self.assertEqual(t_split.riemann_loi_summary["skipped_layers"], 0)
        self.assertEqual(t_split.riemann_loi_summary["compensated_layers"], 18)

        # Exact mathematical parity of LOI factors & compensated base weights
        for p_ref, p_sp in zip(discover_lora_pairs(m_ref), discover_lora_pairs(m_split)):
            torch.testing.assert_close(p_sp.param_a, p_ref.param_a, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(p_sp.param_b, p_ref.param_b, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                p_sp.base_layer.weight, p_ref.base_layer.weight, atol=1e-5, rtol=1e-5
            )

    def test_loi_token_packing_split_parity_and_accum_no_split_and_ckpt_off(self):
        # Unequal spatial token counts (16 vs 36 vs 24 vs 16 vs 36) under pack_mode='tokens'
        batches = self._make_packed_batches(
            n_batches=1, bs=5, hws=[(4, 4), (6, 6), (4, 6), (4, 4), (6, 6)]
        )
        t_ref, m_ref, _, _ = self._make_moss_harness(
            batches=batches, grad_align="none", pack_mode="tokens", gradient_checkpointing=True
        )
        t_tok, m_tok, sizes_tok, _ = self._make_moss_harness(
            batches=batches, grad_align="nexus", grad_align_steps=2,
            pack_mode="tokens", gradient_checkpointing=True, base_model=m_ref,
        )
        t_ref._apply_riemann_loi()
        t_tok._apply_riemann_loi()
        self.assertEqual(sizes_tok, [3, 2])
        for p_ref, p_sp in zip(discover_lora_pairs(m_ref), discover_lora_pairs(m_tok)):
            torch.testing.assert_close(p_sp.param_a, p_ref.param_a, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(p_sp.param_b, p_ref.param_b, atol=1e-5, rtol=1e-5)

        # When gradient_accumulation_steps > 1, batches are already micro-batches and must NOT split;
        # and when gradient_checkpointing=False, checkpoint_blocks stays empty.
        t_acc, m_acc, sizes_acc, ckpts_acc = self._make_moss_harness(
            batches=batches,
            grad_align="nexus",
            grad_align_steps=2,
            gradient_accumulation_steps=2,
            gradient_checkpointing=False,
        )
        t_acc._apply_riemann_loi()
        self.assertEqual(sizes_acc, [5])
        self.assertEqual(ckpts_acc, [set()])
        self.assertEqual(m_acc.checkpoint_blocks, set())


@unittest.skipUnless(
    os.environ.get("MAGEFLOW_GPU_TESTS") == "1" and torch.cuda.is_available(),
    "GPU opt-in (set MAGEFLOW_GPU_TESTS=1)",
)
class TestNewOptimizersCudaSmoke(unittest.TestCase):
    def test_cuda_smoke_mnd_riemannion_t3_nexus(self):
        device = torch.device("cuda")
        torch.manual_seed(0)
        for kind in ("mnd", "riemannion"):
            for mode in ("t3", "nexus"):
                with self.subTest(kind=kind, mode=mode):
                    model = ToyTransformerBlock(dim=32, hidden=64, rank=4, dtype=torch.bfloat16).to(device)
                    cfg = OptimizerConfig(kind=kind, lr=2e-4)
                    opt = build_optimizer(
                        [{"params": [p for p in model.parameters() if p.requires_grad]}],
                        cfg,
                        model=model,
                    )
                    aligner = GradientAligner(mode=mode, eta=0.2, inner_steps=2, targets="lora")
                    x1 = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
                    x2 = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
                    aligner.compute_aligned_grads(
                        model,
                        [
                            lambda: model(x1).float().square().mean(),
                            lambda: model(x2).float().square().mean(),
                        ],
                    )
                    opt.step()
                    torch.cuda.synchronize()
                    for p in model.parameters():
                        self.assertTrue(torch.isfinite(p.float()).all())

    def test_cuda_mnd_fused_sdnq_kahan_bf16_sr_and_nexus(self):
        from sdnq.training import SDNQTensor
        from trainer.training.mnd import MND

        device = torch.device("cuda")
        # 1. Parity: fused Triton Kahan vs eager PyTorch Kahan on BF16
        for ab, caut in ((True, True), (False, False)):
            outs = []
            for flag in ("0", "1"):
                old_flag = os.environ.get("BLUFLOW_SM89_KERNELS")
                os.environ["BLUFLOW_SM89_KERNELS"] = flag
                try:
                    torch.manual_seed(77)
                    p = nn.Parameter(torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.02)
                    opt = MND(
                        [p], lr=1e-5, beta=0.925, beta2=0.75, angular_ball=ab, cautious=caut,
                        use_kahan=True, quantize_state=False,
                    )
                    for step in range(3):
                        torch.manual_seed(500 + step)
                        p.grad = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.1
                        opt.step()
                    outs.append(p.detach().float() + opt.state[p]["kahan_comp"])
                finally:
                    if old_flag is None:
                        os.environ.pop("BLUFLOW_SM89_KERNELS", None)
                    else:
                        os.environ["BLUFLOW_SM89_KERNELS"] = old_flag
            torch.testing.assert_close(outs[0], outs[1], atol=1e-6, rtol=1e-5)

        # 2. SDNQTensor + quantize_state=True + Nexus restore exact bit-identity
        torch.manual_seed(99)
        w = SDNQTensor.from_float(
            torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.05,
            weights_dtype="int8",
            group_size=-1,
            use_stochastic_rounding=True,
            torch_dtype=torch.bfloat16,
        )
        m = nn.Module()
        m.w = nn.Parameter(w)
        orig_w = m.w.weight.clone()
        orig_s = m.w.scale.clone()
        aligner = GradientAligner(mode="nexus", eta=2.0, inner_steps=2, targets="all", sync_grads=False)
        aligner.begin_nexus(m)
        for seed in (1, 2):
            torch.manual_seed(seed)
            m.w.grad = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.1
            aligner.nexus_inner_step(m)
        aligner.finish_nexus(m)
        self.assertTrue(torch.equal(m.w.weight, orig_w))
        self.assertTrue(torch.equal(m.w.scale, orig_s))
        opt = MND([m.w], lr=1e-4, beta=0.925, beta2=0.75, angular_ball=True, cautious=True, quantize_state=True, use_kahan=False)
        opt.step()
        self.assertTrue(torch.isfinite(m.w.dequantize(dtype=torch.float32)).all())

    def test_cuda_riemannion_triton_vs_pytorch_and_ref_parity(self):
        device = torch.device("cuda")
        for r in (16, 32):
            for init_cold in (False, True):
                with self.subTest(r=r, init_cold=init_cold):
                    torch.manual_seed(55 + r + int(init_cold))
                    m, n = 256, 192
                    base_pairs = []
                    for i in range(6):
                        pa = torch.randn(r, n, device=device, dtype=torch.bfloat16) / math.sqrt(n)
                        pb = (
                            torch.zeros(m, r, device=device, dtype=torch.bfloat16)
                            if init_cold
                            else torch.randn(m, r, device=device, dtype=torch.bfloat16) * 0.02
                        )
                        base_pairs.append((pa, pb, 1.0 if i % 2 == 0 else 2.0))

                    results = []
                    for mode in ("ref", "triton", "pytorch"):
                        old_flag = os.environ.get("BLUFLOW_RIEMANNION_KERNELS")
                        old_tf32 = torch.backends.cuda.matmul.allow_tf32
                        if mode == "triton":
                            os.environ["BLUFLOW_RIEMANNION_KERNELS"] = "1"
                            torch.backends.cuda.matmul.allow_tf32 = True
                        else:
                            os.environ["BLUFLOW_RIEMANNION_KERNELS"] = "0"
                            torch.backends.cuda.matmul.allow_tf32 = False
                        try:
                            pairs = [
                                (nn.Parameter(a.clone()), nn.Parameter(b.clone()), s)
                                for a, b, s in base_pairs
                            ]
                            groups = [
                                {"params": [a, b], "lr": 1e-3 * (1.0 + 0.2 * i), "weight_decay": 0.01}
                                for i, (a, b, _) in enumerate(pairs)
                            ]
                            opt = Riemannion(groups, lora_pairs=pairs, beta=0.95)
                            for step in range(6):
                                torch.backends.cuda.matmul.allow_tf32 = False
                                torch.manual_seed(800 + step)
                                for a, b, s in pairs:
                                    ug = torch.randn(m, 2 * r, device=device) * (0.5 / math.sqrt(m))
                                    vg = torch.randn(n, 2 * r, device=device) * (0.5 / math.sqrt(n))
                                    a.grad = (s * (b.detach().float().T @ ug) @ vg.T).to(torch.bfloat16)
                                    b.grad = (s * ug @ (vg.T @ a.detach().float().T)).to(torch.bfloat16)
                                if mode == "ref":
                                    with torch.no_grad():
                                        for i, (a, b, s) in enumerate(pairs):
                                            opt._step_lora_pair(a, b, s, opt.param_groups[i])
                                else:
                                    if mode == "triton":
                                        torch.backends.cuda.matmul.allow_tf32 = True
                                    opt.step()
                                    if mode == "triton":
                                        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
                                        torch.backends.cuda.matmul.allow_tf32 = False
                            results.append([
                                (opt.state[b]["A_L"] * opt.state[b]["sigma"].unsqueeze(0)) @ opt.state[b]["B_R"].T
                                for _, b, _ in pairs
                            ])
                        finally:
                            if old_flag is None:
                                os.environ.pop("BLUFLOW_RIEMANNION_KERNELS", None)
                            else:
                                os.environ["BLUFLOW_RIEMANNION_KERNELS"] = old_flag
                            torch.backends.cuda.matmul.allow_tf32 = old_tf32

                    tol = 5e-3 if init_cold else 2e-4
                    for ref_x, tri_x, pt_x in zip(*results):
                        rel_tri = (tri_x - ref_x).norm().item() / max(ref_x.norm().item(), 1e-12)
                        rel_pt = (pt_x - ref_x).norm().item() / max(ref_x.norm().item(), 1e-12)
                        self.assertLess(rel_tri, tol, f"Triton parity failed: {rel_tri}")
                        self.assertLess(rel_pt, tol, f"PyTorch batched parity failed: {rel_pt}")

    def test_cuda_riemannion_regressions_device_dtype_rank1_jacobi(self):
        import inspect
        from trainer.training import riemannion_kernels as rk

        device = torch.device("cuda")
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # 1. Every triton_* launcher guards torch.cuda.device(...) for multi-GPU safety
            launchers = [
                name for name, _ in inspect.getmembers(rk, inspect.isfunction)
                if name.startswith("triton_")
            ]
            self.assertEqual(len(launchers), 15)
            for name in launchers:
                self.assertIn("with torch.cuda.device(", inspect.getsource(getattr(rk, name)))

            entered_devices: list[int] = []
            orig_cuda_device = torch.cuda.device

            class _SpyCudaDevice(orig_cuda_device):
                def __enter__(self):
                    entered_devices.append(self.idx)
                    return super().__enter__()

            torch.cuda.device = _SpyCudaDevice
            try:
                torch.manual_seed(11)
                ps = [
                    (
                        nn.Parameter(torch.randn(16, 64, device=device, dtype=torch.bfloat16) * 0.1),
                        nn.Parameter(torch.randn(64, 16, device=device, dtype=torch.bfloat16) * 0.1),
                        1.0,
                    )
                    for _ in range(2)
                ]
                opt_dev = Riemannion([{"params": [p for ab in ps for p in ab[:2]], "lr": 1e-3}], lora_pairs=ps)
                for _ in range(3):
                    for pa, pb, _ in ps:
                        pa.grad = torch.randn_like(pa) * 0.05
                        pb.grad = torch.randn_like(pb) * 0.05
                    opt_dev.step()
                self.assertGreaterEqual(len(entered_devices), 20)
                self.assertTrue(all(idx == device.index or idx == torch.cuda.current_device() for idx in entered_devices))
            finally:
                torch.cuda.device = orig_cuda_device

            if torch.cuda.device_count() >= 2:
                prev_dev = torch.cuda.current_device()
                try:
                    torch.cuda.set_device(0)
                    dev1 = torch.device("cuda:1")
                    ps1 = [
                        (
                            nn.Parameter(torch.randn(16, 64, device=dev1, dtype=torch.bfloat16) * 0.1),
                            nn.Parameter(torch.randn(64, 16, device=dev1, dtype=torch.bfloat16) * 0.1),
                            1.0,
                        )
                        for _ in range(2)
                    ]
                    opt1 = Riemannion([{"params": [p for ab in ps1 for p in ab[:2]], "lr": 1e-3}], lora_pairs=ps1)
                    for _ in range(3):
                        for pa, pb, _ in ps1:
                            pa.grad = torch.randn_like(pa) * 0.05
                            pb.grad = torch.randn_like(pb) * 0.05
                        opt1.step()
                    self.assertEqual(torch.cuda.current_device(), 0)
                finally:
                    torch.cuda.set_device(prev_dev)

            # 2. External param.data dtype mutation after _fast_plan caches (bf16->fp32, fp32->bf16, partial)
            for direction in ("bf16_to_fp32", "fp32_to_bf16", "partial_bf16_to_fp32"):
                with self.subTest(dtype_swap=direction):
                    torch.manual_seed(123)
                    init_dt = torch.float32 if direction == "fp32_to_bf16" else torch.bfloat16
                    pairs_n, pairs_r = [], []
                    for _ in range(4):
                        a0 = torch.randn(16, 64, device=device, dtype=init_dt) * 0.1
                        b0 = torch.randn(64, 16, device=device, dtype=init_dt) * 0.1
                        pairs_n.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
                        pairs_r.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
                    opt_n = Riemannion([{"params": [p for ab in pairs_n for p in ab[:2]], "lr": 1e-3}], lora_pairs=pairs_n)
                    opt_r = Riemannion([{"params": [p for ab in pairs_r for p in ab[:2]], "lr": 1e-3}], lora_pairs=pairs_r)
                    for step in range(5):
                        if step == 3:
                            self.assertIsNotNone(opt_n._fast_plan)
                            tgt_dt = torch.float32 if "to_fp32" in direction else torch.bfloat16
                            for idx in range(len(pairs_n)):
                                if direction == "partial_bf16_to_fp32" and idx > 0:
                                    continue
                                pairs_n[idx][0].data = pairs_n[idx][0].data.to(tgt_dt)
                                pairs_n[idx][1].data = pairs_n[idx][1].data.to(tgt_dt)
                                pairs_r[idx][0].data = pairs_r[idx][0].data.to(tgt_dt)
                                pairs_r[idx][1].data = pairs_r[idx][1].data.to(tgt_dt)
                        torch.manual_seed(700 + step)
                        for (an, bn, _), (ar, br, _) in zip(pairs_n, pairs_r):
                            ga = torch.randn(an.shape, device=device, dtype=an.dtype) * 0.05
                            gb = torch.randn(bn.shape, device=device, dtype=bn.dtype) * 0.05
                            an.grad, bn.grad = ga.clone(), gb.clone()
                            ar.grad, br.grad = ga.clone(), gb.clone()
                        opt_n.step()
                        with torch.no_grad():
                            for ar, br, s in pairs_r:
                                opt_r._step_lora_pair(ar, br, s, opt_r.param_groups[0])
                    for (an, bn, s), (ar, br, _) in zip(pairs_n, pairs_r):
                        xn = s * (bn.detach().float() @ an.detach().float())
                        xr = s * (br.detach().float() @ ar.detach().float())
                        st = opt_n.state[bn]
                        xs = (st["A_L"] * st["sigma"].unsqueeze(0)) @ st["B_R"].T
                        self.assertLess((xn - xr).norm().item() / max(xr.norm().item(), 1e-12), 5e-3)
                        self.assertLess((xn - xs).norm().item() / max(xs.norm().item(), 1e-12), 5e-3)

            # 3. Step-1 rank-deficient cold-start & nonzero init preserve full orthonormal bases
            for mode in ("cold_rank1", "nonzero_rank1"):
                with self.subTest(step1_rank1=mode):
                    torch.manual_seed(99)
                    m, n, r = 128, 128, 16
                    pairs_n, pairs_r = [], []
                    for _ in range(4):
                        a0 = torch.zeros(r, n, device=device, dtype=torch.float32)
                        a0[:, :r] = torch.eye(r, device=device)
                        b0 = torch.zeros(m, r, device=device, dtype=torch.float32)
                        if mode == "nonzero_rank1":
                            b0[:, 0] = torch.randn(m, device=device) * 0.1
                        pairs_n.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
                        pairs_r.append((nn.Parameter(a0.clone()), nn.Parameter(b0.clone()), 1.0))
                    opt_n = Riemannion([{"params": [p for ab in pairs_n for p in ab[:2]], "lr": 1e-3}], lora_pairs=pairs_n)
                    opt_r = Riemannion([{"params": [p for ab in pairs_r for p in ab[:2]], "lr": 1e-3}], lora_pairs=pairs_r)
                    for (an, bn, _), (ar, br, _) in zip(pairs_n, pairs_r):
                        gb = torch.zeros(m, r, device=device)
                        gb[:, 0] = torch.randn(m, device=device)
                        ga = torch.zeros(r, n, device=device)
                        ga[0, :] = torch.randn(n, device=device)
                        bn.grad, br.grad = gb.clone(), gb.clone()
                        an.grad, ar.grad = ga.clone(), ga.clone()
                    opt_n.step()
                    with torch.no_grad():
                        for ar, br, s in pairs_r:
                            opt_r._step_lora_pair(ar, br, s, opt_r.param_groups[0])
                    eye_r = torch.eye(r, device=device)
                    for (an, bn, _), (ar, br, _) in zip(pairs_n, pairs_r):
                        st = opt_n.state[bn]
                        al, sg, br_s = st["A_L"], st["sigma"], st["B_R"]
                        self.assertLess((al.T @ al - eye_r).abs().max().item(), 1e-5)
                        self.assertLess((br_s.T @ br_s - eye_r).abs().max().item(), 1e-5)
                        self.assertGreater(al.norm(dim=0).min().item(), 0.9999)
                        self.assertGreater(br_s.norm(dim=0).min().item(), 0.9999)
                        xn = (al * sg.unsqueeze(0)) @ br_s.T
                        str_ = opt_r.state[br]
                        xr = (str_["A_L"] * str_["sigma"].unsqueeze(0)) @ str_["B_R"].T
                        self.assertLess((xn - xr).norm().item() / max(xr.norm().item(), 1e-12), 1e-5)

            # 4a. Jacobi SVD null-space convergence (tiny lr/sigma ratios + noise columns)
            for N in (32, 64):
                r = N // 2
                for ratio, s_min_ratio in ((1e-4, 0.01), (1e-5, 0.5), (1e-6, 0.5)):
                    with self.subTest(jacobi_null_N=N, ratio=ratio, s_min=s_min_ratio):
                        torch.manual_seed(42)
                        k2s = []
                        for _ in range(16):
                            u_m, _, vh_m = torch.linalg.svd(torch.randn(N, N, device=device))
                            k2 = -ratio * (u_m @ vh_m)
                            k2[r:, r:] = 0.0
                            k2[:r, :r] += torch.diag(torch.linspace(1.0, s_min_ratio, r, device=device))
                            k2s.append(k2)
                        k2b = torch.stack(k2s, dim=0)
                        U, S, Vh, conv = rk.triton_jacobi_svd(k2b, max_sweeps=25)
                        self.assertTrue(bool((conv == 1).all().item()))
                        top_s, idx = torch.topk(S, r, dim=1)
                        u_top = torch.gather(U, 2, idx.unsqueeze(1).expand(16, N, r))
                        vh_top = torch.gather(Vh, 1, idx.unsqueeze(2).expand(16, r, N))
                        rec_top = torch.bmm(u_top * top_s[:, None, :], vh_top)
                        u_r, s_r, vh_r = torch.linalg.svd(k2b, full_matrices=False)
                        ref_top = torch.bmm(u_r[:, :, :r] * s_r[:, None, :r], vh_r[:, :r, :])
                        rel = (rec_top - ref_top).flatten(1).norm(dim=1).max().item() / ref_top.flatten(1).norm(dim=1).min().item()
                        self.assertLess(rel, 1e-5)

            # 4b. In-place 0-D tensor LR mutation updates cached GPU scalars
            torch.manual_seed(5)
            lr_t = torch.tensor(1e-4)
            pairs_t = [
                (
                    nn.Parameter(torch.randn(16, 64, device=device) * 0.1),
                    nn.Parameter(torch.randn(64, 16, device=device) * 0.1),
                    1.0,
                )
                for _ in range(2)
            ]
            pairs_f = [(nn.Parameter(a.detach().clone()), nn.Parameter(b.detach().clone()), 1.0) for a, b, _ in pairs_t]
            opt_t = Riemannion([{"params": [p for ab in pairs_t for p in ab[:2]], "lr": lr_t}], lora_pairs=pairs_t)
            opt_f = Riemannion([{"params": [p for ab in pairs_f for p in ab[:2]], "lr": 1e-4}], lora_pairs=pairs_f)
            for step in range(5):
                if step == 3:
                    lr_t.fill_(5e-2)
                    opt_f.param_groups[0]["lr"] = 5e-2
                torch.manual_seed(300 + step)
                for (at, bt, _), (af, bf, _) in zip(pairs_t, pairs_f):
                    ga, gb = torch.randn_like(at) * 0.1, torch.randn_like(bt) * 0.1
                    at.grad, bt.grad = ga.clone(), gb.clone()
                    af.grad, bf.grad = ga.clone(), gb.clone()
                opt_t.step()
                opt_f.step()
            for (at, bt, _), (af, bf, _) in zip(pairs_t, pairs_f):
                torch.testing.assert_close(bt.detach(), bf.detach(), atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(at.detach(), af.detach(), atol=1e-6, rtol=1e-5)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


if __name__ == "__main__":
    unittest.main()
