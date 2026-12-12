"""Parity, compile, guard, NaN-propagation, and fallback tests for custom SM89 Triton kernels."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from trainer.training.sm89_kernels import (
    sm89_colwise_quant_transpose_int8,
    sm89_dw_int8,
    sm89_gate_mul_quant_scaled_grad,
    sm89_int8_mm,
    sm89_int8_mm_lora,
    sm89_kernels_enabled,
    sm89_qkv_bwd_lora,
    sm89_qkv_fwd_lora,
    sm89_quant_rowwise_int8,
    sm89_quant_scaled_grad_int8,
    sm89_res_gate_rmsnorm_adaln_quant_fwd,
    sm89_rmsnorm_adaln_fwd,
    sm89_situ_bwd_quant,
    sm89_situ_fwd_quant,
    sm89_transpose_i8,
)


class SM89KernelTests(unittest.TestCase):
    def _require_sm89(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if torch.cuda.get_device_capability(0) != (8, 9):
            self.skipTest("Requires SM89 (Ada Lovelace) GPU")

    def test_sm89_env_toggle(self):
        self.assertFalse(sm89_kernels_enabled(torch.device("cpu")))
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
            return
        dev = torch.device("cuda:0")
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k != "BLUFLOW_SM89_KERNELS" and not k.startswith("SDNQ_TRITON_MM_")
        }
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertTrue(sm89_kernels_enabled(dev))
            os.environ["BLUFLOW_SM89_KERNELS"] = "0"
            self.assertFalse(sm89_kernels_enabled(dev))
            os.environ["BLUFLOW_SM89_KERNELS"] = "1"
            self.assertTrue(sm89_kernels_enabled(dev))
            os.environ["SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST"] = "64"
            self.assertFalse(sm89_kernels_enabled(dev))

    def test_sm89_quant_and_transpose_exact(self):
        self._require_sm89()
        dev = torch.device("cuda")
        torch.manual_seed(0)
        M = 137  # non-multiple of tile sizes

        for K in (256, 3072, 8192):
            with self.subTest(K=K):
                x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 3.0
                q, s = sm89_quant_rowwise_int8(x)
                xf = x.float()
                ref_s = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
                ref_q = (xf / ref_s).round().clamp(-127, 127).to(torch.int8)
                self.assertLessEqual((q.int() - ref_q.int()).abs().max().item(), 1)
                self.assertTrue(torch.allclose(s, ref_s, rtol=1e-6, atol=1e-12))

                ws = torch.rand(K, 1, device=dev, dtype=torch.float32) * 0.05 + 1e-4
                gq, rs = sm89_quant_scaled_grad_int8(x, ws)
                gs = xf * ws.view(1, -1)
                ref_rs = gs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
                ref_gq = (gs / ref_rs).round().clamp(-127, 127).to(torch.int8)
                self.assertLessEqual((gq.int() - ref_gq.int()).abs().max().item(), 1)
                self.assertTrue(torch.allclose(rs, ref_rs, rtol=1e-6, atol=1e-12))

                # B6: scalar [1, 1] scale must broadcast safely without OOB reads
                ws_scalar = torch.tensor([[0.03125]], device=dev, dtype=torch.float32)
                gq_sc, rs_sc = sm89_quant_scaled_grad_int8(x, ws_scalar)
                gq_ex, rs_ex = sm89_quant_scaled_grad_int8(x, ws_scalar.expand(K, 1).contiguous())
                self.assertTrue(torch.equal(gq_sc, gq_ex))
                self.assertTrue(torch.equal(rs_sc, rs_ex))

        # B6: mismatched scale size must fail fast instead of reading OOB
        with self.assertRaises(ValueError):
            sm89_quant_scaled_grad_int8(
                torch.randn(8, 256, device=dev, dtype=torch.bfloat16),
                torch.ones(128, 1, device=dev, dtype=torch.float32),
            )

        for R, C in ((256, 256), (512, 256), (3072, 3072), (16384, 3072), (0, 256)):
            w = torch.randint(-127, 128, (R, C), device=dev, dtype=torch.int8)
            wt = sm89_transpose_i8(w)
            ref_wt = w.t().contiguous().t()
            self.assertTrue(torch.equal(wt, ref_wt))
            if R > 0 and C > 0:
                self.assertEqual(wt.stride(), (1, R))

    def test_sm89_int8_mm_bare_and_lora_parity(self):
        self._require_sm89()
        dev = torch.device("cuda")
        torch.manual_seed(1)
        for M, N, K in ((137, 256, 256), (513, 3072, 3072), (137, 256, 333)):
            with self.subTest(M=M, N=N, K=K):
                a = torch.randint(-127, 128, (M, K), device=dev, dtype=torch.int8)
                w = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8)
                sa = torch.rand(M, 1, device=dev, dtype=torch.float32) * 1e-3 + 1e-5
                sb = torch.rand(1, N, device=dev, dtype=torch.float32) * 1e-3 + 1e-5

                out = sm89_int8_mm(a, w.t(), sa, sb, out_dtype=torch.bfloat16)
                ref_fp32 = ((a.cpu().long() @ w.cpu().long().t()).float() * sa.cpu()) * sb.cpu()
                self.assertTrue(torch.equal(out.cpu(), ref_fp32.to(torch.bfloat16)))

                if K % 64 == 0:
                    for R in (4, 16, 24):
                        for adtype in (torch.bfloat16, torch.float32):
                            u = torch.randn(M, R, device=dev, dtype=adtype) * 0.1
                            b_mat = torch.randn(N, R, device=dev, dtype=adtype) * 0.1
                            got = sm89_int8_mm_lora(
                                a, w.t(), sa, sb, u, b_mat.t(), 0.75, out_dtype=torch.bfloat16
                            )
                            ref = (ref_fp32.to(dev) + (u @ b_mat.t()).float() * 0.75).to(torch.bfloat16)
                            cos = F.cosine_similarity(
                                got.float().flatten(), ref.float().flatten(), dim=0
                            ).item()
                            self.assertGreater(cos, 0.99995, f"Low cosine sim {cos} for R={R}, {adtype}")

        # K == 0 empty reduction returns zeros cleanly
        a0 = torch.empty((16, 0), device=dev, dtype=torch.int8)
        b0 = torch.empty((32, 0), device=dev, dtype=torch.int8).t()
        out0 = sm89_int8_mm(
            a0, b0,
            torch.ones((16, 1), device=dev, dtype=torch.float32),
            torch.ones((1, 32), device=dev, dtype=torch.float32),
        )
        self.assertEqual(tuple(out0.shape), (16, 32))
        self.assertEqual(out0.abs().sum().item(), 0.0)

    def test_sm89_situ_fwd_bwd_quant_exact_and_guards(self):
        self._require_sm89()
        from trainer.modeling.moss_image import _situ

        dev = torch.device("cuda")
        torch.manual_seed(2)
        M, H = 137, 512
        ug = (torch.randn(M, 2 * H, device=dev, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
        ds = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
        ws = torch.rand(2 * H, 1, device=dev, dtype=torch.float32) * 0.02 + 1e-4

        s_got, sq_got, sc_got = sm89_situ_fwd_quant(ug.detach())
        h, g = ug.chunk(2, -1)
        s_ref = _situ(h, g)
        s_ref_fp32 = _situ(h.detach().float(), g.detach().float()).to(torch.bfloat16)
        sq_ref, sc_ref = sm89_quant_rowwise_int8(s_got)
        self.assertTrue(torch.equal(s_got, s_ref_fp32))
        self.assertGreater(
            F.cosine_similarity(s_got.float().flatten(), s_ref.detach().float().flatten(), dim=0).item(),
            0.99995,
        )
        self.assertTrue(torch.equal(sq_got, sq_ref))
        self.assertTrue(torch.equal(sc_got, sc_ref))

        s_ref.backward(ds)
        dug_ref = ug.grad.detach()
        dug_got, gq_got, rsc_got = sm89_situ_bwd_quant(ug.detach(), ds, ws)
        gq_ref, rsc_ref = sm89_quant_scaled_grad_int8(dug_got, ws)
        self.assertGreater(
            F.cosine_similarity(dug_got.float().flatten(), dug_ref.float().flatten(), dim=0).item(),
            0.9999,
        )
        self.assertTrue(torch.equal(gq_got, gq_ref))
        self.assertTrue(torch.equal(rsc_got, rsc_ref))

        # B44: noncontiguous (transposed) up_gate and ds must match contiguous results
        ug_nc = ug.detach().t().contiguous().t()
        ds_nc = ds.t().contiguous().t()
        self.assertFalse(ug_nc.is_contiguous())
        s_nc, sq_nc, sc_nc = sm89_situ_fwd_quant(ug_nc)
        self.assertTrue(torch.equal(s_nc, s_got))
        self.assertTrue(torch.equal(sq_nc, sq_got))
        self.assertTrue(torch.equal(sc_nc, sc_got))
        dug_nc, gq_nc, rsc_nc = sm89_situ_bwd_quant(ug_nc, ds_nc, ws)
        self.assertTrue(dug_nc.is_contiguous())
        self.assertTrue(torch.equal(dug_nc, dug_got))
        self.assertTrue(torch.equal(gq_nc, gq_got))
        self.assertTrue(torch.equal(rsc_nc, rsc_got))

        # B44: odd width rejected
        with self.assertRaises(ValueError):
            sm89_situ_fwd_quant(torch.randn(8, 129, device=dev, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            sm89_situ_bwd_quant(
                torch.randn(8, 129, device=dev, dtype=torch.bfloat16),
                torch.randn(8, 64, device=dev, dtype=torch.bfloat16),
                torch.ones(129, device=dev),
            )

        # B44: M == 0 handled cleanly
        s0, sq0, sc0 = sm89_situ_fwd_quant(torch.empty((0, 128), device=dev, dtype=torch.bfloat16))
        self.assertEqual((tuple(s0.shape), tuple(sq0.shape), tuple(sc0.shape)), ((0, 64), (0, 64), (0, 1)))
        dug0, gq0, rsc0 = sm89_situ_bwd_quant(
            torch.empty((0, 128), device=dev, dtype=torch.bfloat16),
            torch.empty((0, 64), device=dev, dtype=torch.bfloat16),
            torch.ones(128, device=dev),
        )
        self.assertEqual((tuple(dug0.shape), tuple(gq0.shape), tuple(rsc0.shape)), ((0, 128), (0, 128), (0, 1)))

    def test_sm89_dw_int8_matches_sdnq_dynamic_m_and_empty(self):
        self._require_sm89()
        from sdnq.training.layers.linear.linear_int8.linear_int8_dynamic import int8_matmul_dynamic

        dev = torch.device("cuda")
        torch.manual_seed(3)
        for M in (137, 512, 1031):
            g = torch.randn(M, 256, device=dev, dtype=torch.bfloat16) * 0.1
            x = torch.randn(M, 512, device=dev, dtype=torch.bfloat16) * 0.5
            got = sm89_dw_int8(g, x)
            ref = int8_matmul_dynamic(g.t(), x, do_input_reshape=False)
            self.assertTrue(torch.equal(got, ref))
            qt, sc = sm89_colwise_quant_transpose_int8(x)
            self.assertEqual(tuple(qt.shape), (512, M))
            self.assertEqual(tuple(sc.shape), (512, 1))

        # B44: M == 0 empty colwise quant and empty dW
        empty_x = torch.empty((0, 512), device=dev, dtype=torch.bfloat16)
        empty_g = torch.empty((0, 256), device=dev, dtype=torch.bfloat16)
        qt0, sc0 = sm89_colwise_quant_transpose_int8(empty_x)
        self.assertEqual(tuple(qt0.shape), (512, 0))
        self.assertEqual(tuple(sc0.shape), (512, 1))
        self.assertTrue(torch.isfinite(sc0).all())
        dw0 = sm89_dw_int8(empty_g, empty_x)
        self.assertEqual(tuple(dw0.shape), (256, 512))
        self.assertEqual(dw0.abs().sum().item(), 0.0)

    def test_sm89_raw_qkv_guards_and_unequal_scales(self):
        self._require_sm89()
        dev = torch.device("cuda")
        torch.manual_seed(4)

        # B44: K % 64 != 0 rejected
        with self.assertRaises(ValueError):
            sm89_qkv_fwd_lora(
                torch.randint(-127, 128, (8, 65), device=dev, dtype=torch.int8),
                torch.ones(8, 1, device=dev),
                torch.randint(-127, 128, (64, 65), device=dev, dtype=torch.int8),
                torch.ones(64, 1, device=dev),
                torch.randint(-127, 128, (64, 65), device=dev, dtype=torch.int8),
                torch.ones(64, 1, device=dev),
                torch.randint(-127, 128, (64, 65), device=dev, dtype=torch.int8),
                torch.ones(64, 1, device=dev),
            )
        with self.assertRaises(ValueError):
            wt65 = torch.randint(-127, 128, (64, 65), device=dev, dtype=torch.int8).t()
            sm89_qkv_bwd_lora(
                torch.randint(-127, 128, (8, 65), device=dev, dtype=torch.int8),
                torch.ones(8, 1, device=dev), wt65,
                torch.randint(-127, 128, (8, 65), device=dev, dtype=torch.int8),
                torch.ones(8, 1, device=dev), wt65,
                torch.randint(-127, 128, (8, 65), device=dev, dtype=torch.int8),
                torch.ones(8, 1, device=dev), wt65,
            )

        # Partial LoRA operands rejected
        M, K, N, R = 19, 128, 128, 8
        xq = torch.randint(-127, 128, (M, K), device=dev, dtype=torch.int8)
        xs = torch.rand(M, 1, device=dev) * 0.01 + 1e-4
        wq = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8)
        wk = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8)
        wv = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8)
        sq = torch.rand(N, 1, device=dev) * 0.01 + 1e-4
        sk = torch.rand(N, 1, device=dev) * 0.01 + 1e-4
        sv = torch.rand(N, 1, device=dev) * 0.01 + 1e-4
        hq = torch.randn(M, R, device=dev, dtype=torch.bfloat16) * 0.1
        bq = torch.randn(N, R, device=dev, dtype=torch.bfloat16) * 0.1
        with self.assertRaises(ValueError):
            sm89_qkv_fwd_lora(xq, xs, wq, sq, wk, sk, wv, sv, hq, bq, 1.0)

        # Unequal Q/K/V LoRA scaling exact parity
        hk = torch.randn(M, R, device=dev, dtype=torch.bfloat16) * 0.1
        bk = torch.randn(N, R, device=dev, dtype=torch.bfloat16) * 0.1
        hv = torch.randn(M, R, device=dev, dtype=torch.bfloat16) * 0.1
        bv = torch.randn(N, R, device=dev, dtype=torch.bfloat16) * 0.1
        oq, ok, ov = sm89_qkv_fwd_lora(
            xq, xs, wq, sq, wk, sk, wv, sv,
            hq, bq, 0.5, hk, bk, 1.5, hv, bv, 2.25,
        )
        ref_q = sm89_int8_mm_lora(xq, wq.t(), xs, sq.t(), hq, bq.t(), 0.5)
        ref_k = sm89_int8_mm_lora(xq, wk.t(), xs, sk.t(), hk, bk.t(), 1.5)
        ref_v = sm89_int8_mm_lora(xq, wv.t(), xs, sv.t(), hv, bv.t(), 2.25)
        self.assertTrue(torch.equal(oq, ref_q))
        self.assertTrue(torch.equal(ok, ref_k))
        self.assertTrue(torch.equal(ov, ref_v))

        # Incomplete backward LoRA operands rejected
        wqt, wkt, wvt = sm89_transpose_i8(wq), sm89_transpose_i8(wk), sm89_transpose_i8(wv)
        with self.assertRaises(ValueError):
            sm89_qkv_bwd_lora(
                xq, xs, wqt, xq, xs, wkt, xq, xs, wvt,
                dh_qkv=torch.randn(M, 3 * R, device=dev, dtype=torch.bfloat16),
                a_qkv=None,
            )

    def test_sm89_nan_and_inf_propagation(self):
        """B20: isolated NaNs and Infs must never become finite corrupted INT8 rows/columns."""
        self._require_sm89()
        dev = torch.device("cuda")
        torch.manual_seed(5)

        for label, bad_val in (("nan", float("nan")), ("inf", float("inf")), ("neg_inf", float("-inf"))):
            with self.subTest(bad_val=label):
                # 1. Rowwise quant + INT8 GEMM
                x = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
                x[3, 127] = bad_val
                q, s = sm89_quant_rowwise_int8(x)
                self.assertFalse(torch.isfinite(s[3]).any())
                self.assertTrue(torch.isfinite(s[0]).all() and torch.isfinite(s[7]).all())
                w = torch.randint(-127, 128, (256, 256), device=dev, dtype=torch.int8)
                sb = torch.ones(1, 256, device=dev, dtype=torch.float32) * 0.01
                out = sm89_int8_mm(q, w.t(), s, sb, out_dtype=torch.bfloat16)
                self.assertFalse(torch.isfinite(out[3]).any())
                self.assertTrue(torch.isfinite(out[0]).all())

                # 2. Scaled grad quant (vector & scalar scale)
                ws = torch.rand(256, 1, device=dev, dtype=torch.float32) * 0.05 + 1e-3
                _, rsc = sm89_quant_scaled_grad_int8(x, ws)
                self.assertFalse(torch.isfinite(rsc[3]).any())
                self.assertTrue(torch.isfinite(rsc[0]).all())
                _, rsc_s = sm89_quant_scaled_grad_int8(x, torch.tensor([[0.05]], device=dev))
                self.assertFalse(torch.isfinite(rsc_s[3]).any())

                # 3. Colwise quant + dW
                _, cs = sm89_colwise_quant_transpose_int8(x)
                self.assertFalse(torch.isfinite(cs[127]).any())
                self.assertTrue(torch.isfinite(cs[0]).all())
                dw = sm89_dw_int8(torch.randn(8, 256, device=dev, dtype=torch.bfloat16), x)
                self.assertFalse(torch.isfinite(dw[:, 127]).any())
                self.assertTrue(torch.isfinite(dw[:, 0]).all())

                # 4. SiTU backward quant
                ug = torch.randn(8, 512, device=dev, dtype=torch.bfloat16)
                ds = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
                ds[4, 99] = bad_val
                _, _, rsc_situ = sm89_situ_bwd_quant(ug, ds, torch.ones(512, device=dev))
                self.assertFalse(torch.isfinite(rsc_situ[4]).any())
                self.assertTrue(torch.isfinite(rsc_situ[0]).all())

                # 5. Gate-mul scaled grad quant
                mod_c = torch.ones(1, 6, 256, device=dev, dtype=torch.bfloat16)
                sid = torch.zeros(8, device=dev, dtype=torch.int32)
                _, _, rsc_gate = sm89_gate_mul_quant_scaled_grad(x, mod_c, sid, ws, gate_idx=5)
                self.assertFalse(torch.isfinite(rsc_gate[3]).any())
                self.assertTrue(torch.isfinite(rsc_gate[0]).all())

        # Isolated NaN in SiTU forward, RMSNorm+AdaLN+quant, and ResGate+RMSNorm+AdaLN+quant
        ug_nan = torch.randn(8, 512, device=dev, dtype=torch.bfloat16)
        ug_nan[2, 300] = float("nan")
        _, _, sc_situ = sm89_situ_fwd_quant(ug_nan)
        self.assertTrue(torch.isnan(sc_situ[2]).all())
        self.assertTrue(torch.isfinite(sc_situ[0]).all())

        x_ok = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
        nw = torch.ones(256, device=dev, dtype=torch.bfloat16)
        mod_nan = torch.zeros(2, 6, 256, device=dev, dtype=torch.bfloat16)
        mod_nan[1, 0, 17] = float("nan")  # isolated NaN in shift for sample 1 only
        sid = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=dev, dtype=torch.int32)
        _, _, ys_ad, _ = sm89_rmsnorm_adaln_fwd(x_ok, nw, mod_nan, sid, 0, 1, do_quant=True)
        self.assertTrue(torch.isfinite(ys_ad[:4]).all())
        self.assertTrue(torch.isnan(ys_ad[4:]).all())

        o_nan = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
        o_nan[5, 31] = float("nan")
        mod_ok = torch.ones(2, 6, 256, device=dev, dtype=torch.bfloat16)
        _, _, _, ys_rg, _ = sm89_res_gate_rmsnorm_adaln_quant_fwd(x_ok, o_nan, nw, mod_ok, sid)
        self.assertTrue(torch.isnan(ys_rg[5]).all())
        self.assertTrue(torch.isfinite(ys_rg[0]).all())

        # All-NaN row
        x_all_nan = torch.randn(4, 256, device=dev, dtype=torch.bfloat16)
        x_all_nan[1].fill_(float("nan"))
        _, s_all = sm89_quant_rowwise_int8(x_all_nan)
        self.assertTrue(torch.isnan(s_all[1]).all())
        self.assertTrue(torch.isfinite(s_all[0]).all())

    def test_moss_lora_e2e_gradient_and_multistep_parity(self):
        self._require_sm89()
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.params import AdapterConfig, apply_adapter
        from trainer.training.quant import QuantConfig, quantize_module

        dev = torch.device("cuda")
        torch.manual_seed(99)
        xs = [
            torch.randn(1, 16, 1, 8, 8, device=dev, dtype=torch.bfloat16),
            torch.randn(1, 16, 1, 6, 8, device=dev, dtype=torch.bfloat16),
        ]
        t = torch.tensor([0.3, 0.7], device=dev, dtype=torch.float32)
        txt = torch.randn(2, 10, 128, device=dev, dtype=torch.bfloat16)
        mask = torch.ones(2, 10, device=dev, dtype=torch.bool)
        mask[1, 7:] = False

        for preset in ("fast", "balanced"):
            for adapter_dtype in ("bfloat16", "float32"):
                with self.subTest(preset=preset, adapter_dtype=adapter_dtype):
                    def build_model():
                        torch._dynamo.reset()
                        torch.manual_seed(42)
                        torch.cuda.manual_seed_all(42)
                        m = MOSSImage(
                            MOSSParams(
                                dim=256, ffn_dim=512, num_heads=4, num_layers=5,
                                text_dim=128, latent_channels=16,
                            )
                        ).to(dev, torch.bfloat16)
                        m = quantize_module(m, QuantConfig(preset=preset), dev, torch.bfloat16)
                        apply_adapter(
                            m,
                            AdapterConfig(
                                kind="lora", rank=16, alpha=24.0, dtype=adapter_dtype,
                                moss_train_text_refiner=False,
                            ),
                        )
                        with torch.no_grad():
                            for n, p in m.named_parameters():
                                if "lora_B" in n:
                                    p.normal_(0, 0.02)
                        m.to(dev)
                        m.configure_execution(
                            gradient_checkpointing=True, compile_mode="default",
                            attention_backend="torch_varlen",
                        )
                        return m

                    def run_steps(flag: str):
                        with patch.dict(os.environ, {"BLUFLOW_SM89_KERNELS": flag}):
                            m = build_model()
                            opt = torch.optim.AdamW(
                                [p for p in m.parameters() if p.requires_grad], lr=5e-4
                            )
                            losses, grads = [], None
                            for step in range(3):
                                out = m(xs, t, (txt, mask))[0]
                                loss = sum(o.float().square().mean() for o in out) / len(out)
                                loss.backward()
                                if step == 0:
                                    grads = {
                                        n: p.grad.detach().clone()
                                        for n, p in m.named_parameters()
                                        if p.requires_grad
                                    }
                                losses.append(loss.item())
                                opt.step()
                                opt.zero_grad(set_to_none=True)
                            return losses, grads

                    losses_ref, grads_ref = run_steps("0")
                    losses_sm89, grads_sm89 = run_steps("1")
                    self.assertEqual(set(grads_sm89), set(grads_ref))
                    for n in grads_ref:
                        g0, g1 = grads_ref[n].float().flatten(), grads_sm89[n].float().flatten()
                        self.assertTrue(torch.isfinite(g1).all(), f"Non-finite grad in {n}")
                        if g0.norm() > 1e-6:
                            cos = F.cosine_similarity(g0, g1, dim=0).item()
                            self.assertGreater(cos, 0.999, f"Grad mismatch in {n}: cosine={cos:.6f}")
                    for l0, l1 in zip(losses_ref, losses_sm89):
                        self.assertLess(
                            abs(l0 - l1) / max(abs(l0), 1e-6), 2e-3,
                            f"Loss divergence: {losses_ref} vs {losses_sm89}",
                        )

    def test_moss_lora_partial_frozen_and_real_dropout_fallback(self):
        self._require_sm89()
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.params import AdapterConfig, apply_adapter
        from trainer.training.quant import QuantConfig, quantize_module

        dev = torch.device("cuda")
        with patch.dict(os.environ, {"BLUFLOW_SM89_KERNELS": "1"}):
            for dropout in (0.0, 0.2):
                with self.subTest(dropout=dropout):
                    torch._dynamo.reset()
                    torch.manual_seed(7)
                    m = MOSSImage(
                        MOSSParams(
                            dim=256, ffn_dim=512, num_heads=4, num_layers=5,
                            text_dim=128, latent_channels=16,
                        )
                    ).to(dev, torch.bfloat16)
                    m = quantize_module(m, QuantConfig(preset="fast"), dev, torch.bfloat16)
                    apply_adapter(
                        m,
                        AdapterConfig(
                            kind="lora", rank=8, alpha=8.0, dropout=dropout,
                            dtype="bfloat16", moss_train_text_refiner=False,
                        ),
                    )
                    for p in m.layers[1].parameters():
                        p.requires_grad_(False)
                    m.to(dev)
                    m.configure_execution(
                        gradient_checkpointing=True, compile_mode="default",
                        attention_backend="torch_varlen",
                    )

                    xs = [torch.randn(1, 16, 1, 8, 8, device=dev, dtype=torch.bfloat16)]
                    t = torch.tensor([0.5], device=dev)
                    txt = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
                    mask = torch.ones(1, 8, device=dev, dtype=torch.bool)
                    out = m(xs, t, (txt, mask))[0][0]
                    out.float().square().mean().backward()
                    self.assertTrue(all(p.grad is None for p in m.layers[1].parameters()))
                    # Both earlier (layer 0) and later (layer 2) trainable adapters receive finite grads
                    for idx in (0, 2):
                        grads = [p.grad for p in m.layers[idx].parameters() if p.requires_grad]
                        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                        self.assertTrue(any(g.abs().sum().item() > 0 for g in grads))

    def test_moss_full_finetune_sm89_parity_and_dynamic_m(self):
        self._require_sm89()
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.quant import QuantConfig, quantize_module

        dev = torch.device("cuda")
        torch.manual_seed(123)
        batches = [
            (
                [torch.randn(1, 16, 1, 8, 8, device=dev, dtype=torch.bfloat16)],
                torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16),
                torch.ones(1, 8, device=dev, dtype=torch.bool),
            ),
            (
                [torch.randn(1, 16, 1, 7, 9, device=dev, dtype=torch.bfloat16)],
                torch.randn(1, 7, 128, device=dev, dtype=torch.bfloat16),
                torch.ones(1, 7, device=dev, dtype=torch.bool),
            ),
        ]
        t = torch.tensor([0.5], device=dev)

        for use_hadamard in (False, True):
            with self.subTest(use_hadamard=use_hadamard):
                def run_pass(flag: str):
                    with patch.dict(os.environ, {"BLUFLOW_SM89_KERNELS": flag}):
                        torch._dynamo.reset()
                        torch.manual_seed(17)
                        torch.cuda.manual_seed_all(17)
                        m = MOSSImage(
                            MOSSParams(
                                dim=256, ffn_dim=512, num_heads=4, num_layers=4,
                                text_dim=128, latent_channels=16,
                            )
                        ).to(dev, torch.bfloat16)
                        qcfg = QuantConfig(
                            mode="training", weights_dtype="int8", group_size=-1,
                            use_quantized_matmul=True, use_hadamard=use_hadamard,
                        )
                        m = quantize_module(m, qcfg, dev, torch.bfloat16)
                        m.configure_execution(
                            gradient_checkpointing=True, compile_mode="default",
                            attention_backend="torch_varlen",
                        )
                        outs, grad_map = [], None
                        for xs, txt, mask in batches:
                            out = m(xs, t, (txt, mask))[0][0]
                            outs.append(out.detach().clone())
                            out.float().square().mean().backward()
                            if grad_map is None:
                                grad_map = {
                                    n: p.grad.detach().clone()
                                    for n, p in m.named_parameters()
                                    if p.grad is not None
                                }
                            m.zero_grad(set_to_none=True)
                        return outs, grad_map

                outs_ref, grads_ref = run_pass("0")
                outs_sm89, grads_sm89 = run_pass("1")
                for o0, o1 in zip(outs_ref, outs_sm89):
                    self.assertTrue(torch.equal(o0, o1))
                self.assertEqual(set(grads_sm89), set(grads_ref))
                for n in grads_ref:
                    g0, g1 = grads_ref[n].float().flatten(), grads_sm89[n].float().flatten()
                    self.assertTrue(torch.isfinite(g1).all(), f"Non-finite grad in {n}")
                    if g0.norm() > 1e-5:
                        cos = F.cosine_similarity(g0, g1, dim=0).item()
                        self.assertGreater(cos, 0.99, f"Full-FT grad mismatch in {n}: cosine={cos:.6f}")

    def test_moss_full_finetune_group_size_minus_two_safe(self):
        """B6: tensor-wise group_size=-2 ([1, 1] scale) must not read out of bounds in backward."""
        self._require_sm89()
        from trainer.modeling.moss_image import MOSSImage, MOSSParams
        from trainer.training.quant import QuantConfig, quantize_module

        dev = torch.device("cuda")
        torch.manual_seed(29)
        xs = [torch.randn(1, 16, 1, 8, 8, device=dev, dtype=torch.bfloat16)]
        t = torch.tensor([0.5], device=dev)
        txt = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
        mask = torch.ones(1, 8, device=dev, dtype=torch.bool)

        def run(flag: str):
            with patch.dict(os.environ, {"BLUFLOW_SM89_KERNELS": flag}):
                torch._dynamo.reset()
                torch.manual_seed(31)
                torch.cuda.manual_seed_all(31)
                m = MOSSImage(
                    MOSSParams(
                        dim=256, ffn_dim=512, num_heads=4, num_layers=4,
                        text_dim=128, latent_channels=16,
                    )
                ).to(dev, torch.bfloat16)
                qcfg = QuantConfig(
                    mode="training", weights_dtype="int8", group_size=-2,
                    use_quantized_matmul=True, use_hadamard=False,
                    use_stochastic_rounding=True,
                )
                m = quantize_module(m, qcfg, dev, torch.bfloat16)
                self.assertEqual(m.layers[1].proj["q"].weight.scale.numel(), 1)
                m.configure_execution(gradient_checkpointing=False, compile_mode=None)
                out = m(xs, t, (txt, mask))[0][0]
                out.float().square().mean().backward()
                return out.detach().clone(), {
                    n: p.grad.detach().clone()
                    for n, p in m.named_parameters()
                    if p.grad is not None
                }

        out_ref, grads_ref = run("0")
        out_sm89, grads_sm89 = run("1")
        self.assertTrue(torch.equal(out_ref, out_sm89))
        self.assertEqual(set(grads_sm89), set(grads_ref))
        for n, g0 in grads_ref.items():
            g1 = grads_sm89[n]
            self.assertTrue(torch.isfinite(g1).all(), f"Non-finite grad in {n}")
            if g0.float().norm() > 1e-5:
                cos = F.cosine_similarity(g0.float().flatten(), g1.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.999, f"group_size=-2 grad mismatch in {n}: {cos:.6f}")


if __name__ == "__main__":
    unittest.main()
