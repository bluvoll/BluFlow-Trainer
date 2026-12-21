"""Regression tests for Simple Training Mode, checkpoint compat guard, Session/RPC, and Qt GUI."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from safetensors.torch import save_file
import torch

from trainer.electron_backend.__main__ import Server
from trainer.gui import bridge
from trainer.training.config import load_config
from trainer.ui_core.config import evaluate, normalize
from trainer.ui_core.preferences import Preferences
from trainer.ui_core.session import Session
from trainer.ui_core.simple_mode import (
    apply_simple_patch,
    clear_checkpoint_compat_cache,
    derive_simple_view,
    detect_expert_settings,
    inspect_checkpoint_compat,
    simple_defaults,
    windows_flash_attn_error,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FUKURO_TOML = REPO_ROOT / "configs" / "fukuro-MossImage-LoCON-Multires-1280px-v1.1-test.toml"
SPIDER_TOML = REPO_ROOT / "configs" / "Spider-Apple-Mokon-MossImage-LoCON-Multires-1384px.toml"


def _roundtrip_load_config(flat: dict, folder: Path, name: str = "cfg.toml"):
    path = folder / name
    bridge.write_toml(path, bridge.prune_defaults(flat))
    return load_config(path), path


def _write_comfy_quant_safetensors(path: Path, metadata: dict) -> None:
    payload = torch.tensor(list(json.dumps(metadata).encode("utf-8")), dtype=torch.uint8)
    save_file(
        {
            "layers.0.proj.q.weight": torch.zeros((4, 4), dtype=torch.int8),
            "layers.0.proj.q.comfy_quant": payload,
        },
        str(path),
    )


class TestSimpleModeDefaults(unittest.TestCase):
    def test_simple_defaults_linux_and_windows_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()

            for platform, expected_attn in (("linux", "torch_varlen"), ("win32", "flash_attn_2")):
                flat = simple_defaults(platform)
                self.assertEqual(detect_expert_settings(flat), [])
                view = derive_simple_view(flat, platform=platform)
                self.assertIn("UINT8 cached Qwen3.5", view["defaultsSummary"])
                self.assertNotIn("BF16 cached Qwen3.5", view["defaultsSummary"])
                flat_with_data = flat | {"dataset.path": str(images)}
                cfg, saved_path = _roundtrip_load_config(
                    flat_with_data, root, f"defaults-{platform}.toml"
                )
                reloaded_raw = bridge.flatten(bridge.read_toml(saved_path))
                reloaded = normalize(
                    bridge.defaults(reloaded_raw.get("optimizer.kind", "adamw")) | reloaded_raw
                )
                self.assertEqual(detect_expert_settings(reloaded), [])

                self.assertEqual(cfg.train.model_family, "moss_image")
                self.assertEqual(cfg.train.dtype, "bfloat16")
                self.assertEqual(cfg.train.compile, "default")
                self.assertEqual(cfg.train.moss_qkv_format, "separated")
                self.assertTrue(cfg.train.cache_text_embeddings)
                self.assertEqual(cfg.train.caption_variations, 15)
                self.assertTrue(cfg.train.pack_resolutions)
                self.assertEqual(cfg.train.pack_mode, "samples")
                self.assertEqual(cfg.train.attention_backend, expected_attn)
                self.assertEqual(cfg.train.epochs, 10)
                self.assertIsNone(cfg.train.max_steps)
                self.assertEqual(cfg.train.batch_size, 4)

                self.assertEqual(cfg.adapter.kind, "lora")
                self.assertEqual(cfg.adapter.rank, 16)
                self.assertEqual(cfg.adapter.alpha, 16.0)
                self.assertEqual(cfg.adapter.dtype, "bfloat16")
                self.assertEqual(cfg.adapter.loraplus_lr_ratio, 1.0)
                self.assertFalse(cfg.adapter.moss_train_text_refiner)

                self.assertEqual(cfg.quant.preset, "standard")
                self.assertEqual(cfg.quant.mode, "frozen")
                self.assertEqual(cfg.quant.weights_dtype, "uint8")
                self.assertFalse(cfg.quant.use_quantized_matmul)
                self.assertFalse(cfg.quant.use_hadamard)
                self.assertEqual(cfg.quant.group_size, 0)
                self.assertFalse(cfg.quant.use_stochastic_rounding)
                self.assertTrue(cfg.quant.quantize_text_encoder)
                self.assertEqual(cfg.quant.text_encoder_weights_dtype, "uint8")

                self.assertEqual(cfg.flow.timestep_sample_method, "moss")
                self.assertTrue(cfg.flow.res_shift)
                self.assertEqual(cfg.flow.hf_scale, 0.0)

                self.assertEqual(cfg.optimizer.kind, "adamw8bit")
                self.assertAlmostEqual(cfg.optimizer.lr, 4e-4)
                self.assertTrue(cfg.optimizer.quantize_state)
                self.assertTrue(cfg.optimizer.use_kahan)

                self.assertEqual(cfg.schedule.kind, "rerex")
                self.assertEqual(cfg.schedule.warmup_steps, 5)

                self.assertEqual(cfg.dataset.source, "latents")
                self.assertEqual(cfg.dataset.resolution, 1024)
                self.assertIsNone(cfg.dataset.resolutions)
                self.assertEqual(cfg.dataset.bucket_reso_steps, 32)
                self.assertEqual(cfg.dataset.tier_collapse, "dedup")
                self.assertFalse(cfg.resolution_schedule.enabled)

        # Non-default text-encoder quantization settings are flagged, while 8-bit defaults stay clean.
        base_te = simple_defaults("linux")
        for ok_dtype in (None, "uint8", "int8"):
            self.assertEqual(
                detect_expert_settings(base_te | {"quant.text_encoder_weights_dtype": ok_dtype}),
                [],
            )
        unquant_reasons = "\n".join(
            detect_expert_settings(base_te | {"quant.quantize_text_encoder": False})
        ).lower()
        self.assertIn("quantize_text_encoder", unquant_reasons)
        int4_reasons = "\n".join(
            detect_expert_settings(base_te | {"quant.text_encoder_weights_dtype": "int4"})
        ).lower()
        self.assertIn("int4", int4_reasons)

    def test_windows_flash_attn_missing_blocks_packed_and_falls_back_in_bucketing(self):
        flat = simple_defaults("win32") | {"dataset.path": "/tmp/images"}
        err = windows_flash_attn_error(flat, platform="win32", flash_attn_available=False)
        self.assertIsNotNone(err)
        self.assertIn("flash_attn", err)

        view_missing = derive_simple_view(flat, platform="win32", flash_attn_available=False)
        self.assertTrue(any("flash_attn" in msg for msg in view_missing["compatErrors"]))
        self.assertFalse(view_missing["flashAttnAvailable"])

        view_present = derive_simple_view(flat, platform="win32", flash_attn_available=True)
        self.assertEqual(view_present["compatErrors"], [])
        self.assertTrue(view_present["flashAttnAvailable"])

        # Switching to Bucketing on Windows without flash_attn uses sdpa and clears the error.
        bucketing_flat, _ = apply_simple_patch(
            flat,
            {"batchingMode": "bucketing"},
            platform="win32",
            flash_attn_available=False,
        )
        self.assertFalse(bucketing_flat["train.pack_resolutions"])
        self.assertEqual(bucketing_flat["train.attention_backend"], "sdpa")
        self.assertIsNone(
            windows_flash_attn_error(bucketing_flat, platform="win32", flash_attn_available=False)
        )

        # With flash_attn installed on Windows, Bucketing can use flash_attn_2 cleanly.
        bucketing_fa, _ = apply_simple_patch(
            flat,
            {"batchingMode": "bucketing"},
            platform="win32",
            flash_attn_available=True,
        )
        self.assertEqual(bucketing_fa["train.attention_backend"], "flash_attn_2")
        self.assertIsNone(
            windows_flash_attn_error(bucketing_fa, platform="win32", flash_attn_available=True)
        )


class TestCheckpointCompatGuard(unittest.TestCase):
    def setUp(self):
        clear_checkpoint_compat_cache()

    def test_accepts_bf16_fp16_fp32_transformer_and_text_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, dtype in (
                ("bf16", torch.bfloat16),
                ("fp16", torch.float16),
                ("fp32", torch.float32),
            ):
                p = root / f"model_{label}.safetensors"
                save_file({"layers.0.proj.q.weight": torch.zeros((4, 4), dtype=dtype)}, str(p))
                for role in ("transformer", "text_encoder"):
                    ok, err = inspect_checkpoint_compat(str(p), role)
                    self.assertTrue(ok, f"Expected {label} {role} to pass, got: {err}")
                    self.assertIsNone(err)

            # Missing path fallback checks filename hint only for convrot.
            ok_missing, err_missing = inspect_checkpoint_compat(
                str(root / "missing_bf16.safetensors"), "transformer"
            )
            self.assertTrue(ok_missing)
            self.assertIsNone(err_missing)
            ok_hint, err_hint = inspect_checkpoint_compat(
                str(root / "missing_int8_convrot.safetensors"), "transformer"
            )
            self.assertFalse(ok_hint)
            self.assertIn("ConvRot", err_hint or "")

    def test_blocks_comfy_quant_formats_for_transformer_and_text_encoder(self):
        cases = (
            ("convrot", {"format": "int8_convrot", "convrot": True}, "int8_convrot"),
            ("convrot_flag", {"format": "custom_i8", "convrot": True}, "convrot"),
            ("tensorwise", {"format": "int8_tensorwise"}, "int8_tensorwise"),
            ("asym_w4a8", {"format": "asym_w4a8_int8"}, "asym_w4a8_int8"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, meta, expected_token in cases:
                p = root / f"{name}.safetensors"
                _write_comfy_quant_safetensors(p, meta)
                for role in ("transformer", "text_encoder"):
                    ok, err = inspect_checkpoint_compat(str(p), role)
                    self.assertFalse(ok, f"Expected {name} {role} to be blocked")
                    self.assertIsNotNone(err)
                    self.assertIn(expected_token, err)

    def test_blocks_raw_quantized_weight_dtypes_for_both_roles(self):
        dtypes = [("int8", torch.int8, "I8"), ("uint8", torch.uint8, "U8")]
        if hasattr(torch, "float8_e4m3fn"):
            dtypes.append(("fp8", torch.float8_e4m3fn, "F8_E4M3"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, dtype, expected_dtype in dtypes:
                p = root / f"raw_{label}.safetensors"
                save_file({"model.layers.0.weight": torch.zeros((4, 4), dtype=dtype)}, str(p))
                for role in ("transformer", "text_encoder"):
                    ok, err = inspect_checkpoint_compat(str(p), role)
                    self.assertFalse(ok, f"Expected raw {label} {role} to be blocked")
                    self.assertIsNotNone(err)
                    self.assertIn(expected_dtype, err)

    def test_sharded_directory_inspection_and_mtime_cache_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "transformer"
            shard_dir.mkdir()
            s0 = shard_dir / "shard0.safetensors"
            s1 = shard_dir / "shard1.safetensors"
            save_file({"layers.0.proj.q.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(s0))
            _write_comfy_quant_safetensors(s1, {"format": "int8_convrot", "convrot": True})
            (shard_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "layers.0.proj.q.weight": "shard0.safetensors",
                            "layers.1.proj.q.weight": "shard1.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            ok, err = inspect_checkpoint_compat(str(shard_dir), "transformer")
            self.assertFalse(ok)
            self.assertIn("int8_convrot", err or "")

            # Replace shard1 with BF16 (different content/size) and verify cache refreshes cleanly.
            save_file({"layers.1.proj.q.weight": torch.zeros((8, 8), dtype=torch.bfloat16)}, str(s1))
            ok_after, err_after = inspect_checkpoint_compat(str(shard_dir), "transformer")
            self.assertTrue(ok_after, f"Expected refreshed sharded dir to pass, got: {err_after}")
            self.assertIsNone(err_after)

    def test_evaluate_blocks_convrot_in_simple_and_expert_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tf_bad = root / "moss_convrot.safetensors"
            te_bad = root / "qwen_convrot.safetensors"
            _write_comfy_quant_safetensors(tf_bad, {"format": "int8_convrot", "convrot": True})
            _write_comfy_quant_safetensors(te_bad, {"format": "int8_convrot", "convrot": True})

            base = simple_defaults("linux") | {"dataset.path": str(root)}

            # Pre-quantized transformer adds a blocking error advisory in BOTH simple and expert modes.
            tf_flat = base | {"train.transformer_path": str(tf_bad)}
            ev_tf_simple = evaluate(tf_flat, ui_mode="simple")
            ev_tf_expert = evaluate(tf_flat, ui_mode="expert")
            self.assertTrue(any(lvl == "error" and "int8_convrot" in m for lvl, m in ev_tf_simple["advisories"]))
            self.assertTrue(any(lvl == "error" and "int8_convrot" in m for lvl, m in ev_tf_expert["advisories"]))

            # Pre-quantized text encoder adds a blocking error advisory in Simple Mode.
            te_flat = base | {"train.text_encoder_path": str(te_bad)}
            ev_te_simple = evaluate(te_flat, ui_mode="simple")
            ev_te_expert = evaluate(te_flat, ui_mode="expert")
            self.assertTrue(any(lvl == "error" and "int8_convrot" in m for lvl, m in ev_te_simple["advisories"]))
            self.assertFalse(any(lvl == "error" and "int8_convrot" in m for lvl, m in ev_te_expert["advisories"]))


class TestSimplePatchRoundTrips(unittest.TestCase):
    def test_directory_vs_single_files_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            models = root / "models"
            models.mkdir()
            tf = models / "moss_bf16.safetensors"
            te = models / "qwen_bf16.safetensors"
            vae = models / "moss_vae.safetensors"
            for p in (tf, te, vae):
                save_file({"w.weight": torch.zeros((2, 2), dtype=torch.bfloat16)}, str(p))

            flat = simple_defaults("linux") | {"dataset.path": str(images)}
            single_flat, _ = apply_simple_patch(
                flat,
                {
                    "modelSourceMode": "single_files",
                    "transformerPath": str(tf),
                    "textEncoderPath": str(te),
                    "vaePath": str(vae),
                },
                platform="linux",
            )
            self.assertEqual(single_flat["train.model_family"], "moss_image")
            self.assertEqual(single_flat["train.model_path"], str(models))
            self.assertEqual(single_flat["train.transformer_path"], str(tf))
            self.assertEqual(single_flat["train.text_encoder_path"], str(te))
            self.assertEqual(single_flat["train.vae_path"], str(vae))
            cfg, _ = _roundtrip_load_config(single_flat, root, "single_files.toml")
            self.assertEqual(cfg.train.model_path, str(models))
            self.assertEqual(cfg.train.transformer_path, str(tf))
            self.assertEqual(cfg.train.text_encoder_path, str(te))
            self.assertEqual(cfg.train.vae_path, str(vae))

            dir_flat, _ = apply_simple_patch(
                single_flat,
                {"modelSourceMode": "directory", "modelPath": str(models)},
                platform="linux",
            )
            self.assertIsNone(dir_flat["train.transformer_path"])
            self.assertIsNone(dir_flat["train.text_encoder_path"])
            self.assertIsNone(dir_flat["train.vae_path"])
            self.assertEqual(dir_flat["train.model_path"], str(models))
            cfg_dir, _ = _roundtrip_load_config(dir_flat, root, "directory.toml")
            self.assertIsNone(cfg_dir.train.transformer_path)
            self.assertEqual(cfg_dir.train.model_path, str(models))

    def test_single_and_multi_dataset_with_repeats_and_subset_metadata_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1, d2 = root / "ds1", root / "ds2"
            d1.mkdir()
            d2.mkdir()
            flat = simple_defaults("linux")

            # Single dataset with repeats == 1 -> dataset.path
            f1, _ = apply_simple_patch(flat, {"datasets": [{"path": str(d1), "num_repeats": 1}]})
            self.assertEqual(f1["dataset.path"], str(d1))
            self.assertEqual(f1["dataset.subsets"], [])
            cfg1, _ = _roundtrip_load_config(f1, root, "ds_single.toml")
            self.assertEqual(cfg1.dataset.path, str(d1))

            # Single dataset with repeats == 3 -> dataset.subsets
            f2, _ = apply_simple_patch(f1, {"datasets": [{"path": str(d1), "num_repeats": 3}]})
            self.assertIsNone(f2["dataset.path"])
            self.assertEqual(f2["dataset.subsets"], [{"path": str(d1), "num_repeats": 3}])
            cfg2, _ = _roundtrip_load_config(f2, root, "ds_repeat.toml")
            self.assertEqual(len(cfg2.dataset.subsets), 1)
            self.assertEqual(cfg2.dataset.subsets[0].num_repeats, 3)

            # Multi-dataset with repeats
            f3, _ = apply_simple_patch(
                f2,
                {
                    "datasets": [
                        {"path": str(d1), "num_repeats": 2},
                        {"path": str(d2), "num_repeats": 0.5},
                    ]
                },
            )
            cfg3, _ = _roundtrip_load_config(f3, root, "ds_multi.toml")
            self.assertEqual(len(cfg3.dataset.subsets), 2)
            self.assertEqual(cfg3.dataset.subsets[0].num_repeats, 2)
            self.assertAlmostEqual(cfg3.dataset.subsets[1].num_repeats, 0.5)

            # Preserve untouched subset metadata (texture=False, mask_path) on matching path.
            f_meta = copy.deepcopy(f3)
            f_meta["dataset.subsets"][0]["texture"] = False
            f_meta["dataset.subsets"][0]["mask_path"] = str(root / "masks")
            f4, _ = apply_simple_patch(
                f_meta,
                {"datasets": [{"path": str(d1), "num_repeats": 4}]},
            )
            self.assertEqual(len(f4["dataset.subsets"]), 1)
            self.assertEqual(f4["dataset.subsets"][0]["num_repeats"], 4)
            self.assertIs(f4["dataset.subsets"][0]["texture"], False)
            self.assertEqual(f4["dataset.subsets"][0]["mask_path"], str(root / "masks"))

    def test_all_resolution_and_batching_combinations_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            base = simple_defaults("linux") | {"dataset.path": str(images)}

            # 1. Single Res + Bucketing
            s_bkt, _ = apply_simple_patch(
                base,
                {
                    "batchingMode": "bucketing",
                    "resolutionMode": "single",
                    "resolutionRows": [{"resolution": 1024, "batch_size": 2}],
                },
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(s_bkt, root, "single_bkt.toml")
            self.assertFalse(cfg.train.pack_resolutions)
            self.assertEqual(cfg.dataset.resolution, 1024)
            self.assertEqual(cfg.train.batch_size, 2)

            # 2. Single Res + Packed
            s_pk, _ = apply_simple_patch(
                base,
                {
                    "batchingMode": "packed",
                    "resolutionMode": "single",
                    "resolutionRows": [{"resolution": 1024, "batch_size": 4}],
                },
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(s_pk, root, "single_pk.toml")
            self.assertTrue(cfg.train.pack_resolutions)
            self.assertEqual(cfg.train.attention_backend, "torch_varlen")
            self.assertEqual(cfg.train.batch_size, 4)

            # 3. Multi-Res + Bucketing (per-tier batch_size map)
            m_bkt, _ = apply_simple_patch(
                base,
                {
                    "batchingMode": "bucketing",
                    "resolutionMode": "multires",
                    "resolutionRows": [
                        {"resolution": 768, "batch_size": 6},
                        {"resolution": 1024, "batch_size": 4},
                    ],
                },
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(m_bkt, root, "multires_bkt.toml")
            self.assertFalse(cfg.train.pack_resolutions)
            self.assertEqual(cfg.dataset.resolutions, [768, 1024])
            self.assertEqual(cfg.train.batch_size, {768: 6, 1024: 4})

            # 4. Multi-Res + Packed (reconciles mixed batch sizes to scalar with note)
            m_pk, notes = apply_simple_patch(
                base,
                {
                    "batchingMode": "packed",
                    "resolutionMode": "multires",
                    "resolutionRows": [
                        {"resolution": 768, "batch_size": 6},
                        {"resolution": 1024, "batch_size": 4},
                    ],
                },
                platform="linux",
            )
            self.assertTrue(any("shared batch size" in n for n in notes))
            cfg, _ = _roundtrip_load_config(m_pk, root, "multires_pk.toml")
            self.assertTrue(cfg.train.pack_resolutions)
            self.assertEqual(cfg.dataset.resolutions, [768, 1024])
            self.assertEqual(cfg.train.batch_size, 6)

            # 5. Staged (steps)
            st_steps, _ = apply_simple_patch(
                base,
                {
                    "resolutionMode": "staged",
                    "stageUnit": "steps",
                    "lengthUnit": "steps",
                    "lengthValue": 600,
                    "resolutionRows": [
                        {"resolution": 512, "batch_size": 8, "share": 0.2, "lr_mul": 0.8},
                        {"resolution": 768, "batch_size": 6, "share": 0.3, "lr_mul": 0.9},
                        {"resolution": 1024, "batch_size": 4, "share": 0.5, "lr_mul": 1.0},
                    ],
                },
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(st_steps, root, "staged_steps.toml")
            self.assertTrue(cfg.resolution_schedule.enabled)
            self.assertEqual(cfg.resolution_schedule.unit, "steps")
            self.assertEqual(cfg.train.max_steps, 600)
            self.assertEqual(cfg.train.batch_size, {512: 8, 768: 6, 1024: 4})
            self.assertEqual([s.resolution for s in cfg.resolution_schedule.stages], [512, 768, 1024])

            # 6. Staged (epochs)
            st_epochs, _ = apply_simple_patch(
                st_steps,
                {"stageUnit": "epochs", "lengthUnit": "epochs", "lengthValue": 12},
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(st_epochs, root, "staged_epochs.toml")
            self.assertEqual(cfg.resolution_schedule.unit, "epochs")
            self.assertEqual(cfg.train.epochs, 12)
            self.assertIsNone(cfg.train.max_steps)

            # 7. Staged (stage_epochs)
            st_se, _ = apply_simple_patch(
                st_epochs,
                {
                    "stageUnit": "stage_epochs",
                    "resolutionRows": [
                        {"resolution": 512, "batch_size": 8, "epochs": 2.0, "lr_mul": 0.8},
                        {"resolution": 768, "batch_size": 6, "epochs": 3.0, "lr_mul": 0.9},
                        {"resolution": 1024, "batch_size": 4, "epochs": 5.0, "lr_mul": 1.0},
                    ],
                },
                platform="linux",
            )
            cfg, _ = _roundtrip_load_config(st_se, root, "staged_stage_epochs.toml")
            self.assertEqual(cfg.resolution_schedule.unit, "stage_epochs")
            self.assertIsNone(cfg.train.max_steps)
            self.assertEqual([s.epochs for s in cfg.resolution_schedule.stages], [2.0, 3.0, 5.0])

    def test_bucketing_to_staged_and_back_auto_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()

            for platform, expected_attn in (("linux", "torch_varlen"), ("win32", "flash_attn_2")):
                start = simple_defaults(platform) | {
                    "dataset.path": str(images),
                    "dataset.source": "images",
                    "train.pack_resolutions": False,
                    "train.attention_backend": "sdpa",
                    "flow.use_ot": True,
                    "optimizer.fused_optimizer_groups": 2,
                }
                staged, notes = apply_simple_patch(
                    start,
                    {"resolutionMode": "staged"},
                    platform=platform,
                    flash_attn_available=True,
                )
                self.assertTrue(staged["train.pack_resolutions"])
                self.assertEqual(staged["train.pack_mode"], "samples")
                self.assertEqual(staged["train.attention_backend"], expected_attn)
                self.assertEqual(staged["dataset.source"], "latents")
                self.assertFalse(staged["flow.use_ot"])
                self.assertEqual(staged["optimizer.fused_optimizer_groups"], 0)
                self.assertTrue(staged["resolution_schedule.enabled"])
                self.assertTrue(any("Packed Native" in n for n in notes))
                cfg, _ = _roundtrip_load_config(staged, root, f"override-{platform}.toml")
                self.assertTrue(cfg.resolution_schedule.enabled)
                self.assertEqual(cfg.train.attention_backend, expected_attn)

                # Switching back to Bucketing while in Staged reconciles to Multi-Res cleanly.
                back_bkt, back_notes = apply_simple_patch(
                    staged,
                    {"batchingMode": "bucketing"},
                    platform=platform,
                    flash_attn_available=True,
                )
                self.assertFalse(back_bkt["train.pack_resolutions"])
                self.assertFalse(back_bkt["resolution_schedule.enabled"])
                self.assertTrue(any("Multi-Res" in n for n in back_notes))
                cfg_back, _ = _roundtrip_load_config(back_bkt, root, f"back-{platform}.toml")
                self.assertFalse(cfg_back.resolution_schedule.enabled)
                self.assertFalse(cfg_back.train.pack_resolutions)

    def test_rank_alpha_sync_and_full_ft_to_lora_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()

            # Rank syncs alpha when alpha == rank.
            base = simple_defaults("linux") | {"dataset.path": str(images)}
            r32, _ = apply_simple_patch(base, {"rank": 32})
            self.assertEqual(r32["adapter.rank"], 32)
            self.assertEqual(r32["adapter.alpha"], 32.0)

            # Custom alpha != rank is preserved when rank changes.
            custom_alpha = base | {"adapter.alpha": 8.0}
            r64, _ = apply_simple_patch(custom_alpha, {"rank": 64})
            self.assertEqual(r64["adapter.rank"], 64)
            self.assertEqual(r64["adapter.alpha"], 8.0)

            # Editing rank on a Full-FT training-quant config reconciles to LoRA + Standard SDNQ.
            fft = base | {
                "adapter.kind": "none",
                "quant.preset": "custom",
                "quant.mode": "training",
                "quant.weights_dtype": "int8",
                "quant.group_size": -1,
                "quant.use_quantized_matmul": True,
            }
            converted, notes = apply_simple_patch(fft, {"rank": 16})
            self.assertEqual(converted["adapter.kind"], "lora")
            self.assertEqual(converted["quant.preset"], "standard")
            self.assertEqual(converted["quant.mode"], "frozen")
            self.assertTrue(any("LoRA" in n for n in notes))
            cfg, _ = _roundtrip_load_config(converted, root, "fft_to_lora.toml")
            self.assertEqual(cfg.adapter.kind, "lora")
            self.assertEqual(cfg.quant.preset, "standard")

    def test_caption_modes_mixed_weights_augmentations_and_load_config_roundtrips(self):
        from trainer.data.caption import MIX_DEFAULTS
        from trainer.ui_core.simple_mode import SIMPLE_CAPTION_MODES, SIMPLE_MIXED_MODES

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            base = simple_defaults("linux") | {"dataset.path": str(images)}

            default_view = derive_simple_view(base, platform="linux")
            self.assertEqual(default_view["captionVariations"], 15)
            self.assertEqual(default_view["captionMode"], "tags")
            self.assertEqual(default_view["mixedWeights"], {})
            self.assertFalse(default_view["shuffleTags"])
            self.assertEqual(default_view["shuffleKeepFirstN"], 0)
            self.assertAlmostEqual(default_view["tagDropout"], 0.0)
            self.assertEqual(default_view["minTagsKept"], 3)
            self.assertAlmostEqual(default_view["captionDropout"], 0.0)
            self.assertEqual(default_view["protectedTags"], [])
            self.assertFalse(default_view["nlShuffleSentences"])
            self.assertFalse(default_view["nlKeepFirstSentence"])

            # Every caption mode round-trips through load_config() with zero false-positive expert flags.
            self.assertEqual(
                SIMPLE_CAPTION_MODES,
                ("tags", "nl", "mixed", "mixed_json", "mixed_json_layout"),
            )
            for mode in SIMPLE_CAPTION_MODES:
                patched, _ = apply_simple_patch(base, {"captionMode": mode}, platform="linux")
                view = derive_simple_view(patched, platform="linux")
                self.assertEqual(view["captionMode"], mode)
                if mode in SIMPLE_MIXED_MODES:
                    expected_keys = list(MIX_DEFAULTS[mode].keys())
                    self.assertEqual(list(view["mixedWeights"].keys()), expected_keys)
                    custom_weights = {
                        k: (70.0 if i == 0 else (30.0 if i == 1 else 0.0))
                        for i, k in enumerate(expected_keys)
                    }
                    patched, _ = apply_simple_patch(
                        patched, {"mixedWeights": custom_weights}, platform="linux"
                    )
                else:
                    self.assertEqual(view["mixedWeights"], {})
                self.assertEqual(detect_expert_settings(patched), [])
                cfg, saved_path = _roundtrip_load_config(patched, root, f"cap_{mode}.toml")
                self.assertEqual(cfg.dataset.caption.caption_mode, mode)
                if mode in SIMPLE_MIXED_MODES:
                    expected_keys = list(MIX_DEFAULTS[mode].keys())
                    active_weights = {
                        k: float(v)
                        for k, v in cfg.dataset.caption.mixed_weights.items()
                        if float(v) > 0
                    }
                    self.assertEqual(
                        active_weights,
                        {expected_keys[0]: 70.0, expected_keys[1]: 30.0},
                    )
                reloaded_raw = bridge.flatten(bridge.read_toml(saved_path))
                reloaded = normalize(
                    bridge.defaults(reloaded_raw.get("optimizer.kind", "adamw")) | reloaded_raw
                )
                self.assertEqual(detect_expert_settings(reloaded), [])
                if mode in SIMPLE_MIXED_MODES:
                    reloaded_weights = derive_simple_view(reloaded, platform="linux")["mixedWeights"]
                    self.assertEqual(reloaded_weights, custom_weights)

            # Full augmentation patch (camelCase + comma-separated protectedTags) round-trips cleanly.
            aug_flat, _ = apply_simple_patch(
                base,
                {
                    "captionVariations": 24,
                    "captionMode": "mixed",
                    "mixedWeights": {"tags": 40, "nl": 30, "tags_nl": 20, "nl_tags": 10},
                    "shuffleTags": True,
                    "shuffleKeepFirstN": 2,
                    "tagDropout": 0.15,
                    "minTagsKept": 4,
                    "captionDropout": 0.1,
                    "protectedTags": "1girl, Masterpiece, 1girl ",
                    "nlShuffleSentences": True,
                    "nlKeepFirstSentence": True,
                },
                platform="linux",
            )
            aug_view = derive_simple_view(aug_flat, platform="linux")
            self.assertEqual(aug_view["protectedTags"], ["1girl", "masterpiece"])
            self.assertEqual(detect_expert_settings(aug_flat), [])
            cfg_aug, aug_path = _roundtrip_load_config(aug_flat, root, "cap_aug.toml")
            self.assertEqual(cfg_aug.train.caption_variations, 24)
            self.assertEqual(cfg_aug.dataset.caption.caption_mode, "mixed")
            self.assertEqual(
                cfg_aug.dataset.caption.mixed_weights,
                {"tags": 40, "nl": 30, "tags_nl": 20, "nl_tags": 10},
            )
            self.assertTrue(cfg_aug.dataset.caption.shuffle_tags)
            self.assertEqual(cfg_aug.dataset.caption.shuffle_keep_first_n, 2)
            self.assertAlmostEqual(cfg_aug.dataset.caption.tag_dropout_percent, 0.15)
            self.assertEqual(cfg_aug.dataset.caption.min_tags_kept, 4)
            self.assertAlmostEqual(cfg_aug.dataset.caption.caption_dropout_percent, 0.1)
            self.assertEqual(cfg_aug.dataset.caption.protected_tags, {"1girl", "masterpiece"})
            self.assertTrue(cfg_aug.dataset.caption.nl_shuffle_sentences)
            self.assertTrue(cfg_aug.dataset.caption.nl_keep_first_sentence)
            reloaded_aug_raw = bridge.flatten(bridge.read_toml(aug_path))
            reloaded_aug = normalize(
                bridge.defaults(reloaded_aug_raw.get("optimizer.kind", "adamw")) | reloaded_aug_raw
            )
            self.assertEqual(detect_expert_settings(reloaded_aug), [])

            # Snake_case patch aliases and list protected_tags also work cleanly.
            snake_flat, _ = apply_simple_patch(
                base,
                {
                    "caption_variations": 12,
                    "shuffle_tags": True,
                    "shuffle_keep_first_n": 1,
                    "tag_dropout_percent": 0.05,
                    "min_tags_kept": 2,
                    "caption_dropout_percent": 0.05,
                    "protected_tags": ["Solo", "Artist_Tag"],
                    "nl_shuffle_sentences": True,
                    "nl_keep_first_sentence": True,
                },
                platform="linux",
            )
            snake_view = derive_simple_view(snake_flat, platform="linux")
            self.assertEqual(snake_view["captionVariations"], 12)
            self.assertEqual(snake_view["protectedTags"], ["artist_tag", "solo"])

    def test_caption_variations_auto_bump_from_zero_and_explicit_zero_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            base = simple_defaults("linux") | {"dataset.path": str(images)}

            static_flat, _ = apply_simple_patch(base, {"captionVariations": 0}, platform="linux")
            self.assertEqual(static_flat["train.caption_variations"], 0)
            cfg_static, _ = _roundtrip_load_config(static_flat, root, "cap_static.toml")
            self.assertEqual(cfg_static.train.caption_variations, 0)

            # Enabling any varying caption mode or augmentation from 0 auto-bumps to 15 with an autoNote.
            triggers = (
                ("mixed", {"captionMode": "mixed"}),
                ("shuffle", {"shuffleTags": True}),
                ("tag_drop", {"tagDropout": 0.1}),
                ("cap_drop", {"captionDropout": 0.1}),
                ("nl_shuffle", {"nlShuffleSentences": True}),
            )
            for label, patch in triggers:
                bumped, notes = apply_simple_patch(static_flat, patch, platform="linux")
                self.assertEqual(bumped["train.caption_variations"], 15, f"{label} did not auto-bump")
                self.assertTrue(
                    any("15" in n for n in notes),
                    f"Expected autoNote mentioning 15 for {label}, got: {notes}",
                )
                cfg_b, _ = _roundtrip_load_config(bumped, root, f"bumped_{label}.toml")
                self.assertEqual(cfg_b.train.caption_variations, 15)

            # Explicitly setting captionVariations=0 while augmentations are active keeps 0 + explanatory note,
            # and validate_static_captions flags it invalid so the user sees why >=1 is required.
            shuf_flat, _ = apply_simple_patch(base, {"shuffleTags": True}, platform="linux")
            zero_explicit, zero_notes = apply_simple_patch(
                shuf_flat, {"captionVariations": 0}, platform="linux"
            )
            self.assertEqual(zero_explicit["train.caption_variations"], 0)
            self.assertTrue(zero_notes)
            ev_zero = evaluate(zero_explicit, ui_mode="simple")
            self.assertFalse(ev_zero["valid"])

            # Setting captionVariations > 0 on an uncached Expert TOML auto-enables cache_text_embeddings.
            uncached = base | {"train.cache_text_embeddings": False, "train.caption_variations": 0}
            cached_again, cache_notes = apply_simple_patch(
                uncached, {"captionVariations": 10}, platform="linux"
            )
            self.assertTrue(cached_again["train.cache_text_embeddings"])
            self.assertEqual(cached_again["train.caption_variations"], 10)
            self.assertTrue(cache_notes)


class TestExpertTomlDetectionAndPreservation(unittest.TestCase):
    def _load_flat(self, path: Path) -> dict:
        raw = bridge.flatten(bridge.read_toml(path))
        return normalize(bridge.defaults(raw.get("optimizer.kind", "adamw")) | raw)

    def test_fukuro_expert_toml_detected_and_preserved_across_simple_edits(self):
        if not FUKURO_TOML.is_file():
            self.skipTest(f"Missing repo config {FUKURO_TOML}")
        flat = self._load_flat(FUKURO_TOML)
        reasons = detect_expert_settings(flat)
        joined = "\n".join(reasons).lower()
        self.assertIn("block_lr", joined)
        self.assertIn("hf_scale", joined)
        self.assertIn("lora+", joined)
        self.assertIn("paired_texture", joined)
        self.assertNotIn("quantize_text_encoder", joined)

        edited, _ = apply_simple_patch(
            flat,
            {"runName": "fukuro-simple-preserved", "lr": 3.5e-4},
            platform="linux",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _roundtrip_load_config(edited, Path(tmp), "fukuro_preserved.toml")

        self.assertEqual(cfg.train.run_name, "fukuro-simple-preserved")
        self.assertAlmostEqual(cfg.optimizer.lr, 3.5e-4)
        # All hidden expert settings remain intact.
        self.assertTrue(cfg.block_lr.enabled)
        self.assertEqual(len(cfg.block_lr.ranges), 5)
        self.assertAlmostEqual(cfg.block_lr.ranges[0]["lr_mul"], 0.45)
        self.assertAlmostEqual(cfg.flow.hf_scale, 0.4)
        self.assertAlmostEqual(cfg.adapter.loraplus_lr_ratio, 2.0)
        self.assertAlmostEqual(cfg.paired_texture.scale, 0.1)
        self.assertTrue(cfg.quant.quantize_text_encoder)
        self.assertEqual(cfg.dataset.bucket_reso_steps, 16)
        self.assertEqual(cfg.dataset.caption.caption_mode, "mixed")
        self.assertTrue(cfg.resolution_schedule.enabled)
        self.assertEqual([s.resolution for s in cfg.resolution_schedule.stages], [1024, 1280, 1344])
        self.assertFalse(cfg.dataset.subsets[0].texture)

    def test_spider_apple_expert_toml_detected_and_preserved_across_simple_edits(self):
        if not SPIDER_TOML.is_file():
            self.skipTest(f"Missing repo config {SPIDER_TOML}")
        flat = self._load_flat(SPIDER_TOML)
        reasons = detect_expert_settings(flat)
        joined = "\n".join(reasons).lower()
        self.assertIn("balanced", joined)
        self.assertIn("block_lr", joined)
        self.assertIn("lora+", joined)
        self.assertNotIn("quantize_text_encoder", joined)

        edited, _ = apply_simple_patch(
            flat,
            {"runName": "spider-simple-preserved", "lr": 3e-4},
            platform="linux",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _roundtrip_load_config(edited, Path(tmp), "spider_preserved.toml")

        self.assertEqual(cfg.train.run_name, "spider-simple-preserved")
        self.assertAlmostEqual(cfg.optimizer.lr, 3e-4)
        self.assertEqual(cfg.quant.preset, "balanced")
        self.assertTrue(cfg.quant.use_quantized_matmul)
        self.assertTrue(cfg.quant.use_hadamard)
        self.assertTrue(cfg.quant.quantize_text_encoder)
        self.assertTrue(cfg.block_lr.enabled)
        self.assertEqual(len(cfg.block_lr.ranges), 5)
        self.assertAlmostEqual(cfg.adapter.loraplus_lr_ratio, 2.0)
        self.assertAlmostEqual(cfg.dataset.caption.tag_dropout_percent, 0.05)


class TestElectronSessionAndRpc(unittest.TestCase):
    def setUp(self):
        clear_checkpoint_compat_cache()

    def test_first_boot_mode_set_simple_rpcs_convrot_blocking_and_open_expert_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            images = root / "images"
            images.mkdir()

            # Pre-seed an Expert TOML in config_dir.
            expert_path = cfg_dir / "expert_seed.toml"
            expert_flat = simple_defaults("linux") | {
                "dataset.path": str(images),
                "train.run_name": "expert-seed",
                "block_lr.enabled": True,
                "block_lr.ranges": [{"start": 0, "end": 41, "lr_mul": 0.5}],
                "flow.hf_scale": 0.4,
            }
            bridge.write_toml(expert_path, bridge.prune_defaults(expert_flat))

            prefs_path = root / "prefs" / "gui.json"
            session = Session(
                root=root,
                config_dir=cfg_dir,
                preferences=Preferences(prefs_path),
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                server = Server(session, lambda msg: None)
                self.assertIn("simple.edit", server.methods)
                self.assertIn("simple.new", server.methods)
                self.assertIn("mode.set", server.methods)

                # First boot: uiMode is explicitly None before the user chooses.
                boot_state = server.methods["state"]({})
                self.assertIsNone(boot_state["uiMode"])
                self.assertIn("simple", boot_state)

                # Choose Simple Mode with resetToSimple=True.
                simple_state = server.methods["mode.set"](
                    {"mode": "simple", "resetToSimple": True}
                )
                self.assertEqual(simple_state["uiMode"], "simple")
                self.assertEqual(Preferences(prefs_path).values.get("ui_mode"), "simple")
                self.assertEqual(simple_state["simple"]["rank"], 16)
                self.assertEqual(simple_state["simple"]["expertReasons"], [])
                self.assertIsNone(simple_state["path"])

                # Sticky modelSourceMode='single_files' before selecting any file.
                st_sf = server.methods["simple.edit"](
                    {
                        "patch": {
                            "datasets": [{"path": str(images), "num_repeats": 1}],
                            "modelSourceMode": "single_files",
                        }
                    }
                )
                self.assertEqual(st_sf["simple"]["modelSourceMode"], "single_files")

                # Select a ConvRot transformer safetensors -> blocks validation and job.start.
                bad_tf = root / "moss_int8_convrot.safetensors"
                _write_comfy_quant_safetensors(bad_tf, {"format": "int8_convrot", "convrot": True})
                st_bad = server.methods["simple.edit"]({"patch": {"transformerPath": str(bad_tf)}})
                self.assertTrue(
                    any("int8_convrot" in msg for msg in st_bad["simple"]["compatErrors"])
                )
                self.assertTrue(
                    any(
                        lvl == "error" and "int8_convrot" in msg
                        for lvl, msg in st_bad["validation"]["advisories"]
                    )
                )
                with self.assertRaisesRegex(ValueError, "int8_convrot"):
                    session.start("train")

                # simple.new resets cleanly back to directory defaults and clears errors.
                st_new = server.methods["simple.new"]({})
                self.assertEqual(st_new["simple"]["modelSourceMode"], "directory")
                self.assertEqual(st_new["simple"]["compatErrors"], [])
                self.assertIsNone(st_new["path"])

                # config.open in Simple Mode returns non-empty expertReasons.
                opened_simple = server.methods["config.open"]({"path": str(expert_path)})
                self.assertTrue(opened_simple["expertReasons"])
                self.assertTrue(opened_simple["simple"]["hasExpertSettings"])
                joined_reasons = "\n".join(opened_simple["expertReasons"]).lower()
                self.assertIn("block_lr", joined_reasons)
                self.assertIn("hf_scale", joined_reasons)

                # preferences.set switches ui_mode to expert; config.open returns empty expertReasons.
                pref_state = server.methods["preferences.set"]({"patch": {"ui_mode": "expert"}})
                self.assertEqual(pref_state["uiMode"], "expert")
                opened_expert = server.methods["config.open"]({"path": str(expert_path)})
                self.assertEqual(opened_expert["expertReasons"], [])
            finally:
                session.close()

            # A subsequent Session booted with persisted ui_mode='simple' starts on simple_defaults()
            # rather than auto-opening expert_seed.toml from config_dir.
            prefs2 = Preferences(prefs_path)
            prefs2.set("ui_mode", "simple")
            session2 = Session(
                root=root,
                config_dir=cfg_dir,
                preferences=prefs2,
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                st2 = session2.state()
                self.assertEqual(st2["uiMode"], "simple")
                self.assertIsNone(st2["path"])
                self.assertEqual(st2["simple"]["expertReasons"], [])
            finally:
                session2.close()

    def test_preferences_reset_session_and_rpc_clears_ui_mode_for_next_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefs_path = root / "prefs" / "gui.json"
            prefs = Preferences(prefs_path)
            prefs.set("ui_mode", "simple")
            prefs.set("show_experimental", True)
            prefs.set("autosave", False)
            self.assertTrue(prefs_path.is_file())

            # Direct Preferences.reset() clears in-memory values, removes gui.json, and is idempotent.
            prefs.reset()
            self.assertEqual(prefs.values, {})
            self.assertFalse(prefs_path.exists())
            prefs.reset()
            self.assertEqual(prefs.values, {})

            # Session.reset_preferences() and Electron 'preferences.reset' RPC.
            custom_cfg_dir = root / "custom_configs"
            custom_cfg_dir.mkdir()
            session = Session(
                root=root,
                config_dir=root / "configs",
                preferences=Preferences(prefs_path),
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                server = Server(session, lambda msg: None)
                self.assertIn("preferences.reset", server.methods)

                server.methods["mode.set"]({"mode": "simple", "resetToSimple": True})
                server.methods["preferences.set"](
                    {
                        "patch": {
                            "config_dir": str(custom_cfg_dir),
                            "show_experimental": True,
                            "autosave": False,
                        }
                    }
                )
                server.methods["simple.edit"]({"patch": {"runName": "keep-active-draft"}})
                self.assertTrue(prefs_path.is_file())

                reset_state = server.methods["preferences.reset"]({})
                self.assertEqual(reset_state["preferences"], {})
                self.assertIsNone(reset_state["uiMode"])
                self.assertEqual(reset_state["configDir"], str((root / "configs").resolve()))
                self.assertEqual(reset_state["flat"]["train.run_name"], "keep-active-draft")
                self.assertEqual(reset_state["simple"]["autoNotes"], [])
                self.assertFalse(prefs_path.exists())
            finally:
                session.close()

            # Next startup sees uiMode=None so the Welcome Mode Chooser appears again.
            restarted = Session(
                root=root,
                config_dir=root / "configs",
                preferences=Preferences(prefs_path),
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                self.assertIsNone(restarted.state()["uiMode"])
                self.assertEqual(restarted.state()["preferences"], {})
            finally:
                restarted.close()

    def test_simple_edit_caption_fields_rpc_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            session = Session(
                root=root,
                config_dir=root / "configs",
                preferences=Preferences(root / "prefs" / "gui.json"),
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                server = Server(session, lambda msg: None)
                server.methods["mode.set"]({"mode": "simple", "resetToSimple": True})
                state = server.methods["simple.edit"](
                    {
                        "patch": {
                            "datasets": [{"path": str(images), "num_repeats": 1}],
                            "captionVariations": 20,
                            "captionMode": "mixed_json_layout",
                            "shuffleTags": True,
                            "shuffleKeepFirstN": 2,
                            "tagDropout": 0.1,
                            "minTagsKept": 4,
                            "captionDropout": 0.05,
                            "protectedTags": ["Artist_Name", "solo"],
                            "nlShuffleSentences": True,
                            "nlKeepFirstSentence": True,
                        }
                    }
                )
                # Entire state payload must serialize cleanly to JSON for Electron IPC.
                roundtripped = json.loads(json.dumps(state))
                simple = roundtripped["simple"]
                self.assertEqual(simple["captionVariations"], 20)
                self.assertEqual(simple["captionMode"], "mixed_json_layout")
                self.assertIn("layout", simple["mixedWeights"])
                self.assertTrue(simple["shuffleTags"])
                self.assertEqual(simple["shuffleKeepFirstN"], 2)
                self.assertAlmostEqual(simple["tagDropout"], 0.1)
                self.assertEqual(simple["minTagsKept"], 4)
                self.assertAlmostEqual(simple["captionDropout"], 0.05)
                self.assertEqual(simple["protectedTags"], ["artist_name", "solo"])
                self.assertTrue(simple["nlShuffleSentences"])
                self.assertTrue(simple["nlKeepFirstSentence"])
                self.assertEqual(simple["expertReasons"], [])
                self.assertTrue(roundtripped["validation"]["valid"])
            finally:
                session.close()


class TestQtSimpleMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6 import QtWidgets

        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        clear_checkpoint_compat_cache()

    def _make_gui(self, root: Path, *, ui_mode: str | None = None, prompt_welcome: bool = False):
        from trainer.gui.app import TrainingGUI
        from trainer.gui.preferences import Preferences as GuiPreferences

        cfg_dir = root / "configs"
        cfg_dir.mkdir(exist_ok=True)
        prefs = GuiPreferences(root / "prefs" / "gui.json")
        if ui_mode is not None:
            prefs.set("ui_mode", ui_mode)
        gui = TrainingGUI(
            preferences=prefs,
            config_dir=str(cfg_dir),
            prompt_welcome=prompt_welcome,
        )
        return gui, prefs, cfg_dir

    def _close_gui(self, gui):
        gui.close()
        gui.deleteLater()
        self.app.processEvents()

    def test_welcome_mode_dialog_and_first_boot_persistence(self):
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from trainer.gui.simple_mode import WelcomeModeDialog

        dlg_simple = WelcomeModeDialog()
        try:
            dlg_simple.simple_btn.click()
            self.assertEqual(dlg_simple.chosen_mode, "simple")
        finally:
            dlg_simple.deleteLater()

        dlg_expert = WelcomeModeDialog()
        try:
            dlg_expert.expert_btn.click()
            self.assertEqual(dlg_expert.chosen_mode, "expert")
        finally:
            dlg_expert.deleteLater()
        self.app.processEvents()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gui, prefs, _ = self._make_gui(root, ui_mode=None, prompt_welcome=False)
            try:
                # Headless tests without saved ui_mode default safely to expert without hanging.
                self.assertEqual(gui._ui_mode, "expert")
                self.assertIsNone(prefs.values.get("ui_mode"))

                calls = []

                def fake_exec(dialog_self):
                    calls.append(dialog_self)
                    dialog_self.choose("simple")
                    return QtWidgets.QDialog.DialogCode.Accepted

                with patch.object(WelcomeModeDialog, "exec", fake_exec):
                    chosen = gui.maybe_show_welcome()
                    self.assertEqual(chosen, "simple")
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(gui._ui_mode, "simple")
                    self.assertEqual(prefs.values.get("ui_mode"), "simple")
                    self.assertEqual(gui.collect()["adapter.rank"], 16)
                    self.assertTrue(gui.tab_bar.isTabVisible(gui.simple_tab))
                    self.assertEqual(gui.tab_bar.currentIndex(), gui.simple_tab)
                    self.assertTrue(all(not gui.tab_bar.isTabVisible(i) for i in gui._expert_tabs))
                    self.assertFalse(gui.tab_bar.isTabVisible(gui.experimental_tab))
                    self.assertTrue(gui.tab_bar.isTabVisible(gui.queue_tab))
                    self.assertTrue(gui.tab_bar.isTabVisible(gui.metrics_tab))
                    self.assertTrue(gui.tab_bar.isTabVisible(gui.console_tab))

                    # Second call sees persisted ui_mode and does not re-open the dialog.
                    self.assertEqual(gui.maybe_show_welcome(), "simple")
                    self.assertEqual(len(calls), 1)
            finally:
                self._close_gui(gui)

    def test_tab_visibility_header_toggle_and_preferences_ui_mode(self):
        from trainer.gui.preferences import PreferencesDialog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gui, prefs, cfg_dir = self._make_gui(root, ui_mode="simple")
            try:
                self.assertEqual(gui._ui_mode, "simple")
                self.assertTrue(gui.simple_mode_btn.isChecked())
                self.assertFalse(gui.expert_mode_btn.isChecked())
                self.assertTrue(gui.tab_bar.isTabVisible(gui.simple_tab))
                self.assertTrue(all(not gui.tab_bar.isTabVisible(i) for i in gui._expert_tabs))

                # Header toggle to Expert shows all expert tabs and hides Simple Training.
                gui.expert_mode_btn.click()
                self.app.processEvents()
                self.assertEqual(gui._ui_mode, "expert")
                self.assertEqual(prefs.values.get("ui_mode"), "expert")
                self.assertFalse(gui.tab_bar.isTabVisible(gui.simple_tab))
                self.assertTrue(all(gui.tab_bar.isTabVisible(i) for i in gui._expert_tabs))
                self.assertTrue(gui.tab_bar.isTabVisible(gui.queue_tab))
                self.assertTrue(gui.tab_bar.isTabVisible(gui.metrics_tab))
                self.assertTrue(gui.tab_bar.isTabVisible(gui.console_tab))

                # Preferences dialog reflects and switches UI Mode cleanly.
                pref_dlg = PreferencesDialog(
                    gui, config_dir=cfg_dir, preferences=prefs, ui_mode=gui._ui_mode
                )
                try:
                    self.assertEqual(pref_dlg.selected_ui_mode(), "expert")
                    idx = pref_dlg.ui_mode.findData("simple")
                    self.assertGreaterEqual(idx, 0)
                    pref_dlg.ui_mode.setCurrentIndex(idx)
                    self.assertEqual(pref_dlg.selected_ui_mode(), "simple")
                finally:
                    pref_dlg.deleteLater()
                    self.app.processEvents()

                # Header toggle back to Simple hides expert tabs again.
                gui.simple_mode_btn.click()
                self.app.processEvents()
                self.assertEqual(gui._ui_mode, "simple")
                self.assertTrue(gui.tab_bar.isTabVisible(gui.simple_tab))
                self.assertTrue(all(not gui.tab_bar.isTabVisible(i) for i in gui._expert_tabs))
            finally:
                self._close_gui(gui)

    def test_simple_mode_widget_convrot_blocks_start_and_staged_auto_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            tf_bad = root / "moss_int8_convrot.safetensors"
            tf_ok = root / "moss_bf16.safetensors"
            te_bad = root / "qwen_int8_tensorwise.safetensors"
            _write_comfy_quant_safetensors(tf_bad, {"format": "int8_convrot", "convrot": True})
            save_file({"layers.0.proj.q.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(tf_ok))
            _write_comfy_quant_safetensors(te_bad, {"format": "int8_tensorwise"})

            gui, _, _ = self._make_gui(root, ui_mode="simple")
            try:
                gui._on_simple_patch({"datasets": [{"path": str(images), "num_repeats": 1}]})
                self.app.processEvents()
                self.assertTrue(gui.start_btn.isEnabled())
                self.assertTrue(gui.simple_widget.compat_banner.isHidden())

                # Select synthetic int8_convrot transformer -> inline error + Start disabled.
                gui._on_simple_patch(
                    {"modelSourceMode": "single_files", "transformerPath": str(tf_bad)}
                )
                self.app.processEvents()
                self.assertFalse(gui.start_btn.isEnabled())
                self.assertFalse(gui.simple_widget.compat_banner.isHidden())
                self.assertIn("int8_convrot", gui.simple_widget.transformer_error_label.text())

                # Replace with BF16 transformer -> Start re-enabled.
                gui._on_simple_patch({"transformerPath": str(tf_ok)})
                self.app.processEvents()
                self.assertTrue(gui.start_btn.isEnabled())
                self.assertTrue(gui.simple_widget.compat_banner.isHidden())

                # Select pre-quantized text encoder -> inline error + Start disabled.
                gui._on_simple_patch({"textEncoderPath": str(te_bad)})
                self.app.processEvents()
                self.assertFalse(gui.start_btn.isEnabled())
                self.assertIn("int8_tensorwise", gui.simple_widget.text_encoder_error_label.text())

                # Reset via New Simple Config button.
                gui.simple_widget.new_config_btn.click()
                self.app.processEvents()
                self.assertTrue(gui.simple_widget.compat_banner.isHidden())
                self.assertIsNone(gui.collect()["train.transformer_path"])

                # Bucketing -> Staged auto-override through SimpleModeWidget buttons.
                gui._on_simple_patch({"datasets": [{"path": str(images), "num_repeats": 1}]})
                gui.simple_widget.batching_bucketing_btn.click()
                self.app.processEvents()
                self.assertFalse(gui.collect()["train.pack_resolutions"])

                gui.simple_widget.res_staged_btn.click()
                self.app.processEvents()
                flat = gui.collect()
                self.assertTrue(flat["train.pack_resolutions"])
                self.assertTrue(flat["resolution_schedule.enabled"])
                self.assertFalse(gui.simple_widget.auto_notes_banner.isHidden())
                self.assertFalse(gui.simple_widget.exposure_container.isHidden())
            finally:
                self._close_gui(gui)

    def test_expert_config_prompt_stay_preserves_and_switch_enters_expert(self):
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from trainer.gui.simple_mode import ExpertConfigPromptDialog

        # Direct dialog stay vs switch behavior.
        d1 = ExpertConfigPromptDialog(["Block LR", "HF loss"], config_name="fukuro.toml")
        try:
            self.assertEqual(d1.reasons_list.count(), 2)
            d1.stay_btn.click()
            self.assertEqual(d1.choice, "stay")
            self.assertFalse(d1.switch_to_expert)
        finally:
            d1.deleteLater()

        d2 = ExpertConfigPromptDialog(["Block LR"], config_name="fukuro.toml")
        try:
            d2.switch_btn.click()
            self.assertEqual(d2.choice, "switch")
            self.assertTrue(d2.switch_to_expert)
        finally:
            d2.deleteLater()
        self.app.processEvents()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            expert_toml = root / "expert_case.toml"
            if FUKURO_TOML.is_file():
                expert_toml.write_text(FUKURO_TOML.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                flat_exp = simple_defaults("linux") | {
                    "dataset.path": str(images),
                    "block_lr.enabled": True,
                    "block_lr.ranges": [{"start": 0, "end": 41, "lr_mul": 0.5}],
                    "flow.hf_scale": 0.4,
                }
                bridge.write_toml(expert_toml, bridge.prune_defaults(flat_exp))

            gui, _, _ = self._make_gui(root, ui_mode="simple")
            try:
                gui._external.append(expert_toml)

                # 1. Choose "Stay in Simple Mode": stays simple and preserves hidden expert settings.
                prompted_reasons = []

                def click_stay(dialog_self):
                    prompted_reasons.append(list(dialog_self.reasons))
                    dialog_self.stay_btn.click()
                    return QtWidgets.QDialog.DialogCode.Rejected

                with patch.object(ExpertConfigPromptDialog, "exec", click_stay):
                    gui._load_presets(select=expert_toml, prompt_expert=True)
                    self.app.processEvents()

                self.assertEqual(len(prompted_reasons), 1)
                self.assertTrue(any("block_lr" in r.lower() for r in prompted_reasons[0]))
                self.assertEqual(gui._ui_mode, "simple")
                self.assertFalse(gui.simple_widget.expert_banner_frame.isHidden())

                gui._on_simple_patch({"runName": "qt-simple-stay-preserved"})
                self.app.processEvents()
                preserved = gui.collect()
                self.assertEqual(preserved["train.run_name"], "qt-simple-stay-preserved")
                self.assertTrue(preserved["block_lr.enabled"])
                self.assertAlmostEqual(float(preserved["flow.hf_scale"]), 0.4)

                # 2. Choose "Switch to Expert Mode": transitions GUI directly to Expert Mode.
                def click_switch(dialog_self):
                    dialog_self.switch_btn.click()
                    return QtWidgets.QDialog.DialogCode.Accepted

                with patch.object(ExpertConfigPromptDialog, "exec", click_switch):
                    gui._load_presets(select=expert_toml, prompt_expert=True)
                    self.app.processEvents()

                self.assertEqual(gui._ui_mode, "expert")
                self.assertFalse(gui.tab_bar.isTabVisible(gui.simple_tab))
                self.assertTrue(all(gui.tab_bar.isTabVisible(i) for i in gui._expert_tabs))
            finally:
                self._close_gui(gui)

    def test_qt_preferences_dialog_reset_clears_prefs_and_restores_welcome_on_next_launch(self):
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from trainer.gui.app import CONFIG_DIR
        from trainer.gui.preferences import PreferencesDialog
        from trainer.gui.simple_mode import WelcomeModeDialog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gui, prefs, cfg_dir = self._make_gui(root, ui_mode="simple")
            try:
                prefs.set("show_experimental", True)
                prefs.set("autosave", False)
                gui.autosave_chk.setChecked(False)
                first_section = next(iter(gui.sections.values()))
                first_section.setExpanded(False)
                self.app.processEvents()
                self.assertTrue(prefs.path.is_file())
                self.assertFalse(first_section.header.isChecked())

                # 1. Clicking Reset preferences and choosing No preserves saved preferences.
                cancel_dlg = PreferencesDialog(
                    gui,
                    config_dir=cfg_dir,
                    preferences=prefs,
                    ui_mode=gui._ui_mode,
                    reset_callback=gui.reset_preferences,
                )
                try:
                    with patch.object(
                        QtWidgets.QMessageBox,
                        "question",
                        return_value=QtWidgets.QMessageBox.StandardButton.No,
                    ):
                        cancel_dlg.reset_btn.click()
                        self.app.processEvents()
                    self.assertFalse(cancel_dlg.reset_performed)
                    self.assertTrue(prefs.path.is_file())
                    self.assertEqual(prefs.values.get("ui_mode"), "simple")
                finally:
                    cancel_dlg.deleteLater()
                    self.app.processEvents()

                # 2. Confirming Yes through TrainingGUI._preferences_dialog() clears gui.json
                #    and restores live UI defaults without re-creating gui.json.
                def trigger_confirm_reset(dialog_self):
                    with patch.object(
                        QtWidgets.QMessageBox,
                        "question",
                        return_value=QtWidgets.QMessageBox.StandardButton.Yes,
                    ):
                        dialog_self.reset_btn.click()
                    return QtWidgets.QDialog.DialogCode.Rejected

                with patch.object(PreferencesDialog, "exec", trigger_confirm_reset):
                    gui._preferences_dialog()
                    self.app.processEvents()

                self.assertEqual(prefs.values, {})
                self.assertFalse(prefs.path.exists())
                self.assertEqual(gui.config_dir, CONFIG_DIR)
                self.assertTrue(gui.autosave_chk.isChecked())
                self.assertTrue(gui.simple_widget.autosave_chk.isChecked())
                self.assertTrue(all(s.header.isChecked() for s in gui.sections.values()))
            finally:
                self._close_gui(gui)

            # 3. Next launch with the same gui.json path triggers WelcomeModeDialog again.
            gui2, prefs2, _ = self._make_gui(root, ui_mode=None, prompt_welcome=False)
            try:
                self.assertIsNone(prefs2.values.get("ui_mode"))
                welcome_opened = []

                def accept_simple(dialog_self):
                    welcome_opened.append(True)
                    dialog_self.choose("simple")
                    return QtWidgets.QDialog.DialogCode.Accepted

                with patch.object(WelcomeModeDialog, "exec", accept_simple):
                    self.assertEqual(gui2.maybe_show_welcome(), "simple")
                self.assertEqual(welcome_opened, [True])
                self.assertEqual(prefs2.values.get("ui_mode"), "simple")
            finally:
                self._close_gui(gui2)

    def test_qt_two_column_layout_and_card5_captions_controls(self):
        from PySide6 import QtWidgets
        from trainer.data.caption import MIX_DEFAULTS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            gui, _, _ = self._make_gui(root, ui_mode="simple")
            try:
                gui._on_simple_patch({"datasets": [{"path": str(images), "num_repeats": 1}]})
                self.app.processEvents()
                sw = gui.simple_widget

                # Verify 2-column Simple Mode layout (3 cards + stretch on left, 2 cards + stretch on right).
                self.assertIsInstance(sw.columns_layout, QtWidgets.QHBoxLayout)
                self.assertEqual(sw.columns_layout.count(), 2)
                self.assertGreaterEqual(sw.left_column.count(), 4)
                self.assertGreaterEqual(sw.right_column.count(), 3)

                # Initial Card 5 defaults.
                self.assertEqual(sw.caption_variations_spin.value(), 15)
                self.assertEqual(sw.caption_mode_combo.currentData(), "tags")
                self.assertTrue(sw.mixed_weights_container.isHidden())
                self.assertFalse(sw.shuffle_tags_chk.isChecked())
                self.assertFalse(sw.shuffle_keep_first_n_spin.isEnabled())
                self.assertEqual(sw.min_tags_kept_spin.value(), 3)
                self.assertFalse(sw.nl_shuffle_sentences_chk.isChecked())
                self.assertFalse(sw.nl_keep_first_sentence_chk.isEnabled())

                # Switch caption mode to mixed_json -> mixed weights become visible and editable.
                idx = sw.caption_mode_combo.findData("mixed_json")
                self.assertGreaterEqual(idx, 0)
                sw.caption_mode_combo.setCurrentIndex(idx)
                self.app.processEvents()
                self.assertFalse(sw.mixed_weights_container.isHidden())
                expected_keys = set(MIX_DEFAULTS["mixed_json"].keys())
                for key, spin in sw.mixed_weight_spins.items():
                    self.assertEqual(not spin.isHidden(), key in expected_keys)
                self.assertEqual(gui.collect()["dataset.caption.caption_mode"], "mixed_json")

                sw.mixed_weight_spins["tags"].setValue(55.0)
                self.app.processEvents()
                self.assertAlmostEqual(gui.collect()["dataset.caption.mixed_weights"]["tags"], 55.0)

                # Switch back to plain tags, set variants to 0, then enable shuffle_tags -> auto-bumps to 15.
                sw.caption_mode_combo.setCurrentIndex(sw.caption_mode_combo.findData("tags"))
                self.app.processEvents()
                self.assertTrue(sw.mixed_weights_container.isHidden())
                sw.caption_variations_spin.setValue(0)
                self.app.processEvents()
                self.assertEqual(gui.collect()["train.caption_variations"], 0)

                sw.shuffle_tags_chk.setChecked(True)
                self.app.processEvents()
                self.assertEqual(sw.caption_variations_spin.value(), 15)
                self.assertEqual(gui.collect()["train.caption_variations"], 15)
                self.assertTrue(sw.shuffle_keep_first_n_spin.isEnabled())
                self.assertFalse(sw.auto_notes_banner.isHidden())

                # Exercise remaining Card 5 controls.
                sw.shuffle_keep_first_n_spin.setValue(2)
                sw.tag_dropout_spin.setValue(0.2)
                sw.min_tags_kept_spin.setValue(4)
                sw.caption_dropout_spin.setValue(0.1)
                sw.protected_tags_edit.setText("Hero, Sword")
                sw.protected_tags_edit.editingFinished.emit()
                sw.nl_shuffle_sentences_chk.setChecked(True)
                self.app.processEvents()
                self.assertTrue(sw.nl_keep_first_sentence_chk.isEnabled())
                sw.nl_keep_first_sentence_chk.setChecked(True)
                self.app.processEvents()

                flat = gui.collect()
                self.assertTrue(flat["dataset.caption.shuffle_tags"])
                self.assertEqual(flat["dataset.caption.shuffle_keep_first_n"], 2)
                self.assertAlmostEqual(flat["dataset.caption.tag_dropout_percent"], 0.2)
                self.assertEqual(flat["dataset.caption.min_tags_kept"], 4)
                self.assertAlmostEqual(flat["dataset.caption.caption_dropout_percent"], 0.1)
                self.assertEqual(set(flat["dataset.caption.protected_tags"]), {"hero", "sword"})
                self.assertTrue(flat["dataset.caption.nl_shuffle_sentences"])
                self.assertTrue(flat["dataset.caption.nl_keep_first_sentence"])
                self.assertEqual(detect_expert_settings(flat), [])
                self.assertTrue(gui.start_btn.isEnabled())
            finally:
                self._close_gui(gui)

    def test_qt_simple_mode_model_family_toggle_anima_and_moss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            gui, _, _ = self._make_gui(root, ui_mode="simple")
            try:
                gui._on_simple_patch({"datasets": [{"path": str(images), "num_repeats": 1}]})
                self.app.processEvents()
                sw = gui.simple_widget

                # Default starts on MOSS-Image.
                self.assertTrue(sw.model_family_moss_btn.isChecked())
                self.assertFalse(sw.model_family_anima_btn.isChecked())
                self.assertIn("MOSS-IMAGE", sw.header_title_label.text())
                self.assertIn("4e-4", sw.lr_hint_label.text())
                self.assertTrue(sw.caption_variations_spin.isEnabled())

                # Click Anima -> switches to Anima LoRA defaults & live Qwen3-0.6B UI state.
                sw.model_family_anima_btn.click()
                self.app.processEvents()
                self.assertTrue(sw.model_family_anima_btn.isChecked())
                self.assertFalse(sw.model_family_moss_btn.isChecked())
                self.assertIn("ANIMA", sw.header_title_label.text())
                self.assertIn("Anima", sw.model_card_box.title())
                self.assertIn("2e-5", sw.lr_hint_label.text())
                self.assertFalse(sw.caption_variations_spin.isEnabled())
                self.assertIn("Qwen3-0.6B", sw.vars_hint_label.text())

                flat_anima = gui.collect()
                self.assertEqual(flat_anima["train.model_family"], "anima")
                self.assertAlmostEqual(float(flat_anima["optimizer.lr"]), 2e-5)
                self.assertEqual(flat_anima["train.batch_size"], 10)
                self.assertEqual(flat_anima["train.epochs"], 20)
                self.assertFalse(flat_anima["train.cache_text_embeddings"])
                self.assertEqual(flat_anima["dataset.bucket_reso_steps"], 16)
                self.assertEqual(flat_anima["quant.mode"], "none")
                self.assertEqual(flat_anima["dataset.path"], str(images))
                self.assertEqual(detect_expert_settings(flat_anima), [])
                self.assertTrue(gui.start_btn.isEnabled())

                # Click MOSS-Image -> cleanly restores MOSS Simple Mode defaults while keeping datasets.
                sw.model_family_moss_btn.click()
                self.app.processEvents()
                self.assertTrue(sw.model_family_moss_btn.isChecked())
                self.assertIn("MOSS-IMAGE", sw.header_title_label.text())
                self.assertIn("4e-4", sw.lr_hint_label.text())
                self.assertTrue(sw.caption_variations_spin.isEnabled())
                flat_moss = gui.collect()
                self.assertEqual(flat_moss["train.model_family"], "moss_image")
                self.assertAlmostEqual(float(flat_moss["optimizer.lr"]), 4e-4)
                self.assertEqual(flat_moss["train.batch_size"], 4)
                self.assertEqual(flat_moss["train.epochs"], 10)
                self.assertTrue(flat_moss["train.cache_text_embeddings"])
                self.assertEqual(flat_moss["dataset.bucket_reso_steps"], 32)
                self.assertEqual(flat_moss["quant.preset"], "standard")
                self.assertEqual(flat_moss["dataset.path"], str(images))
                self.assertEqual(detect_expert_settings(flat_moss), [])
            finally:
                self._close_gui(gui)


class TestAnimaSimpleModeAndExpertRules(unittest.TestCase):
    def setUp(self):
        clear_checkpoint_compat_cache()

    def test_anima_simple_defaults_linux_and_windows_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()

            for platform, expected_attn in (("linux", "torch_varlen"), ("win32", "flash_attn_2")):
                flat = simple_defaults(platform, model_family="anima")
                self.assertEqual(detect_expert_settings(flat), [])
                view = derive_simple_view(flat, platform=platform)
                self.assertEqual(view["modelFamily"], "anima")
                self.assertTrue(view["liveTextEncoder"])
                self.assertAlmostEqual(view["defaultLr"], 2e-5)
                self.assertAlmostEqual(view["lr"], 2e-5)
                self.assertEqual(view["rank"], 16)
                self.assertAlmostEqual(view["alpha"], 16.0)
                self.assertEqual(view["lengthUnit"], "epochs")
                self.assertEqual(view["lengthValue"], 20)
                self.assertEqual(view["resolutionRows"][0]["batch_size"], 10)
                self.assertEqual(view["captionVariations"], 0)
                self.assertIn("Qwen3-0.6B", view["defaultsSummary"])
                self.assertIn("BF16", view["defaultsSummary"])

                cfg, saved_path = _roundtrip_load_config(
                    flat | {"dataset.path": str(images)},
                    root,
                    f"anima-defaults-{platform}.toml",
                )
                reloaded_raw = bridge.flatten(bridge.read_toml(saved_path))
                reloaded = normalize(
                    bridge.defaults(reloaded_raw.get("optimizer.kind", "adamw")) | reloaded_raw
                )
                self.assertEqual(detect_expert_settings(reloaded), [])

                self.assertEqual(cfg.train.model_family, "anima")
                self.assertEqual(cfg.train.dtype, "bfloat16")
                self.assertEqual(cfg.train.compile, "default")
                self.assertFalse(cfg.train.cache_text_embeddings)
                self.assertEqual(cfg.train.caption_variations, 0)
                self.assertEqual(cfg.train.attention_backend, expected_attn)
                self.assertEqual(cfg.train.batch_size, 10)
                self.assertEqual(cfg.train.epochs, 20)
                self.assertIsNone(cfg.train.max_steps)

                self.assertEqual(cfg.adapter.kind, "lora")
                self.assertEqual(cfg.adapter.rank, 16)
                self.assertEqual(cfg.adapter.alpha, 16.0)
                self.assertFalse(cfg.adapter.anima_train_llm_adapter)

                self.assertEqual(cfg.quant.mode, "none")
                self.assertFalse(cfg.quant.quantize_text_encoder)

                self.assertEqual(cfg.flow.timestep_sample_method, "logit_normal")
                self.assertAlmostEqual(cfg.flow.sigmoid_scale, 1.2)
                self.assertAlmostEqual(cfg.flow.shift, 1.0)
                self.assertFalse(cfg.flow.res_shift)
                self.assertFalse(cfg.flow.flux_shift)
                self.assertFalse(cfg.flow.cabal_shift)

                self.assertEqual(cfg.dataset.source, "latents")
                self.assertEqual(cfg.dataset.resolution, 1024)
                self.assertEqual(cfg.dataset.bucket_reso_steps, 16)

                self.assertEqual(cfg.optimizer.kind, "adamw8bit")
                self.assertAlmostEqual(cfg.optimizer.lr, 2e-5)
                self.assertTrue(cfg.optimizer.quantize_state)
                self.assertTrue(cfg.optimizer.use_kahan)

    def test_anima_expert_detection_flags_non_default_settings(self):
        base = simple_defaults("linux", model_family="anima")
        self.assertEqual(detect_expert_settings(base), [])

        flagged_cases = (
            ({"adapter.anima_train_llm_adapter": True}, "anima_train_llm_adapter"),
            ({"adapter.init": "riemann_loi"}, "riemann_loi"),
            ({"train.grad_align": "t3"}, "grad_align"),
            ({"quant.mode": "frozen"}, "quantized anima"),
            ({"quant.quantize_text_encoder": True}, "quantize_text_encoder"),
            ({"flow.timestep_sample_method": "moss"}, "moss"),
            ({"optimizer.kind": "mnd"}, "mnd"),
            ({"optimizer.kind": "riemannion"}, "riemannion"),
        )
        for override, expected in flagged_cases:
            joined = "\n".join(detect_expert_settings(base | override)).lower()
            self.assertIn(expected, joined, f"Expected {expected!r} for {override!r}, got {joined!r}")

    def test_anima_family_switch_preserves_user_data_single_files_and_staged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            models = root / "anima_models"
            models.mkdir()
            tf = models / "anima-base-v1.0.safetensors"
            te = models / "qwen_3_06b_base.safetensors"
            vae = models / "qwen_image_vae.safetensors"
            for p in (tf, te, vae):
                save_file({"w.weight": torch.zeros((2, 2), dtype=torch.bfloat16)}, str(p))

            moss = simple_defaults("linux") | {
                "dataset.path": str(images),
                "train.output_dir": str(root / "out"),
                "train.run_name": "my-custom-lora",
                "dataset.caption.caption_mode": "mixed",
                "dataset.caption.shuffle_tags": True,
            }
            anima, notes = apply_simple_patch(moss, {"modelFamily": "anima"}, platform="linux")
            self.assertTrue(notes)
            self.assertEqual(anima["train.model_family"], "anima")
            self.assertEqual(anima["dataset.path"], str(images))
            self.assertEqual(anima["train.output_dir"], str(root / "out"))
            self.assertEqual(anima["train.run_name"], "my-custom-lora")
            self.assertEqual(anima["dataset.caption.caption_mode"], "mixed")
            self.assertTrue(anima["dataset.caption.shuffle_tags"])
            self.assertFalse(anima["train.cache_text_embeddings"])
            self.assertEqual(anima["train.caption_variations"], 0)
            self.assertAlmostEqual(float(anima["optimizer.lr"]), 2e-5)
            self.assertEqual(anima["train.batch_size"], 10)
            self.assertEqual(anima["train.epochs"], 20)
            self.assertEqual(anima["dataset.bucket_reso_steps"], 16)
            self.assertEqual(detect_expert_settings(anima), [])

            # Editing caption augmentations on live-Qwen3 Anima does NOT auto-enable text caching.
            anima_aug, _ = apply_simple_patch(anima, {"tagDropout": 0.1}, platform="linux")
            self.assertFalse(anima_aug["train.cache_text_embeddings"])
            self.assertEqual(anima_aug["train.caption_variations"], 0)

            # Single Files and Staged modes preserve model_family == 'anima'.
            anima_sf, _ = apply_simple_patch(
                anima_aug,
                {
                    "modelSourceMode": "single_files",
                    "transformerPath": str(tf),
                    "textEncoderPath": str(te),
                    "vaePath": str(vae),
                },
                platform="linux",
            )
            self.assertEqual(anima_sf["train.model_family"], "anima")
            cfg_sf, _ = _roundtrip_load_config(anima_sf, root, "anima_single_files.toml")
            self.assertEqual(cfg_sf.train.model_family, "anima")
            self.assertEqual(cfg_sf.train.transformer_path, str(tf))
            self.assertEqual(cfg_sf.train.text_encoder_path, str(te))
            self.assertEqual(cfg_sf.train.vae_path, str(vae))

            anima_staged, _ = apply_simple_patch(
                anima_sf, {"resolutionMode": "staged"}, platform="linux"
            )
            self.assertEqual(anima_staged["train.model_family"], "anima")
            self.assertTrue(anima_staged["resolution_schedule.enabled"])
            cfg_st, _ = _roundtrip_load_config(anima_staged, root, "anima_staged.toml")
            self.assertEqual(cfg_st.train.model_family, "anima")
            self.assertTrue(cfg_st.resolution_schedule.enabled)

            # Switch back to MOSS-Image restores MOSS defaults while preserving user data.
            back_moss, _ = apply_simple_patch(
                anima_staged, {"modelFamily": "moss_image"}, platform="linux"
            )
            self.assertEqual(back_moss["train.model_family"], "moss_image")
            self.assertEqual(back_moss["dataset.path"], str(images))
            self.assertEqual(back_moss["train.output_dir"], str(root / "out"))
            self.assertEqual(back_moss["train.run_name"], "my-custom-lora")
            self.assertTrue(back_moss["train.cache_text_embeddings"])
            self.assertEqual(back_moss["train.caption_variations"], 15)
            self.assertAlmostEqual(float(back_moss["optimizer.lr"]), 4e-4)
            self.assertEqual(back_moss["dataset.bucket_reso_steps"], 32)
            self.assertEqual(detect_expert_settings(back_moss), [])

    def test_anima_session_rpc_cache_audit_and_suffix_exclusion(self):
        from trainer.data.cache import ANIMA_CACHE_SUFFIX
        from trainer.electron_backend.__main__ import wire_value

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            # Presence of an Anima latent cache file must not trip encode-caption checks.
            (images / f"sample{ANIMA_CACHE_SUFFIX}").write_bytes(b"")

            session = Session(
                root=root,
                config_dir=root / "configs",
                preferences=Preferences(root / "prefs" / "gui.json"),
                gpus=[dict(index=0, name="Test GPU")],
            )
            try:
                server = Server(session, lambda msg: None)
                server.methods["mode.set"]({"mode": "simple", "resetToSimple": True})
                state = server.methods["simple.edit"](
                    {
                        "patch": {
                            "modelFamily": "anima",
                            "datasets": [{"path": str(images), "num_repeats": 1}],
                        }
                    }
                )
                # Simple view must be strictly JSON-serializable, and full state serializes via wire_value.
                json.dumps(state["simple"])
                roundtripped = json.loads(json.dumps(wire_value(state)))
                self.assertEqual(roundtripped["simple"]["modelFamily"], "anima")
                self.assertTrue(roundtripped["simple"]["liveTextEncoder"])
                self.assertAlmostEqual(roundtripped["simple"]["defaultLr"], 2e-5)
                self.assertTrue(roundtripped["validation"]["valid"], roundtripped["validation"]["error"])

                cache_argv = session.cache_jobs(session.flat)[0].launch.argv
                self.assertIn("--model-family", cache_argv)
                self.assertEqual(cache_argv[cache_argv.index("--model-family") + 1], "anima")
                self.assertIn("--bucket-reso-steps", cache_argv)
                self.assertEqual(cache_argv[cache_argv.index("--bucket-reso-steps") + 1], "16")

                vae_path = str(root / "qwen_image_vae.safetensors")
                audit_argv = session._audit_job_launch(
                    session.flat | {"train.vae_path": vae_path}, str(images)
                ).argv
                self.assertIn("--model-family", audit_argv)
                self.assertEqual(audit_argv[audit_argv.index("--model-family") + 1], "anima")
                self.assertIn("--vae-path", audit_argv)
                self.assertEqual(audit_argv[audit_argv.index("--vae-path") + 1], vae_path)

                # _check_encode_captions should pass cleanly when only cache files exist.
                session._check_encode_captions(session.flat | {"dataset.source": "encode"})
            finally:
                session.close()

    def test_expert_rules_for_anima_mnd_riemannion_and_grad_align(self):
        base = normalize(
            bridge.defaults()
            | {
                "dataset.path": "/tmp/images",
                "train.model_family": "anima",
                "adapter.kind": "lora",
            }
        )
        ev_anima = evaluate(base)
        self.assertTrue(ev_anima["enabled"]["train.tokenizer_2_path"])
        self.assertTrue(ev_anima["enabled"]["adapter.anima_train_llm_adapter"])
        self.assertTrue(ev_anima["enabled"]["adapter.init"])
        self.assertTrue(ev_anima["enabled"]["block_lr.enabled"])
        self.assertFalse(ev_anima["enabled"]["train.flux2_vae"])
        self.assertFalse(ev_anima["enabled"]["train.compile_text_encoder"])
        self.assertFalse(ev_anima["enabled"]["optimizer.mnd_beta2"])
        self.assertFalse(ev_anima["enabled"]["optimizer.riemann_loi_batches"])
        self.assertFalse(ev_anima["enabled"]["train.grad_align_eta"])
        self.assertFalse(ev_anima["enabled"]["train.grad_align_steps"])

        # MOSS disables Anima-specific controls.
        ev_moss = evaluate(normalize(base | {"train.model_family": "moss_image"}, base))
        self.assertFalse(ev_moss["enabled"]["train.tokenizer_2_path"])
        self.assertFalse(ev_moss["enabled"]["adapter.anima_train_llm_adapter"])

        # MND enables mnd_* and gates angular_ball_clip on mnd_angular_ball.
        mnd_flat = normalize(base | {"optimizer.kind": "mnd"}, base)
        ev_mnd = evaluate(mnd_flat)
        self.assertTrue(ev_mnd["enabled"]["optimizer.mnd_beta2"])
        self.assertTrue(ev_mnd["enabled"]["optimizer.mnd_angular_ball"])
        self.assertFalse(ev_mnd["enabled"]["optimizer.mnd_angular_ball_clip"])
        ev_mnd_ball = evaluate(mnd_flat | {"optimizer.mnd_angular_ball": True})
        self.assertTrue(ev_mnd_ball["enabled"]["optimizer.mnd_angular_ball_clip"])

        # Riemannion disables fused_optimizer_groups and resets it to 0.
        riem_flat = normalize(
            base | {"optimizer.kind": "riemannion", "optimizer.fused_optimizer_groups": 4},
            base,
        )
        self.assertEqual(riem_flat["optimizer.fused_optimizer_groups"], 0)
        ev_riem = evaluate(riem_flat)
        self.assertFalse(ev_riem["enabled"]["optimizer.fused_optimizer_groups"])
        self.assertFalse(ev_riem["enabled"]["optimizer.mnd_beta2"])

        # Riemann LOI fields activate only for adapter.kind == 'lora' and adapter.init == 'riemann_loi'.
        ev_loi = evaluate(base | {"adapter.init": "riemann_loi"})
        self.assertTrue(ev_loi["enabled"]["optimizer.riemann_loi_batches"])
        self.assertTrue(ev_loi["enabled"]["optimizer.riemann_loi_scale"])
        self.assertTrue(ev_loi["enabled"]["optimizer.riemann_loi_zero_offset"])
        ev_loi_fft = evaluate(
            normalize(base | {"adapter.kind": "none", "adapter.init": "riemann_loi"}, base)
        )
        self.assertFalse(ev_loi_fft["enabled"]["optimizer.riemann_loi_batches"])

        # Gradient alignment T³ vs Nexus rules & fused/gradient_release lockouts.
        t3_flat = normalize(
            base
            | {
                "train.grad_align": "t3",
                "optimizer.fused_optimizer_groups": 2,
                "optimizer.gradient_release": True,
            },
            base,
        )
        self.assertEqual(t3_flat["optimizer.fused_optimizer_groups"], 0)
        self.assertFalse(t3_flat["optimizer.gradient_release"])
        ev_t3 = evaluate(t3_flat)
        self.assertTrue(ev_t3["enabled"]["train.grad_align_eta"])
        self.assertTrue(ev_t3["enabled"]["train.grad_align_targets"])
        self.assertFalse(ev_t3["enabled"]["train.grad_align_steps"])
        self.assertFalse(ev_t3["enabled"]["optimizer.fused_optimizer_groups"])
        self.assertFalse(ev_t3["enabled"]["optimizer.gradient_release"])

        ev_nexus = evaluate(normalize(base | {"train.grad_align": "nexus"}, base))
        self.assertTrue(ev_nexus["enabled"]["train.grad_align_steps"])

        # Block LR preview uses 28 blocks for Anima and auto-shapes default MOSS ranges to 0..27.
        self.assertEqual(len(ev_anima["blockLRPreview"]["multipliers"]), 28)
        self.assertEqual(len(ev_moss["blockLRPreview"]["multipliers"]), 42)
        anima_blr = normalize(base | {"block_lr.enabled": True}, base)
        self.assertEqual(max(r["end"] for r in anima_blr["block_lr.ranges"]), 27)
        ev_anima_blr = evaluate(anima_blr)
        self.assertEqual(ev_anima_blr["blockLRPreview"]["error"], "")
        self.assertEqual(len(ev_anima_blr["blockLRPreview"]["multipliers"]), 28)

        # Switching MOSS mixed_json -> Anima auto-converts caption mode to 'mixed'.
        moss_json = simple_defaults("linux") | {
            "dataset.path": "/tmp/images",
            "dataset.caption.caption_mode": "mixed_json",
        }
        anima_from_json, json_notes = apply_simple_patch(
            moss_json, {"modelFamily": "anima"}, platform="linux"
        )
        self.assertEqual(anima_from_json["dataset.caption.caption_mode"], "mixed")
        self.assertTrue(any("MOSS JSON" in n for n in json_notes))
        self.assertTrue(evaluate(anima_from_json, ui_mode="simple")["valid"])


if __name__ == "__main__":
    unittest.main()
