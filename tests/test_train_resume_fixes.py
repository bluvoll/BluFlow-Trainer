"""Regression tests for MOSS-Image training loop, config validation, and exact-resume audit fixes."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace as NS

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator

from trainer.data.bucket import BucketManager
from trainer.data.cache import cache_path
from trainer.data.caption import CaptionConfig
from trainer.data.dataset import DatasetConfig, MageFlowDataset
from trainer.tools.inspect_checkpoint import read_metadata
from trainer.training.block_lr import BlockLRConfig
from trainer.training.config import (
    Config,
    OptimizerConfig,
    ScheduleConfig,
    TrainConfig,
    load_config,
    validate_model_options,
)
from trainer.training.flow import FlowConfig, load_flux2_bn_stats
from trainer.training.flow_rng import FlowRNG
from trainer.training.optim import build_optimizer, build_scheduler
from trainer.training.params import (
    AdapterConfig,
    ComponentLRs,
    apply_adapter,
    build_adapter_param_groups,
    build_param_groups,
)
from trainer.training.quant import QuantConfig, quantize_module
from trainer.training.resolution_schedule import ResolutionSchedule
from trainer.training.timing import TrainingTiming
from trainer.training.train import Trainer


def _make_tiny_moss(num_layers: int = 4, dim: int = 64):
    from trainer.modeling.moss_image import MOSSImage, MOSSParams

    params = MOSSParams(
        num_layers=num_layers,
        dim=dim,
        num_heads=4,
        ffn_dim=dim * 2,
        text_dim=32,
        latent_channels=128,
    )
    model = MOSSImage(params)
    model.configure_execution(False)
    return model


def _make_base_trainer(
    root: Path,
    *,
    kind: str = "lora",
    lycoris_algo: str = "locon",
    rank: int = 2,
    alpha: float = 2.0,
    loraplus_lr_ratio: float = 1.0,
    quant_cfg: QuantConfig | None = None,
    opt_kind: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    component_lr: ComponentLRs | None = None,
    block_lr: BlockLRConfig | None = None,
    with_scheduler: bool = True,
    total_steps: int = 10,
    run_name: str = "resume-test",
    num_layers: int = 4,
    dim: int = 64,
    dtype: torch.dtype = torch.float32,
):
    torch.manual_seed(42)
    acc = Accelerator(cpu=True, gradient_accumulation_steps=1)
    cfg = Config(dataset=DatasetConfig(path=str(root)))
    cfg.train.model_family = "moss_image"
    cfg.train.run_name = run_name
    cfg.train.dtype = "bfloat16" if dtype == torch.bfloat16 else "float32"
    cfg.train.save_optimizer_state = True
    cfg.train.gradient_accumulation_steps = 1
    cfg.adapter = AdapterConfig(
        kind=kind,
        lycoris_algo=lycoris_algo,
        rank=rank,
        alpha=alpha,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
        loraplus_lr_ratio=loraplus_lr_ratio,
        moss_train_text_refiner=True,
    )
    cfg.quant = quant_cfg or QuantConfig()
    cfg.optimizer = OptimizerConfig(kind=opt_kind, lr=lr, weight_decay=weight_decay)
    cfg.component_lr = component_lr or ComponentLRs()
    cfg.block_lr = block_lr or BlockLRConfig()
    cfg.schedule = ScheduleConfig(kind="linear", warmup_steps=0)

    model = _make_tiny_moss(num_layers=num_layers, dim=dim).to(dtype=dtype)
    if cfg.quant.mode != "none":
        model = quantize_module(model, cfg.quant, torch.device("cpu"), dtype, False)
    if cfg.is_lora:
        apply_adapter(model, cfg.adapter)
        report = build_adapter_param_groups(
            model,
            cfg.component_lr,
            default_lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            block_lr=cfg.block_lr,
            loraplus_lr_ratio=cfg.adapter.loraplus_lr_ratio,
        )
    else:
        report = build_param_groups(
            model,
            cfg.component_lr,
            default_lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            block_lr=cfg.block_lr,
        )

    trainer = Trainer.__new__(Trainer)
    trainer.cfg = cfg
    trainer.accelerator = acc
    trainer.dtype = dtype
    trainer.out_dir = root / "out"
    trainer.out_dir.mkdir(parents=True, exist_ok=True)
    trainer.transformer = model
    trainer.text_encoder = None
    trainer.groups = report.groups
    trainer.total_steps = total_steps
    trainer.steps_per_epoch = total_steps
    trainer.global_step = 0
    trainer.successful_updates = 0
    trainer.skipped_updates = 0
    trainer.consecutive_nonfinite = 0
    trainer.total_images_seen = 0
    trainer.total_supervised_tokens = 0.0
    trainer.start_epoch = 0
    trainer.resume_skip_batches = 0
    trainer.data_epoch = 0
    trainer.data_cursor = 0
    trainer.sampling_identity = None
    trainer._last_update_lrs = None
    trainer.source_checkpoint = None
    trainer.adapter_initialization = None
    trainer.rti_interface = None
    trainer.timing = TrainingTiming()
    trainer.flow_rng = FlowRNG(42, 0, 1, "cpu")
    trainer.optimizer = build_optimizer(
        trainer.groups, cfg.optimizer, param_order=list(model.parameters())
    )
    if with_scheduler:
        trainer.scheduler = build_scheduler(trainer.optimizer, cfg.schedule, total_steps)
        trainer.transformer, trainer.optimizer, trainer.scheduler = acc.prepare(
            trainer.transformer, trainer.optimizer, trainer.scheduler
        )
    else:
        trainer.scheduler = None
        trainer.transformer, trainer.optimizer = acc.prepare(
            trainer.transformer, trainer.optimizer
        )
    return trainer


def _write_latent_dataset(root: Path, sizes: list[tuple[int, int]], *, with_masks: bool = False):
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = root / "masks"
    if with_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)
    for i, (w, h) in enumerate(sizes):
        img_path = data_dir / f"img{i:02d}.png"
        img_path.with_suffix(".txt").write_text(f"subject_{i}, detailed eyes, portrait", encoding="utf-8")
        bm = BucketManager(no_upscale=True, max_reso=(max(w, h), max(w, h)), min_size=64, max_size=4096, reso_steps=64)
        bucket = bm.select_bucket(w, h)[0]
        cpath = cache_path(img_path, bucket)
        save_file(
            {"latents": torch.full((128, 1, bucket[1] // 16, bucket[0] // 16), (i + 1) * 0.1)},
            str(cpath),
            metadata={"original_size": f"{w}x{h}"},
        )
        if with_masks:
            arr = np.zeros((h, w), dtype=np.uint8)
            arr[: h // 2, : w // 2] = 255
            Image.fromarray(arr, mode="L").save(mask_dir / f"img{i:02d}.png")
    return data_dir, (mask_dir if with_masks else None)


class TestExactResumeHardening(unittest.TestCase):
    def test_checkpoint_id_matches_and_rejects_stale_state_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = _make_base_trainer(root)
            try:
                t1.global_step = 3
                t1.successful_updates = 3
                t1.save("step000003")

                ckpt_file = t1.out_dir / "resume-test-step000003.safetensors"
                state_dir = t1.out_dir / "resume-test-step000003-state"
                saved_json = json.loads((state_dir / "state.json").read_text())
                meta = read_metadata(ckpt_file)["training_state"]
                self.assertTrue(saved_json["checkpoint_id"])
                self.assertEqual(saved_json["checkpoint_id"], meta["checkpoint_id"])

                # Matching pair resumes cleanly.
                t2 = _make_base_trainer(root)
                try:
                    t2._resume(str(ckpt_file))
                    self.assertEqual(t2.global_step, 3)
                finally:
                    t2.accelerator.free_memory()

                # Overwrite .safetensors with save_optimizer_state=False -> stale -state dir left behind.
                t1.cfg.train.save_optimizer_state = False
                t1.global_step = 7
                t1.save("step000003")
                new_meta = read_metadata(ckpt_file)["training_state"]
                self.assertNotEqual(new_meta["checkpoint_id"], saved_json["checkpoint_id"])

                t3 = _make_base_trainer(root)
                load_called = []
                t3.accelerator.load_state = lambda *a, **k: load_called.append(1)
                try:
                    with self.assertRaisesRegex(ValueError, "Checkpoint mismatch|stale"):
                        t3._resume(str(ckpt_file))
                    self.assertEqual(load_called, [])
                finally:
                    t3.accelerator.free_memory()

                # Legacy checkpoint lacking checkpoint_id on BOTH safetensors and state.json remains tolerant.
                legacy_sf = root / "legacy-step000001.safetensors"
                legacy_state = root / "legacy-step000001-state"
                (legacy_state / "accelerator").mkdir(parents=True)
                save_file({"w": torch.zeros(2)}, str(legacy_sf), metadata={"step": "1"})
                (legacy_state / "state.json").write_text(json.dumps({"global_step": 1}))
                t4 = _make_base_trainer(root)
                t4.accelerator.load_state = lambda *a, **k: None
                try:
                    t4._resume(str(legacy_sf))
                    self.assertEqual(t4.global_step, 1)
                finally:
                    t4.accelerator.free_memory()
            finally:
                t1.accelerator.free_memory()

    def test_quantization_resume_validation_rejects_layout_changes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 256-dim linear so SDNQ actually quantizes interior MOSS layers.
            base_q = QuantConfig(
                mode="training",
                backend="sdnq",
                weights_dtype="uint8",
                group_size=-1,
                use_hadamard=False,
                use_quantized_matmul=False,
            )
            t1 = _make_base_trainer(
                root,
                kind="none",
                quant_cfg=base_q,
                opt_kind="adamw8bit",
                num_layers=4,
                dim=256,
                dtype=torch.bfloat16,
            )
            try:
                t1.global_step = 2
                t1.save("step000002")
                state_dir = t1.out_dir / "resume-test-step000002-state"
                saved = json.loads((state_dir / "state.json").read_text())
                qstate = saved["quant_state"]
                self.assertEqual(qstate["mode"], "training")
                self.assertEqual(qstate["weights_dtype"], "uint8")
                self.assertGreater(qstate["quantized_layer_count"], 0)
                self.assertEqual(len(qstate["quantized_layer_names"]), qstate["quantized_layer_count"])

                # Exact matching quant layout resumes cleanly.
                t_ok = _make_base_trainer(
                    root,
                    kind="none",
                    quant_cfg=QuantConfig(
                        mode="training",
                        backend="sdnq",
                        weights_dtype="uint8",
                        group_size=-1,
                        use_hadamard=False,
                        use_quantized_matmul=False,
                    ),
                    opt_kind="adamw8bit",
                    num_layers=4,
                    dim=256,
                    dtype=torch.bfloat16,
                )
                try:
                    t_ok._resume(str(state_dir))
                    self.assertEqual(t_ok.global_step, 2)
                finally:
                    t_ok.accelerator.free_memory()

                # Layout mismatches MUST be rejected BEFORE load_state().
                mismatches = [
                    QuantConfig(mode="training", weights_dtype="int8", group_size=-1, use_quantized_matmul=False),
                    QuantConfig(mode="training", weights_dtype="uint8", group_size=0, use_quantized_matmul=False),
                    QuantConfig(mode="training", weights_dtype="uint8", group_size=-1, skip_policy="mlp_down", use_quantized_matmul=False),
                    QuantConfig(mode="training", weights_dtype="uint8", group_size=-1, extra_skip=["layers.1.proj.q"], use_quantized_matmul=False),
                    QuantConfig(mode="none"),
                ]
                for bad_q in mismatches:
                    t_bad = _make_base_trainer(
                        root,
                        kind="none",
                        quant_cfg=bad_q,
                        opt_kind="adamw8bit",
                        num_layers=4,
                        dim=256,
                        dtype=torch.bfloat16,
                    )
                    loaded = []
                    t_bad.accelerator.load_state = lambda *a, **k: loaded.append(1)
                    try:
                        with self.assertRaisesRegex(ValueError, "quantization layout changed"):
                            t_bad._resume(str(state_dir))
                        self.assertEqual(loaded, [])
                    finally:
                        t_bad.accelerator.free_memory()

                # Also verify use_hadamard toggle is caught before load_state.
                t_had = _make_base_trainer(
                    root,
                    kind="none",
                    quant_cfg=QuantConfig(
                        mode="training",
                        weights_dtype="uint8",
                        group_size=-1,
                        use_hadamard=False,
                        use_quantized_matmul=False,
                    ),
                    opt_kind="adamw8bit",
                    num_layers=4,
                    dim=256,
                    dtype=torch.bfloat16,
                )
                t_had.cfg.quant.use_hadamard = True
                loaded = []
                t_had.accelerator.load_state = lambda *a, **k: loaded.append(1)
                try:
                    with self.assertRaisesRegex(ValueError, "use_hadamard"):
                        t_had._resume(str(state_dir))
                    self.assertEqual(loaded, [])
                finally:
                    t_had.accelerator.free_memory()
            finally:
                t1.accelerator.free_memory()

    def test_adapter_and_optimizer_group_resume_rejects_mismatches_before_load_state(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = _make_base_trainer(
                root,
                kind="lora",
                rank=2,
                alpha=4.0,
                loraplus_lr_ratio=2.0,
                lr=1e-3,
                weight_decay=0.01,
                total_steps=10,
            )
            try:
                # Advance scheduler 3 steps so live group["lr"] != initial_lr!
                for _ in range(3):
                    t1.scheduler.step()
                t1.global_step = 3
                t1.save("step000003")
                state_dir = t1.out_dir / "resume-test-step000003-state"

                # Exact matching config resumes cleanly even though live LR had decayed.
                t_ok = _make_base_trainer(
                    root, kind="lora", rank=2, alpha=4.0, loraplus_lr_ratio=2.0, lr=1e-3, weight_decay=0.01
                )
                try:
                    t_ok._resume(str(state_dir))
                    self.assertEqual(t_ok.global_step, 3)
                finally:
                    t_ok.accelerator.free_memory()

                # Reject LoRA+ 2 -> 0.5 (reorders A/B groups!), LoRA+ 2 -> 4, alpha 4 -> 8,
                # rank 2 -> 4, lr change, weight_decay change, optimizer kind change, adapter kind change.
                cases = [
                    dict(loraplus_lr_ratio=0.5),
                    dict(loraplus_lr_ratio=4.0),
                    dict(alpha=8.0),
                    dict(rank=4),
                    dict(lr=5e-4),
                    dict(weight_decay=0.05),
                    dict(opt_kind="adamw8bit"),
                    dict(kind="lokr", loraplus_lr_ratio=1.0),
                ]
                for override in cases:
                    kw = dict(
                        kind="lora", rank=2, alpha=4.0, loraplus_lr_ratio=2.0, lr=1e-3, weight_decay=0.01, opt_kind="adamw"
                    )
                    kw.update(override)
                    t_bad = _make_base_trainer(root, **kw)
                    loaded = []
                    t_bad.accelerator.load_state = lambda *a, **k: loaded.append(1)
                    try:
                        with self.assertRaisesRegex(ValueError, "weights-only"):
                            t_bad._resume(str(state_dir))
                        self.assertEqual(loaded, [], f"load_state called despite mismatch {override}")
                    finally:
                        t_bad.accelerator.free_memory()
            finally:
                t1.accelerator.free_memory()

        # Also check LyCORIS alpha / lycoris_wd_on_output mismatch rejection.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = _make_base_trainer(root, kind="lycoris_lora", lycoris_algo="locon", rank=2, alpha=2.0)
            try:
                t1.global_step = 1
                t1.save("step000001")
                state_dir = t1.out_dir / "resume-test-step000001-state"

                t_alpha = _make_base_trainer(root, kind="lycoris_lora", lycoris_algo="locon", rank=2, alpha=4.0)
                loaded = []
                t_alpha.accelerator.load_state = lambda *a, **k: loaded.append(1)
                try:
                    with self.assertRaisesRegex(ValueError, "adapter settings changed"):
                        t_alpha._resume(str(state_dir))
                    self.assertEqual(loaded, [])
                finally:
                    t_alpha.accelerator.free_memory()

                t_wd = _make_base_trainer(root, kind="lycoris_lora", lycoris_algo="locon", rank=2, alpha=2.0)
                t_wd.cfg.adapter.lycoris_wd_on_output = False
                loaded = []
                t_wd.accelerator.load_state = lambda *a, **k: loaded.append(1)
                try:
                    with self.assertRaisesRegex(ValueError, "lycoris_wd_on_output"):
                        t_wd._resume(str(state_dir))
                    self.assertEqual(loaded, [])
                finally:
                    t_wd.accelerator.free_memory()
            finally:
                t1.accelerator.free_memory()

    def test_universal_sampling_identity_data_cursor_nonfinite_and_private_rng(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, mask_dir = _write_latent_dataset(root, [(128, 128)] * 4, with_masks=True)

            def build_data_trainer(
                *,
                batch_size: int = 2,
                pack_resolutions: bool = False,
                pack_mode: str = "samples",
                max_text_tokens: int = 512,
            ):
                t = _make_base_trainer(root)
                t.cfg.dataset = DatasetConfig(
                    path=str(data_dir),
                    source="latents",
                    resolution=128,
                    min_bucket_reso=64,
                    cache_validation="off",
                    mask_path=str(mask_dir),
                    use_masks=True,
                )
                t.cfg.train.batch_size = batch_size
                t.cfg.train.pack_resolutions = pack_resolutions
                t.cfg.train.pack_mode = pack_mode
                t.cfg.train.max_text_tokens = max_text_tokens
                t.cfg.train.num_workers = 0
                t.cfg.train.epochs = 3
                Trainer._build_data(t)
                return t

            # Unweighted sample mode gets a universal sampling_identity AND private DataLoader generator!
            t1 = build_data_trainer(batch_size=2)
            try:
                self.assertFalse(t1.dataset.weighted)
                self.assertIsNotNone(t1.sampling_identity)
                self.assertIsNotNone(t1.loader.generator)

                # Iterating loader must not perturb global CPU RNG (B31).
                before_rng = torch.get_rng_state().clone()
                _ = list(t1.loader)
                self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))

                # Persist data_epoch, data_cursor, and consecutive_nonfinite in state.json and restore them.
                t1.global_step = 1
                t1.data_epoch = 1
                t1.data_cursor = 2
                t1.consecutive_nonfinite = 2
                t1.save("step000001")
                state_dir = t1.out_dir / "resume-test-step000001-state"

                t_same = build_data_trainer(batch_size=2)
                try:
                    t_same._resume(str(state_dir))
                    self.assertEqual(t_same.start_epoch, 1)
                    self.assertEqual(t_same.resume_skip_batches, 2)
                    self.assertEqual(t_same.data_epoch, 1)
                    self.assertEqual(t_same.data_cursor, 2)
                    self.assertEqual(t_same.consecutive_nonfinite, 2)
                finally:
                    t_same.accelerator.free_memory()

                # Changing batch_size, max_text_tokens, or pack_resolutions/pack_mode rejects resume!
                for label, kw in [
                    ("batch_size", dict(batch_size=1)),
                    ("max_text_tokens", dict(max_text_tokens=128)),
                    ("pack_samples", dict(pack_resolutions=True, pack_mode="samples")),
                    ("pack_tokens", dict(pack_resolutions=True, pack_mode="tokens")),
                ]:
                    t_diff = build_data_trainer(**kw)
                    try:
                        self.assertNotEqual(t_diff.sampling_identity, t1.sampling_identity, label)
                        with self.assertRaisesRegex(ValueError, "weights-only"):
                            t_diff._resume(str(state_dir))
                    finally:
                        t_diff.accelerator.free_memory()

                # Repainting a mask file changes mask fingerprint and rejects resume!
                mask0 = mask_dir / "img00.png"
                arr = np.full((128, 128), 255, dtype=np.uint8)
                Image.fromarray(arr, mode="L").save(mask0)
                t_mask = build_data_trainer(batch_size=2)
                try:
                    self.assertNotEqual(t_mask.sampling_identity, t1.sampling_identity)
                    with self.assertRaisesRegex(ValueError, "data/"):
                        t_mask._resume(str(state_dir))
                finally:
                    t_mask.accelerator.free_memory()
            finally:
                t1.accelerator.free_memory()


class TestTokenPackingHorizon(unittest.TestCase):
    def test_unweighted_token_packing_computes_exact_per_epoch_steps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Exact audit reproduction: 512, 1024, 1024, 1280 with seed=3, budget=8576 -> epoch 0 has 2 packs, epoch 1 has 3 packs!
            data_dir, _ = _write_latent_dataset(
                root, [(512, 512), (1024, 1024), (1024, 1024), (1280, 1280)]
            )
            t = _make_base_trainer(root)
            try:
                t.cfg.dataset = DatasetConfig(
                    path=str(data_dir),
                    source="latents",
                    resolution=1280,
                    min_bucket_reso=64,
                    cache_validation="off",
                )
                t.cfg.train.pack_resolutions = True
                t.cfg.train.pack_mode = "tokens"
                t.cfg.train.pack_token_budget = 8576
                t.cfg.train.seed = 3
                t.cfg.train.epochs = 2
                t.cfg.train.max_steps = None
                t.cfg.train.num_workers = 0
                Trainer._build_data(t)
                self.assertFalse(t.dataset.weighted)
                self.assertEqual(t.epoch_steps, [2, 3])
                self.assertEqual(t.total_steps, 5)
                self.assertEqual(t.sampler.epoch_step_offsets, [0, 2])

                # max_steps still overrides when explicitly set.
                t.cfg.train.max_steps = 4
                Trainer._build_data(t)
                self.assertEqual(t.epoch_steps, [2, 3])
                self.assertEqual(t.total_steps, 4)

                # Full 2-epoch run executes all 5 updates without truncating epoch 2!
                t.cfg.train.max_steps = None
                Trainer._build_data(t)
                t.loader = t.accelerator.prepare_data_loader(t.loader)
                t.cfg.train.save_every_epochs = None
                t.cfg.train.save_every_steps = None
                t.cfg.train.skip_final_save = True
                t.cfg.train.log_every = 100
                t.cfg.optimizer.max_grad_norm = 0.0
                t.progress_mode = "off"
                t.bar = t._eta_anchor = t.self_flow_ema = t.perceptual = t.adversarial = t.phase = None
                t._report = t._set_phase = t._set_rti_budget = t._apply_lr_mul = lambda: None
                t._all_modules_params = lambda: [p for p in t.transformer.parameters() if p.requires_grad]
                seen_paths = []

                def step_track(batch):
                    seen_paths.extend(batch["paths"])
                    p = next(p for p in t.transformer.parameters() if p.requires_grad)
                    return (p.float() ** 2).mean(), None

                t._step = step_track
                t.train()
                self.assertEqual(t.global_step, 5)
                self.assertEqual(t.successful_updates, 5)
                # 4 images x 2 epochs = all 8 presentations visited (no dropped final image!).
                self.assertEqual(len(seen_paths), 8)
            finally:
                t.accelerator.free_memory()

    def test_texture_curriculum_sets_curriculum_before_measuring_sampler_horizon(self):
        from trainer.data.dataset import SubsetConfig
        from trainer.data.texture import TextureConfig
        from trainer.training.curriculum import Curriculum, Phase

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tex_dir = root / "tex"
            reg_dir = root / "reg"
            tex_dir.mkdir()
            reg_dir.mkdir()
            # 3 texture=True images + 1 texture=False image, same 512x512 bucket, batch_size=2:
            # unified bucket -> 2 batches; texture-split -> 2 + 1 = 3 batches!
            for i in range(3):
                p = tex_dir / f"t{i}.png"
                Image.new("RGB", (512, 512), color=(i * 40, 20, 30)).save(p)
                p.with_suffix(".txt").write_text(f"tex_{i}", encoding="utf-8")
            rp = reg_dir / "r0.png"
            Image.new("RGB", (512, 512), color=(10, 80, 120)).save(rp)
            rp.with_suffix(".txt").write_text("reg_0", encoding="utf-8")

            t = _make_base_trainer(root)
            try:
                t.cfg.dataset = DatasetConfig(
                    subsets=[
                        SubsetConfig(path=str(tex_dir), num_repeats=1, texture=True),
                        SubsetConfig(path=str(reg_dir), num_repeats=1, texture=False),
                    ],
                    source="encode",
                    resolution=512,
                    min_bucket_reso=64,
                    cache_validation="off",
                    texture=TextureConfig(canvases=[(512, 512)], oversize="pad"),
                )
                t.cfg.curriculum = Curriculum([
                    Phase(at=0.0, t_range=(0.0, 1.0), mode="fullres"),
                    Phase(at=0.5, t_range=(0.0, 1.0), mode="texture"),
                ])
                t.cfg.train.batch_size = 2
                t.cfg.train.epochs = 2
                t.cfg.train.max_steps = None
                t.cfg.train.num_workers = 0
                t.cfg.train.pack_resolutions = False
                Trainer._build_data(t)
                self.assertEqual(len(t.sampler), 3)
                self.assertEqual(t.total_batches, 3)
                self.assertEqual(t.steps_per_epoch, 3)
                self.assertEqual(t.total_steps, 6)
                self.assertEqual(t.sampler.curriculum_steps_per_epoch, 3)
                self.assertEqual(t.sampler.curriculum_total_steps, 6)

                # Weighted dataset + texture curriculum also measures split-bucket epoch_steps!
                t.cfg.dataset = DatasetConfig(
                    subsets=[
                        SubsetConfig(path=str(tex_dir), num_repeats=1.0, texture=True),
                        SubsetConfig(path=str(reg_dir), target_images=1, texture=False),
                    ],
                    source="encode",
                    resolution=512,
                    min_bucket_reso=64,
                    cache_validation="off",
                    texture=TextureConfig(canvases=[(512, 512)], oversize="skip"),
                )
                Trainer._build_data(t)
                self.assertTrue(t.dataset.weighted)
                self.assertEqual(t.epoch_steps, [3, 3])
                self.assertEqual(t.sampler.epoch_step_offsets, [0, 3])
                self.assertEqual(t.total_steps, 6)
                self.assertEqual(t.sampler.curriculum_total_steps, 6)
            finally:
                t.accelerator.free_memory()


class TestSafeCheckpointPruning(unittest.TestCase):
    def _stub_pruner(self, out_dir: Path, run_name: str, keep_last_n: int):
        t = Trainer.__new__(Trainer)
        t.out_dir = out_dir
        t.steps_per_epoch = 10
        t.cfg = NS(train=NS(run_name=run_name, keep_last_n=keep_last_n))
        return t

    def test_final_checkpoint_protected_when_run_name_looks_like_periodic_tag(self):
        for run_name in ("epoch001", "step001"):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                # Final checkpoint and its siblings.
                final_files = [
                    out / f"{run_name}.safetensors",
                    out / f"{run_name}.json",
                    out / f"{run_name}_te.safetensors",
                ]
                for f in final_files:
                    save_file({"w": torch.zeros(1)}, str(f), metadata={"run": run_name, "step": "30"}) if f.suffix == ".safetensors" else f.write_text("{}")
                final_state = out / f"{run_name}-state"
                final_state.mkdir()
                (final_state / "state.json").write_text(json.dumps({"global_step": 30, "run_name": run_name}))

                # Three periodic checkpoints.
                for step in (10, 20, 30):
                    tag = f"{run_name}-step{step:06d}"
                    save_file({"w": torch.zeros(1)}, str(out / f"{tag}.safetensors"), metadata={"run": run_name, "step": str(step)})
                    (out / f"{tag}.json").write_text("{}")
                    sd = out / f"{tag}-state"
                    sd.mkdir()
                    (sd / "state.json").write_text(json.dumps({"global_step": step, "run_name": run_name}))

                pruner = self._stub_pruner(out, run_name, keep_last_n=1)
                pruner._prune_checkpoints()

                # Final files and state MUST survive.
                for f in final_files:
                    self.assertTrue(f.exists(), f"final file {f.name} was deleted!")
                self.assertTrue(final_state.exists(), f"final state dir {final_state.name} was deleted!")
                # Newest periodic survives; older two pruned.
                self.assertTrue((out / f"{run_name}-step000030.safetensors").exists())
                self.assertFalse((out / f"{run_name}-step000010.safetensors").exists())
                self.assertFalse((out / f"{run_name}-step000020.safetensors").exists())

    def test_unrelated_dirs_and_other_run_legacy_files_never_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            run_name = "myrun"

            # Unrelated directory and json without ownership metadata.
            unrelated_dir = out / "step000001"
            unrelated_dir.mkdir()
            (unrelated_dir / "notes.txt").write_text("do not delete")
            unrelated_json = out / "epoch001.json"
            unrelated_json.write_text("{}")

            # Another run's legacy checkpoint.
            other_sf = out / "step000002.safetensors"
            save_file({"w": torch.zeros(1)}, str(other_sf), metadata={"run": "other_run", "step": "2"})

            # Verified legacy checkpoint owned by THIS run.
            own_legacy_sf = out / "step000003.safetensors"
            save_file({"w": torch.zeros(1)}, str(own_legacy_sf), metadata={"run": run_name, "step": "3"})
            own_legacy_state = out / "step000003-state"
            own_legacy_state.mkdir()
            (own_legacy_state / "state.json").write_text(json.dumps({"global_step": 3, "run_name": run_name}))

            # Two newer prefixed checkpoints.
            for step in (10, 20):
                tag = f"{run_name}-step{step:06d}"
                save_file({"w": torch.zeros(1)}, str(out / f"{tag}.safetensors"), metadata={"run": run_name, "step": str(step)})

            pruner = self._stub_pruner(out, run_name, keep_last_n=2)
            pruner._prune_checkpoints()

            self.assertTrue((unrelated_dir / "notes.txt").exists())
            self.assertTrue(unrelated_json.exists())
            self.assertTrue(other_sf.exists())
            # Own legacy checkpoint was older than keep_last_n=2 and verified -> pruned.
            self.assertFalse(own_legacy_sf.exists())
            self.assertFalse(own_legacy_state.exists())
            # Both newer prefixed checkpoints survive.
            self.assertTrue((out / f"{run_name}-step000010.safetensors").exists())
            self.assertTrue((out / f"{run_name}-step000020.safetensors").exists())


class TestFractionalAndEmptyMasks(unittest.TestCase):
    def _run_packed_tokens_grad(self, batches, grad_accum: int):
        acc = Accelerator(cpu=True, gradient_accumulation_steps=grad_accum)

        class _ScaleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.float32))

            def forward(self, hidden_states, **kw):
                return ([x * self.w for x in hidden_states],)

        model = _ScaleModel()
        w = model.w
        opt = torch.optim.SGD([w], lr=0.1)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        loader = DataLoader(batches, batch_size=None, collate_fn=lambda x: x)
        model, opt, sched, loader = acc.prepare(model, opt, sched, loader)

        t = Trainer.__new__(Trainer)
        t.cfg = Config(dataset=DatasetConfig(path="/unused", mask_path="/unused"))
        t.cfg.train.pack_resolutions = True
        t.cfg.train.pack_mode = "tokens"
        t.cfg.train.epochs = 1
        t.cfg.train.gradient_accumulation_steps = grad_accum
        t.cfg.train.log_every = 100
        t.cfg.train.save_every_steps = None
        t.cfg.train.save_every_epochs = None
        t.cfg.train.skip_final_save = True
        t.cfg.optimizer = OptimizerConfig(kind="adamw", lr=0.1, max_grad_norm=0.0)
        t.cfg.flow = FlowConfig(hf_scale=0.2, hf_exponent=1.0)
        t.accelerator = acc
        t.dtype = torch.float32
        t.transformer = model
        t.optimizer = opt
        t.scheduler = sched
        t.loader = loader
        t.sampler = NS(set_epoch=lambda _: None)
        t.phase = t.self_flow_ema = t.rti_interface = t.adversarial = t.perceptual = t.paired_texture = t.slider = None
        t.bar = t._eta_anchor = None
        t.hf_patch = 1
        t.hf_unpack_2x2 = False
        t.hf_flux2_bn = None
        t._encode = lambda captions: None
        t._preserve_term = lambda: 0.0
        t._report = t._set_phase = t._set_rti_budget = t._apply_lr_mul = lambda: None
        t._all_modules_params = lambda: [w]
        t.start_epoch = t.resume_skip_batches = t.global_step = 0
        t.successful_updates = t.skipped_updates = t.consecutive_nonfinite = 0
        t.total_steps = 10
        t.progress_mode = "off"
        t.flow_rng = FlowRNG(42, 0, 1, "cpu")

        import trainer.training.train as train_mod

        orig_prepare = train_mod.prepare_training_flow_batch
        train_mod.prepare_training_flow_batch = lambda x, *a, **k: (
            x * 0.5,
            x.new_full((x.shape[0],), 0.6),
            -x,
            None,
            None,
        )
        grads = []
        opt.optimizer.register_step_pre_hook(lambda o, a, k: grads.append(w.grad.detach().clone()))
        try:
            t.train()
        finally:
            train_mod.prepare_training_flow_batch = orig_prepare
            acc.free_memory()
        return grads, t

    def test_fractional_mask_mass_matches_combined_vs_split_accumulated(self):
        torch.manual_seed(7)
        x1 = torch.randn(1, 8, 1, 4, 4)
        x2 = torch.randn(1, 8, 1, 4, 4)
        # Mask 1 has total spatial mass 0.25 (< 1.0!); Mask 2 has total spatial mass 1.0.
        m1 = torch.zeros(1, 1, 4, 4)
        m1[0, 0, 1, 1] = 0.25
        m2 = torch.zeros(1, 1, 4, 4)
        m2[0, 0, 2, 2] = 1.0

        combined = [{"latents": [x1, x2], "mask": [m1, m2], "captions": ["a", "b"], "paths": ["a", "b"]}]
        split = [
            {"latents": [x1], "mask": [m1], "captions": ["a"], "paths": ["a"]},
            {"latents": [x2], "mask": [m2], "captions": ["b"], "paths": ["b"]},
        ]

        g_combined, _ = self._run_packed_tokens_grad(combined, grad_accum=1)
        g_split, _ = self._run_packed_tokens_grad(split, grad_accum=2)
        self.assertEqual(len(g_combined), 1)
        self.assertEqual(len(g_split), 1)
        torch.testing.assert_close(g_split[0], g_combined[0], rtol=1e-5, atol=1e-6)

    def test_globally_empty_mask_skips_without_advancing_optimizer_or_scheduler(self):
        torch.manual_seed(11)
        x1 = torch.randn(1, 8, 1, 4, 4)
        x2 = torch.randn(1, 8, 1, 4, 4)
        empty_m = torch.zeros(1, 1, 4, 4)
        valid_m = torch.zeros(1, 1, 4, 4)
        valid_m[0, 0, 0, 0] = 0.5

        batches = [
            {"latents": [x1], "mask": [empty_m], "captions": ["empty"], "paths": ["empty"]},
            {"latents": [x2], "mask": [valid_m], "captions": ["valid"], "paths": ["valid"]},
        ]
        grads, t = self._run_packed_tokens_grad(batches, grad_accum=1)
        # Only the valid batch stepped the optimizer/scheduler!
        self.assertEqual(len(grads), 1)
        self.assertEqual(t.successful_updates, 1)
        self.assertEqual(t.global_step, 1)
        self.assertEqual(t.consecutive_nonfinite, 0)
        self.assertEqual(t.scheduler.scheduler.last_epoch, 1)
        self.assertTrue(torch.isfinite(grads[0]).all())


class TestConfigValidation(unittest.TestCase):
    def _write_toml(self, root: Path, text: str) -> Path:
        p = root / "cfg.toml"
        p.write_text(text, encoding="utf-8")
        return p

    def test_b7_quant_training_requires_sdnq_optimizer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = """
[dataset]
path = "/images"
[train]
model_family = "moss_image"
dtype = "bfloat16"
[adapter]
kind = "none"
[quant]
mode = "training"
[optimizer]
kind = "{opt}"
"""
            with self.assertRaisesRegex(ValueError, "SDNQ-family optimizer"):
                load_config(self._write_toml(root, base.format(opt="adamw")))
            with self.assertRaisesRegex(ValueError, "Optimi does not yet support"):
                load_config(self._write_toml(root, base.format(opt="optimi_adamw")))
            for ok_opt in ("adamw8bit", "adafactor", "came", "sinkgd"):
                cfg = load_config(self._write_toml(root, base.format(opt=ok_opt)))
                self.assertEqual(cfg.optimizer.kind, ok_opt)

    def test_b14_convrot_rejects_save_optimizer_state(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            text = """
[dataset]
path = "/images"
[train]
model_family = "moss_image"
dtype = "bfloat16"
save_optimizer_state = {save_opt}
[adapter]
kind = "lycoris_lora"
lycoris_algo = "locon"
lycoris_bypass = true
dtype = "bfloat16"
[quant]
mode = "frozen"
backend = "convrot"
"""
            with self.assertRaisesRegex(ValueError, "save_optimizer_state"):
                load_config(self._write_toml(root, text.format(save_opt="true")))
            cfg = load_config(self._write_toml(root, text.format(save_opt="false")))
            self.assertEqual(cfg.quant.backend, "convrot")

    def test_b14_batch_size_and_grad_accum_positive_non_bool_int(self):
        for bad in (0, -1, True, False, 1.5, "2"):
            with self.assertRaises(ValueError):
                TrainConfig(batch_size=bad)
            with self.assertRaises(ValueError):
                TrainConfig(gradient_accumulation_steps=bad)
        for bad_map in ({}, {512: 0}, {512: 4, 1024: -1}, {512: True}, {512: 2.5}, {-512: 2}):
            with self.assertRaises(ValueError):
                TrainConfig(batch_size=bad_map)
        ok = TrainConfig(batch_size={"512": 4, "1024": 2}, gradient_accumulation_steps=3)
        self.assertEqual(ok.batch_size, {512: 4, 1024: 2})

    def test_b28_optimizer_finite_nonnegative_numerics(self):
        for field_name in ("lr", "weight_decay", "max_grad_norm"):
            for bad in (-1e-5, float("nan"), float("inf"), float("-inf"), True):
                with self.assertRaisesRegex(ValueError, f"optimizer.{field_name}"):
                    OptimizerConfig(**{field_name: bad})
        ok = OptimizerConfig(lr=0.0, weight_decay=0.0, max_grad_norm=0.0)
        self.assertEqual(ok.lr, 0.0)

    def test_b28_pack_mode_tokens_requires_pack_resolutions(self):
        with self.assertRaisesRegex(ValueError, "pack_resolutions"):
            TrainConfig(pack_resolutions=False, pack_mode="tokens")
        ok = TrainConfig(model_family="moss_image", pack_resolutions=True, pack_mode="tokens")
        self.assertEqual(ok.pack_mode, "tokens")

    def test_b28_component_lr_active_targets_and_base_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Positive text_attn LR with moss_train_text_refiner=false must fail.
            text = """
[dataset]
path = "/images"
[train]
model_family = "moss_image"
[adapter]
kind = "lora"
moss_train_text_refiner = false
[component_lr]
text_attn = 1e-5
"""
            with self.assertRaisesRegex(ValueError, "moss_train_text_refiner"):
                load_config(self._write_toml(root, text))

            # Explicit 0.0 freeze is allowed when refiner is off.
            ok_cfg = load_config(self._write_toml(root, text.replace("1e-5", "0.0")))
            self.assertEqual(ok_cfg.component_lr.text_attn, 0.0)

            # Positive text_attn LR succeeds when moss_train_text_refiner=true.
            ok_cfg2 = load_config(self._write_toml(root, text.replace("false", "true")))
            self.assertEqual(ok_cfg2.component_lr.text_attn, 1e-5)

            # component_lr.base rejected for adapters (both positive and zero).
            for base_lr in ("1e-5", "0.0"):
                base_text = f"""
[dataset]
path = "/images"
[train]
model_family = "moss_image"
[adapter]
kind = "lora"
components = ["image_attn", "base"]
[component_lr]
base = {base_lr}
"""
                with self.assertRaisesRegex(ValueError, "component_lr.*base"):
                    load_config(self._write_toml(root, base_text))

    def test_b24_protected_tags_merged_with_protected_tags_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tags_file = root / "protected.txt"
            tags_file.write_text("# comment\nBlue Eyes\n1girl\n", encoding="utf-8")
            toml_path = self._write_toml(
                root,
                f"""
[dataset]
path = "/images"
[dataset.caption]
protected_tags = ["Masterpiece", "1girl", "  Sharp Focus  "]
protected_tags_file = "{tags_file}"
""",
            )
            cfg = load_config(toml_path)
            self.assertEqual(
                cfg.dataset.caption.protected_tags,
                {"blue eyes", "1girl", "masterpiece", "sharp focus"},
            )

    def test_b22_bucket_reso_steps_mod_16_for_moss(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad_step in (0, -16, 8, 24):
                text = f"""
[dataset]
path = "/images"
bucket_reso_steps = {bad_step}
[train]
model_family = "moss_image"
"""
                with self.assertRaisesRegex(ValueError, "bucket_reso_steps"):
                    load_config(self._write_toml(root, text))
            for good_step in (16, 32, 64):
                text = f"""
[dataset]
path = "/images"
bucket_reso_steps = {good_step}
[train]
model_family = "moss_image"
"""
                cfg = load_config(self._write_toml(root, text))
                self.assertEqual(cfg.dataset.bucket_reso_steps, good_step)


class TestAccelerateGuards(unittest.TestCase):
    def test_b30_rejects_accelerate_grad_accum_env_override(self):
        old = os.environ.get("ACCELERATE_GRADIENT_ACCUMULATION_STEPS")
        os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = "4"
        acc = None
        try:
            acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
            t = Trainer.__new__(Trainer)
            t.cfg = Config(dataset=DatasetConfig(path="/images"))
            t.cfg.train.gradient_accumulation_steps = 2
            t.accelerator = acc
            with self.assertRaisesRegex(RuntimeError, "ACCELERATE_GRADIENT_ACCUMULATION_STEPS"):
                t._validate_accelerator_state()

            # Also verify fused_optimizer_groups / gradient_release rejects effective != 1.
            t.cfg.train.gradient_accumulation_steps = 4
            t.cfg.optimizer.fused_optimizer_groups = 2
            with self.assertRaisesRegex(RuntimeError, "gradient_accumulation_steps=1"):
                t._validate_accelerator_state()
        finally:
            if acc is not None:
                acc.free_memory()
            if old is None:
                os.environ.pop("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", None)
            else:
                os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = old

    def test_b41_dynamo_plugin_blocks_env_autocompile(self):
        old = os.environ.get("ACCELERATE_DYNAMO_BACKEND")
        os.environ["ACCELERATE_DYNAMO_BACKEND"] = "EAGER"
        acc = None
        try:
            t = Trainer.__new__(Trainer)
            plugin = t._dynamo_plugin()
            self.assertEqual(str(plugin.backend).upper().split(".")[-1], "NO")
            acc = Accelerator(cpu=True, dynamo_plugin=plugin)
            self.assertEqual(str(acc.state.dynamo_plugin.backend).upper().split(".")[-1], "NO")
            model = torch.nn.Linear(4, 4)
            prepared = acc.prepare(model)
            self.assertFalse(hasattr(prepared, "_orig_mod"))
        finally:
            if acc is not None:
                acc.free_memory()
            if old is None:
                os.environ.pop("ACCELERATE_DYNAMO_BACKEND", None)
            else:
                os.environ["ACCELERATE_DYNAMO_BACKEND"] = old


class TestAppliedLRLogsAndEpochLabels(unittest.TestCase):
    def test_b32_applied_lr_logged_and_saved_in_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t = _make_base_trainer(root, lr=1e-3, total_steps=2, run_name="lr-test")
            t.cfg.train.epochs = 1
            t.cfg.train.log_every = 1
            t.cfg.train.save_every_steps = 1
            t.cfg.train.save_every_epochs = None
            t.cfg.train.skip_final_save = True
            t.cfg.train.save_optimizer_state = False
            t.cfg.optimizer.max_grad_norm = 0.0
            t.progress_mode = "plain"
            t.bar = None
            t._eta_anchor = None
            t.self_flow_ema = t.perceptual = t.adversarial = t.phase = t.last_preserve = None
            t.sampler = NS(set_epoch=lambda _: None)
            t._report = t._set_phase = t._set_rti_budget = lambda: None
            t._all_modules_params = lambda: [p for p in t.transformer.parameters() if p.requires_grad]

            batches = [{"captions": ["a"]}, {"captions": ["b"]}]
            t.loader = t.accelerator.prepare_data_loader(DataLoader(batches, batch_size=None, collate_fn=lambda x: x))

            def fake_step(batch):
                p = next(p for p in t.transformer.parameters() if p.requires_grad)
                return (p.float() ** 2).mean(), None

            t._step = fake_step

            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    t.train()
            finally:
                t.accelerator.free_memory()

            out_lines = [line for line in buf.getvalue().splitlines() if "step " in line and "lr " in line]
            self.assertEqual(len(out_lines), 2)
            # Linear schedule over 2 steps: step 1 applied 1.00e-03, step 2 applied 5.00e-04 (NOT 0.00e+00!).
            self.assertIn("lr 1.00e-03", out_lines[0])
            self.assertIn("lr 5.00e-04", out_lines[1])

            m1 = read_metadata(t.out_dir / "lr-test-step000001.safetensors")["training_state"]
            m2 = read_metadata(t.out_dir / "lr-test-step000002.safetensors")["training_state"]
            self.assertAlmostEqual(m1["last_applied_lrs"][0], 1e-3, places=10)
            self.assertAlmostEqual(m1["optimizer_groups"][0]["settings"]["lr"], 1e-3, places=10)
            self.assertAlmostEqual(m1["next_scheduled_lrs"][0], 5e-4, places=10)
            self.assertAlmostEqual(m2["last_applied_lrs"][0], 5e-4, places=10)
            self.assertAlmostEqual(m2["optimizer_groups"][0]["settings"]["lr"], 5e-4, places=10)
            self.assertAlmostEqual(m2["next_scheduled_lrs"][0], 0.0, places=10)

    def test_b33_mid_epoch_max_steps_omits_epoch_checkpoint_and_records_token_exposure(self):
        def run_with_max_steps(max_steps: int):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                t = _make_base_trainer(root, lr=1e-3, total_steps=max_steps, run_name="ep-test")
                t.cfg.train.epochs = 2
                t.cfg.train.max_steps = max_steps
                t.cfg.train.pack_resolutions = True
                t.cfg.train.pack_mode = "tokens"
                t.cfg.train.pack_token_budget = 8576
                t.cfg.train.save_every_epochs = 1
                t.cfg.train.save_every_steps = None
                t.cfg.train.skip_final_save = False
                t.cfg.train.save_optimizer_state = False
                t.cfg.train.log_every = 100
                t.cfg.optimizer.max_grad_norm = 0.0
                t.progress_mode = "off"
                t.bar = None
                t._eta_anchor = None
                t.self_flow_ema = t.perceptual = t.adversarial = t.phase = None
                t.sampler = NS(set_epoch=lambda _: None, pack_stats=lambda: (2.0, 2048.0, 0))
                t._report = t._set_phase = t._set_rti_budget = lambda: None
                t._all_modules_params = lambda: [p for p in t.transformer.parameters() if p.requires_grad]

                # 4 batches per epoch, each with 2 images and step_weight=256 tokens.
                batches = [{"captions": ["a", "b"]} for _ in range(4)]
                t.loader = t.accelerator.prepare_data_loader(DataLoader(batches, batch_size=None, collate_fn=lambda x: x))

                def fake_step(batch):
                    t._last_step_weight = 256
                    p = next(p for p in t.transformer.parameters() if p.requires_grad)
                    return (p.float() ** 2).mean(), None

                t._step = fake_step
                saved_tags = []
                orig_save = MethodType(Trainer.save, t)
                t.save = lambda tag: (saved_tags.append(tag), orig_save(tag))
                try:
                    t.train()
                    final_meta = read_metadata(t.out_dir / "ep-test.safetensors")["training_state"]
                finally:
                    t.accelerator.free_memory()
                return saved_tags, final_meta

        # Breaking at step 2 of 4 (mid-epoch!) must NOT emit epoch001!
        tags_mid, meta_mid = run_with_max_steps(2)
        self.assertEqual(tags_mid, ["final"])
        self.assertEqual(meta_mid["pack_mode"], "tokens")
        self.assertEqual(meta_mid["total_images_seen"], 4)
        self.assertEqual(meta_mid["total_supervised_tokens"], 512.0)
        self.assertEqual(meta_mid["effective_batch_size"]["measured_avg_images_per_update"], 2.0)

        # Completing all 4 batches of epoch 0 DOES emit epoch001!
        tags_full, meta_full = run_with_max_steps(4)
        self.assertEqual(tags_full, ["epoch001", "final"])
        self.assertEqual(meta_full["total_images_seen"], 8)
        self.assertEqual(meta_full["total_supervised_tokens"], 1024.0)


class TestUnpackedFlux2HFWiring(unittest.TestCase):
    def test_hf_loss_wiring_passes_unpack_2x2_and_flux2_bn_on_moss(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vae_file = root / "vae.safetensors"
            mean = torch.linspace(-0.2, 0.2, 128, dtype=torch.float32)
            var = torch.full((128,), 3.1, dtype=torch.float32)
            save_file({"bn.running_mean": mean, "bn.running_var": var}, str(vae_file))
            bn_stats = load_flux2_bn_stats(vae_file)
            self.assertIsNotNone(bn_stats)

            for packed in (False, True):
                t = Trainer.__new__(Trainer)
                t.cfg = Config(dataset=DatasetConfig(path="/unused"))
                t.cfg.train.model_family = "moss_image"
                t.cfg.train.flux2_vae = True
                t.cfg.train.pack_resolutions = packed
                t.cfg.train.pack_mode = "tokens" if packed else "samples"
                t.cfg.flow = FlowConfig(hf_scale=0.4, hf_exponent=1.0)
                t.accelerator = NS(device=torch.device("cpu"))
                t.dtype = torch.float32
                t.phase = t.self_flow_ema = t.rti_interface = None
                t.adversarial = t.perceptual = t.paired_texture = t.slider = None
                t.hf_patch = 1
                t.hf_unpack_2x2 = True
                t.hf_flux2_bn = bn_stats
                t._encode = lambda captions: None
                t._preserve_term = lambda: 0.0
                t.flow_rng = FlowRNG(42, 0, 1, "cpu")
                weight = torch.tensor(0.8, requires_grad=True)
                t.transformer = lambda hidden_states, **kw: (
                    [x * weight for x in hidden_states] if isinstance(hidden_states, list) else hidden_states * weight,
                )

                captured = []
                import trainer.training.train as train_mod

                orig_hf = train_mod.hf_loss

                def spy_hf(*args, **kwargs):
                    captured.append(kwargs)
                    return orig_hf(*args, **kwargs)

                train_mod.hf_loss = spy_hf
                try:
                    x = torch.randn(1, 128, 1, 4, 4)
                    batch = {
                        "latents": [x] if packed else x,
                        "captions": ["test"],
                        "paths": ["a"],
                    }
                    loss, hf = t._step(batch)
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.isfinite(hf))
                    self.assertEqual(len(captured), 1)
                    self.assertIs(captured[0].get("unpack_2x2"), True)
                    self.assertIs(captured[0].get("flux2_bn"), bn_stats)
                finally:
                    train_mod.hf_loss = orig_hf

            # Mage-Flow (hf_unpack_2x2=False) does NOT pass unpack_2x2 or flux2_bn.
            t_mage = Trainer.__new__(Trainer)
            t_mage.cfg = Config(dataset=DatasetConfig(path="/unused"))
            t_mage.hf_unpack_2x2 = False
            t_mage.hf_flux2_bn = None
            kw_mage = t_mage._hf_loss_kwargs(128)
            self.assertNotIn("unpack_2x2", kw_mage)
            self.assertNotIn("flux2_bn", kw_mage)

            # Verify local moss-image/vae BN loading when available in workspace.
            local_moss = Path("moss-image")
            if (local_moss / "vae").is_dir():
                local_bn = load_flux2_bn_stats(local_moss)
                self.assertIsNotNone(local_bn)
                self.assertEqual(local_bn[0].shape, (128,))
                self.assertEqual(local_bn[1].shape, (128,))
                self.assertTrue((local_bn[1] > 0).all())


class TestStagedTierCollapse(unittest.TestCase):
    @staticmethod
    def _write_multires_latents(root: Path, sizes: list[tuple[int, int]], tiers: list[int]) -> Path:
        data_dir = root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for i, (w, h) in enumerate(sizes):
            img_path = data_dir / f"img{i:02d}.png"
            img_path.with_suffix(".txt").write_text(f"subject_{i}, stage test", encoding="utf-8")
            for tier in tiers:
                bm = BucketManager(
                    no_upscale=True,
                    max_reso=(tier, tier),
                    min_size=min(tiers),
                    max_size=4096,
                    reso_steps=64,
                )
                bucket = bm.select_bucket(w, h)[0]
                cpath = cache_path(img_path, bucket)
                if not cpath.exists():
                    save_file(
                        {"latents": torch.full((128, 1, bucket[1] // 16, bucket[0] // 16), (i + 1) * 0.1)},
                        str(cpath),
                        metadata={"original_size": f"{w}x{h}"},
                    )
        return data_dir

    @staticmethod
    def _build_staged_trainer(root: Path, data_dir: Path, tier_collapse: str):
        t = _make_base_trainer(root, total_steps=4)
        t.cfg.train.model_family = "moss_image"
        t.cfg.train.pack_resolutions = True
        t.cfg.train.attention_backend = "torch_varlen"
        t.cfg.train.batch_size = {64: 2, 128: 2}
        t.cfg.train.max_steps = None
        t.cfg.train.save_every_steps = 1
        t.cfg.train.save_every_epochs = None
        t.cfg.train.skip_final_save = True
        t.cfg.dataset = DatasetConfig(
            path=str(data_dir),
            source="latents",
            resolutions=[64, 128],
            min_bucket_reso=64,
            bucket_reso_steps=64,
            tier_collapse=tier_collapse,
            cache_validation="off",
        )
        t.cfg.resolution_schedule = ResolutionSchedule(
            enabled=True,
            unit="stage_epochs",
            stages=[
                {"resolution": 64, "epochs": 1, "lr_mul": 1.0},
                {"resolution": 128, "epochs": 1, "lr_mul": 1.0},
            ],
        )
        t._build_data()
        return t

    def test_staged_trainer_honors_dedup_and_repeat_and_checks_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = self._write_multires_latents(
                root,
                [(64, 64), (64, 64), (128, 128), (128, 128)],
                [64, 128],
            )
            t_dedup = self._build_staged_trainer(root, data_dir, "dedup")
            t_repeat = self._build_staged_trainer(root, data_dir, "repeat")
            try:
                # Trainer._build_data must honor cfg.dataset.tier_collapse without forcing repeat.
                self.assertEqual(t_dedup.dataset.config.tier_collapse, "dedup")
                self.assertEqual(t_repeat.dataset.config.tier_collapse, "repeat")

                # Dedup keeps only growing sources in stage 1 (2/4); repeat keeps all 4.
                self.assertEqual(len(t_dedup.sampler.indices[64]), 4)
                self.assertEqual(len(t_dedup.sampler.indices[128]), 2)
                self.assertEqual([r["entries"] for r in t_dedup.sampler.plan], [4, 2])
                self.assertEqual(t_dedup.total_steps, 3)

                self.assertEqual(len(t_repeat.sampler.indices[64]), 4)
                self.assertEqual(len(t_repeat.sampler.indices[128]), 4)
                self.assertEqual([r["entries"] for r in t_repeat.sampler.plan], [4, 4])
                self.assertEqual(t_repeat.total_steps, 4)

                # Identity and resolution_schedule_state reflect tier_collapse cleanly.
                self.assertNotEqual(t_dedup.sampler.identity, t_repeat.sampler.identity)
                self.assertEqual(t_dedup._resolution_state()["tier_collapse"], "dedup")
                self.assertEqual(t_repeat._resolution_state()["tier_collapse"], "repeat")

                # Save a staged dedup checkpoint, then verify resume accepts dedup and rejects repeat.
                t_dedup.stage_index = 0
                t_dedup.stage_cursor = 1
                t_dedup.stage_epoch = 0
                t_dedup.global_step = 1
                t_dedup.successful_updates = 1
                t_dedup.save("step000001")
                state_dir = t_dedup.out_dir / "resume-test-step000001-state"

                saved = json.loads((state_dir / "state.json").read_text())
                self.assertEqual(saved["resolution_schedule_state"]["tier_collapse"], "dedup")
                self.assertEqual(
                    [r["entries"] for r in saved["resolution_schedule_state"]["plan"]],
                    [4, 2],
                )

                with self.assertRaisesRegex(ValueError, "tier_collapse"):
                    t_repeat._resume(str(state_dir))

                # Matching dedup config resumes cleanly.
                t_dedup_resume = self._build_staged_trainer(root, data_dir, "dedup")
                try:
                    t_dedup_resume._resume(str(state_dir))
                    self.assertEqual(t_dedup_resume.global_step, 1)
                    self.assertEqual(t_dedup_resume.stage_index, 0)
                    self.assertEqual(t_dedup_resume.stage_cursor, 1)
                finally:
                    t_dedup_resume.accelerator.free_memory()

                # Legacy checkpoint without 'tier_collapse' key still rejects via sampler.identity mismatch.
                legacy_state = json.loads((state_dir / "state.json").read_text())
                legacy_state["resolution_schedule_state"].pop("tier_collapse", None)
                (state_dir / "state.json").write_text(json.dumps(legacy_state))
                with self.assertRaisesRegex(ValueError, "plan/data/batch size/GPU count changed"):
                    t_repeat._resume(str(state_dir))
            finally:
                t_dedup.accelerator.free_memory()
                t_repeat.accelerator.free_memory()

    def test_staged_resume_rejects_tier_collapse_change_even_without_collapsed_sources(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = self._write_multires_latents(
                root,
                [(128, 128), (128, 128), (128, 128), (128, 128)],
                [64, 128],
            )
            t_dedup = self._build_staged_trainer(root, data_dir, "dedup")
            t_repeat = self._build_staged_trainer(root, data_dir, "repeat")
            try:
                # No sources collapsed, so entry lists match, yet changing tier_collapse is still caught.
                self.assertEqual(t_dedup.sampler.identity, t_repeat.sampler.identity)
                t_dedup.stage_index = 0
                t_dedup.stage_cursor = 1
                t_dedup.stage_epoch = 0
                t_dedup.global_step = 1
                t_dedup.successful_updates = 1
                t_dedup.save("step000001")
                state_dir = t_dedup.out_dir / "resume-test-step000001-state"

                with self.assertRaisesRegex(ValueError, "tier_collapse"):
                    t_repeat._resume(str(state_dir))

                # Legacy checkpoint lacking 'tier_collapse' stays resumable when entries match.
                legacy_state = json.loads((state_dir / "state.json").read_text())
                legacy_state["resolution_schedule_state"].pop("tier_collapse", None)
                (state_dir / "state.json").write_text(json.dumps(legacy_state))
                t_repeat._resume(str(state_dir))
                self.assertEqual(t_repeat.global_step, 1)
            finally:
                t_dedup.accelerator.free_memory()
                t_repeat.accelerator.free_memory()


if __name__ == "__main__":
    unittest.main()
