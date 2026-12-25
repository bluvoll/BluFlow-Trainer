"""Tests for low-RAM streaming FP16 loading, streaming SDNQ quantization, and T4 guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors.torch import save_file
import toml
import torch

from trainer.modeling.anima import AnimaParams, AnimaTransformer
from trainer.modeling.anima_loader import load_transformer as load_anima_transformer
from trainer.modeling.moss_image import MOSSImage, MOSSParams
from trainer.modeling.moss_loader import load_transformer as load_moss_transformer
from trainer.training.config import load_config
from trainer.training.params import AdapterConfig, apply_adapter
from trainer.training.quant import (
    QuantConfig,
    StreamingSDNQQuantizer,
    can_stream_quantize,
    quantize_module,
    quantized_layer_report,
)
from trainer.training import unlocked_fp32_linear as ufl


def _tiny_anima_params() -> AnimaParams:
    return AnimaParams(
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=128,
        concat_padding_mask=True,
        crossattn_emb_channels=128,
        adaln_lora_dim=64,
        num_blocks=4,
        num_heads=4,
        mlp_ratio=2.0,
        llm_adapter_source_dim=128,
        llm_adapter_target_dim=128,
        llm_adapter_model_dim=128,
        llm_adapter_num_layers=1,
        llm_adapter_num_heads=4,
        llm_adapter_vocab_size=64,
        llm_adapter_use_self_attn=True,
        llm_adapter_layer_norm=False,
        has_llm_adapter=True,
    )


def _save_tiny_anima_bf16(tmp_path: Path) -> tuple[Path, AnimaTransformer]:
    torch.manual_seed(123)
    ref = AnimaTransformer(_tiny_anima_params()).to(dtype=torch.bfloat16)
    ckpt = tmp_path / "anima-tiny.safetensors"
    sd = {f"net.{k}": v.detach().cpu().contiguous() for k, v in ref.state_dict().items()}
    save_file(sd, str(ckpt))
    return ckpt, ref


def test_anima_streaming_fp16_load_matches_reference_and_keeps_fp32_rope(tmp_path: Path):
    ckpt, ref = _save_tiny_anima_bf16(tmp_path)
    loaded = load_anima_transformer(ckpt, ckpt, dtype=torch.float16)

    for name, param in loaded.named_parameters():
        assert param.dtype == torch.float16, f"{name} expected float16, got {param.dtype}"
        expected = ref.state_dict()[name].to(dtype=torch.float16)
        assert torch.equal(param.detach(), expected), f"mismatch on {name}"

    assert loaded.pos_embedder.dim_spatial_range.dtype == torch.float32
    assert loaded.pos_embedder.dim_temporal_range.dtype == torch.float32
    assert loaded.llm_adapter.rotary_emb.inv_freq.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_anima_streaming_sdnq_quantization_matches_post_load_quantize_module(tmp_path: Path, dtype):
    ckpt, _ = _save_tiny_anima_bf16(tmp_path)
    qcfg = QuantConfig(preset="standard")
    dev = torch.device("cpu")

    # Baseline: load dense then quantize_module
    baseline = load_anima_transformer(ckpt, ckpt, dtype=dtype)
    baseline = quantize_module(baseline, qcfg, dev, dtype, False)

    # Streaming: quantize each layer on the fly during safetensors load
    streamed = load_anima_transformer(
        ckpt,
        ckpt,
        dtype=dtype,
        quant_factory=lambda mod: StreamingSDNQQuantizer(mod, qcfg, dev, dtype),
    )
    assert getattr(streamed, "_bluflow_stream_quantized", False) is True
    # Calling quantize_module again must be a safe idempotent no-op
    streamed_again = quantize_module(streamed, qcfg, dev, dtype, False)
    assert streamed_again is streamed

    b_rep = quantized_layer_report(baseline)
    s_rep = quantized_layer_report(streamed)
    assert s_rep == b_rep
    assert s_rep[0] > 0

    b_sd = baseline.state_dict()
    s_sd = streamed.state_dict()
    assert set(b_sd.keys()) == set(s_sd.keys())
    for k in b_sd:
        assert s_sd[k].dtype == b_sd[k].dtype, f"dtype mismatch on {k}"
        assert torch.equal(s_sd[k], b_sd[k]), f"value mismatch on {k}"

    # Verify LoRA (FP32 adapter) + FP16 frozen SDNQ forward & backward work cleanly
    if dtype == torch.float16:
        apply_adapter(streamed, AdapterConfig(kind="lora", rank=4, alpha=4.0, dtype="float32"))
        streamed.configure_execution(False, None, None, False, "sdpa")
        x = torch.randn((1, 16, 1, 8, 8), dtype=torch.float16)
        t = torch.tensor([0.5], dtype=torch.float32)
        ctx = torch.randn((1, 8, 128), dtype=torch.float16)
        mask = torch.ones((1, 8), dtype=torch.bool)
        out = streamed(x, t, (ctx, mask))[0]
        assert torch.isfinite(out).all()
        out.float().square().mean().backward()
        grads = [p.grad for p in streamed.parameters() if p.requires_grad and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)


def test_moss_streaming_sdnq_and_fused_qkv_split(tmp_path: Path):
    torch.manual_seed(77)
    params = MOSSParams(dim=128, ffn_dim=256, num_heads=4, num_layers=4, text_dim=128, latent_channels=128)
    ref = MOSSImage(params).to(dtype=torch.bfloat16)

    root = tmp_path / "moss_root"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(
        json.dumps(
            dict(
                dim=128,
                ffn_dim=256,
                num_heads=4,
                num_layers=4,
                text_dim=128,
                latent_channels=128,
            )
        ),
        encoding="utf-8",
    )

    # Save with ComfyUI fused QKV weights and omitted rope.bands to exercise all loader branches.
    sd = {k: v.detach().cpu().contiguous() for k, v in ref.state_dict().items() if k != "rope.bands"}
    for i in range(params.num_layers):
        p = f"layers.{i}.proj."
        sd[p + "qkv.weight"] = torch.cat([sd.pop(p + "q.weight"), sd.pop(p + "k.weight"), sd.pop(p + "v.weight")], dim=0)
    save_file(sd, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))

    qcfg = QuantConfig(preset="standard")
    dev = torch.device("cpu")
    baseline = quantize_module(load_moss_transformer(root, None, torch.float16), qcfg, dev, torch.float16, False)
    streamed = load_moss_transformer(
        root,
        None,
        torch.float16,
        quant_factory=lambda mod: StreamingSDNQQuantizer(mod, qcfg, dev, torch.float16),
    )

    assert quantized_layer_report(streamed) == quantized_layer_report(baseline)
    assert streamed.rope.bands.dtype == torch.float32
    for k, bv in baseline.state_dict().items():
        assert torch.equal(streamed.state_dict()[k], bv), f"MOSS mismatch on {k}"


def test_standard_preset_allows_fp16_for_t4_while_balanced_fast_require_bf16(tmp_path: Path):
    def _cfg(preset: str, dtype: str, family: str = "anima"):
        data = dict(
            dataset=dict(path="/images"),
            train=dict(model_family=family, dtype=dtype, attention_backend="sdpa"),
            adapter=dict(kind="lora", dtype="float32"),
            quant=dict(preset=preset),
        )
        p = tmp_path / f"{family}-{preset}-{dtype}.toml"
        p.write_text(toml.dumps(data), encoding="utf-8")
        return load_config(p)

    # Standard preset works in FP16 on both Anima and MOSS (for Turing/T4)
    cfg_anima = _cfg("standard", "float16", "anima")
    assert cfg_anima.quant.preset == "standard"
    assert cfg_anima.train.dtype == "float16"
    assert can_stream_quantize(cfg_anima.quant, False) is True

    cfg_moss = _cfg("standard", "float16", "moss_image")
    assert cfg_moss.quant.preset == "standard"

    # Standard still rejects float32; balanced/fast still require bfloat16
    with pytest.raises(ValueError):
        _cfg("standard", "float32", "anima")
    with pytest.raises(ValueError):
        _cfg("balanced", "float16", "anima")
    with pytest.raises(ValueError):
        _cfg("fast", "float16", "anima")


def test_unlocked_fp32_probe_skips_datacenter_tesla_t4(monkeypatch):
    from types import SimpleNamespace

    ufl._PROBE_CACHE.clear()
    monkeypatch.delenv("BLUFLOW_UNLOCKED_LINEAR", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(name="Tesla T4", major=7, minor=5, multi_processor_count=40),
    )

    def _should_not_run(*_args, **_kwargs):
        raise AssertionError("Triton probe should not execute on datacenter Tesla T4")

    monkeypatch.setattr(ufl, "_verify_triton_fp32_accum", _should_not_run)
    res = ufl.probe_fp32_accum_unlock(torch.device("cuda", 0), torch.float16, force_reprobe=True)
    assert res.enabled is False
    assert "non-GeForce" in res.reason
