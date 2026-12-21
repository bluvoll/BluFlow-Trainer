"""Real-weights GPU parity tests comparing native Anima against Forge Neo.

Run with an explicit Forge Neo checkout and free GPU:
    CUDA_VISIBLE_DEVICES=1 ANIMA_FORGE_ROOT=/path/to/sd-webui-forge-classic \\
        pytest tests/test_anima_parity.py -v -s
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import textwrap

import pytest
import torch
from safetensors import safe_open

from trainer.modeling.anima import (
    AnimaBlock,
    AnimaLLMAdapter,
    AnimaParams,
    AnimaTransformer,
    VideoRopePosition3DEmb,
    _apply_split_half_rope,
)
from trainer.modeling.anima_loader import (
    ASSETS,
    AnimaComponents,
    encode_prompts,
    load_anima_components,
    load_llm_adapter,
    load_text_encoder,
    load_tokenizers,
    load_transformer,
)
from trainer.modeling.wan_vae_loader import (
    WAN_LATENTS_MEAN,
    WAN_LATENTS_STD,
    decode_wan_vae,
    encode_wan_vae,
    load_wan_vae,
)

FORGE_ROOT = Path(os.environ["ANIMA_FORGE_ROOT"]) if os.environ.get("ANIMA_FORGE_ROOT") else None
FORGE_PYTHON = FORGE_ROOT / "venv" / "bin" / "python" if FORGE_ROOT else None
ANIMA_CKPT = FORGE_ROOT / "models" / "Stable-diffusion" / "anima-base-v1.0.safetensors" if FORGE_ROOT else None
QWEN3_CKPT = FORGE_ROOT / "models" / "text_encoder" / "qwen_3_06b_base.safetensors" if FORGE_ROOT else None
WAN_VAE_CKPT = FORGE_ROOT / "models" / "VAE" / "qwen_image_vae.safetensors" if FORGE_ROOT else None

TEST_PROMPTS = [
    'masterpiece, best quality, 1girl, yvonne (arknights), solo, smile\nThe words "KAWAII" float at her right',
    "1girl, cat ears, simple background",
    "",
]


def _have_real_weights() -> bool:
    return bool(
        torch.cuda.is_available()
        and FORGE_ROOT is not None
        and FORGE_PYTHON is not None
        and FORGE_PYTHON.is_file()
        and ANIMA_CKPT is not None
        and ANIMA_CKPT.is_file()
        and QWEN3_CKPT is not None
        and QWEN3_CKPT.is_file()
        and WAN_VAE_CKPT is not None
        and WAN_VAE_CKPT.is_file()
    )


requires_forge_gpu = pytest.mark.skipif(
    not _have_real_weights(),
    reason="Requires CUDA GPU and Forge Neo Anima/Qwen3/WanVAE checkpoints",
)


# ============================================================================
# Forge Neo Reference Runner (runs literal unmodified Forge Neo in subprocess)
# ============================================================================


_FORGE_REF_SCRIPT = textwrap.dedent(
    r"""
    import gc
    import os
    import sys
    from pathlib import Path

    forge_root = os.environ["FORGE_PARITY_ROOT"]
    out_path = Path(os.environ["FORGE_PARITY_OUT"])
    anima_ckpt = os.environ["FORGE_PARITY_ANIMA"]
    qwen_ckpt = os.environ["FORGE_PARITY_QWEN"]
    vae_ckpt = os.environ["FORGE_PARITY_VAE"]

    # Forge's backend.args parses sys.argv on import.
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, forge_root)
    sys.path.insert(0, str(Path(forge_root) / "modules_forge" / "packages"))

    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from backend import operations
    from backend.nn.anima import Anima, LLMAdapter, VideoRopePosition3DEmb
    from backend.nn.llm.llama import Qwen3_06B
    from backend.nn.wan_vae import WanVAE
    from backend.quant_ops import ck
    from backend.text_processing.anima_engine import Qwen06Engine
    from huggingface_guess.latent import Wan21

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prompts = [
        'masterpiece, best quality, 1girl, yvonne (arknights), solo, smile\nThe words "KAWAII" float at her right',
        "1girl, cat ears, simple background",
        "",
    ]

    refs = {}

    # ------------------------------------------------------------------
    # 1. 3D VideoRoPE reference (Forge VideoRopePosition3DEmb + ck.rms_rope_split_half)
    # ------------------------------------------------------------------
    rope = VideoRopePosition3DEmb(128, 4.0, 4.0, 1.0).to(device)
    torch.manual_seed(1234)
    q_rope_in = torch.randn(2, 16 * 24, 16, 128, device=device, dtype=torch.float32)
    k_rope_in = torch.randn(2, 16 * 24, 16, 128, device=device, dtype=torch.float32)
    q_scale = torch.randn(128, device=device, dtype=torch.float32)
    k_scale = torch.randn(128, device=device, dtype=torch.float32)
    dummy_grid = torch.empty(2, 1, 16, 24, 2048, device=device, dtype=torch.float32)
    freqs_img = rope(dummy_grid, device=device)
    q_rope_out, k_rope_out = ck.rms_rope_split_half(
        q_rope_in, k_rope_in, freqs_img.unsqueeze(1).unsqueeze(0), q_scale, k_scale, 1e-6
    )
    refs["rope_img"] = {
        "q_in": q_rope_in.cpu(),
        "k_in": k_rope_in.cpu(),
        "q_scale": q_scale.cpu(),
        "k_scale": k_scale.cpu(),
        "q_out": q_rope_out.cpu(),
        "k_out": k_rope_out.cpu(),
    }

    # Video T=3, H=8, W=12
    q_vid_in = torch.randn(1, 3 * 8 * 12, 16, 128, device=device, dtype=torch.float32)
    k_vid_in = torch.randn(1, 3 * 8 * 12, 16, 128, device=device, dtype=torch.float32)
    dummy_vid = torch.empty(1, 3, 8, 12, 2048, device=device, dtype=torch.float32)
    freqs_vid = rope(dummy_vid, device=device)
    q_vid_out, k_vid_out = ck.rms_rope_split_half(
        q_vid_in, k_vid_in, freqs_vid.unsqueeze(1).unsqueeze(0), q_scale, k_scale, 1e-6
    )
    refs["rope_vid"] = {
        "q_in": q_vid_in.cpu(),
        "k_in": k_vid_in.cpu(),
        "q_scale": q_scale.cpu(),
        "k_scale": k_scale.cpu(),
        "q_out": q_vid_out.cpu(),
        "k_out": k_vid_out.cpu(),
    }

    # ------------------------------------------------------------------
    # 2. Wan2.1 VAE reference (FP32 exact encode & decode)
    # ------------------------------------------------------------------
    vae_sd = load_file(vae_ckpt)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        forge_vae = WanVAE(
            base_dim=96,
            z_dim=16,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temporal_downsample=[False, True, True],
            dropout=0.0,
        )
    forge_vae.load_state_dict(vae_sd, strict=True)
    forge_vae.to(device=device, dtype=torch.float32).eval()
    wan21_fmt = Wan21()

    torch.manual_seed(42)
    img_sq = torch.rand(1, 3, 1, 256, 256, device=device, dtype=torch.float32) * 2.0 - 1.0
    img_rect = torch.rand(1, 3, 1, 256, 384, device=device, dtype=torch.float32) * 2.0 - 1.0
    with torch.no_grad():
        z_sq_raw = forge_vae.encode(img_sq)
        z_sq_norm = wan21_fmt.process_in(z_sq_raw)
        dec_sq = torch.clamp(forge_vae.decode(wan21_fmt.process_out(z_sq_norm)), -1.0, 1.0)

        z_rect_raw = forge_vae.encode(img_rect)
        z_rect_norm = wan21_fmt.process_in(z_rect_raw)
        dec_rect = torch.clamp(forge_vae.decode(wan21_fmt.process_out(z_rect_norm)), -1.0, 1.0)

    refs["vae"] = {
        "img_sq": img_sq.cpu(),
        "z_sq_norm": z_sq_norm.cpu(),
        "dec_sq": dec_sq.cpu(),
        "img_rect": img_rect.cpu(),
        "z_rect_norm": z_rect_norm.cpu(),
        "dec_rect": dec_rect.cpu(),
    }
    del forge_vae, vae_sd
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Qwen3-0.6B + LLMAdapter reference (FP32 & BF16 via Forge Qwen06Engine)
    # ------------------------------------------------------------------
    anima_raw = load_file(anima_ckpt)
    anima_sd = {k[4:] if k.startswith("net.") else k: v for k, v in anima_raw.items()}
    llm_sd = {k[len("llm_adapter."):]: v for k, v in anima_sd.items() if k.startswith("llm_adapter.")}
    dit_sd = {k: v for k, v in anima_sd.items() if not k.startswith("llm_adapter.")}
    del anima_raw

    qwen_raw = load_file(qwen_ckpt)
    full_qwen_sd = dict(qwen_raw)
    for k, v in llm_sd.items():
        full_qwen_sd[f"llm_adapter.{k}"] = v
    del qwen_raw

    tok_q = AutoTokenizer.from_pretrained(
        str(Path(forge_root) / "backend/huggingface/circlestone-labs/Anima/tokenizer"),
        local_files_only=True,
    )
    tok_t5 = AutoTokenizer.from_pretrained(
        str(Path(forge_root) / "backend/huggingface/circlestone-labs/Anima/tokenizer_2"),
        local_files_only=True,
    )

    def run_forge_text(dtype):
        with operations.using_forge_operations(device=torch.device("cpu"), dtype=dtype, manual_cast_enabled=False):
            qwen_model = Qwen3_06B({"hidden_size": 1024})
        qwen_model.load_state_dict(full_qwen_sd, strict=True)
        qwen_model.llm_adapter.embed.to(dtype=dtype)
        qwen_model.model.embed_tokens.to(dtype=dtype)
        qwen_model.to(device=device).eval()
        engine = Qwen06Engine(qwen_model, tok_q, tok_t5)
        qwen_hiddens = []
        adapter_raws = []
        adapter_padded = []
        t5_lengths = []
        with torch.no_grad():
            for line in prompts:
                q_chunk = engine.qwen_tokenizer.tokenize_with_weights(line, disable_weights=True)
                t_chunk = engine.t5_tokenizer.tokenize_with_weights(line, disable_weights=True)
                q_ids = torch.tensor([[x[0] for x in q_chunk[0]]], device=device, dtype=torch.long)
                t_ids = torch.tensor([[x[0] for x in t_chunk[0]]], device=device, dtype=torch.long)
                h, _ = qwen_model(q_ids, attention_mask=None, dtype=dtype)
                out = qwen_model.preprocess_text_embeds(h.to(dtype), t_ids)
                t5_lengths.append(int(out.shape[1]))
                out_pad = F.pad(out, (0, 0, 0, max(512 - out.shape[1], 0)))
                qwen_hiddens.append(h.cpu())
                adapter_raws.append(out.cpu())
                adapter_padded.append(out_pad.cpu())
        del qwen_model
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "qwen_hiddens": qwen_hiddens,
            "adapter_raws": adapter_raws,
            "adapter_padded": adapter_padded,
            "t5_lengths": t5_lengths,
        }

    refs["text_fp32"] = run_forge_text(torch.float32)
    refs["text_bf16"] = run_forge_text(torch.bfloat16)

    del full_qwen_sd, llm_sd
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Full 28-block Anima DiT reference (FP32 & BF16 matching Forge loader)
    # ------------------------------------------------------------------
    def build_forge_dit(dtype):
        with operations.using_forge_operations(device=torch.device("cpu"), dtype=dtype, manual_cast_enabled=False):
            m = Anima(
                in_channels=16,
                out_channels=16,
                patch_spatial=2,
                patch_temporal=1,
                model_channels=2048,
                concat_padding_mask=True,
                crossattn_emb_channels=1024,
                adaln_lora_dim=256,
                num_blocks=28,
                num_heads=16,
                rope_h_extrapolation_ratio=4.0,
                rope_w_extrapolation_ratio=4.0,
                rope_t_extrapolation_ratio=1.0,
                mlp_ratio=4.0,
            )
        m.load_state_dict(dit_sd, strict=True)
        return m.to(device=device).eval()

    torch.manual_seed(777)
    x_fp32 = torch.randn(1, 16, 1, 32, 48, dtype=torch.float32)
    t_fp32 = torch.tensor([0.5], dtype=torch.float32)
    ctx_fp32 = refs["text_fp32"]["adapter_padded"][0]

    forge_dit = build_forge_dit(torch.float32)
    with torch.no_grad():
        y_fp32 = forge_dit(
            x_fp32.to(device),
            t_fp32.to(device),
            ctx_fp32.to(device, dtype=torch.float32),
        ).cpu()
    del forge_dit
    gc.collect()
    torch.cuda.empty_cache()

    refs["dit_fp32"] = {
        "x": x_fp32,
        "t": t_fp32,
        "ctx": ctx_fp32,
        "y": y_fp32,
    }

    # BF16 tests: (a) realistic 832x1216 -> (1, 16, 1, 104, 152), (b) B=2 varying t, (c) odd spatial (33x49)
    forge_dit = build_forge_dit(torch.bfloat16)
    del dit_sd
    torch.manual_seed(888)
    x_hi = torch.randn(1, 16, 1, 104, 152, dtype=torch.bfloat16)
    t_hi = torch.tensor([0.75], dtype=torch.bfloat16)
    ctx_hi = refs["text_bf16"]["adapter_padded"][0].to(torch.bfloat16)

    x_b2 = torch.randn(2, 16, 1, 32, 48, dtype=torch.bfloat16)
    t_b2 = torch.tensor([0.25, 0.85], dtype=torch.bfloat16)
    ctx_b2 = torch.cat(
        [refs["text_bf16"]["adapter_padded"][0], refs["text_bf16"]["adapter_padded"][1]],
        dim=0,
    ).to(torch.bfloat16)

    x_odd = torch.randn(1, 16, 1, 33, 49, dtype=torch.bfloat16)
    t_odd = torch.tensor([0.4], dtype=torch.bfloat16)

    b0_capture = []
    h_hook = forge_dit.blocks[0].register_forward_hook(
        lambda mod, inp, out: b0_capture.append(out.detach().cpu())
    )
    with torch.no_grad():
        y_hi = forge_dit(x_hi.to(device), t_hi.to(device), ctx_hi.to(device)).cpu()
        h_hook.remove()
        y_b2 = forge_dit(x_b2.to(device), t_b2.to(device), ctx_b2.to(device)).cpu()
        y_odd = forge_dit(x_odd.to(device), t_odd.to(device), ctx_hi.to(device)).cpu()

    refs["dit_bf16"] = {
        "x_hi": x_hi,
        "t_hi": t_hi,
        "ctx_hi": ctx_hi,
        "y_hi": y_hi,
        "b0_hi": b0_capture[0],
        "x_b2": x_b2,
        "t_b2": t_b2,
        "ctx_b2": ctx_b2,
        "y_b2": y_b2,
        "x_odd": x_odd,
        "t_odd": t_odd,
        "y_odd": y_odd,
    }

    torch.save(refs, out_path)
    print(f"Saved Forge Neo parity references to {out_path}")
    """
)


@pytest.fixture(scope="session")
def forge_refs(tmp_path_factory):
    if not _have_real_weights():
        pytest.skip("Requires CUDA GPU and Forge Neo checkpoints")
    tmp_dir = tmp_path_factory.mktemp("anima_forge_refs")
    script_path = tmp_dir / "gen_forge_refs.py"
    out_path = tmp_dir / "forge_refs.pt"
    script_path.write_text(_FORGE_REF_SCRIPT, encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["FORGE_PARITY_ROOT"] = str(FORGE_ROOT)
    env["FORGE_PARITY_OUT"] = str(out_path)
    env["FORGE_PARITY_ANIMA"] = str(ANIMA_CKPT)
    env["FORGE_PARITY_QWEN"] = str(QWEN3_CKPT)
    env["FORGE_PARITY_VAE"] = str(WAN_VAE_CKPT)
    proc = subprocess.run(
        [str(FORGE_PYTHON), str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Forge reference generator failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return torch.load(out_path, map_location="cpu", weights_only=False)


# ============================================================================
# 1. Offline Assets, Native Module Naming & Adapter Compatibility
# ============================================================================


def test_offline_assets_and_tokenizers():
    for sub in ("tokenizer", "tokenizer_2", "text_encoder", "vae"):
        assert (ASSETS / sub).is_dir(), f"Missing offline asset dir: {ASSETS / sub}"
    vae_cfg = json.loads((ASSETS / "vae" / "config.json").read_text(encoding="utf-8"))
    assert vae_cfg["z_dim"] == 16
    assert tuple(vae_cfg["latents_mean"]) == WAN_LATENTS_MEAN
    assert tuple(vae_cfg["latents_std"]) == WAN_LATENTS_STD

    tok_q, tok_t5 = load_tokenizers()
    assert tok_q("1girl, solo", add_special_tokens=False)["input_ids"]
    assert tok_t5("1girl, solo", add_special_tokens=True)["input_ids"][-1] == tok_t5.eos_token_id


def test_native_state_dict_keys_match_checkpoint_exactly():
    with torch.device("meta"):
        model = AnimaTransformer(AnimaParams())
    assert model.model_family == "anima"
    assert len(model.blocks) == 28
    assert isinstance(model.llm_adapter, AnimaLLMAdapter)

    model_keys = set(model.state_dict().keys())
    assert len(model_keys) == 685

    # Check required native module names for Forge Neo / ComfyUI LoRA compatibility.
    for required in (
        "blocks.0.self_attn.q_proj.weight",
        "blocks.0.self_attn.k_proj.weight",
        "blocks.0.self_attn.v_proj.weight",
        "blocks.0.self_attn.output_proj.weight",
        "blocks.0.self_attn.q_norm.weight",
        "blocks.0.self_attn.k_norm.weight",
        "blocks.0.cross_attn.q_proj.weight",
        "blocks.0.cross_attn.k_proj.weight",
        "blocks.0.cross_attn.v_proj.weight",
        "blocks.0.cross_attn.output_proj.weight",
        "blocks.0.mlp.layer1.weight",
        "blocks.0.mlp.layer2.weight",
        "blocks.0.adaln_modulation_self_attn.1.weight",
        "blocks.0.adaln_modulation_self_attn.2.weight",
        "blocks.0.adaln_modulation_cross_attn.1.weight",
        "blocks.0.adaln_modulation_cross_attn.2.weight",
        "blocks.0.adaln_modulation_mlp.1.weight",
        "blocks.0.adaln_modulation_mlp.2.weight",
        "x_embedder.proj.1.weight",
        "t_embedder.1.linear_1.weight",
        "t_embedder.1.linear_2.weight",
        "t_embedding_norm.weight",
        "final_layer.linear.weight",
        "final_layer.adaln_modulation.1.weight",
        "final_layer.adaln_modulation.2.weight",
        "llm_adapter.embed.weight",
        "llm_adapter.out_proj.weight",
        "llm_adapter.out_proj.bias",
        "llm_adapter.norm.weight",
    ):
        assert required in model_keys, f"Missing native key: {required}"

    if ANIMA_CKPT is not None and ANIMA_CKPT.is_file():
        with safe_open(str(ANIMA_CKPT), framework="pt") as f:
            ckpt_keys = {k[4:] if k.startswith("net.") else k for k in f.keys()}
        assert model_keys == ckpt_keys


# ============================================================================
# 2. 3D VideoRoPE Bit-for-Bit Parity vs Forge Neo
# ============================================================================


@requires_forge_gpu
def test_video_rope_3d_parity_vs_forge(forge_refs):
    device = torch.device("cuda:0")
    pos = VideoRopePosition3DEmb(128, 4.0, 4.0, 1.0).to(device)
    # Verify BF16 cast does NOT corrupt dim_spatial_range / dim_temporal_range.
    pos = pos.to(dtype=torch.bfloat16)
    assert pos.dim_spatial_range.dtype == torch.float32
    assert pos.dim_temporal_range.dtype == torch.float32

    for name, (t_len, h_len, w_len) in (("rope_img", (1, 16, 24)), ("rope_vid", (3, 8, 12))):
        ref = forge_refs[name]
        cos, sin = pos.get_cos_sin(t_len, h_len, w_len, device)
        assert cos.shape == (t_len * h_len * w_len, 64)
        assert sin.shape == (t_len * h_len * w_len, 64)

        q_in = ref["q_in"].to(device)
        k_in = ref["k_in"].to(device)
        q_scale = ref["q_scale"].to(device)
        k_scale = ref["k_scale"].to(device)

        q_norm = torch.nn.functional.rms_norm(q_in, (128,), weight=q_scale, eps=1e-6)
        k_norm = torch.nn.functional.rms_norm(k_in, (128,), weight=k_scale, eps=1e-6)
        q_out = _apply_split_half_rope(q_norm, cos, sin)
        k_out = _apply_split_half_rope(k_norm, cos, sin)

        q_diff = (q_out.cpu() - ref["q_out"]).abs().max().item()
        k_diff = (k_out.cpu() - ref["k_out"]).abs().max().item()
        print(f"[PARITY] VideoRoPE {name} FP32 max_abs_diff: q={q_diff:.3e}, k={k_diff:.3e}")
        assert q_diff < 1e-5
        assert k_diff < 1e-5


# ============================================================================
# 3. Wan2.1 VAE Real-Weights Parity vs Forge Neo
# ============================================================================


@requires_forge_gpu
def test_wan_vae_parity_vs_forge(forge_refs):
    device = torch.device("cuda:0")
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        vae = load_wan_vae(WAN_VAE_CKPT, dtype=torch.float32).to(device)
        ref = forge_refs["vae"]

        for suffix in ("sq", "rect"):
            img = ref[f"img_{suffix}"].to(device)
            z_norm = encode_wan_vae(vae, img)
            assert z_norm.dtype == torch.float32
            assert z_norm.shape[1] == 16 and z_norm.shape[2] == 1

            # Also check 4D input matches 5D input identically.
            z_norm_4d = encode_wan_vae(vae, img.squeeze(2))
            assert torch.equal(z_norm, z_norm_4d)

            dec = decode_wan_vae(vae, z_norm)

            enc_diff = (z_norm.cpu() - ref[f"z_{suffix}_norm"]).abs().max().item()
            dec_diff = (dec.cpu() - ref[f"dec_{suffix}"]).abs().max().item()
            print(f"[PARITY] Wan2.1 VAE ({suffix}) FP32 max_abs_diff: encode={enc_diff:.3e}, decode={dec_diff:.3e}")
            assert enc_diff < 1e-4
            assert dec_diff < 1e-4

        del vae
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ============================================================================
# 4. Qwen3-0.6B + AnimaLLMAdapter + encode_prompts Real-Weights Parity
# ============================================================================


@requires_forge_gpu
def test_qwen3_and_llm_adapter_parity_vs_forge(forge_refs):
    device = torch.device("cuda:0")
    tok_q, tok_t5 = load_tokenizers()

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        # --- FP32 parity ---
        te_fp32 = load_text_encoder(QWEN3_CKPT, dtype=torch.float32).to(device)
        adapter_fp32 = load_llm_adapter(ANIMA_CKPT, dtype=torch.float32).to(device).eval()
        comp_fp32 = AnimaComponents(
            transformer=None,
            text_encoder=te_fp32,
            vae=None,
            tokenizer=tok_q,
            tokenizer_2=tok_t5,
            llm_adapter=adapter_fp32,
        )

        qwen_h, qwen_m, t5_ids, t5_m = encode_prompts(
            comp_fp32, TEST_PROMPTS, device, max_length=512, run_llm_adapter=False
        )
        ctx_fp32, lengths_fp32 = encode_prompts(
            comp_fp32, TEST_PROMPTS, device, max_length=512, run_llm_adapter=True, pad_to_512=True
        )
        assert lengths_fp32.tolist() == forge_refs["text_fp32"]["t5_lengths"]
        assert ctx_fp32.shape == (len(TEST_PROMPTS), 512, 1024)

        for i in range(len(TEST_PROMPTS)):
            ref_h = forge_refs["text_fp32"]["qwen_hiddens"][i]
            nq = ref_h.shape[1]
            single_h, _, _, _ = encode_prompts(
                comp_fp32, [TEST_PROMPTS[i]], device, max_length=512, run_llm_adapter=False
            )
            single_h_diff = (single_h.cpu() - ref_h).abs().max().item()
            single_h_rel = single_h_diff / max(ref_h.abs().max().item(), 1.0)
            h_diff = (qwen_h[i : i + 1, :nq].cpu() - ref_h).abs().max().item()
            h_rel = h_diff / max(ref_h.abs().max().item(), 1.0)
            ref_ctx = forge_refs["text_fp32"]["adapter_padded"][i]
            ctx_diff = (ctx_fp32[i : i + 1].cpu() - ref_ctx).abs().max().item()
            print(
                f"[PARITY] Text FP32 prompt[{i}] (len_q={nq}, len_t5={lengths_fp32[i].item()}): "
                f"qwen_single={single_h_diff:.3e} (rel={single_h_rel:.3e}), "
                f"qwen_batched={h_diff:.3e} (rel={h_rel:.3e}), adapter_512={ctx_diff:.3e}"
            )
            # Raw Qwen3-0.6B hidden states reach ~76.0 magnitude; relative error is ~1e-6.
            assert single_h_rel < 1e-5
            assert h_rel < 1e-5
            assert ctx_diff < 1e-4

        del te_fp32, adapter_fp32, comp_fp32
        torch.cuda.empty_cache()

        # --- BF16 parity (direct LLMAdapter + batched live GPU encode_prompts) ---
        te_bf16 = load_text_encoder(QWEN3_CKPT, dtype=torch.bfloat16).to(device)
        adapter_bf16 = load_llm_adapter(ANIMA_CKPT, dtype=torch.bfloat16).to(device).eval()
        comp_bf16 = AnimaComponents(
            transformer=None,
            text_encoder=te_bf16,
            vae=None,
            tokenizer=tok_q,
            tokenizer_2=tok_t5,
            llm_adapter=adapter_bf16,
        )

        # Direct AnimaLLMAdapter BF16 parity on identical Qwen3 inputs -> < 2e-3 (exact 0.0!)
        for i in range(len(TEST_PROMPTS)):
            ref_h = forge_refs["text_bf16"]["qwen_hiddens"][i].to(device, dtype=torch.bfloat16)
            t5_seq = tok_t5(TEST_PROMPTS[i], add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
            t5_t = torch.tensor([t5_seq], device=device, dtype=torch.long)
            with torch.no_grad():
                direct_out = adapter_bf16(ref_h, t5_t).cpu()
            ref_raw = forge_refs["text_bf16"]["adapter_raws"][i]
            direct_diff = (direct_out.float() - ref_raw.float()).abs().max().item()
            print(f"[PARITY] LLMAdapter BF16 direct prompt[{i}]: max_abs_diff={direct_diff:.3e}")
            assert direct_diff < 2e-3

        # Batched live GPU encode_prompts BF16 vs Forge Qwen06Engine
        ctx_bf16, lengths_bf16 = encode_prompts(
            comp_bf16, TEST_PROMPTS, device, max_length=512, run_llm_adapter=True, pad_to_512=True
        )
        assert lengths_bf16.tolist() == forge_refs["text_bf16"]["t5_lengths"]

        for i in range(len(TEST_PROMPTS)):
            ref_ctx = forge_refs["text_bf16"]["adapter_padded"][i].float()
            got_ctx = ctx_bf16[i : i + 1].float().cpu()
            diff = (got_ctx - ref_ctx).abs()
            mean_diff = diff.mean().item()
            cos = torch.nn.functional.cosine_similarity(
                got_ctx.flatten(), ref_ctx.flatten(), dim=0
            ).item()
            print(
                f"[PARITY] Full encode_prompts BF16 prompt[{i}] (len_t5={lengths_bf16[i].item()}): "
                f"mean={mean_diff:.3e}, max={diff.max().item():.3e}, cos_sim={cos:.6f}"
            )
            assert mean_diff < 2e-3
            assert cos > 0.9995

        del te_bf16, adapter_bf16, comp_bf16
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ============================================================================
# 5. Full 28-Block AnimaTransformer Real-Weights Parity vs Forge Neo
# ============================================================================


@requires_forge_gpu
def test_anima_transformer_fp32_parity_vs_forge(forge_refs):
    device = torch.device("cuda:0")
    model = load_transformer(ANIMA_CKPT, dtype=torch.float32).to(device).eval()
    ref = forge_refs["dit_fp32"]

    with torch.no_grad():
        # Dense 512-padded context
        pred = model(
            ref["x"].to(device),
            ref["t"].to(device),
            ref["ctx"].to(device, dtype=torch.float32),
            return_dict=False,
        )[0].cpu()

        # Also test analytical zero-pad folding from unpadded L_real context!
        raw_ctx = forge_refs["text_fp32"]["adapter_raws"][0].to(device, dtype=torch.float32)
        real_len = torch.tensor([raw_ctx.shape[1]], device=device, dtype=torch.int32)
        pred_folded = model(
            ref["x"].to(device),
            ref["t"].to(device),
            (raw_ctx, real_len),
            return_dict=False,
        )[0].cpu()

    dense_diff = (pred - ref["y"]).abs().max().item()
    folded_diff = (pred_folded - ref["y"]).abs().max().item()
    fold_vs_dense = (pred_folded - pred).abs().max().item()
    print(
        f"[PARITY] Anima DiT 28-block FP32 max_abs_diff: "
        f"dense={dense_diff:.3e}, zero_pad_folded={folded_diff:.3e}, folded_vs_dense={fold_vs_dense:.3e}"
    )
    assert dense_diff < 1e-4
    assert folded_diff < 1e-4

    del model
    torch.cuda.empty_cache()


@requires_forge_gpu
def test_anima_transformer_bf16_parity_and_packed_vs_forge(forge_refs):
    device = torch.device("cuda:0")
    model = load_transformer(ANIMA_CKPT, dtype=torch.bfloat16).to(device).eval()
    ref = forge_refs["dit_bf16"]

    b0_out_capture = []
    orig_block_fn = model.block_forward

    def _capture_b0(block, *args):
        out = orig_block_fn(block, *args)
        if block is model.blocks[0] and not b0_out_capture:
            b0_out_capture.append(out.detach().cpu())
        return out

    model.block_forward = _capture_b0
    with torch.no_grad():
        # (a) Realistic 832x1216 (104x152 latent -> 3952 tokens)
        pred_hi = model(
            ref["x_hi"].to(device),
            ref["t_hi"].to(device),
            ref["ctx_hi"].to(device),
            return_dict=False,
        )[0].cpu()
        model.block_forward = orig_block_fn

        b0_got = b0_out_capture[0].float()
        b0_ref = ref["b0_hi"].reshape_as(b0_out_capture[0]).float()
        b0_d = (b0_got - b0_ref).abs()
        b0_rel = (b0_d.norm() / b0_ref.norm()).item()
        b0_cos = torch.nn.functional.cosine_similarity(b0_got.flatten(), b0_ref.flatten(), dim=0).item()
        print(
            f"[PARITY] Anima DiT Block 0 BF16 (832x1216, max_val={b0_ref.abs().max().item():.1f}) vs Forge: "
            f"max={b0_d.max().item():.3e}, mean={b0_d.mean().item():.3e}, rel_l2={b0_rel:.3e}, cos={b0_cos:.6f}"
        )
        assert b0_d.mean().item() < 2e-3
        assert b0_rel < 5e-3
        assert b0_cos > 0.99995

        # (b) B=2 batched with varying timesteps & varying real prompt lengths via zero-pad folding!
        pred_b2_dense = model(
            ref["x_b2"].to(device),
            ref["t_b2"].to(device),
            ref["ctx_b2"].to(device),
            return_dict=False,
        )[0].cpu()

        raw0 = forge_refs["text_bf16"]["adapter_raws"][0].to(device, dtype=torch.bfloat16)
        raw1 = forge_refs["text_bf16"]["adapter_raws"][1].to(device, dtype=torch.bfloat16)
        max_l = max(raw0.shape[1], raw1.shape[1])
        ctx_unpad = torch.zeros(2, max_l, 1024, device=device, dtype=torch.bfloat16)
        ctx_unpad[0, : raw0.shape[1]] = raw0[0]
        ctx_unpad[1, : raw1.shape[1]] = raw1[0]
        lengths = torch.tensor([raw0.shape[1], raw1.shape[1]], device=device, dtype=torch.int32)

        pred_b2_folded = model(
            ref["x_b2"].to(device),
            ref["t_b2"].to(device),
            (ctx_unpad, lengths),
            return_dict=False,
        )[0].cpu()

        # (c) Odd spatial latent (33x49 -> circular pad_to_patch_size)
        pred_odd = model(
            ref["x_odd"].to(device),
            ref["t_odd"].to(device),
            ref["ctx_hi"].to(device),
            return_dict=False,
        )[0].cpu()

        def _metrics(got, expected):
            g, e = got.float(), expected.float()
            d = (g - e).abs()
            rel = (d.norm() / e.norm()).item()
            cos = torch.nn.functional.cosine_similarity(g.flatten(), e.flatten(), dim=0).item()
            return d.max().item(), d.mean().item(), rel, cos

        # Note: Across 28 BF16 blocks where residual magnitude reaches ~38,912, Forge's own
        # ck-CUDA vs ck-eager differs by max=3.125e-2, mean=5.54e-3, rel_l2=5.03e-3.
        for label, got, expected in (
            ("832x1216", pred_hi, ref["y_hi"]),
            ("b2_dense", pred_b2_dense, ref["y_b2"]),
            ("b2_folded", pred_b2_folded, ref["y_b2"]),
            ("odd_33x49", pred_odd, ref["y_odd"]),
        ):
            mx, mn, rel, cos = _metrics(got, expected)
            print(
                f"[PARITY] Anima DiT 28-block BF16 vs Forge ({label}): "
                f"max={mx:.3e}, mean={mn:.3e}, rel_l2={rel:.3e}, cos_sim={cos:.6f}"
            )
            assert rel < 1.5e-2
            assert cos > 0.9998

        # (d) Packed variable-length batch combining x_b2[0] (32x48) + x_odd (33x49)
        for backend in ("sdpa", "torch_varlen"):
            model.configure_execution(gradient_checkpointing=False, attention_backend=backend)
            packed_ctx = torch.zeros(2, max_l, 1024, device=device, dtype=torch.bfloat16)
            packed_ctx[0, : raw0.shape[1]] = raw0[0]
            packed_ctx[1, : raw0.shape[1]] = raw0[0]
            packed_lens = torch.tensor([raw0.shape[1], raw0.shape[1]], device=device, dtype=torch.int32)
            packed_out = model(
                [ref["x_b2"][0:1].to(device), ref["x_odd"].to(device)],
                torch.tensor([ref["t_b2"][0].item(), ref["t_odd"][0].item()], device=device, dtype=torch.bfloat16),
                (packed_ctx, packed_lens),
                return_dict=False,
            )[0]
            mx0, mn0, rel0, cos0 = _metrics(packed_out[0].cpu(), ref["y_b2"][0:1])
            mx1, mn1, rel1, cos1 = _metrics(packed_out[1].cpu(), ref["y_odd"])
            print(
                f"[PARITY] Packed BF16 ({backend}): "
                f"item0(rel_l2={rel0:.3e}, cos={cos0:.6f}) | item1_odd(rel_l2={rel1:.3e}, cos={cos1:.6f})"
            )
            assert rel0 < 1.5e-2 and cos0 > 0.9998
            assert rel1 < 1.5e-2 and cos1 > 0.9998

    del model
    torch.cuda.empty_cache()


# ============================================================================
# 6. Training Modes: Autograd, Trainable LLMAdapter, Checkpointing, Offload,
#    Regional Compile, Bias Fallback, PEFT LoRA
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_training_features_and_zero_pad_folding_autograd():
    device = torch.device("cuda:0")
    params = AnimaParams(
        model_channels=256,
        num_blocks=2,
        num_heads=4,
        adaln_lora_dim=64,
        crossattn_emb_channels=128,
        llm_adapter_source_dim=128,
        llm_adapter_target_dim=128,
        llm_adapter_model_dim=128,
        llm_adapter_num_layers=2,
        llm_adapter_num_heads=4,
        llm_adapter_vocab_size=256,
        context_pad_length=64,
    )
    torch.manual_seed(0)
    model = AnimaTransformer(params).to(device=device, dtype=torch.float32)

    # 1. Verify zero-pad folding forward AND backward gradients match dense 64-padded exactly.
    x = torch.randn(2, 16, 1, 8, 8, device=device, dtype=torch.float32, requires_grad=True)
    t = torch.tensor([0.3, 0.7], device=device, dtype=torch.float32)
    c_real_0 = torch.randn(7, 128, device=device, dtype=torch.float32)
    c_real_1 = torch.randn(15, 128, device=device, dtype=torch.float32)

    c_dense = torch.zeros(2, 64, 128, device=device, dtype=torch.float32)
    c_dense[0, :7] = c_real_0
    c_dense[1, :15] = c_real_1
    c_dense = c_dense.detach().requires_grad_(True)

    c_short = torch.zeros(2, 15, 128, device=device, dtype=torch.float32)
    c_short[0, :7] = c_real_0
    c_short[1, :15] = c_real_1
    c_short = c_short.detach().requires_grad_(True)
    lens = torch.tensor([7, 15], device=device, dtype=torch.int32)

    x_a = x.detach().clone().requires_grad_(True)
    y_dense = model(x_a, t, c_dense, return_dict=False)[0]
    y_dense.square().mean().backward()
    gx_dense = x_a.grad.clone()
    gc_dense_0 = c_dense.grad[0, :7].clone()
    gc_dense_1 = c_dense.grad[1, :15].clone()
    model.zero_grad(set_to_none=True)

    x_b = x.detach().clone().requires_grad_(True)
    y_fold = model(x_b, t, (c_short, lens), return_dict=False)[0]
    y_fold.square().mean().backward()
    assert (y_fold - y_dense).abs().max().item() < 1e-5
    assert (x_b.grad - gx_dense).abs().max().item() < 1e-5
    assert (c_short.grad[0, :7] - gc_dense_0).abs().max().item() < 1e-5
    assert (c_short.grad[1, :15] - gc_dense_1).abs().max().item() < 1e-5
    model.zero_grad(set_to_none=True)

    # 2. Verify additive bias on k_proj triggers physical zero-pad fallback and stays exact!
    orig_k = model.blocks[0].cross_attn.k_proj
    biased_k = torch.nn.Linear(orig_k.in_features, orig_k.out_features, bias=True).to(device)
    with torch.no_grad():
        biased_k.weight.copy_(orig_k.weight)
        biased_k.bias.fill_(0.25)
    model.blocks[0].cross_attn.k_proj = biased_k
    assert not model.blocks[0].cross_attn.can_fold_zero_pad()
    with torch.no_grad():
        yd_b = model(x.detach(), t, c_dense.detach(), return_dict=False)[0]
        yf_b = model(x.detach(), t, (c_short.detach(), lens), return_dict=False)[0]
    assert (yf_b - yd_b).abs().max().item() < 1e-5
    model.blocks[0].cross_attn.k_proj = orig_k

    # 3. Verify 4-tuple trainable LLMAdapter forward + backward + gradient checkpointing + offload.
    model.to(dtype=torch.bfloat16).train()
    model.configure_execution(
        gradient_checkpointing=True,
        checkpoint_blocks=[0, 1],
        activation_offload=True,
        activation_offload_budget_mb=64,
    )
    qh = torch.randn(2, 10, 128, device=device, dtype=torch.bfloat16)
    qm = torch.tensor([[1] * 6 + [0] * 4, [1] * 10], device=device, dtype=torch.bool)
    t5_ids = torch.randint(1, 255, (2, 12), device=device, dtype=torch.long)
    t5_m = torch.tensor([[1] * 7 + [0] * 5, [1] * 12], device=device, dtype=torch.bool)
    x_bf = torch.randn(2, 16, 1, 8, 8, device=device, dtype=torch.bfloat16)
    t_bf = torch.tensor([0.2, 0.8], device=device, dtype=torch.bfloat16)

    out_4 = model(x_bf, t_bf, (qh, qm, t5_ids, t5_m), return_dict=False)[0]
    out_4.float().square().mean().backward()
    assert model.llm_adapter.out_proj.weight.grad is not None
    assert torch.isfinite(model.llm_adapter.out_proj.weight.grad).all()
    assert model.blocks[0].self_attn.q_proj.weight.grad is not None
    model.zero_grad(set_to_none=True)

    # 4. Verify regional torch.compile with gradient checkpointing.
    model.configure_execution(
        gradient_checkpointing=True,
        compile_mode="regional",
        compile_dynamic=True,
        attention_backend="sdpa",
        activation_offload=False,
    )
    c_bf = torch.randn(2, 12, 128, device=device, dtype=torch.bfloat16)
    lens_bf = torch.tensor([7, 12], device=device, dtype=torch.int32)
    out_comp = model(x_bf, t_bf, (c_bf, lens_bf), return_dict=False)[0]
    out_comp.float().square().mean().backward()
    assert model.blocks[0].mlp.layer1.weight.grad is not None
    assert torch.isfinite(model.blocks[0].mlp.layer1.weight.grad).all()

    # 5. Verify PEFT LoRA injection on native module names preserves zero-pad folding.
    from peft import LoraConfig

    model.configure_execution(gradient_checkpointing=False, compile_mode=None)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["q_proj", "k_proj", "v_proj", "output_proj"],
    )
    model.add_adapter(lora_cfg)
    assert model.blocks[0].cross_attn.can_fold_zero_pad()
    out_lora = model(x_bf, t_bf, (c_bf, lens_bf), return_dict=False)[0]
    assert out_lora.shape == x_bf.shape


@requires_forge_gpu
def test_load_anima_components_single_files():
    # Lightweight text-only caching mode (loads only 118 llm_adapter weights, not 2B DiT).
    comp_text = load_anima_components(
        ANIMA_CKPT,
        dtype=torch.bfloat16,
        load_transformer_flag=False,
        load_vae=False,
        text_encoder_path=QWEN3_CKPT,
    )
    assert comp_text.model_family == "anima"
    assert comp_text.transformer is None
    assert comp_text.vae is None
    assert comp_text.llm_adapter is not None
    assert comp_text.text_encoder is not None
    assert comp_text.tokenizer is not None and comp_text.tokenizer_2 is not None

    device = torch.device("cuda:0")
    comp_text.text_encoder.to(device)
    comp_text.llm_adapter.to(device).eval()
    ctx, lengths = encode_prompts(comp_text, ["1girl, solo"], device, pad_to_512=False)
    assert ctx.shape[0] == 1 and ctx.shape[2] == 1024
    assert int(lengths[0].item()) == ctx.shape[1]
    assert torch.isfinite(ctx).all()
    del comp_text
    torch.cuda.empty_cache()

