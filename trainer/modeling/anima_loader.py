"""Offline loader and batched prompt encoder for Anima (DiT + LLMAdapter + Qwen3-0.6B + Wan2.1 VAE).

Supports both single-file ComfyUI/Forge safetensors checkpoints
(``anima-base-v1.0.safetensors``, ``qwen_3_06b_base.safetensors``,
``qwen_image_vae.safetensors``) and local diffusers directories with zero
network access.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .anima import AnimaLLMAdapter, AnimaParams, AnimaTransformer
from .wan_vae_loader import load_wan_vae

ASSETS = Path(__file__).with_name("assets") / "anima"

QWEN3_06B_PAD_TOKEN_ID = 151643
T5XXL_PAD_TOKEN_ID = 0


@dataclass
class AnimaComponents:
    transformer: AnimaTransformer | None
    text_encoder: torch.nn.Module | None
    vae: torch.nn.Module | None
    tokenizer: object | None
    tokenizer_2: object | None = None
    llm_adapter: AnimaLLMAdapter | None = None
    model_family: str = "anima"


def _strip_dit_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for prefix in ("net.", "model.diffusion_model.", "diffusion_model."):
        if state and all(k.startswith(prefix) for k in state):
            return {k[len(prefix) :]: v for k, v in state.items()}
    return state


def _weight_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    single = source / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return [single]
    index = source / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        raw = json.loads(index.read_text(encoding="utf-8"))
        weight_map = raw.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid Anima shard index: {index}")
        root = source.resolve()
        paths = [(source / name).resolve() for name in sorted(set(weight_map.values()))]
        if any(not p.is_relative_to(root) for p in paths):
            raise ValueError("Anima shard paths must stay inside their model directory")
        return paths
    raise FileNotFoundError(f"No Anima safetensors weights found at {source}")


def _infer_anima_params(state: dict[str, torch.Tensor]) -> AnimaParams:
    if "x_embedder.proj.1.weight" not in state:
        raise ValueError("Checkpoint is missing required Anima key 'x_embedder.proj.1.weight'")
    x_w = state["x_embedder.proj.1.weight"]
    model_channels = int(x_w.shape[0])
    patch_spatial = 2
    patch_temporal = 1
    total_in_ch = int(x_w.shape[1]) // (patch_spatial * patch_spatial * patch_temporal)
    final_w = state["final_layer.linear.weight"]
    out_channels = int(final_w.shape[0]) // (patch_spatial * patch_spatial * patch_temporal)
    concat_padding_mask = total_in_ch == out_channels + 1
    in_channels = out_channels if concat_padding_mask else total_in_ch

    block_indices = {
        int(k.split(".")[1])
        for k in state
        if k.startswith("blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    }
    num_blocks = (max(block_indices) + 1) if block_indices else 0
    if num_blocks <= 0:
        raise ValueError("Checkpoint contains no Anima transformer blocks")

    q_norm_w = state["blocks.0.self_attn.q_norm.weight"]
    head_dim = int(q_norm_w.shape[0])
    num_heads = model_channels // head_dim
    cross_k_w = state["blocks.0.cross_attn.k_proj.weight"]
    crossattn_emb_channels = int(cross_k_w.shape[1])
    adaln_w = state["blocks.0.adaln_modulation_self_attn.1.weight"]
    adaln_lora_dim = int(adaln_w.shape[0])
    mlp_w = state["blocks.0.mlp.layer1.weight"]
    mlp_ratio = float(mlp_w.shape[0]) / float(model_channels)

    has_llm_adapter = "llm_adapter.embed.weight" in state
    llm_vocab_size = 32128
    llm_target_dim = 1024
    llm_model_dim = 1024
    llm_source_dim = 1024
    llm_num_layers = 6
    llm_num_heads = 16
    llm_use_self_attn = True
    if has_llm_adapter:
        emb_w = state["llm_adapter.embed.weight"]
        llm_vocab_size = int(emb_w.shape[0])
        llm_target_dim = int(emb_w.shape[1])
        llm_indices = {
            int(k.split(".")[2])
            for k in state
            if k.startswith("llm_adapter.blocks.")
            and len(k.split(".")) > 3
            and k.split(".")[2].isdigit()
        }
        llm_num_layers = (max(llm_indices) + 1) if llm_indices else 0
        llm_use_self_attn = "llm_adapter.blocks.0.self_attn.q_proj.weight" in state
        llm_cross_k = state["llm_adapter.blocks.0.cross_attn.k_proj.weight"]
        llm_model_dim = int(llm_cross_k.shape[0])
        llm_source_dim = int(llm_cross_k.shape[1])
        llm_head_dim = int(state["llm_adapter.blocks.0.cross_attn.q_norm.weight"].shape[0])
        llm_num_heads = llm_model_dim // llm_head_dim

    return AnimaParams(
        in_channels=in_channels,
        out_channels=out_channels,
        patch_spatial=patch_spatial,
        patch_temporal=patch_temporal,
        model_channels=model_channels,
        concat_padding_mask=concat_padding_mask,
        crossattn_emb_channels=crossattn_emb_channels,
        adaln_lora_dim=adaln_lora_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        rope_h_extrapolation_ratio=4.0,
        rope_w_extrapolation_ratio=4.0,
        rope_t_extrapolation_ratio=1.0,
        llm_adapter_source_dim=llm_source_dim,
        llm_adapter_target_dim=llm_target_dim,
        llm_adapter_model_dim=llm_model_dim,
        llm_adapter_num_layers=llm_num_layers,
        llm_adapter_num_heads=llm_num_heads,
        llm_adapter_vocab_size=llm_vocab_size,
        llm_adapter_use_self_attn=llm_use_self_attn,
        llm_adapter_layer_norm=False,
        has_llm_adapter=has_llm_adapter,
    )


def load_transformer(
    root: str | Path,
    source: str | Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> AnimaTransformer:
    """Load Anima DiT (+ attached LLMAdapter) from single-file safetensors or diffusers dir."""
    root = Path(root)
    if source is not None:
        weight_source = Path(source)
    elif root.is_file():
        weight_source = root
    else:
        weight_source = root / "transformer"

    state: dict[str, torch.Tensor] = {}
    for path in _weight_files(weight_source):
        shard = load_file(str(path))
        if state.keys() & shard.keys():
            raise ValueError(f"Duplicate tensor keys in Anima shards: {path.name}")
        state.update(shard)

    state = _strip_dit_prefix(state)
    if any((not v.is_floating_point()) or v.element_size() < 2 for v in state.values()):
        raise ValueError("Load unquantized Anima weights (BF16/FP16/FP32), then apply quantization")

    params = _infer_anima_params(state)
    with torch.device("meta"):
        model = AnimaTransformer(params)
    model.load_state_dict(state, strict=True, assign=True)
    # Materialize non-persistent RoPE buffers (meta -> CPU FP32) before dtype cast.
    model.pos_embedder.dim_spatial_range = model.pos_embedder._default_spatial_range(torch.device("cpu"))
    model.pos_embedder.dim_temporal_range = model.pos_embedder._default_temporal_range(torch.device("cpu"))
    if model.llm_adapter is not None:
        model.llm_adapter.rotary_emb.inv_freq = model.llm_adapter.rotary_emb._default_inv_freq(
            torch.device("cpu")
        )
    return model.to(dtype=dtype)


def load_llm_adapter(
    source: str | Path,
    dtype: torch.dtype = torch.bfloat16,
) -> AnimaLLMAdapter:
    """Load only the 118 ``llm_adapter.*`` tensors from an Anima safetensors file."""
    source = Path(source)
    if source.is_dir():
        files = _weight_files(source / "transformer" if (source / "transformer").is_dir() else source)
    else:
        files = [source]

    adapter_state: dict[str, torch.Tensor] = {}
    for path in files:
        with safe_open(str(path), framework="pt") as reader:
            for key in reader.keys():
                stripped = key
                for prefix in ("net.", "model.diffusion_model.", "diffusion_model."):
                    if stripped.startswith(prefix):
                        stripped = stripped[len(prefix) :]
                        break
                if stripped.startswith("llm_adapter."):
                    adapter_state[stripped[len("llm_adapter.") :]] = reader.get_tensor(key)

    if not adapter_state:
        raise ValueError(f"No llm_adapter.* weights found in {source}")

    emb_w = adapter_state["embed.weight"]
    vocab_size, target_dim = int(emb_w.shape[0]), int(emb_w.shape[1])
    block_indices = {
        int(k.split(".")[1])
        for k in adapter_state
        if k.startswith("blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    }
    num_layers = max(block_indices) + 1
    cross_k = adapter_state["blocks.0.cross_attn.k_proj.weight"]
    model_dim, source_dim = int(cross_k.shape[0]), int(cross_k.shape[1])
    head_dim = int(adapter_state["blocks.0.cross_attn.q_norm.weight"].shape[0])
    num_heads = model_dim // head_dim
    use_self_attn = "blocks.0.self_attn.q_proj.weight" in adapter_state

    with torch.device("meta"):
        adapter = AnimaLLMAdapter(
            source_dim=source_dim,
            target_dim=target_dim,
            model_dim=model_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            vocab_size=vocab_size,
            use_self_attn=use_self_attn,
            layer_norm=False,
        )
    adapter.load_state_dict(adapter_state, strict=True, assign=True)
    adapter.rotary_emb.inv_freq = adapter.rotary_emb._default_inv_freq(torch.device("cpu"))
    return adapter.to(dtype=dtype)


def _qwen3_06b_config():
    from transformers import Qwen3Config

    config = Qwen3Config(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "sdpa"
    return config


def _restore_qwen3_inv_freq(model: torch.nn.Module) -> None:
    """Keep Qwen3 rotary buffers in FP32 so BF16 casts never degrade RoPE precision."""
    rotary = getattr(model, "rotary_emb", None)
    if rotary is None:
        return
    inv_freq = getattr(rotary, "inv_freq", None)
    if inv_freq is None or inv_freq.device.type == "meta":
        return
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        base = float(rope_params["rope_theta"])
    else:
        base = float(getattr(cfg, "rope_theta", 1000000.0))
    fresh = 1.0 / (
        base
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").float()
            / float(head_dim)
        )
    )
    target_dev = inv_freq.device
    rotary.inv_freq = fresh.to(device=target_dev, dtype=torch.float32)
    if hasattr(rotary, "original_inv_freq"):
        rotary.original_inv_freq = fresh.to(device=target_dev, dtype=torch.float32)


def load_text_encoder(
    source: str | Path,
    dtype: torch.dtype = torch.bfloat16,
):
    """Load frozen Qwen3-0.6B text encoder from a single safetensors file or HF dir."""
    from transformers import Qwen3Model

    source = Path(source)
    if source.is_dir():
        model = Qwen3Model.from_pretrained(
            source,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        _restore_qwen3_inv_freq(model)
        return model.requires_grad_(False).eval()

    if not source.is_file():
        raise FileNotFoundError(f"Qwen3-0.6B text encoder file not found: {source}")

    config = _qwen3_06b_config()
    with torch.device("meta"):
        model = Qwen3Model(config)

    raw_state = load_file(str(source))
    # Strip optional `model.` prefix (ComfyUI/Forge single-file exports use `model.*`).
    prefix = ""
    for candidate in ("model.", "text_encoder.model.", "text_encoder."):
        if f"{candidate}embed_tokens.weight" in raw_state:
            prefix = candidate
            break

    state: dict[str, torch.Tensor] = {}
    expected = set(model.state_dict().keys())
    for key, tensor in raw_state.items():
        if key in ("lm_head.weight", "model.lm_head.weight"):
            continue
        mapped = key[len(prefix) :] if prefix and key.startswith(prefix) else key
        state[mapped] = tensor

    missing = sorted(expected - set(state.keys()))
    extra = sorted(set(state.keys()) - expected)
    if missing or extra:
        raise ValueError(
            f"Qwen3-0.6B checkpoint key mismatch at {source}: "
            f"missing={missing[:6]}, extra={extra[:6]}"
        )

    model.load_state_dict(state, strict=True, assign=True)
    # Materialize all non-persistent rotary_emb buffers (inv_freq, original_inv_freq) on CPU FP32.
    if hasattr(model, "rotary_emb"):
        model.rotary_emb = type(model.rotary_emb)(config)
    model = model.to(dtype=dtype)
    _restore_qwen3_inv_freq(model)
    return model.requires_grad_(False).eval()


def tokenizer_sources(
    root: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    tokenizer_2_path: str | Path | None = None,
) -> tuple[Path, Path]:
    root_path = Path(root) if root is not None else None

    if tokenizer_path is not None:
        tok_qwen = Path(tokenizer_path)
    elif root_path is not None and (root_path / "tokenizer").is_dir():
        tok_qwen = root_path / "tokenizer"
    else:
        tok_qwen = ASSETS / "tokenizer"

    if tokenizer_2_path is not None:
        tok_t5 = Path(tokenizer_2_path)
    elif root_path is not None and (root_path / "tokenizer_2").is_dir():
        tok_t5 = root_path / "tokenizer_2"
    else:
        tok_t5 = ASSETS / "tokenizer_2"

    return tok_qwen, tok_t5


def load_tokenizers(
    root: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    tokenizer_2_path: str | Path | None = None,
):
    """Load Qwen3 (``tokenizer``) and T5XXL (``tokenizer_2``) tokenizers 100% offline."""
    from transformers import AutoTokenizer

    tok_qwen_src, tok_t5_src = tokenizer_sources(root, tokenizer_path, tokenizer_2_path)
    tok_qwen = AutoTokenizer.from_pretrained(tok_qwen_src, local_files_only=True)
    tok_t5 = AutoTokenizer.from_pretrained(tok_t5_src, local_files_only=True)
    return tok_qwen, tok_t5


def load_anima_components(
    path: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    *,
    load_text_encoder_flag: bool = True,
    load_vae: bool = True,
    load_tokenizers_flag: bool = True,
    load_transformer_flag: bool = True,
    transformer_path: str | Path | None = None,
    text_encoder_path: str | Path | None = None,
    vae_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    tokenizer_2_path: str | Path | None = None,
) -> AnimaComponents:
    """Load Anima transformer, Qwen3-0.6B, Wan2.1 VAE, and offline tokenizers."""
    root = Path(path)
    transformer = None
    llm_adapter = None

    if load_transformer_flag:
        transformer = load_transformer(root, transformer_path, dtype=dtype)
        llm_adapter = transformer.llm_adapter
    elif load_text_encoder_flag:
        # Lightweight load of just the 118 llm_adapter weights when caching text offline.
        dit_src = Path(transformer_path) if transformer_path is not None else root
        if dit_src.is_file() or (dit_src / "transformer").is_dir():
            llm_adapter = load_llm_adapter(dit_src, dtype=dtype)

    text_encoder = None
    if load_text_encoder_flag:
        te_src = Path(text_encoder_path) if text_encoder_path is not None else root / "text_encoder"
        text_encoder = load_text_encoder(te_src, dtype=dtype)

    tok_qwen = tok_t5 = None
    if load_tokenizers_flag:
        tok_qwen, tok_t5 = load_tokenizers(root, tokenizer_path, tokenizer_2_path)

    vae = None
    if load_vae:
        v_src = Path(vae_path) if vae_path is not None else root / "vae"
        vae = load_wan_vae(v_src, dtype=torch.float32)

    return AnimaComponents(
        transformer=transformer,
        text_encoder=text_encoder,
        vae=vae,
        tokenizer=tok_qwen,
        tokenizer_2=tok_t5,
        llm_adapter=llm_adapter,
        model_family="anima",
    )


def _resolve_tokenizers(components):
    tok_qwen = getattr(components, "tokenizer", None)
    tok_t5 = getattr(components, "tokenizer_2", None) or getattr(components, "t5_tokenizer", None)
    if isinstance(tok_qwen, (tuple, list)) and len(tok_qwen) == 2 and tok_t5 is None:
        tok_qwen, tok_t5 = tok_qwen
    if tok_qwen is None or tok_t5 is None:
        raise ValueError("Anima encode_prompts requires both Qwen3 tokenizer and T5XXL tokenizer_2")
    return tok_qwen, tok_t5


def _resolve_llm_adapter(components) -> AnimaLLMAdapter:
    transformer = getattr(components, "transformer", None)
    if transformer is not None and getattr(transformer, "llm_adapter", None) is not None:
        return transformer.llm_adapter
    adapter = getattr(components, "llm_adapter", None)
    if adapter is not None:
        return adapter
    text_encoder = getattr(components, "text_encoder", None)
    if text_encoder is not None and getattr(text_encoder, "llm_adapter", None) is not None:
        return text_encoder.llm_adapter
    raise ValueError(
        "Anima encode_prompts(run_llm_adapter=True) requires llm_adapter on "
        "components.transformer.llm_adapter or components.llm_adapter"
    )


def _tokenize_qwen_and_t5(
    tok_qwen,
    tok_t5,
    prompts: list[str],
    max_length: int | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize raw prompts with zero chat template, matching Forge Neo Qwen06Engine."""
    trunc_kwargs = {"truncation": True, "max_length": int(max_length)} if max_length else {"truncation": False}

    qwen_pad_id = (
        int(tok_qwen.pad_token_id)
        if getattr(tok_qwen, "pad_token_id", None) is not None
        else QWEN3_06B_PAD_TOKEN_ID
    )
    t5_pad_id = (
        int(tok_t5.pad_token_id)
        if getattr(tok_t5, "pad_token_id", None) is not None
        else T5XXL_PAD_TOKEN_ID
    )

    qwen_raw = tok_qwen(prompts, add_special_tokens=False, **trunc_kwargs)["input_ids"]
    t5_raw = tok_t5(prompts, add_special_tokens=True, **trunc_kwargs)["input_ids"]

    # Match Forge SDTokenizer(min_length=1, pad_token=151643) for empty prompts "".
    qwen_seqs = [ids if len(ids) > 0 else [qwen_pad_id] for ids in qwen_raw]
    t5_seqs = [ids if len(ids) > 0 else [int(tok_t5.eos_token_id or 1)] for ids in t5_raw]

    bsz = len(prompts)
    max_q = max(len(s) for s in qwen_seqs)
    max_t = max(len(s) for s in t5_seqs)

    qwen_ids = torch.full((bsz, max_q), qwen_pad_id, dtype=torch.long)
    qwen_mask = torch.zeros((bsz, max_q), dtype=torch.long)
    for i, seq in enumerate(qwen_seqs):
        n = len(seq)
        qwen_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        qwen_mask[i, :n] = 1

    t5_ids = torch.full((bsz, max_t), t5_pad_id, dtype=torch.long)
    t5_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, seq in enumerate(t5_seqs):
        n = len(seq)
        t5_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        t5_mask[i, :n] = True

    return (
        qwen_ids.to(device=device, non_blocking=True),
        qwen_mask.to(device=device, non_blocking=True),
        t5_ids.to(device=device, non_blocking=True),
        t5_mask.to(device=device, non_blocking=True),
    )


@torch.no_grad()
def encode_prompts(
    components,
    prompts: str | list[str],
    device: torch.device | str,
    max_length: int | None = 512,
    *,
    run_llm_adapter: bool = True,
    pad_to_512: bool = False,
):
    """Fast batched Anima prompt encoding with zero chat template and zero-masked padding.

    Args:
        components: ``AnimaComponents`` (or compatible object holding ``text_encoder``,
            ``tokenizer``, ``tokenizer_2``, and ``transformer`` / ``llm_adapter``).
        prompts: Single prompt string or list of prompt strings.
        device: Target execution device.
        max_length: Optional max token length (default 512).
        run_llm_adapter: If ``True`` (default), runs ``llm_adapter`` under ``no_grad``
            and returns ``(context, lengths)`` where ``context`` has shape
            ``(B, L_out, 1024)`` (padded slots zeroed) and ``lengths`` is ``int32[B]``
            giving each sample's real T5 token count.
            If ``False`` (e.g. when training ``llm_adapter``), returns
            ``(qwen_hidden, qwen_mask, t5_ids, t5_mask)`` so ``AnimaTransformer`` can
            run ``llm_adapter`` inside autograd.
        pad_to_512: When ``run_llm_adapter=True``, optionally zero-pad ``context`` to
            at least 512 tokens along sequence dimension (matching Forge inference).
    """
    if isinstance(prompts, str):
        prompt_list = [prompts]
    else:
        prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("encode_prompts requires at least one prompt")

    device = torch.device(device)
    tok_qwen, tok_t5 = _resolve_tokenizers(components)
    qwen_ids, qwen_mask_long, t5_ids, t5_mask = _tokenize_qwen_and_t5(
        tok_qwen, tok_t5, prompt_list, max_length, device
    )

    text_encoder = components.text_encoder
    if text_encoder is None:
        raise ValueError("Anima encode_prompts requires components.text_encoder (Qwen3-0.6B)")

    # Keep Qwen3 rotary_emb.inv_freq in FP32 even if caller moved/cast model.
    rotary = getattr(text_encoder, "rotary_emb", None)
    if rotary is not None and getattr(rotary, "inv_freq", None) is not None:
        if rotary.inv_freq.dtype != torch.float32:
            _restore_qwen3_inv_freq(text_encoder)

    te_outputs = text_encoder(
        input_ids=qwen_ids,
        attention_mask=qwen_mask_long,
        use_cache=False,
        return_dict=True,
    )
    qwen_hidden = te_outputs.last_hidden_state
    qwen_mask = qwen_mask_long.bool()
    # Zero out right-padded Qwen3 positions cleanly.
    if not bool(qwen_mask.all()):
        qwen_hidden = qwen_hidden * qwen_mask.unsqueeze(-1).to(qwen_hidden.dtype)

    if not run_llm_adapter:
        return qwen_hidden, qwen_mask, t5_ids, t5_mask

    adapter = _resolve_llm_adapter(components)
    adapter_param = next(adapter.parameters())
    adapter_device = adapter_param.device
    adapter_dtype = adapter_param.dtype

    context = adapter(
        qwen_hidden.to(device=adapter_device, dtype=adapter_dtype),
        t5_ids.to(device=adapter_device),
        target_attention_mask=t5_mask.to(device=adapter_device),
        source_attention_mask=qwen_mask.to(device=adapter_device),
    )
    t5_mask_dev = t5_mask.to(device=adapter_device)
    if not bool(t5_mask_dev.all()):
        context = context * t5_mask_dev.unsqueeze(-1).to(context.dtype)

    lengths = t5_mask_dev.sum(dim=-1, dtype=torch.int32)
    if pad_to_512 and context.shape[1] < 512:
        context = F.pad(context, (0, 0, 0, 512 - context.shape[1]))

    return context.to(device=device), lengths.to(device=device)
