"""Load native Mage-Flow transformer, Mage-VAE and frozen Qwen3-VL."""

from dataclasses import dataclass, fields
import json
from pathlib import Path
import torch
from safetensors import safe_open
from .mage_flow import MageFlow, MageFlowParams
from .batched import PROMPT_TEMPLATE_ENCODE, PROMPT_TEMPLATE_ENCODE_START_IDX
from .mageflow_text import encode_text_hidden
from .stream_load import assign_streamed_tensor, expected_state_layout, release_file_page_cache


ASSETS = Path(__file__).with_name("assets")


def model_load_kwargs(train):
    return {name: getattr(train, name, "float32" if name == "compressed_adaln_dtype" else None) for name in
            ("transformer_path", "text_encoder_path", "vae_path", "tokenizer_path", "tokenizer_2_path",
             "compressed_adaln_dtype", "flux2_vae", "model_family")}


_ANIMA_VAE_CLASSES = ("AutoencoderKLQwenImage", "AutoencoderKLWan")


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _looks_like_anima(path: Path) -> bool:
    if path.is_dir():
        index = _read_json_dict(path / "model_index.json")
        if index is not None:
            if index.get("_class_name") == "AnimaPipeline":
                return True
            vae_spec = index.get("vae")
            if isinstance(vae_spec, list) and len(vae_spec) >= 2 and vae_spec[1] in _ANIMA_VAE_CLASSES:
                return True
        t_cfg = _read_json_dict(path / "transformer" / "config.json")
        if t_cfg is not None and t_cfg.get("_class_name") == "CosmosTransformer3DModel":
            return True
        v_cfg = _read_json_dict(path / "vae" / "config.json")
        if v_cfg is not None and (
            v_cfg.get("_class_name") in _ANIMA_VAE_CLASSES
            or (v_cfg.get("z_dim") == 16 and isinstance(v_cfg.get("latents_mean"), list))
        ):
            return True
        return False
    if path.suffix.lower() == ".safetensors":
        if "anima" in path.name.lower():
            return True
        if path.is_file():
            try:
                with safe_open(str(path), framework="pt") as f:
                    for key in f.keys():
                        if key.startswith((
                            "net.llm_adapter.",
                            "llm_adapter.",
                            "model.diffusion_model.llm_adapter.",
                            "diffusion_model.llm_adapter.",
                        )):
                            return True
            except Exception:
                return False
    return False


def resolve_model_family(path, model_family="auto", *, transformer_path=None):
    if model_family not in (None, "auto", "mage_flow", "flux3", "moss_image", "anima"):
        raise ValueError(f"Unsupported model family: {model_family}")
    if model_family not in (None, "auto"):
        return model_family
    root = Path(path)
    config = root / 'config.json'
    if config.is_file() and json.loads(config.read_text()).get('model') == 'flux-3-image-klein':
        return 'flux3'
    index = root / 'model_index.json'
    if index.is_file() and json.loads(index.read_text()).get('_class_name') == 'MOSSImagePipeline':
        return 'moss_image'
    if _looks_like_anima(root):
        return "anima"
    if transformer_path and _looks_like_anima(Path(transformer_path)):
        return "anima"
    return "mage_flow"


def text_sources(path, text_encoder_path=None, tokenizer_path=None):
    encoder = Path(text_encoder_path) if text_encoder_path else Path(path) / "text_encoder"
    tokenizer = Path(tokenizer_path) if tokenizer_path else (
        ASSETS / "qwen3vl4b" if encoder.is_file() else encoder)
    return encoder, tokenizer


def _load_single_text_encoder(path, dtype):
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig.from_pretrained(ASSETS / "qwen3vl4b", local_files_only=True)
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        encoder = Qwen3VLForConditionalGeneration(config)
    expected_shapes, buffer_keys, _ = expected_state_layout(encoder)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        raw_keys = set(reader.keys())
        need_tied_head = "lm_head.weight" not in raw_keys and bool(config.tie_word_embeddings)
        effective_keys = set(raw_keys)
        if need_tied_head:
            effective_keys.add("lm_head.weight")
        missing = sorted(set(expected_shapes.keys()) - effective_keys)
        unexpected = sorted(effective_keys - set(expected_shapes.keys()))
        if missing or unexpected:
            raise RuntimeError(
                f"Error(s) in loading state_dict for Qwen3VLForConditionalGeneration: "
                f"missing={missing[:6]}, unexpected={unexpected[:6]}"
            )
        embed_weight = None
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            if tensor.is_floating_point() and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            if need_tied_head and key == "model.language_model.embed_tokens.weight":
                embed_weight = tensor
            assign_streamed_tensor(
                encoder,
                key,
                tensor,
                expected_shape=expected_shapes[key],
                is_buffer=(key in buffer_keys),
                requires_grad=False,
                dtype=dtype,
            )
            del tensor
        if need_tied_head and embed_weight is not None:
            assign_streamed_tensor(
                encoder,
                "lm_head.weight",
                embed_weight,
                expected_shape=expected_shapes["lm_head.weight"],
                is_buffer=False,
                requires_grad=False,
                dtype=dtype,
            )
            del embed_weight
    release_file_page_cache(path)
    encoder.tie_weights()
    return encoder


@dataclass
class MageFlowComponents:
    transformer: MageFlow | None
    text_encoder: torch.nn.Module | None
    vae: torch.nn.Module | None
    tokenizer: object | None
    model_family: str = "mage_flow"
    tokenizer_2: object | None = None
    llm_adapter: torch.nn.Module | None = None


def load_components(
    path,
    dtype=torch.bfloat16,
    load_text_encoder=True,
    load_vae=True,
    load_tokenizers=True,
    load_transformer=True,
    transformer_path=None,
    text_encoder_path=None,
    vae_path=None,
    tokenizer_path=None,
    tokenizer_2_path=None,
    compressed_adaln_dtype="float32",
    flux2_vae=False,
    model_family="auto",
    transformer_quant_factory=None,
    text_encoder_quant_factory=None,
    text_encoder_dtype=None,
):
    path = Path(path)
    family = resolve_model_family(path, model_family, transformer_path=transformer_path)
    if family == "anima":
        from .anima_loader import load_anima_components

        comp = load_anima_components(
            path,
            dtype=dtype,
            load_text_encoder_flag=load_text_encoder,
            load_vae=load_vae,
            load_tokenizers_flag=load_tokenizers,
            load_transformer_flag=load_transformer,
            transformer_path=transformer_path,
            text_encoder_path=text_encoder_path,
            vae_path=vae_path,
            tokenizer_path=tokenizer_path,
            tokenizer_2_path=tokenizer_2_path,
            transformer_quant_factory=transformer_quant_factory,
            text_encoder_quant_factory=text_encoder_quant_factory,
            text_encoder_dtype=text_encoder_dtype,
        )
        return MageFlowComponents(
            transformer=comp.transformer,
            text_encoder=comp.text_encoder,
            vae=comp.vae,
            tokenizer=comp.tokenizer,
            model_family="anima",
            tokenizer_2=comp.tokenizer_2,
            llm_adapter=comp.llm_adapter,
        )
    transformer = None
    if family == 'flux3' and load_transformer:
        from .flux3_loader import load_transformer as load_flux3
        transformer = load_flux3(path, transformer_path, dtype)
    if family == 'moss_image' and load_transformer:
        from .moss_loader import load_transformer as load_moss
        moss_kwargs = {"quant_factory": transformer_quant_factory} if transformer_quant_factory is not None else {}
        transformer = load_moss(path, transformer_path, dtype, **moss_kwargs)
    if load_transformer and family not in ('flux3', 'moss_image'):
        source = Path(transformer_path) if transformer_path else path / "transformer"
        if source.is_file():
            weights = source
            with safe_open(str(weights), framework="pt") as f:
                embedded = (f.metadata() or {}).get("model_config")
            sidecar = source.with_suffix(".json")
            config = json.loads(embedded) if embedded else json.loads(
                (sidecar if sidecar.is_file() else ASSETS / "mageflow.json").read_text())
        else:
            config = json.loads((source / "config.json").read_text())
            weights = source / "diffusion_pytorch_model.safetensors"
        params = MageFlowParams(
            **{
                f.name: config[f.name]
                for f in fields(MageFlowParams)
                if f.name in config and f.name != "checkpoint"
            },
            checkpoint=False,
        )
        if params.patch_size != 1:
            raise ValueError("Only Mage-Flow patch_size=1 is supported")
        with torch.device("meta"):
            transformer = MageFlow(params)
        expected_shapes, buffer_keys, req_grad = expected_state_layout(transformer)
        with safe_open(str(weights), framework="pt", device="cpu") as reader:
            raw_keys = list(reader.keys())
            prefix = ""
            for cand in ("model.diffusion_model.", "diffusion_model."):
                if raw_keys and all(k.startswith(cand) for k in raw_keys):
                    prefix = cand
                    break
            stripped = {k[len(prefix) :] if prefix else k for k in raw_keys}
            has_rti = any(k.startswith("region_interface.") for k in stripped)
            if has_rti != bool(params.rti_size_buckets):
                raise ValueError(
                    "RTI checkpoint metadata and state tensors disagree. Restore the checkpoint's "
                    "model_config (rti_size_buckets, rti_core_start, rti_core_end) before loading."
                )
            missing = sorted(set(expected_shapes.keys()) - stripped)
            unexpected = sorted(stripped - set(expected_shapes.keys()))
            if missing or unexpected:
                raise RuntimeError(
                    f"Error(s) in loading state_dict for MageFlow: "
                    f"missing={missing[:6]}, unexpected={unexpected[:6]}"
                )
            for raw_k in raw_keys:
                mapped = raw_k[len(prefix) :] if prefix else raw_k
                tensor = reader.get_tensor(raw_k)
                assign_streamed_tensor(
                    transformer,
                    mapped,
                    tensor,
                    expected_shape=expected_shapes[mapped],
                    is_buffer=(mapped in buffer_keys),
                    requires_grad=req_grad.get(mapped, True),
                    dtype=dtype,
                )
                del tensor
        release_file_page_cache(weights)
        # RoPE tables are ordinary attributes, so load_state_dict(assign=True) cannot
        # materialize those created inside the meta context.
        from .modules.mage_layers import MageFlowEmbedRope

        transformer.pos_embed = MageFlowEmbedRope(
            theta=10000, axes_dim=params.axes_dim, scale_rope=True
        )
        from .compressed_modulation import set_modulation_dtype

        set_modulation_dtype(transformer, getattr(torch, compressed_adaln_dtype))
        transformer.configure_execution()
    encoder = tokenizer = vae = None
    te_dtype = text_encoder_dtype if text_encoder_dtype is not None else dtype
    encoder_source, tokenizer_source = text_sources(path, text_encoder_path, tokenizer_path)
    if family == 'moss_image':
        from .moss_loader import component_config, text_sources as moss_text_sources
        encoder_source, tokenizer_source = moss_text_sources(path, text_encoder_path, tokenizer_path)
    if load_text_encoder and family == 'moss_image':
        if encoder_source.is_file():
            from .moss_text_loader import load_single_text_encoder
            te_kwargs = {"quant_factory": text_encoder_quant_factory} if text_encoder_quant_factory is not None else {}
            encoder = load_single_text_encoder(
                encoder_source,
                component_config(path, 'text_encoder'),
                te_dtype,
                **te_kwargs,
            )
        elif (
            (text_encoder_quant_factory is not None or te_dtype == torch.float16 or dtype == torch.float16)
            and encoder_source.is_dir()
            and (
                (encoder_source / "model.safetensors").is_file()
                or (encoder_source / "model.safetensors.index.json").is_file()
            )
        ):
            from .moss_text_loader import load_streaming_qwen35_dir
            cfg_path = encoder_source / "config.json"
            if not cfg_path.is_file():
                cfg_path = component_config(path, 'text_encoder')
            encoder = load_streaming_qwen35_dir(
                encoder_source,
                te_dtype,
                config_source=cfg_path,
                quant_factory=text_encoder_quant_factory,
            )
        else:
            from transformers import AutoModel
            encoder = AutoModel.from_pretrained(encoder_source, torch_dtype=te_dtype,
                                               attn_implementation='sdpa', local_files_only=True)
        encoder.requires_grad_(False).eval()
    if load_text_encoder and family != 'moss_image':
        from transformers import Qwen3VLForConditionalGeneration

        encoder = (_load_single_text_encoder(encoder_source, te_dtype) if encoder_source.is_file()
                   else Qwen3VLForConditionalGeneration.from_pretrained(
                       encoder_source, torch_dtype=te_dtype, attn_implementation="sdpa"))
        encoder.requires_grad_(False).eval()
    if load_tokenizers:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source, padding_side="right", local_files_only=True
        )
    if load_vae:
        vae_dtype = torch.float32 if (family in ("flux3", "moss_image") or dtype == torch.float16) else dtype
        if flux2_vae or family in ("flux3", "moss_image"):
            from .flux2_vae_loader import load_flux2_vae
            source = Path(vae_path) if vae_path else path / "vae"
            vae = load_flux2_vae(source, vae_dtype)
        else:
            from .modules.mage_vae import MageVAE
            vae = MageVAE(str(vae_path or path / "vae/diffusion_pytorch_model.safetensors"), sample_posterior=False)
            del vae.decoder_model
        vae.requires_grad_(False).eval().to(dtype=vae_dtype)
    return MageFlowComponents(transformer, encoder, vae, tokenizer, family)


@torch.no_grad()
def encode_prompts(
    components,
    prompts,
    device,
    max_length=512,
    *,
    embedding_only=False,
    run_llm_adapter=True,
    pad_to_512=False,
    dtype=None,
):
    if components.model_family == 'anima':
        from .anima_loader import encode_prompts as encode_anima
        return encode_anima(
            components,
            prompts,
            device,
            max_length=max_length,
            run_llm_adapter=run_llm_adapter,
            pad_to_512=pad_to_512,
            dtype=dtype,
        )
    if components.model_family == 'moss_image':
        from .moss_loader import encode_prompts as encode_moss
        out_hidden, out_mask = encode_moss(components, prompts, device, max_length)
        if dtype is not None and out_hidden.dtype != dtype:
            out_hidden = out_hidden.to(dtype=dtype)
        if not bool(torch.isfinite(out_hidden).all()):
            raise FloatingPointError(
                f"MOSS text encoder produced non-finite hidden states (dtype={out_hidden.dtype}); "
                "FP16 overflow detected — load the text encoder in float32/bfloat16."
            )
        return out_hidden, out_mask
    if components.model_family == 'flux3':
        from .flux3_loader import encode_prompts as encode_flux3
        out_hidden, out_mask = encode_flux3(components, prompts, device, max_length)
        if dtype is not None and out_hidden.dtype != dtype:
            out_hidden = out_hidden.to(dtype=dtype)
        if not bool(torch.isfinite(out_hidden).all()):
            raise FloatingPointError(
                f"Text encoder produced non-finite hidden states (dtype={out_hidden.dtype}); "
                "FP16 overflow detected — load the text encoder in float32/bfloat16."
            )
        return out_hidden, out_mask
    tokens = components.tokenizer(
        [PROMPT_TEMPLATE_ENCODE.format(p) for p in prompts],
        padding=True,
        truncation=True,
        max_length=max_length + PROMPT_TEMPLATE_ENCODE_START_IDX,
        return_tensors="pt",
    )
    ids, mask = tokens.input_ids.to(device), tokens.attention_mask.to(device)
    hidden = encode_text_hidden(components.text_encoder, ids, mask, embedding_only=embedding_only)
    offset = PROMPT_TEMPLATE_ENCODE_START_IDX
    out_hidden = hidden[:, offset:].contiguous()
    if dtype is not None and out_hidden.dtype != dtype:
        out_hidden = out_hidden.to(dtype=dtype)
    if not bool(torch.isfinite(out_hidden).all()):
        raise FloatingPointError(
            f"Text encoder produced non-finite hidden states (dtype={out_hidden.dtype}); "
            "FP16 overflow detected — load the text encoder in float32/bfloat16."
        )
    return out_hidden, mask[:, offset:].bool().contiguous()
