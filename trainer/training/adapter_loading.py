"""Strict weights-only continuation of exported adapters; never merge into the base."""
from pathlib import Path
import json
import math
import re
import warnings

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def validate_weights_source(cfg):
    if not cfg.is_lora or cfg.adapter.init != "random":
        raise ValueError("Weights-only continuation requires an adapter and adapter.init='random'")
    source = Path(cfg.train.resume_from)
    if not source.is_file() or source.suffix.lower() != ".safetensors":
        raise ValueError("Weights-only continuation needs an adapter .safetensors file")


def validate_new_phase_output(cfg):
    # A fresh phase restarts epoch/step numbering. Avoid overwriting or pruning
    # the original run, including when the source is an intermediate export.
    out_dir = Path(cfg.train.output_dir) / cfg.train.run_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Weights-only continuation requires a new run_name or empty output directory")


def _native_keys(state, expected):
    """Map native or flattened Comfy names using actual model targets, not guesses."""
    aliases = {}
    targets = set()
    for key in expected:
        # Target paths can contain underscores; only split at a known tensor name.
        match = re.match(r'^(.*)\.(lora_[AB]\.|lora_(?:up|down)\.|lokr_|dora_scale|alpha)', key)
        if match:
            targets.add(match.group(1))
    targets |= {re.sub(r'\.proj\.[qkv]$', '.proj.qkv', t) for t in list(targets)
                if re.search(r'\.proj\.[qkv]$', t)}
    for target in targets:
        bare = target.removeprefix('diffusion_model.')
        target_aliases = [target, bare, 'lora_unet_' + bare.replace('.', '_')]
        if bare.startswith('llm_adapter.'):
            target_aliases.append('text_encoders.qwen3_06b.' + bare)
        for alias in target_aliases:
            aliases[alias] = target
    ordered = sorted(aliases, key=len, reverse=True)
    result = {}
    for key, value in state.items():
        # Native paths may contain dots; match longest target first.
        target = next((a for a in ordered if key.startswith(a + '.')), None)
        native = aliases[target] + key[len(target):] if target else key
        if native in result:
            raise ValueError(f"Duplicate adapter tensor after name conversion: {native}")
        result[native] = value
    return result


def _unfuse_for_training(state, expected):
    """Invert our block-diagonal export exactly, without increasing training rank.

    General fused adapters may be loaded if each native projection uses their
    full rank. A block-diagonal export can instead recover its original factors.
    Any other rank reduction is rejected, never approximated with SVD.
    """
    state = dict(state)
    for key in list(state):
        if not re.search(r'\.layers\.\d+\.proj\.qkv\.(lora_down|lora_A)\.weight$', key):
            continue
        down_suffix = '.lora_down.weight' if key.endswith('.lora_down.weight') else '.lora_A.weight'
        up_suffix = '.lora_up.weight' if down_suffix == '.lora_down.weight' else '.lora_B.weight'
        prefix = key.removesuffix('qkv' + down_suffix)
        fused = prefix + 'qkv'
        keys = {fused + s for s in (down_suffix, up_suffix, '.alpha')}
        if {k for k in state if k.startswith(fused + '.')} != keys:
            raise ValueError(f"{fused}: expected complete plain fused LoRA factors")
        if any(k.startswith(prefix + p + '.') for k in state for p in ('q', 'k', 'v')):
            raise ValueError(f"{fused}: ambiguous fused and separated QKV")
        down, up, alpha = (state[fused + s] for s in (down_suffix, up_suffix, '.alpha'))
        native = [prefix + p for p in ('q', 'k', 'v')]
        if not all(t + down_suffix in expected and t + up_suffix in expected for t in native):
            raise ValueError(f"{fused}: QKV targets do not match the configured adapter")
        ranks = [expected[t + down_suffix].shape[0] for t in native]
        rows = [expected[t + up_suffix].shape[0] for t in native]
        if down.ndim != 2 or up.ndim != 2 or up.shape != (sum(rows), down.shape[0]):
            raise ValueError(f"{fused}: invalid fused factor shapes")
        compact = down.shape[0] == sum(ranks)
        if not compact and not all(r == down.shape[0] for r in ranks):
            raise ValueError(f"{fused}: rank mismatch; cannot losslessly reduce this fused adapter")
        row_start = col_start = 0
        for target, rank, nrows in zip(native, ranks, rows):
            part = up[row_start:row_start + nrows]
            if compact:
                if torch.count_nonzero(part[:, :col_start]) or torch.count_nonzero(part[:, col_start + rank:]):
                    raise ValueError(f"{fused}: nonzero off-diagonal factors; cannot recover original rank")
                d = down[col_start:col_start + rank]
                u = part[:, col_start:col_start + rank]
            else:
                d, u = down, part
            state[target + down_suffix] = d.contiguous()
            state[target + up_suffix] = u.contiguous()
            state[target + '.alpha'] = alpha.double() * (rank / down.shape[0])
            row_start += nrows
            col_start += rank
        for k in keys:
            del state[k]
    return state


def _extract_source_hash(info):
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (ValueError, TypeError):
            return info.strip() or None, None
    if isinstance(info, dict):
        name = info.get('name') or info.get('path')
        for key in ('md5', 'sha256'):
            val = info.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip(), name
    return None, None


def load_adapter_weights(model, path, *, source_checkpoint=None):
    """Validate the complete file before copying anything; optimizer/RNG untouched."""
    lycoris = hasattr(model, '_lycoris_config')
    if lycoris:
        from .lycoris import lycoris_state_dict, load_lycoris_state_dict
        expected = lycoris_state_dict(model)
    else:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        expected = {'diffusion_model.' + k: v for k, v in get_peft_model_state_dict(model).items()}
        config = model.peft_config['default']
        alpha = float(getattr(config, 'lora_alpha', getattr(config, 'alpha', 1)))
        for key in list(expected):
            if '.lora_A.' in key or '.lokr_' in key:
                target = key.split('.lora_A.')[0] if '.lora_A.' in key else key.split('.lokr_')[0]
                expected[target + '.alpha'] = torch.tensor(alpha)
    if not expected:
        raise ValueError("No adapters found for weights-only continuation")
    with safe_open(path, framework='pt', device='cpu') as reader:
        metadata = reader.metadata() or {}
    if metadata.get('model') and metadata['model'] != getattr(model, 'model_family', 'mage_flow'):
        raise ValueError("Adapter model family differs from the configured base")

    saved_hash, saved_name = _extract_source_hash(metadata.get('source_checkpoint'))
    current_source = source_checkpoint if source_checkpoint is not None else getattr(model, '_source_checkpoint', None)
    current_hash, current_name = _extract_source_hash(current_source)
    if saved_hash and current_hash and saved_hash != current_hash:
        warnings.warn(
            f"Adapter source_checkpoint hash differs from the current base checkpoint "
            f"(adapter trained on {saved_name or 'unknown'} [{saved_hash[:12]}], "
            f"current base is {current_name or 'unknown'} [{current_hash[:12]}]).",
            UserWarning,
            stacklevel=2,
        )

    saved = json.loads(metadata.get('adapter_config', '{}'))
    saved_is_lycoris = (
        metadata.get('adapter_format') == 'lycoris_lora_native'
        or saved.get('kind') == 'lycoris_lora'
        or 'lycoris_algo' in saved
    )
    saved_is_peft = (
        'peft_type' in saved
        or 'peft_lokr_dense_scale' in metadata
        or saved.get('kind') in ('lora', 'lokr')
    )

    if lycoris:
        if saved_is_peft:
            raise ValueError(
                "Cannot load a PEFT adapter checkpoint into a LyCORIS adapter "
                "(backend/scaling mismatch); match adapter.kind"
            )
        current = model._lycoris_config
        for option in ('kind', 'lycoris_algo'):
            if option in saved and saved[option] != current[option]:
                raise ValueError(f"Adapter {option} differs from the saved configuration")
        if current['lycoris_algo'] == 'lokr':
            saved_rank = saved.get('rank', saved.get('r'))
            if saved_rank is not None and saved_rank != current['rank']:
                raise ValueError("LyCORIS LoKr rank differs from saved configuration; match adapter.rank")
        if current['lycoris_algo'] == 'dora' and saved.get('lycoris_wd_on_output', True) != current['lycoris_wd_on_output']:
            raise ValueError("Adapter DoRA decomposition direction differs from the saved configuration")
    else:
        if saved_is_lycoris:
            raise ValueError(
                "Cannot load a LyCORIS adapter checkpoint into a PEFT adapter "
                "(backend/scaling mismatch); match adapter.kind"
            )
        if getattr(config, 'peft_type', None) == 'LOKR':
            # With full factors the tensor shapes no longer encode r, but PEFT still
            # uses it in alpha/r. Shape validation alone cannot detect a changed rank.
            if saved.get('peft_type') not in (None, 'LOKR'):
                raise ValueError(f"Adapter peft_type {saved.get('peft_type')!r} differs from PEFT LOKR")
            saved_rank = saved.get('r', saved.get('rank'))
            if saved_rank is not None and saved_rank != config.r:
                raise ValueError('PEFT LoKr rank differs from saved configuration; match the saved rank for alpha/r scaling')
            if saved_rank is not None and 'alpha' in saved:
                saved_scale = float(saved['alpha']) / float(saved_rank)
                cur_scale = float(config.alpha) / float(config.r)
                if not math.isclose(saved_scale, cur_scale, rel_tol=1e-6):
                    raise ValueError('PEFT LoKr effective scaling differs from saved configuration; match rank and alpha')
        if saved.get('use_rslora') or saved.get('use_dora') or saved.get('alpha_pattern') or saved.get('rank_pattern'):
            raise ValueError("Weights-only loading does not support external PEFT scaling/rank overrides")
    state = _unfuse_for_training(_native_keys(load_file(path, device='cpu'), expected), expected)
    if set(state) != set(expected):
        missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
        raise ValueError(f"Adapter targets/algorithm mismatch: missing {missing[:4]}, unexpected {extra[:4]}. "
                         "Match adapter kind, components, and MOSS text-refiner / Anima LLM-adapter selection.")
    for key, value in state.items():
        reference = expected[key]
        if value.shape != reference.shape:
            raise ValueError(f"{key}: shape {tuple(value.shape)} != {tuple(reference.shape)}; match adapter rank/algorithm")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{key}: adapter weights must be finite floating-point tensors")
        if key.endswith('.alpha') and not torch.allclose(value.double(), reference.detach().cpu().double(), rtol=1e-6, atol=1e-7):
            raise ValueError(f"{key}: alpha mismatch ({value.item()} vs {reference.item()}); match the saved alpha")
        if not torch.isfinite(value.to(dtype=reference.dtype)).all():
            raise ValueError(f"{key}: values overflow the configured adapter dtype")
    dense_lokr = [
        key for key in state
        if key.endswith('.lokr_w1') and key.removesuffix('.lokr_w1') + '.lokr_w2' in state
    ]
    if 'peft_lokr_dense_scale' in metadata:
        scale = float(metadata['peft_lokr_dense_scale'])
        if (lycoris or getattr(config, 'peft_type', None) != 'LOKR'
                or not math.isfinite(scale) or scale == 0
                or not math.isclose(scale, config.alpha / config.r, rel_tol=1e-6)):
            raise ValueError('Invalid PEFT LoKr dense export scale')
        for key in dense_lokr:
            restored = state[key].float() / scale
            if not torch.isfinite(restored.to(expected[key].dtype)).all():
                raise ValueError(f'{key}: undoing dense export scale overflows adapter dtype')
            state[key] = restored.to(state[key].dtype)
    elif not lycoris and getattr(config, 'peft_type', None) == 'LOKR' and dense_lokr:
        cur_scale = float(config.alpha) / float(config.r)
        if not math.isclose(cur_scale, 1.0, rel_tol=1e-6):
            raise ValueError(
                'Dense LoKr checkpoint lacks peft_lokr_dense_scale metadata and cannot be loaded '
                'with non-unit PEFT alpha/r scaling without distorting adapter strength'
            )
    if lycoris:
        # Do not change alpha: LyCORIS also caches its derived multiplier.
        state.update({k: v for k, v in expected.items() if k.endswith('.alpha')})
        load_lycoris_state_dict(model, state)
    else:
        set_peft_model_state_dict(model, {k.removeprefix('diffusion_model.'): v
                                         for k, v in state.items() if not k.endswith('.alpha')})
    from ..modeling.checkpoint_metadata import checkpoint_identity
    return dict(checkpoint_identity(path), model_type='adapter', source_step=metadata.get('step'), mode='weights',
                optimizer_restored=False, schedule_restarted=True)
