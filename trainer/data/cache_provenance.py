"""Content identities for latent caches; independent of machine-specific paths."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

from ..modeling.stream_load import release_file_page_cache

_WINDOWS = os.name == 'nt'


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    release_file_page_cache(path)
    return h.hexdigest()


_SAFETENSORS_DTYPES = {
    'F32': 'float32',
    'F16': 'float16',
    'BF16': 'bfloat16',
    'F64': 'float64',
    'I8': 'int8',
    'U8': 'uint8',
    'I32': 'int32',
    'I64': 'int64',
}


_ANIMA_VAE_NAME_TOKENS = (
    'qwen_image_vae',
    'qwen-image-vae',
    'wan21',
    'wan2.1',
    'wan_2.1',
    'wan_21',
    'wan_vae',
    'wan-vae',
    'anima_vae',
    'anima-vae',
)

_ANIMA_VAE_CLASSES = ('AutoencoderKLQwenImage', 'AutoencoderKLWan')


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _looks_like_anima_vae_file(path: Path) -> bool:
    name = path.name.lower()
    if any(tok in name for tok in _ANIMA_VAE_NAME_TOKENS):
        return True
    if not path.is_file() or path.suffix.lower() != '.safetensors':
        return False
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework='pt') as f:
            keys = set(f.keys())
            if 'bn.running_mean' in keys:
                return False
            # Single-file Wan2.1 / Qwen-Image VAE (ComfyUI / Forge layout).
            if (
                ('encoder.conv1.weight' in keys and 'encoder.head.0.gamma' in keys)
                or ('vae.encoder.conv1.weight' in keys and 'vae.encoder.head.0.gamma' in keys)
            ):
                return True
            # Diffusers AutoencoderKLQwenImage / AutoencoderKLWan single-file export (5D 3D-conv).
            if 'quant_conv.weight' in keys and 'encoder.conv_in.weight' in keys:
                q_shape = tuple(f.get_slice('quant_conv.weight').get_shape())
                c_shape = tuple(f.get_slice('encoder.conv_in.weight').get_shape())
                if len(q_shape) == 5 and q_shape[:2] == (32, 32) and len(c_shape) == 5:
                    return True
    except Exception:
        return False
    return False


def _looks_like_anima_vae_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    cfg = _read_json_dict(path / 'config.json')
    if cfg is None:
        return False
    if cfg.get('_class_name') in _ANIMA_VAE_CLASSES:
        return True
    return cfg.get('z_dim') == 16 and isinstance(cfg.get('latents_mean'), list)


def _looks_like_anima_model(path: Path) -> bool:
    if path.is_dir():
        idx = _read_json_dict(path / 'model_index.json')
        if idx is not None:
            if idx.get('_class_name') == 'AnimaPipeline':
                return True
            vae_spec = idx.get('vae')
            if isinstance(vae_spec, list) and len(vae_spec) >= 2 and vae_spec[1] in _ANIMA_VAE_CLASSES:
                return True
        t_cfg = _read_json_dict(path / 'transformer' / 'config.json')
        if t_cfg is not None and t_cfg.get('_class_name') == 'CosmosTransformer3DModel':
            return True
        if _looks_like_anima_vae_dir(path / 'vae'):
            return True
        return False
    if path.suffix.lower() == '.safetensors':
        if 'anima' in path.name.lower():
            return True
        if path.is_file():
            try:
                from safetensors import safe_open
                with safe_open(str(path), framework='pt') as f:
                    for key in f.keys():
                        if key.startswith(('net.llm_adapter.', 'llm_adapter.')):
                            return True
            except Exception:
                return False
    return False


def resolve_cache_model_family(model_path=None, vae_path=None, model_family='auto') -> str:
    """Resolve model family for caching/provenance, supporting Anima auto-detection.

    Works independently of whether ``trainer.modeling.loader.resolve_model_family``
    already accepts ``"anima"``.
    """
    if model_family not in (None, 'auto', 'mage_flow', 'flux3', 'moss_image', 'anima'):
        raise ValueError(f'Unsupported model family: {model_family}')
    if model_family not in (None, 'auto'):
        return model_family

    if vae_path:
        vp = Path(vae_path)
        if _looks_like_anima_vae_dir(vp) or _looks_like_anima_vae_file(vp):
            return 'anima'

    if model_path:
        mp = Path(model_path)
        if _looks_like_anima_model(mp):
            return 'anima'
        from ..modeling.loader import resolve_model_family
        return resolve_model_family(mp, 'auto')

    return 'mage_flow'


def vae_identity(model_path, vae_path=None, model_family='auto', flux2_vae=False):
    family = resolve_cache_model_family(model_path, vae_path, model_family)
    if family == 'anima':
        if flux2_vae:
            raise ValueError('Anima uses Wan2.1/Qwen-Image VAE, not FLUX.2 VAE')
        source = None
        if vae_path:
            source = Path(vae_path)
        elif model_path:
            mp = Path(model_path)
            if mp.is_dir():
                source = mp / 'vae'
        identity = dict(
            schema=1,
            layout='16x1xh8xw8',
            posterior='mean',
            normalization='wan21-zdim16',
            preprocessing='rgb-lanczos-center-v1',
            encode_dtype='float32',
            storage_dtype='float32',
        )
    else:
        flux = flux2_vae or family in ('flux3', 'moss_image')
        source = Path(vae_path) if vae_path else Path(model_path) / (
            'vae' if flux else 'vae/diffusion_pytorch_model.safetensors')
        identity = dict(schema=1, layout='128x1xh16xw16', posterior='mean',
                        normalization='flux2-pack2-bn' if flux else 'mage-native',
                        preprocessing='rgb-lanczos-center-v1', storage_dtype='float32')
        if flux:
            identity['encode_dtype'] = 'float32'
    files = []
    if source is not None and source.is_file():
        files = [source]
    elif source is not None and source.is_dir():
        single = source / 'diffusion_pytorch_model.safetensors'
        index = source / 'diffusion_pytorch_model.safetensors.index.json'
        if single.is_file():
            files = [single]
        elif index.is_file():
            files = [source / name for name in sorted(set(json.loads(index.read_text())['weight_map'].values()))]
        elif family == 'anima' and (source / 'qwen_image_vae.safetensors').is_file():
            files = [source / 'qwen_image_vae.safetensors']
        if files and (source / 'config.json').is_file():
            files.append(source / 'config.json')
    if files and all(p.is_file() for p in files):
        # Content rather than absolute path: moving a checkpoint does not invalidate it.
        hashes = sorted(file_sha256(p) for p in files)
        identity['vae_sha256'] = hashes[0] if len(hashes) == 1 else hashlib.sha256(''.join(hashes).encode()).hexdigest()
    return identity


def _read_cache_header(path):
    from safetensors import safe_open
    with safe_open(path, framework='pt') as f:
        meta = f.metadata() or {}
        stored_dtype = None
        if 'latents' in f.keys():
            raw_dtype = f.get_slice('latents').get_dtype()
            stored_dtype = _SAFETENSORS_DTYPES.get(raw_dtype, raw_dtype)
    return meta, stored_dtype


def validate_cache(path, expected=None, policy='warn', source=None, *, source_sha256=None):
    """Known mismatches always fail unless explicitly disabled; legacy caches can warn."""
    if policy not in ('warn', 'strict', 'off'):
        raise ValueError('cache_validation must be warn, strict or off')
    if policy == 'off':
        return None
    meta, stored_dtype = _read_cache_header(path)
    if expected and expected.get('storage_dtype') and stored_dtype is not None:
        if stored_dtype != expected['storage_dtype']:
            raise ValueError(
                f"{path}: latent cache storage_dtype mismatch (stored {stored_dtype}, expected {expected['storage_dtype']}); "
                'rebuild with --overwrite using the intended VAE'
            )
    raw = meta.get('cache_provenance')
    actual = json.loads(raw) if raw else None
    if actual is not None and expected:
        for key, value in expected.items():
            if key in actual and actual[key] != value:
                raise ValueError(f'{path}: latent cache {key} mismatch; rebuild with --overwrite using the intended VAE')
    missing_source_hash = False
    if source is not None or source_sha256 is not None:
        if meta.get('source_sha256'):
            actual_source_sha = source_sha256 if source_sha256 is not None else file_sha256(source)
            if actual_source_sha != meta['source_sha256']:
                raise ValueError(f'{path}: source image content changed; rebuild with --overwrite')
        else:
            missing_source_hash = True
    unknown = (actual is None or not actual.get('vae_sha256') or
               missing_source_hash or
               (expected is not None and not expected.get('vae_sha256')) or
               (expected is not None and any(k not in actual for k in expected)))
    if unknown:
        message = 'Latent cache provenance is unverified (legacy cache or unavailable VAE). Re-cache to verify its identity.'
        if policy == 'strict':
            raise ValueError(f'{path}: {message}')
        warnings.warn(message, UserWarning, stacklevel=2)
    return actual


def validate_dataset_caches(dataset, train, policy='warn'):
    if policy == 'off' or not dataset.require_cache:
        return
    expected = vae_identity(train.model_path, train.vae_path, train.model_family, train.flux2_vae)
    identities = set()
    latent_sources: dict[Path, Path | None] = {}
    for e in dataset.entries:
        lp = Path(e.latent_path)
        raw_src = getattr(e, 'path', None)
        src = None
        if raw_src is not None:
            sp = Path(raw_src)
            if sp != lp and sp.is_file():
                src = sp
        if lp in latent_sources:
            prev = latent_sources[lp]
            if prev is not None and src is not None and prev.resolve() != src.resolve():
                raise ValueError(
                    f'{lp}: multiple source images map to the same latent cache ({prev.name}, {src.name})'
                )
            if prev is None and src is not None:
                latent_sources[lp] = src
        else:
            latent_sources[lp] = src

    source_hashes: dict[Path, str] = {}
    for path in sorted(latent_sources):
        src = latent_sources[path]
        sha = None
        if src is not None:
            resolved_src = src.resolve()
            sha = source_hashes.get(resolved_src)
            if sha is None:
                sha = file_sha256(resolved_src)
                source_hashes[resolved_src] = sha
        actual = validate_cache(path, expected, policy, source=src, source_sha256=sha)
        if actual and actual.get('vae_sha256'):
            identities.add(actual['vae_sha256'])
    if len(identities) > 1:
        raise ValueError('Dataset mixes latent caches from different VAEs; rebuild with one VAE or explicitly disable cache validation')


def _replace_cache(temporary, path):
    # Windows readers/scanners can briefly deny rename/delete sharing. Never
    # remove the destination first: a failed replacement must keep the old cache.
    delays = (0.05, 0.1, 0.2, 0.4, 0.8)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as exc:
            if (not _WINDOWS or getattr(exc, 'winerror', None) not in (None, 5, 32, 33)
                    or attempt == len(delays)):
                raise
            time.sleep(delays[attempt])


def atomic_save(tensors, path, metadata):
    """Publish one latent atomically, keeping the temporary file open while writing."""
    from safetensors.torch import save
    path = Path(path)
    # A latent is small; serialize it to bytes so we can use mkstemp's existing
    # handle instead of closing and reopening its path through the Rust writer.
    payload = save(tensors, metadata=metadata)
    temporary = None
    try:
        fd, temporary = tempfile.mkstemp(prefix='.bluflow-latent-', suffix='.tmp', dir=path.parent)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
        _replace_cache(temporary, path)
    except OSError as exc:
        raise OSError(exc.errno,
                      f'Could not write latent cache {path}: {exc}. '
                      'Check folder permissions, read-only files, and applications locking this path. '
                      'Completed caches can be reused by rerunning without overwrite.', str(path)) from exc
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                # A cleanup failure must not hide the actual write/rename error.
                # A leftover .tmp is not a usable cache and will not be loaded.
                pass
