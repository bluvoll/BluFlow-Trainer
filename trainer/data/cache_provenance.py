"""Content identities for latent caches; independent of machine-specific paths."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

_WINDOWS = os.name == 'nt'


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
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


def vae_identity(model_path, vae_path=None, model_family='auto', flux2_vae=False):
    from ..modeling.loader import resolve_model_family
    family = resolve_model_family(model_path, model_family)
    flux = flux2_vae or family in ('flux3', 'moss_image')
    source = Path(vae_path) if vae_path else Path(model_path) / (
        'vae' if flux else 'vae/diffusion_pytorch_model.safetensors')
    identity = dict(schema=1, layout='128x1xh16xw16', posterior='mean',
                    normalization='flux2-pack2-bn' if flux else 'mage-native',
                    preprocessing='rgb-lanczos-center-v1', storage_dtype='float32')
    if flux:
        identity['encode_dtype'] = 'float32'
    files = []
    if source.is_file():
        files = [source]
    elif source.is_dir():
        single = source / 'diffusion_pytorch_model.safetensors'
        index = source / 'diffusion_pytorch_model.safetensors.index.json'
        if single.is_file():
            files = [single]
        elif index.is_file():
            files = [source / name for name in sorted(set(json.loads(index.read_text())['weight_map'].values()))]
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
