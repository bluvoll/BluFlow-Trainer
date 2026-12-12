"""Initialise `lora_A` from the base weight's own singular directions instead of at random.

Why this exists. Standard LoRA sets `lora_B = 0` and `lora_A` to noise, so `dW = B @ A` is exactly
zero at init -- the model is untouched. The randomness is not in the output, it is in the
*projection*: `lora_A` is a random rank-r slice of a 2048-dimensional input space, and that slice
is the only window the adapter can ever look through. A random r-dimensional subspace of a
2048-dimensional one is nearly orthogonal to any particular structure the model holds, so its
overlap with concept-carrying directions is arbitrary, and the adapter has no way to avoid moving
through them.

Measured context (2026-08-17): concept damage in Mage-Flow is written within the first epoch and is
almost independent of what is being learned -- a LoRA trained on deliberately mismatched captions
forgets *more* than one trained correctly (0.603 vs 0.667). That points at something
content-independent operating at the very start of training, and the random projection is the main
candidate.

This is deliberately NOT PiSSA. PiSSA also subtracts the principal component from the frozen base
(`W_res = W - BA`), which changes the starting model; here `lora_B` stays zero, so every arm starts
from a numerically identical model and the *only* variable is which subspace the adapter reads.

`mode` selects where in the spectrum to sit:

  top     the highest-energy directions -- what PiSSA uses. Note these are the directions shared by
          the most behaviours, so on the evidence above they are a plausible *worst* choice: the
          most damaging component in the model (adaln) is also its most concentrated one.
  mid     the middle of the spectrum.
  bottom  the low-energy tail. If Mage-Flow has slack anywhere -- a subspace an adapter can work in
          without disturbing concept structure -- this is where it should be.
  random  PEFT's own init, untouched. The control.

`lora_A` is rescaled to the Frobenius norm of the random init it replaces. Without that the arms
would differ in effective learning rate as well as in subspace, and the comparison would be
confounded.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import torch
from torch import nn

from .lycoris import dense_weight

MODES = ("random", "top", "mid", "bottom")


def _lora_linears(module: nn.Module):
    """(name, peft LoraLayer) for every adapted Linear carrying a `default` adapter."""
    for name, m in module.named_modules():
        A = getattr(m, "lora_A", None)
        if A is not None and "default" in A and hasattr(m, "base_layer"):
            yield name, m


def _slice_rows(Vh: torch.Tensor, mode: str, r: int) -> torch.Tensor:
    """r rows of Vh (right singular vectors, most significant first) from the chosen band."""
    n = Vh.shape[0]
    if mode == "top":
        return Vh[:r]
    if mode == "bottom":
        return Vh[-r:]
    start = max(0, (n - r) // 2)
    return Vh[start:start + r]


def _logical_weight_shape(base_layer: nn.Module) -> tuple[int, ...]:
    if hasattr(base_layer, "out_features") and hasattr(base_layer, "in_features"):
        return (int(base_layer.out_features), int(base_layer.in_features))
    deq = getattr(base_layer, "sdnq_dequantizer", None)
    if deq is not None and hasattr(deq, "original_shape"):
        return tuple(int(d) for d in deq.original_shape)
    return tuple(int(d) for d in base_layer.weight.shape)


def _hash_tensor(hasher, tag: str, tensor: torch.Tensor | None) -> None:
    hasher.update(tag.encode("utf-8"))
    if tensor is None:
        hasher.update(b":none;")
        return
    cpu = tensor.detach().cpu().contiguous()
    hasher.update(f":{cpu.dtype}:{tuple(cpu.shape)}:".encode("utf-8"))
    if cpu.numel() > 0:
        hasher.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
    hasher.update(b";")


def _layer_cache_identity(
    base_layer: nn.Module, base_fingerprint: str | None = None
) -> tuple[tuple[int, ...], str]:
    """Build a deterministic (logical_shape, content_fingerprint) for a base layer.

    Includes the layer's logical shape, quantization metadata, raw weight storage,
    and optional checkpoint-level fingerprint so different MOSS bases or quantization
    representations never collide in the spectrum cache.
    """
    logical_shape = _logical_weight_shape(base_layer)
    h = hashlib.blake2b(digest_size=16)
    h.update(f"shape={logical_shape};".encode("utf-8"))
    if base_fingerprint:
        h.update(f"base={base_fingerprint};".encode("utf-8"))

    if getattr(base_layer, "_trainer_sdnq_matmul", False):
        h.update(b"repr=frozen_int8;")
        _hash_tensor(h, "w", base_layer.weight)
        _hash_tensor(h, "scale", getattr(base_layer, "_sdnq_scale", None))
        _hash_tensor(h, "rot", getattr(base_layer, "_sdnq_rotation", None))
    elif hasattr(base_layer, "sdnq_dequantizer"):
        deq = base_layer.sdnq_dequantizer
        h.update(
            f"repr=sdnq_linear;dtype={getattr(deq, 'weights_dtype', None)};"
            f"group={getattr(deq, 'group_size', None)};"
            f"had={getattr(deq, 'use_hadamard', None)};".encode("utf-8")
        )
        _hash_tensor(h, "w", base_layer.weight)
        _hash_tensor(h, "scale", getattr(base_layer, "scale", None))
        _hash_tensor(h, "zp", getattr(base_layer, "zero_point", None))
        _hash_tensor(h, "svd_up", getattr(base_layer, "svd_up", None))
        _hash_tensor(h, "svd_down", getattr(base_layer, "svd_down", None))
    elif hasattr(base_layer.weight, "sdnq_dequantizer"):
        w = base_layer.weight
        deq = w.sdnq_dequantizer
        h.update(
            f"repr=sdnq_tensor;dtype={getattr(deq, 'weights_dtype', None)};"
            f"group={getattr(deq, 'group_size', None)};"
            f"had={getattr(deq, 'use_hadamard', None)};".encode("utf-8")
        )
        _hash_tensor(h, "w", getattr(w, "weight", None))
        _hash_tensor(h, "scale", getattr(w, "scale", None))
        _hash_tensor(h, "zp", getattr(w, "zero_point", None))
        _hash_tensor(h, "svd_up", getattr(w, "svd_up", None))
        _hash_tensor(h, "svd_down", getattr(w, "svd_down", None))
    else:
        h.update(b"repr=dense;")
        _hash_tensor(h, "w", base_layer.weight)

    return logical_shape, h.hexdigest()


@torch.no_grad()
def spectrum_init(
    module: nn.Module,
    mode: str,
    cache: str | Path | None = None,
    *,
    base_fingerprint: str | None = None,
) -> int:
    """Overwrite every `lora_A` with base-weight singular directions. Returns layers touched.

    The SVD is the expensive part (a few seconds per layer, ~280 layers), so the three bands are
    computed in one pass and cached together -- only r rows per band survive, a few hundred KB per
    layer rather than the full factor.
    """
    if mode not in MODES:
        raise ValueError(f"adapter.init must be one of {MODES}, got {mode!r}")
    if mode == "random":
        return 0

    if base_fingerprint is None:
        src = getattr(module, "_source_checkpoint", None)
        if isinstance(src, dict):
            base_fingerprint = src.get("md5") or src.get("sha256")
        elif isinstance(src, str):
            base_fingerprint = src

    cache_path = Path(cache) if cache else None
    store: dict[str, torch.Tensor] = {}
    if cache_path is not None and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            store = loaded

    # Adapters are applied before the model reaches its device, so the weights are still on the
    # host here. A CPU SVD of a 2048x8192 mlp weight takes the better part of a minute, and there
    # are ~280 of them -- hours. Push each factorisation to the GPU and bring back only the rows.
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    touched, computed = 0, 0
    for name, m in _lora_linears(module):
        A = m.lora_A["default"].weight
        r = A.shape[0]
        logical_shape, fp = _layer_cache_identity(m.base_layer, base_fingerprint=base_fingerprint)
        shape_tag = "x".join(str(d) for d in logical_shape)
        key = f"{name}|{mode}|{r}|{shape_tag}|{fp}"
        rows = store.get(key)
        valid_cached = (
            isinstance(rows, torch.Tensor)
            and tuple(rows.shape) == tuple(A.shape)
            and bool(torch.isfinite(rows).all())
            and float(rows.float().norm()) > 0.0
        )
        if not valid_cached:
            W = dense_weight(m.base_layer).to(dev, torch.float32)
            if W.ndim != 2 or tuple(W.shape) != logical_shape or W.shape[1] != A.shape[1]:
                raise ValueError(
                    f"spectrum_init expected 2D dense weight {logical_shape} for {name}, "
                    f"got {tuple(W.shape)}"
                )
            if not bool(torch.isfinite(W).all()):
                raise ValueError(f"spectrum_init encountered nonfinite base weight in {name}")
            # `full_matrices=False` gives Vh with min(out, in) rows -- every direction the weight
            # can actually distinguish, which is all the bands need (fall back to full when r > out).
            Vh = torch.linalg.svd(W, full_matrices=(r > min(W.shape)))[2]
            for band in ("top", "mid", "bottom"):
                store[f"{name}|{band}|{r}|{shape_tag}|{fp}"] = _slice_rows(Vh, band, r).cpu()
            rows = store[key]
            computed += 1
            del Vh, W
            if computed % 40 == 0:
                print(f"         svd {computed} layer(s)...", flush=True)
        # Match the norm of the init being replaced, so the arms differ only in subspace.
        rows = rows.to(A.device, torch.float32)
        rows_norm = rows.norm()
        if not torch.isfinite(rows).all() or rows_norm <= 0:
            raise ValueError(f"spectrum_init produced invalid singular rows for {name}")
        A.copy_((rows * (A.detach().float().norm() / rows_norm)).to(A.dtype))
        touched += 1

    if cache_path is not None and computed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=cache_path.parent)
        os.close(fd)
        try:
            torch.save(store, tmp)
            os.replace(tmp, cache_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return touched
