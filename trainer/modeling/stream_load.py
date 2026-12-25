"""Low-RAM streaming tensor assignment for safetensors model loading.

Prevents the 2x CPU RAM spike caused by loading a BF16 checkpoint with ``load_file()``
into a local dict and then calling ``model.to(dtype=torch.float16)`` while the dict
still pins every original BF16 tensor in memory (critical on 12.7 GB Colab T4 VMs).

Also supports optional per-layer streaming quantization (e.g. ``StreamingSDNQQuantizer``)
so frozen storage-only SDNQ models quantize onto the target GPU one layer at a time
without ever holding the full unquantized checkpoint in CPU RAM.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def release_file_page_cache(path: str | Path) -> None:
    """Advise the OS kernel that clean file cache pages for ``path`` can be dropped."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def expected_state_layout(
    model: nn.Module,
) -> tuple[dict[str, tuple[int, ...]], set[str], dict[str, bool]]:
    """Return ``(shapes, buffer_keys, param_requires_grad)`` for ``model.state_dict()``."""
    shapes: dict[str, tuple[int, ...]] = {}
    buffers: set[str] = set()
    req_grad: dict[str, bool] = {}
    for name, param in model.named_parameters():
        shapes[name] = tuple(param.shape)
        req_grad[name] = bool(param.requires_grad)
    for name, buf in model.named_buffers():
        if name in model.state_dict():
            shapes[name] = tuple(buf.shape)
            buffers.add(name)
    return shapes, buffers, req_grad


def assign_streamed_tensor(
    model: nn.Module,
    name: str,
    tensor: torch.Tensor,
    *,
    expected_shape: tuple[int, ...],
    is_buffer: bool,
    requires_grad: bool = True,
    dtype: torch.dtype | None = None,
    quantizer: Any = None,
) -> None:
    """Validate, cast per-tensor to ``dtype``, assign onto ``model``, and optionally quantize."""
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name}: expected shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    if dtype is not None and tensor.is_floating_point() and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)

    if quantizer is not None:
        quantizer.assign_tensor(name, tensor, is_buffer=is_buffer, requires_grad=requires_grad)
        return

    parent_path, _, leaf = name.rpartition(".")
    sub = model.get_submodule(parent_path) if parent_path else model
    if is_buffer:
        sub._buffers[leaf] = tensor
    else:
        setattr(sub, leaf, nn.Parameter(tensor, requires_grad=requires_grad))
