"""Fail before model/cache loading when the selected varlen kernel is unavailable."""

import torch


def _cuda_capability(device) -> tuple[int, int] | None:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(idx)
        return int(major), int(minor)
    except Exception:
        return None


def _cuda_device_name(device) -> str:
    dev = torch.device(device)
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    except Exception:
        return str(dev)


def _probe_varlen(device, dtype):
    from torch.nn.attention.varlen import varlen_attn
    _probe_packed(varlen_attn, device, dtype)


def _probe_flash_varlen(device, dtype):
    from flash_attn import flash_attn_varlen_func
    _probe_packed(flash_attn_varlen_func, device, dtype)


def _probe_flash_attn_3(device, dtype):
    from flash_attn_interface import flash_attn_varlen_func
    _probe_packed(flash_attn_varlen_func, device, dtype)


def _probe_packed(attention, device, dtype):

    # Exercise forward AND backward; importing the Python API does not mean the
    # wheel includes its CUDA kernels (notably on native Windows). No RNG draws.
    with torch.enable_grad(), torch.cuda.device(device):
        q, k, v = [torch.ones(266, 2, 128, device=device, dtype=dtype,
                             requires_grad=True) for _ in range(3)]
        cu = torch.tensor([0, 129, 266], device=device, dtype=torch.int32)
        out = attention(q, k, v, cu, cu, 137, 137)
        if isinstance(out, tuple):
            out = out[0]
        gradients = torch.autograd.grad(out.float().square().mean(), (q, k, v))
        if not all(torch.isfinite(x).all().item() for x in (out, *gradients)):
            raise RuntimeError("varlen forward/backward produced non-finite values")


def check_attention_backend(backend, device, dtype):
    if backend not in ("torch_varlen", "flash_attn_2", "flash_attn_3"):
        return
    device = torch.device(device)
    if device.type == "cuda":
        cap = _cuda_capability(device)
        if cap is not None:
            sm_label = f"SM {cap[0]}.{cap[1]}"
            gpu_name = _cuda_device_name(device)
            if backend in ("torch_varlen", "flash_attn_2") and cap < (8, 0):
                raise RuntimeError(
                    f"train.attention_backend={backend!r} is not supported on {gpu_name} ({sm_label}): "
                    "FlashAttention-2 requires an NVIDIA Ampere or newer GPU (SM 8.0+). "
                    "Set train.attention_backend = 'sdpa' instead "
                    "(resolution packing remains supported with SDPA on Anima and MOSS-Image)."
                )
            if backend == "flash_attn_3" and cap < (9, 0):
                raise RuntimeError(
                    f"train.attention_backend='flash_attn_3' is not supported on {gpu_name} ({sm_label}): "
                    "FlashAttention-3 requires an NVIDIA Hopper or newer GPU (SM 9.0+). "
                    "Set train.attention_backend = 'torch_varlen' (SM 8.0+) or 'sdpa' instead."
                )
    try:
        if device.type != "cuda":
            raise RuntimeError(f"{backend} requires a supported GPU kernel")
        if backend == "flash_attn_3":
            _probe_flash_attn_3(device, dtype)
            print("Flash Attention 3 packed forward/backward check passed.", flush=True)
        elif backend == "flash_attn_2":
            _probe_flash_varlen(device, dtype)
            print("Flash Attention 2 packed forward/backward check passed.", flush=True)
        else:
            _probe_varlen(device, dtype)
    except (ImportError, RuntimeError, NotImplementedError, OSError) as exc:
        if backend == "flash_attn_3":
            raise RuntimeError(
                f"flash_attn_3 packed forward/backward is unavailable with PyTorch {torch.__version__} "
                f"on {device} ({dtype}). Install a Hopper-compatible Flash Attention 3 build "
                "(flash_attn_interface) or select train.attention_backend='torch_varlen' / 'sdpa'. "
                f"Original error: {exc}"
            ) from exc
        if backend == "flash_attn_2":
            raise RuntimeError(
                f"flash_attn_2 packed forward/backward is unavailable with PyTorch {torch.__version__} "
                f"on {device} ({dtype}). Install a Flash Attention 2 wheel matching your OS, Python, "
                "PyTorch and CUDA versions, with kernels for your GPU. Alternatively select "
                "train.attention_backend='sdpa' and disable resolution packing on Windows. "
                f"Original error: {exc}"
            ) from exc
        raise RuntimeError(
            f"torch_varlen forward/backward is unavailable with PyTorch {torch.__version__} "
            f"on {device} ({dtype}). The Python API alone is insufficient: native Windows "
            "wheels may omit the required Flash Attention kernel. Select "
            "train.attention_backend='sdpa' (and disable resolution packing if required "
            "by your model), or use a compatible PyTorch build/Linux/WSL2. "
            "A newer version alone does not guarantee kernel support. "
            f"Original error: {exc}"
        ) from exc
