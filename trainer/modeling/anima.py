"""Native high-performance PyTorch implementation of Anima (Cosmos-Predict2 DiT + LLMAdapter).

Matches Forge Neo (``backend/nn/anima.py``) and ComfyUI bit-for-bit in mathematics
while executing flat ``(B, L, D)`` / packed ``(N, D)`` blocks with zero ``einops``
5D<->3D copies, compact cached 3D VideoRoPE ``(cos, sin)`` tables, exact zero-pad
cross-attention folding to 512 tokens, optional SM89+ Triton kernels via
``trainer.training.anima_kernels``, regional ``torch.compile``, gradient
checkpointing, and activation offload.

All module names match single-file Anima checkpoints (after stripping ``net.``) so
PEFT / LyCORIS adapters export cleanly under ``diffusion_model.`` for Forge Neo
and ComfyUI.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from trainer.training.activation_offload import (
    checkpoint_with_offload,
    configure_activation_offload,
)

try:
    from trainer.training.anima_kernels import (
        anima_adaln_layernorm,
        anima_flash_cross_attn,
        anima_kernels_enabled,
        anima_qk_rmsnorm,
        anima_qk_rmsnorm_rope3d,
        anima_res_gate,
        warmup_anima_kernels_cache,
    )
    _HAS_ANIMA_KERNELS = True
except ImportError:
    _HAS_ANIMA_KERNELS = False

    def anima_kernels_enabled(_device: torch.device) -> bool:
        return False

    def warmup_anima_kernels_cache(_device: torch.device) -> None:
        return None

    def anima_flash_cross_attn(*_args, **_kwargs):
        raise RuntimeError("trainer.training.anima_kernels is not available")

    def anima_qk_rmsnorm_rope3d(*_args, **_kwargs):
        raise RuntimeError("trainer.training.anima_kernels is not available")

    def anima_qk_rmsnorm(*_args, **_kwargs):
        raise RuntimeError("trainer.training.anima_kernels is not available")

    def anima_adaln_layernorm(*_args, **_kwargs):
        raise RuntimeError("trainer.training.anima_kernels is not available")

    def anima_res_gate(*_args, **_kwargs):
        raise RuntimeError("trainer.training.anima_kernels is not available")


# ============================================================================
# Reference / Fallback Primitives (exact Forge Neo mathematics)
# ============================================================================


def _pad_to_patch_size(
    img: torch.Tensor,
    patch_size: tuple[int, int, int],
    padding_mode: str = "circular",
) -> torch.Tensor:
    pad_t = (patch_size[0] - img.shape[2] % patch_size[0]) % patch_size[0]
    pad_h = (patch_size[1] - img.shape[3] % patch_size[1]) % patch_size[1]
    pad_w = (patch_size[2] - img.shape[4] % patch_size[2]) % patch_size[2]
    if pad_t == 0 and pad_h == 0 and pad_w == 0:
        return img
    if padding_mode == "circular" and (torch.jit.is_tracing() or torch.jit.is_scripting()):
        padding_mode = "reflect"
    return F.pad(img, (0, pad_w, 0, pad_h, 0, pad_t), mode=padding_mode)


def _apply_split_half_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply split-half RoPE matching Forge Neo ``ck.rms_rope_split_half``.

    Args:
        x: ``(B, S, H, D)`` or ``(N, H, D)``.
        cos, sin: ``(S, D // 2)`` or ``(N, D // 2)`` or ``(B, S, D // 2)`` FP32.
    """
    orig_dtype = x.dtype
    xf = x.to(cos.dtype) if torch.promote_types(x.dtype, cos.dtype) != cos.dtype else x
    # Expand cos/sin to broadcast against (..., H, D//2).
    if x.ndim == 4:
        if cos.ndim == 2:
            c = cos.unsqueeze(0).unsqueeze(2)
            s = sin.unsqueeze(0).unsqueeze(2)
        else:
            c = cos.unsqueeze(2)
            s = sin.unsqueeze(2)
    else:
        # (N, H, D)
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat((out1, out2), dim=-1).to(orig_dtype)


def _torch_adaln_layernorm(
    x: torch.Tensor,
    layer_norm: nn.LayerNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
    sample_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    normed = layer_norm(x)
    if sample_ids is not None:
        shift = shift.index_select(0, sample_ids)
        scale = scale.index_select(0, sample_ids)
    return torch.addcmul(shift, normed, 1.0 + scale)


def _torch_res_gate(
    x: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor,
    sample_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    if sample_ids is not None:
        gate = gate.index_select(0, sample_ids)
    return torch.addcmul(x, gate, out)


def _module_has_additive_bias(module: nn.Module) -> bool:
    """Return True if a Linear (or PEFT/LyCORIS-wrapped Linear) has any additive bias."""
    if getattr(module, "bias", None) is not None:
        return True
    base = getattr(module, "base_layer", None)
    if base is not None and getattr(base, "bias", None) is not None:
        return True
    # Check any adapter sub-modules (e.g. lora_B with bias).
    for name, sub in module.named_modules():
        if sub is module or sub is base:
            continue
        if getattr(sub, "bias", None) is not None:
            return True
    return False


def _sdpa_zero_pad_folded_single(
    q_1hld: torch.Tensor,
    k_1hsd: torch.Tensor,
    v_1hsd: torch.Tensor,
    pad_count: int,
) -> torch.Tensor:
    """Exact PyTorch SDPA equivalent to appending ``pad_count`` zero-KV tokens.

    Appends a single zero token ``(k=0, v=0)`` with additive logit bias
    ``log(pad_count)``, which contributes ``pad_count * exp(0) = pad_count`` to
    the softmax denominator and ``0`` to the numerator -- mathematically identical
    to ``pad_count`` zero-padded tokens at ``O(L_real + 1)`` cost.

    Pads the extended K/V sequence length and ``attn_bias`` to a multiple of 8
    with ``-inf`` tail bias slots so PyTorch's MemEfficient SDPA kernel stays
    aligned on SM 7.5+ instead of falling back to slow ``O(N^2)`` Math SDPA.
    """
    if pad_count <= 0:
        return F.scaled_dot_product_attention(q_1hld, k_1hsd, v_1hsd)
    b, h, s, d = k_1hsd.shape
    s_aligned = ((s + 8) // 8) * 8
    pad_slots = s_aligned - s
    zeros = k_1hsd.new_zeros((b, h, pad_slots, d))
    k_ext = torch.cat((k_1hsd, zeros), dim=2)
    v_ext = torch.cat((v_1hsd, zeros), dim=2)
    attn_bias = q_1hld.new_zeros((1, 1, 1, s_aligned))
    attn_bias[..., s] = math.log(float(pad_count))
    if pad_slots > 1:
        attn_bias[..., s + 1 :] = float("-inf")
    return F.scaled_dot_product_attention(q_1hld, k_ext, v_ext, attn_mask=attn_bias)


def _sdpa_zero_pad_folded_batched(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    pad_counts: torch.Tensor,
) -> torch.Tensor:
    """Tensor-driven, 8-aligned zero-pad folded SDPA (avoids Dynamo recompiles per caption length)."""
    b, h, s, d = k_bhsd.shape
    s_aligned = ((s + 8) // 8) * 8
    pad_slots = s_aligned - s
    zeros = k_bhsd.new_zeros((b, h, pad_slots, d))
    k_ext = torch.cat((k_bhsd, zeros), dim=2)
    v_ext = torch.cat((v_bhsd, zeros), dim=2)

    neg_inf = float("-inf")
    pc = pad_counts.to(device=q_bhsd.device)
    pad_f = pc.to(dtype=torch.float32)
    summary_bias = torch.where(
        pc > 0,
        torch.log(pad_f.clamp(min=1.0)),
        torch.full_like(pad_f, neg_inf),
    ).to(dtype=q_bhsd.dtype).view(b, 1, 1, 1)
    pos = torch.arange(s_aligned, device=q_bhsd.device).view(1, 1, 1, s_aligned)
    attn_bias = torch.where(
        pos < s,
        q_bhsd.new_zeros(()),
        torch.where(pos == s, summary_bias, q_bhsd.new_full((), neg_inf)),
    )
    return F.scaled_dot_product_attention(q_bhsd, k_ext, v_ext, attn_mask=attn_bias)


def _torch_cross_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    kv_packed: bool,
    q_packed: bool,
    q_lengths: tuple[int, ...],
    kv_lengths: tuple[int, ...],
    pad_counts_tuple: tuple[int, ...] | None,
    pad_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch cross-attention supporting batched, packed, and zero-pad folding."""
    if not q_packed and not kv_packed:
        # Batched Q (B, L_q, H, D) and batched K,V (B, S_kv, H, D).
        b, l_q, h, d = q.shape
        q_bhsd = q.transpose(1, 2)
        k_bhsd = k.transpose(1, 2)
        v_bhsd = v.transpose(1, 2)
        if pad_counts is not None:
            out = _sdpa_zero_pad_folded_batched(q_bhsd, k_bhsd, v_bhsd, pad_counts)
            return out.transpose(1, 2).reshape(b, l_q, h * d)
        if pad_counts_tuple is None or all(p == 0 for p in pad_counts_tuple):
            out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd)
            return out.transpose(1, 2).reshape(b, l_q, h * d)
        # Uniform pad_count across batch -> single batched SDPA with 1 summary zero token.
        if len(set(pad_counts_tuple)) == 1:
            p0 = pad_counts_tuple[0]
            out = _sdpa_zero_pad_folded_single(q_bhsd, k_bhsd, v_bhsd, p0)
            return out.transpose(1, 2).reshape(b, l_q, h * d)
        # Per-sample pad_counts with equal S_kv -> single batched 8-aligned SDPA with per-sample bias.
        s = k_bhsd.shape[2]
        s_aligned = ((s + 8) // 8) * 8
        pad_slots = s_aligned - s
        zeros = k_bhsd.new_zeros((b, h, pad_slots, d))
        k_ext = torch.cat((k_bhsd, zeros), dim=2)
        v_ext = torch.cat((v_bhsd, zeros), dim=2)
        attn_bias = q_bhsd.new_zeros((b, 1, 1, s_aligned))
        for idx, p in enumerate(pad_counts_tuple):
            attn_bias[idx, 0, 0, s] = math.log(float(p)) if p > 0 else float("-inf")
        if pad_slots > 1:
            attn_bias[..., s + 1 :] = float("-inf")
        out = F.scaled_dot_product_attention(q_bhsd, k_ext, v_ext, attn_mask=attn_bias)
        return out.transpose(1, 2).reshape(b, l_q, h * d)

    # Variable-length KV (and/or variable-length Q): run per-sample exact SDPA.
    if q_packed:
        q_parts = q.split(q_lengths, dim=0)
    else:
        q_parts = [q[i] for i in range(q.shape[0])]
    if kv_packed:
        k_parts = k.split(kv_lengths, dim=0)
        v_parts = v.split(kv_lengths, dim=0)
    else:
        k_parts = [k[i] for i in range(k.shape[0])]
        v_parts = [v[i] for i in range(v.shape[0])]

    outs = []
    if pad_counts is not None:
        for idx, (qi, ki, vi) in enumerate(zip(q_parts, k_parts, v_parts)):
            qh = qi.transpose(0, 1).unsqueeze(0)
            kh = ki.transpose(0, 1).unsqueeze(0)
            vh = vi.transpose(0, 1).unsqueeze(0)
            oi = _sdpa_zero_pad_folded_batched(qh, kh, vh, pad_counts[idx : idx + 1])
            outs.append(oi.squeeze(0).transpose(0, 1).reshape(qi.shape[0], -1))
    else:
        pads = pad_counts_tuple if pad_counts_tuple is not None else (0,) * len(q_parts)
        for qi, ki, vi, pi in zip(q_parts, k_parts, v_parts, pads):
            # qi: (Lq_i, H, D), ki/vi: (Lkv_i, H, D)
            qh = qi.transpose(0, 1).unsqueeze(0)
            kh = ki.transpose(0, 1).unsqueeze(0)
            vh = vi.transpose(0, 1).unsqueeze(0)
            oi = _sdpa_zero_pad_folded_single(qh, kh, vh, pi)
            outs.append(oi.squeeze(0).transpose(0, 1).reshape(qi.shape[0], -1))

    if q_packed:
        return torch.cat(outs, dim=0)
    return torch.stack(outs, dim=0)


def _run_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_packed: bool,
    backend: str,
    q_lengths: tuple[int, ...],
    cu_q: torch.Tensor | None,
    max_q: int,
) -> torch.Tensor:
    """Self-attention over batched ``(B, L, H, D)`` or packed ``(N, H, D)`` Q/K/V."""
    if not q_packed:
        b, l_q, h, d = q.shape
        if backend == "flash_attn_2":
            from flash_attn import flash_attn_func

            out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
            return out.reshape(b, l_q, h * d)
        if backend == "torch_varlen" and cu_q is not None:
            from torch.nn.attention.varlen import varlen_attn

            qf = q.reshape(b * l_q, h, d).contiguous()
            kf = k.reshape(b * l_q, h, d).contiguous()
            vf = v.reshape(b * l_q, h, d).contiguous()
            out = varlen_attn(qf, kf, vf, cu_q, cu_q, max_q, max_q)
            return out.reshape(b, l_q, h * d)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).reshape(b, l_q, h * d)

    # Packed (N, H, D)
    n, h, d = q.shape
    if backend == "flash_attn_2":
        from flash_attn import flash_attn_varlen_func

        out = flash_attn_varlen_func(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu_q,
            cu_q,
            max_q,
            max_q,
            dropout_p=0.0,
            causal=False,
        )
        return out.reshape(n, h * d)
    if backend == "torch_varlen":
        from torch.nn.attention.varlen import varlen_attn

        out = varlen_attn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu_q,
            cu_q,
            max_q,
            max_q,
        )
        return out.reshape(n, h * d)
    # SDPA packed fallback: split per sample.
    outs = []
    for qi, ki, vi in zip(
        q.split(q_lengths, dim=0), k.split(q_lengths, dim=0), v.split(q_lengths, dim=0)
    ):
        oi = F.scaled_dot_product_attention(
            qi.transpose(0, 1).unsqueeze(0),
            ki.transpose(0, 1).unsqueeze(0),
            vi.transpose(0, 1).unsqueeze(0),
        )
        outs.append(oi.squeeze(0).transpose(0, 1).reshape(qi.shape[0], h * d))
    return torch.cat(outs, dim=0)


# ============================================================================
# DiT Components (exact native checkpoint naming)
# ============================================================================


class VideoRopePosition3DEmb(nn.Module):
    """3D VideoRoPE matching Forge Neo ``backend/nn/anima.py`` bit-for-bit.

    Stores compact ``(L, head_dim // 2)`` FP32 ``(cos, sin)`` tables cached by
    ``(T, H, W, device)`` instead of allocating ``(L, 64, 2, 2)`` matrices.
    """

    def __init__(
        self,
        head_dim: int,
        h_extrapolation_ratio: float,
        w_extrapolation_ratio: float,
        t_extrapolation_ratio: float,
        max_cache_entries: int = 64,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.dim_h = head_dim // 6 * 2
        self.dim_w = self.dim_h
        self.dim_t = head_dim - 2 * self.dim_h
        if head_dim != self.dim_h + self.dim_w + self.dim_t:
            raise ValueError(f"Invalid VideoRoPE head_dim={head_dim}")

        self.h_extrapolation_ratio = float(h_extrapolation_ratio)
        self.w_extrapolation_ratio = float(w_extrapolation_ratio)
        self.t_extrapolation_ratio = float(t_extrapolation_ratio)

        self.h_ntk_factor = self.h_extrapolation_ratio ** (self.dim_h / (self.dim_h - 2))
        self.w_ntk_factor = self.w_extrapolation_ratio ** (self.dim_w / (self.dim_w - 2))
        self.t_ntk_factor = self.t_extrapolation_ratio ** (self.dim_t / (self.dim_t - 2))

        self._max_cache_entries = max_cache_entries
        self._cache: OrderedDict[tuple[int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

        self.register_buffer("dim_spatial_range", self._default_spatial_range(torch.device("cpu")), persistent=False)
        self.register_buffer("dim_temporal_range", self._default_temporal_range(torch.device("cpu")), persistent=False)

    def _default_spatial_range(self, device: torch.device) -> torch.Tensor:
        return (
            torch.arange(0, self.dim_h, 2, device="cpu")[: (self.dim_h // 2)].float()
            / self.dim_h
        ).to(device)

    def _default_temporal_range(self, device: torch.device) -> torch.Tensor:
        return (
            torch.arange(0, self.dim_t, 2, device="cpu")[: (self.dim_t // 2)].float()
            / self.dim_t
        ).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        dev = self.dim_spatial_range.device
        if dev.type != "meta":
            self.dim_spatial_range = self._default_spatial_range(dev)
            self.dim_temporal_range = self._default_temporal_range(dev)
        self._cache.clear()
        return self

    def get_cos_sin(self, t_len: int, h_len: int, w_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(t_len), int(h_len), int(w_len), device)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        # Re-guard against meta/bf16 replacement.
        if self.dim_spatial_range.device.type == "meta" or self.dim_spatial_range.dtype != torch.float32:
            spatial_range = self._default_spatial_range(device)
            temporal_range = self._default_temporal_range(device)
        else:
            spatial_range = self.dim_spatial_range
            temporal_range = self.dim_temporal_range

        h_theta = 10000.0 * self.h_ntk_factor
        w_theta = 10000.0 * self.w_ntk_factor
        t_theta = 10000.0 * self.t_ntk_factor

        # Exact Forge Neo precision: float16 exponent range (backend/nn/anima.py lines 74-76).
        h_spatial_freqs = 1.0 / (h_theta ** spatial_range.to(dtype=torch.float16, device=device))
        w_spatial_freqs = 1.0 / (w_theta ** spatial_range.to(dtype=torch.float16, device=device))
        temporal_freqs = 1.0 / (t_theta ** temporal_range.to(dtype=torch.float16, device=device))

        seq = torch.arange(max(h_len, w_len, t_len), dtype=torch.float32, device=device)
        half_emb_h = torch.outer(seq[:h_len], h_spatial_freqs)
        half_emb_w = torch.outer(seq[:w_len], w_spatial_freqs)
        half_emb_t = torch.outer(seq[:t_len], temporal_freqs)

        cos_t, sin_t = torch.cos(half_emb_t), torch.sin(half_emb_t)
        cos_h, sin_h = torch.cos(half_emb_h), torch.sin(half_emb_h)
        cos_w, sin_w = torch.cos(half_emb_w), torch.sin(half_emb_w)

        cos = (
            torch.cat(
                (
                    cos_t[:, None, None, :].expand(t_len, h_len, w_len, -1),
                    cos_h[None, :, None, :].expand(t_len, h_len, w_len, -1),
                    cos_w[None, None, :, :].expand(t_len, h_len, w_len, -1),
                ),
                dim=-1,
            )
            .reshape(t_len * h_len * w_len, -1)
            .float()
            .contiguous()
        )
        sin = (
            torch.cat(
                (
                    sin_t[:, None, None, :].expand(t_len, h_len, w_len, -1),
                    sin_h[None, :, None, :].expand(t_len, h_len, w_len, -1),
                    sin_w[None, None, :, :].expand(t_len, h_len, w_len, -1),
                ),
                dim=-1,
            )
            .reshape(t_len * h_len * w_len, -1)
            .float()
            .contiguous()
        )

        # Do not pollute cache with fake/tracing tensors under torch.compile.
        if not torch.compiler.is_compiling():
            self._cache[key] = (cos, sin)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
        return cos, sin

    def forward(self, t_len: int, h_len: int, w_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_cos_sin(t_len, h_len, w_len, device)


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


class SelfCrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        n_heads: int = 16,
        head_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.is_SelfAttn = context_dim is None
        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim
        self.context_dim = context_dim or query_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.v_norm = nn.Identity()

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()

    def can_fold_zero_pad(self) -> bool:
        return not _module_has_additive_bias(self.k_proj) and not _module_has_additive_bias(self.v_proj)

    def forward_self(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        q_packed: bool,
        backend: str,
        q_lengths: tuple[int, ...],
        cu_q: torch.Tensor | None,
        max_q: int,
        use_kernels: bool,
    ) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        prefix = x.shape[:-1]
        q = q.reshape(*prefix, self.n_heads, self.head_dim)
        k = k.reshape(*prefix, self.n_heads, self.head_dim)
        v = v.reshape(*prefix, self.n_heads, self.head_dim)

        if use_kernels:
            q, k = anima_qk_rmsnorm_rope3d(
                q, k, cos, sin, self.q_norm.weight, self.k_norm.weight, eps=self.q_norm.eps
            )
        else:
            q = _apply_split_half_rope(self.q_norm(q), cos, sin)
            k = _apply_split_half_rope(self.k_norm(k), cos, sin)
        v = self.v_norm(v)

        attn_out = _run_self_attention(
            q,
            k,
            v,
            q_packed=q_packed,
            backend=backend,
            q_lengths=q_lengths,
            cu_q=cu_q,
            max_q=max_q,
        )
        return self.output_dropout(self.output_proj(attn_out))

    def forward_cross(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        *,
        q_packed: bool,
        kv_packed: bool,
        q_lengths: tuple[int, ...],
        kv_lengths: tuple[int, ...],
        cu_q: torch.Tensor | None,
        max_q: int,
        cu_kv: torch.Tensor | None,
        max_kv: int,
        pad_counts: torch.Tensor | None,
        pad_counts_tuple: tuple[int, ...] | None,
        use_kernels: bool,
    ) -> torch.Tensor:
        q = self.q_proj(x).reshape(*x.shape[:-1], self.n_heads, self.head_dim)

        # If an adapter introduced an additive bias to k_proj or v_proj, zero-pad
        # folding is no longer exact because f(0) != 0; physically zero-pad instead.
        # Check can_fold_zero_pad() first so Dynamo does not guard on pad_counts_tuple
        # in the common bias-free path.
        if (
            not self.can_fold_zero_pad()
            and pad_counts_tuple is not None
            and any(p > 0 for p in pad_counts_tuple)
        ):
            return self._forward_cross_physical_pad(
                q,
                context,
                q_packed=q_packed,
                kv_packed=kv_packed,
                q_lengths=q_lengths,
                kv_lengths=kv_lengths,
                pad_counts_tuple=pad_counts_tuple,
            )

        k = self.k_proj(context).reshape(*context.shape[:-1], self.n_heads, self.head_dim)
        v = self.v_proj(context).reshape(*context.shape[:-1], self.n_heads, self.head_dim)

        if use_kernels:
            q, k = anima_qk_rmsnorm(
                q, k, self.q_norm.weight, self.k_norm.weight, eps=self.q_norm.eps
            )
            v = self.v_norm(v)
            if not q_packed and kv_packed:
                b, l_q, h, d = q.shape
                out = anima_flash_cross_attn(
                    q.reshape(b * l_q, h, d),
                    k,
                    v,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_kv=cu_kv,
                    max_seqlen_q=max_q,
                    max_seqlen_kv=max_kv,
                    pad_counts=pad_counts,
                )
                attn_out = out.reshape(b, l_q, h * d)
            elif q_packed:
                out = anima_flash_cross_attn(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_kv=cu_kv,
                    max_seqlen_q=max_q,
                    max_seqlen_kv=max_kv,
                    pad_counts=pad_counts,
                )
                attn_out = out.reshape(x.shape[0], self.n_heads * self.head_dim)
            else:
                out = anima_flash_cross_attn(q, k, v, pad_counts=pad_counts)
                attn_out = out.reshape(x.shape[0], x.shape[1], self.n_heads * self.head_dim)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
            v = self.v_norm(v)
            attn_out = _torch_cross_attn(
                q,
                k,
                v,
                kv_packed=kv_packed,
                q_packed=q_packed,
                q_lengths=q_lengths,
                kv_lengths=kv_lengths,
                pad_counts_tuple=pad_counts_tuple,
                pad_counts=pad_counts,
            )

        return self.output_dropout(self.output_proj(attn_out))

    def _forward_cross_physical_pad(
        self,
        q: torch.Tensor,
        context: torch.Tensor,
        *,
        q_packed: bool,
        kv_packed: bool,
        q_lengths: tuple[int, ...],
        kv_lengths: tuple[int, ...],
        pad_counts_tuple: tuple[int, ...],
    ) -> torch.Tensor:
        q = self.q_norm(q)
        q_parts = q.split(q_lengths, dim=0) if q_packed else [q[i] for i in range(q.shape[0])]
        ctx_parts = (
            context.split(kv_lengths, dim=0)
            if kv_packed
            else [context[i] for i in range(context.shape[0])]
        )
        outs = []
        for qi, ci, pi in zip(q_parts, ctx_parts, pad_counts_tuple):
            if pi > 0:
                ci = F.pad(ci, (0, 0, 0, pi))
            ki = self.k_norm(self.k_proj(ci).reshape(ci.shape[0], self.n_heads, self.head_dim))
            vi = self.v_norm(self.v_proj(ci).reshape(ci.shape[0], self.n_heads, self.head_dim))
            oi = F.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0),
                ki.transpose(0, 1).unsqueeze(0),
                vi.transpose(0, 1).unsqueeze(0),
            )
            outs.append(oi.squeeze(0).transpose(0, 1).reshape(qi.shape[0], -1))
        attn_out = torch.cat(outs, dim=0) if q_packed else torch.stack(outs, dim=0)
        return self.output_dropout(self.output_proj(attn_out))


class Timesteps(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_b_t: torch.Tensor) -> torch.Tensor:
        if timesteps_b_t.ndim != 2:
            raise ValueError(f"Expected 2D timesteps (B, T), got shape {tuple(timesteps_b_t.shape)}")
        b, t = timesteps_b_t.shape
        timesteps = timesteps_b_t.flatten().float()
        half_dim = self.num_channels // 2
        exponent = (
            -math.log(10000.0)
            * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
            / float(half_dim)
        )
        emb = timesteps[:, None] * torch.exp(exponent)[None, :]
        emb = torch.cat((torch.cos(emb), torch.sin(emb)), dim=-1)
        return emb.reshape(b, t, self.num_channels)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        return sample, emb


class _PatchRearrange(nn.Module):
    """Pure-PyTorch equivalent of ``Rearrange('b c (t r) (h m) (w n) -> b (t h w) (c r m n)')``."""

    def __init__(self, spatial_patch_size: int, temporal_patch_size: int):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        pt = self.temporal_patch_size
        ps = self.spatial_patch_size
        tp, hp, wp = t // pt, h // ps, w // ps
        return (
            x.reshape(b, c, tp, pt, hp, ps, wp, ps)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, tp * hp * wp, c * pt * ps * ps)
        )


class PatchEmbed(nn.Module):
    def __init__(
        self,
        spatial_patch_size: int,
        temporal_patch_size: int,
        in_channels: int = 17,
        out_channels: int = 2048,
    ):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size
        # Keep nn.Sequential so checkpoint key is exact `x_embedder.proj.1.weight`.
        self.proj = nn.Sequential(
            _PatchRearrange(spatial_patch_size, temporal_patch_size),
            nn.Linear(self.dim, out_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"PatchEmbed expects 5D (B,C,T,H,W), got {tuple(x.shape)}")
        _, _, t, h, w = x.shape
        if h % self.spatial_patch_size or w % self.spatial_patch_size or t % self.temporal_patch_size:
            raise ValueError(f"Input shape {(t, h, w)} is not divisible by patch size")
        return self.proj(x)


class FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        spatial_patch_size: int,
        temporal_patch_size: int,
        out_channels: int,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size,
            spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels,
            bias=False,
        )
        self.hidden_size = hidden_size
        self.n_adaln_chunks = 2
        self.adaln_lora_dim = adaln_lora_dim
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, self.n_adaln_chunks * hidden_size, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        adaln_lora: torch.Tensor,
        *,
        sample_ids: torch.Tensor | None = None,
        use_kernels: bool = False,
        spatial_tokens: int = 0,
    ) -> torch.Tensor:
        shift, scale = (
            self.adaln_modulation(t_emb) + adaln_lora[..., : 2 * self.hidden_size]
        ).chunk(2, dim=-1)
        if sample_ids is None and shift.ndim == 3 and shift.shape[1] > 1 and spatial_tokens > 0:
            shift = shift.repeat_interleave(spatial_tokens, dim=1)
            scale = scale.repeat_interleave(spatial_tokens, dim=1)
        if use_kernels and x.dtype == shift.dtype:
            x = anima_adaln_layernorm(
                x, shift, scale, eps=self.layer_norm.eps, sample_ids=sample_ids
            )
        else:
            x = _torch_adaln_layernorm(
                x, self.layer_norm, shift, scale, sample_ids=sample_ids
            ).to(shift.dtype)
        return self.linear(x)


class AnimaBlock(nn.Module):
    def __init__(
        self,
        x_dim: int,
        context_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfCrossAttention(x_dim, None, num_heads, x_dim // num_heads)

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = SelfCrossAttention(x_dim, context_dim, num_heads, x_dim // num_heads)

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_cross_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )

    def _compute_modulations(
        self,
        t_emb: torch.Tensor,
        adaln_lora: torch.Tensor,
        spatial_tokens: int,
    ):
        # Share the single SiLU(t_emb) across all three AdaLN low-rank projections while
        # invoking each `.1` and `.2` Linear directly so adapter hooks remain exact.
        silu_t = F.silu(t_emb)
        m_self = self.adaln_modulation_self_attn[2](self.adaln_modulation_self_attn[1](silu_t)) + adaln_lora
        m_cross = self.adaln_modulation_cross_attn[2](self.adaln_modulation_cross_attn[1](silu_t)) + adaln_lora
        m_mlp = self.adaln_modulation_mlp[2](self.adaln_modulation_mlp[1](silu_t)) + adaln_lora

        s_self, sc_self, g_self = m_self.chunk(3, dim=-1)
        s_cross, sc_cross, g_cross = m_cross.chunk(3, dim=-1)
        s_mlp, sc_mlp, g_mlp = m_mlp.chunk(3, dim=-1)

        if spatial_tokens > 0 and s_self.ndim == 3 and s_self.shape[1] > 1:
            s_self = s_self.repeat_interleave(spatial_tokens, dim=1)
            sc_self = sc_self.repeat_interleave(spatial_tokens, dim=1)
            g_self = g_self.repeat_interleave(spatial_tokens, dim=1)
            s_cross = s_cross.repeat_interleave(spatial_tokens, dim=1)
            sc_cross = sc_cross.repeat_interleave(spatial_tokens, dim=1)
            g_cross = g_cross.repeat_interleave(spatial_tokens, dim=1)
            s_mlp = s_mlp.repeat_interleave(spatial_tokens, dim=1)
            sc_mlp = sc_mlp.repeat_interleave(spatial_tokens, dim=1)
            g_mlp = g_mlp.repeat_interleave(spatial_tokens, dim=1)

        return (s_self, sc_self, g_self), (s_cross, sc_cross, g_cross), (s_mlp, sc_mlp, g_mlp)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        adaln_lora: torch.Tensor,
        context: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sample_ids: torch.Tensor | None,
        cu_q: torch.Tensor | None,
        cu_kv: torch.Tensor | None,
        pad_counts: torch.Tensor | None,
        meta: tuple,
    ) -> torch.Tensor:
        (
            q_packed,
            kv_packed,
            backend,
            q_lengths,
            kv_lengths,
            max_q,
            max_kv,
            pad_counts_tuple,
            use_kernels,
            spatial_tokens,
        ) = meta

        residual_dtype = x.dtype
        compute_dtype = t_emb.dtype

        (s_self, sc_self, g_self), (s_cross, sc_cross, g_cross), (s_mlp, sc_mlp, g_mlp) = (
            self._compute_modulations(t_emb, adaln_lora, spatial_tokens)
        )

        # 1. Self-Attention
        if use_kernels and residual_dtype == compute_dtype:
            norm_x = anima_adaln_layernorm(
                x, s_self, sc_self, eps=self.layer_norm_self_attn.eps, sample_ids=sample_ids
            )
        else:
            norm_x = _torch_adaln_layernorm(
                x, self.layer_norm_self_attn, s_self, sc_self, sample_ids=sample_ids
            ).to(compute_dtype)

        res = self.self_attn.forward_self(
            norm_x,
            cos,
            sin,
            q_packed=q_packed,
            backend=backend,
            q_lengths=q_lengths,
            cu_q=cu_q,
            max_q=max_q,
            use_kernels=use_kernels,
        )
        if use_kernels and residual_dtype == compute_dtype:
            x = anima_res_gate(x, res, g_self, sample_ids=sample_ids)
        else:
            x = _torch_res_gate(
                x, res.to(residual_dtype), g_self.to(residual_dtype), sample_ids=sample_ids
            )

        # 2. Cross-Attention
        if use_kernels and residual_dtype == compute_dtype:
            norm_x = anima_adaln_layernorm(
                x, s_cross, sc_cross, eps=self.layer_norm_cross_attn.eps, sample_ids=sample_ids
            )
        else:
            norm_x = _torch_adaln_layernorm(
                x, self.layer_norm_cross_attn, s_cross, sc_cross, sample_ids=sample_ids
            ).to(compute_dtype)

        res = self.cross_attn.forward_cross(
            norm_x,
            context,
            q_packed=q_packed,
            kv_packed=kv_packed,
            q_lengths=q_lengths,
            kv_lengths=kv_lengths,
            cu_q=cu_q,
            max_q=max_q,
            cu_kv=cu_kv,
            max_kv=max_kv,
            pad_counts=pad_counts,
            pad_counts_tuple=pad_counts_tuple,
            use_kernels=use_kernels,
        )
        if use_kernels and residual_dtype == compute_dtype:
            x = anima_res_gate(x, res, g_cross, sample_ids=sample_ids)
        else:
            x = _torch_res_gate(
                x, res.to(residual_dtype), g_cross.to(residual_dtype), sample_ids=sample_ids
            )

        # 3. Feed-Forward MLP
        if use_kernels and residual_dtype == compute_dtype:
            norm_x = anima_adaln_layernorm(
                x, s_mlp, sc_mlp, eps=self.layer_norm_mlp.eps, sample_ids=sample_ids
            )
        else:
            norm_x = _torch_adaln_layernorm(
                x, self.layer_norm_mlp, s_mlp, sc_mlp, sample_ids=sample_ids
            ).to(compute_dtype)

        res = self.mlp(norm_x)
        if use_kernels and residual_dtype == compute_dtype:
            x = anima_res_gate(x, res, g_mlp, sample_ids=sample_ids)
        else:
            x = _torch_res_gate(
                x, res.to(residual_dtype), g_mlp.to(residual_dtype), sample_ids=sample_ids
            )
        return x


# ============================================================================
# LLMAdapter (exact Forge Neo / ComfyUI naming and math)
# ============================================================================


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_llm_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return torch.addcmul(x * cos, _rotate_half(x), sin)


class LLMAdapterRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = 10000
        self.register_buffer("inv_freq", self._default_inv_freq(torch.device("cpu")), persistent=False)

    def _default_inv_freq(self, device: torch.device) -> torch.Tensor:
        return (
            1.0
            / (
                self.rope_theta
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.int64, device="cpu").float()
                    / self.head_dim
                )
            )
        ).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.device.type != "meta":
            self.inv_freq = self._default_inv_freq(self.inv_freq.device)
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = (
            self._default_inv_freq(x.device)
            if self.inv_freq.device.type == "meta" or self.inv_freq.dtype != torch.float32
            else self.inv_freq.to(device=x.device, dtype=torch.float32)
        )
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = "cpu" if x.device.type == "mps" else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class LLMAdapterAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int, n_heads: int, head_dim: int):
        super().__init__()
        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_dim = query_dim
        self.context_dim = context_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        position_embeddings_context: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        context_shape = context.shape[:-1]
        kv_shape = (*context_shape, self.n_heads, self.head_dim)

        query_states = self.q_norm(self.q_proj(x).view(q_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(context).view(kv_shape)).transpose(1, 2)
        value_states = self.v_proj(context).view(kv_shape).transpose(1, 2)

        if position_embeddings is not None:
            if position_embeddings_context is None:
                raise ValueError("position_embeddings_context is required when position_embeddings is set")
            cos, sin = position_embeddings
            query_states = _apply_llm_rotary_pos_emb(query_states, cos, sin)
            cos, sin = position_embeddings_context
            key_states = _apply_llm_rotary_pos_emb(key_states, cos, sin)

        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states, attn_mask=mask
        )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output)


def _apply_adapter_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply RMSNorm/LayerNorm in ``x.dtype`` (e.g. FP32 residual stream with FP16 weights)."""
    if isinstance(norm, nn.RMSNorm):
        w = norm.weight
        if w is not None and w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.rms_norm(x, norm.normalized_shape, w, norm.eps)
    if isinstance(norm, nn.LayerNorm):
        w = norm.weight
        if w is not None and w.dtype != x.dtype:
            w = w.to(x.dtype)
        b = norm.bias
        if b is not None and b.dtype != x.dtype:
            b = b.to(x.dtype)
        return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)
    return norm(x)


class LLMAdapterBlock(nn.Module):
    def __init__(
        self,
        source_dim: int,
        model_dim: int,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        use_self_attn: bool = True,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.use_self_attn = use_self_attn

        if self.use_self_attn:
            self.norm_self_attn = (
                nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
            )
            self.self_attn = LLMAdapterAttention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=model_dim // num_heads,
            )

        self.norm_cross_attn = (
            nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        )
        self.cross_attn = LLMAdapterAttention(
            query_dim=model_dim,
            context_dim=source_dim,
            n_heads=num_heads,
            head_dim=model_dim // num_heads,
        )

        self.norm_mlp = (
            nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        )
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, int(model_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(model_dim * mlp_ratio), model_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        target_attention_mask: Optional[torch.Tensor] = None,
        source_attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        position_embeddings_context: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        residual_dtype = x.dtype
        compute_dtype = context.dtype
        fp32_res = residual_dtype != compute_dtype

        # Out-of-place residual adds so autograd works cleanly when llm_adapter is trained.
        if self.use_self_attn:
            normed = (
                _apply_adapter_norm(self.norm_self_attn, x).to(compute_dtype)
                if fp32_res
                else self.norm_self_attn(x)
            )
            attn_out = self.self_attn(
                normed,
                mask=target_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings,
            )
            x = x + (attn_out.to(residual_dtype) if fp32_res else attn_out)

        normed = (
            _apply_adapter_norm(self.norm_cross_attn, x).to(compute_dtype)
            if fp32_res
            else self.norm_cross_attn(x)
        )
        attn_out = self.cross_attn(
            normed,
            mask=source_attention_mask,
            context=context,
            position_embeddings=position_embeddings,
            position_embeddings_context=position_embeddings_context,
        )
        x = x + (attn_out.to(residual_dtype) if fp32_res else attn_out)

        normed = (
            _apply_adapter_norm(self.norm_mlp, x).to(compute_dtype)
            if fp32_res
            else self.norm_mlp(x)
        )
        mlp_out = self.mlp(normed)
        x = x + (mlp_out.to(residual_dtype) if fp32_res else mlp_out)
        return x


class AnimaLLMAdapter(nn.Module):
    """6-layer cross-attention adapter projecting Qwen3-0.6B hidden states onto T5XXL token queries."""

    def __init__(
        self,
        source_dim: int = 1024,
        target_dim: int = 1024,
        model_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        vocab_size: int = 32128,
        use_self_attn: bool = True,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, target_dim)
        self.in_proj = nn.Identity()
        self.rotary_emb = LLMAdapterRotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList(
            [
                LLMAdapterBlock(
                    source_dim,
                    model_dim,
                    num_heads=num_heads,
                    use_self_attn=use_self_attn,
                    layer_norm=layer_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = nn.RMSNorm(target_dim, eps=1e-6)

    def forward(
        self,
        source_hidden_states: torch.Tensor,
        target_input_ids: torch.Tensor,
        target_attention_mask: Optional[torch.Tensor] = None,
        source_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                if bool(target_attention_mask.all()):
                    target_attention_mask = None
                else:
                    target_attention_mask = target_attention_mask.unsqueeze(1).unsqueeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                if bool(source_attention_mask.all()):
                    source_attention_mask = None
                else:
                    source_attention_mask = source_attention_mask.unsqueeze(1).unsqueeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        compute_dtype = x.dtype
        context = source_hidden_states.to(dtype=compute_dtype)
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)

        fp32_res = compute_dtype is torch.float16
        if fp32_res:
            x = x.float()

        for block in self.blocks:
            x = block(
                x,
                context,
                target_attention_mask=target_attention_mask,
                source_attention_mask=source_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings_context,
            )
        if fp32_res:
            if (
                type(self.out_proj) is nn.Linear
                and not self.out_proj._forward_hooks
                and not self.out_proj._forward_pre_hooks
            ):
                out = F.linear(
                    x,
                    self.out_proj.weight.float(),
                    self.out_proj.bias.float() if self.out_proj.bias is not None else None,
                )
            else:
                with torch.no_grad():
                    scale = (x.abs().amax(dim=-1, keepdim=True) / 256.0).clamp(min=1.0)
                y_scaled = self.out_proj((x / scale).to(compute_dtype)).float()
                base = getattr(self.out_proj, "base_layer", self.out_proj)
                bias = getattr(base, "bias", None)
                out = (
                    y_scaled * scale - bias.float() * (scale - 1.0)
                    if bias is not None
                    else y_scaled * scale
                )
            return _apply_adapter_norm(self.norm, out).to(compute_dtype)
        return self.norm(self.out_proj(x))


# ============================================================================
# Top-level AnimaParams & AnimaTransformer
# ============================================================================


@dataclass
class AnimaParams:
    in_channels: int = 16
    out_channels: int = 16
    patch_spatial: int = 2
    patch_temporal: int = 1
    model_channels: int = 2048
    concat_padding_mask: bool = True
    crossattn_emb_channels: int = 1024
    adaln_lora_dim: int = 256
    num_blocks: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    rope_h_extrapolation_ratio: float = 4.0
    rope_w_extrapolation_ratio: float = 4.0
    rope_t_extrapolation_ratio: float = 1.0
    llm_adapter_source_dim: int = 1024
    llm_adapter_target_dim: int = 1024
    llm_adapter_model_dim: int = 1024
    llm_adapter_num_layers: int = 6
    llm_adapter_num_heads: int = 16
    llm_adapter_vocab_size: int = 32128
    llm_adapter_use_self_attn: bool = True
    llm_adapter_layer_norm: bool = False
    has_llm_adapter: bool = True
    context_pad_length: int = 512


class AnimaTransformer(nn.Module):
    model_family = "anima"
    patch_size = 2

    def __init__(self, params: AnimaParams | None = None):
        super().__init__()
        p = params if params is not None else AnimaParams()
        self.params = p
        self.in_channels = p.in_channels
        self.out_channels = p.out_channels
        self.patch_spatial = p.patch_spatial
        self.patch_temporal = p.patch_temporal
        self.patch_size = p.patch_spatial
        self.concat_padding_mask = p.concat_padding_mask
        self.inner_dim = p.model_channels

        if p.model_channels % p.num_heads != 0:
            raise ValueError(
                f"model_channels={p.model_channels} must be divisible by num_heads={p.num_heads}"
            )

        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=p.model_channels // p.num_heads,
            h_extrapolation_ratio=p.rope_h_extrapolation_ratio,
            w_extrapolation_ratio=p.rope_w_extrapolation_ratio,
            t_extrapolation_ratio=p.rope_t_extrapolation_ratio,
        )

        self.t_embedder = nn.Sequential(
            Timesteps(p.model_channels),
            TimestepEmbedding(p.model_channels, p.model_channels),
        )

        embed_in_channels = p.in_channels + 1 if p.concat_padding_mask else p.in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=p.patch_spatial,
            temporal_patch_size=p.patch_temporal,
            in_channels=embed_in_channels,
            out_channels=p.model_channels,
        )

        self.blocks = nn.ModuleList(
            [
                AnimaBlock(
                    x_dim=p.model_channels,
                    context_dim=p.crossattn_emb_channels,
                    num_heads=p.num_heads,
                    mlp_ratio=p.mlp_ratio,
                    adaln_lora_dim=p.adaln_lora_dim,
                )
                for _ in range(p.num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=p.model_channels,
            spatial_patch_size=p.patch_spatial,
            temporal_patch_size=p.patch_temporal,
            out_channels=p.out_channels,
            adaln_lora_dim=p.adaln_lora_dim,
        )

        self.t_embedding_norm = nn.RMSNorm(p.model_channels, eps=1e-6)

        if p.has_llm_adapter:
            self.llm_adapter = AnimaLLMAdapter(
                source_dim=p.llm_adapter_source_dim,
                target_dim=p.llm_adapter_target_dim,
                model_dim=p.llm_adapter_model_dim,
                num_layers=p.llm_adapter_num_layers,
                num_heads=p.llm_adapter_num_heads,
                vocab_size=p.llm_adapter_vocab_size,
                use_self_attn=p.llm_adapter_use_self_attn,
                layer_norm=p.llm_adapter_layer_norm,
            )
        else:
            self.llm_adapter = None

        self.configure_execution(gradient_checkpointing=False)

    def configure_execution(
        self,
        gradient_checkpointing: bool = True,
        checkpoint_blocks: list[int] | None = None,
        compile_mode: str | None = None,
        compile_dynamic: bool = True,
        attention_backend: str = "sdpa",
        activation_offload: bool = False,
        activation_offload_budget_mb: int = 1024,
        activation_offload_pin_memory: bool = False,
        activation_offload_prefetch: bool = False,
    ) -> None:
        effective_compile = "default" if compile_mode == "regional" else compile_mode
        configure_activation_offload(
            self,
            enabled=activation_offload,
            budget_mb=activation_offload_budget_mb,
            pin_memory=activation_offload_pin_memory,
            prefetch=activation_offload_prefetch,
            gradient_checkpointing=gradient_checkpointing,
            compile_mode=effective_compile,
        )
        if attention_backend not in ("sdpa", "torch_varlen", "flash_attn_2"):
            raise ValueError(
                f"Anima requires attention_backend in ('sdpa', 'torch_varlen', 'flash_attn_2'), "
                f"got {attention_backend!r}"
            )
        depth = len(self.blocks)
        if checkpoint_blocks is not None:
            if not gradient_checkpointing:
                raise ValueError("checkpoint_blocks requires gradient_checkpointing")
            if (
                any(type(i) is not int or i < 0 or i >= depth for i in checkpoint_blocks)
                or len(set(checkpoint_blocks)) != len(checkpoint_blocks)
            ):
                raise ValueError(f"checkpoint_blocks must be unique indices in [0, {depth - 1}]")
        self.checkpoint_blocks = (
            set(range(depth) if checkpoint_blocks is None else checkpoint_blocks)
            if gradient_checkpointing
            else set()
        )
        self.checkpointing = bool(gradient_checkpointing)
        self.attention_backend = attention_backend
        self.compile_mode = compile_mode

        if effective_compile is None:
            self.block_forward = AnimaBlock.forward
        else:
            compile_options = dict(torch._inductor.list_mode_options(effective_compile))
            self.block_forward = torch.compile(
                AnimaBlock.forward,
                options=compile_options,
                dynamic=compile_dynamic,
            )

    def add_adapter(self, config) -> None:
        from peft import inject_adapter_in_model

        inject_adapter_in_model(config, self)

    def _run_block(self, block: AnimaBlock, *args, use_checkpoint: bool) -> torch.Tensor:
        if use_checkpoint and self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint_with_offload(self, self.block_forward, block, *args)
        return self.block_forward(block, *args)

    def _embed_latent(
        self,
        x_b_c_t_h_w: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        x_pad = _pad_to_patch_size(
            x_b_c_t_h_w, (self.patch_temporal, self.patch_spatial, self.patch_spatial)
        )
        b, _, t, h, w = x_pad.shape
        if self.concat_padding_mask:
            if padding_mask is None:
                pm = x_pad.new_zeros((b, 1, t, h, w))
            else:
                if padding_mask.ndim == 4:
                    pm = F.interpolate(padding_mask.float(), size=(h, w), mode="nearest").to(x_pad.dtype)
                    pm = pm.unsqueeze(2).expand(-1, -1, t, -1, -1)
                elif padding_mask.ndim == 5:
                    pm = padding_mask.to(device=x_pad.device, dtype=x_pad.dtype)
                else:
                    raise ValueError(f"Unsupported padding_mask shape {tuple(padding_mask.shape)}")
            x_in = torch.cat((x_pad, pm), dim=1)
        else:
            x_in = x_pad
        tokens = self.x_embedder(x_in)
        grid = (t // self.patch_temporal, h // self.patch_spatial, w // self.patch_spatial)
        return tokens, grid

    def _unpatchify(
        self,
        tokens: torch.Tensor,
        grid: tuple[int, int, int],
        orig_spatial: tuple[int, int, int],
    ) -> torch.Tensor:
        tp, hp, wp = grid
        pt = self.patch_temporal
        ps = self.patch_spatial
        b = tokens.shape[0]
        # Exact Forge Neo unpatchify order: "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)"
        out = (
            tokens.reshape(b, tp, hp, wp, ps, ps, pt, self.out_channels)
            .permute(0, 7, 1, 6, 2, 4, 3, 5)
            .reshape(b, self.out_channels, tp * pt, hp * ps, wp * ps)
        )
        ot, oh, ow = orig_spatial
        if out.shape[2] != ot or out.shape[3] != oh or out.shape[4] != ow:
            out = out[:, :, :ot, :oh, :ow]
        return out

    def _resolve_context(
        self,
        encoder_hidden_states,
        context_lengths: torch.Tensor | list[int] | None,
        batch_size: int,
        target_dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, tuple[int, ...] | None, tuple[int, ...] | None]:
        """Resolve context tensor and optional per-sample real lengths / zero-pad counts.

        Accepts:
          - ``Tensor (B, S_kv, 1024)`` (optionally paired with ``context_lengths``)
          - ``(context, lengths_1d)`` from ``encode_prompts(..., run_llm_adapter=True)``
          - ``(context, mask_2d)`` from ``TextEmbeddingCache`` / ``CaptionVariationCache``
          - ``(qwen_hidden, qwen_mask, t5_ids, t5_mask)`` for trainable ``llm_adapter``
        """
        ctx_tensor: torch.Tensor
        ctx_slices: list[torch.Tensor] | None = None
        lengths_list: list[int] | None = None

        if isinstance(encoder_hidden_states, (tuple, list)):
            if len(encoder_hidden_states) == 4:
                if self.llm_adapter is None:
                    raise ValueError("4-tuple encoder_hidden_states requires llm_adapter on AnimaTransformer")
                qwen_hidden, qwen_mask, t5_ids, t5_mask = encoder_hidden_states
                ctx_tensor = self.llm_adapter(
                    qwen_hidden.to(device=device),
                    t5_ids.to(device=device),
                    target_attention_mask=t5_mask.to(device=device) if t5_mask is not None else None,
                    source_attention_mask=qwen_mask.to(device=device) if qwen_mask is not None else None,
                )
                if t5_mask is not None:
                    mask_2d = t5_mask.to(device=device, dtype=torch.bool)
                    ctx_tensor = ctx_tensor * mask_2d.unsqueeze(-1).to(ctx_tensor.dtype)
                    ctx_slices = [ctx_tensor[i, mask_2d[i]] for i in range(batch_size)]
                    lengths_list = [int(c.shape[0]) for c in ctx_slices]
                else:
                    lengths_list = [int(ctx_tensor.shape[1])] * batch_size
            elif len(encoder_hidden_states) == 2:
                ctx_tensor, second = encoder_hidden_states
                ctx_tensor = ctx_tensor.to(device=device)
                if second is None:
                    pass
                elif isinstance(second, torch.Tensor) and second.ndim == 2:
                    mask_2d = second.to(device=device, dtype=torch.bool)
                    ctx_slices = [ctx_tensor[i, mask_2d[i]] for i in range(batch_size)]
                    lengths_list = [int(c.shape[0]) for c in ctx_slices]
                elif isinstance(second, torch.Tensor) and second.ndim == 1:
                    lengths_list = [int(v) for v in second.tolist()]
                    ctx_slices = [ctx_tensor[i, : lengths_list[i]] for i in range(batch_size)]
                elif isinstance(second, (list, tuple)):
                    lengths_list = [int(v) for v in second]
                    ctx_slices = [ctx_tensor[i, : lengths_list[i]] for i in range(batch_size)]
                else:
                    raise ValueError(f"Unsupported second element in encoder_hidden_states tuple: {type(second)}")
            else:
                raise ValueError(
                    f"encoder_hidden_states tuple must have length 2 or 4, got {len(encoder_hidden_states)}"
                )
        else:
            ctx_tensor = encoder_hidden_states.to(device=device)

        if context_lengths is not None:
            if isinstance(context_lengths, torch.Tensor):
                lengths_list = [int(v) for v in context_lengths.tolist()]
            else:
                lengths_list = [int(v) for v in context_lengths]
            ctx_slices = [ctx_tensor[i, : lengths_list[i]] for i in range(batch_size)]

        ctx_tensor = ctx_tensor.to(dtype=target_dtype)
        if ctx_slices is not None:
            ctx_slices = [c.to(dtype=target_dtype) for c in ctx_slices]

        if ctx_tensor.shape[0] != batch_size:
            raise ValueError(
                f"Context batch size {ctx_tensor.shape[0]} does not match latent batch size {batch_size}"
            )

        if lengths_list is not None:
            if len(lengths_list) != batch_size:
                raise ValueError(
                    f"context_lengths length {len(lengths_list)} != batch size {batch_size}"
                )
            if any(length <= 0 for length in lengths_list):
                raise ValueError(f"Every Anima sample needs at least 1 context token, got {lengths_list}")
            target_pad = int(self.params.context_pad_length)
            pad_counts_tuple = tuple(max(target_pad - length, 0) for length in lengths_list)
            return ctx_tensor, ctx_slices, tuple(lengths_list), pad_counts_tuple

        return ctx_tensor, None, None, None

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.Tensor,
        encoder_hidden_states,
        padding_mask: torch.Tensor | None = None,
        context_lengths: torch.Tensor | list[int] | None = None,
        return_dict: bool = False,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"Unsupported Anima forward arguments: {list(kwargs)}")

        is_packed = isinstance(hidden_states, list)
        if is_packed:
            return self._forward_packed(
                hidden_states,
                timestep,
                encoder_hidden_states,
                padding_mask=padding_mask,
                context_lengths=context_lengths,
            )

        if hidden_states.ndim != 5:
            raise ValueError(
                f"Anima expects 5D latents (B, C, T, H, W), got {tuple(hidden_states.shape)}"
            )

        x_in = hidden_states
        device = x_in.device
        batch_size = x_in.shape[0]
        orig_spatial = (int(x_in.shape[2]), int(x_in.shape[3]), int(x_in.shape[4]))

        warmup_anima_kernels_cache(device)
        use_kernels = anima_kernels_enabled(device)

        x_tokens, grid = self._embed_latent(x_in, padding_mask=padding_mask)
        tp, hp, wp = grid
        seq_len = tp * hp * wp
        compute_dtype = x_tokens.dtype

        cos, sin = self.pos_embedder.get_cos_sin(tp, hp, wp, device)

        timesteps_b_t = timestep.to(device=device)
        if timesteps_b_t.ndim == 1:
            timesteps_b_t = timesteps_b_t.unsqueeze(1)
        if timesteps_b_t.shape[1] == 1 and tp > 1:
            timesteps_b_t = timesteps_b_t.expand(-1, tp)
        t_sin = self.t_embedder[0](timesteps_b_t).to(compute_dtype)
        t_emb, adaln_lora = self.t_embedder[1](t_sin)
        t_emb = self.t_embedding_norm(t_emb)

        ctx_tensor, ctx_slices, kv_lengths_opt, pad_counts_tuple = self._resolve_context(
            encoder_hidden_states, context_lengths, batch_size, compute_dtype, device
        )

        # Decide whether to pack KV tokens (saves k_proj/v_proj compute when prompt lengths vary).
        if ctx_slices is not None and kv_lengths_opt is not None:
            uniform_kv = (
                len(set(kv_lengths_opt)) == 1 and ctx_tensor.shape[1] == kv_lengths_opt[0]
            )
            if uniform_kv:
                kv_packed = False
                context_arg = ctx_tensor
                kv_lengths = kv_lengths_opt
                cu_kv = None
                max_kv = kv_lengths[0]
            else:
                kv_packed = True
                context_arg = torch.cat(ctx_slices, dim=0)
                kv_lengths = kv_lengths_opt
                cu_kv = F.pad(
                    torch.tensor(kv_lengths, device=device, dtype=torch.int32).cumsum(
                        0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                max_kv = max(kv_lengths)
        else:
            kv_packed = False
            context_arg = ctx_tensor
            kv_lengths = (int(ctx_tensor.shape[1]),) * batch_size
            cu_kv = None
            max_kv = int(ctx_tensor.shape[1])

        q_lengths = (seq_len,) * batch_size
        need_cu_q = (
            self.attention_backend == "torch_varlen"
            or (use_kernels and kv_packed)
        )
        cu_q = (
            torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=device, dtype=torch.int32)
            if need_cu_q
            else None
        )
        pad_counts_tensor = (
            torch.tensor(pad_counts_tuple, device=device, dtype=torch.int32)
            if (pad_counts_tuple is not None and any(p > 0 for p in pad_counts_tuple))
            else None
        )

        # Match Forge Neo FP16 stability: residual stream in FP32, attention/MLP in FP16.
        x = x_tokens.float() if x_tokens.dtype is torch.float16 else x_tokens
        spatial_tokens = hp * wp if tp > 1 else 0

        meta = (
            False,  # q_packed
            kv_packed,
            self.attention_backend,
            q_lengths,
            kv_lengths,
            seq_len,
            max_kv,
            pad_counts_tuple,
            use_kernels,
            spatial_tokens,
        )

        for i, block in enumerate(self.blocks):
            x = self._run_block(
                block,
                x,
                t_emb,
                adaln_lora,
                context_arg,
                cos,
                sin,
                None,
                cu_q,
                cu_kv,
                pad_counts_tensor,
                meta,
                use_checkpoint=(i in self.checkpoint_blocks),
            )

        out_tokens = self.final_layer(
            x,
            t_emb,
            adaln_lora,
            sample_ids=None,
            use_kernels=use_kernels,
            spatial_tokens=spatial_tokens,
        )
        pred = self._unpatchify(out_tokens, grid, orig_spatial)
        return (pred,)

    def _forward_packed(
        self,
        xs: list[torch.Tensor],
        timestep: torch.Tensor,
        encoder_hidden_states,
        padding_mask: torch.Tensor | list[torch.Tensor] | None = None,
        context_lengths: torch.Tensor | list[int] | None = None,
    ):
        if not xs:
            raise ValueError("Packed Anima batch must contain at least one latent tensor")
        for x_i in xs:
            if x_i.ndim != 5 or x_i.shape[0] != 1:
                raise ValueError(
                    f"Packed Anima expects list of [1, C, T, H, W] latents, got {tuple(x_i.shape)}"
                )

        batch_size = len(xs)
        device = xs[0].device
        warmup_anima_kernels_cache(device)
        use_kernels = anima_kernels_enabled(device)

        pm_list = (
            padding_mask
            if isinstance(padding_mask, list)
            else ([padding_mask[i : i + 1] for i in range(batch_size)] if padding_mask is not None else [None] * batch_size)
        )

        embedded_parts: list[torch.Tensor] = []
        grids: list[tuple[int, int, int]] = []
        orig_spatials: list[tuple[int, int, int]] = []
        cos_parts: list[torch.Tensor] = []
        sin_parts: list[torch.Tensor] = []
        q_lengths_list: list[int] = []
        token_mod_counts: list[int] = []
        t_per_sample: list[torch.Tensor] = []

        ts = timestep.to(device=device)
        if ts.ndim == 2 and ts.shape[1] == 1:
            ts = ts.squeeze(1)
        if ts.shape[0] != batch_size:
            raise ValueError(f"Packed timestep length {ts.shape[0]} != batch size {batch_size}")

        for i, (x_i, pm_i) in enumerate(zip(xs, pm_list)):
            orig_spatials.append((int(x_i.shape[2]), int(x_i.shape[3]), int(x_i.shape[4])))
            tok_i, grid_i = self._embed_latent(x_i, padding_mask=pm_i)
            tp, hp, wp = grid_i
            embedded_parts.append(tok_i.squeeze(0))
            grids.append(grid_i)
            q_lengths_list.append(tp * hp * wp)
            c_i, s_i = self.pos_embedder.get_cos_sin(tp, hp, wp, device)
            cos_parts.append(c_i)
            sin_parts.append(s_i)
            for _ in range(tp):
                t_per_sample.append(ts[i : i + 1])
                token_mod_counts.append(hp * wp)

        x_tokens = torch.cat(embedded_parts, dim=0)  # (N_q, D)
        compute_dtype = x_tokens.dtype
        cos = torch.cat(cos_parts, dim=0)
        sin = torch.cat(sin_parts, dim=0)

        t_all = torch.cat(t_per_sample, dim=0).unsqueeze(1)  # (M, 1)
        t_sin = self.t_embedder[0](t_all).to(compute_dtype)
        t_emb_3d, adaln_lora_3d = self.t_embedder[1](t_sin)
        t_emb = self.t_embedding_norm(t_emb_3d).squeeze(1)  # (M, D)
        adaln_lora = adaln_lora_3d.squeeze(1)  # (M, 3*D)

        sample_ids = torch.repeat_interleave(
            torch.arange(len(token_mod_counts), device=device, dtype=torch.int32),
            torch.tensor(token_mod_counts, device=device, dtype=torch.int64),
        )

        ctx_tensor, ctx_slices, kv_lengths_opt, pad_counts_tuple = self._resolve_context(
            encoder_hidden_states, context_lengths, batch_size, compute_dtype, device
        )
        if ctx_slices is None:
            ctx_slices = [ctx_tensor[i] for i in range(batch_size)]
            kv_lengths = (int(ctx_tensor.shape[1]),) * batch_size
        else:
            kv_lengths = kv_lengths_opt
        context_packed = torch.cat(ctx_slices, dim=0)  # (N_kv, 1024)

        q_lengths = tuple(q_lengths_list)
        max_q = max(q_lengths)
        max_kv = max(kv_lengths)
        cu_q = F.pad(
            torch.tensor(q_lengths, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32),
            (1, 0),
        )
        cu_kv = F.pad(
            torch.tensor(kv_lengths, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32),
            (1, 0),
        )
        pad_counts_tensor = (
            torch.tensor(pad_counts_tuple, device=device, dtype=torch.int32)
            if (pad_counts_tuple is not None and any(p > 0 for p in pad_counts_tuple))
            else None
        )

        x = x_tokens.float() if x_tokens.dtype is torch.float16 else x_tokens
        meta = (
            True,  # q_packed
            True,  # kv_packed
            self.attention_backend,
            q_lengths,
            kv_lengths,
            max_q,
            max_kv,
            pad_counts_tuple,
            use_kernels,
            0,  # spatial_tokens unused when sample_ids is provided
        )

        for i, block in enumerate(self.blocks):
            x = self._run_block(
                block,
                x,
                t_emb,
                adaln_lora,
                context_packed,
                cos,
                sin,
                sample_ids,
                cu_q,
                cu_kv,
                pad_counts_tensor,
                meta,
                use_checkpoint=(i in self.checkpoint_blocks),
            )

        out_tokens = self.final_layer(
            x,
            t_emb,
            adaln_lora,
            sample_ids=sample_ids,
            use_kernels=use_kernels,
        )
        outputs = [
            self._unpatchify(part.unsqueeze(0), grid_i, orig_i)
            for part, grid_i, orig_i in zip(
                out_tokens.split(q_lengths, dim=0), grids, orig_spatials
            )
        ]
        return (outputs,)
