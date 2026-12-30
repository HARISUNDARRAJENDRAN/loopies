"""Exact block-diagonal causal self-attention with document isolation.

Four interchangeable backends compute *identical* semantics: a position may
attend only to positions ``<=`` itself that belong to the same packed document
segment (same ``doc_ids`` entry within the same row):

``varlen``
    PyTorch ``torch.nn.attention.varlen.varlen_attn`` on flattened
    ``[total_tokens, heads, head_dim]`` tensors driven by ``cu_seqlens``.
    Causal behaviour requires ``window_size=(-1, 0)``; the default window is
    full (non-causal) attention and would silently leak future tokens.
``flash_varlen``
    External ``flash_attn.flash_attn_varlen_func(..., causal=True)`` when the
    package is installed and works on the current device.
``flex``
    ``torch.nn.attention.flex_attention.flex_attention`` with a
    ``create_block_mask`` predicate
    ``(q_idx >= kv_idx) & (doc_id[b, q_idx] == doc_id[b, kv_idx])``.
    The block mask is built once per microbatch (outside the layers) and
    reused across every layer execution.
``sdpa_dense``
    Reference implementation using ``F.scaled_dot_product_attention`` with an
    explicit ``[B, 1, S, S]`` causal + same-document boolean mask.  Works on
    CPU and CUDA and serves as the ground truth in equivalence tests.

``select_attn_backend`` probes candidate backends with a tiny forward+backward
run on the real device/dtype before selecting one, so an unavailable or broken
kernel never reaches training.  GQA (``n_kv_heads < n_heads``) is handled by
``repeat_interleave`` of K/V heads, which is safe on every backend (the KV
cache stores the un-expanded K/V, so GQA memory savings are preserved).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

BACKENDS = ("varlen", "flash_varlen", "flex", "sdpa_dense")

_probe_cache: Dict[Tuple[str, str, Optional[int], str], bool] = {}


# --------------------------------------------------------------------------
# Backend probing
# --------------------------------------------------------------------------

def _tiny_qkv(device: torch.device, dtype: torch.dtype):
    g = torch.Generator(device=device)
    g.manual_seed(0)
    q = torch.randn(32, 2, 64, device=device, dtype=dtype, generator=g)
    k = torch.randn(32, 2, 64, device=device, dtype=dtype, generator=g)
    v = torch.randn(32, 2, 64, device=device, dtype=dtype, generator=g)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    return q, k, v


def _probe_varlen(device: torch.device, dtype: torch.dtype) -> bool:
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        from torch.nn.attention.varlen import varlen_attn
    except Exception:
        return False
    try:
        with torch.enable_grad():
            q, k, v = _tiny_qkv(device, dtype)
            cu = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
            out = varlen_attn(q, k, v, cu, cu, 16, 16, window_size=(-1, 0))
            out.float().sum().backward()
            return bool(torch.isfinite(out.float()).all().item() and q.grad is not None)
    except Exception:
        return False


def _probe_flash_varlen(device: torch.device, dtype: torch.dtype) -> bool:
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        from flash_attn import flash_attn_varlen_func
    except Exception:
        return False
    try:
        with torch.enable_grad():
            q, k, v = _tiny_qkv(device, dtype)
            cu = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
            out = flash_attn_varlen_func(q, k, v, cu, cu, 16, 16, causal=True)
            out.float().sum().backward()
            return bool(torch.isfinite(out.float()).all().item() and q.grad is not None)
    except Exception:
        return False


def _probe_flex(device: torch.device, dtype: torch.dtype) -> bool:
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    except Exception:
        return False
    try:
        with torch.enable_grad():
            doc_ids = torch.zeros(1, 16, device=device, dtype=torch.int32)
            doc_ids[0, 8:] = 1

            def mask_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

            block_mask = create_block_mask(mask_mod, 1, None, 16, 16, device=device)
            g = torch.Generator(device=device).manual_seed(0)
            q = torch.randn(1, 2, 16, 32, device=device, dtype=dtype, generator=g).requires_grad_(True)
            k = torch.randn(1, 2, 16, 32, device=device, dtype=dtype, generator=g).requires_grad_(True)
            v = torch.randn(1, 2, 16, 32, device=device, dtype=dtype, generator=g).requires_grad_(True)
            out = flex_attention(q, k, v, block_mask=block_mask)
            out.float().sum().backward()
            return bool(torch.isfinite(out.float()).all().item() and q.grad is not None)
    except Exception:
        return False


def _probe_backend(name: str, device: torch.device, dtype: torch.dtype) -> bool:
    key = (name, device.type, device.index, str(dtype))
    if key in _probe_cache:
        return _probe_cache[key]
    if name == "varlen":
        ok = _probe_varlen(device, dtype)
    elif name == "flash_varlen":
        ok = _probe_flash_varlen(device, dtype)
    elif name == "flex":
        ok = _probe_flex(device, dtype)
    elif name == "sdpa_dense":
        ok = True
    else:
        ok = False
    _probe_cache[key] = ok
    return ok


def select_attn_backend(requested: str, device, dtype) -> str:
    """Resolve ``requested`` to a backend verified to work on device/dtype.

    ``"auto"`` prefers varlen -> flash_varlen -> flex -> sdpa_dense on CUDA.
    On CPU it resolves to ``sdpa_dense`` immediately (the varlen/flash kernels
    are CUDA-only and FlexAttention compilation is not worth it for a CPU
    correctness run).  An explicitly requested backend is probed; if the probe
    fails the function falls back through the same safe order.  This function
    never raises and always returns one of :data:`BACKENDS`.
    """
    device = torch.device(device)
    if requested and requested != "auto":
        if requested not in BACKENDS:
            raise ValueError(f"unknown attention backend {requested!r}; expected one of {BACKENDS} or 'auto'")
        if requested == "sdpa_dense":
            return "sdpa_dense"
        if _probe_backend(requested, device, dtype):
            return requested
        # requested backend unusable on this device: fall back safely below
    if device.type != "cuda":
        return "sdpa_dense"
    for cand in ("varlen", "flash_varlen", "flex"):
        if _probe_backend(cand, device, dtype):
            return cand
    return "sdpa_dense"


# --------------------------------------------------------------------------
# FlexAttention block mask (built once per microbatch, outside the layers)
# --------------------------------------------------------------------------

def build_block_mask(doc_ids: torch.Tensor, device=None):
    """Create a FlexAttention ``BlockMask`` enforcing causal + same-document.

    ``doc_ids``: ``[B, S]`` integer segment IDs (one per position, per row).
    """
    from torch.nn.attention.flex_attention import create_block_mask

    if doc_ids.dim() != 2:
        raise ValueError(f"doc_ids must be [B, S], got shape {tuple(doc_ids.shape)}")
    B, S = doc_ids.shape
    dev = torch.device(device) if device is not None else doc_ids.device
    doc = doc_ids.to(dev)

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc[b, q_idx] == doc[b, kv_idx])

    return create_block_mask(mask_mod, B, None, S, S, device=dev)


# Backwards/forwards-compatible alias
build_flex_block_mask = build_block_mask


# --------------------------------------------------------------------------
# RoPE
# --------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings.

    ``x``: ``[B, S, H, Dh]``; ``cos``/``sin``: ``[B, S, Dh]`` (broadcast over H).
    Cos/sin are cast to ``x.dtype`` first so BF16 autocast state is never
    silently promoted to FP32.
    """
    cos_b = cos.to(dtype=x.dtype).unsqueeze(2)
    sin_b = sin.to(dtype=x.dtype).unsqueeze(2)
    return x * cos_b + rotate_half(x) * sin_b


# --------------------------------------------------------------------------
# Unified packed attention
# --------------------------------------------------------------------------

def _expand_kv(k: torch.Tensor, v: torch.Tensor, n_heads: int):
    """Repeat-interleave K/V heads for GQA. Inputs are [B, Hkv, S, Dh]."""
    hkv = k.shape[1]
    if hkv == n_heads:
        return k, v
    group = n_heads // hkv
    return k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)


def _sdpa_dense(q, k, v, doc_ids):
    """Reference backend. q/k/v: [B, H, S, Dh] with H already expanded."""
    B, H, S, Dh = q.shape
    Sk = k.shape[2]
    dev = q.device
    q_idx = torch.arange(S, device=dev).view(S, 1)
    kv_idx = torch.arange(Sk, device=dev).view(1, Sk)
    causal = q_idx >= kv_idx  # [S, Sk]
    if doc_ids is not None and Sk == S:
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # [B, S, S]
        mask = (causal.unsqueeze(0) & same_doc).unsqueeze(1)  # [B, 1, S, S]
    else:
        mask = causal.view(1, 1, S, Sk)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def packed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str = "sdpa_dense",
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: int = 1024,
    doc_ids: Optional[torch.Tensor] = None,
    block_mask=None,
    kv_cache: Optional[dict] = None,
    layer_idx: int = 0,
    pass_idx: int = 0,
    query_positions: Optional[torch.Tensor] = None,
    key_positions: Optional[torch.Tensor] = None,
):
    """Block-diagonal causal attention.

    q: ``[B, Hq, S, Dh]``; k/v: ``[B, Hkv, Sk, Dh]`` (``Hkv`` may differ for
    GQA).  Returns ``[B, Hq, S, Dh]``.

    When ``kv_cache`` (a dict) is supplied, K/V for ``(layer_idx, pass_idx)``
    are appended to the cache and attention runs against the full cached
    prefix; this path always uses the dense SDPA reference (generation treats
    each row as a single segment, so a position-based causal mask is exact).
    """
    if kv_cache is not None:
        return _cached_attention(
            q, k, v,
            kv_cache=kv_cache, layer_idx=layer_idx, pass_idx=pass_idx,
            query_positions=query_positions, key_positions=key_positions,
        )

    n_heads = q.shape[1]

    if backend in ("varlen", "flash_varlen"):
        if cu_seqlens is None:
            raise ValueError(f"backend {backend!r} requires cu_seqlens")
        B, Hq, S, Dh = q.shape
        ke, ve = _expand_kv(k, v, n_heads)
        qf = q.permute(0, 2, 1, 3).reshape(B * S, Hq, Dh)
        kf = ke.permute(0, 2, 1, 3).reshape(B * S, Hq, Dh)
        vf = ve.permute(0, 2, 1, 3).reshape(B * S, Hq, Dh)
        cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
        if backend == "varlen":
            from torch.nn.attention.varlen import varlen_attn

            out = varlen_attn(qf, kf, vf, cu, cu, max_seqlen, max_seqlen, window_size=(-1, 0))
        else:
            from flash_attn import flash_attn_varlen_func

            out = flash_attn_varlen_func(qf, kf, vf, cu, cu, max_seqlen, max_seqlen, causal=True)
        return out.view(B, S, Hq, Dh).permute(0, 2, 1, 3).contiguous()

    if backend == "flex":
        from torch.nn.attention.flex_attention import flex_attention

        ke, ve = _expand_kv(k, v, n_heads)
        bm = block_mask
        if bm is None:
            if doc_ids is None:
                raise ValueError("flex backend requires block_mask or doc_ids")
            bm = build_block_mask(doc_ids, device=q.device)
        return flex_attention(q, ke, ve, block_mask=bm)

    if backend == "sdpa_dense":
        ke, ve = _expand_kv(k, v, n_heads)
        return _sdpa_dense(q, ke, ve, doc_ids)

    raise ValueError(f"unknown attention backend {backend!r}")


def _cached_attention(q, k, v, *, kv_cache, layer_idx, pass_idx, query_positions, key_positions):
    """Generation attention with a separate cache entry per (layer, pass)."""
    key = (layer_idx, pass_idx)
    B, Hq, S, Dh = q.shape
    if key_positions is None:
        key_positions = query_positions
    if key in kv_cache:
        prev_k, prev_v, prev_pos = kv_cache[key]
        k_all = torch.cat([prev_k, k], dim=2)
        v_all = torch.cat([prev_v, v], dim=2)
        pos_all = torch.cat([prev_pos, key_positions], dim=1)
    else:
        k_all, v_all, pos_all = k, v, key_positions
    kv_cache[key] = (k_all.detach(), v_all.detach(), pos_all.detach())

    ke, ve = _expand_kv(k_all, v_all, Hq)
    if query_positions is None:
        # Positions are sequential; current queries are the newest positions.
        query_positions = pos_all[:, -S:]
    mask = query_positions[:, :, None] >= pos_all[:, None, :]  # [B, S, Sk]
    return F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask.unsqueeze(1))


# Convenience aliases (other modules may import either name)
causal_packed_attention = packed_attention
attention_forward = packed_attention


def kv_cache_bytes(kv_cache: Optional[dict]) -> int:
    if not kv_cache:
        return 0
    total = 0
    for k, v, pos in kv_cache.values():
        total += k.numel() * k.element_size() + v.numel() * v.element_size() + pos.numel() * pos.element_size()
    return total
