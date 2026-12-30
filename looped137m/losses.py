"""Chunked / fused linear cross-entropy with tied embeddings.

``chunked_linear_cross_entropy`` returns the **FP32 summed** negative
log-likelihood (``reduction="sum"``, ``ignore_index=-100``).  It deliberately
does *not* divide by the valid-token count: the trainer accumulates summed
losses across microbatches/devices and divides once by the global valid count,
which stays exact when microbatches have unequal numbers of valid targets.

Memory behaviour: hidden states are processed in chunks of ``chunk_size``
tokens.  Each chunk computes ``F.linear(h, weight).float()`` and a summed
cross-entropy inside a non-reentrant activation checkpoint, so the large
``[chunk, vocab]`` FP32 logits/softmax intermediates of earlier chunks are
recomputed in backward instead of being retained until backward.

When ``use_liger=True`` and an installed ``liger_kernel`` exposes a working
tied-weight fused linear cross-entropy verified on the target ``(device, dtype)``
with isolated RNG and exact gradient checks, it is used with zero per-step CPU
syncs. Otherwise the checkpointed chunked reference path is used.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

# Cache keyed by (device.type, device.index, str(dtype)) -> (loss_fn_instance, arg_order) or None
# arg_order is "wht" for (weight, hidden, targets) [Liger standard] or "hwt" for (hidden, weight, targets)
_liger_probe_cache: Dict[Tuple[str, Optional[int], str], Optional[Tuple[object, str]]] = {}
_resolved_ce_impl: Dict[Tuple[str, Optional[int], str], str] = {}


def get_resolved_ce_impl(device: torch.device, dtype: torch.dtype) -> str:
    key = (device.type, device.index, str(dtype))
    return _resolved_ce_impl.get(key, "unresolved")


def _find_liger_cls():
    for mod_path in (
        "liger_kernel.transformers.fused_linear_cross_entropy",
        "liger_kernel.transformers",
    ):
        try:
            mod = __import__(mod_path, fromlist=["LigerFusedLinearCrossEntropyLoss"])
            cls = getattr(mod, "LigerFusedLinearCrossEntropyLoss", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


def _probe_liger_on_device(device: torch.device, dtype: torch.dtype) -> Optional[Tuple[object, str]]:
    key = (device.type, device.index, str(dtype))
    if key in _liger_probe_cache:
        return _liger_probe_cache[key]

    if device.type != "cuda":
        _liger_probe_cache[key] = None
        _resolved_ce_impl[key] = "chunked_checkpointed"
        return None

    cls = _find_liger_cls()
    if cls is None:
        _liger_probe_cache[key] = None
        _resolved_ce_impl[key] = "chunked_checkpointed"
        return None

    # Isolated generator — never resets global RNG!
    with torch.enable_grad():
        g = torch.Generator(device=device).manual_seed(0)
        h_base = torch.randn(32, 64, device=device, dtype=dtype, generator=g)
        w_base = torch.randn(128, 64, device=device, dtype=dtype, generator=g)
        targets = torch.randint(0, 128, (32,), device=device, generator=g, dtype=torch.long)
        targets[16:] = -100  # test ignored tokens

        h_ref = h_base.detach().clone().requires_grad_(True)
        w_ref = w_base.detach().clone().requires_grad_(True)
        ref_loss = F.cross_entropy(
            F.linear(h_ref, w_ref).float(), targets, ignore_index=-100, reduction="sum"
        )
        ref_loss.backward()

        # Check standard Liger order (lin_weight, _input, target) first, then (hidden, weight, target)
        for order in ("wht", "hwt"):
            try:
                loss_fn = cls(ignore_index=-100, reduction="sum")
                h_try = h_base.detach().clone().requires_grad_(True)
                w_try = w_base.detach().clone().requires_grad_(True)
                if order == "wht":
                    out = loss_fn(w_try, h_try, targets)
                else:
                    out = loss_fn(h_try, w_try, targets)
                if not torch.is_tensor(out) or out.numel() != 1:
                    continue
                if not torch.isfinite(out.detach()).all().item():
                    continue
                out.backward()
                if h_try.grad is None or w_try.grad is None:
                    continue
                if not (
                    torch.isfinite(h_try.grad).all().item()
                    and torch.isfinite(w_try.grad).all().item()
                ):
                    continue
                tol_loss = 2e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-3
                if abs(float(out.detach()) - float(ref_loss.detach())) > tol_loss * max(1.0, abs(float(ref_loss.detach()))):
                    continue
                h_rel = float((h_try.grad.float() - h_ref.grad.float()).norm() / (h_ref.grad.float().norm() + 1e-8))
                w_rel = float((w_try.grad.float() - w_ref.grad.float()).norm() / (w_ref.grad.float().norm() + 1e-8))
                tol_grad = 3e-2 if dtype in (torch.bfloat16, torch.float16) else 2e-3
                if h_rel > tol_grad or w_rel > tol_grad:
                    continue
                # Also verify an all-ignored batch does not produce NaN
                t_all_ign = torch.full((32,), -100, device=device, dtype=torch.long)
                h_ign = h_base.detach().clone().requires_grad_(True)
                w_ign = w_base.detach().clone().requires_grad_(True)
                out_ign = loss_fn(w_ign, h_ign, t_all_ign) if order == "wht" else loss_fn(h_ign, w_ign, t_all_ign)
                if not torch.isfinite(out_ign.detach()).all().item():
                    continue
                out_ign.backward()
                if h_ign.grad is not None and not torch.isfinite(h_ign.grad).all().item():
                    continue
                res = (loss_fn, order)
                _liger_probe_cache[key] = res
                _resolved_ce_impl[key] = f"liger({order})"
                return res
            except Exception:
                continue

    _liger_probe_cache[key] = None
    _resolved_ce_impl[key] = "chunked_checkpointed"
    return None


def _chunk_ce(h_chunk: torch.Tensor, weight: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, weight).float()
    return F.cross_entropy(logits, t_chunk, ignore_index=-100, reduction="sum")


def _chunk_ce_maybe_checkpoint(h_chunk: torch.Tensor, weight: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
    use_ckpt = torch.is_grad_enabled() and (h_chunk.requires_grad or weight.requires_grad)
    if use_ckpt:
        return torch.utils.checkpoint.checkpoint(
            _chunk_ce, h_chunk, weight, t_chunk, use_reentrant=False
        )
    return _chunk_ce(h_chunk, weight, t_chunk)


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    use_liger: bool = True,
) -> torch.Tensor:
    """Summed FP32 NLL of ``targets`` under ``hidden @ weight.T``.

    ``hidden``: ``[..., d]``; ``weight``: ``[vocab, d]`` (the tied embedding);
    ``targets``: ``[...]`` long with ``-100`` for ignored positions.
    Returns a scalar FP32 tensor with zero GPU->CPU synchronization.
    """
    if chunk_size is None or chunk_size <= 0:
        chunk_size = 2048
    h = hidden.reshape(-1, hidden.shape[-1])
    t = targets.reshape(-1).long()
    n = h.shape[0]
    if n == 0:
        return (h.sum() * 0.0 + weight.sum() * 0.0).to(torch.float32).reshape(())

    # Compute effective dtype matching autocast if enabled
    eff_dtype = h.dtype
    if h.is_cuda and torch.is_autocast_enabled("cuda"):
        eff_dtype = torch.get_autocast_dtype("cuda")

    if use_liger:
        probed = _probe_liger_on_device(h.device, eff_dtype)
        if probed is not None:
            loss_fn, order = probed
            h_in = h.to(eff_dtype)
            w_in = weight.to(eff_dtype)
            out = loss_fn(w_in, h_in, t) if order == "wht" else loss_fn(h_in, w_in, t)
            return out.to(torch.float32).reshape(())
    else:
        key = (h.device.type, h.device.index, str(eff_dtype))
        _resolved_ce_impl.setdefault(key, "chunked_checkpointed")

    losses = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        losses.append(_chunk_ce_maybe_checkpoint(h[start:end], weight, t[start:end]))
    if len(losses) == 1:
        return losses[0].to(torch.float32).reshape(())
    return torch.stack(losses).sum().to(torch.float32).reshape(())


fused_linear_cross_entropy = chunked_linear_cross_entropy
linear_cross_entropy_sum = chunked_linear_cross_entropy
