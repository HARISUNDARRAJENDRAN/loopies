"""Optimizer construction, WSD learning-rate schedule, and optional FP8 core conversion.

Implements the exact recipe from the Looped-137M spec:
  - AdamW, betas=(0.9, 0.95), eps=1e-8, fused when available on CUDA.
  - Weight decay 0.1 on 2D+ matrix weights EXCEPT the tied embedding.
  - No decay on tied embeddings, 1D params, RMSNorm gains, and biases.
  - Warmup-Stable-Decay LR: linear warmup -> constant -> cosine decay to 10% of peak.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch

from looped137m.config import ModelConfig, TrainConfig


def _clean_name(name: str) -> str:
    """Strip all torch.compile `_orig_mod.` path segments for classification."""
    parts = [p for p in name.split(".") if p != "_orig_mod"]
    return ".".join(parts)


def _is_tied_embedding(name: str, param: torch.Tensor, embed_param_ids: set) -> bool:
    cleaned = _clean_name(name)
    if id(param) in embed_param_ids:
        return True
    return cleaned.endswith("embed.weight") or cleaned.endswith("lm_head.weight") or cleaned == "embed.weight"


def _collect_embed_param_ids(model: torch.nn.Module) -> set:
    ids = set()
    embed = getattr(model, "embed", None)
    if embed is not None and hasattr(embed, "weight"):
        ids.add(id(embed.weight))
    # Compiled models expose the original module under _orig_mod.
    orig = getattr(model, "_orig_mod", None)
    if orig is not None:
        orig_embed = getattr(orig, "embed", None)
        if orig_embed is not None and hasattr(orig_embed, "weight"):
            ids.add(id(orig_embed.weight))
    return ids


def build_optimizer(
    model: torch.nn.Module, cfg: TrainConfig
) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
    """Build fused AdamW with spec-exact parameter grouping.

    Returns ``(optimizer, param_group_summary)`` where the summary records the
    exact parameter counts in the decay vs no-decay groups for logging.
    """
    embed_param_ids = _collect_embed_param_ids(model)

    decay_params: List[torch.Tensor] = []
    no_decay_params: List[torch.Tensor] = []
    decay_names: List[str] = []
    no_decay_names: List[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_tied_embedding(name, param, embed_param_ids):
            no_decay_params.append(param)
            no_decay_names.append(name)
        elif param.ndim >= 2:
            decay_params.append(param)
            decay_names.append(name)
        else:
            # 1D params: RMSNorm gains, biases, any scalars/vectors.
            no_decay_params.append(param)
            no_decay_names.append(name)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    fused = False
    if torch.cuda.is_available():
        try:
            all_cuda = all(p.is_cuda for group in param_groups for p in group["params"])
            fused = bool(all_cuda)
        except Exception:
            fused = False

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.lr_peak,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        fused=fused,
    )

    def _count(params: List[torch.Tensor]) -> int:
        return int(sum(p.numel() for p in params))

    param_group_summary: Dict[str, Any] = {
        "decay": {
            "weight_decay": cfg.weight_decay,
            "num_tensors": len(decay_params),
            "num_params": _count(decay_params),
            "names": decay_names,
        },
        "no_decay": {
            "weight_decay": 0.0,
            "num_tensors": len(no_decay_params),
            "num_params": _count(no_decay_params),
            "names": no_decay_names,
        },
        "total_params": _count(decay_params) + _count(no_decay_params),
        "fused": fused,
        "betas": (cfg.beta1, cfg.beta2),
        "eps": cfg.eps,
        "lr_peak": cfg.lr_peak,
    }
    return optimizer, param_group_summary


class WSDScheduler:
    """Warmup-Stable-Decay learning-rate scheduler.

    - Linear warmup from 0 to ``lr_peak`` over
      ``warmup_steps = max(cfg.warmup_min_steps, round(cfg.warmup_ratio * total_updates))``
      clamped to ``<= total_updates``.
    - Constant ``lr_peak`` until ``stable_end = round(cfg.stable_end_ratio * total_updates)``.
    - Cosine decay from ``lr_peak`` to ``lr_peak * cfg.lr_min_ratio`` over the remainder.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, cfg: TrainConfig):
        self.optimizer = optimizer
        self.total_updates = int(cfg.total_updates)
        self.lr_peak = float(cfg.lr_peak)
        self.lr_min_ratio = float(cfg.lr_min_ratio)
        self.lr_min = self.lr_peak * self.lr_min_ratio
        warmup = max(int(cfg.warmup_min_steps), int(round(cfg.warmup_ratio * cfg.total_updates)))
        self.warmup_steps = int(min(warmup, self.total_updates)) if self.total_updates > 0 else 0
        self.stable_end = int(round(cfg.stable_end_ratio * cfg.total_updates))
        self.stable_end = max(self.stable_end, self.warmup_steps)
        self.stable_end = min(self.stable_end, self.total_updates)
        self._step_count = 0
        self._apply_lr(self.get_lr_at(0))

    def get_lr_at(self, step: int) -> float:
        """LR to apply after ``step`` completed scheduler steps (for the next update).

        Update ``u`` (1-indexed) uses: warmup ``peak * u / warmup_steps`` for
        ``u <= warmup_steps``, then ``peak`` through ``stable_end``, then cosine
        decay to ``lr_min`` at ``total_updates``.
        """
        if self.total_updates <= 0:
            return 0.0
        u = int(step) + 1
        if self.warmup_steps > 0 and u <= self.warmup_steps:
            return self.lr_peak * (u / self.warmup_steps)
        if u <= self.stable_end:
            return self.lr_peak
        if u >= self.total_updates:
            return self.lr_min
        span = max(1, self.total_updates - self.stable_end)
        progress = (u - self.stable_end) / span
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.lr_min + (self.lr_peak - self.lr_min) * cosine

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> None:
        self._step_count += 1
        self._apply_lr(self.get_lr_at(self._step_count))

    def get_lr(self) -> float:
        if self.optimizer.param_groups:
            return float(self.optimizer.param_groups[0]["lr"])
        return self.get_lr_at(self._step_count)

    def get_last_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    @property
    def step_count(self) -> int:
        return self._step_count

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step_count": self._step_count,
            "total_updates": self.total_updates,
            "lr_peak": self.lr_peak,
            "lr_min_ratio": self.lr_min_ratio,
            "lr_min": self.lr_min,
            "warmup_steps": self.warmup_steps,
            "stable_end": self.stable_end,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._step_count = int(state.get("step_count", 0))
        # Hyperparameters are restored when present so a resumed run keeps the
        # exact schedule it was saved with; otherwise current values are kept.
        for key in ("total_updates", "warmup_steps", "stable_end"):
            if key in state:
                setattr(self, key, int(state[key]))
        for key in ("lr_peak", "lr_min_ratio", "lr_min"):
            if key in state:
                setattr(self, key, float(state[key]))
        self._apply_lr(self.get_lr_at(self._step_count))


def maybe_enable_fp8_core(model: torch.nn.Module, cfg: ModelConfig) -> Dict[str, Any]:
    """Best-effort FP8 conversion of ONLY ``model.core`` linear layers.

    Never raises: returns a status dict describing whether conversion happened
    and, if not, exactly why. Embeddings, prelude, coda, norms, attention, and
    the loss stay in BF16/FP32.
    """
    status: Dict[str, Any] = {"enabled": False, "reason": "", "error": None}
    if not cfg.use_fp8_core:
        status["reason"] = "use_fp8_core=False"
        return status
    if not torch.cuda.is_available():
        status["reason"] = "CUDA not available"
        return status
    try:
        capability = torch.cuda.get_device_capability(0)
    except Exception as exc:  # pragma: no cover - defensive
        status["reason"] = "could not query device capability"
        status["error"] = repr(exc)
        return status
    status["device_capability"] = f"{capability[0]}.{capability[1]}"
    if tuple(capability) != (12, 0):
        status["reason"] = f"FP8 core conversion only verified on SM120, got SM{capability[0]}{capability[1]}"
        return status
    try:
        from torchao.float8 import convert_to_float8_training  # type: ignore
    except Exception as exc:
        status["reason"] = "torchao not installed or float8 training API unavailable"
        status["error"] = repr(exc)
        return status
    core = getattr(model, "core", None)
    if core is None:
        orig = getattr(model, "_orig_mod", None)
        core = getattr(orig, "core", None) if orig is not None else None
    if core is None:
        status["reason"] = "model has no .core module"
        return status
    try:
        convert_to_float8_training(core)
    except Exception as exc:
        status["reason"] = "convert_to_float8_training failed"
        status["error"] = repr(exc)
        return status
    status["enabled"] = True
    status["reason"] = "converted model.core linear layers to FP8 training"
    return status
