"""Pure-pretraining Stage-2 cooldown utilities: continuous cosine LR scheduler & FP32 checkpoint averaging.

Strictly pure causal-LM pretraining domain (no mid/post-training).
Addresses the WSDScheduler.load_state_dict caveat by explicitly installing a fresh
continuous cosine cooldown schedule (e.g. 6e-5 -> 1e-5, zero warmup) AFTER restoring
AdamW optimizer moments from the frozen step-45,777 3B baseline checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
from typing import Dict, List, Sequence

import torch


class ContinuousCosineCooldownScheduler:
    """Zero-warmup continuous cosine decay over `total_cooldown_steps` updates.

    Matches `WSDScheduler`'s exact Trainer interface (`step()` with no args,
    `get_lr()`, `get_last_lr()`, `step_count`, `state_dict()`, `load_state_dict()`).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        lr_start: float = 6e-5,
        lr_end: float = 1e-5,
        total_cooldown_steps: int = 7630,
        start_global_step: int = 45777,
    ) -> None:
        self.optimizer = optimizer
        self.lr_start = float(lr_start)
        self.lr_end = float(lr_end)
        self.total_cooldown_steps = max(1, int(total_cooldown_steps))
        self.start_global_step = int(start_global_step)
        self._step_count = 0
        self.last_step = start_global_step
        self.last_lr = self.lr_for_step(start_global_step)
        self._apply(self.last_lr)

    def lr_for_step(self, global_step: int) -> float:
        k = max(0, int(global_step) - self.start_global_step)
        if self.total_cooldown_steps <= 1:
            return self.lr_end
        frac = min(1.0, k / float(self.total_cooldown_steps - 1))
        return self.lr_end + 0.5 * (self.lr_start - self.lr_end) * (1.0 + math.cos(math.pi * frac))

    def _apply(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self, global_step: int | None = None) -> float:
        if global_step is None:
            self._step_count += 1
            global_step = self.start_global_step + self._step_count
        else:
            self._step_count = max(0, int(global_step) - self.start_global_step)
        lr = self.lr_for_step(global_step)
        self._apply(lr)
        self.last_step = int(global_step)
        self.last_lr = lr
        return lr

    def get_lr(self) -> float:
        if self.optimizer.param_groups:
            return float(self.optimizer.param_groups[0]["lr"])
        return self.last_lr

    def get_last_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    @property
    def step_count(self) -> int:
        return self._step_count

    def state_dict(self) -> Dict[str, object]:
        return {
            "type": "ContinuousCosineCooldownScheduler",
            "lr_start": self.lr_start,
            "lr_end": self.lr_end,
            "total_cooldown_steps": self.total_cooldown_steps,
            "start_global_step": self.start_global_step,
            "step_count": self._step_count,
            "last_step": self.last_step,
            "last_lr": self.last_lr,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if state.get("type") == "ContinuousCosineCooldownScheduler":
            self.lr_start = float(state["lr_start"])
            self.lr_end = float(state["lr_end"])
            self.total_cooldown_steps = int(state["total_cooldown_steps"])
            self.start_global_step = int(state["start_global_step"])
            self._step_count = int(state.get("step_count", 0))
            self.last_step = int(state.get("last_step", self.start_global_step + self._step_count))
            self.last_lr = self.lr_for_step(self.last_step)
            self._apply(self.last_lr)
        # Deliberately ignore legacy WSDScheduler state_dict when transitioning into Stage-2 cooldown.


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def average_checkpoints_fp32(
    ckpt_dirs: Sequence[pathlib.Path],
    out_dir: pathlib.Path,
) -> pathlib.Path:
    """Compute exact FP32 arithmetic mean of model_state.pt across checkpoints (preserving tied embeddings)."""
    if not ckpt_dirs:
        raise ValueError("ckpt_dirs must be non-empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(ckpt_dirs)
    acc: Dict[str, torch.Tensor] = {}
    dtypes: Dict[str, torch.dtype] = {}
    steps: List[int] = []

    for cdir in ckpt_dirs:
        cfg = json.loads((cdir / "config.json").read_text())
        steps.append(int(cfg.get("step", -1)))
        raw = torch.load(cdir / "model_state.pt", map_location="cpu", weights_only=True)
        sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        clean = {".".join(p for p in k.split(".") if p != "_orig_mod"): v for k, v in sd.items()}
        for k, v in clean.items():
            if k not in acc:
                dtypes[k] = v.dtype
                acc[k] = v.float().clone()
            else:
                acc[k].add_(v.float())

    avg_sd = {k: (v / float(n)).to(dtypes[k]) for k, v in acc.items()}
    torch.save({"model_state_dict": avg_sd}, out_dir / "model_state.pt")

    # Copy config & code from final checkpoint and annotate SWA metadata
    last_dir = pathlib.Path(ckpt_dirs[-1])
    cfg = json.loads((last_dir / "config.json").read_text())
    cfg["tag"] = out_dir.name
    cfg["swa_source_steps"] = steps
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if (last_dir / "code").is_dir():
        dst_code = out_dir / "code"
        if dst_code.exists():
            shutil.rmtree(dst_code)
        shutil.copytree(last_dir / "code", dst_code)

    checks = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.json":
            checks[str(p.relative_to(out_dir))] = _sha256_file(p)
    (out_dir / "checksums.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return out_dir
