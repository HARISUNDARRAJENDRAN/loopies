"""Training loop for Looped-137M: exact token-weighted accumulation, telemetry, eval, safety.

Per optimizer update (Astra review §2):
  1. Fetch all ``grad_accum_steps`` microbatches first; ``denom = sum(valid_targets)`` on CPU.
  2. Sample depth ``T`` ONCE from a dedicated ``depth_rng`` (forced to 1 when not looped).
  3. ``(loss_sum / denom).backward()`` per microbatch under BF16 autocast.
  4. Clip global grad norm (record the UNCLIPPED value), step optimizer + WSD scheduler.
  5. NaN/Inf loss or grad norm -> diagnostic dump + emergency checkpoint + halt.

Telemetry: append-only ``metrics.jsonl`` + atomic ``live_status.json`` every logged
update, ``eval_metrics.jsonl`` per eval depth, and a human-readable ``train.log``.
Graceful stop via ``<run_dir>/STOP`` (or ``CHECKPOINT_NOW`` / ``PAUSE`` flag files,
or ``max_session_seconds``) saves a clean checkpoint and waits for HF uploads.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from looped137m.checkpoint import CheckpointManager
from looped137m.config import ModelConfig, PackedBatch, TrainConfig, save_json
from looped137m.optim import WSDScheduler, build_optimizer


def _to_float(value: Any) -> Optional[float]:
    try:
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().cpu().item())
        return float(value)
    except Exception:
        return None


class Trainer:
    """Single-device trainer with exact accumulation and full live telemetry."""

    def __init__(
        self,
        model: torch.nn.Module,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        train_loader: Any,
        val_loader: Any,
        ckpt_manager: Optional[CheckpointManager] = None,
        tokenizer_dir: Optional[str] = None,
    ):
        self.model = model
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer_dir = tokenizer_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.model.to(self.device)

        self.optimizer, self.param_group_summary = build_optimizer(model, train_cfg)
        self.scheduler = WSDScheduler(self.optimizer, train_cfg)
        self.depth_rng = random.Random(train_cfg.depth_seed)

        self.ckpt_manager = ckpt_manager or CheckpointManager(
            output_dir=train_cfg.output_dir,
            run_name=train_cfg.run_name,
            hf_repo_id=train_cfg.hf_repo_id,
            upload_to_hf=train_cfg.upload_to_hf,
            keep_local=train_cfg.keep_local_checkpoints,
        )
        self.run_dir = Path(train_cfg.output_dir) / train_cfg.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.eval_metrics_path = self.run_dir / "eval_metrics.jsonl"
        self.live_status_path = self.run_dir / "live_status.json"
        self.train_log_path = self.run_dir / "train.log"
        self.stop_file = self.run_dir / "STOP"
        self.pause_file = self.run_dir / "PAUSE"
        self.checkpoint_now_file = self.run_dir / "CHECKPOINT_NOW"

        self.step = 0
        self.tokens_seen = 0
        self.valid_targets_seen = 0
        self.cumulative_flops = 0.0
        self.best_val_loss = float("inf")
        self.best_val_loss_mean = float("inf")
        self.elapsed_train_seconds = 0.0
        self.halted = False
        self.stop_reason: Optional[str] = None
        self._stop_requested = False
        self._train_start_wall: Optional[float] = None
        self._train_iter = None
        self._loss_history: deque = deque(maxlen=64)
        self._step_time_ema: Optional[float] = None
        self._gpu_util_cache: Optional[float] = None
        self._gpu_util_step = -100
        self._nvml_handle = None
        self._init_nvml()
        self._wandb_run = None
        self._init_wandb()
        self._log(
            f"Trainer init: device={self.device} run={train_cfg.run_name} "
            f"param_groups decay={self.param_group_summary['decay']['num_params']} "
            f"no_decay={self.param_group_summary['no_decay']['num_params']} "
            f"total={self.param_group_summary['total_params']}"
        )

    # -- logging / status -------------------------------------------------
    def _log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        try:
            import sys
            out = getattr(sys, "__stdout__", None) or sys.stdout
            out.write(line + "\n")
            out.flush()
        except Exception:
            pass
        try:
            with open(self.train_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _append_jsonl(self, path: Path, row: Dict[str, Any]) -> None:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
        except Exception as exc:
            self._log(f"WARNING: failed to append {path.name}: {exc!r}")

    def _write_live_status(self, row: Dict[str, Any]) -> None:
        status = dict(row)
        status["run_name"] = self.train_cfg.run_name
        status["status"] = "halted" if self.halted else ("stopped" if self._stop_requested else "training")
        status["hf_sync"] = self.ckpt_manager.get_hf_status() if self.ckpt_manager else None
        try:
            save_json(self.live_status_path, status)
        except Exception:
            pass

    # -- GPU telemetry & optional Weights & Biases --------------------------
    def _init_wandb(self) -> None:
        import os

        if not os.environ.get("WANDB_API_KEY"):
            return
        try:
            import wandb

            project = os.environ.get("WANDB_PROJECT", "looped-137m-pretrain")
            entity = os.environ.get("WANDB_ENTITY") or None
            self._wandb_run = wandb.init(
                project=project,
                entity=entity,
                name=self.train_cfg.run_name,
                id=self.train_cfg.run_name,
                resume="allow",
                config={
                    "model": self.model_cfg.to_dict(),
                    "train": self.train_cfg.to_dict(),
                },
                reinit=True,
            )
            self._log(f"W&B run active: {getattr(self._wandb_run, 'url', 'initialized')}")
        except Exception as exc:
            self._wandb_run = None
            self._log(f"WARNING: W&B init skipped: {exc!r}")

    def _log_wandb(self, payload: Dict[str, Any], step: int) -> None:
        if self._wandb_run is None:
            return
        try:
            clean = {}
            for k, v in payload.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    clean[k] = v
                elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
                    for idx, val in enumerate(v, start=1):
                        clean[f"{k}_pass{idx}"] = val
            if clean:
                self._wandb_run.log(clean, step=int(step))
        except Exception:
            pass

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
        except Exception:
            self._nvml_handle = None
            self._pynvml = None

    def _gpu_util_pct(self) -> Optional[float]:
        if self.device.type != "cuda":
            return None
        if self.step - self._gpu_util_step < 5 and self._gpu_util_cache is not None:
            return self._gpu_util_cache
        util: Optional[float] = None
        if self._nvml_handle is not None:
            try:
                util = float(self._pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu)
            except Exception:
                util = None
        if util is None:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    timeout=5,
                ).decode().strip().splitlines()
                if out:
                    util = float(out[0])
            except Exception:
                util = None
        self._gpu_util_cache = util
        self._gpu_util_step = self.step
        return util

    # -- data ---------------------------------------------------------------
    def _next_microbatches(self, n: int) -> List[PackedBatch]:
        batches: List[PackedBatch] = []
        while len(batches) < n:
            if self._train_iter is None:
                self._train_iter = iter(self.train_loader)
            try:
                batches.append(next(self._train_iter))
            except StopIteration:
                self._train_iter = None
                reset = getattr(self.train_loader, "reset", None)
                if callable(reset):
                    reset()
        return batches

    def sample_depth(self) -> int:
        if not self.model_cfg.looped:
            return 1
        return self.depth_rng.randint(self.train_cfg.min_depth, self.train_cfg.max_depth)

    # -- checkpoints ----------------------------------------------------------
    def _save_checkpoint(self, tag: str, required: bool = False) -> Optional[Path]:
        try:
            path = self.ckpt_manager.save_checkpoint(
                tag=tag,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                step=self.step,
                tokens_seen=self.tokens_seen,
                valid_targets_seen=self.valid_targets_seen,
                best_val_loss=self.best_val_loss,
                elapsed_train_seconds=self.elapsed_train_seconds,
                dataloader=self.train_loader,
                depth_rng=self.depth_rng,
                model_cfg=self.model_cfg,
                train_cfg=self.train_cfg,
                tokenizer_dir=self.tokenizer_dir,
                extra={"cumulative_flops": self.cumulative_flops},
            )
            self._log(f"checkpoint saved: {path} (tag={tag}, step={self.step})")
            return path
        except Exception as exc:
            self._log(f"ERROR: checkpoint save failed for tag={tag}: {exc!r}")
            if required:
                raise
            return None

    def resume_from_checkpoint(self, ckpt_dir_or_hf_tag: str | Path) -> Dict[str, Any]:
        state = self.ckpt_manager.load_checkpoint(
            ckpt_dir_or_hf_tag,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            dataloader=self.train_loader,
            depth_rng=self.depth_rng,
        )
        self.step = int(state.get("step", 0))
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.valid_targets_seen = int(state.get("valid_targets_seen", 0))
        self.best_val_loss = float(state.get("best_val_loss", float("inf")))
        self.elapsed_train_seconds = float(state.get("elapsed_train_seconds", 0.0))
        self.cumulative_flops = float((state.get("extra") or {}).get("cumulative_flops", 0.0))
        self._train_iter = None
        self._log(
            f"resumed from {state.get('_ckpt_dir')} at step={self.step} "
            f"tokens_seen={self.tokens_seen} best_val_loss={self.best_val_loss}"
        )
        return state

    # -- evaluation -----------------------------------------------------------
    @torch.no_grad()
    def evaluate_depths(
        self, depths: Optional[Tuple[int, ...]] = None, max_batches: Optional[int] = None
    ) -> Dict[str, Any]:
        """Exact token-weighted validation NLL/PPL on the IDENTICAL val subset per depth."""
        depths = tuple(depths or self.train_cfg.eval_depths)
        max_batches = max_batches if max_batches is not None else self.train_cfg.eval_batches
        was_training = self.model.training
        self.model.eval()
        saved_val_state = (
            self.val_loader.state_dict()
            if self.val_loader is not None and hasattr(self.val_loader, "state_dict")
            else None
        )
        results: Dict[str, Any] = {}
        try:
            for depth in depths:
                if hasattr(self.val_loader, "reset"):
                    self.val_loader.reset()
                elif saved_val_state is not None and hasattr(self.val_loader, "load_state_dict"):
                    self.val_loader.load_state_dict(saved_val_state)
                total_nll_t = torch.zeros((), device=self.device, dtype=torch.float64)
                total_targets = 0
                batches_seen = 0
                try:
                    val_iter = iter(self.val_loader)
                except Exception:
                    break
                while batches_seen < max_batches:
                    try:
                        batch = next(val_iter)
                    except StopIteration:
                        break
                    batch_dev = batch.to(self.device)
                    with self._autocast():
                        loss_sum, _diag = self.model.forward_loss(batch_dev, num_passes=int(depth))
                    total_nll_t = total_nll_t + loss_sum.detach().to(torch.float64)
                    total_targets += int(batch.valid_targets)
                    batches_seen += 1
                if total_targets > 0:
                    total_nll = float(total_nll_t.cpu().item())
                    val_loss = total_nll / total_targets
                    results[f"val_loss_T{depth}"] = val_loss
                    results[f"val_ppl_T{depth}"] = math.exp(val_loss) if val_loss < 50 else float("inf")
                    results[f"val_targets_T{depth}"] = total_targets
        finally:
            if saved_val_state is not None and hasattr(self.val_loader, "load_state_dict"):
                self.val_loader.load_state_dict(saved_val_state)
            if was_training:
                self.model.train()
        losses = [results[k] for k in results if k.startswith("val_loss_T")]
        if losses:
            results["val_loss_mean"] = sum(losses) / len(losses)
        return results

    def _autocast(self):
        if self.train_cfg.bf16 and self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return torch.amp.autocast("cuda", enabled=False)

    def replay_batch_on_checkpoints(
        self, ckpt_a: str | Path, ckpt_b: str | Path, shard_idx: int, sample_offset: int, depth: int = 4
    ) -> Dict[str, Any]:
        return replay_batch_on_checkpoints(
            self.model, self.ckpt_manager, self.train_loader, ckpt_a, ckpt_b,
            shard_idx, sample_offset, depth=depth, device=self.device,
            micro_batch_seqs=self.train_cfg.micro_batch_seqs,
        )

    # -- failure handling -------------------------------------------------------
    def _halt_on_nonfinite(self, kind: str, value: float, depth: int, shard_idx: int, sample_offset: int) -> None:
        self.halted = True
        self.stop_reason = f"nonfinite_{kind}"
        dump = {
            "step": self.step,
            "kind": kind,
            "value": value,
            "depth_T": depth,
            "shard_idx": shard_idx,
            "sample_offset": sample_offset,
            "lr": self.scheduler.get_lr(),
            "tokens_seen": self.tokens_seen,
            "valid_targets_seen": self.valid_targets_seen,
            "loss_history_tail": list(self._loss_history),
            "timestamp": time.time(),
        }
        dump_path = self.run_dir / f"failure_step-{self.step}.json"
        try:
            save_json(dump_path, dump)
        except Exception:
            pass
        self._log(f"FATAL: non-finite {kind}={value} at step={self.step}; dump={dump_path}")
        self._save_checkpoint(f"failed-step-{self.step}")
        self._write_live_status(dump)
        raise RuntimeError(f"non-finite {kind} ({value}) at step {self.step}; diagnostic dump at {dump_path}")

    # -- control ---------------------------------------------------------------
    def request_stop(self) -> None:
        """Thread-safe graceful stop (used by the Marimo GUI)."""
        self._stop_requested = True

    def _should_stop(self) -> Optional[str]:
        if self._stop_requested:
            return "stop_requested"
        if self.stop_file.exists():
            return "STOP file"
        if self._train_start_wall is not None:
            if time.time() - self._train_start_wall > self.train_cfg.max_session_seconds:
                return "max_session_seconds"
        return None

    def _handle_pause_and_flags(self) -> Optional[str]:
        while self.pause_file.exists():
            stop = self._should_stop()
            if stop:
                return stop
            self._log("paused via PAUSE file; waiting...")
            time.sleep(2.0)
        stop = self._should_stop()
        if stop:
            if stop == "STOP file" and self.stop_file.exists():
                try:
                    self.stop_file.unlink()
                except Exception:
                    pass
            return stop
        if self.checkpoint_now_file.exists():
            try:
                self.checkpoint_now_file.unlink()
            except Exception:
                pass
            self._save_checkpoint(f"step-{self.step}")
        return None

    def _detect_sudden_drop(self, loss: float) -> bool:
        history = list(self._loss_history)
        if len(history) < 20:
            return False
        median = statistics.median(history[-20:])
        return median > 0 and loss < 0.70 * median and (median - loss) > 0.3

    def _weight_rms(self) -> Optional[float]:
        try:
            total = 0.0
            count = 0
            with torch.no_grad():
                for p in self.model.parameters():
                    total += float((p.detach().float() ** 2).sum().item())
                    count += p.numel()
            return math.sqrt(total / max(1, count))
        except Exception:
            return None

    # -- main loop ---------------------------------------------------------------
    def train(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """Run training to ``total_updates`` (or ``max_steps`` more updates)."""
        cfg = self.train_cfg
        target_step = cfg.total_updates if max_steps is None else min(cfg.total_updates, self.step + max_steps)
        self._train_start_wall = time.time()
        self.model.train()
        self._log(f"training from step={self.step} to step={target_step} (device={self.device})")
        last_status: Dict[str, Any] = {}

        while self.step < target_step and not self.halted:
            stop = self._handle_pause_and_flags()
            if stop:
                self.stop_reason = stop
                self._log(f"graceful stop ({stop}) at step={self.step}; saving checkpoint")
                self._save_checkpoint(f"step-{self.step}", required=True)
                ok_upload = self.ckpt_manager.wait_for_uploads()
                if not ok_upload:
                    self._log("WARNING: one or more HF checkpoint uploads failed during graceful stop!")
                break

            depth = self.sample_depth()
            microbatches = self._next_microbatches(cfg.grad_accum_steps)
            denom = sum(int(m.valid_targets) for m in microbatches)
            assert denom > 0, "gradient-accumulation denominator is zero: no valid targets in update"
            shard_idx = int(microbatches[-1].shard_idx)
            sample_offset = int(microbatches[-1].sample_offset)
            step_lr = self.scheduler.get_lr()

            step_t0 = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            self.optimizer.zero_grad(set_to_none=True)
            total_loss_sum_t = torch.zeros((), device=self.device, dtype=torch.float32)
            last_diag: Dict[str, Any] = {}
            want_diag = (self.step % max(1, cfg.diagnostics_interval) == 0)
            for micro in microbatches:
                batch_dev = micro.to(self.device)
                with self._autocast():
                    loss_sum, diag = self.model.forward_loss(
                        batch_dev, num_passes=depth, return_diagnostics=want_diag
                    )
                (loss_sum / denom).backward()
                total_loss_sum_t = total_loss_sum_t + loss_sum.detach().float()
                if isinstance(diag, dict) and diag:
                    last_diag = diag

            # Single sync per update: clip grad norm + fetch accumulated loss
            grad_norm_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            loss_unsmoothed = float(total_loss_sum_t.cpu().item()) / denom
            grad_norm = _to_float(grad_norm_t)
            if not math.isfinite(loss_unsmoothed):
                self._halt_on_nonfinite("loss", loss_unsmoothed, depth, shard_idx, sample_offset)
            if grad_norm is None or not math.isfinite(grad_norm):
                self._halt_on_nonfinite("grad_norm", float("nan") if grad_norm is None else grad_norm, depth, shard_idx, sample_offset)

            self.optimizer.step()
            self.scheduler.step()
            step_time = time.perf_counter() - step_t0
            self.step += 1
            self.elapsed_train_seconds += step_time

            input_positions = sum(int(m.tokens.numel()) for m in microbatches)
            eos_targets = sum(int(m.eos_targets) for m in microbatches)
            excluded = sum(int(m.excluded_positions) for m in microbatches)
            self.tokens_seen += input_positions
            self.valid_targets_seen += denom
            flops_tok = self.model_cfg.approx_training_flops_per_token(float(depth))
            self.cumulative_flops += flops_tok * input_positions
            self._loss_history.append(loss_unsmoothed)
            sudden_drop = self._detect_sudden_drop(loss_unsmoothed)
            self._step_time_ema = step_time if self._step_time_ema is None else 0.95 * self._step_time_ema + 0.05 * step_time

            input_tok_s = input_positions / step_time if step_time > 0 else 0.0
            valid_tok_s = denom / step_time if step_time > 0 else 0.0
            peak_tflops = max(1.0, cfg.gpu_peak_bf16_tflops)
            mfu = 100.0 * flops_tok * input_tok_s / (peak_tflops * 1e12) if input_tok_s > 0 else 0.0
            remaining = max(0, target_step - self.step)
            eta = remaining * self._step_time_ema if self._step_time_ema else None

            row: Dict[str, Any] = {
                "step": self.step,
                "timestamp": time.time(),
                "wall_elapsed_s": time.time() - self._train_start_wall,
                "lr": step_lr,
                "depth_T": depth,
                "loss_unsmoothed": loss_unsmoothed,
                "ppl_step": math.exp(loss_unsmoothed) if loss_unsmoothed < 50 else float("inf"),
                "grad_norm_unclipped": grad_norm,
                "valid_targets": denom,
                "eos_targets": eos_targets,
                "excluded_positions": excluded,
                "tokens_seen": self.tokens_seen,
                "valid_targets_seen": self.valid_targets_seen,
                "cumulative_flops": self.cumulative_flops,
                "input_tok_per_sec": input_tok_s,
                "valid_tok_per_sec": valid_tok_s,
                "step_time_ms": step_time * 1000.0,
                "vram_alloc_gb": (torch.cuda.memory_allocated() / 1024**3) if self.device.type == "cuda" else 0.0,
                "vram_reserved_gb": (torch.cuda.memory_reserved() / 1024**3) if self.device.type == "cuda" else 0.0,
                "vram_peak_gb": (torch.cuda.max_memory_allocated() / 1024**3) if self.device.type == "cuda" else 0.0,
                "gpu_util_pct": self._gpu_util_pct(),
                "mfu_pct": mfu,
                "eta_seconds": eta,
                "shard_idx": shard_idx,
                "sample_offset": sample_offset,
                "sudden_drop": sudden_drop,
            }
            if want_diag:
                for key in ("h0_norm", "h_norms", "delta_norms", "cos_h_h0", "act_rms", "weight_rms"):
                    if key in last_diag:
                        row[key] = last_diag[key]
                if "weight_rms" not in row:
                    row["weight_rms"] = self._weight_rms()
            if sudden_drop:
                self._log(
                    f"WARNING sudden loss drop at step={self.step}: loss={loss_unsmoothed:.4f} "
                    f"shard={shard_idx} offset={sample_offset} T={depth}"
                )
            last_status = row

            if self.step % max(1, cfg.log_interval) == 0 or self.step == 1:
                self._append_jsonl(self.metrics_path, row)
                self._write_live_status(row)
                self._log_wandb(row, step=self.step)
                self._log(
                    f"step {self.step}/{target_step} T={depth} loss={loss_unsmoothed:.4f} "
                    f"ppl={row['ppl_step']:.2f} grad_norm={grad_norm:.3f} lr={row['lr']:.2e} "
                    f"tok/s={input_tok_s:.0f} step_ms={row['step_time_ms']:.0f}"
                )
            else:
                self._write_live_status(row)

            if cfg.eval_interval > 0 and self.step % cfg.eval_interval == 0:
                eval_row = self._run_eval()
                primary = eval_row.get("val_loss_T4", eval_row.get("val_loss_mean"))
                if primary is not None and primary < self.best_val_loss:
                    self.best_val_loss = float(primary)
                    if eval_row.get("val_loss_mean") is not None:
                        self.best_val_loss_mean = float(eval_row["val_loss_mean"])
                    self._log(f"new best val loss {primary:.4f} at step={self.step}; saving best")
                    self._save_checkpoint("best")

            if cfg.checkpoint_interval > 0 and self.step % cfg.checkpoint_interval == 0:
                self._save_checkpoint(f"step-{self.step}")

        if self.step >= target_step and not self.halted:
            self._save_checkpoint("final", required=True)
            self.ckpt_manager.wait_for_uploads()
        summary = {
            "run_name": cfg.run_name,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "valid_targets_seen": self.valid_targets_seen,
            "cumulative_flops": self.cumulative_flops,
            "best_val_loss": self.best_val_loss,
            "halted": self.halted,
            "stop_reason": self.stop_reason,
            "elapsed_train_seconds": self.elapsed_train_seconds,
        }
        self._write_live_status({**last_status, **summary})
        self._log(f"training finished: {summary}")
        return summary

    def _run_eval(self) -> Dict[str, Any]:
        results = self.evaluate_depths()
        row: Dict[str, Any] = {
            "step": self.step,
            "timestamp": time.time(),
            "tokens_seen": self.tokens_seen,
            "cumulative_flops": self.cumulative_flops,
            **results,
        }
        self._append_jsonl(self.eval_metrics_path, row)
        self._log_wandb({f"eval/{k}": v for k, v in results.items()}, step=self.step)
        self._log(f"eval step={self.step}: {results}")
        self.model.train()
        return row

    # Alias familiar to notebook / script callers.
    fit = train


def replay_batch_on_checkpoints(
    model: torch.nn.Module,
    ckpt_manager: CheckpointManager,
    dataloader: Any,
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    shard_idx: int,
    sample_offset: int,
    depth: int = 4,
    device: Optional[torch.device] = None,
    micro_batch_seqs: int = 16,
) -> Dict[str, Any]:
    """Replay one fixed packed batch on two checkpoints at a fixed depth (sudden-drop diagnostic)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    batch = dataloader.get_batch_at(shard_idx, sample_offset, micro_batch_seqs)
    batch_dev = batch.to(device)
    original_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    was_training = model.training
    model.eval()
    losses: Dict[str, float] = {}
    try:
        for label, ckpt in (("a", ckpt_a), ("b", ckpt_b)):
            ckpt_manager.load_checkpoint(ckpt, model=model)
            with torch.no_grad():
                loss_sum, _ = model.forward_loss(batch_dev, num_passes=int(depth))
            losses[label] = float(loss_sum.detach().float().cpu().item()) / max(1, int(batch.valid_targets))
    finally:
        model.load_state_dict(original_state)
        if was_training:
            model.train()
    delta = losses["b"] - losses["a"]
    return {
        "ckpt_a": str(ckpt_a),
        "ckpt_b": str(ckpt_b),
        "shard_idx": shard_idx,
        "sample_offset": sample_offset,
        "depth": depth,
        "valid_targets": int(batch.valid_targets),
        "loss_a": losses["a"],
        "loss_b": losses["b"],
        "delta_loss_b_minus_a": delta,
        "rel_delta": delta / losses["a"] if losses["a"] != 0 else None,
    }
