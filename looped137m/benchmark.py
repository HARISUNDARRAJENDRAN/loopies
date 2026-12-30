"""Systematic hill-climbing benchmark harness (spec protocol).

Protocol per configuration: test T=4 worst-case peak VRAM FIRST, then warm up
20 updates, time 100 synchronized updates, repeat 3 times, and report medians.
Matrix axes: attention backend, micro_batch_seqs, compile, Liger CE, gradient
checkpointing, and FP8 core. Results are ranked by median input tokens/s and
saved to ``benchmark_results.json`` with a projected 3B-token ETA.
"""

from __future__ import annotations

import itertools
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from looped137m.config import ModelConfig, TrainConfig, save_json

DEFAULT_CONFIG_MATRIX: Dict[str, List[Any]] = {
    "attn_backend": ["varlen"],
    "micro_batch_seqs": [8, 16, 32, 64],
    "compile_model": [False, True],
    "use_liger_ce": [False, True],
    "gradient_checkpointing": [False, True],
    "use_fp8_core": [False],
}


@dataclass
class BenchmarkResult:
    config: Dict[str, Any]
    ok: bool = False
    oom: bool = False
    error: Optional[str] = None
    peak_vram_gb_t4: Optional[float] = None
    median_input_tok_per_sec: Optional[float] = None
    median_valid_tok_per_sec: Optional[float] = None
    median_step_time_ms: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    mfu_pct: Optional[float] = None
    eta_3b_hours: Optional[float] = None
    dynamo_before: Dict[str, Any] = field(default_factory=dict)
    dynamo_after: Dict[str, Any] = field(default_factory=dict)
    repeats: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "ok": self.ok,
            "oom": self.oom,
            "error": self.error,
            "peak_vram_gb_t4": self.peak_vram_gb_t4,
            "median_input_tok_per_sec": self.median_input_tok_per_sec,
            "median_valid_tok_per_sec": self.median_valid_tok_per_sec,
            "median_step_time_ms": self.median_step_time_ms,
            "peak_vram_gb": self.peak_vram_gb,
            "mfu_pct": self.mfu_pct,
            "eta_3b_hours": self.eta_3b_hours,
            "dynamo_before": self.dynamo_before,
            "dynamo_after": self.dynamo_after,
            "repeats": self.repeats,
        }


def dynamo_counters_snapshot() -> Dict[str, Any]:
    """Best-effort snapshot of torch._dynamo recompile/graph counters."""
    try:
        from torch._dynamo.utils import counters

        snap: Dict[str, Any] = {}
        for category in ("frames", "stats", "graph_break"):
            try:
                snap[category] = {str(k): int(v) for k, v in counters[category].items()}
            except Exception:
                continue
        return snap
    except Exception:
        return {}


def _batch_cycle(loader: Any):
    iterator = iter(loader)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            reset = getattr(loader, "reset", None)
            if callable(reset):
                reset()
            iterator = iter(loader)


def _run_updates(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Any,
    train_cfg: TrainConfig,
    n_updates: int,
    depth_fn: Callable[[], int],
    device: torch.device,
) -> Dict[str, Any]:
    """Run full optimizer updates (forward+backward+clip+step); returns totals."""
    model.train()
    total_input = 0
    total_valid = 0
    for _ in range(n_updates):
        micros = [next(batches) for _ in range(train_cfg.grad_accum_steps)]
        denom = sum(int(m.valid_targets) for m in micros)
        assert denom > 0, "benchmark batch has no valid targets"
        depth = depth_fn()
        optimizer.zero_grad(set_to_none=True)
        for micro in micros:
            batch_dev = micro.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(train_cfg.bf16 and device.type == "cuda")):
                loss_sum, _ = model.forward_loss(batch_dev, num_passes=depth)
            (loss_sum / denom).backward()
            total_input += int(micro.tokens.numel())
            total_valid += int(micro.valid_targets)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
    return {"input_positions": total_input, "valid_targets": total_valid}


def benchmark_single(
    model: torch.nn.Module,
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    loader: Any,
    config_label: Optional[Dict[str, Any]] = None,
    warmup_updates: int = 20,
    timed_updates: int = 100,
    repeats: int = 3,
    peak_depth_updates: int = 3,
    device: Optional[torch.device] = None,
) -> BenchmarkResult:
    """Benchmark one already-built model: T=4 peak VRAM first, then mixed-depth timing."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = BenchmarkResult(config=dict(config_label or {}))
    result.dynamo_before = dynamo_counters_snapshot()
    batches = _batch_cycle(loader)
    depth_rng = random.Random(1234)

    from looped137m.optim import build_optimizer

    optimizer, _summary = build_optimizer(model, train_cfg)
    try:
        # 1) Worst-case T=4 peak VRAM first.
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        _run_updates(model, optimizer, batches, train_cfg, peak_depth_updates, lambda: 4, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            result.peak_vram_gb_t4 = torch.cuda.max_memory_allocated() / 1024**3

        # 2) Mixed uniform T in {1,2,3,4}: warmup + synchronized timing, repeated.
        for _ in range(repeats):
            _run_updates(
                model, optimizer, batches, train_cfg, warmup_updates,
                lambda: 1 if not model_cfg.looped else depth_rng.randint(train_cfg.min_depth, train_cfg.max_depth),
                device,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            totals = _run_updates(
                model, optimizer, batches, train_cfg, timed_updates,
                lambda: 1 if not model_cfg.looped else depth_rng.randint(train_cfg.min_depth, train_cfg.max_depth),
                device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            peak = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
            result.repeats.append(
                {
                    "elapsed_s": elapsed,
                    "input_tok_per_sec": totals["input_positions"] / elapsed if elapsed > 0 else 0.0,
                    "valid_tok_per_sec": totals["valid_targets"] / elapsed if elapsed > 0 else 0.0,
                    "step_time_ms": 1000.0 * elapsed / max(1, timed_updates),
                    "peak_vram_gb": peak,
                }
            )
        result.ok = True
    except torch.cuda.OutOfMemoryError as exc:
        result.oom = True
        result.error = repr(exc)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result
    except Exception as exc:
        result.error = repr(exc)
        return result
    finally:
        result.dynamo_after = dynamo_counters_snapshot()

    if result.repeats:
        result.median_input_tok_per_sec = statistics.median(r["input_tok_per_sec"] for r in result.repeats)
        result.median_valid_tok_per_sec = statistics.median(r["valid_tok_per_sec"] for r in result.repeats)
        result.median_step_time_ms = statistics.median(r["step_time_ms"] for r in result.repeats)
        result.peak_vram_gb = max(r["peak_vram_gb"] for r in result.repeats)
        avg_depth = 1.0 if not model_cfg.looped else 0.5 * (train_cfg.min_depth + train_cfg.max_depth)
        flops_tok = model_cfg.approx_training_flops_per_token(avg_depth)
        peak_tflops = max(1.0, train_cfg.gpu_peak_bf16_tflops)
        result.mfu_pct = 100.0 * flops_tok * result.median_input_tok_per_sec / (peak_tflops * 1e12)
        if result.median_input_tok_per_sec and result.median_input_tok_per_sec > 0:
            result.eta_3b_hours = 3e9 / result.median_input_tok_per_sec / 3600.0
    return result


def expand_config_matrix(matrix: Optional[Dict[str, List[Any]]] = None) -> List[Dict[str, Any]]:
    matrix = matrix or DEFAULT_CONFIG_MATRIX
    keys = list(matrix.keys())
    combos: List[Dict[str, Any]] = []
    for values in itertools.product(*(matrix[k] for k in keys)):
        combos.append(dict(zip(keys, values)))
    return combos


def _safe_print(msg: str) -> None:
    try:
        import sys
        out = getattr(sys, "__stdout__", None) or sys.stdout
        out.write(msg + "\n")
        out.flush()
    except Exception:
        pass


def benchmark_matrix(
    model_factory: Callable[[ModelConfig, TrainConfig], torch.nn.Module],
    loader_factory: Callable[[TrainConfig], Any],
    base_model_cfg: Optional[ModelConfig] = None,
    base_train_cfg: Optional[TrainConfig] = None,
    matrix: Optional[Dict[str, List[Any]]] = None,
    configs: Optional[Sequence[Dict[str, Any]]] = None,
    warmup_updates: int = 20,
    timed_updates: int = 100,
    repeats: int = 3,
    output_path: Optional[str | Path] = "benchmark_results.json",
) -> List[Dict[str, Any]]:
    """Hill-climb over a configuration matrix; saves a ranked table to JSON.

    ``model_factory(model_cfg, train_cfg)`` must build (and compile, when
    ``train_cfg.compile_model`` is set) a fresh model on the target device.
    """
    import copy

    base_model_cfg = base_model_cfg or ModelConfig()
    base_train_cfg = base_train_cfg or TrainConfig()
    combos = list(configs) if configs is not None else expand_config_matrix(matrix)
    results: List[BenchmarkResult] = []
    for combo in combos:
        model_cfg = copy.deepcopy(base_model_cfg)
        train_cfg = copy.deepcopy(base_train_cfg)
        for key, value in combo.items():
            if hasattr(model_cfg, key):
                setattr(model_cfg, key, value)
            if hasattr(train_cfg, key):
                setattr(train_cfg, key, value)
        # Config fields that live on exactly one dataclass.
        if "attn_backend" in combo:
            model_cfg.attn_backend = combo["attn_backend"]
        if "compile_model" in combo:
            train_cfg.compile_model = bool(combo["compile_model"])
        _safe_print(f"[benchmark] config: {combo}")
        try:
            model = model_factory(model_cfg, train_cfg)
            loader = loader_factory(train_cfg)
            result = benchmark_single(
                model, train_cfg, model_cfg, loader, config_label=combo,
                warmup_updates=warmup_updates, timed_updates=timed_updates, repeats=repeats,
            )
        except torch.cuda.OutOfMemoryError as exc:
            result = BenchmarkResult(config=dict(combo), oom=True, error=repr(exc))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            result = BenchmarkResult(config=dict(combo), error=repr(exc))
        results.append(result)
        _safe_print(f"[benchmark] -> ok={result.ok} oom={result.oom} tok/s={result.median_input_tok_per_sec} err={result.error}")
        del_model = None  # keep reference until next iteration frees it implicitly
        _ = del_model

    ranked = sorted(
        (r.to_dict() for r in results),
        key=lambda d: (d["median_input_tok_per_sec"] is not None, d["median_input_tok_per_sec"] or 0.0),
        reverse=True,
    )
    for rank, entry in enumerate(ranked, start=1):
        entry["rank"] = rank
    if output_path is not None:
        save_json(output_path, {"results": ranked})
        _safe_print(f"[benchmark] ranked results saved to {output_path}")
    return ranked


def save_benchmark_results(results: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    save_json(path, {"results": list(results)})
    return Path(path)
