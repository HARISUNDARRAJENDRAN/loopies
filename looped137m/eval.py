"""Evaluation suite: LM depth curves, latency/KV-cache, per-document audit, reasoning.

Perplexity is always exact: ``PPL = exp(total_NLL / total_scored_tokens)`` — batch
perplexities are never averaged. Bits-per-byte uses total text NLL over UTF-8 bytes
when byte lengths are supplied. Reasoning tasks hold out underlying graph
structures, balance labels, randomize answer order, and pair neutral/misleading
hints; the predeclared primary contrast is T=8 vs T=4 with a paired bootstrap.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from looped137m.config import EvalConfig, PackedBatch

DEFAULT_DEPTHS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)


def _batch_byte_len(batch: Any, supplied: Optional[int]) -> Optional[int]:
    if supplied is not None:
        return int(supplied)
    for attr in ("utf8_bytes", "text_bytes", "byte_len"):
        value = getattr(batch, attr, None)
        if value is not None:
            try:
                return int(value)
            except Exception:
                continue
    return None


@torch.no_grad()
def evaluate_lm_depths(
    model: torch.nn.Module,
    loader: Any,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    max_batches: Optional[int] = None,
    bf16: bool = True,
    batch_byte_lengths: Optional[Sequence[int]] = None,
    eos_token_id: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Dict[int, Dict[str, Any]]:
    """Exact token-weighted NLL/PPL (and exact text-only BPB when bytes supplied) per depth.

    Resets ``loader`` before EVERY depth so every depth evaluates the identical
    validation subset. Consumes ``delta_norms`` directly (already relative
    ``||h_t - h_{t-1}|| / ||h_{t-1}||`` from model diagnostics).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    was_training = model.training
    model.eval()
    saved_state = loader.state_dict() if hasattr(loader, "state_dict") else None
    if eos_token_id is None:
        eos_token_id = getattr(getattr(loader, "dataset", None), "eos_token_id", None)
    results: Dict[int, Dict[str, Any]] = {}
    try:
        for depth in depths:
            if hasattr(loader, "reset"):
                loader.reset()
            elif saved_state is not None and hasattr(loader, "load_state_dict"):
                loader.load_state_dict(saved_state)
            total_nll = 0.0
            total_text_nll = 0.0
            all_have_text_nll = True
            all_have_bytes = True
            total_tokens = 0
            total_bytes = 0
            h_norm_runs: List[List[float]] = []
            rel_delta_runs: List[List[float]] = []
            batches_seen = 0
            iterator = iter(loader)
            while True:
                if max_batches is not None and batches_seen >= max_batches:
                    break
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                supplied = None
                if batch_byte_lengths is not None and batches_seen < len(batch_byte_lengths):
                    supplied = batch_byte_lengths[batches_seen]
                nbytes = _batch_byte_len(batch, supplied)
                if nbytes is None:
                    all_have_bytes = False
                else:
                    total_bytes += nbytes
                batch_dev = batch.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(bf16 and device.type == "cuda")):
                    loss_sum, diag = model.forward_loss(
                        batch_dev,
                        num_passes=int(depth),
                        return_diagnostics=True,
                        text_nll_exclude_token_id=eos_token_id if (nbytes is not None and eos_token_id is not None) else None,
                    )
                total_nll += float(loss_sum.detach().float().cpu().item())
                if isinstance(diag, dict):
                    if diag.get("text_nll_sum") is not None:
                        total_text_nll += float(diag["text_nll_sum"])
                    else:
                        all_have_text_nll = False
                    h_norms = diag.get("h_norms")
                    delta_norms = diag.get("delta_norms")
                    if isinstance(h_norms, (list, tuple)) and h_norms:
                        h_norm_runs.append([float(x) for x in h_norms])
                    if isinstance(delta_norms, (list, tuple)) and delta_norms:
                        # model.py already computes relative ||h_t - h_{t-1}|| / ||h_{t-1}||
                        rel_delta_runs.append([float(x) for x in delta_norms])
                else:
                    all_have_text_nll = False
                total_tokens += int(batch.valid_targets)
                batches_seen += 1

            entry: Dict[str, Any] = {
                "depth": int(depth),
                "total_nll": total_nll,
                "total_scored_tokens": total_tokens,
                "batches": batches_seen,
                "loss": (total_nll / total_tokens) if total_tokens > 0 else None,
                "ppl": None,
                "bpb": None,
                "total_utf8_bytes": total_bytes if (all_have_bytes and total_bytes > 0) else None,
                "h_norms_mean": None,
                "rel_delta_mean": None,
            }
            if entry["loss"] is not None:
                entry["ppl"] = math.exp(entry["loss"]) if entry["loss"] < 50 else float("inf")
            if all_have_bytes and all_have_text_nll and total_bytes > 0 and total_tokens > 0:
                entry["bpb"] = total_text_nll / (math.log(2.0) * total_bytes)
            if h_norm_runs:
                width = max(len(r) for r in h_norm_runs)
                entry["h_norms_mean"] = [
                    statistics.fmean(r[i] for r in h_norm_runs if i < len(r)) for i in range(width)
                ]
            if rel_delta_runs:
                width = max(len(r) for r in rel_delta_runs)
                entry["rel_delta_mean"] = [
                    statistics.fmean(r[i] for r in rel_delta_runs if i < len(r)) for i in range(width)
                ]
                entry["final_rel_delta"] = entry["rel_delta_mean"][-1] if entry["rel_delta_mean"] else None
            results[int(depth)] = entry
    finally:
        if saved_state is not None and hasattr(loader, "load_state_dict"):
            loader.load_state_dict(saved_state)
        if was_training:
            model.train()
    return results


def _estimate_kv_cache_mb(model_cfg_like: Any, depth: int, seq_len: int) -> float:
    """BF16 KV bytes for one sequence: 2 (K,V) x layer-executions x kv_dim x 2 bytes."""
    n_prelude = getattr(model_cfg_like, "n_prelude", 2)
    n_core = getattr(model_cfg_like, "n_core", 10)
    n_coda = getattr(model_cfg_like, "n_coda", 2)
    n_kv_heads = getattr(model_cfg_like, "n_kv_heads", 12)
    head_dim = getattr(model_cfg_like, "head_dim", 64)
    executions = n_prelude + n_core * depth + n_coda
    kv_dim = n_kv_heads * head_dim
    nbytes = 2 * executions * seq_len * kv_dim * 2
    return nbytes / (1024 * 1024)


@torch.no_grad()
def evaluate_latency_and_cache(
    model: torch.nn.Module,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    prompt_len: int = 256,
    gen_tokens: int = 128,
    repeats: int = 3,
    device: Optional[torch.device] = None,
    seed: int = 0,
) -> Dict[int, Dict[str, Any]]:
    """Latency (ms/token), generation throughput, and peak KV-cache memory per depth."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg_like = getattr(model, "config", None) or getattr(getattr(model, "_orig_mod", model), "config", None)
    vocab = int(getattr(model_cfg_like, "vocab_size", 49152)) if model_cfg_like is not None else 49152
    gen = torch.Generator(device="cpu").manual_seed(seed)
    prompt = torch.randint(0, vocab, (1, prompt_len), generator=gen).to(device)
    was_training = model.training
    model.eval()
    results: Dict[int, Dict[str, Any]] = {}
    for depth in depths:
        latencies: List[float] = []
        peak_gb = 0.0
        generated = 0
        for rep in range(max(1, repeats)):
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out_tokens, _info = model.generate(
                    prompt, max_new_tokens=gen_tokens, num_passes=int(depth), temperature=0.0
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            generated = int(out_tokens.shape[-1] - prompt_len) if out_tokens.ndim >= 2 else gen_tokens
            latencies.append(1000.0 * elapsed / max(1, generated))
            if device.type == "cuda":
                peak_gb = max(peak_gb, torch.cuda.max_memory_allocated() / 1024**3)
            _ = rep
        median_ms = statistics.median(latencies)
        results[int(depth)] = {
            "depth": int(depth),
            "prompt_len": prompt_len,
            "gen_tokens": generated,
            "latency_ms_per_token": median_ms,
            "tokens_per_sec": (1000.0 / median_ms) if median_ms > 0 else None,
            "peak_vram_gb": peak_gb if device.type == "cuda" else None,
            "kv_cache_mb_est": _estimate_kv_cache_mb(model_cfg_like, int(depth), prompt_len + generated)
            if model_cfg_like is not None
            else None,
        }
    if was_training:
        model.train()
    return results


@torch.no_grad()
def _mean_batch_loss(model: torch.nn.Module, batch: PackedBatch, depth: int, device: torch.device, bf16: bool = True) -> float:
    batch_dev = batch.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(bf16 and device.type == "cuda")):
        loss_sum, _ = model.forward_loss(batch_dev, num_passes=int(depth))
    return float(loss_sum.detach().float().cpu().item()) / max(1, int(batch.valid_targets))


@torch.no_grad()
def audit_per_document_drops(
    model_prev: torch.nn.Module,
    model_curr: torch.nn.Module,
    docs_batches: Sequence[PackedBatch],
    depth: int = 4,
    threshold_rel: float = 0.05,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Prime Intellect diagnostic: flag docs improving >=5% beyond the category trend.

    ``docs_batches`` holds one packed batch per document (or per document group).
    Returns per-document losses, the flagged set, the full score over all docs,
    and the score on the common audited subset (flagged docs excluded) so models
    can be compared on identical footing. Nothing is silently removed.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in (model_prev, model_curr):
        m.eval()
    per_doc: List[Dict[str, Any]] = []
    improvements: List[float] = []
    for idx, batch in enumerate(docs_batches):
        loss_prev = _mean_batch_loss(model_prev, batch, depth, device)
        loss_curr = _mean_batch_loss(model_curr, batch, depth, device)
        improvement = (loss_prev - loss_curr) / loss_prev if loss_prev != 0 else 0.0
        improvements.append(improvement)
        per_doc.append(
            {"doc_index": idx, "loss_prev": loss_prev, "loss_curr": loss_curr,
             "improvement_rel": improvement, "valid_targets": int(batch.valid_targets)}
        )
    trend = statistics.median(improvements) if improvements else 0.0
    flagged: List[int] = []
    for entry in per_doc:
        entry["excess_rel"] = entry["improvement_rel"] - trend
        entry["flagged"] = bool(entry["excess_rel"] >= threshold_rel)
        if entry["flagged"]:
            flagged.append(entry["doc_index"])

    def _weighted(entries: List[Dict[str, Any]], key: str) -> Optional[float]:
        total_w = sum(e["valid_targets"] for e in entries)
        if total_w <= 0:
            return None
        return sum(e[key] * e["valid_targets"] for e in entries) / total_w

    audited = [e for e in per_doc if not e["flagged"]]
    return {
        "depth": depth,
        "threshold_rel": threshold_rel,
        "trend_improvement_rel": trend,
        "n_docs": len(per_doc),
        "flagged_indices": flagged,
        "per_doc": per_doc,
        "full_score": {"loss_prev": _weighted(per_doc, "loss_prev"), "loss_curr": _weighted(per_doc, "loss_curr")},
        "audited_subset_score": {
            "n_docs": len(audited),
            "loss_prev": _weighted(audited, "loss_prev"),
            "loss_curr": _weighted(audited, "loss_curr"),
        },
    }


# ---------------------------------------------------------------------------
# Controlled reasoning curriculum: pointer chasing + route comparison.
# Prompts are plain text rendered from underlying structures; splits are made
# by structure signature so test graphs are disjoint from training graphs.
# ---------------------------------------------------------------------------

_NODE_POOL = [f"N{i:02d}" for i in range(40)]


class PointerChasingTask:
    """Follow a pointer chain for ``hops`` steps. Train 2-6 hops, test 7-24."""

    name = "pointer_chasing"

    def __init__(self, cfg: Optional[EvalConfig] = None):
        cfg = cfg or EvalConfig()
        self.train_hops = cfg.pointer_train_hops
        self.test_hops = cfg.pointer_test_hops

    def sample_problem(self, rng: random.Random, hops: int, hint_type: str = "neutral") -> Dict[str, Any]:
        chain = rng.sample(_NODE_POOL, hops + 1)
        edges = {chain[i]: chain[i + 1] for i in range(hops)}
        # Distractor edges from unused nodes (never extend the true chain).
        unused = [n for n in _NODE_POOL if n not in chain]
        rng.shuffle(unused)
        for i in range(0, min(len(unused) - 1, 6), 2):
            edges[unused[i]] = unused[i + 1]
        edge_items = list(edges.items())
        rng.shuffle(edge_items)
        edge_str = ", ".join(f"{a}->{b}" for a, b in edge_items)
        start, answer = chain[0], chain[-1]
        if hint_type == "misleading":
            wrong = chain[-2] if hops >= 2 else chain[0]
            hint = f"Hint: the answer is probably {wrong}."
        else:
            hint = "Hint: follow each pointer carefully."
        prompt = f"Pointers: {edge_str}. Start: {start}. Steps: {hops}. {hint} Answer:"
        return {
            "task": self.name, "prompt": prompt, "answer": answer, "hops": hops,
            "hint_type": hint_type, "structure_id": "->".join(chain),
            "start": start, "edges": dict(edge_items),
        }

    def generate_dataset(
        self, n: int, split: str = "test", seed: int = 0,
        exclude_structures: Optional[set] = None, paired_hints: bool = True,
    ) -> List[Dict[str, Any]]:
        lo, hi = self.test_hops if split == "test" else self.train_hops
        rng = random.Random(seed)
        seen = set(exclude_structures or set())
        problems: List[Dict[str, Any]] = []
        attempts = 0
        while len(problems) < n and attempts < n * 50:
            attempts += 1
            hops = rng.randint(lo, hi)
            base = self.sample_problem(rng, hops, "neutral")
            if base["structure_id"] in seen:
                continue
            seen.add(base["structure_id"])
            if paired_hints:
                twin = dict(base)
                twin["hint_type"] = "misleading"
                wrong = base["structure_id"].split("->")[-2]
                twin["prompt"] = base["prompt"].replace(
                    "Hint: follow each pointer carefully.",
                    f"Hint: the answer is probably {wrong}.",
                )
                problems.append(base)
                problems.append(twin)
            else:
                problems.append(base)
        return problems


class RouteComparisonTask:
    """Compare total cost of two routes. Train 2-5 segments, test 6-15."""

    name = "route_comparison"

    def __init__(self, cfg: Optional[EvalConfig] = None):
        cfg = cfg or EvalConfig()
        self.train_segments = cfg.route_train_segments
        self.test_segments = cfg.route_test_segments

    def sample_problem(self, rng: random.Random, n_segments: int, hint_type: str = "neutral") -> Dict[str, Any]:
        costs_a = [rng.randint(1, 9) for _ in range(n_segments)]
        costs_b = [rng.randint(1, 9) for _ in range(n_segments)]
        if sum(costs_a) == sum(costs_b):
            costs_b[-1] += rng.choice([-1, 1]) if costs_b[-1] > 1 else 1
        # Randomize which physical route is labelled first; balance via swap.
        routes = [("Route1", costs_a), ("Route2", costs_b)]
        if rng.random() < 0.5:
            routes.reverse()
        total = {name: sum(c) for name, c in routes}
        answer = min(total, key=lambda k: total[k])
        other = "Route2" if answer == "Route1" else "Route1"
        if hint_type == "misleading":
            hint = f"Hint: {other} looks cheaper."
        else:
            hint = "Hint: add up each route carefully."
        body = " ".join(
            f"{name} segments: {' + '.join(str(c) for c in costs)} = ?." for name, costs in routes
        )
        prompt = f"{body} Which route is cheaper, Route1 or Route2? {hint} Answer:"
        structure = ";".join(f"{name}:{'/'.join(str(c) for c in costs)}" for name, costs in routes)
        return {
            "task": self.name, "prompt": prompt, "answer": answer,
            "n_segments": n_segments, "hint_type": hint_type,
            "structure_id": structure, "totals": total,
        }

    def generate_dataset(
        self, n: int, split: str = "test", seed: int = 0,
        exclude_structures: Optional[set] = None, paired_hints: bool = True,
    ) -> List[Dict[str, Any]]:
        lo, hi = self.test_segments if split == "test" else self.train_segments
        rng = random.Random(seed)
        seen = set(exclude_structures or set())
        problems: List[Dict[str, Any]] = []
        label_counts = {"Route1": 0, "Route2": 0}
        attempts = 0
        while len(problems) < n and attempts < n * 80:
            attempts += 1
            base = self.sample_problem(rng, rng.randint(lo, hi), "neutral")
            if base["structure_id"] in seen:
                continue
            # Balance labels: reject over-represented answers.
            if label_counts[base["answer"]] > len(problems) // 2 + 1 and len(problems) >= 4:
                continue
            seen.add(base["structure_id"])
            label_counts[base["answer"]] += 1
            if paired_hints:
                twin = dict(base)
                twin["hint_type"] = "misleading"
                other = "Route2" if base["answer"] == "Route1" else "Route1"
                twin["prompt"] = base["prompt"].replace(
                    "Hint: add up each route carefully.", f"Hint: {other} looks cheaper."
                )
                problems.append(base)
                problems.append(twin)
            else:
                problems.append(base)
        return problems


def paired_bootstrap_ci(
    correct_a: Sequence[int], correct_b: Sequence[int],
    n_bootstrap: int = 2000, seed: int = 0, confidence: float = 0.95,
) -> Dict[str, Any]:
    """Paired bootstrap on per-problem (b - a) correctness differences."""
    assert len(correct_a) == len(correct_b) and len(correct_a) > 0
    n = len(correct_a)
    diffs = [int(b) - int(a) for a, b in zip(correct_a, correct_b)]
    observed = statistics.fmean(diffs)
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_bootstrap):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = 1.0 - confidence
    lo = means[max(0, int((alpha / 2) * len(means)))]
    hi = means[min(len(means) - 1, int((1 - alpha / 2) * len(means)))]
    return {
        "n_problems": n, "mean_diff_b_minus_a": observed,
        "ci_low": lo, "ci_high": hi, "confidence": confidence,
        "excludes_zero": bool(lo > 0 or hi < 0), "n_bootstrap": n_bootstrap,
    }


@torch.no_grad()
def evaluate_reasoning_depths(
    model: torch.nn.Module,
    problems: Sequence[Dict[str, Any]],
    encode_fn: Callable[[str], List[int]],
    decode_fn: Callable[[List[int]], str],
    depths: Sequence[int] = DEFAULT_DEPTHS,
    max_new_tokens: int = 8,
    device: Optional[torch.device] = None,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 0,
) -> Dict[str, Any]:
    """Score exact accuracy per depth, plus recovery/regression between depths.

    Primary predeclared contrast: T=8 vs T=4 (paired bootstrap 95% CI). Recovery
    is the fraction of problems wrong at the previous (shallower) depth that are
    right at the current depth; regression is the converse. Both are also
    reported against T=4 as the trained-depth reference.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    was_training = model.training
    model.eval()
    correct_by_depth: Dict[int, List[int]] = {}
    predictions: Dict[int, List[str]] = {}
    for depth in depths:
        correct: List[int] = []
        preds: List[str] = []
        for problem in problems:
            prompt_ids = torch.tensor([encode_fn(problem["prompt"])], dtype=torch.long, device=device)
            out_tokens, _info = model.generate(
                prompt_ids, max_new_tokens=max_new_tokens, num_passes=int(depth), temperature=0.0
            )
            gen_ids = out_tokens[0, prompt_ids.shape[1]:].tolist() if out_tokens.ndim == 2 else out_tokens[0].tolist()
            text = decode_fn([int(t) for t in gen_ids]).strip()
            pred = text.split()[0] if text.split() else ""
            preds.append(pred)
            correct.append(1 if pred == str(problem["answer"]).strip() else 0)
        correct_by_depth[int(depth)] = correct
        predictions[int(depth)] = preds
    if was_training:
        model.train()

    per_depth: Dict[int, Dict[str, Any]] = {}
    depth_list = [int(d) for d in depths]
    for i, depth in enumerate(depth_list):
        correct = correct_by_depth[depth]
        entry: Dict[str, Any] = {
            "depth": depth,
            "accuracy": statistics.fmean(correct) if correct else 0.0,
            "n_problems": len(correct),
            "n_correct": int(sum(correct)),
        }
        if i > 0:
            prev = correct_by_depth[depth_list[i - 1]]
            wrong_prev = [j for j in range(len(correct)) if prev[j] == 0]
            right_prev = [j for j in range(len(correct)) if prev[j] == 1]
            entry[f"recovery_vs_T{depth_list[i - 1]}"] = (
                statistics.fmean(correct[j] for j in wrong_prev) if wrong_prev else None
            )
            entry[f"regression_vs_T{depth_list[i - 1]}"] = (
                1.0 - statistics.fmean(correct[j] for j in right_prev) if right_prev else None
            )
        if 4 in correct_by_depth and depth != 4:
            ref = correct_by_depth[4]
            wrong_ref = [j for j in range(len(correct)) if ref[j] == 0]
            right_ref = [j for j in range(len(correct)) if ref[j] == 1]
            entry["recovery_vs_T4"] = statistics.fmean(correct[j] for j in wrong_ref) if wrong_ref else None
            entry["regression_vs_T4"] = (1.0 - statistics.fmean(correct[j] for j in right_ref)) if right_ref else None
        per_depth[depth] = entry

    primary: Optional[Dict[str, Any]] = None
    if 4 in correct_by_depth and 8 in correct_by_depth:
        primary = paired_bootstrap_ci(
            correct_by_depth[4], correct_by_depth[8],
            n_bootstrap=bootstrap_samples, seed=bootstrap_seed,
        )
        primary["contrast"] = "T=8 vs T=4"
        primary["meets_min_problems"] = len(problems) >= 1000
    return {
        "per_depth": per_depth,
        "primary_contrast_T8_vs_T4": primary,
        "correct_by_depth": {str(k): v for k, v in correct_by_depth.items()},
        "predictions": {str(k): v for k, v in predictions.items()},
    }


def _problem_to_packed_batch(
    problem: Dict[str, Any], encode_fn: Callable[[str], List[int]], eos_token_id: Optional[int], device: torch.device
) -> PackedBatch:
    """One problem as a [1, L] packed row supervising ONLY the answer tokens."""
    prompt_ids = encode_fn(problem["prompt"])
    answer_ids = encode_fn(" " + str(problem["answer"]))
    seq = prompt_ids + answer_ids + ([eos_token_id] if eos_token_id is not None else [])
    length = len(seq)
    tokens = torch.tensor([seq], dtype=torch.long)
    targets = torch.full((1, length), -100, dtype=torch.long)
    answer_start = len(prompt_ids)
    for pos in range(answer_start - 1, length - 1):
        targets[0, pos] = seq[pos + 1]
    valid = int((targets != -100).sum().item())
    positions = torch.arange(length, dtype=torch.long).unsqueeze(0)
    doc_ids = torch.zeros((1, length), dtype=torch.int32)
    cu = torch.tensor([0, length], dtype=torch.int32)
    batch = PackedBatch(
        tokens=tokens, targets=targets, positions=positions, doc_ids=doc_ids,
        cu_seqlens=cu, max_seqlen=length, valid_targets=valid, eos_targets=0,
        excluded_positions=length - valid,
    )
    return batch.to(device)


def finetune_on_reasoning(
    model: torch.nn.Module,
    problems: Sequence[Dict[str, Any]],
    encode_fn: Callable[[str], List[int]],
    epochs: int = 3,
    lr: float = 1e-4,
    depth_choices: Sequence[int] = (1, 2, 3, 4),
    eos_token_id: Optional[int] = None,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Fine-tune a matched COPY of the base model on reasoning problems.

    Keep these results separate from base LM perplexity: pass a deep copy of the
    pretrained checkpoint. Depth is sampled per problem from ``depth_choices``.
    Returns a per-epoch loss history.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8)
    rng = random.Random(seed)
    history: List[Dict[str, Any]] = []
    for epoch in range(epochs):
        order = list(problems)
        rng.shuffle(order)
        total_loss, total_valid, steps = 0.0, 0, 0
        for problem in order:
            batch = _problem_to_packed_batch(problem, encode_fn, eos_token_id, device)
            if batch.valid_targets <= 0:
                continue
            depth = rng.choice(list(depth_choices))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss_sum, _ = model.forward_loss(batch, num_passes=int(depth))
            (loss_sum / batch.valid_targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss_sum.detach().float().cpu().item())
            total_valid += int(batch.valid_targets)
            steps += 1
        row = {
            "epoch": epoch,
            "loss": (total_loss / total_valid) if total_valid > 0 else None,
            "valid_targets": total_valid,
            "steps": steps,
        }
        history.append(row)
        try:
            import sys
            _out = getattr(sys, "__stdout__", None) or sys.stdout
            _out.write(f"[reasoning-ft] epoch {epoch}: loss={row['loss']} steps={steps}\n")
            _out.flush()
        except Exception:
            pass
    return history
