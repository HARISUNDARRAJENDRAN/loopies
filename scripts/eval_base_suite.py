"""Frozen base-model evaluation suite: T=1..16 LM metrics, 8 qualitative probes, and 96-item eval-only benchmark.

Strictly evaluation-only (pure pretraining domain). Supports both CPU (local step-45000 check)
and CUDA BF16 (full 5M val / WikiText-103 / sealed test on RTX PRO 6000).
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from looped137m.config import ModelConfig
from looped137m.dataloader import PackedDataLoader, PackedShardDataset
from looped137m.model import LoopedDecoderLM

ORIGINAL_8_PROBES: List[Tuple[str, str]] = [
    ("science_fact", "Photosynthesis is the biological process by which green plants convert sunlight into"),
    ("physics", "According to Newton's second law of motion, the acceleration of an object depends on"),
    ("history", "The Industrial Revolution began in Great Britain in the late eighteenth century because"),
    ("math_step", "To solve the linear equation 3x + 7 = 22, we first subtract 7 from both sides to get"),
    ("code_py", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n <= 1:\n        return"),
    ("world_geo", "The capital city of France is Paris, while the capital city of Japan is"),
    ("multi_hop", "Alice handed the blue key to Bob. Bob placed the blue key inside the wooden box. Later, Carol opened the wooden box and found the"),
    ("long_ctx_list", "In a small town, there are four students: Mia studies biology, Liam studies chemistry, Noah studies physics, and Emma studies astronomy. When asked what Liam studies, the teacher answered that Liam studies"),
]


def build_frozen_96_benchmark(seed: int = 20261231) -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic frozen 96-item eval-only base-model benchmark (32 x 3 families)."""
    rng = random.Random(seed)

    # Family 1: 32 entity-binding permutations (4 distinct names & 4 distinct subjects/cities/instruments)
    names_pool = ["Ava", "Ben", "Clara", "David", "Elena", "Felix", "Grace", "Hugo", "Iris", "Jack", "Kira", "Leo", "Maya", "Nora", "Owen", "Priya"]
    subjects_pool = ["biology", "chemistry", "physics", "astronomy", "geology", "history", "economics", "botany", "music", "linguistics", "painting", "geometry"]
    entity_items = []
    for i in range(32):
        ns = rng.sample(names_pool, 4)
        ss = rng.sample(subjects_pool, 4)
        target_idx = i % 4
        t_name, t_subj = ns[target_idx], ss[target_idx]
        prompt = (
            f"At the academy, there are four students: "
            f"{ns[0]} studies {ss[0]}, {ns[1]} studies {ss[1]}, {ns[2]} studies {ss[2]}, "
            f"and {ns[3]} studies {ss[3]}. When asked what {t_name} studies, the advisor said that {t_name} studies"
        )
        entity_items.append({"id": f"ent_{i:02d}", "prompt": prompt, "expected": t_subj, "distractors": [s for s in ss if s != t_subj]})

    # Family 2: 32 unseen single-step linear equation substitutions (ax + b = c -> ax = c-b)
    math_items = []
    for i in range(32):
        a = rng.randint(2, 9)
        x = rng.randint(2, 12)
        b = rng.randint(3, 19)
        c = a * x + b
        rhs = a * x
        prompt = f"To solve the linear equation {a}x + {b} = {c}, we subtract {b} from both sides to get"
        math_items.append({
            "id": f"math_{i:02d}",
            "prompt": prompt,
            "expected_rhs": str(rhs),
            "expected_eq": f"{a}x = {rhs}",
            "a": a, "b": b, "c": c, "rhs": rhs,
        })

    # Family 3: 32 raw Python base-case completions
    py_templates = [
        ("def factorial(n):\n    if n <= 1:\n        return", "1"),
        ("def identity(x):\n    return", "x"),
        ("def is_zero(n):\n    if n == 0:\n        return", "True"),
        ("def is_empty(items):\n    if len(items) == 0:\n        return", "True"),
        ("def sum_to_zero(n):\n    if n <= 0:\n        return", "0"),
        ("def double_val(k):\n    return 2 *", "k"),
        ("def first_elem(arr):\n    return arr[", "0"),
        ("def clamp_neg(v):\n    if v < 0:\n        return", "0"),
    ]
    code_items = []
    var_names = ["n", "x", "val", "num", "k", "m", "t", "count"]
    for i in range(32):
        tmpl, exp = py_templates[i % len(py_templates)]
        v = var_names[i % len(var_names)]
        if i >= len(py_templates):
            # Vary function & parameter names deterministically
            fn_suffix = f"_{i}"
            p = re.sub(r"def (\w+)\(", rf"def \1{fn_suffix}(", tmpl)
            if "(n)" in p:
                p = p.replace("(n)", f"({v})").replace(" n ", f" {v} ")
            code_items.append({"id": f"code_{i:02d}", "prompt": p, "expected": exp})
        else:
            code_items.append({"id": f"code_{i:02d}", "prompt": tmpl, "expected": exp})

    return {"entity_binding": entity_items, "algebra_step": math_items, "python_prefix": code_items}


def strip_orig_mod(sd: dict) -> dict:
    return {".".join(p for p in k.split(".") if p != "_orig_mod"): v for k, v in sd.items()}


def load_model_from_ckpt(ckpt_dir: pathlib.Path, device: str = "cpu", attn_backend: Optional[str] = None) -> Tuple[LoopedDecoderLM, Dict[str, Any]]:
    cfg_blob = json.loads((ckpt_dir / "config.json").read_text())
    mcfg = ModelConfig(**cfg_blob["model_config"])
    if attn_backend is not None:
        mcfg.attn_backend = attn_backend
    elif device == "cpu":
        mcfg.attn_backend = "sdpa_dense"
    model = LoopedDecoderLM(mcfg)
    raw_sd = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
    if "model_state_dict" in raw_sd:
        raw_sd = raw_sd["model_state_dict"]
    model.load_state_dict(strip_orig_mod(raw_sd), strict=True)
    model.to(device)
    model.eval()
    return model, cfg_blob


def rep4_fraction(token_ids: List[int]) -> float:
    ngrams = [tuple(token_ids[i : i + 4]) for i in range(max(0, len(token_ids) - 3))]
    return 1.0 - (len(set(ngrams)) / len(ngrams)) if ngrams else 0.0


@torch.no_grad()
def evaluate_8_probes(model: LoopedDecoderLM, tok, depths: Sequence[int] = (1, 2, 3, 4, 8), device: str = "cpu") -> Dict[str, Any]:
    results = []
    rep4_by_T: Dict[int, List[float]] = {int(T): [] for T in depths}
    for name, prompt in ORIGINAL_8_PROBES:
        ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        entry = {"name": name, "prompt": prompt, "depths": {}}
        for T in depths:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                hidden, diag = model.forward_hidden(x, num_passes=T, return_diagnostics=True)
                logits = F.linear(hidden[:, -1], model.embed.weight)[0].float()
            probs = F.softmax(logits, dim=-1)
            ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
            top_p, top_i = torch.topk(probs, 5)
            gen, _ = model.generate(x, max_new_tokens=32, num_passes=T, temperature=0.0, eos_token_id=tok.eos_token_id)
            cont_ids = gen[0, len(ids):].tolist()
            r4 = rep4_fraction(cont_ids)
            rep4_by_T[int(T)].append(r4)
            entry["depths"][str(T)] = {
                "entropy": round(ent, 4),
                "top5": [{"token": tok.decode([int(i)]), "prob": round(float(p), 4)} for p, i in zip(top_p.tolist(), top_i.tolist())],
                "greedy_32": tok.decode(cont_ids),
                "rep4": round(r4, 4),
                "hit_eos": tok.eos_token_id in cont_ids,
                "h_norms": [round(float(v), 3) for v in (diag.get("h_norms") or [])],
                "delta_norms": [round(float(v), 4) for v in (diag.get("delta_norms") or [])],
            }
        results.append(entry)
    return {
        "probes": results,
        "mean_rep4": {str(T): round(float(np.mean(vals)), 4) for T, vals in rep4_by_T.items()},
    }


@torch.no_grad()
def evaluate_96_benchmark(model: LoopedDecoderLM, tok, depth: int = 3, device: str = "cpu") -> Dict[str, Any]:
    bench = build_frozen_96_benchmark()
    scores: Dict[str, Any] = {}
    total_hits = 0
    total_n = 0

    # 1. Entity binding: exact first-word match on greedy 4-token continuation AND probability rank among 4 subjects
    ent_hits = 0
    ent_rank1 = 0
    for item in bench["entity_binding"]:
        ids = tok.encode(item["prompt"], add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            hidden, _ = model.forward_hidden(x, num_passes=depth)
            logits = F.linear(hidden[:, -1], model.embed.weight)[0].float()
        probs = F.softmax(logits, dim=-1)
        # First token of " " + subject
        exp_tid = tok.encode(" " + item["expected"], add_special_tokens=False)[0]
        dist_tids = [tok.encode(" " + d, add_special_tokens=False)[0] for d in item["distractors"]]
        if probs[exp_tid].item() > max(probs[dt].item() for dt in dist_tids):
            ent_rank1 += 1
        gen, _ = model.generate(x, max_new_tokens=4, num_passes=depth, temperature=0.0, eos_token_id=tok.eos_token_id)
        pred_txt = tok.decode(gen[0, len(ids):].tolist()).strip().lower()
        if pred_txt.startswith(item["expected"].lower()):
            ent_hits += 1
    scores["entity_binding"] = {
        "exact_match": ent_hits,
        "forced_choice_4way": ent_rank1,
        "total": 32,
        "acc": round(ent_hits / 32.0, 4),
        "forced_choice_acc": round(ent_rank1 / 32.0, 4),
    }
    total_hits += ent_hits; total_n += 32

    # 2. Algebra step: greedy 10-token continuation contains "<a >x = <rhs>" or "<a >x=<rhs>"
    math_hits = 0
    for item in bench["algebra_step"]:
        ids = tok.encode(item["prompt"], add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen, _ = model.generate(x, max_new_tokens=10, num_passes=depth, temperature=0.0, eos_token_id=tok.eos_token_id)
        pred_txt = tok.decode(gen[0, len(ids):].tolist())
        norm = re.sub(r"\s+", "", pred_txt)
        target_norm = f"{item['a']}x={item['rhs']}"
        if target_norm in norm:
            math_hits += 1
    scores["algebra_step"] = {"exact_match": math_hits, "total": 32, "acc": round(math_hits / 32.0, 4)}
    total_hits += math_hits; total_n += 32

    # 3. Python base-case prefix: greedy 6-token continuation starts with expected token (stripped)
    code_hits = 0
    for item in bench["python_prefix"]:
        ids = tok.encode(item["prompt"], add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen, _ = model.generate(x, max_new_tokens=6, num_passes=depth, temperature=0.0, eos_token_id=tok.eos_token_id)
        pred_txt = tok.decode(gen[0, len(ids):].tolist()).strip()
        first_line = pred_txt.splitlines()[0].strip() if pred_txt else ""
        # Match standalone expected token (e.g., "1", "True", "0", "x", "0]")
        if first_line == item["expected"] or first_line.startswith(item["expected"] + "]") or first_line.startswith(item["expected"] + "\n"):
            code_hits += 1
    scores["python_prefix"] = {"exact_match": code_hits, "total": 32, "acc": round(code_hits / 32.0, 4)}
    total_hits += code_hits; total_n += 32

    scores["aggregate"] = {"exact_match": total_hits, "total": total_n, "acc": round(total_hits / total_n, 4)}
    return scores


def paired_block_bootstrap(
    nll_cand: np.ndarray,
    nll_base: np.ndarray,
    counts: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Token-weighted paired block bootstrap 95% CI on ΔNLL = L_cand - L_base."""
    rng = np.random.default_rng(seed)
    B = len(counts)
    obs = float((nll_cand.sum() - nll_base.sum()) / counts.sum())
    idx = rng.integers(0, B, size=(n_resamples, B))
    d_sums = (nll_cand - nll_base)[idx].sum(axis=1)
    c_sums = counts[idx].sum(axis=1)
    deltas = d_sums / c_sums
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta_nll": round(obs, 6), "ci95_lo": round(float(lo), 6), "ci95_hi": round(float(hi), 6)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-96", type=int, default=3)
    ap.add_argument("--run-8", action="store_true")
    ap.add_argument("--run-96", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ckpt_dir = pathlib.Path(args.ckpt)
    model, cfg_blob = load_model_from_ckpt(ckpt_dir, device=args.device)
    tok = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M",
        revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    )
    out: Dict[str, Any] = {"ckpt": str(ckpt_dir), "step": cfg_blob.get("step"), "device": args.device}
    if args.run_8:
        out["probes_8"] = evaluate_8_probes(model, tok, depths=(1, 2, 3, 4, 8), device=args.device)
    if args.run_96:
        out["bench_96_T3"] = evaluate_96_benchmark(model, tok, depth=args.depth_96, device=args.device)
    out["elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "probes_8"}, indent=2))


if __name__ == "__main__":
    main()
