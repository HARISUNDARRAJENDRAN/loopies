"""Build an audited, deduplicated, contamination-free 510M-token pure-pretraining Stage-2 mixture.

Mixture (pure raw pretraining documents only — ZERO instruction/chat/SFT data):
  - 85% (433.5M tok): Fresh unseen FineWeb-Edu (sample/10BT shards >= 00006)
  -  7% ( 35.7M tok): Clean Wikipedia (20231101.en), STRICTLY 13-gram decontaminated vs WT-103 + val + test
  -  5% ( 25.5M tok): Raw STEM/Math exposition (HuggingFaceTB/finemath, finemath-4plus)
  -  3% ( 15.3M tok): Raw Python source code (bigcode/the-stack-smol-xl python / codeparrot-clean)

Writes standard PackedShardDataset uint16 shards (tokens_XXXXX.bin + doc_ends_XXXXX.npy + manifest.json).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import random
import re
import time
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from looped137m.data_prep import get_c_lib

TOKENIZER_ID = "HuggingFaceTB/SmolLM2-135M"
TOKENIZER_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def _rolling_hashes_u64(tokens: np.ndarray, n: int) -> np.ndarray:
    """C-accelerated (or vectorized fallback) 64-bit polynomial rolling hashes for uint16 tokens."""
    arr = np.ascontiguousarray(tokens, dtype=np.uint16)
    L = len(arr)
    if L < n or n <= 0:
        return np.empty(0, dtype=np.uint64)
    out = np.empty(L - n + 1, dtype=np.uint64)
    lib = get_c_lib()
    if lib is not None:
        lib.rolling_hashes_u64(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_size_t(L),
            ctypes.c_size_t(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out
    base = 1000003
    mask64 = (1 << 64) - 1
    bn = pow(base, n, 1 << 64)
    h = 0
    for i in range(n):
        h = (h * base + int(arr[i])) & mask64
    out[0] = h
    for i in range(n, L):
        h = ((h * base + int(arr[i])) - int(arr[i - n]) * bn) & mask64
        out[i - n + 1] = h
    return out


def build_eval_ngram_sets(
    eval_dirs: Dict[str, pathlib.Path],
    n_strict: int = 13,
    n_quar: int = 32,
    require_nonempty: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Build exact sorted uint64 stride-1 13-gram and 32-gram rolling hash indices from val, sealed test, and WikiText-103."""
    chunks13: List[np.ndarray] = []
    chunks32: List[np.ndarray] = []
    split_tokens: Dict[str, int] = {}
    for name, d in eval_dirs.items():
        tok_count = 0
        if d.exists():
            for bin_p in sorted(d.rglob("tokens_*.bin")):
                arr = np.fromfile(bin_p, dtype=np.uint16)
                tok_count += int(len(arr))
                doc_p = bin_p.with_name(bin_p.name.replace("tokens_", "doc_ends_").replace(".bin", ".npy"))
                ends = np.load(doc_p).tolist() if doc_p.exists() else [len(arr)]
                start = 0
                for end in ends:
                    seg = arr[start:end]
                    start = int(end)
                    if len(seg) >= n_strict:
                        chunks13.append(_rolling_hashes_u64(seg, n_strict))
                    if len(seg) >= n_quar:
                        chunks32.append(_rolling_hashes_u64(seg, n_quar))
        split_tokens[name] = tok_count
        if require_nonempty and tok_count == 0:
            raise RuntimeError(f"Decontamination eval split '{name}' has 0 tokens under {d} — refusing to build mix without strict decontamination!")
    s13 = np.unique(np.concatenate(chunks13)) if chunks13 else np.empty(0, dtype=np.uint64)
    s32 = np.unique(np.concatenate(chunks32)) if chunks32 else np.empty(0, dtype=np.uint64)
    return s13, s32, split_tokens


def has_ngram_hit(ids: List[int], sorted_h: np.ndarray, n: int) -> bool:
    if len(ids) < n or len(sorted_h) == 0:
        return False
    arr = np.asarray(ids, dtype=np.uint16)
    hashes = _rolling_hashes_u64(arr, n)
    pos = np.searchsorted(sorted_h, hashes, side="left")
    in_bounds = pos < len(sorted_h)
    if not np.any(in_bounds):
        return False
    return bool(np.any(sorted_h[pos[in_bounds]] == hashes[in_bounds]))


def is_repetitive_boilerplate(ids: List[int], max_rep4: float = 0.55) -> bool:
    if len(ids) < 64:
        return False
    ngrams = [
        (ids[i], ids[i + 1], ids[i + 2], ids[i + 3])
        for i in range(0, len(ids) - 3, 2)
    ]
    if not ngrams:
        return False
    rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
    return rep4 > max_rep4


def iter_fineweb_fresh(hf_token: str | None) -> Iterable[str]:
    """Stream fresh unseen FineWeb-Edu sample/10BT parquet files (shards 00006..00013)."""
    api = HfApi(token=hf_token)
    files = sorted(
        f for f in api.list_repo_files(FINEWEB_REPO, repo_type="dataset", revision=FINEWEB_REV)
        if f.startswith("sample/10BT/") and f.endswith(".parquet")
    )
    # Stage-1 3.02B corpus consumed early shards (00000..00004); start strictly from shard 6+
    fresh_files = [f for f in files if int(re.search(r"(\d+)_(\d+)\.parquet", f).group(1)) >= 6] if any(re.search(r"(\d+)_(\d+)\.parquet", f) for f in files) else files[6:]
    for rel in fresh_files:
        p = hf_hub_download(FINEWEB_REPO, rel, repo_type="dataset", revision=FINEWEB_REV, token=hf_token)
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for txt in tbl["text"].to_pylist():
                if txt and len(txt) >= 200:
                    yield txt


def iter_wikipedia_en(hf_token: str | None) -> Iterable[str]:
    api = HfApi(token=hf_token)
    files = sorted(
        f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
        if f.startswith("20231101.en/") and f.endswith(".parquet")
    )
    rng = random.Random(20261231)
    rng.shuffle(files)
    for rel in files:
        p = hf_hub_download("wikimedia/wikipedia", rel, repo_type="dataset", token=hf_token)
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["title", "text"])
            titles = tbl["title"].to_pylist()
            texts = tbl["text"].to_pylist()
            for title, txt in zip(titles, texts):
                if txt and len(txt) >= 400:
                    yield f"{title}\n\n{txt}" if title else txt


def iter_finemath(hf_token: str | None) -> Iterable[str]:
    api = HfApi(token=hf_token)
    files = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
        if f.startswith("finemath-4plus/") and f.endswith(".parquet")
    )
    if not files:
        files = sorted(
            f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
            if f.startswith("finemath-3plus/") and f.endswith(".parquet")
        )
    for rel in files:
        p = hf_hub_download("HuggingFaceTB/finemath", rel, repo_type="dataset", token=hf_token)
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for txt in tbl["text"].to_pylist():
                if txt and len(txt) >= 200:
                    yield txt


def iter_python_raw(hf_token: str | None) -> Iterable[str]:
    """Stream raw permissively licensed Python source from bigcode/the-stack-smol-xl or codeparrot-clean."""
    try:
        p = hf_hub_download("bigcode/the-stack-smol-xl", "data/python/data.json", repo_type="dataset", token=hf_token)
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                code = obj.get("content") or obj.get("code") or ""
                if 200 <= len(code) <= 30000:
                    yield code
    except Exception:
        import gzip
        for idx in range(1, 10):
            p = hf_hub_download("codeparrot/codeparrot-clean", f"file-{idx:012d}.json.gz", repo_type="dataset", token=hf_token)
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    code = obj.get("content") or ""
                    if 200 <= len(code) <= 30000:
                        yield code


def prepare_stage2_mix(
    out_dir: pathlib.Path,
    eval_root: pathlib.Path,
    total_tokens: int = 510_000_000,
    fractions: Dict[str, float] | None = None,
    shard_tokens: int = 102_000_000,
    seed: int = 20261231,
    log=print,
) -> Dict[str, object]:
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    if fractions is None:
        fractions = {"fineweb_fresh": 0.85, "wikipedia_decontam": 0.07, "finemath": 0.05, "python_raw": 0.03}

    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    eos_id = int(tok.eos_token_id)

    log("Building exact stride-1 eval decontamination hash sets (val + sealed test + WikiText-103)...")
    eval_dirs = {
        "val": eval_root / "val",
        "test": eval_root / "test",
        "wikitext103": eval_root / "transfer/wikitext103",
    }
    s13, s32, split_tokens = build_eval_ngram_sets(eval_dirs, n_strict=13, n_quar=32, require_nonempty=True)
    log(
        f"Loaded exact decontamination index: {len(s13):,} 13-grams, {len(s32):,} 32-grams "
        f"from {split_tokens} ({time.time()-t0:.1f}s)"
    )

    targets = {k: int(total_tokens * v) for k, v in fractions.items()}
    iters = {
        "fineweb_fresh": iter(iter_fineweb_fresh(hf_token)),
        "wikipedia_decontam": iter(iter_wikipedia_en(hf_token)),
        "finemath": iter(iter_finemath(hf_token)),
        "python_raw": iter(iter_python_raw(hf_token)),
    }
    counts = {k: 0 for k in targets}
    docs_kept = {k: 0 for k in targets}
    docs_dropped_contam = {k: 0 for k in targets}
    docs_dropped_rep = {k: 0 for k in targets}
    docs_dropped_dup = {k: 0 for k in targets}
    seen_hashes: Set[bytes] = set()

    # Open 5 interleaved shard writers so every shard gets the exact 85/7/5/3% mix
    n_shards = max(1, (total_tokens + shard_tokens - 1) // shard_tokens)
    shard_files = [open(train_dir / f"tokens_{i:05d}.bin", "wb") for i in range(n_shards)]
    shard_lens = [0] * n_shards
    shard_doc_ends: List[List[int]] = [[] for _ in range(n_shards)]
    rng = random.Random(seed)

    active_sources = [k for k, t in targets.items() if t > 0]
    BATCH_DOCS = 256

    while active_sources:
        # Weighted pick proportional to remaining token deficit so all sources interleave smoothly
        weights = [max(0, targets[k] - counts[k]) for k in active_sources]
        if sum(weights) <= 0:
            break
        src = rng.choices(active_sources, weights=weights, k=1)[0]
        raw_batch = []
        it = iters[src]
        for _ in range(BATCH_DOCS):
            try:
                raw_batch.append(next(it))
            except StopIteration:
                break
        if not raw_batch:
            log(f"WARNING: source {src} exhausted at {counts[src]:,}/{targets[src]:,} tokens; reallocating remainder to fineweb_fresh")
            rem = max(0, targets[src] - counts[src])
            if "fineweb_fresh" in targets and src != "fineweb_fresh":
                targets["fineweb_fresh"] += rem
            active_sources.remove(src)
            continue

        # Exact hash dedup before tokenizing
        uniq_batch = []
        for txt in raw_batch:
            h = hashlib.blake2b(txt.encode("utf-8", errors="ignore"), digest_size=16).digest()
            if h in seen_hashes:
                docs_dropped_dup[src] += 1
                continue
            seen_hashes.add(h)
            uniq_batch.append(txt)
        if not uniq_batch:
            continue

        enc = tok(uniq_batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            if len(ids) < 32:
                continue
            if is_repetitive_boilerplate(ids, max_rep4=0.55 if src != "python_raw" else 0.70):
                docs_dropped_rep[src] += 1
                continue
            # Strict 13-gram exclusion on Wikipedia (prevent WikiText-103 leakage), 32-gram exclusion on all others
            if src == "wikipedia_decontam":
                if has_ngram_hit(ids, s13, 13):
                    docs_dropped_contam[src] += 1
                    continue
            else:
                if has_ngram_hit(ids, s32, 32):
                    docs_dropped_contam[src] += 1
                    continue

            ids_eos = ids + [eos_id]
            arr = np.asarray(ids_eos, dtype=np.uint16)
            si = rng.randrange(n_shards)
            shard_files[si].write(arr.tobytes())
            shard_lens[si] += len(arr)
            shard_doc_ends[si].append(shard_lens[si])
            counts[src] += len(arr)
            docs_kept[src] += 1
            if counts[src] >= targets[src]:
                if src in active_sources:
                    active_sources.remove(src)
                break

        tot_so_far = sum(counts.values())
        if sum(docs_kept.values()) % 25000 < BATCH_DOCS:
            log(f"Stage-2 prep progress: {tot_so_far/1e6:.1f}M / {total_tokens/1e6:.1f}M tok | per-source M: " +
                ", ".join(f"{k}={v/1e6:.1f}M" for k, v in counts.items()))

    for i, f in enumerate(shard_files):
        f.close()
        np.save(train_dir / f"doc_ends_{i:05d}.npy", np.asarray(shard_doc_ends[i], dtype=np.int64))

    manifest = {
        "created_at": time.time(),
        "elapsed_s": round(time.time() - t0, 1),
        "tokenizer": TOKENIZER_ID,
        "tokenizer_revision": TOKENIZER_REV,
        "eos_token_id": eos_id,
        "total_tokens": sum(shard_lens),
        "shards": [{"index": i, "tokens": shard_lens[i], "docs": len(shard_doc_ends[i])} for i in range(n_shards)],
        "sources_tokens": counts,
        "sources_docs_kept": docs_kept,
        "sources_dropped_contam": docs_dropped_contam,
        "sources_dropped_rep": docs_dropped_rep,
        "sources_dropped_dup": docs_dropped_dup,
        "decontam_eval_tokens": split_tokens,
        "decontam_index_sizes": {"ngram_13": int(len(s13)), "ngram_32": int(len(s32))},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "tokenizer_manifest.json").write_text(json.dumps({"eos_token_id": eos_id, "vocab_size": tok.vocab_size}, indent=2), encoding="utf-8")
    log(f"Stage-2 510M pure-pretraining mix DONE in {manifest['elapsed_s']}s: {manifest['total_tokens']:,} tokens across {n_shards} shards!")
    return manifest


if __name__ == "__main__":
    prepare_stage2_mix(
        out_dir=pathlib.Path("/tmp/looped137m_stage2_data"),
        eval_root=pathlib.Path("/tmp/looped137m_data"),
    )
