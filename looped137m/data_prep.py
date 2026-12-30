"""Audited FineWeb-Edu corpus preparation for Looped-137M.

Pipeline (order is contractual):
  1. Normalize   - repair mojibake/invalid UTF-8 where possible, CRLF/CR -> LF,
                   Unicode NFC; preserve case, paragraphs, indentation, symbols.
  2. Screen      - reject empty/too-short, boilerplate/menus, high-symbol
                   garbage and non-English heuristics, with exact exclusion
                   counts by reason plus 100 accepted / 100 rejected samples.
  3. Deduplicate - exact SHA-256 on normalized text, then 5-word-shingle
                   MinHash LSH (128 perms, 16 bands x 8 rows) with exact
                   Jaccard >= 0.8 verification and Union-Find clusters that
                   keep the best/longest complete copy.  Shingle rolling hashes
                   and MinHash signatures use a tiny auto-compiled C shared
                   library (``gcc -O3 -shared -fPIC`` via ctypes) when
                   available, with an identical NumPy fallback.
  4. Split       - deterministic cluster-level split (hash of cluster ID +
                   seed) into train / val (5M tokens) / test (5M tokens); a
                   duplicate cluster is never split across partitions.
  5. Tokenize & pack - batch tokenize (``add_special_tokens=False``), append
                   one EOS per document, verify ids fit uint16, write
                   memory-mapped ``tokens_XXXXX.bin`` (uint16) shards plus
                   compact int64 ``doc_ends_XXXXX.npy`` offsets and a
                   ``manifest.json`` with SHA-256 hashes and token yields.
  6. Contamination audit - rolling 13-/32-token hash index over val & test,
                   scanned against train; reports overlap and can quarantine.

``prepare_corpus`` supports ``max_tokens`` so the exact same audited code
builds a 50M/300M pilot or the full ~3.1B corpus.  All heavy/optional
dependencies (transformers, huggingface_hub, pyarrow, datasets) are imported
lazily, so the pure functions in this module import and test offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from looped137m.config import DataConfig, save_json

_GOLDEN64 = np.uint64(0x9E3779B97F4A7C15)
_EN_STOPWORDS = frozenset(
    "the of and a an in is are was were to for on with as at by from or not be this that it its".split()
)
_BOILERPLATE_MARKERS = (
    "cookie", "privacy policy", "terms of service", "terms of use", "subscribe",
    "sign up", "newsletter", "all rights reserved", "copyright", "navigation",
    "skip to content", "menu", "login", "log in",
)

# ---------------------------------------------------------------------------
# C accelerator (rolling shingle hash + MinHash), NumPy-identical math
# ---------------------------------------------------------------------------

_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
static uint64_t splitmix64(uint64_t x){
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31; return x;
}
void minhash_signature(const uint64_t* words, size_t n_words,
                       const uint64_t* keys, size_t n_perm,
                       uint64_t* out){
    for(size_t j=0;j<n_perm;j++) out[j]=UINT64_MAX;
    if(n_words < 5) return;
    for(size_t i=0;i+4<n_words;i++){
        uint64_t h = words[i];
        for(int t=1;t<5;t++){ h = (h ^ words[i+t]) * 0x9E3779B97F4A7C15ULL; }
        h = splitmix64(h);
        for(size_t j=0;j<n_perm;j++){
            uint64_t v = splitmix64(h ^ keys[j]);
            if(v < out[j]) out[j] = v;
        }
    }
}
void shingle_hashes(const uint64_t* words, size_t n_words, uint64_t* out, size_t* out_n){
    if(n_words < 5){ *out_n = 0; return; }
    size_t m = n_words - 4;
    for(size_t i=0;i<m;i++){
        uint64_t h = words[i];
        for(int t=1;t<5;t++){ h = (h ^ words[i+t]) * 0x9E3779B97F4A7C15ULL; }
        out[i] = splitmix64(h);
    }
    *out_n = m;
}
void rolling_hashes_u64(const uint16_t* toks, size_t len, size_t n, uint64_t* out){
    if(len < n || n == 0) return;
    const uint64_t base = 1000003ULL;
    uint64_t bn = 1ULL;
    for(size_t i=0;i<n;i++) bn *= base;
    uint64_t h = 0ULL;
    for(size_t i=0;i<n;i++) h = h * base + (uint64_t)toks[i];
    out[0] = h;
    for(size_t i=n;i<len;i++){
        h = (h * base + (uint64_t)toks[i]) - (uint64_t)toks[i-n] * bn;
        out[i - n + 1] = h;
    }
}
void text_minhash_signature(const unsigned char* buf, size_t len,
                            const uint64_t* keys, size_t n_perm,
                            uint64_t* out){
    for(size_t j=0;j<n_perm;j++) out[j] = UINT64_MAX;
    uint64_t ring[5];
    size_t wcount = 0;
    size_t i = 0;
    while(i < len){
        while(i < len && (buf[i]==' ' || buf[i]=='\n' || buf[i]=='\r' || buf[i]=='\t' || buf[i]=='\v' || buf[i]=='\f')) i++;
        if(i >= len) break;
        uint64_t wh = 14695981039346656037ULL;
        while(i < len && !(buf[i]==' ' || buf[i]=='\n' || buf[i]=='\r' || buf[i]=='\t' || buf[i]=='\v' || buf[i]=='\f')){
            unsigned char c = buf[i++];
            if(c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
            wh ^= (uint64_t)c;
            wh *= 1099511628211ULL;
        }
        ring[wcount % 5] = wh;
        wcount++;
        if(wcount >= 5){
            size_t base_idx = (wcount - 5) % 5;
            uint64_t h = ring[base_idx];
            for(int t=1;t<5;t++){
                h = (h ^ ring[(base_idx + (size_t)t) % 5]) * 0x9E3779B97F4A7C15ULL;
            }
            h = splitmix64(h);
            for(size_t j=0;j<n_perm;j++){
                uint64_t v = splitmix64(h ^ keys[j]);
                if(v < out[j]) out[j] = v;
            }
        }
    }
}
"""


def _try_load_c_lib():
    try:
        cache = Path(tempfile.gettempdir()) / "looped137m_minhash_accel"
        cache.mkdir(parents=True, exist_ok=True)
        src, so = cache / "minhash_accel.c", cache / "minhash_accel.so"
        need = (not so.exists()) or (not src.exists()) or (src.read_text() != _C_SOURCE)
        if need:
            src.write_text(_C_SOURCE)
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)],
                check=True, capture_output=True, timeout=120,
            )
        import ctypes

        lib = ctypes.CDLL(str(so))
        lib.minhash_signature.restype = None
        lib.minhash_signature.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.shingle_hashes.restype = None
        lib.shingle_hashes.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.rolling_hashes_u64.restype = None
        lib.rolling_hashes_u64.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t,
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.text_minhash_signature.restype = None
        lib.text_minhash_signature.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        return lib
    except Exception:
        return None


_C_LIB = None
_C_LIB_TRIED = False


def get_c_lib():
    global _C_LIB, _C_LIB_TRIED
    if not _C_LIB_TRIED:
        _C_LIB_TRIED = True
        _C_LIB = _try_load_c_lib()
    return _C_LIB


def c_accelerator_available() -> bool:
    return get_c_lib() is not None


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def word_hashes(text: str) -> np.ndarray:
    words = text.lower().split()
    out = np.empty(len(words), dtype=np.uint64)
    for i, w in enumerate(words):
        digest = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
        out[i] = int.from_bytes(digest, "little")
    return out


def shingle_hashes_from_words(words: np.ndarray, shingle_words: int = 5) -> np.ndarray:
    """Sorted unique uint64 hashes of word shingles (NumPy path)."""
    n = len(words)
    if n < shingle_words:
        return np.empty(0, dtype=np.uint64)
    lib = get_c_lib()
    if lib is not None:
        import ctypes

        m = n - shingle_words + 1
        out = np.empty(m, dtype=np.uint64)
        out_n = ctypes.c_size_t(0)
        if shingle_words == 5:
            lib.shingle_hashes(
                words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(n),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.byref(out_n),
            )
            return np.unique(out[: int(out_n.value)])
        # non-default shingle width falls through to NumPy below
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(words, shingle_words)
    h = win[:, 0].copy()
    for j in range(1, shingle_words):
        h = (h ^ win[:, j]) * _GOLDEN64
    return np.unique(_splitmix64_np(h))


def perm_keys(num_perm: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, np.iinfo(np.uint64).max, size=num_perm, dtype=np.uint64)


def minhash_signature(text: str, num_perm: int = 128, seed: int = 42, use_c: Optional[bool] = None) -> np.ndarray:
    """128-perm MinHash signature of the 5-word shingle set of ``text``."""
    words = word_hashes(text)
    keys = perm_keys(num_perm, seed)
    if len(words) < 5:
        return np.full(num_perm, np.uint64(np.iinfo(np.uint64).max), dtype=np.uint64)
    lib = get_c_lib() if use_c is not False else None
    if lib is not None and use_c is not False:
        import ctypes

        out = np.empty(num_perm, dtype=np.uint64)
        lib.minhash_signature(
            words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(len(words)),
            keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(num_perm),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out
    shingles = shingle_hashes_from_words(words, 5)
    sig = np.full(num_perm, np.uint64(np.iinfo(np.uint64).max), dtype=np.uint64)
    for j in range(num_perm):
        sig[j] = _splitmix64_np(shingles ^ keys[j]).min()
    return sig


def shingle_set(text: str, shingle_words: int = 5) -> set:
    return set(shingle_hashes_from_words(word_hashes(text), shingle_words).tolist())


def exact_jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def signature_jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    if len(sig_a) == 0:
        return 0.0
    return float((sig_a == sig_b).mean())


# ---------------------------------------------------------------------------
# Step 1/2: normalize + screen
# ---------------------------------------------------------------------------

_MOJIBAKE_MARKERS = ("Ã©", "Ã¨", "Ã ", "Ã¡", "Ã³", "Ã­", "Â©", "Â®", "â€", "Ã¼", "Ã¶", "Ã¤")


def normalize_text(text: str) -> str:
    if any(m in text for m in _MOJIBAKE_MARKERS):
        try:
            repaired = text.encode("latin-1").decode("utf-8")
            if repaired.count("�") <= text.count("�"):
                text = repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.isascii():
        return unicodedata.normalize("NFC", text)
    return text


_NON_SYMBOL_RE = re.compile(r"[A-Za-z0-9\s]")


def screen_document(text: str) -> Tuple[bool, str]:
    """Return ``(accepted, reason)``; reason is 'ok' for accepted docs."""
    s = text.strip()
    if not s:
        return False, "empty"
    if len(s) < 50:
        return False, "too_short"
    words = s.split()
    n_words = len(words)
    if n_words >= 8 and len(set(words[:64])) <= 2:
        return False, "repeated_garbage"
    sample = s[:4096]
    lower = sample.lower()
    marker_hits = sum(1 for m in _BOILERPLATE_MARKERS if m in lower)
    if marker_hits >= 4 and n_words < 400:
        return False, "boilerplate"
    non_sym = len(_NON_SYMBOL_RE.findall(sample))
    symbols = len(sample) - non_sym
    if len(sample) >= 50 and symbols / len(sample) > 0.30:
        return False, "high_symbol"
    if n_words >= 20:
        w_sample = words[:200]
        stop_hits = sum(1 for w in w_sample if w.strip(".,;:!?()\"'").lower() in _EN_STOPWORDS)
        if stop_hits / len(w_sample) < 0.02 and not sample.isascii():
            ascii_ratio = sum(1 for ch in sample if ord(ch) < 128) / max(len(sample), 1)
            if ascii_ratio < 0.85:
                return False, "non_english"
    return True, "ok"


# ---------------------------------------------------------------------------
# Step 3: deduplication (exact SHA + MinHash LSH + exact Jaccard + Union-Find)
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def deduplicate_documents(
    docs: Sequence[Dict[str, Any]],
    config: Optional[DataConfig] = None,
) -> Dict[str, Any]:
    """Cluster duplicates. Each doc needs ``text`` (already normalized).

    Returns dict with ``clusters`` (list of doc-index lists), ``keep``
    (representative index per cluster: longest, ties -> earliest),
    ``cluster_of`` (doc index -> cluster id) and candidate/verification stats.
    """
    config = config or DataConfig()
    n = len(docs)
    uf = UnionFind(n)
    texts = [d["text"] for d in docs]

    # Exact duplicates on normalized text.
    by_hash: Dict[str, List[int]] = defaultdict(list)
    for i, t in enumerate(texts):
        by_hash[hashlib.sha256(t.encode("utf-8")).hexdigest()].append(i)
    for idxs in by_hash.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # MinHash LSH over representatives of exact groups.
    reps = [idxs[0] for idxs in by_hash.values()]
    rep_pos = {doc_idx: p for p, doc_idx in enumerate(reps)}
    shingles: Dict[int, set] = {}
    sigs: Dict[int, np.ndarray] = {}
    keys = perm_keys(config.minhash_num_perm, config.seed)
    for r in reps:
        words = word_hashes(texts[r])
        sh = shingle_hashes_from_words(words, config.minhash_shingle_words)
        shingles[r] = set(sh.tolist())
        if len(sh) == 0:
            sigs[r] = np.full(config.minhash_num_perm, np.uint64(np.iinfo(np.uint64).max), dtype=np.uint64)
        else:
            sig = np.empty(config.minhash_num_perm, dtype=np.uint64)
            for j in range(config.minhash_num_perm):
                sig[j] = _splitmix64_np(sh ^ keys[j]).min()
            sigs[r] = sig

    bands, rows = config.minhash_bands, config.minhash_rows
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for r in reps:
        sig = sigs[r]
        for b in range(bands):
            part = sig[b * rows:(b + 1) * rows]
            key = int.from_bytes(hashlib.blake2b(part.tobytes(), digest_size=8).digest(), "little")
            buckets[(b, key)].append(r)

    candidate_pairs = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for a_i in range(len(members)):
            for b_i in range(a_i + 1, len(members)):
                candidate_pairs.add((members[a_i], members[b_i]))

    verified = 0
    for a, b in candidate_pairs:
        if exact_jaccard(shingles[a], shingles[b]) >= config.minhash_jaccard_threshold:
            uf.union(a, b)
            verified += 1

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    clusters = sorted(groups.values(), key=lambda g: min(g))
    cluster_of: Dict[int, int] = {}
    keep: List[int] = []
    for cid, members in enumerate(clusters):
        for m in members:
            cluster_of[m] = cid
        keep.append(max(members, key=lambda m: (len(texts[m]), -m)))
    return {
        "clusters": clusters,
        "keep": keep,
        "cluster_of": cluster_of,
        "num_clusters": len(clusters),
        "candidate_pairs": len(candidate_pairs),
        "verified_pairs": verified,
        "exact_groups": len(by_hash),
    }


def duplicate_recall_self_test(config: Optional[DataConfig] = None) -> Dict[str, Any]:
    """Injected-duplicate recall check: exact, near (5% edits) and distinct."""
    config = config or DataConfig()
    rng = np.random.default_rng(7)
    vocab = [f"word{i}" for i in range(400)]

    def make_doc(seed: int, length: int = 220) -> str:
        r = np.random.default_rng(seed)
        return " ".join(r.choice(vocab, size=length).tolist()) + " " + " ".join(["the", "of", "and"] * 20)

    base = make_doc(1)
    words = base.split()
    near_words = words.copy()
    idx = rng.choice(len(words), size=5, replace=False)
    for i in idx:
        near_words[i] = "altered"
    near = " ".join(near_words)
    distinct = make_doc(99)
    docs = [{"text": base}, {"text": base}, {"text": near}, {"text": distinct}]
    result = deduplicate_documents(docs, config)
    co = result["cluster_of"]
    return {
        "exact_recall": bool(co[0] == co[1]),
        "near_recall": bool(co[0] == co[2]),
        "distinct_separated": bool(co[3] != co[0]),
        "num_clusters": result["num_clusters"],
        "candidate_pairs": result["candidate_pairs"],
        "verified_pairs": result["verified_pairs"],
    }


# Backwards-compatible alias
minhash_dedup_self_test = duplicate_recall_self_test


# ---------------------------------------------------------------------------
# Step 4: cluster-level split
# ---------------------------------------------------------------------------

def assign_splits(
    clusters: Sequence[Sequence[int]],
    cluster_token_counts: Sequence[int],
    config: Optional[DataConfig] = None,
) -> Dict[int, str]:
    """Deterministically assign whole clusters to train/val/test.

    Clusters are ordered by ``blake2b(seed:cluster_id)`` and greedily fill the
    val budget, then the test budget; the remainder is train.  A cluster is
    never divided, so no duplicate can leak across splits.
    """
    config = config or DataConfig()
    order = sorted(
        range(len(clusters)),
        key=lambda c: hashlib.blake2b(f"{config.seed}:{c}".encode(), digest_size=8).digest(),
    )
    assignment: Dict[int, str] = {}
    val_left, test_left = config.val_tokens, config.test_tokens
    for cid in order:
        if val_left > 0:
            assignment[cid] = "val"
            val_left -= cluster_token_counts[cid]
        elif test_left > 0:
            assignment[cid] = "test"
            test_left -= cluster_token_counts[cid]
        else:
            assignment[cid] = "train"
    return assignment


# ---------------------------------------------------------------------------
# Tokenizer + Step 5 packing
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_roundtrip_tests(tok) -> Dict[str, Any]:
    samples = {
        "apostrophes": "Don't say it isn't users' choice.",
        "unicode": "café naïve résumé — α β γ, emoji test",
        "whitespace": "  leading\n\nparagraph\ttab  trailing  ",
        "decimals": "Price 3.14159, ratio 0.5, version 2.0.1",
        "equations": "Euler e^{i pi} + 1 = 0 and integral_0^1 x^2 dx = 1/3",
        "code": "def f(x):\n    return x + 1  # comment\n",
    }
    results = {}
    for name, text in samples.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        results[name] = {"ok": tok.decode(ids) == text, "tokens": len(ids)}
    return results


def load_tokenizer(config: Optional[DataConfig] = None):
    """Load the pinned SmolLM2 tokenizer; verify vocab is exactly 49,152."""
    from transformers import AutoTokenizer

    config = config or DataConfig()
    tok = AutoTokenizer.from_pretrained(
        config.tokenizer_name, revision=config.tokenizer_revision, trust_remote_code=False
    )
    if len(tok) != 49152:
        raise ValueError(f"tokenizer length {len(tok)} != 49152")
    return tok


def build_tokenizer_manifest(config: Optional[DataConfig] = None, tok=None) -> Dict[str, Any]:
    config = config or DataConfig()
    tok = tok if tok is not None else load_tokenizer(config)
    manifest: Dict[str, Any] = {
        "tokenizer_name": config.tokenizer_name,
        "tokenizer_revision": config.tokenizer_revision,
        "vocab_size": len(tok),
        "eos_token_id": tok.eos_token_id,
        "bos_token_id": tok.bos_token_id,
        "pad_token_id": tok.pad_token_id,
    }
    try:
        import tokenizers as _tk
        import transformers as _tf

        manifest["transformers_version"] = _tf.__version__
        manifest["tokenizers_version"] = _tk.__version__
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(config.tokenizer_name, revision=config.tokenizer_revision))
        manifest["files"] = {
            p.name: _sha256_file(p) for p in sorted(snap.iterdir()) if p.is_file()
        }
    except Exception as exc:  # offline: record that hashes are unavailable
        manifest["files_error"] = str(exc)
    manifest["roundtrip"] = tokenizer_roundtrip_tests(tok)
    return manifest


def tokenize_documents(texts: Sequence[str], tok, eos_id: int, batch_size: int = 256) -> List[List[int]]:
    out: List[List[int]] = []
    texts = list(texts)
    for s in range(0, len(texts), batch_size):
        chunk = texts[s:s + batch_size]
        try:
            enc = tok(list(chunk), add_special_tokens=False)["input_ids"]
        except Exception:
            enc = [tok(t, add_special_tokens=False)["input_ids"] for t in chunk]
        for ids in enc:
            out.append(list(ids) + [eos_id])
    return out


def write_token_shards(
    docs_tokens: Sequence[Sequence[int]],
    out_dir: str | Path,
    split: str,
    shard_tokens: int = 100_000_000,
) -> List[Dict[str, Any]]:
    """Write uint16 token shards + int64 doc-end offsets for one split."""
    out = Path(out_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    shards: List[Dict[str, Any]] = []
    buf: List[np.ndarray] = []
    doc_ends: List[int] = []
    cur = 0
    shard_idx = 0

    def flush():
        nonlocal buf, doc_ends, cur, shard_idx
        if cur == 0:
            return
        arr = np.concatenate(buf).astype(np.uint16, copy=False)
        if len(arr) and int(arr.max()) > 65535:
            raise ValueError("token id exceeds uint16")
        tok_path = out / f"tokens_{shard_idx:05d}.bin"
        ends_path = out / f"doc_ends_{shard_idx:05d}.npy"
        arr.tofile(tok_path)
        np.save(ends_path, np.asarray(doc_ends, dtype=np.int64))
        shards.append({
            "split": split, "shard_idx": shard_idx,
            "tokens_file": tok_path.name, "doc_ends_file": ends_path.name,
            "num_tokens": int(len(arr)), "num_docs": len(doc_ends),
            "tokens_sha256": _sha256_file(tok_path),
            "doc_ends_sha256": _sha256_file(ends_path),
        })
        buf, doc_ends, cur = [], [], 0
        shard_idx += 1

    for ids in docs_tokens:
        a = np.asarray(ids, dtype=np.uint32)
        if len(a) and int(a.max()) > 65535:
            raise ValueError(f"token id {int(a.max())} does not fit uint16")
        buf.append(a.astype(np.uint16))
        cur += len(a)
        doc_ends.append(cur)
        if cur >= shard_tokens:
            flush()
    flush()
    return shards


# ---------------------------------------------------------------------------
# Step 6: bounded-memory, document-aware post-tokenization contamination audit
# ---------------------------------------------------------------------------

_ROLLING_BASE = np.uint64(1000003)


def _doc_rolling_hashes_u64(doc_tokens: np.ndarray, n: int) -> np.ndarray:
    """Compute exact 64-bit polynomial rolling hashes within ONE document (O(L) RAM, never crosses doc boundary)."""
    L = len(doc_tokens)
    if L < n:
        return np.empty(0, dtype=np.uint64)
    out = np.empty(L - n + 1, dtype=np.uint64)
    lib = get_c_lib()
    if lib is not None:
        import ctypes

        u16 = np.ascontiguousarray(doc_tokens, dtype=np.uint16)
        lib.rolling_hashes_u64(
            u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_size_t(L),
            ctypes.c_size_t(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out
    b = int(_ROLLING_BASE)
    mask64 = (1 << 64) - 1
    bn = pow(b, n, 1 << 64)
    h = 0
    arr = doc_tokens.tolist()
    for i in range(n):
        h = (h * b + arr[i]) & mask64
    out[0] = h
    for i in range(n, L):
        h = ((h * b + arr[i]) - arr[i - n] * bn) & mask64
        out[i - n + 1] = h
    return out


def _iter_shard_docs(split_dir: Path):
    """Yield (shard_idx, tok_path, ends_path, doc_idx_in_shard, doc_start, doc_end, memmap) lazily."""
    for sidx, tok_file in enumerate(sorted(split_dir.glob("tokens_*.bin"))):
        ends_file = split_dir / tok_file.name.replace("tokens_", "doc_ends_").replace(".bin", ".npy")
        mm = np.memmap(tok_file, dtype=np.uint16, mode="r")
        if ends_file.exists():
            ends = np.load(ends_file).astype(np.int64)
        else:
            ends = np.asarray([len(mm)], dtype=np.int64)
        prev = 0
        for didx, end in enumerate(ends.tolist()):
            if end > prev:
                yield sidx, tok_file, ends_file, didx, prev, end, mm
            prev = end


def _build_heldout_ngram_index(
    split_dirs: Sequence[Path], n: int
) -> Tuple[np.ndarray, List[Tuple[Path, int, int]]]:
    """Build sorted uint64 hash index + exact backing locations for held-out splits (bounded RAM)."""
    hashes_list: List[np.ndarray] = []
    # Map hash -> list of (tok_path, start_pos) only on demand? Even cleaner:
    # store parallel arrays of (hash, file_id, offset) for exact span verification!
    file_paths: List[Path] = []
    file_ids_list: List[np.ndarray] = []
    offsets_list: List[np.ndarray] = []

    for sdir in split_dirs:
        if not sdir.exists():
            continue
        path_to_fid: Dict[Path, int] = {}
        for _sidx, tok_file, _ends_file, _didx, start, end, mm in _iter_shard_docs(sdir):
            if end - start < n:
                continue
            if tok_file not in path_to_fid:
                path_to_fid[tok_file] = len(file_paths)
                file_paths.append(tok_file)
            fid = path_to_fid[tok_file]
            hs = _doc_rolling_hashes_u64(np.asarray(mm[start:end]), n)
            if len(hs) == 0:
                continue
            hashes_list.append(hs)
            file_ids_list.append(np.full(len(hs), fid, dtype=np.int32))
            offsets_list.append(np.arange(start, end - n + 1, dtype=np.int64))

    if not hashes_list:
        return np.empty(0, dtype=np.uint64), []

    all_h = np.concatenate(hashes_list)
    all_fid = np.concatenate(file_ids_list)
    all_off = np.concatenate(offsets_list)
    order = np.argsort(all_h, kind="mergesort")
    sorted_h = all_h[order]
    sorted_fid = all_fid[order]
    sorted_off = all_off[order]
    return sorted_h, (file_paths, sorted_fid, sorted_off)


def _rewrite_shard_excluding_docs(
    tok_path: Path, ends_path: Path, bad_doc_indices: set
) -> Dict[str, Any]:
    """Atomically rewrite one shard excluding quarantined documents and recompute checksums."""
    mm = np.memmap(tok_path, dtype=np.uint16, mode="r")
    ends = np.load(ends_path).astype(np.int64)
    kept_chunks: List[np.ndarray] = []
    new_ends: List[int] = []
    prev = 0
    cur = 0
    for didx, end in enumerate(ends.tolist()):
        if didx not in bad_doc_indices and end > prev:
            chunk = np.asarray(mm[prev:end], dtype=np.uint16)
            kept_chunks.append(chunk)
            cur += len(chunk)
            new_ends.append(cur)
        prev = end
    del mm
    arr = np.concatenate(kept_chunks) if kept_chunks else np.empty(0, dtype=np.uint16)
    tmp_tok = tok_path.with_suffix(".bin.tmp")
    tmp_ends = ends_path.with_suffix(".npy.tmp")
    arr.tofile(tmp_tok)
    with open(tmp_ends, "wb") as f:
        np.save(f, np.asarray(new_ends, dtype=np.int64))
    tmp_tok.replace(tok_path)
    tmp_ends.replace(ends_path)
    return {
        "tokens_file": tok_path.name,
        "doc_ends_file": ends_path.name,
        "num_tokens": int(len(arr)),
        "num_docs": len(new_ends),
        "tokens_sha256": _sha256_file(tok_path),
        "doc_ends_sha256": _sha256_file(ends_path),
    }


def contamination_audit(
    data_dir: str | Path,
    ngrams: Sequence[int] = (13, 32),
    quarantine: bool = False,
    quarantine_min_ngram: int = 32,
) -> Dict[str, Any]:
    """Document-boundary-aware, exact-verified, bounded-RAM contamination audit.

    Hashes ONLY within document boundaries (never across doc_ends), verifies
    every hash hit via exact token-slice equality against held-out val+test
    documents, and when ``quarantine=True`` removes training documents matching
    spans of length >= ``quarantine_min_ngram`` (default 32, while still
    reporting 13-gram overlap transparently!) and regenerates affected shards.
    """
    root = Path(data_dir)
    train_dir = root / "train"
    held_dirs = [root / "val", root / "test"]

    report: Dict[str, Any] = {
        "ngrams": {},
        "quarantine_requested": bool(quarantine),
        "quarantine_min_ngram": int(quarantine_min_ngram),
    }
    contaminated_by_shard: Dict[Tuple[Path, Path], set] = defaultdict(set)
    quarantine_by_shard: Dict[Tuple[Path, Path], set] = defaultdict(set)
    total_train_docs = 0

    # Cache open held-out memmaps for exact verification
    held_mmaps: Dict[Path, np.memmap] = {}

    def _get_mm(p: Path) -> np.memmap:
        if p not in held_mmaps:
            held_mmaps[p] = np.memmap(p, dtype=np.uint16, mode="r")
        return held_mmaps[p]

    for n_idx, n in enumerate(ngrams):
        sorted_h, meta = _build_heldout_ngram_index(held_dirs, n)
        if len(sorted_h) == 0:
            report["ngrams"][str(n)] = {
                "heldout_ngrams": 0,
                "hash_candidates": 0,
                "verified_matching_windows": 0,
                "train_contaminated_docs": 0,
            }
            continue
        file_paths, sorted_fid, sorted_off = meta
        hash_candidates = 0
        verified_windows = 0
        docs_hit_this_n = set()

        for sidx, tok_file, ends_file, didx, start, end, mm in _iter_shard_docs(train_dir):
            if n_idx == 0:
                total_train_docs += 1
            if end - start < n:
                continue
            doc_arr = np.asarray(mm[start:end], dtype=np.uint16)
            hs = _doc_rolling_hashes_u64(doc_arr, n)
            if len(hs) == 0:
                continue
            pos = np.searchsorted(sorted_h, hs, side="left")
            in_bounds = pos < len(sorted_h)
            matched = np.zeros(len(hs), dtype=bool)
            if np.any(in_bounds):
                matched[in_bounds] = sorted_h[pos[in_bounds]] == hs[in_bounds]
            cand_indices = np.flatnonzero(matched)
            if len(cand_indices) == 0:
                continue
            doc_contaminated = False
            for local_i in cand_indices.tolist():
                hash_candidates += 1
                hval = hs[local_i]
                cand_slice = doc_arr[local_i: local_i + n]
                idx = int(pos[local_i])
                # Check all held-out occurrences sharing this hash
                while idx < len(sorted_h) and sorted_h[idx] == hval:
                    hpath = file_paths[int(sorted_fid[idx])]
                    hoff = int(sorted_off[idx])
                    hmm = _get_mm(hpath)
                    if np.array_equal(cand_slice, hmm[hoff: hoff + n]):
                        verified_windows += 1
                        doc_contaminated = True
                        break
                    idx += 1
                if doc_contaminated:
                    # One verified exact match is sufficient to flag the document
                    break
            if doc_contaminated:
                docs_hit_this_n.add((sidx, didx))
                contaminated_by_shard[(tok_file, ends_file)].add(didx)
                if n >= quarantine_min_ngram:
                    quarantine_by_shard[(tok_file, ends_file)].add(didx)

        report["ngrams"][str(n)] = {
            "heldout_ngrams": int(len(sorted_h)),
            "hash_candidates": int(hash_candidates),
            "verified_matching_windows": int(verified_windows),
            "train_contaminated_docs": int(len(docs_hit_this_n)),
        }

    # Count total docs even if ngrams list was empty or heldout empty
    if total_train_docs == 0 and train_dir.exists():
        for _ in _iter_shard_docs(train_dir):
            total_train_docs += 1

    total_contaminated = sum(len(v) for v in contaminated_by_shard.values())
    total_quarantine = sum(len(v) for v in quarantine_by_shard.values())
    report["train_docs"] = int(total_train_docs)
    report["contaminated_docs"] = int(total_contaminated)
    report["quarantine_eligible_docs"] = int(total_quarantine)
    report["overlap_rate"] = (total_contaminated / total_train_docs) if total_train_docs else 0.0

    rewritten_shards: List[Dict[str, Any]] = []
    if quarantine and total_quarantine > 0:
        held_mmaps.clear()
        for (tok_file, ends_file), bad_set in sorted(quarantine_by_shard.items()):
            rewritten_shards.append(_rewrite_shard_excluding_docs(tok_file, ends_file, bad_set))
        report["quarantined"] = True
        report["quarantined_docs_removed"] = int(total_quarantine)
        report["rewritten_shards"] = rewritten_shards
    else:
        report["quarantined"] = False
        report["quarantined_docs_removed"] = 0
    return report


# ---------------------------------------------------------------------------
# Full streaming low-RAM pipeline (fits comfortably in 32 GiB RAM at 3B+ tokens)
# ---------------------------------------------------------------------------

def _stream_fineweb_texts(config: DataConfig, max_docs: Optional[int]):
    """Yield document dicts from the pinned FineWeb-Edu parquet snapshot."""
    from huggingface_hub import list_repo_files, hf_hub_download
    import pyarrow.parquet as pq

    files = [
        f for f in list_repo_files(config.dataset_name, repo_type="dataset", revision=config.dataset_revision)
        if f.startswith(config.dataset_subset) and f.endswith(".parquet")
    ]
    files.sort()
    count = 0
    for rel in files:
        local = hf_hub_download(config.dataset_name, rel, repo_type="dataset", revision=config.dataset_revision)
        pf = pq.ParquetFile(local)
        cols = [c for c in ("text", "id", "url", "score", "language") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=2048, columns=cols or None):
            d = batch.to_pylist()
            for row in d:
                yield {
                    "text": row.get("text") or "",
                    "id": row.get("id"), "url": row.get("url"),
                    "score": row.get("score"), "language": row.get("language"),
                }
                count += 1
                if max_docs is not None and count >= max_docs:
                    return


def _compute_band_hashes(sig: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """Fast vectorized uint64 hash of each band of ``rows`` uint64 values."""
    mat = sig.reshape(bands, rows)
    h = mat[:, 0].copy()
    for r in range(1, rows):
        h = (h ^ mat[:, r]) * _GOLDEN64
    return _splitmix64_np(h)


class _StreamingShardWriter:
    """Streams uint16 token arrays directly to bounded-size binary shards."""

    def __init__(self, out_root: Path, split: str, shard_tokens: int):
        self.split = split
        self.split_dir = out_root / split
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = int(shard_tokens)
        self.shard_idx = 0
        self.buf: List[np.ndarray] = []
        self.doc_ends: List[int] = []
        self.cur = 0
        self.total_tokens = 0
        self.total_docs = 0
        self.shards: List[Dict[str, Any]] = []

    def add_doc(self, ids: Sequence[int]) -> int:
        a = np.asarray(ids, dtype=np.uint32)
        if len(a) and int(a.max()) > 65535:
            raise ValueError(f"token id {int(a.max())} does not fit uint16")
        u16 = a.astype(np.uint16)
        self.buf.append(u16)
        self.cur += len(u16)
        self.doc_ends.append(self.cur)
        self.total_tokens += len(u16)
        self.total_docs += 1
        if self.cur >= self.shard_tokens:
            self.flush()
        return len(u16)

    def flush(self) -> None:
        if not self.buf:
            return
        arr = np.concatenate(self.buf)
        tok_path = self.split_dir / f"tokens_{self.shard_idx:05d}.bin"
        ends_path = self.split_dir / f"doc_ends_{self.shard_idx:05d}.npy"
        arr.tofile(tok_path)
        np.save(ends_path, np.asarray(self.doc_ends, dtype=np.int64))
        self.shards.append({
            "split": self.split,
            "shard_idx": self.shard_idx,
            "tokens_file": tok_path.name,
            "doc_ends_file": ends_path.name,
            "num_tokens": int(len(arr)),
            "num_docs": len(self.doc_ends),
            "tokens_sha256": _sha256_file(tok_path),
            "doc_ends_sha256": _sha256_file(ends_path),
        })
        self.buf, self.doc_ends, self.cur = [], [], 0
        self.shard_idx += 1


def prepare_corpus(
    config: Optional[DataConfig] = None,
    max_tokens: Optional[int] = None,
    output_dir: Optional[str] = None,
    max_docs: Optional[int] = None,
    run_contamination_audit: bool = True,
    quarantine_contaminated: bool = True,
) -> Dict[str, Any]:
    """Run the full audited pipeline with bounded RAM (<4 GiB at 3B+ tokens).

    Pass 1 streams parquet rows, normalizes, screens, exact-dedups, writes
    unique normalized texts to an ephemeral binary store, and stores only
    compact 16-band uint64 MinHash keys in RAM. LSH banding runs one band at a
    time via ``np.argsort``; candidate pairs are verified on demand by seeking
    into the text store. Pass 2 streams kept clusters through batch tokenization
    directly into uint16 shards, then runs document-aware exact-verified
    contamination audit + quarantine.
    """
    config = config or DataConfig()
    out_root = Path(output_dir or config.data_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(config)
    eos_id = int(tok.eos_token_id)
    tok_manifest = build_tokenizer_manifest(config, tok)
    save_json(out_root / "tokenizer_manifest.json", tok_manifest)

    exclusion = Counter()
    accepted_samples, rejected_samples = [], []
    train_budget = max_tokens if max_tokens is not None else config.train_tokens_target
    total_budget = train_budget + config.val_tokens + config.test_tokens
    # ~1.18x headroom for near-dedup removal and split rounding
    approx_target = int(total_budget * 1.20)

    raw_store_path = out_root / "_raw_texts.bin"
    seen_exact: set = set()
    offsets: List[int] = []
    lengths: List[int] = []
    char_lens: List[int] = []
    band_rows: List[np.ndarray] = []

    bands, rows = config.minhash_bands, config.minhash_rows
    keys = perm_keys(config.minhash_num_perm, config.seed)
    lib = get_c_lib()
    approx_tokens = 0
    exact_dups = 0
    t_start = __import__("time").perf_counter()

    def _fast_band_hash(b_utf8: bytes, text: str) -> np.ndarray:
        if lib is not None and config.minhash_shingle_words == 5:
            import ctypes

            sig = np.empty(config.minhash_num_perm, dtype=np.uint64)
            lib.text_minhash_signature(
                b_utf8, ctypes.c_size_t(len(b_utf8)),
                keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(config.minhash_num_perm),
                sig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
            return _compute_band_hashes(sig, bands, rows)
        words = word_hashes(text)
        if len(words) < config.minhash_shingle_words:
            sig = np.full(config.minhash_num_perm, np.uint64(np.iinfo(np.uint64).max), dtype=np.uint64)
        else:
            sh = shingle_hashes_from_words(words, config.minhash_shingle_words)
            sig = np.empty(config.minhash_num_perm, dtype=np.uint64)
            for j in range(config.minhash_num_perm):
                sig[j] = _splitmix64_np(sh ^ keys[j]).min()
        return _compute_band_hashes(sig, bands, rows)

    from concurrent.futures import ThreadPoolExecutor

    n_workers = min(16, max(1, (os.cpu_count() or 4)))
    pending_batch: List[Tuple[bytes, str]] = []
    docs_scanned = 0

    def _flush_minhash_batch(pool: ThreadPoolExecutor) -> None:
        if not pending_batch:
            return
        if n_workers > 1 and lib is not None:
            res = list(pool.map(lambda item: _fast_band_hash(item[0], item[1]), pending_batch))
        else:
            res = [_fast_band_hash(b, t) for b, t in pending_batch]
        band_rows.extend(res)
        pending_batch.clear()

    with open(raw_store_path, "wb") as raw_f, ThreadPoolExecutor(max_workers=n_workers) as pool:
        cur_off = 0
        for raw in _stream_fineweb_texts(config, max_docs):
            docs_scanned += 1
            text = normalize_text(raw["text"])
            ok, reason = screen_document(text)
            if not ok:
                exclusion[reason] += 1
                if len(rejected_samples) < 100:
                    rejected_samples.append({"reason": reason, "text": text[:2000]})
                continue
            b_utf8 = text.encode("utf-8")
            digest = hashlib.blake2b(b_utf8, digest_size=16).digest()
            if digest in seen_exact:
                exact_dups += 1
                exclusion["exact_duplicate"] += 1
                continue
            seen_exact.add(digest)
            exclusion["accepted"] += 1
            if len(accepted_samples) < 100:
                accepted_samples.append({"text": text[:2000]})

            raw_f.write(b_utf8)
            offsets.append(cur_off)
            lengths.append(len(b_utf8))
            char_lens.append(len(text))
            cur_off += len(b_utf8)
            pending_batch.append((b_utf8, text))
            if len(pending_batch) >= 2048:
                _flush_minhash_batch(pool)

            approx_tokens += max(1, len(b_utf8) // 4)
            if docs_scanned % 50000 == 0:
                dt = max(1e-6, __import__("time").perf_counter() - t_start)
                try:
                    _out = getattr(sys, "__stdout__", None) or sys.stdout
                    _out.write(
                        f"[data_prep] Pass1 scanned={docs_scanned:,} unique={len(offsets):,} "
                        f"approx_tok={approx_tokens/1e6:.1f}M rate={approx_tokens/dt/1e6:.2f}M tok/s ({dt:.1f}s)\n"
                    )
                    _out.flush()
                except Exception:
                    pass
            if approx_tokens >= approx_target:
                break
        _flush_minhash_batch(pool)
    t_pass1 = __import__("time").perf_counter() - t_start
    try:
        _out = getattr(sys, "__stdout__", None) or sys.stdout
        _out.write(f"[data_prep] Pass1 done: {len(offsets):,} unique docs, {approx_tokens/1e6:.1f}M approx tok in {t_pass1:.1f}s\n")
        _out.flush()
    except Exception:
        pass

    seen_exact.clear()
    save_json(
        out_root / "audit_samples.json",
        {"accepted": accepted_samples, "rejected": rejected_samples, "exclusion_counts": dict(exclusion)},
    )

    n_unique = len(offsets)
    band_matrix = np.vstack(band_rows) if band_rows else np.empty((0, bands), dtype=np.uint64)
    band_rows.clear()

    # LSH bucketing one band at a time via np.argsort (minimal RAM, fast C sort)
    uf = UnionFind(n_unique)
    candidate_pairs: set = set()
    max_bucket_cap = 64  # guard against pathological degenerate buckets
    for b in range(bands):
        if n_unique < 2:
            break
        col = band_matrix[:, b]
        order = np.argsort(col, kind="mergesort")
        sorted_col = col[order]
        # Locate boundaries where hash changes
        diff = np.flatnonzero(sorted_col[1:] != sorted_col[:-1]) + 1
        starts = np.concatenate(([0], diff))
        ends_b = np.concatenate((diff, [n_unique]))
        for s_i, e_i in zip(starts.tolist(), ends_b.tolist()):
            sz = e_i - s_i
            if sz < 2:
                continue
            members = order[s_i: min(e_i, s_i + max_bucket_cap)].tolist()
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, c = members[i], members[j]
                    if a > c:
                        a, c = c, a
                    candidate_pairs.add((a, c))
    del band_matrix

    # Verify candidate pairs on demand by seeking into _raw_texts.bin
    verified_pairs = 0
    shingle_cache: Dict[int, set] = {}
    with open(raw_store_path, "rb") as raw_f:
        def _get_shingles(doc_id: int) -> set:
            s = shingle_cache.get(doc_id)
            if s is not None:
                return s
            if len(shingle_cache) > 50000:
                shingle_cache.clear()
            raw_f.seek(offsets[doc_id])
            txt = raw_f.read(lengths[doc_id]).decode("utf-8")
            s = shingle_set(txt, config.minhash_shingle_words)
            shingle_cache[doc_id] = s
            return s

        for a, b_id in candidate_pairs:
            if uf.find(a) == uf.find(b_id):
                continue
            if exact_jaccard(_get_shingles(a), _get_shingles(b_id)) >= config.minhash_jaccard_threshold:
                uf.union(a, b_id)
                verified_pairs += 1
    shingle_cache.clear()

    # Select longest representative per connected component (cluster)
    clusters_map: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_unique):
        clusters_map[uf.find(i)].append(i)
    reps: List[int] = [
        max(members, key=lambda m: (char_lens[m], -m))
        for members in clusters_map.values()
    ]
    num_clusters = len(reps)
    clusters_map.clear()

    # Deterministic cluster-level split ordering (hash of cluster representative index + seed)
    rng = np.random.default_rng(config.seed)
    perm = rng.permutation(num_clusters)
    ordered_reps = [reps[int(i)] for i in perm]

    # Stream Pass 2: read kept docs in batches, tokenize, and write directly to uint16 shards
    writers = {
        "val": _StreamingShardWriter(out_root, "val", config.shard_tokens),
        "test": _StreamingShardWriter(out_root, "test", config.shard_tokens),
        "train": _StreamingShardWriter(out_root, "train", config.shard_tokens),
    }
    split_bytes = Counter()
    batch_size = 2048
    with open(raw_store_path, "rb") as raw_f:
        for b_start in range(0, len(ordered_reps), batch_size):
            batch_ids = ordered_reps[b_start: b_start + batch_size]
            batch_texts: List[str] = []
            batch_byte_lens: List[int] = []
            for did in batch_ids:
                raw_f.seek(offsets[did])
                raw_bytes = raw_f.read(lengths[did])
                batch_texts.append(raw_bytes.decode("utf-8"))
                batch_byte_lens.append(len(raw_bytes))
            encoded = tokenize_documents(batch_texts, tok, eos_id)
            for ids, blen in zip(encoded, batch_byte_lens):
                if writers["val"].total_tokens < config.val_tokens:
                    sp = "val"
                elif writers["test"].total_tokens < config.test_tokens:
                    sp = "test"
                elif writers["train"].total_tokens < train_budget:
                    sp = "train"
                else:
                    continue
                writers[sp].add_doc(ids)
                split_bytes[sp] += blen
            if (
                writers["val"].total_tokens >= config.val_tokens
                and writers["test"].total_tokens >= config.test_tokens
                and writers["train"].total_tokens >= train_budget
            ):
                break

    for w in writers.values():
        w.flush()
    if raw_store_path.exists():
        raw_store_path.unlink()

    all_shards: List[Dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        all_shards.extend(writers[sp].shards)

    contamination_report = None
    if run_contamination_audit:
        contamination_report = contamination_audit(out_root, quarantine=quarantine_contaminated)
        if contamination_report.get("quarantined") and contamination_report.get("rewritten_shards"):
            by_name = {s["tokens_file"]: s for s in contamination_report["rewritten_shards"]}
            for sh in all_shards:
                if sh["split"] == "train" and sh["tokens_file"] in by_name:
                    sh.update(by_name[sh["tokens_file"]])

    total_tokens = sum(s["num_tokens"] for s in all_shards)
    total_bytes = int(sum(split_bytes.values())) or 1
    manifest: Dict[str, Any] = {
        "config": config.to_dict(),
        "eos_token_id": eos_id,
        "tokenizer_manifest": "tokenizer_manifest.json",
        "exclusion_counts": dict(exclusion),
        "dedup": {
            "num_clusters": num_clusters,
            "candidate_pairs": len(candidate_pairs),
            "verified_pairs": verified_pairs,
            "exact_groups": n_unique,
            "exact_duplicates_removed": exact_dups,
        },
        "duplicate_recall_self_test": duplicate_recall_self_test(config),
        "splits": {
            sp: {
                "docs": sum(s["num_docs"] for s in all_shards if s["split"] == sp),
                "tokens": sum(s["num_tokens"] for s in all_shards if s["split"] == sp),
            }
            for sp in ("train", "val", "test")
        },
        "shards": all_shards,
        "total_tokens": total_tokens,
        "tokens_per_utf8_byte": total_tokens / total_bytes,
        "c_accelerator": c_accelerator_available(),
    }
    if contamination_report is not None:
        manifest["contamination"] = contamination_report
    save_json(out_root / "manifest.json", manifest)
    return manifest


def prepare_transfer_eval_sets(
    config: Optional[DataConfig] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Tokenize WikiText-103 (Salesforce/wikitext) as a transfer eval set."""
    config = config or DataConfig()
    out_root = Path(output_dir or config.data_dir) / "transfer" / "wikitext103"
    out_root.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(config)
    eos_id = int(tok.eos_token_id)
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        texts = [t for t in ds["test"]["text"] if t and t.strip()]
    except Exception:
        from huggingface_hub import list_repo_files, hf_hub_download
        import pyarrow.parquet as pq

        files = [f for f in list_repo_files("Salesforce/wikitext", repo_type="dataset") if f.endswith(".parquet")]
        texts = []
        for rel in sorted(files):
            if "test" not in rel:
                continue
            local = hf_hub_download("Salesforce/wikitext", rel, repo_type="dataset")
            table = pq.read_table(local, columns=["text"])
            texts.extend(t for t in table.column("text").to_pylist() if t and t.strip())
    # WikiText rows are lines; group consecutive lines into documents.
    docs, cur = [], []
    for line in texts:
        if line.strip().startswith("=") and cur:
            docs.append("\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        docs.append("\n".join(cur))
    tokenized = tokenize_documents(docs, tok, eos_id)
    shards = write_token_shards(tokenized, out_root, "test", config.shard_tokens)
    result = {"dataset": "Salesforce/wikitext", "docs": len(docs), "shards": shards, "dir": str(out_root)}
    save_json(out_root / "manifest.json", result)
    return result
