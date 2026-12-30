"""Packed-sequence dataloader over uint16 token shards.

Reads memory-mapped ``tokens_XXXXX.bin`` shards plus ``doc_ends_XXXXX.npy``
document-end offsets (written by :mod:`looped137m.data_prep`) and builds
exact :class:`~looped137m.config.PackedBatch` microbatches:

* ``positions`` — segment-local ``0, 1, 2, ...`` resetting at every document
  boundary and every row boundary (RoPE never sees a cross-document offset).
* ``doc_ids`` — unique segment ID per document/padding segment within a row.
* ``targets`` — the single exact shift: ``tokens[i+1]`` where both positions
  are real and share a segment, else ``-100`` (never shifted again downstream).
* ``cu_seqlens`` — strictly increasing contiguous int32 from 0 to ``B * S``
  with a boundary at every row end and every document/padding start.
* ``valid_targets`` / ``eos_targets`` / ``excluded_positions`` — Python ints
  computed on CPU (no GPU synchronization in the training loop).

Long documents continue across rows as a fresh segment per row (attention
never crosses rows).  If a document's EOS would be left alone at index 0 of
the next row — where its incoming target would be lost — the preceding token
moves with it into the next row and the vacated slot is backfilled with the
following document's first token (see ``_row_source_indices``); every row
still consumes exactly ``seq_len`` stream tokens, so row ``r`` always starts
at stream offset ``r * seq_len`` and random access stays exact.

Iteration is deterministically resumable: ``state_dict`` /
``load_state_dict`` round-trip ``(shard_idx, seq_cursor, epoch,
shuffle_seed)``.  ``get_batch_at(shard_idx, sample_offset, batch_seqs)``
rebuilds any batch exactly for sudden-drop replay diagnostics.
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from looped137m.config import PackedBatch


# ---------------------------------------------------------------------------
# Batch construction from materialized rows
# ---------------------------------------------------------------------------

def construct_packed_batch(
    tokens: np.ndarray,
    doc_ids: np.ndarray,
    positions: np.ndarray,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int] = None,
    shard_idx: int = 0,
    sample_offset: int = 0,
) -> PackedBatch:
    """Build a PackedBatch from ``[B, S]`` token/doc_id/position arrays.

    Targets, cu_seqlens and CPU-side counts are derived here so every caller
    (dataset, tests, replay) shares one exact implementation of the shift.
    """
    tokens = np.asarray(tokens)
    doc_ids = np.asarray(doc_ids)
    positions = np.asarray(positions)
    if tokens.ndim != 2 or tokens.shape != doc_ids.shape or tokens.shape != positions.shape:
        raise ValueError("tokens, doc_ids and positions must share shape [B, S]")
    B, S = tokens.shape
    targets = np.full((B, S), -100, dtype=np.int64)
    if pad_token_id is None:
        real = np.ones((B, S), dtype=bool)
    else:
        real = tokens != pad_token_id
    if S > 1:
        valid = real[:, :-1] & real[:, 1:] & (doc_ids[:, :-1] == doc_ids[:, 1:])
        targets[:, :-1] = np.where(valid, tokens[:, 1:].astype(np.int64), -100)
    valid_mask = targets != -100
    valid_targets = int(valid_mask.sum())
    eos_targets = int(((targets == eos_token_id) & valid_mask).sum()) if eos_token_id is not None else 0
    excluded = int(B * S - valid_targets)

    # Segment starts are exactly the positions whose local position is 0
    # (row starts included by construction).
    starts = np.flatnonzero(np.asarray(positions).reshape(-1) == 0)
    cu = np.concatenate([starts, np.asarray([B * S], dtype=starts.dtype)]).astype(np.int32)
    if cu[0] != 0:
        cu = np.concatenate([np.zeros(1, dtype=np.int32), cu])

    return PackedBatch(
        tokens=torch.from_numpy(np.ascontiguousarray(tokens.astype(np.int64))),
        targets=torch.from_numpy(np.ascontiguousarray(targets)),
        positions=torch.from_numpy(np.ascontiguousarray(positions.astype(np.int64))),
        doc_ids=torch.from_numpy(np.ascontiguousarray(doc_ids.astype(np.int32))),
        cu_seqlens=torch.from_numpy(np.ascontiguousarray(cu)),
        max_seqlen=S,
        valid_targets=valid_targets,
        eos_targets=eos_targets,
        excluded_positions=excluded,
        shard_idx=int(shard_idx),
        sample_offset=int(sample_offset),
    )


# ---------------------------------------------------------------------------
# Shard dataset
# ---------------------------------------------------------------------------

class _Shard:
    def __init__(
        self,
        tokens_path: Path,
        doc_ends_path: Optional[Path],
        seq_len: int,
        allow_missing_doc_ends: bool = False,
    ):
        self.tokens_path = tokens_path
        self.tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
        if doc_ends_path is not None and Path(doc_ends_path).exists():
            self.doc_ends = np.load(doc_ends_path).astype(np.int64)
        elif allow_missing_doc_ends:
            self.doc_ends = np.asarray([len(self.tokens)], dtype=np.int64)
        else:
            raise FileNotFoundError(
                f"Missing required document-boundary file {doc_ends_path} for shard {tokens_path}; "
                "refusing to silently merge documents."
            )
        self.num_rows = len(self.tokens) // seq_len

    def doc_index_at(self, stream_pos: np.ndarray) -> np.ndarray:
        """Document index containing each stream position (vectorized)."""
        return np.searchsorted(self.doc_ends, stream_pos, side="right")


def _auto_detect_eos_id(data_dir: Path) -> Optional[int]:
    for base in (data_dir, data_dir.parent):
        for fname in ("tokenizer_manifest.json", "manifest.json"):
            p = base / fname
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    if "eos_token_id" in d and d["eos_token_id"] is not None:
                        return int(d["eos_token_id"])
                except Exception:
                    continue
    return None


class PackedShardDataset:
    """Random-access packed rows over one split directory of token shards."""

    def __init__(
        self,
        data_dir: str | Path,
        seq_len: int = 1024,
        eos_token_id: Optional[int] = None,
        split: Optional[str] = None,
        pad_token_id: Optional[int] = None,
        allow_missing_doc_ends: bool = False,
        seed: Optional[int] = None,  # accepted for API compatibility (shuffling lives in loader)
    ):
        _ = seed
        self.seq_len = int(seq_len)
        root_base = Path(data_dir)
        self.eos_token_id = eos_token_id if eos_token_id is not None else _auto_detect_eos_id(root_base)
        self.pad_token_id = pad_token_id
        root = root_base
        if split is not None and (root / split).is_dir():
            root = root / split
        self.root = root
        token_files = sorted(root.glob("tokens_*.bin"))
        if not token_files:
            raise FileNotFoundError(f"no tokens_*.bin shards under {root}")
        self.shards: List[_Shard] = []
        for tf in token_files:
            ends = root / tf.name.replace("tokens_", "doc_ends_").replace(".bin", ".npy")
            self.shards.append(_Shard(tf, ends, self.seq_len, allow_missing_doc_ends=allow_missing_doc_ends))
        self._rows_per_shard = [s.num_rows for s in self.shards]
        self.num_rows = int(sum(self._rows_per_shard))

    # ---------------------------------------------------------- row building
    def _row_source_indices(self, shard: _Shard, row: int) -> np.ndarray:
        """Stream index backing each of the row's ``seq_len`` positions.

        Identity except for the lone-EOS fix: when the token at the next row
        boundary is an EOS whose document started earlier (the EOS would sit
        alone at index 0 of the next row), the preceding token moves with it
        and this row's last slot is backfilled with the following document's
        first token.  The mirror adjustment is applied when building the
        next row itself (its first two slots come from ``p-1, p``).
        """
        S = self.seq_len
        start = row * S
        src = start + np.arange(S, dtype=np.int64)
        total = len(shard.tokens)
        eos = self.eos_token_id
        if eos is None:
            return src
        # Incoming lone EOS: this row starts with an EOS ending a longer doc.
        if row > 0 and start < total and int(shard.tokens[start]) == eos:
            doc = int(shard.doc_index_at(np.asarray([start]))[0])
            doc_start = int(shard.doc_ends[doc - 1]) if doc > 0 else 0
            doc_end = int(shard.doc_ends[doc]) if doc < len(shard.doc_ends) else total
            if doc_start < start and doc_end == start + 1:
                src[0] = start - 1
                src[1] = start
                # src[2:] already equals start+2 .. start+S-1 via identity+shift
                src[2:] = start + np.arange(2, S, dtype=np.int64)
        # Outgoing lone EOS: the next row would start with one.
        nxt = start + S
        if nxt < total and int(shard.tokens[nxt]) == eos:
            doc = int(shard.doc_index_at(np.asarray([nxt]))[0])
            doc_start = int(shard.doc_ends[doc - 1]) if doc > 0 else 0
            doc_end = int(shard.doc_ends[doc]) if doc < len(shard.doc_ends) else total
            if doc_start < nxt and doc_end == nxt + 1 and nxt + 1 < total:
                src[-1] = nxt + 1
        return src

    def build_row(self, shard_idx: int, row: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(tokens, doc_ids, positions)`` int arrays of length S."""
        shard = self.shards[shard_idx]
        if row < 0 or row >= shard.num_rows:
            raise IndexError(f"row {row} out of range for shard {shard_idx} ({shard.num_rows} rows)")
        src = self._row_source_indices(shard, row)
        tokens = np.asarray(shard.tokens[src]).astype(np.int64)
        doc_of = shard.doc_index_at(src)
        # Segments are maximal runs of one document within the row.
        new_seg = np.ones(self.seq_len, dtype=bool)
        new_seg[1:] = doc_of[1:] != doc_of[:-1]
        seg_ids = np.cumsum(new_seg) - 1
        # position within segment: index - segment start index (propagated)
        last_start = np.maximum.accumulate(np.where(new_seg, np.arange(self.seq_len), 0))
        positions = np.arange(self.seq_len, dtype=np.int64) - last_start
        return tokens, seg_ids.astype(np.int64), positions

    def build_batch(self, shard_idx: int, row_start: int, batch_seqs: int) -> PackedBatch:
        rows = [self.build_row(shard_idx, row_start + i) for i in range(batch_seqs)]
        tokens = np.stack([r[0] for r in rows])
        doc_ids = np.stack([r[1] for r in rows])
        positions = np.stack([r[2] for r in rows])
        return construct_packed_batch(
            tokens, doc_ids, positions, self.eos_token_id, self.pad_token_id,
            shard_idx=shard_idx, sample_offset=row_start,
        )

    def get_batch_at(self, shard_idx: int, sample_offset: int, batch_seqs: int) -> PackedBatch:
        """Rebuild exactly the batch starting at a recorded shard/offset."""
        shard = self.shards[shard_idx]
        if sample_offset < 0 or sample_offset + batch_seqs > shard.num_rows:
            raise IndexError(
                f"batch at shard {shard_idx} offset {sample_offset} size {batch_seqs} "
                f"exceeds {shard.num_rows} rows"
            )
        return self.build_batch(shard_idx, sample_offset, batch_seqs)

    def __len__(self) -> int:
        return self.num_rows


# ---------------------------------------------------------------------------
# Sequential loader with exact resumability + optional prefetch
# ---------------------------------------------------------------------------

class PackedDataLoader:
    """Deterministic sequential loader over a :class:`PackedShardDataset`.

    When ``shuffle=True``, shard visit order is a permutation seeded by
    ``shuffle_seed + epoch``; when ``shuffle=False``, shards are visited in
    canonical order ``[0, 1, ...]``. ``state_dict`` always reflects the exact
    *consumed* cursor (even with ``prefetch=True``) so checkpoint resume never
    skips or duplicates batches.
    """

    def __init__(
        self,
        dataset: PackedShardDataset,
        batch_seqs: int = 16,
        shuffle: bool = True,
        shuffle_seed: int = 42,
        seed: Optional[int] = None,
        prefetch: bool | int = False,
        pin_memory: bool = False,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.batch_seqs = int(batch_seqs)
        self.shuffle = bool(shuffle)
        self.shuffle_seed = int(seed if seed is not None else shuffle_seed)
        self.prefetch = bool(prefetch)
        self.prefetch_size = int(prefetch) if isinstance(prefetch, int) and prefetch > 1 else 2
        self.pin_memory = bool(pin_memory)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._shard_order: List[int] = []
        self._order_pos = 0
        self._seq_cursor = 0
        self._reset_order()

    # ------------------------------------------------------------- ordering
    def _reset_order(self) -> None:
        n_shards = len(self.dataset.shards)
        if self.shuffle:
            rng = np.random.default_rng(self.shuffle_seed + self.epoch)
            self._shard_order = rng.permutation(n_shards).tolist()
        else:
            self._shard_order = list(range(n_shards))
        self._order_pos = 0
        self._seq_cursor = 0

    def reset(self) -> None:
        """Reset loader to the beginning of epoch 0 (deterministic validation / replay)."""
        self.epoch = 0
        self._reset_order()

    @property
    def shard_idx(self) -> int:
        if self._order_pos < len(self._shard_order):
            return int(self._shard_order[self._order_pos])
        return int(self._shard_order[-1]) if self._shard_order else 0

    @property
    def seq_cursor(self) -> int:
        return self._seq_cursor

    def state_dict(self) -> Dict[str, Any]:
        return {
            "shard_idx": self.shard_idx,
            "seq_cursor": int(self._seq_cursor),
            "epoch": int(self.epoch),
            "shuffle": bool(self.shuffle),
            "shuffle_seed": int(self.shuffle_seed),
            "order_pos": int(self._order_pos),
            "shard_order": list(self._shard_order),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "shuffle" in state:
            self.shuffle = bool(state["shuffle"])
        self.shuffle_seed = int(state.get("shuffle_seed", self.shuffle_seed))
        self.epoch = int(state.get("epoch", 0))
        self._reset_order()
        if "shard_order" in state and list(state["shard_order"]):
            self._shard_order = [int(x) for x in state["shard_order"]]
        if "order_pos" in state:
            self._order_pos = int(state["order_pos"])
        else:
            target_shard = int(state.get("shard_idx", self.shard_idx))
            self._order_pos = self._shard_order.index(target_shard) if target_shard in self._shard_order else 0
        self._seq_cursor = int(state.get("seq_cursor", 0))

    # ------------------------------------------------------------ iteration
    def _build_batch_at_cursor(
        self, shard_order: List[int], order_pos: int, seq_cursor: int
    ) -> Tuple[Optional[PackedBatch], int, int]:
        while order_pos < len(shard_order):
            shard_idx = int(shard_order[order_pos])
            shard = self.dataset.shards[shard_idx]
            remaining = shard.num_rows - seq_cursor
            if remaining <= 0:
                order_pos += 1
                seq_cursor = 0
                continue
            if remaining < self.batch_seqs:
                if self.drop_last:
                    order_pos += 1
                    seq_cursor = 0
                    continue
                take = remaining
            else:
                take = self.batch_seqs
            batch = self.dataset.build_batch(shard_idx, seq_cursor, take)
            next_cursor = seq_cursor + take
            if self.pin_memory and torch.cuda.is_available():
                batch = PackedBatch(
                    tokens=batch.tokens.pin_memory(), targets=batch.targets.pin_memory(),
                    positions=batch.positions.pin_memory(), doc_ids=batch.doc_ids.pin_memory(),
                    cu_seqlens=batch.cu_seqlens.pin_memory(), max_seqlen=batch.max_seqlen,
                    valid_targets=batch.valid_targets, eos_targets=batch.eos_targets,
                    excluded_positions=batch.excluded_positions,
                    shard_idx=batch.shard_idx, sample_offset=batch.sample_offset,
                )
            return batch, order_pos, next_cursor
        return None, order_pos, seq_cursor

    def __iter__(self) -> Iterator[PackedBatch]:
        if not self.prefetch:
            while True:
                batch, new_pos, new_cur = self._build_batch_at_cursor(
                    self._shard_order, self._order_pos, self._seq_cursor
                )
                if batch is None:
                    break
                self._order_pos = new_pos
                self._seq_cursor = new_cur
                yield batch
            self.epoch += 1
            self._reset_order()
            return

        q: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=self.prefetch_size)
        stop = threading.Event()
        shard_order_snap = list(self._shard_order)
        start_pos = int(self._order_pos)
        start_cur = int(self._seq_cursor)

        def _put_cancellable(item: Tuple[str, Any]) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def producer():
            pos, cur = start_pos, start_cur
            try:
                while not stop.is_set():
                    batch, pos, cur = self._build_batch_at_cursor(shard_order_snap, pos, cur)
                    if batch is None:
                        _put_cancellable(("end", None))
                        return
                    if not _put_cancellable(("batch", (batch, pos, cur))):
                        return
            except Exception as exc:
                _put_cancellable(("error", exc))

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        exhausted = False
        try:
            while True:
                kind, payload = q.get()
                if kind == "error":
                    raise payload
                if kind == "end":
                    exhausted = True
                    break
                batch, new_pos, new_cur = payload
                # Advance observable state ONLY when batch is actually consumed!
                self._order_pos = new_pos
                self._seq_cursor = new_cur
                yield batch
        finally:
            stop.set()
            # Drain queue so producer cannot block on put
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            thread.join(timeout=5.0)
        if exhausted:
            self.epoch += 1
            self._reset_order()

    def __len__(self) -> int:
        total = 0
        for shard in self.dataset.shards:
            total += shard.num_rows // self.batch_seqs if self.drop_last else -(-shard.num_rows // self.batch_seqs)
        return total

    def get_batch_at(self, shard_idx: int, sample_offset: int, batch_seqs: Optional[int] = None) -> PackedBatch:
        return self.dataset.get_batch_at(shard_idx, sample_offset, batch_seqs or self.batch_seqs)
