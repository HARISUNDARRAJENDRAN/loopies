"""Configuration and shared data contracts for Looped-137M pretraining."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class ModelConfig:
    """Exact 136.86M Looped Decoder specification from Looped-137M-Pretraining.docx."""

    vocab_size: int = 49152
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 12  # 12 for MHA baseline (136.86M); 4 for GQA trial
    head_dim: int = 64
    ffn_dim: int = 2048  # 2048 for MHA baseline; 2400 for param-matched GQA (~137.21M)
    n_prelude: int = 2
    n_core: int = 10
    n_coda: int = 2
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    use_reinjection: bool = True  # h_t = Core((h_{t-1} + h_0) / sqrt(2)) for t >= 2
    looped: bool = True  # False => plain 14-layer baseline (T=1 fixed)
    init_std: float = 0.02
    residual_scale_depth: int = 88  # 2 * 44 max executions => scale o_proj & down_proj by 1/sqrt(88)
    attn_backend: str = "auto"  # "auto" | "varlen" | "flash_varlen" | "flex" | "sdpa_dense"
    ce_chunk_size: int = 2048
    use_liger_ce: bool = True
    gradient_checkpointing: bool = False
    use_fp8_core: bool = False

    def validate(self) -> None:
        assert self.n_heads * self.head_dim == self.d_model, (
            f"n_heads ({self.n_heads}) * head_dim ({self.head_dim}) != d_model ({self.d_model})"
        )
        assert self.n_heads % self.n_kv_heads == 0, (
            f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        )
        assert self.vocab_size > 0 and self.vocab_size <= 65535, "vocab_size must fit uint16"

    @property
    def n_unique_layers(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    def effective_layers(self, num_passes: float) -> float:
        return self.n_prelude + self.n_core * num_passes + self.n_coda

    def approx_training_flops_per_token(self, num_passes: float = 2.5, avg_doc_len: float = 512.0) -> float:
        """Estimate forward+backward FLOPs per token including causal attention."""
        kv_dim = self.n_kv_heads * self.head_dim
        attn_params = (self.d_model * self.d_model) * 2 + (self.d_model * kv_dim) * 2
        ffn_params = 3 * self.d_model * self.ffn_dim
        layer_params = attn_params + ffn_params
        l_eff = self.effective_layers(num_passes)
        active_params = l_eff * layer_params + (self.vocab_size * self.d_model)
        linear_flops = 6.0 * active_params
        # Causal self-attention: ~6 * L_eff * d_model * min(max_seq_len, avg_doc_len)
        attn_flops = 6.0 * l_eff * self.d_model * min(float(self.max_seq_len), avg_doc_len)
        return linear_flops + attn_flops

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class DataConfig:
    """Corpus processing, deduplication, splitting, and packing specification."""

    tokenizer_name: str = "HuggingFaceTB/SmolLM2-135M"
    tokenizer_revision: str = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_subset: str = "sample/10BT"
    dataset_revision: str = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
    seq_len: int = 1024
    val_tokens: int = 5_000_000
    test_tokens: int = 5_000_000
    train_tokens_target: int = 3_100_000_000
    minhash_num_perm: int = 128
    minhash_bands: int = 16
    minhash_rows: int = 8
    minhash_shingle_words: int = 5
    minhash_jaccard_threshold: float = 0.8
    seed: int = 42
    data_dir: str = "/tmp/looped137m_data"
    shard_tokens: int = 100_000_000  # 100M uint16 tokens (~200MB) per shard

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DataConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TrainConfig:
    """Training recipe, optimization, checkpointing, and MoLab session safety."""

    run_name: str = "looped_137m_3b"
    output_dir: str = "/tmp/looped137m_runs"
    hf_repo_id: str = "Harisundar/looped-137m-pretrain"
    upload_to_hf: bool = True
    seed: int = 42
    depth_seed: int = 1337
    global_batch_seqs: int = 64  # 64 * 1024 = 65,536 input positions/update
    micro_batch_seqs: int = 16
    total_updates: int = 45777  # ~3.000B input positions (3,815 for 250M pilot)
    lr_peak: float = 6e-4
    lr_min_ratio: float = 0.1
    warmup_ratio: float = 0.02
    warmup_min_steps: int = 50
    stable_end_ratio: float = 0.80
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    min_depth: int = 1
    max_depth: int = 4
    bf16: bool = True
    compile_model: bool = True
    eval_interval: int = 1000
    eval_batches: int = 32  # fast monitoring val subset (~2.1M tokens); full val for finalists
    eval_depths: Tuple[int, ...] = (1, 2, 3, 4)
    checkpoint_interval: int = 500
    keep_local_checkpoints: int = 2
    log_interval: int = 10
    diagnostics_interval: int = 50
    max_session_seconds: int = 39600  # 11h graceful checkpoint + stop before MoLab 12h cap
    gpu_peak_bf16_tflops: float = 504.0  # RTX PRO 6000 Blackwell dense BF16 TFLOPS

    @property
    def grad_accum_steps(self) -> int:
        assert self.global_batch_seqs % self.micro_batch_seqs == 0, (
            f"global_batch_seqs ({self.global_batch_seqs}) must be divisible by "
            f"micro_batch_seqs ({self.micro_batch_seqs})"
        )
        return self.global_batch_seqs // self.micro_batch_seqs

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["eval_depths"] = list(self.eval_depths)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        d = dict(d)
        if "eval_depths" in d and isinstance(d["eval_depths"], list):
            d["eval_depths"] = tuple(d["eval_depths"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class EvalConfig:
    """Evaluation and reasoning extrapolation configuration."""

    eval_depths: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)
    batch_seqs: int = 16
    pointer_train_hops: Tuple[int, int] = (2, 6)
    pointer_test_hops: Tuple[int, int] = (7, 24)
    route_train_segments: Tuple[int, int] = (2, 5)
    route_test_segments: Tuple[int, int] = (6, 15)
    n_test_problems: int = 1000
    bootstrap_samples: int = 2000
    seed: int = 2026

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("eval_depths", "pointer_train_hops", "pointer_test_hops", "route_train_segments", "route_test_segments"):
            d[k] = list(d[k])
        return d


@dataclass
class PackedBatch:
    """Packed sequence microbatch with exact document isolation metadata.

    Invariants:
      - tokens: [B, S] int64/int32 token IDs in [0, vocab_size)
      - targets: [B, S] int64 aligned next-token labels (-100 for cross-doc, pad, uncontinued tail)
      - positions: [B, S] int64 segment-local RoPE positions (reset to 0 at every doc/segment start)
      - doc_ids: [B, S] int32 segment ID per position within each row
      - cu_seqlens: [num_segments + 1] int32 contiguous cumulative lengths on device,
                    starting at 0 and ending at B * S, strictly increasing; every row boundary
                    starts a new segment so attention never crosses rows or documents.
      - max_seqlen: constant S (1024) to avoid GPU->CPU .max().item() synchronization.
      - valid_targets, eos_targets, excluded_positions: Python ints computed on CPU.
    """

    tokens: torch.Tensor
    targets: torch.Tensor
    positions: torch.Tensor
    doc_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    valid_targets: int
    eos_targets: int
    excluded_positions: int
    shard_idx: int = 0
    sample_offset: int = 0

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "PackedBatch":
        return PackedBatch(
            tokens=self.tokens.to(device, non_blocking=non_blocking),
            targets=self.targets.to(device, non_blocking=non_blocking),
            positions=self.positions.to(device, non_blocking=non_blocking),
            doc_ids=self.doc_ids.to(device, non_blocking=non_blocking),
            cu_seqlens=self.cu_seqlens.to(device, non_blocking=non_blocking),
            max_seqlen=self.max_seqlen,
            valid_targets=self.valid_targets,
            eos_targets=self.eos_targets,
            excluded_positions=self.excluded_positions,
            shard_idx=self.shard_idx,
            sample_offset=self.sample_offset,
        )


def save_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    tmp.replace(p)
