"""End-to-end experiment orchestration helpers for MoLab RTX PRO 6000 execution."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from looped137m.attention import select_attn_backend
from looped137m.benchmark import benchmark_matrix
from looped137m.checkpoint import CheckpointManager, verify_resumability
from looped137m.config import DataConfig, EvalConfig, ModelConfig, TrainConfig, save_json
from looped137m.data_prep import (
    contamination_audit,
    prepare_corpus,
    prepare_transfer_eval_sets,
)
from looped137m.dataloader import PackedDataLoader, PackedShardDataset
from looped137m.eval import (
    PointerChasingTask,
    RouteComparisonTask,
    evaluate_latency_and_cache,
    evaluate_lm_depths,
    evaluate_reasoning_depths,
    finetune_on_reasoning,
)
from looped137m.losses import get_resolved_ce_impl
from looped137m.model import LoopedDecoderLM
from looped137m.optim import maybe_enable_fp8_core
from looped137m.trainer import Trainer


def probe_environment() -> Dict[str, Any]:
    """Collect exact hardware, CUDA, PyTorch, package, disk, and attention backend info."""
    import importlib.util
    import platform
    import shutil

    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gcc": shutil.which("gcc"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "vram_gb": round(props.total_memory / 1e9, 2),
            "sm": f"{props.major}.{props.minor}",
            "multiprocessors": props.multi_processor_count,
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
        dev = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        info["attn_backends"] = {
            b: (select_attn_backend(b, dev, dtype) == b)
            for b in ("varlen", "flash_varlen", "flex", "sdpa_dense")
        }
        info["attn_auto"] = select_attn_backend("auto", dev, dtype)
    else:
        info["gpu"] = None
        info["attn_auto"] = "sdpa_dense"

    pkgs = {}
    for k in (
        "triton", "flash_attn", "liger_kernel", "torchao", "transformer_engine",
        "transformers", "datasets", "tokenizers", "huggingface_hub", "plotly",
        "pyarrow", "pynvml", "marimo",
    ):
        if importlib.util.find_spec(k):
            try:
                m = __import__(k)
                pkgs[k] = getattr(m, "__version__", "installed")
            except Exception as exc:
                pkgs[k] = f"import_err:{type(exc).__name__}"
        else:
            pkgs[k] = None
    info["packages"] = pkgs

    for label, cmd in (("disk", ["df", "-h", ".", "/tmp"]), ("ram", ["free", "-h"])):
        try:
            info[label] = subprocess.check_output(cmd, timeout=5).decode().strip()
        except Exception as exc:
            info[label] = repr(exc)
    return info


def build_model_and_loaders(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_dir: str,
    seq_len: int = 1024,
    prefetch_train: bool = False,
) -> tuple[LoopedDecoderLM, PackedDataLoader, PackedDataLoader]:
    """Instantiate model (with optional FP8 core + submodule compile) and loaders."""
    torch.manual_seed(train_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopedDecoderLM(model_cfg).to(device)
    if model_cfg.use_fp8_core:
        fp8_status = maybe_enable_fp8_core(model, model_cfg)
        print("[runner] FP8 status:", fp8_status, flush=True)
    if train_cfg.compile_model and device.type == "cuda":
        model.compile_modules(mode="default")

    train_ds = PackedShardDataset(data_dir, split="train", seq_len=seq_len)
    val_ds = PackedShardDataset(data_dir, split="val", seq_len=seq_len)
    train_loader = PackedDataLoader(
        train_ds,
        batch_seqs=train_cfg.micro_batch_seqs,
        shuffle=True,
        shuffle_seed=train_cfg.seed,
        prefetch=prefetch_train,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = PackedDataLoader(
        val_ds,
        batch_seqs=train_cfg.micro_batch_seqs,
        shuffle=False,
        shuffle_seed=train_cfg.seed,
        prefetch=False,
        pin_memory=(device.type == "cuda"),
    )
    return model, train_loader, val_loader


def run_stage_benchmarks(
    data_dir: str,
    output_path: str = "/tmp/looped137m_runs/benchmark_results.json",
    configs: Optional[Sequence[Dict[str, Any]]] = None,
    warmup_updates: int = 10,
    timed_updates: int = 40,
    repeats: int = 3,
) -> List[Dict[str, Any]]:
    """Run targeted hill-climbing benchmarks on the RTX PRO 6000."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    avail_backends = [b for b in ("varlen", "flash_varlen", "flex", "sdpa_dense") if select_attn_backend(b, device, dtype) == b]
    best_backend = avail_backends[0] if avail_backends else "sdpa_dense"

    if configs is None:
        configs = []
        # Step 1: Compare available attention backends at microbatch 16 eager
        for b in avail_backends:
            configs.append({"attn_backend": b, "micro_batch_seqs": 16, "compile_model": False, "use_liger_ce": False, "gradient_checkpointing": False})
        # Step 2: Microbatch sweep + compile + Liger on best backend
        for mb in (16, 32, 64):
            configs.append({"attn_backend": best_backend, "micro_batch_seqs": mb, "compile_model": True, "use_liger_ce": False, "gradient_checkpointing": False})
            configs.append({"attn_backend": best_backend, "micro_batch_seqs": mb, "compile_model": True, "use_liger_ce": True, "gradient_checkpointing": False})

    def model_factory(mcfg: ModelConfig, tcfg: TrainConfig):
        m = LoopedDecoderLM(mcfg).to(device)
        if mcfg.use_fp8_core:
            maybe_enable_fp8_core(m, mcfg)
        if tcfg.compile_model and device.type == "cuda":
            m.compile_modules(mode="default")
        return m

    def loader_factory(tcfg: TrainConfig):
        ds = PackedShardDataset(data_dir, split="train", seq_len=1024)
        return PackedDataLoader(ds, batch_seqs=tcfg.micro_batch_seqs, shuffle=True, shuffle_seed=42, pin_memory=(device.type == "cuda"))

    return benchmark_matrix(
        model_factory=model_factory,
        loader_factory=loader_factory,
        configs=configs,
        warmup_updates=warmup_updates,
        timed_updates=timed_updates,
        repeats=repeats,
        output_path=output_path,
    )


def run_training_experiment(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_dir: str,
    resume_from: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Build, optionally resume, and train one configured experiment."""
    model, train_loader, val_loader = build_model_and_loaders(model_cfg, train_cfg, data_dir)
    trainer = Trainer(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer_dir=tokenizer_dir,
    )
    if resume_from:
        trainer.resume_from_checkpoint(resume_from)
    return trainer.train(max_steps=max_steps)


def upload_artifacts_to_hf(
    local_path: str | Path,
    path_in_repo: str,
    hf_repo_id: str = "Harisundar/looped-137m-pretrain",
) -> str:
    """Upload an experiment log, audit manifest, val/test shard, or model card to private HF repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hf_repo_id, repo_type="model", private=True, exist_ok=True)
    p = Path(local_path)
    if p.is_dir():
        res = api.upload_folder(
            folder_path=str(p), path_in_repo=path_in_repo, repo_id=hf_repo_id, repo_type="model"
        )
    else:
        res = api.upload_file(
            path_or_fileobj=str(p), path_in_repo=path_in_repo, repo_id=hf_repo_id, repo_type="model"
        )
    return str(res)
