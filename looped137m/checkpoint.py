"""Resumable checkpointing with SHA-256 integrity and asynchronous HF upload.

Local layout (ephemeral disk):
    <output_dir>/<run_name>/checkpoints/<tag>/
        model_state.pt     raw uncompiled state_dict (``_orig_mod.`` stripped)
        trainer_state.pt   optimizer/scheduler/RNG/dataloader/depth_rng/step state
        config.json        ModelConfig + TrainConfig + git/env metadata
        checksums.json     SHA-256 of every saved file
        tokenizer/         tokenizer files (when provided)
        code/              architecture snapshot (best/final checkpoints)

HF layout (private repo): ``checkpoints/<run_name>/<tag>/`` uploaded from a
background thread so GPU training is never blocked by network I/O. Live upload
status is mirrored to ``<output_dir>/<run_name>/hf_sync_status.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import queue
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from looped137m.config import ModelConfig, TrainConfig, save_json

_CODE_SNAPSHOT_FILES = ("model.py", "attention.py", "losses.py", "config.py")


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_orig_mod_key(key: str) -> str:
    return ".".join(p for p in key.split(".") if p != "_orig_mod")


def strip_orig_mod_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {_strip_orig_mod_key(k): v for k, v in state_dict.items()}


def _adapt_keys_to_model(state_dict: Dict[str, Any], model: torch.nn.Module) -> Dict[str, Any]:
    """Map canonical checkpoint keys onto the model's actual keys (supports whole & submodule torch.compile)."""
    stripped = strip_orig_mod_prefix(state_dict)
    try:
        model_keys = list(model.state_dict().keys())
    except Exception:
        return stripped
    if not model_keys:
        return stripped
    canonical_to_model = {_strip_orig_mod_key(mk): mk for mk in model_keys}
    adapted: Dict[str, Any] = {}
    for ck, val in stripped.items():
        adapted[canonical_to_model.get(ck, ck)] = val
    return adapted


def verify_checksums(ckpt_dir: str | Path) -> bool:
    ckpt = Path(ckpt_dir)
    checksums_path = ckpt / "checksums.json"
    if not checksums_path.exists():
        return False
    with open(checksums_path, "r", encoding="utf-8") as f:
        recorded = json.load(f)
    for rel, expected in recorded.items():
        target = ckpt / rel
        if not target.exists():
            return False
        if compute_file_sha256(target) != expected:
            return False
    return True


def _git_metadata() -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=5
        ).decode().strip()
    except Exception:
        meta["git_commit"] = None
    try:
        meta["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=5
            ).decode().strip()
        )
    except Exception:
        meta["git_dirty"] = None
    return meta


def _env_metadata() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            meta["gpu_name"] = props.name
            meta["gpu_capability"] = f"{props.major}.{props.minor}"
            meta["gpu_total_memory_gb"] = props.total_memory / 1e9
        except Exception:
            pass
    meta.update(_git_metadata())
    return meta


class CheckpointManager:
    """Atomic local checkpoint saves + background Hugging Face uploads."""

    def __init__(
        self,
        output_dir: str,
        run_name: str,
        hf_repo_id: Optional[str],
        upload_to_hf: bool = True,
        keep_local: int = 2,
        hf_rolling_tag: Optional[str] = "latest",
        hf_squash_every: int = 3,
    ):
        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.hf_repo_id = hf_repo_id
        self.upload_to_hf = bool(upload_to_hf and hf_repo_id)
        self.keep_local = int(keep_local)
        self.hf_rolling_tag = hf_rolling_tag
        self.hf_squash_every = int(hf_squash_every)
        self._upload_count = 0
        self.run_dir = self.output_dir / run_name
        self.ckpt_root = self.run_dir / "checkpoints"
        self.ckpt_root.mkdir(parents=True, exist_ok=True)
        self.hf_status_path = self.run_dir / "hf_sync_status.json"

        self._upload_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._status_lock = threading.Lock()
        self._in_flight_tags: set = set()
        self._failed_uploads: int = 0
        self.hf_status: Dict[str, Any] = {
            "state": "idle",  # pending | uploading | uploaded | verified | failed
            "run_name": run_name,
            "hf_repo_id": hf_repo_id,
            "last_uploaded_step": None,
            "last_tag": None,
            "last_error": None,
            "pending_uploads": 0,
            "failed_uploads": 0,
            "updated_at": time.time(),
        }
        self._write_hf_status()
        self._upload_thread: Optional[threading.Thread] = None
        if self.upload_to_hf:
            self._upload_thread = threading.Thread(
                target=self._upload_worker, name="hf-uploader", daemon=True
            )
            self._upload_thread.start()

    # -- status ---------------------------------------------------------
    def _set_status(self, **updates: Any) -> None:
        with self._status_lock:
            self.hf_status.update(updates)
            self.hf_status["updated_at"] = time.time()
            self._write_hf_status()

    def _write_hf_status(self) -> None:
        try:
            save_json(self.hf_status_path, dict(self.hf_status))
        except Exception:
            pass

    def get_hf_status(self) -> Dict[str, Any]:
        with self._status_lock:
            return dict(self.hf_status)

    # -- background upload ----------------------------------------------
    def _upload_worker(self) -> None:
        while True:
            job = self._upload_queue.get()
            if job is None:
                self._upload_queue.task_done()
                break
            stage_dir = Path(job["stage_dir"])
            tag = job["tag"]
            step = job.get("step")
            self._set_status(state="uploading", last_tag=tag)
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                api.create_repo(repo_id=self.hf_repo_id, private=True, exist_ok=True)
                remote_tag = (
                    self.hf_rolling_tag
                    if (self.hf_rolling_tag and tag.startswith("step-"))
                    else tag
                )
                remote_prefix = f"checkpoints/{self.run_name}/{remote_tag}"
                api.upload_folder(
                    folder_path=str(stage_dir),
                    repo_id=self.hf_repo_id,
                    path_in_repo=remote_prefix,
                    repo_type="model",
                    delete_patterns=["*"],
                )
                self._upload_count += 1
                if self.hf_squash_every > 0 and self._upload_count % self.hf_squash_every == 0:
                    try:
                        api.super_squash_history(
                            repo_id=self.hf_repo_id,
                            repo_type="model",
                            commit_message=f"Squash history after {self.run_name}/{remote_tag} (step {step})",
                        )
                    except Exception:
                        pass
                self._set_status(state="uploaded", last_tag=tag, last_uploaded_step=step, last_error=None)
                # Verify critical remote files exist before marking verified.
                verified = True
                try:
                    verified = bool(
                        api.file_exists(self.hf_repo_id, f"{remote_prefix}/checksums.json", repo_type="model")
                        and api.file_exists(self.hf_repo_id, f"{remote_prefix}/model_state.pt", repo_type="model")
                    )
                except Exception:
                    verified = False
                self._set_status(
                    state="verified" if verified else "uploaded",
                    last_tag=tag,
                    last_uploaded_step=step,
                    last_error=None,
                )
                # Clean up immutable staging copy only after successful upload.
                if job.get("cleanup_stage") and stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
            except Exception as exc:
                with self._status_lock:
                    self._failed_uploads += 1
                    self.hf_status["failed_uploads"] = self._failed_uploads
                self._set_status(state="failed", last_tag=tag, last_error=repr(exc))
            finally:
                with self._status_lock:
                    self._in_flight_tags.discard(tag)
                    self.hf_status["pending_uploads"] = max(
                        0, int(self.hf_status.get("pending_uploads", 0)) - 1
                    )
                    self._write_hf_status()
                self._prune_local(protect={"best", "final"})
                self._upload_queue.task_done()

    def _make_immutable_stage(self, ckpt_dir: Path, tag: str, step: int) -> Tuple[Path, bool]:
        """Create an immutable hardlink/copy snapshot for async upload so overwrites (e.g. `best`) never race."""
        stage_root = self.run_dir / ".upload_stage"
        stage_root.mkdir(parents=True, exist_ok=True)
        stage_dir = stage_root / f"{tag}-s{step}-{int(time.time() * 1000)}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            shutil.copytree(ckpt_dir, stage_dir, copy_function=os.link)
        except Exception:
            shutil.copytree(ckpt_dir, stage_dir)
        return stage_dir, True

    def _enqueue_upload(self, ckpt_dir: Path, tag: str, step: Optional[int]) -> None:
        if not self.upload_to_hf:
            return
        stage_dir, cleanup_stage = self._make_immutable_stage(ckpt_dir, tag, int(step or 0))
        with self._status_lock:
            self._in_flight_tags.add(tag)
            self.hf_status["pending_uploads"] = int(self.hf_status.get("pending_uploads", 0)) + 1
            self.hf_status["state"] = "pending"
            self.hf_status["last_tag"] = tag
            self.hf_status["updated_at"] = time.time()
            self._write_hf_status()
        self._upload_queue.put({
            "stage_dir": str(stage_dir),
            "cleanup_stage": cleanup_stage,
            "tag": tag,
            "step": step,
        })

    def wait_for_uploads(self, timeout: Optional[float] = None) -> bool:
        """Block until the upload queue drains. Returns True only if drained with zero failed uploads."""
        if not self.upload_to_hf:
            return True
        if timeout is None:
            self._upload_queue.join()
            with self._status_lock:
                return self.hf_status.get("state") != "failed"
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._status_lock:
                pending = int(self.hf_status.get("pending_uploads", 0))
                failed = self.hf_status.get("state") == "failed"
            if pending == 0 and self._upload_queue.empty():
                return not failed
            time.sleep(0.2)
        return False

    def close(self) -> None:
        if self._upload_thread is not None and self._upload_thread.is_alive():
            self._upload_queue.put(None)
            self._upload_thread.join(timeout=10)

    # -- saving -----------------------------------------------------------
    def save_checkpoint(
        self,
        tag: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        step: int = 0,
        tokens_seen: int = 0,
        valid_targets_seen: int = 0,
        best_val_loss: float = float("inf"),
        elapsed_train_seconds: float = 0.0,
        dataloader: Any = None,
        depth_rng: Optional[random.Random] = None,
        model_cfg: Optional[ModelConfig] = None,
        train_cfg: Optional[TrainConfig] = None,
        tokenizer_dir: Optional[str | Path] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save a complete resumable checkpoint atomically; enqueue HF upload."""
        final_dir = self.ckpt_root / tag
        tmp_dir = self.ckpt_root / f".{tag}.tmp-{threading.get_ident()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            # model_state.pt: raw uncompiled weights.
            raw_model = getattr(model, "_orig_mod", model)
            model_state = strip_orig_mod_prefix(raw_model.state_dict())
            torch.save(model_state, tmp_dir / "model_state.pt")

            trainer_state: Dict[str, Any] = {
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "valid_targets_seen": int(valid_targets_seen),
                "best_val_loss": float(best_val_loss),
                "elapsed_train_seconds": float(elapsed_train_seconds),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scheduler": scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "depth_rng": depth_rng.getstate() if depth_rng is not None and hasattr(depth_rng, "getstate") else None,
                "dataloader": dataloader.state_dict() if dataloader is not None and hasattr(dataloader, "state_dict") else None,
            }
            if extra:
                trainer_state["extra"] = extra
            torch.save(trainer_state, tmp_dir / "trainer_state.pt")

            config_payload: Dict[str, Any] = {
                "run_name": self.run_name,
                "tag": tag,
                "step": int(step),
                "model_config": model_cfg.to_dict() if model_cfg is not None else None,
                "train_config": train_cfg.to_dict() if train_cfg is not None else None,
                "environment": _env_metadata(),
            }
            save_json(tmp_dir / "config.json", config_payload)

            if tokenizer_dir is not None and Path(tokenizer_dir).exists():
                dest = tmp_dir / "tokenizer"
                dest.mkdir(exist_ok=True)
                for item in Path(tokenizer_dir).iterdir():
                    if item.is_file():
                        shutil.copy2(item, dest / item.name)

            if tag in ("best", "final") or tag.startswith("best") or tag.startswith("final"):
                code_dest = tmp_dir / "code"
                code_dest.mkdir(exist_ok=True)
                pkg_dir = Path(__file__).resolve().parent
                for fname in _CODE_SNAPSHOT_FILES:
                    src = pkg_dir / fname
                    if src.exists():
                        shutil.copy2(src, code_dest / fname)

            # checksums.json over every saved file (excluding itself).
            checksums: Dict[str, str] = {}
            for path in sorted(tmp_dir.rglob("*")):
                if path.is_file() and path.name != "checksums.json":
                    checksums[str(path.relative_to(tmp_dir))] = compute_file_sha256(path)
            save_json(tmp_dir / "checksums.json", checksums)

            if final_dir.exists():
                shutil.rmtree(final_dir)
            tmp_dir.replace(final_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        self._prune_local(protect={tag, "best", "final"})
        self._enqueue_upload(final_dir, tag, int(step))
        return final_dir

    def _prune_local(self, protect: set) -> None:
        try:
            with self._status_lock:
                protected = set(protect) | set(self._in_flight_tags)
            step_dirs = []
            for entry in self.ckpt_root.iterdir():
                if entry.is_dir() and entry.name.startswith("step-"):
                    try:
                        step_dirs.append((int(entry.name.split("-", 1)[1]), entry))
                    except (ValueError, IndexError):
                        continue
            step_dirs.sort()
            keep = {name for _, name in [(s, p.name) for s, p in step_dirs[-self.keep_local:]]} if self.keep_local > 0 else set()
            for _, entry in step_dirs:
                if entry.name not in keep and entry.name not in protected:
                    shutil.rmtree(entry, ignore_errors=True)
        except Exception:
            pass

    # -- loading ----------------------------------------------------------
    def resolve_checkpoint_dir(self, ckpt_dir_or_hf_tag: str | Path, download_from_hf: bool = True) -> Path:
        candidate = Path(ckpt_dir_or_hf_tag)
        if candidate.exists():
            return candidate
        local = self.ckpt_root / str(ckpt_dir_or_hf_tag)
        if local.exists():
            return local
        if download_from_hf and self.hf_repo_id:
            from huggingface_hub import snapshot_download

            tag = str(ckpt_dir_or_hf_tag)
            cache_root = self.run_dir / "hf_downloads"
            snapshot_download(
                repo_id=self.hf_repo_id,
                repo_type="model",
                allow_patterns=[f"checkpoints/{self.run_name}/{tag}/**"],
                local_dir=str(cache_root),
            )
            downloaded = cache_root / "checkpoints" / self.run_name / tag
            if downloaded.exists():
                return downloaded
        raise FileNotFoundError(f"checkpoint not found locally or on HF: {ckpt_dir_or_hf_tag}")

    def load_checkpoint(
        self,
        ckpt_dir_or_hf_tag: str | Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        dataloader: Any = None,
        depth_rng: Optional[random.Random] = None,
        download_from_hf: bool = True,
    ) -> Dict[str, Any]:
        """Verify checksums, then restore model/optimizer/scheduler/RNG state bit-exactly."""
        ckpt_dir = self.resolve_checkpoint_dir(ckpt_dir_or_hf_tag, download_from_hf=download_from_hf)
        if not verify_checksums(ckpt_dir):
            raise ValueError(f"SHA-256 checksum verification failed for checkpoint: {ckpt_dir}")

        model_state = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(_adapt_keys_to_model(model_state, model), strict=True)

        trainer_state: Dict[str, Any] = {}
        trainer_path = ckpt_dir / "trainer_state.pt"
        if trainer_path.exists():
            trainer_state = torch.load(trainer_path, map_location="cpu", weights_only=False)
            if optimizer is not None and trainer_state.get("optimizer") is not None:
                optimizer.load_state_dict(trainer_state["optimizer"])
            if scheduler is not None and trainer_state.get("scheduler") is not None and hasattr(scheduler, "load_state_dict"):
                scheduler.load_state_dict(trainer_state["scheduler"])
            if dataloader is not None and trainer_state.get("dataloader") is not None and hasattr(dataloader, "load_state_dict"):
                dataloader.load_state_dict(trainer_state["dataloader"])
            if depth_rng is not None and trainer_state.get("depth_rng") is not None and hasattr(depth_rng, "setstate"):
                depth_rng.setstate(trainer_state["depth_rng"])
            if trainer_state.get("python_rng") is not None:
                random.setstate(trainer_state["python_rng"])
            if trainer_state.get("numpy_rng") is not None:
                np.random.set_state(trainer_state["numpy_rng"])
            if trainer_state.get("torch_rng") is not None:
                torch.set_rng_state(trainer_state["torch_rng"])
            if trainer_state.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(trainer_state["cuda_rng"])
        trainer_state["_ckpt_dir"] = str(ckpt_dir)
        return trainer_state


def verify_resumability(trainer: Any, checkpoint_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Pre-training resumability check for a Trainer-like object.

    Verifies checkpoint integrity (when a dir is given), model key coverage,
    and that optimizer/scheduler/dataloader/depth_rng hooks exist. Non-destructive.
    """
    checks: Dict[str, Any] = {}
    model = getattr(trainer, "model", None)
    checks["has_model"] = model is not None
    checks["has_optimizer"] = getattr(trainer, "optimizer", None) is not None
    checks["has_scheduler"] = getattr(trainer, "scheduler", None) is not None
    checks["has_depth_rng"] = getattr(trainer, "depth_rng", None) is not None
    loader = getattr(trainer, "train_loader", None)
    checks["dataloader_state"] = bool(
        loader is not None and hasattr(loader, "state_dict") and hasattr(loader, "load_state_dict")
    )
    checks["step"] = getattr(trainer, "step", None)
    if checkpoint_dir is not None:
        ckpt = Path(checkpoint_dir)
        checks["checkpoint_exists"] = ckpt.exists()
        checks["checksums_ok"] = verify_checksums(ckpt) if ckpt.exists() else False
        checks["has_model_state"] = (ckpt / "model_state.pt").exists()
        checks["has_trainer_state"] = (ckpt / "trainer_state.pt").exists()
        if model is not None and checks["has_model_state"]:
            try:
                state = torch.load(ckpt / "model_state.pt", map_location="cpu", weights_only=True)
                adapted = _adapt_keys_to_model(state, model)
                model_keys = set(model.state_dict().keys())
                checks["model_keys_match"] = set(adapted.keys()) == model_keys
            except Exception as exc:
                checks["model_keys_match"] = False
                checks["model_keys_error"] = repr(exc)
    critical = ["has_model", "has_optimizer", "has_scheduler", "has_depth_rng", "dataloader_state"]
    if checkpoint_dir is not None:
        critical += ["checkpoint_exists", "checksums_ok", "has_model_state", "has_trainer_state"]
        if "model_keys_match" in checks:
            critical.append("model_keys_match")
    checks["ok"] = all(bool(checks.get(k)) for k in critical)
    return checks
