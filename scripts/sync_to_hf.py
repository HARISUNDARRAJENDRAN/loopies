"""Sync looped137m source package to private Hugging Face repo for MoLab loading."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HF_REPO_ID = "Harisundar/looped-137m-pretrain"
ROOT = Path(__file__).resolve().parent.parent


def get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    raise RuntimeError("HF_TOKEN not found in env or ~/.cache/huggingface/token")


def sync_code() -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub not installed in current python; run via `uv run --with huggingface_hub`")
        sys.exit(1)

    api = HfApi(token=get_hf_token())
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=True, exist_ok=True)

    # Upload looped137m package and notebooks
    allow = [
        "pyproject.toml",
        "looped137m/*.py",
        "looped137m/**/*.py",
        "notebooks/*.py",
        "scripts/*.py",
    ]
    ignore = ["**/__pycache__/**", "**/*.pyc", ".git/**", "*.docx"]
    info = api.upload_folder(
        folder_path=str(ROOT),
        path_in_repo="code",
        repo_id=HF_REPO_ID,
        repo_type="model",
        allow_patterns=allow,
        ignore_patterns=ignore,
        commit_message="Sync looped137m package and MoLab notebook",
    )
    print("Synced code to HF:", info)


if __name__ == "__main__":
    sync_code()
