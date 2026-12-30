"""One-shot recovery script to run inside a fresh MoLab RTX PRO 6000 sandbox.

Restores code from HF, exact audited 3.02B corpus + verified latest checkpoint
from private W&B Artifacts, starts the background W&B checkpoint watcher, and
resumes compiled LoopedDecoderLM (mb=64) seamlessly to step 45,777 (3.00B tokens).
"""

from __future__ import annotations

import gc
import json
import os
import pathlib
import subprocess
import sys
import time


def main() -> None:
    # Ensure /tmp/uv-venv does not shadow PyTorch 2.11 Inductor
    sys.path = [p for p in sys.path if "/tmp/uv-venv" not in p]

    # 1. Restore code from private HF repo (tiny ~35 MB repo, read-only)
    from huggingface_hub import snapshot_download

    code_root = pathlib.Path("/tmp/looped137m_hf")
    snapshot_download(
        repo_id="Harisundar/looped-137m-pretrain",
        repo_type="model",
        allow_patterns=["code/*"],
        local_dir=str(code_root),
        token=os.environ.get("HF_TOKEN"),
    )
    code_dir = code_root / "code"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    # 2. Restore exact audited 3.02B corpus (6.09 GB) + latest verified checkpoint (1.64 GB) from W&B
    import wandb

    entity = os.environ.get(
        "WANDB_ENTITY", "hsundar080506-sri-ramachandra-institute-of-higher-educa"
    )
    project = os.environ.get("WANDB_PROJECT", "looped-137m-pretrain")
    api = wandb.Api()

    data_dir = pathlib.Path("/tmp/looped137m_data")
    if not (data_dir / "manifest.json").exists():
        print("[recover] Downloading audited 3.02B corpus from W&B Artifacts...", flush=True)
        corpus_art = api.artifact(f"{entity}/{project}/looped_137m_3b-corpus:latest")
        corpus_art.download(root=str(data_dir))
        print("[recover] Corpus restored to", data_dir, flush=True)

    run_dir = pathlib.Path("/tmp/looped137m_runs/looped_137m_3b")
    ckpt_art = api.artifact(f"{entity}/{project}/looped_137m_3b-ckpt:latest")
    step = int((ckpt_art.metadata or {}).get("step", 28000))
    ckpt_dir = run_dir / "checkpoints" / f"step-{step}"
    if not (ckpt_dir / "checksums.json").exists():
        print(f"[recover] Downloading latest checkpoint step-{step} from W&B...", flush=True)
        ckpt_art.download(root=str(ckpt_dir))
        print("[recover] Checkpoint restored to", ckpt_dir, flush=True)

    # 3. Start background W&B checkpoint watcher subprocess
    watcher_code = r"""
import json, os, pathlib, re, time, traceback, wandb
RUN_DIR = pathlib.Path("/tmp/looped137m_runs/looped_137m_3b")
CKPT_ROOT = RUN_DIR / "checkpoints"
STATUS_PATH = RUN_DIR / "wandb_ckpt_sync_status.json"
PROJECT = os.environ.get("WANDB_PROJECT", "looped-137m-pretrain")

def write_status(d):
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(STATUS_PATH)

def parse_step(d):
    cfg = d / "config.json"
    if cfg.exists():
        try:
            return int(json.loads(cfg.read_text()).get("step", -1))
        except Exception:
            pass
    m = re.match(r"step-(\d+)$", d.name)
    return int(m.group(1)) if m else -1

def is_complete(d):
    return (d / "checksums.json").exists() and (d / "model_state.pt").exists() and (d / "trainer_state.pt").exists()

def upload_artifact(ckpt_dir, art_name, aliases, step):
    run = wandb.init(project=PROJECT, name=f"ckpt_sync_{art_name}", job_type="checkpoint-backup", reinit="finish_previous", settings=wandb.Settings(console="off"))
    art = wandb.Artifact(art_name, type="checkpoint", metadata={"step": step, "source": ckpt_dir.name})
    art.add_dir(str(ckpt_dir))
    logged = run.log_artifact(art, aliases=aliases)
    logged.wait()
    qname, size = logged.qualified_name, logged.size
    run.finish()
    try:
        api = wandb.Api()
        entity = qname.split("/")[0]
        vers = list(api.artifacts(type_name="checkpoint", name=f"{entity}/{PROJECT}/{art_name}"))
        vers.sort(key=lambda a: int(a.version.lstrip("v")) if a.version.startswith("v") and a.version[1:].isdigit() else 0)
        for old in vers[:-3]:
            if not set(old.aliases).intersection({"latest", "best", "final"}):
                old.delete(delete_aliases=True)
    except Exception:
        pass
    return qname, size

state = {"state": "watching", "last_uploaded_step": __START_STEP__, "last_best_step": __START_STEP__, "last_final_step": -1, "failed_uploads": 0, "last_error": None, "updated_at": time.time()}
write_status(state)
while True:
    try:
        if CKPT_ROOT.exists():
            sdirs = sorted([(parse_step(d), d) for d in CKPT_ROOT.iterdir() if d.is_dir() and d.name.startswith("step-") and is_complete(d)], key=lambda x: x[0])
            if sdirs and sdirs[-1][0] > int(state["last_uploaded_step"]):
                s, d = sdirs[-1]
                state["state"] = "uploading"; write_status(state)
                q, sz = upload_artifact(d, "looped_137m_3b-ckpt", ["latest", f"step-{s}"], s)
                state.update({"state": "verified", "last_uploaded_step": s, "last_artifact": q, "last_size_bytes": sz, "last_error": None, "updated_at": time.time()})
                write_status(state)
            bdir = CKPT_ROOT / "best"
            if bdir.is_dir() and is_complete(bdir) and parse_step(bdir) > int(state["last_best_step"]):
                bs = parse_step(bdir)
                q, sz = upload_artifact(bdir, "looped_137m_3b-best", ["best", f"step-{bs}"], bs)
                state.update({"state": "verified", "last_best_step": bs, "last_best_artifact": q, "last_error": None, "updated_at": time.time()})
                write_status(state)
            fdir = CKPT_ROOT / "final"
            if fdir.is_dir() and is_complete(fdir) and parse_step(fdir) > int(state["last_final_step"]):
                fs = parse_step(fdir)
                q, sz = upload_artifact(fdir, "looped_137m_3b-final", ["final", f"step-{fs}"], fs)
                state.update({"state": "verified", "last_final_step": fs, "last_final_artifact": q, "last_error": None, "updated_at": time.time()})
                write_status(state)
    except Exception as e:
        state["failed_uploads"] += 1
        state["last_error"] = f"{type(e).__name__}: {e}"
        state["updated_at"] = time.time()
        write_status(state)
    time.sleep(45)
""".replace("__START_STEP__", str(step))
    watcher_p = pathlib.Path("/tmp/wandb_ckpt_watcher.py")
    watcher_p.write_text(watcher_code)
    env = os.environ.copy()
    env.pop("WANDB_SERVICE", None)
    subprocess.Popen(
        [sys.executable, str(watcher_p)],
        stdout=open("/tmp/wandb_ckpt_watcher.log", "w"),
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    # 4. Resume compiled LoopedDecoderLM (mb=64) seamlessly to step 45,777
    import torch
    import torch._inductor.config as inductor_cfg

    inductor_cfg.autotune_local_cache = False
    inductor_cfg.compile_threads = 1
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    from looped137m.config import ModelConfig, TrainConfig
    from looped137m.dataloader import PackedDataLoader, PackedShardDataset
    from looped137m.model import LoopedDecoderLM
    from looped137m.runner import start_background_job
    from looped137m.trainer import Trainer

    cfg_blob = json.loads((ckpt_dir / "config.json").read_text())

    def run_resume(log):
        m_dict = dict(cfg_blob["model_config"])
        t_dict = dict(cfg_blob["train_config"])
        t_dict["micro_batch_seqs"] = 64
        t_dict["max_session_seconds"] = 36000
        t_dict["upload_to_hf"] = False
        if isinstance(t_dict.get("eval_depths"), list):
            t_dict["eval_depths"] = tuple(t_dict["eval_depths"])
        mcfg = ModelConfig(**m_dict)
        tcfg = TrainConfig(**t_dict)

        tok_meta = json.loads((data_dir / "tokenizer_manifest.json").read_text())
        eos_id = tok_meta.get("eos_token_id")
        train_ds = PackedShardDataset(data_dir / "train", seq_len=mcfg.max_seq_len, eos_token_id=eos_id)
        val_ds = PackedShardDataset(data_dir / "val", seq_len=mcfg.max_seq_len, eos_token_id=eos_id)
        train_loader = PackedDataLoader(train_ds, batch_seqs=tcfg.micro_batch_seqs, shuffle=True, shuffle_seed=tcfg.seed, prefetch=False)
        val_loader = PackedDataLoader(val_ds, batch_seqs=tcfg.micro_batch_seqs, shuffle=False, shuffle_seed=0, prefetch=False)

        model = LoopedDecoderLM(mcfg).to("cuda")
        model.compile_modules(mode="default")
        trainer = Trainer(
            model=model,
            model_cfg=mcfg,
            train_cfg=tcfg,
            train_loader=train_loader,
            val_loader=val_loader,
        )
        trainer.resume_from_checkpoint(ckpt_dir)
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Resumed cleanly from W&B step-{step}: step={trainer.step} tokens={trainer.tokens_seen}")
        return trainer.train()

    res = start_background_job("main_3b", run_resume)
    print("[recover] LAUNCHED:", res, flush=True)


if __name__ == "__main__":
    main()
