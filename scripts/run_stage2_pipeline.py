"""End-to-end pure-pretraining Stage-2 pipeline on MoLab RTX PRO 6000:
  Phase A: Finalize frozen step-45,777 (3.000B) baseline blocks, probes, 96-bench, and latency.
  Phase B: Build audited, C-decontaminated 510M pure-pretraining mixture (85% fresh FW-Edu, 7% decontam Wiki, 5% FineMath-4+, 3% raw Python).
  Phase C: 7,630-update (+500M tokens) continuous cosine cooldown (6e-5 -> 1e-5, zero warmup, preserved AdamW moments) + 5-checkpoint FP32 SWA.
  Phase D: Full frozen T=1..16 + paired block-bootstrap 95% CIs (10,000 resamples) + Astra+Neon GO/NO-GO gate evaluation for both final & SWA.
"""

from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import re
import shutil
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch._inductor.config as inductor_cfg
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from looped137m.config import ModelConfig, TrainConfig
from looped137m.dataloader import PackedDataLoader, PackedShardDataset
from looped137m.eval import evaluate_latency_and_cache
from looped137m.model import LoopedDecoderLM
from looped137m.trainer import Trainer
from scripts.eval_base_suite import (
    evaluate_8_probes,
    evaluate_96_benchmark,
    paired_block_bootstrap,
)
from scripts.prep_stage2_mix import prepare_stage2_mix
from scripts.stage2_cooldown import (
    ContinuousCosineCooldownScheduler,
    average_checkpoints_fp32,
)

REPO_ID = "Harisundar/looped-137m-pretrain"
TOKENIZER_ID = "HuggingFaceTB/SmolLM2-135M"
TOKENIZER_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def load_model_from_ckpt(ckpt_dir: pathlib.Path, compile_it: bool = False):
    cfg_d = json.loads((ckpt_dir / "config.json").read_text())
    mcfg = ModelConfig(**cfg_d["model_config"])
    m = LoopedDecoderLM(mcfg).to("cuda")
    raw = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    clean = {".".join(p for p in k.split(".") if p != "_orig_mod"): v for k, v in sd.items()}
    m.load_state_dict(clean, strict=True)
    if compile_it:
        m.compile_modules(mode="default")
    m.eval()
    return m, mcfg, cfg_d


def find_wt103_dir(data_root: pathlib.Path) -> pathlib.Path:
    for cand in [data_root / "transfer/wikitext103/test", data_root / "transfer/wikitext103"]:
        if cand.exists() and list(cand.glob("tokens_*.bin")):
            return cand
    raise RuntimeError(f"WikiText-103 tokens_*.bin not found under {data_root}")


@torch.no_grad()
def eval_corpus_depths(
    model: LoopedDecoderLM,
    loader: PackedDataLoader,
    depths: Sequence[int],
    device: str = "cuda",
    label: str = "eval",
    log: Callable[[str], None] = print,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Evaluate exact token-weighted NLL, PPL, top-1, top-5, cal_gap + per-sequence (nll, count) blocks."""
    model.eval()
    summary: Dict[str, Any] = {}
    blocks: Dict[str, Dict[str, Any]] = {}
    dev = torch.device(device)

    for T in depths:
        loader.reset()
        tot_nll = 0.0
        tot_n = 0
        tot_top1 = 0
        tot_top5 = 0
        tot_maxp = 0.0
        seq_nlls = []
        seq_counts = []

        for batch in loader:
            b = batch.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                hidden, _ = model.forward_hidden(
                    b.tokens,
                    num_passes=int(T),
                    cu_seqlens=b.cu_seqlens,
                    max_seqlen=b.max_seqlen,
                    doc_ids=b.doc_ids,
                    position_ids=b.position_ids,
                )
            # Chunk over sequence dimension to avoid huge [B, L, V] float32 allocation
            B, L, D = hidden.shape
            targets = b.targets  # [B, L], -100 ignored
            seq_nll_b = torch.zeros(B, device=dev, dtype=torch.float64)
            seq_cnt_b = torch.zeros(B, device=dev, dtype=torch.int64)
            for s0 in range(0, L, 256):
                s1 = min(L, s0 + 256)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    logits = F.linear(hidden[:, s0:s1, :], model.embed.weight)
                logits_f = logits.float()
                tgt = targets[:, s0:s1]
                valid = tgt != -100
                if not valid.any():
                    continue
                nll_tok = F.cross_entropy(
                    logits_f.reshape(-1, logits_f.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(B, s1 - s0)
                seq_nll_b += nll_tok.double().sum(dim=1)
                seq_cnt_b += valid.long().sum(dim=1)

                v_logits = logits_f[valid]
                v_tgt = tgt[valid]
                top5 = v_logits.topk(5, dim=-1)
                tot_top1 += int((top5.indices[:, 0] == v_tgt).sum().item())
                tot_top5 += int((top5.indices == v_tgt.unsqueeze(-1)).any(dim=-1).sum().item())
                lse = torch.logsumexp(v_logits, dim=-1)
                max_p = torch.exp(top5.values[:, 0] - lse)
                tot_maxp += float(max_p.double().sum().item())

            sn = seq_nll_b.cpu().tolist()
            sc = seq_cnt_b.cpu().tolist()
            seq_nlls.extend(sn)
            seq_counts.extend(sc)
            tot_nll += sum(sn)
            tot_n += sum(sc)

        loss = tot_nll / max(1, tot_n)
        top1 = tot_top1 / max(1, tot_n)
        top5 = tot_top5 / max(1, tot_n)
        mean_maxp = tot_maxp / max(1, tot_n)
        cal_gap = mean_maxp - top1
        ppl = math.exp(loss) if loss < 50 else float("inf")
        k = str(T)
        summary[k] = {
            "T": int(T),
            "loss": round(loss, 6),
            "ppl": round(ppl, 4),
            "valid_targets": int(tot_n),
            "top1_acc": round(top1, 6),
            "top5_acc": round(top5, 6),
            "mean_max_prob": round(mean_maxp, 6),
            "cal_gap": round(cal_gap, 6),
        }
        blocks[k] = {"nll": seq_nlls, "counts": seq_counts}
        log(
            f"  [{label}] T={T:2d} loss={loss:.5f} ppl={ppl:.3f} n={tot_n} "
            f"top1={top1:.4f} top5={top5:.4f} cal_gap={cal_gap:+.4f}"
        )
    return summary, blocks


def run_p0_eval_and_p1_stage2(log: Callable[[str], None] = print) -> Dict[str, Any]:
    inductor_cfg.autotune_local_cache = False
    inductor_cfg.compile_threads = 1

    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    data_root = pathlib.Path("/tmp/looped137m_data")
    run_s1 = pathlib.Path("/tmp/looped137m_runs/looped_137m_3b")
    baseline_ckpt = pathlib.Path("/tmp/looped137m_runs/baseline_3b_45777")
    assert (baseline_ckpt / "model_state.pt").exists(), "Missing immutable baseline_3b_45777!"

    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    eos_id = int(tok.eos_token_id)

    wt_dir = find_wt103_dir(data_root)
    val_ds = PackedShardDataset(data_root / "val", seq_len=1024, eos_token_id=eos_id)
    wt_ds = PackedShardDataset(wt_dir, seq_len=1024, eos_token_id=eos_id)
    val_loader_eval = PackedDataLoader(val_ds, micro_batch_seqs=32, shuffle=False, shuffle_seed=0)
    wt_loader_eval = PackedDataLoader(wt_ds, micro_batch_seqs=32, shuffle=False, shuffle_seed=0)

    block_depths = (1, 2, 3, 4, 6, 8, 12, 16)
    all_depths = tuple(range(1, 17))

    # =========================================================================
    # PHASE A: Complete & persist frozen baseline step-45,777 full evaluation
    # =========================================================================
    log("=== PHASE A: Frozen baseline step-45,777 eval + blocks + latency ===")
    base_eval_path = run_s1 / "baseline_45777_full_eval.json"
    base_blocks_path = run_s1 / "baseline_45777_blocks.json"

    if base_eval_path.exists() and base_blocks_path.exists():
        log("Reusing existing frozen baseline_45777_full_eval.json & blocks")
        baseline_eval = json.loads(base_eval_path.read_text())
        blocks_d = json.loads(base_blocks_path.read_text())
        b_val = baseline_eval["val_full_5m"]
        b_wt = baseline_eval["wt103_full"]
        b_probes = baseline_eval["probes"]
        b_bench96 = baseline_eval["bench96_T3"]
        b_val_blocks = blocks_d["val_full_5m"]
        b_wt_blocks = blocks_d["wt103_full"]
        base_cfg_d = json.loads((baseline_ckpt / "config.json").read_text())
        mcfg = ModelConfig(**base_cfg_d["model_config"])
    else:
        p0_log_path = pathlib.Path("/tmp/looped137m_runs/jobs/priority0_finish_3b.log")
        parsed_val_t1_16: Dict[str, Any] = {}
        if p0_log_path.exists():
            p0_log = p0_log_path.read_text(errors="ignore")
            pat = re.compile(
                r"\[(val_full_5m|wt103_full)\]\s+T=\s*(\d+)\s+loss=([0-9.]+)\s+ppl=([0-9.]+)\s+n=(\d+)\s+top1=([0-9.]+)"
            )
            for match in pat.finditer(p0_log):
                split, t_s, loss_s, ppl_s, n_s, top1_s = match.groups()
                if split == "val_full_5m":
                    parsed_val_t1_16[t_s] = {
                        "T": int(t_s),
                        "loss": float(loss_s),
                        "ppl": float(ppl_s),
                        "valid_targets": int(n_s),
                        "top1_acc": float(top1_s),
                    }
        log(f"Parsed prior T=1..16 val sweep: {len(parsed_val_t1_16)} depths")

        base_model, mcfg, base_cfg_d = load_model_from_ckpt(baseline_ckpt, compile_it=False)
        b_val, b_val_blocks = eval_corpus_depths(
            base_model, val_loader_eval, block_depths, device="cuda", label="base_val", log=log
        )
        b_wt, b_wt_blocks = eval_corpus_depths(
            base_model, wt_loader_eval, all_depths, device="cuda", label="base_wt103", log=log
        )
        val_merged = dict(parsed_val_t1_16)
        val_merged.update(b_val)

        log("Running frozen 8 probes (T=1,2,3,4,8) & 96-item base benchmark (T=3) on baseline step-45,777...")
        b_probes = evaluate_8_probes(base_model, tok, depths=(1, 2, 3, 4, 8), device="cuda")
        b_bench96 = evaluate_96_benchmark(base_model, tok, depth=3, device="cuda")
        log(
            f"Baseline step-45777 96-bench (T=3): agg={b_bench96['aggregate']} | "
            f"ent={b_bench96['entity_binding']['acc']} math={b_bench96['algebra_step']['acc']} "
            f"py={b_bench96['python_prefix']['acc']} | mean_rep4={b_probes['mean_rep4']}"
        )
        b_lat = evaluate_latency_and_cache(
            base_model,
            device=torch.device("cuda"),
            depths=(1, 2, 3, 4, 6, 8, 12, 16),
            prompt_len=128,
            gen_tokens=64,
        )

        baseline_eval = {
            "checkpoint": "looped_137m_3b/final",
            "step": 45777,
            "tokens_seen": 3000041472,
            "val_full_5m": val_merged,
            "wt103_full": b_wt,
            "probes": b_probes,
            "bench96_T3": b_bench96,
            "latency_and_cache": b_lat,
        }
        base_eval_path.write_text(json.dumps(baseline_eval, indent=2), encoding="utf-8")
        base_blocks_path.write_text(
            json.dumps({"val_full_5m": b_val_blocks, "wt103_full": b_wt_blocks}), encoding="utf-8"
        )
        for src_p, dst_name in [
            (base_eval_path, "logs/baseline_45777_full_eval.json"),
            (run_s1 / "metrics.jsonl", "logs/looped_137m_3b_metrics.jsonl"),
            (run_s1 / "live_status.json", "logs/looped_137m_3b_live_status.json"),
        ]:
            if src_p.exists():
                api.upload_file(
                    path_or_fileobj=str(src_p),
                    path_in_repo=dst_name,
                    repo_id=REPO_ID,
                    repo_type="model",
                    commit_message=f"Upload frozen step-45,777 Stage-1 artifact {dst_name}",
                )
        log("PHASE A COMPLETE: baseline_45777_full_eval.json + Stage-1 final metrics uploaded to HF!")
        del base_model
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Build audited 510M pure-pretraining Stage-2 corpus
    # =========================================================================
    log("=== PHASE B: Preparing audited 510M pure-pretraining Stage-2 mix ===")
    s2_data_dir = pathlib.Path("/tmp/looped137m_stage2_data")
    if (s2_data_dir / "manifest.json").exists() and len(list((s2_data_dir / "train").glob("tokens_*.bin"))) >= 5:
        s2_manifest = json.loads((s2_data_dir / "manifest.json").read_text())
        log(f"Reusing existing Stage-2 510M data: {s2_manifest['total_tokens']:,} tokens")
    else:
        s2_manifest = prepare_stage2_mix(
            out_dir=s2_data_dir,
            eval_root=data_root,
            total_tokens=510_000_000,
            log=log,
        )
    api.upload_file(
        path_or_fileobj=str(s2_data_dir / "manifest.json"),
        path_in_repo="logs/stage2_data_manifest.json",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Upload audited Stage-2 510M pure-pretraining corpus manifest",
    )
    log("PHASE B COMPLETE: stage2_data_manifest.json uploaded to HF!")

    # =========================================================================
    # PHASE C: Stage-2 500M Pure-Pretraining Cooldown (6e-5 -> 1e-5) + 5-Ckpt SWA
    # =========================================================================
    log("=== PHASE C: Stage-2 500M Pure-Pretraining Cooldown (step 45,777 -> 53,407) ===")
    cooldown_steps = 7630
    start_step = 45777
    target_step = start_step + cooldown_steps  # 53,407 (+500,039,680 tokens -> 3.500B total)

    tcfg_d = dict(base_cfg_d["train_config"])
    tcfg_d.update(
        {
            "run_name": "looped_137m_3b_stage2_500m",
            "total_updates": target_step,
            "micro_batch_seqs": 64,
            "grad_accum_steps": 1,
            "min_depth": 1,
            "max_depth": 4,
            "eval_interval": 500,
            "eval_batches": 32,
            "eval_depths": (1, 2, 3, 4),
            "checkpoint_interval": 1000,
            "keep_last_checkpoints": 3,
            "upload_to_hf": True,
            "hf_repo_id": REPO_ID,
            "hf_rolling_only": True,
            "hf_squash_every": 3,
            "wandb_enabled": True,
            "wandb_project": "looped-137m-pretrain",
            "wandb_run_name": "looped_137m_3b_stage2_500m",
            "max_session_seconds": 36000,
        }
    )
    tcfg = TrainConfig(**tcfg_d)

    s2_train_ds = PackedShardDataset(s2_data_dir / "train", seq_len=1024, eos_token_id=eos_id)
    s2_train_loader = PackedDataLoader(s2_train_ds, micro_batch_seqs=64, shuffle=True, shuffle_seed=20261231)
    s2_val_loader = PackedDataLoader(val_ds, micro_batch_seqs=64, shuffle=False, shuffle_seed=0)

    model = LoopedDecoderLM(mcfg).to("cuda")
    model.compile_modules(mode="default")
    run_s2 = pathlib.Path("/tmp/looped137m_runs/looped_137m_3b_stage2_500m")
    trainer = Trainer(
        model=model,
        model_cfg=mcfg,
        train_cfg=tcfg,
        train_loader=s2_train_loader,
        val_loader=s2_val_loader,
        run_dir=run_s2,
        device=torch.device("cuda"),
    )
    trainer.resume_from_checkpoint(baseline_ckpt)
    assert trainer.step == start_step, f"Expected step {start_step}, got {trainer.step}"

    # CRITICAL: Reset dataloader to fresh Stage-2 510M corpus (never inherit Stage-1 shard cursor)
    trainer.train_loader = PackedDataLoader(s2_train_ds, micro_batch_seqs=64, shuffle=True, shuffle_seed=20261231)
    trainer._train_iter = None
    # CRITICAL: Install ContinuousCosineCooldownScheduler (6e-5 -> 1e-5, zero warmup, ignoring legacy WSD)
    trainer.scheduler = ContinuousCosineCooldownScheduler(
        trainer.optimizer,
        lr_start=6e-5,
        lr_end=1e-5,
        total_cooldown_steps=cooldown_steps,
        start_global_step=start_step,
    )
    assert abs(trainer.scheduler.get_lr() - 6e-5) < 1e-12, f"Bad start LR: {trainer.scheduler.get_lr()}"
    trainer.best_val_loss = float("inf")
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Stage-2 initialized at step={trainer.step}, lr={trainer.scheduler.get_lr():.2e}, target={target_step}")

    # Train 45,777 -> 52,407, then 4 x 250 updates saving 5 immutable SWA checkpoints
    swa_dir = pathlib.Path("/tmp/looped137m_runs/stage2_swa_ckpts")
    swa_dir.mkdir(parents=True, exist_ok=True)
    swa_paths = []
    milestones = [52407, 52657, 52907, 53157, 53407]

    for idx, m_step in enumerate(milestones, start=1):
        delta = m_step - trainer.step
        log(f"Training Stage-2 segment {idx}/5: step {trainer.step} -> {m_step} ({delta} updates, lr={trainer.scheduler.get_lr():.3e})")
        trainer.train(max_steps=delta)
        assert trainer.step == m_step, f"Expected milestone {m_step}, got {trainer.step} (stop={trainer.stop_reason})"
        tag = f"swa-{idx}" if m_step < target_step else "final"
        saved_p = trainer._save_checkpoint(tag, required=True)
        dst_p = swa_dir / f"step-{m_step}"
        if dst_p.exists():
            shutil.rmtree(dst_p)
        shutil.copytree(saved_p, dst_p)
        swa_paths.append(dst_p)
        log(f"Saved SWA source {idx}/5 at step={m_step}, lr={trainer.scheduler.get_lr():.3e} -> {dst_p}")

    assert abs(trainer.scheduler.get_lr() - 1e-5) < 1e-7, f"Unexpected final LR: {trainer.scheduler.get_lr()}"
    trainer.ckpt_manager.wait_for_uploads()
    log(f"Stage-2 500M cooldown COMPLETE: step={trainer.step}, tokens={trainer.tokens_seen:,}, final_lr={trainer.scheduler.get_lr():.3e}")

    # Build 5-checkpoint FP32 SWA
    swa_out = run_s2 / "checkpoints/swa"
    average_checkpoints_fp32(swa_paths, swa_out)
    log(f"Built 5-checkpoint FP32 SWA at {swa_out} from steps {[p.name for p in swa_paths]}")

    for c_name, c_dir in [("final", swa_paths[-1]), ("swa", swa_out)]:
        api.upload_folder(
            folder_path=str(c_dir),
            path_in_repo=f"checkpoints/looped_137m_3b_stage2_500m/{c_name}",
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=f"Upload Stage-2 500M pure-pretraining checkpoint ({c_name})",
        )
        log(f"Uploaded HF checkpoint: checkpoints/looped_137m_3b_stage2_500m/{c_name}")

    for src_p, dst_name in [
        (run_s2 / "metrics.jsonl", "logs/looped_137m_3b_stage2_500m_metrics.jsonl"),
        (run_s2 / "live_status.json", "logs/looped_137m_3b_stage2_500m_live_status.json"),
    ]:
        if src_p.exists():
            api.upload_file(
                path_or_fileobj=str(src_p),
                path_in_repo=dst_name,
                repo_id=REPO_ID,
                repo_type="model",
                commit_message=f"Upload Stage-2 training logs {dst_name}",
            )

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE D: Full Frozen Eval + Paired Block-Bootstrap 95% CIs + GO/NO-GO Gates
    # =========================================================================
    log("=== PHASE D: Full Frozen Evaluation & Strict Astra+Neon GO/NO-GO Gate Check ===")
    candidates = {
        "stage2_500m_final": swa_paths[-1],
        "stage2_500m_swa": swa_out,
    }
    eval_results: Dict[str, Any] = {"baseline_45777": baseline_eval, "candidates": {}}
    fam_keys = ("entity_binding", "algebra_step", "python_prefix")

    for cname, cpath in candidates.items():
        log(f"--- Evaluating {cname} ({cpath}) ---")
        c_model, _, _ = load_model_from_ckpt(cpath, compile_it=False)
        c_val, c_val_blocks = eval_corpus_depths(
            c_model, val_loader_eval, block_depths, device="cuda", label=f"{cname}_val", log=log
        )
        c_wt, c_wt_blocks = eval_corpus_depths(
            c_model, wt_loader_eval, all_depths, device="cuda", label=f"{cname}_wt103", log=log
        )
        c_probes = evaluate_8_probes(c_model, tok, depths=(1, 2, 3, 4, 8), device="cuda")
        c_bench96 = evaluate_96_benchmark(c_model, tok, depth=3, device="cuda")
        log(
            f"{cname} 96-bench (T=3): agg={c_bench96['aggregate']} | "
            f"ent={c_bench96['entity_binding']['acc']} math={c_bench96['algebra_step']['acc']} "
            f"py={c_bench96['python_prefix']['acc']} | mean_rep4={c_probes['mean_rep4']}"
        )

        ci_val: Dict[str, Any] = {}
        ci_wt: Dict[str, Any] = {}
        for d in block_depths:
            k = str(d)
            ci_val[k] = paired_block_bootstrap(
                np.asarray(c_val_blocks[k]["nll"], dtype=np.float64),
                np.asarray(b_val_blocks[k]["nll"], dtype=np.float64),
                np.asarray(b_val_blocks[k]["counts"], dtype=np.float64),
                n_resamples=10000,
                seed=42 + d,
            )
            ci_wt[k] = paired_block_bootstrap(
                np.asarray(c_wt_blocks[k]["nll"], dtype=np.float64),
                np.asarray(b_wt_blocks[k]["nll"], dtype=np.float64),
                np.asarray(b_wt_blocks[k]["counts"], dtype=np.float64),
                n_resamples=10000,
                seed=142 + d,
            )

        d_val_t3 = ci_val["3"]["delta_nll"]
        d_wt_t3 = ci_wt["3"]["delta_nll"]
        mean_val_14 = sum(ci_val[str(d)]["delta_nll"] for d in (1, 2, 3, 4)) / 4.0
        mean_wt_14 = sum(ci_wt[str(d)]["delta_nll"] for d in (1, 2, 3, 4)) / 4.0
        b_rep4_t3 = float(b_probes["mean_rep4"]["3"])
        c_rep4_t3 = float(c_probes["mean_rep4"]["3"])
        rep4_rel_drop = (b_rep4_t3 - c_rep4_t3) / max(1e-9, b_rep4_t3)

        gates = {
            "val_T3_le_-0.010_and_CI_neg": bool(d_val_t3 <= -0.0100 and ci_val["3"]["ci95_hi"] < 0.0),
            "wt103_T3_le_-0.010_and_CI_neg": bool(d_wt_t3 <= -0.0100 and ci_wt["3"]["ci95_hi"] < 0.0),
            "all_T1_4_neg_both_corpora": bool(
                all(ci_val[str(d)]["delta_nll"] < 0 and ci_wt[str(d)]["delta_nll"] < 0 for d in (1, 2, 3, 4))
            ),
            "mean_T1_4_le_-0.008_both": bool(mean_val_14 <= -0.0080 and mean_wt_14 <= -0.0080),
            "top1_top5_non_decreasing_val_T3": bool(
                c_val["3"]["top1_acc"] >= b_val["3"]["top1_acc"]
                and c_val["3"]["top5_acc"] >= b_val["3"]["top5_acc"]
            ),
            "cal_gap_increase_le_0.002": bool(
                (abs(c_val["3"]["cal_gap"]) - abs(b_val["3"]["cal_gap"])) <= 0.0020
            ),
            "rep4_T3_rel_drop_ge_20pct": bool(rep4_rel_drop >= 0.20),
            "bench96_improved_no_family_regress": bool(
                c_bench96["aggregate"]["acc"] > b_bench96["aggregate"]["acc"]
                and all(c_bench96[f]["acc"] >= b_bench96[f]["acc"] for f in fam_keys)
            ),
            "summary_numbers": {
                "delta_val_T3": d_val_t3,
                "ci95_val_T3": [ci_val["3"]["ci95_lo"], ci_val["3"]["ci95_hi"]],
                "delta_wt103_T3": d_wt_t3,
                "ci95_wt103_T3": [ci_wt["3"]["ci95_lo"], ci_wt["3"]["ci95_hi"]],
                "mean_delta_val_T1_4": mean_val_14,
                "mean_delta_wt103_T1_4": mean_wt_14,
                "b_rep4_T3": b_rep4_t3,
                "c_rep4_T3": c_rep4_t3,
                "rep4_rel_drop": round(rep4_rel_drop, 4),
                "b_bench96_acc": b_bench96["aggregate"]["acc"],
                "c_bench96_acc": c_bench96["aggregate"]["acc"],
            },
        }
        log(f"GO/NO-GO GATES [{cname}]: {json.dumps(gates, indent=2)}")

        eval_results["candidates"][cname] = {
            "val_full_5m": c_val,
            "wt103_full": c_wt,
            "probes": c_probes,
            "bench96_T3": c_bench96,
            "paired_bootstrap_val": ci_val,
            "paired_bootstrap_wt103": ci_wt,
            "go_no_go_gates": gates,
        }
        del c_model
        gc.collect()
        torch.cuda.empty_cache()

    comp_path = run_s2 / "stage2_500m_eval_comparison.json"
    comp_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(comp_path),
        path_in_repo="logs/stage2_500m_eval_comparison.json",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Upload full Stage-2 500M (final + SWA) vs step-45,777 baseline eval + paired CIs",
    )
    log("ALL PHASES A-D COMPLETE! stage2_500m_eval_comparison.json uploaded to HF!")
    return {
        "baseline_val_T3": b_val["3"]["loss"],
        "final_val_T3": eval_results["candidates"]["stage2_500m_final"]["val_full_5m"]["3"]["loss"],
        "swa_val_T3": eval_results["candidates"]["stage2_500m_swa"]["val_full_5m"]["3"]["loss"],
        "baseline_wt_T3": b_wt["3"]["loss"],
        "final_wt_T3": eval_results["candidates"]["stage2_500m_final"]["wt103_full"]["3"]["loss"],
        "swa_wt_T3": eval_results["candidates"]["stage2_500m_swa"]["wt103_full"]["3"]["loss"],
    }
