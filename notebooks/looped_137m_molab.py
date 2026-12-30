import marimo

__generated_with = "0.14.0"
app = marimo.App(width="full")


@app.cell
def _imports():
    import marimo as mo
    import json
    import math
    import os
    import subprocess
    import sys
    import threading
    import time
    import traceback
    from pathlib import Path

    # Bootstrap looped137m package from private HF repo if not already on disk
    _CODE_ROOT = Path(os.environ.get("LOOPED_CODE_DIR", "/tmp/looped137m_code"))
    if not (_CODE_ROOT / "looped137m" / "model.py").exists():
        try:
            from huggingface_hub import snapshot_download

            _repo = os.environ.get("LOOPED_HF_REPO", "Harisundar/looped-137m-pretrain")
            _dl = snapshot_download(
                repo_id=_repo,
                repo_type="model",
                allow_patterns=["code/**"],
                local_dir=str(_CODE_ROOT.parent / "_hf_code_dl"),
            )
            _src = Path(_dl) / "code"
            if (_src / "looped137m").exists():
                _CODE_ROOT = _src
        except Exception as _exc:
            print(f"[bootstrap] HF code sync skipped/failed: {_exc!r}")
    if str(_CODE_ROOT) not in sys.path and (_CODE_ROOT / "looped137m").exists():
        sys.path.insert(0, str(_CODE_ROOT))

    try:
        import plotly.graph_objects as go
    except Exception:
        go = None
    try:
        import torch
    except Exception:
        torch = None

    BASE_RUNS_DIR = Path(os.environ.get("LOOPED_RUNS_DIR", "/tmp/looped137m_runs"))
    BASE_DATA_DIR = Path(os.environ.get("LOOPED_DATA_DIR", "/tmp/looped137m_data"))
    BASE_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    STATE = {
        "run_dir": None,
        "active_run_dir": None,
        "trainer": None,
        "thread": None,
        "train_error": None,
        "starter": None,
        "stage_thread": None,
        "stage_name": "idle",
        "stage_status": "ready",
        "stage_log_path": str(BASE_RUNS_DIR / "pipeline_stage.log"),
    }

    def load_json(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def load_jsonl(path, tail=3000):
        rows = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except Exception:
                            continue
        except Exception:
            return []
        return rows[-tail:]

    def tail_lines(path, n=80):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read().splitlines()[-n:]
        except Exception:
            return []

    def list_run_names(base):
        try:
            return sorted(p.name for p in Path(base).iterdir() if p.is_dir())
        except Exception:
            return []

    def fmt_num(x, digits=2):
        if x is None:
            return "-"
        try:
            x = float(x)
        except Exception:
            return str(x)
        if math.isnan(x) or math.isinf(x):
            return "-"
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        return f"{x:.{digits}f}"

    def make_line_fig(traces, title, x_title="step", y_title=""):
        if go is None:
            return None
        fig = go.Figure()
        for name, xs, ys in traces:
            fig.add_trace(go.Scatter(x=list(xs), y=list(ys), mode="lines", name=str(name)))
        fig.update_layout(
            title=title, xaxis_title=x_title, yaxis_title=y_title,
            height=320, margin=dict(l=40, r=20, t=40, b=40), legend=dict(orientation="h"),
        )
        return fig

    return (
        mo, json, math, os, subprocess, sys, threading, time, traceback, Path,
        go, torch, BASE_RUNS_DIR, BASE_DATA_DIR, STATE,
        load_json, load_jsonl, tail_lines, list_run_names, fmt_num, make_line_fig,
    )


@app.cell
def _pipeline_actions(STATE, BASE_RUNS_DIR, BASE_DATA_DIR, Path, json, os, sys, threading, time, traceback):
    def _stage_log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            with open(STATE["stage_log_path"], "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def launch_stage(name, fn):
        t = STATE.get("stage_thread")
        if t is not None and t.is_alive():
            _stage_log(f"Stage '{STATE['stage_name']}' is already running; ignoring '{name}'.")
            return
        STATE["stage_name"] = name
        STATE["stage_status"] = "running"

        def _worker():
            _stage_log(f"=== START STAGE: {name} ===")
            try:
                res = fn(_stage_log)
                STATE["stage_status"] = "completed"
                _stage_log(f"=== DONE STAGE: {name} -> {str(res)[:400]} ===")
            except Exception as exc:
                STATE["stage_status"] = f"failed: {exc!r}"
                _stage_log(f"=== FAILED STAGE: {name}: {exc!r} ===\n{traceback.format_exc()}")

        th = threading.Thread(target=_worker, name=f"stage-{name}", daemon=True)
        STATE["stage_thread"] = th
        th.start()

    def stage_probe_and_tests(log):
        from looped137m.runner import probe_environment, upload_artifacts_to_hf
        from looped137m.config import save_json
        from looped137m.tests import test_integrity

        env = probe_environment()
        save_json(BASE_RUNS_DIR / "env_probe.json", env)
        log(f"Environment: {json.dumps({k: v for k, v in env.items() if k not in ('disk', 'ram')})}")
        passed, failed = 0, []
        for fn in test_integrity.ALL_TESTS:
            try:
                fn()
                passed += 1
                log(f"PASS {fn.__name__}")
            except Exception as exc:
                failed.append((fn.__name__, repr(exc)))
                log(f"FAIL {fn.__name__}: {exc!r}")
        report = {"env": env, "passed": passed, "total": len(test_integrity.ALL_TESTS), "failed": failed}
        save_json(BASE_RUNS_DIR / "integrity_report.json", report)
        try:
            upload_artifacts_to_hf(BASE_RUNS_DIR / "integrity_report.json", "logs/integrity_report.json")
        except Exception as exc:
            log(f"HF upload skipped: {exc!r}")
        return f"{passed}/{len(test_integrity.ALL_TESTS)} passed"

    def stage_data_prep(max_tokens):
        def _fn(log):
            from looped137m.config import DataConfig
            from looped137m.data_prep import prepare_corpus
            from looped137m.runner import upload_artifacts_to_hf

            cfg = DataConfig(data_dir=str(BASE_DATA_DIR))
            t0 = time.perf_counter()
            manifest = prepare_corpus(cfg, max_tokens=max_tokens, output_dir=str(BASE_DATA_DIR))
            elapsed = time.perf_counter() - t0
            log(f"Corpus prepared in {elapsed:.1f}s: splits={manifest.get('splits')}, contamination={manifest.get('contamination')}")
            try:
                upload_artifacts_to_hf(BASE_DATA_DIR / "manifest.json", "data_audit/manifest.json")
                upload_artifacts_to_hf(BASE_DATA_DIR / "tokenizer_manifest.json", "data_audit/tokenizer_manifest.json")
                upload_artifacts_to_hf(BASE_DATA_DIR / "audit_samples.json", "data_audit/audit_samples.json")
                upload_artifacts_to_hf(BASE_DATA_DIR / "val", "data_audit/val")
                upload_artifacts_to_hf(BASE_DATA_DIR / "test", "data_audit/test")
            except Exception as exc:
                log(f"HF audit upload warning: {exc!r}")
            return manifest.get("splits")
        return _fn

    def stage_benchmarks(log):
        from looped137m.runner import run_stage_benchmarks, upload_artifacts_to_hf

        out_path = str(BASE_RUNS_DIR / "benchmark_results.json")
        ranked = run_stage_benchmarks(str(BASE_DATA_DIR), output_path=out_path)
        if ranked:
            top = ranked[0]
            log(f"Top config: {top['config']} -> {top['median_input_tok_per_sec']:.0f} tok/s, MFU={top['mfu_pct']:.1f}%, VRAM={top['peak_vram_gb_t4']:.2f} GB, 3B ETA={top['eta_3b_hours']:.2f}h")
        try:
            upload_artifacts_to_hf(out_path, "logs/benchmark_results.json")
        except Exception as exc:
            log(f"HF benchmark upload warning: {exc!r}")
        return ranked[0] if ranked else {}

    return (launch_stage, stage_probe_and_tests, stage_data_prep, stage_benchmarks)


@app.cell
def _controls(mo, STATE, Path, BASE_RUNS_DIR, list_run_names, launch_stage, stage_probe_and_tests, stage_data_prep, stage_benchmarks):
    refresh = mo.ui.refresh(options=["2s", "5s", "10s", "30s"], default_interval="5s")
    _run_names = list_run_names(BASE_RUNS_DIR)
    run_dropdown = mo.ui.dropdown(
        options=_run_names or ["(no runs yet)"],
        value=_run_names[0] if _run_names else "(no runs yet)",
        label="Run",
    )

    def _active_run_dir():
        trainer = STATE.get("trainer")
        if trainer is not None:
            return str(trainer.run_dir)
        return STATE.get("active_run_dir") or STATE.get("run_dir")

    def _flag(name):
        if name == "STOP" and STATE.get("trainer") is not None:
            STATE["trainer"].request_stop()
        run_dir = _active_run_dir()
        if run_dir:
            Path(run_dir, name).touch(exist_ok=True)

    def _toggle_pause(_value=None):
        run_dir = _active_run_dir()
        if not run_dir:
            return
        pause = Path(run_dir, "PAUSE")
        if pause.exists():
            pause.unlink()
        else:
            pause.touch(exist_ok=True)

    def _start(_value=None):
        starter = STATE.get("starter")
        if starter is not None:
            starter()

    btn_probe = mo.ui.button(label="0. Probe & Integrity Tests", on_change=lambda _v: launch_stage("probe_and_tests", stage_probe_and_tests))
    btn_data_pilot = mo.ui.button(label="1a. Prep 300M Pilot Data", on_change=lambda _v: launch_stage("data_300m", stage_data_prep(300_000_000)))
    btn_data_full = mo.ui.button(label="1b. Prep 3.1B Full Data", on_change=lambda _v: launch_stage("data_3b", stage_data_prep(3_100_000_000)))
    btn_bench = mo.ui.button(label="2. Run GPU Benchmarks", on_change=lambda _v: launch_stage("benchmarks", stage_benchmarks))

    start_button = mo.ui.button(label="Start / Resume 3B Training", on_change=_start)
    stop_button = mo.ui.button(label="Stop (graceful)", on_change=lambda _v: _flag("STOP"))
    ckpt_button = mo.ui.button(label="Checkpoint Now", on_change=lambda _v: _flag("CHECKPOINT_NOW"))
    pause_button = mo.ui.button(label="Pause / Resume", on_change=_toggle_pause)
    controls_ui = mo.vstack(
        [
            mo.md("## Looped-137M — Live Training Dashboard (MoLab-native Marimo)"),
            mo.hstack([run_dropdown, refresh]),
            mo.hstack([btn_probe, btn_data_pilot, btn_data_full, btn_bench]),
            mo.hstack([start_button, pause_button, ckpt_button, stop_button]),
        ]
    )
    return (refresh, run_dropdown, controls_ui, start_button, stop_button, ckpt_button, pause_button)


@app.cell
def _training_setup(STATE, threading, time, os):
    def build_trainer():
        from looped137m.config import DataConfig, ModelConfig, TrainConfig
        from looped137m.dataloader import PackedDataLoader, PackedShardDataset
        from looped137m.model import LoopedDecoderLM
        from looped137m.trainer import Trainer

        model_cfg = ModelConfig()
        train_cfg = TrainConfig()
        data_cfg = DataConfig()
        data_dir = os.environ.get("LOOPED_DATA_DIR", data_cfg.data_dir)
        model = LoopedDecoderLM(model_cfg)
        if hasattr(model, "compile_modules") and train_cfg.compile_model:
            try:
                model.compile_modules(mode="default")
            except Exception:
                pass
        train_ds = PackedShardDataset(data_dir, split="train", seq_len=data_cfg.seq_len)
        val_ds = PackedShardDataset(data_dir, split="val", seq_len=data_cfg.seq_len)
        train_loader = PackedDataLoader(
            train_ds, batch_seqs=train_cfg.micro_batch_seqs, shuffle=True, shuffle_seed=train_cfg.seed, pin_memory=True
        )
        val_loader = PackedDataLoader(
            val_ds, batch_seqs=train_cfg.micro_batch_seqs, shuffle=False, shuffle_seed=train_cfg.seed, prefetch=False
        )
        trainer = Trainer(model, model_cfg, train_cfg, train_loader, val_loader)
        STATE["active_run_dir"] = str(trainer.run_dir)
        ckpt_root = trainer.run_dir / "checkpoints"
        step_candidates = []
        if ckpt_root.exists():
            for p in ckpt_root.iterdir():
                if p.is_dir() and p.name.startswith("step-"):
                    try:
                        step_candidates.append((int(p.name.split("-", 1)[1]), p))
                    except ValueError:
                        continue
        step_candidates.sort(key=lambda x: x[0])
        resume_target = step_candidates[-1][1] if step_candidates else os.environ.get("LOOPED_RESUME_HF_TAG")
        if resume_target:
            trainer.resume_from_checkpoint(resume_target)
        return trainer

    def starter():
        thread = STATE.get("thread")
        if thread is not None and thread.is_alive():
            return
        STATE["train_error"] = None

        def _run():
            try:
                trainer = build_trainer()
                STATE["trainer"] = trainer
                trainer.train()
            except Exception as exc:
                STATE["train_error"] = repr(exc)

        new_thread = threading.Thread(target=_run, name="looped137m-training", daemon=True)
        STATE["thread"] = new_thread
        new_thread.start()

    STATE["starter"] = starter
    _ = time
    return (build_trainer,)


@app.cell
def _data(refresh, run_dropdown, BASE_RUNS_DIR, STATE, Path, load_json, load_jsonl, tail_lines):
    _ = refresh
    run_name = run_dropdown.value
    run_dir = None
    if run_name and not str(run_name).startswith("("):
        candidate = Path(BASE_RUNS_DIR) / str(run_name)
        run_dir = candidate if candidate.exists() else None
    if run_dir is None and STATE.get("active_run_dir") and Path(STATE["active_run_dir"]).exists():
        run_dir = Path(STATE["active_run_dir"])
        run_name = run_dir.name
    if run_dir is None:
        # Auto-select the most recently updated run directory under BASE_RUNS_DIR
        try:
            run_candidates = [
                p for p in Path(BASE_RUNS_DIR).iterdir()
                if p.is_dir() and p.name != "jobs" and ((p / "live_status.json").exists() or (p / "metrics.jsonl").exists())
            ]
            if run_candidates:
                run_dir = max(
                    run_candidates,
                    key=lambda p: (p / "live_status.json").stat().st_mtime
                    if (p / "live_status.json").exists()
                    else p.stat().st_mtime,
                )
                run_name = run_dir.name
        except Exception:
            pass
    STATE["run_dir"] = str(run_dir) if run_dir else None
    metrics = load_jsonl(run_dir / "metrics.jsonl") if run_dir else []
    eval_rows = load_jsonl(run_dir / "eval_metrics.jsonl") if run_dir else []
    live_status = load_json(run_dir / "live_status.json") if run_dir else None
    hf_status = load_json(run_dir / "hf_sync_status.json") if run_dir else None
    log_tail = tail_lines(run_dir / "train.log", 80) if run_dir else tail_lines(STATE["stage_log_path"], 80)
    ckpt_rows = []
    if run_dir:
        ckpt_root = run_dir / "checkpoints"
        if ckpt_root.exists():
            for entry in sorted(p for p in ckpt_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                cfg = load_json(entry / "config.json") or {}
                ckpt_rows.append(
                    {
                        "tag": entry.name,
                        "step": cfg.get("step"),
                        "checksums": (entry / "checksums.json").exists(),
                        "has_model": (entry / "model_state.pt").exists(),
                    }
                )
    if STATE.get("train_error"):
        log_tail = log_tail + [f"TRAINING ERROR: {STATE['train_error']}"]
    return (run_name, run_dir, metrics, eval_rows, live_status, hf_status, log_tail, ckpt_rows)


@app.cell
def _overview(mo, controls_ui, live_status, metrics, hf_status, torch, fmt_num, run_name, STATE):
    latest = live_status or (metrics[-1] if metrics else {})
    gpu_line = "GPU: unavailable"
    if torch is not None:
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_line = f"GPU: {props.name} | VRAM {props.total_memory / 1e9:.1f} GB | SM {props.major}.{props.minor} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}"
            else:
                gpu_line = f"GPU: none (CPU) | PyTorch {torch.__version__}"
        except Exception as exc:
            gpu_line = f"GPU: query failed ({exc!r})"
    tokens = latest.get("tokens_seen") or 0
    hf_state = (hf_status or {}).get("state", "-")
    overview_ui = mo.vstack(
        [
            controls_ui,
            mo.md(f"**Run:** `{run_name}` | **Pipeline stage:** `{STATE['stage_name']}` ({STATE['stage_status']})  \n{gpu_line}"),
            mo.hstack(
                [
                    mo.stat(value=fmt_num(latest.get("step"), 0), label="Step"),
                    mo.stat(value=fmt_num(tokens, 0), label="Tokens Processed"),
                    mo.stat(value=f"{100.0 * float(tokens or 0) / 3e9:.2f}%", label="Progress vs 3B tokens"),
                    mo.stat(value=fmt_num(latest.get("eta_seconds"), 0), label="ETA (s)"),
                ]
            ),
            mo.hstack(
                [
                    mo.stat(value=fmt_num(latest.get("loss_unsmoothed"), 4), label="Loss"),
                    mo.stat(value=fmt_num(latest.get("ppl_step"), 2), label="PPL (step)"),
                    mo.stat(value=fmt_num(latest.get("lr"), 6), label="LR"),
                    mo.stat(value=fmt_num(latest.get("depth_T"), 0), label="Depth T"),
                ]
            ),
            mo.hstack(
                [
                    mo.stat(value=fmt_num(latest.get("input_tok_per_sec"), 0), label="Tok/s"),
                    mo.stat(value=fmt_num(latest.get("mfu_pct"), 1), label="MFU %"),
                    mo.stat(value=fmt_num(latest.get("vram_alloc_gb"), 2), label="VRAM GB"),
                    mo.stat(value=fmt_num(latest.get("gpu_util_pct"), 0), label="GPU Util %"),
                    mo.stat(value=str(hf_state), label="HF Sync Status"),
                ]
            ),
        ]
    )
    return (overview_ui,)


@app.cell
def _loss_tab(mo, go, metrics, eval_rows, make_line_fig):
    if go is None or not metrics:
        loss_ui = mo.md("Loss charts need plotly and at least one logged update.")
    else:
        steps = [r.get("step") for r in metrics]
        traces = [("train loss", steps, [r.get("loss_unsmoothed") for r in metrics])]
        for depth in (1, 2, 3, 4):
            key = f"val_loss_T{depth}"
            xs = [r.get("step") for r in eval_rows if r.get(key) is not None]
            ys = [r.get(key) for r in eval_rows if r.get(key) is not None]
            if xs:
                traces.append((f"val T={depth}", xs, ys))
        loss_fig = make_line_fig(traces, "Train & Validation Loss", "step", "NLL / token")
        ppl_fig = make_line_fig([("ppl", steps, [r.get("ppl_step") for r in metrics])], "Perplexity (step)", "step", "PPL")
        lr_fig = make_line_fig([("lr", steps, [r.get("lr") for r in metrics])], "Learning Rate (WSD)", "step", "lr")
        grad_fig = make_line_fig([("grad norm (unclipped)", steps, [r.get("grad_norm_unclipped") for r in metrics])], "Unclipped Grad Norm", "step", "norm")
        loss_ui = mo.vstack([mo.ui.plotly(loss_fig), mo.ui.plotly(ppl_fig), mo.ui.plotly(lr_fig), mo.ui.plotly(grad_fig)])
    return (loss_ui,)


@app.cell
def _recurrence_tab(mo, go, metrics, eval_rows, make_line_fig):
    if go is None:
        recurrence_ui = mo.md("Recurrence charts need plotly.")
    else:
        diag_rows = [r for r in metrics if r.get("h_norms")]
        parts = []
        if diag_rows:
            last = diag_rows[-1]
            h_norms = last.get("h_norms") or []
            delta_norms = last.get("delta_norms") or []
            passes = list(range(1, len(h_norms) + 1))
            parts.append(mo.ui.plotly(make_line_fig([("||h_t||", passes, h_norms)], "Recurrent-State Norms (latest diagnostic)", "pass", "norm")))
            if delta_norms:
                parts.append(mo.ui.plotly(make_line_fig([("||h_t-h_prev||/||h_prev||", list(range(1, len(delta_norms) + 1)), delta_norms)], "Delta Convergence", "pass", "relative delta")))
            cos_val = last.get("cos_h_h0")
            act_val = last.get("act_rms")
            weight_val = last.get("weight_rms")
            parts.append(mo.md(f"Latest diagnostics: cos(h, h0)={cos_val} | act_rms={act_val} | weight_rms={weight_val} | h0_norm={last.get('h0_norm')}"))
        else:
            parts.append(mo.md("No diagnostics rows yet (logged every `diagnostics_interval` updates)."))
        if eval_rows:
            last_eval = eval_rows[-1]
            depths, losses = [], []
            for key in sorted(last_eval.keys()):
                if key.startswith("val_loss_T"):
                    depths.append(int(key.replace("val_loss_T", "")))
                    losses.append(last_eval[key])
            if depths:
                parts.append(mo.ui.plotly(make_line_fig([("val loss", depths, losses)], "Per-Loop Validation Loss (latest eval)", "depth T", "NLL / token")))
        recurrence_ui = mo.vstack(parts)
    return (recurrence_ui,)


@app.cell
def _hardware_tab(mo, go, metrics, make_line_fig):
    if go is None or not metrics:
        hardware_ui = mo.md("Hardware charts need plotly and at least one logged update.")
    else:
        steps = [r.get("step") for r in metrics]
        hardware_ui = mo.vstack(
            [
                mo.ui.plotly(make_line_fig([("input tok/s", steps, [r.get("input_tok_per_sec") for r in metrics]), ("valid tok/s", steps, [r.get("valid_tok_per_sec") for r in metrics])], "Throughput", "step", "tokens/s")),
                mo.ui.plotly(make_line_fig([("step time ms", steps, [r.get("step_time_ms") for r in metrics])], "Step Time", "step", "ms")),
                mo.ui.plotly(make_line_fig([("VRAM alloc GB", steps, [r.get("vram_alloc_gb") for r in metrics]), ("VRAM reserved GB", steps, [r.get("vram_reserved_gb") for r in metrics])], "VRAM", "step", "GB")),
                mo.ui.plotly(make_line_fig([("GPU util %", steps, [r.get("gpu_util_pct") for r in metrics]), ("MFU %", steps, [r.get("mfu_pct") for r in metrics])], "GPU Utilization & MFU", "step", "%")),
            ]
        )
    return (hardware_ui,)


@app.cell
def _compare_tab(mo, go, BASE_RUNS_DIR, Path, load_jsonl, make_line_fig, fmt_num):
    all_runs = []
    try:
        run_dirs = sorted(p for p in Path(BASE_RUNS_DIR).iterdir() if p.is_dir())
    except Exception:
        run_dirs = []
    for run_path in run_dirs:
        rows = load_jsonl(run_path / "eval_metrics.jsonl")
        if rows:
            last = rows[-1]
            all_runs.append(
                {
                    "run": run_path.name,
                    "evals": rows,
                    "last_step": last.get("step"),
                    "val_T4": last.get("val_loss_T4", last.get("val_loss_T1")),
                    "val_mean": last.get("val_loss_mean"),
                }
            )
    if not all_runs:
        compare_ui = mo.md("No runs with `eval_metrics.jsonl` found yet. Runs appear here automatically for LR / reinjection / plain-vs-looped / BF16-vs-FP8 comparisons.")
    else:
        header = "| Run | Last step | Val loss (primary) | Val loss mean |\n|---|---|---|---|\n"
        body = "".join(
            f"| {r['run']} | {r['last_step']} | {fmt_num(r['val_T4'], 4)} | {fmt_num(r['val_mean'], 4)} |\n" for r in all_runs
        )
        parts = [mo.md(header + body)]
        if go is not None:
            traces_tokens, traces_flops = [], []
            for r in all_runs:
                xs = [e.get("tokens_seen") for e in r["evals"]]
                ys = [e.get("val_loss_T4", e.get("val_loss_T1")) for e in r["evals"]]
                flops_xs = [
                    e.get("cumulative_flops")
                    if e.get("cumulative_flops") is not None
                    else (x or 0) * (0.821e9 if "plain" in r["run"].lower() else 1.458e9)
                    for e, x in zip(r["evals"], xs)
                ]
                if any(v is not None for v in ys):
                    traces_tokens.append((r["run"], xs, ys))
                    traces_flops.append((r["run"], flops_xs, ys))
            if traces_tokens:
                parts.append(mo.ui.plotly(make_line_fig(traces_tokens, "Validation Loss vs Tokens", "tokens seen", "NLL / token")))
                parts.append(mo.ui.plotly(make_line_fig(traces_flops, "Validation Loss vs Cumulative Training FLOPs", "training FLOPs", "NLL / token")))
        compare_ui = mo.vstack(parts)
    return (compare_ui,)


@app.cell
def _logs_tab(mo, log_tail, ckpt_rows, hf_status):
    log_text = "\n".join(log_tail) if log_tail else "(no logs yet)"
    if ckpt_rows:
        header = "| Tag | Step | Checksums | Model |\n|---|---|---|---|\n"
        body = "".join(
            f"| {r['tag']} | {r['step']} | {'yes' if r['checksums'] else 'no'} | {'yes' if r['has_model'] else 'no'} |\n"
            for r in ckpt_rows
        )
        ckpt_md = header + body
    else:
        ckpt_md = "No checkpoints yet."
    hf_line = (
        f"HF sync: state={hf_status.get('state')} last_tag={hf_status.get('last_tag')} "
        f"last_uploaded_step={hf_status.get('last_uploaded_step')} pending={hf_status.get('pending_uploads')} "
        f"error={hf_status.get('last_error')}"
        if hf_status
        else "HF sync: no status file yet."
    )
    logs_ui = mo.vstack(
        [
            mo.md(f"**Checkpoints**  \n{ckpt_md}"),
            mo.md(f"**{hf_line}**"),
            mo.md(f"**Live log (last 80 lines)**\n```\n{log_text}\n```"),
        ]
    )
    return (logs_ui,)


@app.cell
def _tabs(mo, overview_ui, loss_ui, recurrence_ui, hardware_ui, compare_ui, logs_ui):
    tabs_ui = mo.ui.tabs(
        {
            "Overview & Controls": overview_ui,
            "Loss & Optimization": loss_ui,
            "Recurrence & Activations": recurrence_ui,
            "Hardware & Throughput": hardware_ui,
            "Experiment Comparisons": compare_ui,
            "Live Logs & Checkpoints": logs_ui,
        }
    )
    tabs_ui
    return (tabs_ui,)


if __name__ == "__main__":
    app.run()
