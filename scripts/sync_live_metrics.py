"""Pull compact live metrics for looped_137m_3b from MoLab and rebuild docs/index.html."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOLAB_URL = os.environ.get("MOLAB_URL", "")
MOLAB_NOTEBOOK = os.environ.get("MOLAB_NOTEBOOK", "")
MOLAB_TOKEN_FILE = os.environ.get("MOLAB_TOKEN_FILE", "")

REMOTE_SNIPPET = r"""
import json, pathlib

run_dir = pathlib.Path("/tmp/looped137m_runs/looped_137m_3b")
job_p = pathlib.Path("/tmp/looped137m_runs/jobs/main_3b_status.json")

out = {
    "job": json.loads(job_p.read_text()) if job_p.exists() else None,
    "live": json.loads((run_dir / "live_status.json").read_text()) if (run_dir / "live_status.json").exists() else None,
    "hf_sync": json.loads((run_dir / "hf_sync_status.json").read_text()) if (run_dir / "hf_sync_status.json").exists() else None,
    "wandb_sync": json.loads((run_dir / "wandb_ckpt_sync_status.json").read_text()) if (run_dir / "wandb_ckpt_sync_status.json").exists() else None,
    "evals": [],
    "metrics": [],
}
ev_p = run_dir / "eval_metrics.jsonl"
if ev_p.exists():
    out["evals"] = [json.loads(l) for l in ev_p.read_text().splitlines() if l.strip()]

m_p = run_dir / "metrics.jsonl"
if m_p.exists():
    lines = [l for l in m_p.read_text().splitlines() if l.strip()]
    stride = max(1, len(lines) // 400)
    sampled = lines[::stride]
    if lines and sampled[-1] != lines[-1]:
        sampled.append(lines[-1])
    out["metrics"] = [json.loads(l) for l in sampled]

print("__SYNC_JSON_BEGIN__")
print(json.dumps(out))
print("__SYNC_JSON_END__")
"""


def main() -> int:
    cmd = [
        "uvx",
        "marimo@latest",
        "pair",
        "execute",
        "--url",
        MOLAB_URL,
        "--notebook",
        MOLAB_NOTEBOOK,
        "--token-file",
        MOLAB_TOKEN_FILE,
        "--code",
        REMOTE_SNIPPET,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        print("MoLab pair execute failed:", res.stderr, file=sys.stderr)
        return 1
    payload = json.loads(res.stdout)
    stdout = payload.get("stdout", "")
    start = stdout.find("__SYNC_JSON_BEGIN__")
    end = stdout.find("__SYNC_JSON_END__")
    if start < 0 or end < 0:
        print("Missing sync markers in stdout:", stdout[:500], file=sys.stderr)
        return 1
    data = json.loads(stdout[start + len("__SYNC_JSON_BEGIN__") : end].strip())

    run_dir = ROOT / "metrics" / "runs" / "looped_137m_3b"
    run_dir.mkdir(parents=True, exist_ok=True)
    if data.get("live"):
        (run_dir / "live_status.json").write_text(json.dumps(data["live"], indent=2), encoding="utf-8")
    if data.get("hf_sync"):
        (run_dir / "hf_sync_status.json").write_text(json.dumps(data["hf_sync"], indent=2), encoding="utf-8")
    if data.get("wandb_sync"):
        (run_dir / "wandb_ckpt_sync_status.json").write_text(json.dumps(data["wandb_sync"], indent=2), encoding="utf-8")
    if data.get("evals") is not None:
        ev_path = run_dir / "eval_metrics.jsonl"
        merged_ev = {}
        if ev_path.exists():
            for line in ev_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("step") is not None:
                        merged_ev[int(row["step"])] = row
        for row in data["evals"]:
            if row.get("step") is not None:
                merged_ev[int(row["step"])] = row
        ev_sorted = [merged_ev[k] for k in sorted(merged_ev)]
        ev_path.write_text(
            "\n".join(json.dumps(x) for x in ev_sorted) + ("\n" if ev_sorted else ""),
            encoding="utf-8",
        )
    if data.get("metrics") is not None:
        m_path = run_dir / "metrics.jsonl"
        merged_m = {}
        if m_path.exists():
            for line in m_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("step") is not None:
                        merged_m[int(row["step"])] = row
        for row in data["metrics"]:
            if row.get("step") is not None:
                merged_m[int(row["step"])] = row
        m_sorted = [merged_m[k] for k in sorted(merged_m)]
        stride = max(1, len(m_sorted) // 450)
        m_out = m_sorted[::stride]
        if m_sorted and m_out[-1]["step"] != m_sorted[-1]["step"]:
            m_out.append(m_sorted[-1])
        m_path.write_text(
            "\n".join(json.dumps(x) for x in m_out) + ("\n" if m_out else ""),
            encoding="utf-8",
        )

    live = data.get("live") or {}
    hf = data.get("hf_sync") or {}
    wb = data.get("wandb_sync") or {}
    job = data.get("job") or {}
    print(
        f"Synced looped_137m_3b: job={job.get('state')} step={live.get('step')}/45777 "
        f"tokens={live.get('tokens_seen')} loss={live.get('loss_unsmoothed')} "
        f"tok_s={live.get('input_tok_per_sec')} vram={live.get('vram_peak_gb')} "
        f"evals={len(data.get('evals') or [])} "
        f"wandb_ckpt_state={wb.get('state')} wandb_step={wb.get('last_uploaded_step')} wandb_best={wb.get('last_best_step')} "
        f"hf_state={hf.get('state')} hf_step={hf.get('last_uploaded_step')}"
    )
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "build_dashboard.py")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
