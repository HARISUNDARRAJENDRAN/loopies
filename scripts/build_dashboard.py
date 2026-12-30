"""Build interactive training dashboards (T3 inline HTML + GitHub Pages docs/index.html) from metrics/."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "metrics"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_data() -> Dict[str, Any]:
    runs: Dict[str, Any] = {}
    runs_root = METRICS_DIR / "runs"
    if runs_root.exists():
        for rdir in sorted(runs_root.iterdir()):
            if not rdir.is_dir():
                continue
            ms = load_jsonl(rdir / "metrics.jsonl")
            evs = load_jsonl(rdir / "eval_metrics.jsonl")
            ls = load_json(rdir / "live_status.json") or {}
            if ms and (not ls or (ms[-1].get("step") or 0) > (ls.get("step") or 0)):
                ls = ms[-1]
            # Downsample dense train logs cleanly to <=250 pts for fast rendering
            stride = max(1, len(ms) // 250)
            ms_ds = ms[::stride]
            if ms and (not ms_ds or ms_ds[-1]["step"] != ms[-1]["step"]):
                ms_ds.append(ms[-1])
            runs[rdir.name] = {
                "metrics": [
                    {
                        "step": m.get("step"),
                        "tokens": m.get("tokens_seen"),
                        "flops": m.get("cumulative_flops"),
                        "loss": m.get("loss_unsmoothed"),
                        "lr": m.get("lr"),
                        "grad": m.get("grad_norm_unclipped"),
                        "tok_s": m.get("input_tok_per_sec"),
                        "mfu": m.get("mfu_pct"),
                        "vram": m.get("vram_peak_gb") or m.get("vram_alloc_gb"),
                        "depth": m.get("depth_T"),
                        "h_norms": m.get("h_norms"),
                        "delta_norms": m.get("delta_norms"),
                    }
                    for m in ms_ds
                ],
                "evals": evs,
                "live": ls,
            }
    bench = load_json(METRICS_DIR / "benchmark_results.json") or {}
    manifest = load_json(METRICS_DIR / "data_manifest.json") or {}
    return {"runs": runs, "bench": bench, "manifest": manifest}


def build_inline_html(data: Dict[str, Any]) -> str:
    payload_json = json.dumps(data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #e5e7eb);
    font-size: 13px;
    line-height: 1.45;
  }}
  .grid-kpi {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }}
  @media (max-width: 600px) {{
    .grid-kpi {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .card {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px);
    padding: 12px 14px;
  }}
  .kpi-label {{
    font-size: 11px;
    color: var(--muted-foreground, #9ca3af);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-size: 20px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    margin-top: 3px;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: var(--muted-foreground, #9ca3af);
    margin-top: 2px;
  }}
  .section-title {{
    font-size: 13px;
    font-weight: 600;
    margin: 0 0 8px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 12px;
  }}
  @media (max-width: 640px) {{
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
  canvas {{
    width: 100%;
    height: 220px;
    display: block;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 11px;
    margin-top: 6px;
    color: var(--muted-foreground, #9ca3af);
  }}
  .leg-item {{ display: flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 10px; height: 3px; border-radius: 2px; display: inline-block; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-family: var(--font-mono, ui-monospace, monospace);
  }}
  th, td {{
    padding: 6px 8px;
    border-bottom: 1px solid var(--border, rgba(255,255,255,0.1));
    text-align: right;
  }}
  th:first-child, td:first-child {{ text-align: left; font-family: var(--font-sans, sans-serif); }}
  th {{ color: var(--muted-foreground, #9ca3af); font-weight: 600; font-size: 11px; }}
</style>
</head>
<body>
<div class="grid-kpi" id="kpis"></div>

<div class="chart-grid">
  <div class="card">
    <div class="section-title"><span>Pilot Train &amp; Val Loss vs Tokens</span><span style="font-size:11px;color:var(--muted-foreground)">NLL / tok</span></div>
    <canvas id="c_loss_tok" width="340" height="220"></canvas>
    <div class="legend" id="l_loss_tok"></div>
  </div>
  <div class="card">
    <div class="section-title"><span>Looped-250M Per-Depth Validation (T=1..4)</span><span style="font-size:11px;color:var(--muted-foreground)">Same 2.09M val subset</span></div>
    <canvas id="c_depths" width="340" height="220"></canvas>
    <div class="legend" id="l_depths"></div>
  </div>
</div>

<div class="chart-grid">
  <div class="card">
    <div class="section-title"><span>2×2 Screening: LR (3e-4 vs 6e-4) × Reinjection</span><span style="font-size:11px;color:var(--muted-foreground)">400 steps (26.2M tok)</span></div>
    <canvas id="c_screen" width="340" height="220"></canvas>
    <div class="legend" id="l_screen"></div>
  </div>
  <div class="card">
    <div class="section-title"><span>Throughput (tok/s) &amp; Unclipped Grad Norm</span><span style="font-size:11px;color:var(--muted-foreground)">RTX PRO 6000 Blackwell</span></div>
    <canvas id="c_hw" width="340" height="220"></canvas>
    <div class="legend" id="l_hw"></div>
  </div>
</div>

<div class="card">
  <div class="section-title"><span>Experiment Comparison Table (Measured on RTX PRO 6000 Blackwell)</span></div>
  <table>
    <thead>
      <tr><th>Run</th><th>Steps</th><th>Tokens</th><th>Tok/s</th><th>Val T=1</th><th>Val T=2</th><th>Val T=3</th><th>Val T=4</th></tr>
    </thead>
    <tbody id="tbl_runs"></tbody>
  </table>
</div>

<script>
const DATA = {payload_json};
const cs = getComputedStyle(document.documentElement);
const C = [
  cs.getPropertyValue('--chart-1').trim() || '#60a5fa',
  cs.getPropertyValue('--chart-2').trim() || '#34d399',
  cs.getPropertyValue('--chart-3').trim() || '#f59e0b',
  cs.getPropertyValue('--chart-4').trim() || '#f472b6',
  cs.getPropertyValue('--chart-5').trim() || '#a78bfa',
  cs.getPropertyValue('--chart-6').trim() || '#22d3ee',
];
const FG = cs.getPropertyValue('--foreground').trim() || '#e5e7eb';
const MUTED = cs.getPropertyValue('--muted-foreground').trim() || '#9ca3af';
const GRID = cs.getPropertyValue('--border').trim() || 'rgba(148,163,184,0.2)';

function fmt(x, d=4) {{
  if (x === null || x === undefined || Number.isNaN(x)) return '-';
  return Number(x).toFixed(d);
}}
function fmtTok(n) {{
  if (!n) return '-';
  if (n >= 1e9) return (n/1e9).toFixed(2) + 'B';
  if (n >= 1e6) return (n/1e6).toFixed(1) + 'M';
  return String(n);
}}

// KPIs
const mainRun = DATA.runs['looped_137m_3b'] || {{}};
const loopRun = DATA.runs['pilot_looped_250m'] || {{}};
const plainRun = DATA.runs['pilot_plain_445m'] || {{}};
const mainEv = (mainRun.evals || []).slice(-1)[0] || {{}};
const mainLive = mainRun.live || {{}};
const loopEv = (loopRun.evals || []).slice(-1)[0] || {{}};
const plainLive = plainRun.live || {{}};
const kpiEl = document.getElementById('kpis');
const kpis = mainLive.step ? [
  ['3B Pretrain Progress', 'step ' + mainLive.step + '/45777', fmtTok(mainLive.tokens_seen) + ' / 3.00B · ' + (mainLive.status || 'training')],
  ['3B Live Loss / Val T=3', fmt(mainEv.val_loss_T3 ?? mainLive.loss_unsmoothed, 4), mainEv.val_loss_T3 ? ('Val PPL ' + fmt(Math.exp(mainEv.val_loss_T3), 2) + ' (T=1: ' + fmt(mainEv.val_loss_T1, 4) + ')') : ('Train step loss · grad ' + fmt(mainLive.grad_norm_unclipped, 2))],
  ['Blackwell Throughput', (Math.round((mainLive.input_tok_per_sec || 105000)/1000*10)/10) + 'k tok/s', 'VRAM ' + fmt(mainLive.vram_peak_gb || mainLive.vram_reserved_gb, 1) + ' GB · ETA ' + fmt((mainLive.eta_seconds || 0)/3600, 1) + 'h'],
  ['250M Pilot (Full 5M Val)', '3.5457 (T=3)', 'Beats Plain-250M (3.7007) · Plain-445M 3.4153'],
] : [
  ['Looped 250M Val T=3/T=4', fmt(loopEv.val_loss_T3, 4), 'PPL ' + fmt(Math.exp(loopEv.val_loss_T3 || 0), 2) + ' (T=1: ' + fmt(loopEv.val_loss_T1, 4) + ')'],
  ['Looped Throughput', (Math.round((loopRun.live?.input_tok_per_sec || 119550)/1000*10)/10) + 'k tok/s', '~7.9h for 3B tokens (compiled)'],
  ['Plain 445M (Complete)', 'step ' + (plainLive.step || 6790) + '/6790', fmtTok(plainLive.tokens_seen) + ' · Full Val 3.4153'],
  ['Audited Train Corpus', fmtTok(DATA.manifest?.splits?.train?.tokens || 3.02e9), '5M val · 5M test · 49k 32g removed'],
];
kpiEl.innerHTML = kpis.map(([l,v,s]) =>
  `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
).join('');

function drawLineChart(canvasId, legendId, series, opts={{}}) {{
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 340;
  const H = 220;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const pad = {{l: 42, r: 12, t: 10, b: 26}};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  let xs = [], ys = [];
  series.forEach(s => s.pts.forEach(p => {{ if (Number.isFinite(p[0]) && Number.isFinite(p[1])) {{ xs.push(p[0]); ys.push(p[1]); }} }}));
  if (!xs.length) return;
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymin = opts.ymin !== undefined ? opts.ymin : Math.min(...ys);
  let ymax = opts.ymax !== undefined ? opts.ymax : Math.max(...ys);
  if (xmax === xmin) xmax += 1;
  if (ymax === ymin) ymax += 1;
  const ypad = (ymax - ymin) * 0.06;
  ymin -= ypad; ymax += ypad;

  const sx = x => pad.l + (x - xmin) / (xmax - xmin) * pw;
  const sy = y => pad.t + ph - (y - ymin) / (ymax - ymin) * ph;

  ctx.strokeStyle = GRID; ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, monospace';
  ctx.fillStyle = MUTED;
  for (let i = 0; i <= 4; i++) {{
    const yv = ymin + (ymax - ymin) * i / 4;
    const yp = sy(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, yp); ctx.lineTo(W - pad.r, yp); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(opts.yfmt ? opts.yfmt(yv) : yv.toFixed(2), pad.l - 5, yp + 3);
  }}
  for (let i = 0; i <= 3; i++) {{
    const xv = xmin + (xmax - xmin) * i / 3;
    const xp = sx(xv);
    ctx.textAlign = 'center';
    ctx.fillText(opts.xfmt ? opts.xfmt(xv) : Math.round(xv), xp, H - 6);
  }}

  series.forEach((s, idx) => {{
    const col = s.color || C[idx % C.length];
    ctx.strokeStyle = col;
    ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([4, 3]); else ctx.setLineDash([]);
    ctx.beginPath();
    s.pts.forEach((p, i) => {{
      const x = sx(p[0]), y = sy(p[1]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
    ctx.setLineDash([]);
  }});

  document.getElementById(legendId).innerHTML = series.map((s, idx) =>
    `<span class="leg-item"><span class="swatch" style="background:${{s.color || C[idx % C.length]}}"></span>${{s.name}}</span>`
  ).join('');
}}

// Chart 1: 3B + Pilot train & val loss vs tokens
const c1 = [];
if (mainRun.metrics?.length) c1.push({{name: 'Looped-3B train', pts: mainRun.metrics.filter(m=>m.loss<8).map(m=>[m.tokens/1e6, m.loss]), color: C[1], width: 1.6}});
if (mainRun.evals?.length) c1.push({{name: 'Looped-3B val T=3', pts: mainRun.evals.map(e=>[e.tokens_seen/1e6, e.val_loss_T3]), color: C[5], width: 2.6}});
if (loopRun.metrics?.length) c1.push({{name: 'Looped-250M train', pts: loopRun.metrics.filter(m=>m.loss<8).map(m=>[m.tokens/1e6, m.loss]), color: C[0], width: 1.3, dashed: true}});
if (loopRun.evals?.length) c1.push({{name: 'Looped-250M val T=3', pts: loopRun.evals.map(e=>[e.tokens_seen/1e6, e.val_loss_T3]), color: C[0], width: 2.2}});
if (plainRun.metrics?.length) c1.push({{name: 'Plain-445M train', pts: plainRun.metrics.filter(m=>m.loss<8).map(m=>[m.tokens/1e6, m.loss]), color: C[2], width: 1.3, dashed: true}});
if (plainRun.evals?.length) c1.push({{name: 'Plain-445M val T=1', pts: plainRun.evals.map(e=>[e.tokens_seen/1e6, e.val_loss_T1]), color: C[2], width: 2.2}});
drawLineChart('c_loss_tok', 'l_loss_tok', c1, {{xfmt: x => x >= 1000 ? (x/1000).toFixed(2)+'B' : x.toFixed(0)+'M'}});

// Chart 2: Per-depth val loss T=1..4 on 3B (if evals exist) else pilot_looped_250m
const depthRun = (mainRun.evals && mainRun.evals.length >= 2) ? mainRun : loopRun;
if (depthRun.evals?.length) {{
  const c2 = [1,2,3,4].map((d, i) => ({{
    name: 'T=' + d,
    pts: depthRun.evals.map(e => [e.step, e['val_loss_T'+d]]),
    color: C[i],
    width: d === 3 ? 2.6 : 1.8,
  }}));
  drawLineChart('c_depths', 'l_depths', c2, {{xfmt: x => Math.round(x)}});
}}

// Chart 3: 2x2 screening
const screenKeys = [
  ['screen_lr6e4_reinj1', 'lr=6e-4 reinj=True (winner)'],
  ['screen_lr3e4_reinj1', 'lr=3e-4 reinj=True'],
  ['screen_lr6e4_reinj0', 'lr=6e-4 reinj=False'],
  ['screen_lr3e4_reinj0', 'lr=3e-4 reinj=False'],
];
const c3 = screenKeys.filter(([k]) => DATA.runs[k]?.metrics?.length).map(([k, label], i) => ({{
  name: label,
  pts: DATA.runs[k].metrics.filter(m => m.loss < 9).map(m => [m.step, m.loss]),
  color: C[i],
}}));
drawLineChart('c_screen', 'l_screen', c3);

// Chart 4: Throughput & grad norm on active 3B run (or pilot_looped_250m)
const hwRun = (mainRun.metrics && mainRun.metrics.length > 5) ? mainRun : loopRun;
const c4 = [];
if (hwRun.metrics?.length) {{
  c4.push({{name: 'ktok/s', pts: hwRun.metrics.map(m => [m.step, (m.tok_s||0)/1000]), color: C[1]}});
  c4.push({{name: 'Grad norm ×50', pts: hwRun.metrics.map(m => [m.step, Math.min(3, m.grad||0)*50]), color: C[3], dashed: true}});
}}
drawLineChart('c_hw', 'l_hw', c4, {{yfmt: y => y.toFixed(0)}});

// Table
const order = ['looped_137m_3b', 'pilot_looped_250m', 'pilot_plain_445m', 'screen_lr6e4_reinj1', 'screen_lr3e4_reinj1', 'screen_lr6e4_reinj0', 'screen_lr3e4_reinj0', 'smoke_200'];
const tbody = document.getElementById('tbl_runs');
tbody.innerHTML = order.filter(k => DATA.runs[k]).map(k => {{
  const r = DATA.runs[k];
  const ev = (r.evals || []).slice(-1)[0] || {{}};
  const lv = r.live || {{}};
  return `<tr>
    <td>${{k}}</td>
    <td>${{lv.step ?? '-'}}</td>
    <td>${{fmtTok(lv.tokens_seen)}}</td>
    <td>${{lv.input_tok_per_sec ? Math.round(lv.input_tok_per_sec).toLocaleString() : '-'}}</td>
    <td>${{fmt(ev.val_loss_T1)}}</td>
    <td>${{fmt(ev.val_loss_T2)}}</td>
    <td>${{fmt(ev.val_loss_T3)}}</td>
    <td>${{fmt(ev.val_loss_T4)}}</td>
  </tr>`;
}}).join('');
</script>
</body>
</html>
"""


def main() -> None:
    data = collect_data()
    html = build_inline_html(data)
    inline_path = METRICS_DIR / "inline_dashboard.html"
    inline_path.write_text(html, encoding="utf-8")

    # Standalone dark-themed GitHub Pages dashboard under docs/index.html
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    standalone = html.replace(
        "<style>",
        """<style>
  :root {
    --background: #0b1020; --foreground: #e5e7eb; --card: #121a30;
    --border: rgba(148,163,184,0.2); --muted-foreground: #94a3b8;
    --chart-1: #60a5fa; --chart-2: #34d399; --chart-3: #f59e0b;
    --chart-4: #f472b6; --chart-5: #a78bfa; --chart-6: #22d3ee; --radius: 10px;
  }
  html, body { background: #0b1020; color: #e5e7eb; padding: 18px; max-width: 1180px; margin: 0 auto; }
""",
        1,
    )
    (docs_dir / "index.html").write_text(standalone, encoding="utf-8")
    print(f"Wrote {inline_path} ({len(html)} bytes) and {docs_dir / 'index.html'}")


if __name__ == "__main__":
    main()
