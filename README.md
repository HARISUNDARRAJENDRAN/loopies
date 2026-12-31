# Looped-137M: Recurrent-Depth Transformer Pretraining

Implementation, optimization, audited data pipeline, and pure-pretraining results for a **136.86M-parameter recurrent-depth (looped) decoder transformer** trained on an NVIDIA RTX PRO 6000 Blackwell (102 GB VRAM) on MoLab.

## Architecture (Exact Spec Match)
- **Parameters**: `136,861,440` unique parameters (verified by unit test)
- **Topology**: `2` Prelude layers → `10` recurrent Core layers (`T ∈ {1, 2, 3, 4}` sampled uniformly per update, evaluated up to `T = 16`) → `2` Coda layers → final RMSNorm → tied `49,152 × 768` output projection
- **Layer**: Pre-RMSNorm (`eps=1e-6`), causal MHA (`12` heads × `64`), segment-local RoPE (`theta=10000`), bias-free SwiGLU (`768 → 2048 → 768`), zero dropout, `1,024`-token packed context
- **Recurrence**: `h₁ = Core(h₀)`; for `t ≥ 2`, `hₜ = Core((hₜ₋₁ + h₀) / √2)` (reinjection empirically validated vs no-reinjection)
- **Init**: `N(0, 0.02)`, `o_proj` and `down_proj` scaled by `1 / √88`, RMSNorm gains `1.0`
- **Optimizer & Schedule**: Fused `AdamW (β₁=0.9, β₂=0.95, ε=1e-8)`, weight decay `0.1` on 2D+ matrices excluding tied embeddings and norms, global grad clip `1.0`
  - **Stage 1 (`3.000B` tokens)**: Warmup-Stable-Decay (`2%` linear warmup → constant `6e-4` to `80%` → cosine decay to `6e-5`)
  - **Stage 2 (`+500M` pure-pretraining cooldown → `3.500B` total)**: Zero-warmup continuous cosine cooldown (`6e-5 → 1e-5`) preserving AdamW moments + **5-checkpoint FP32 SWA** across the final 1,000 updates (`steps 52407, 52657, 52907, 53157, 53407`)

## Audited Pretraining Corpora
### Stage 1 — FineWeb-Edu (`metrics/data_manifest.json`)
- **Tokenizer**: `HuggingFaceTB/SmolLM2-135M` pinned @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (vocab `49,152`)
- **Source**: `HuggingFaceFW/fineweb-edu` (`sample/10BT`) pinned @ `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- **Deduplication**: Exact hash (`40,370` removed) + 128-perm 5-word shingle MinHash LSH (`17,026` verified near-duplicate pairs merged across `3,118,167` clusters)
- **Contamination Audit & Quarantine**: Document-boundary-aware exact span verification against val + sealed test; `49,360` verified 32-gram-overlapping train documents quarantined and shards regenerated
- **Final Splits**: Train **3,020,802,148 tokens** (`2,925,225` docs) | Val **5,000,450 tokens** (`4,953` docs) | Sealed Test **5,000,816 tokens** (`4,913` docs) | Transfer: WikiText-103 (`302,656` tokens)

### Stage 2 — High-Quality Pure-Pretraining Cooldown Mix (`metrics/stage2_data_manifest.json`)
Strictly raw pretraining text only (zero instruction/chat/SFT data): **`510,001,028` tokens** (`494,627` docs across 5 interleaved shards):
- `85.5%` (`435.98M` tok): Fresh unseen FineWeb-Edu (`sample/10BT` shards `006..013`)
- `7.0%` (`35.70M` tok): English Wikipedia (`wikimedia/wikipedia` `20231101.en`), **strictly exact stride-1 13-gram decontaminated** against val + sealed test + WikiText-103 (`1,795` overlapping articles dropped)
- `5.0%` (`25.50M` tok): Raw STEM/Math exposition (`HuggingFaceTB/finemath` `finemath-4plus`)
- `2.5%` (`12.82M` tok): Raw permissively licensed Python source (`bigcode/the-stack-smol-xl`)
- **Total decontamination & hygiene drops**: `9,345` contaminated docs (exact stride-1 13-/32-gram index of `10.12M` 13-grams + `9.96M` 32-grams), `251` repetitive boilerplate docs, `725` exact duplicates.

## Measured Results (NVIDIA RTX PRO 6000 Blackwell Server Edition)

### 1. Stage-1 (3.000B) → Stage-2 Pure-Pretraining Cooldown + FP32 SWA (3.500B)
**Full GPU Frozen Evaluation (`4,990,362` FineWeb-Edu Val targets & `301,079` WikiText-103 targets):**

| Checkpoint | Tokens | Depth | Full 5M Val NLL (PPL) | Val Top-1 / Top-5 / Cal Gap | Full WT-103 NLL (PPL) | WT-103 Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| **`looped_137m_3b/final`** (`step 45,777`) | `3.000B` | `T=1` | `3.1021` (`22.25`) | `40.57%` / `64.26%` / `+0.0082` | `3.8304` (`46.08`) | `34.52%` / `56.24%` |
| **`looped_137m_3b/final`** (`step 45,777`) | `3.000B` | **`T=3`** | **`3.0268` (`20.63`)** | `41.53%` / `65.26%` / `+0.0094` | **`3.7281` (`41.60`)** | `35.70%` / `57.52%` |
| **`looped_137m_3b/final`** (`step 45,777`) | `3.000B` | `T=16` | `3.1051` (`22.31`) | `40.41%` / `64.23%` / `+0.0103` | `3.8313` (`46.12`) | `34.33%` / `56.18%` |
| **`stage2_500m/final`** (`step 53,407`) | `3.500B` | `T=1` | `3.0781` (`21.72`) | `40.86%` / `64.56%` / `+0.0061` | `3.6688` (`39.21`) | `35.32%` / `57.39%` |
| **`stage2_500m/final`** (`step 53,407`) | `3.500B` | **`T=3`** | **`3.0027` (`20.14`)** | **`41.86%` / `65.59%` / `+0.0070`** | **`3.5616` (`35.22`)** | **`36.54%` / `58.75%`** |
| **`stage2_500m/final`** (`step 53,407`) | `3.500B` | `T=16` | `3.0805` (`21.77`) | `40.71%` / `64.56%` / `+0.0075` | `3.6597`* (`38.85`) | `35.15%` / `57.35%` |

*(`T=15` shown for Stage-2 final WT-103; `T=1..15` improved by `-0.1616` to `-0.1671` nats at every depth.)*

**5-Checkpoint FP32 SWA (`stage2_500m/swa`) vs `stage2_500m/final` vs `baseline_45777`:**
- **Paired 10,000-Resample Block-Bootstrap 95% CIs (`32` identical 1,024-token blocks per split, `T=3`)**:
  - `stage2_500m_swa` vs `baseline_45777`: FineWeb-Edu Val **`Δ = -0.02199` nats** (`95% CI [-0.02693, -0.01729]`); WikiText-103 **`Δ = -0.14991` nats** (`95% CI [-0.17895, -0.12388]`)
  - `stage2_500m_swa` vs `stage2_500m_final`: WikiText-103 strictly beats `final` at every depth `T=1..4` (`T=3`: **`-0.00154` nats**, `95% CI [-0.00245, -0.00058]`; FineWeb-Edu Val `T=3`: `-0.00018` nats)
- **Frozen 96-Item Base-Model Benchmark (`T=3`)**:
  - `baseline_45777`: `5/96` (`5.21%` — entity binding `6.25%`, algebra `0.0%`, Python prefix `9.38%`)
  - `stage2_500m_final`: `9/96` (`9.38%` — entity binding `21.88%`, algebra `0.0%`, Python prefix `6.25%`)
  - **`stage2_500m_swa` (Winner)**: **`11/96` (`11.46%` — 2.2× baseline with zero family regression)**: entity binding **`21.88%` (`7/32`)**, algebra `0.0%`, Python prefix **`12.50%` (`4/32`)**
- **Greedy-32 Repetition (`mean_rep4` across 8 probes at `T=3`)**:
  - `baseline_45777`: `27.16%` → `stage2_500m_final`: `21.55%` (`-20.7%` rel) → **`stage2_500m_swa`: `20.69%` (`-23.8%` rel)**
- **Inference Latency & KV-Cache (`step 45,777`, RTX PRO 6000, `128` prompt + `64` gen tokens)**:
  - `T=1`: `6.01 ms/tok` (`166.3 tok/s`, `7.9 MB` KV) | **`T=3`: `14.12 ms/tok` (`70.8 tok/s`, `19.1 MB` KV, `0.81 GB` VRAM)** | `T=16`: `67.80 ms/tok` (`14.7 tok/s`, `92.3 MB` KV)

### 2. Throughput Optimization (`metrics/benchmark_results.json`)
- Unlocked `torch.compile` on SM 12.0 (`varlen` FlashAttention, `0` graph breaks, `3` unique graphs across variable `T` and packed `cu_seqlens`):
  - **Looped 137M (`varlen`, compiled, BF16, `mb=64`)**: **~105–122k tok/s** (~32–36% MFU, **7.83h** for 3.000B Stage-1, **1.29h** for +500M Stage-2) — **1.7× speedup** over eager `69,721 tok/s`
  - **Plain 14L (`varlen`, compiled, BF16)**: **~164,672 tok/s**

### 3. Paired 2×2 Screening & 250M vs 445M Pilots
- **Paired 2×2 Screening (`400` updates)**: `lr_peak=6e-4` + reinjection won cleanly (`5.1173` vs `5.2461` at `3e-4` and `5.3049` without reinjection).
- **250M vs 445M Pilots**: Token-matched (`250M`), Looped `T=3` beat Plain 14L by `-0.155 nats` (`34.66` vs `40.48` PPL); FLOP-matched (`445M` tokens), Plain 14L led by `-0.130 nats` (`30.43` PPL).

## Live Monitoring & Interactive Dashboard
- **Public Dashboard (GitHub Pages)**: https://harisundarrajendran.github.io/loopies/
- Inside MoLab, open [notebooks/looped_137m_molab.py](notebooks/looped_137m_molab.py) for the native 6-tab Marimo dashboard.
- **Weights & Biases** logging is built into `looped137m/trainer.py` (enabled automatically when `WANDB_API_KEY` is set in `.env`).
