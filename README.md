# Looped-137M: Recurrent-Depth Transformer Pretraining

Implementation, optimization, audited data pipeline, and pretraining metrics for a **136.86M-parameter recurrent-depth (looped) decoder transformer** trained on an NVIDIA RTX PRO 6000 Blackwell (102 GB VRAM) on MoLab.

## Architecture (Exact Spec Match)
- **Parameters**: `136,861,440` unique parameters (verified by unit test)
- **Topology**: `2` Prelude layers → `10` recurrent Core layers (`T ∈ {1, 2, 3, 4}` sampled uniformly per update, evaluated up to `T = 16`) → `2` Coda layers → final RMSNorm → tied `49,152 × 768` output projection
- **Layer**: Pre-RMSNorm (`eps=1e-6`), causal MHA (`12` heads × `64`, GQA `12×4` trial supported), segment-local RoPE (`theta=10000`), bias-free SwiGLU (`768 → 2048 → 768`), zero dropout, `1,024`-token packed context
- **Recurrence**: `h₁ = Core(h₀)`; for `t ≥ 2`, `hₜ = Core((hₜ₋₁ + h₀) / √2)` (reinjection empirically validated vs no-reinjection)
- **Init**: `N(0, 0.02)`, `o_proj` and `down_proj` scaled by `1 / √88`, RMSNorm gains `1.0`
- **Optimizer & Schedule**: Fused `AdamW (β₁=0.9, β₂=0.95, ε=1e-8)`, weight decay `0.1` on 2D+ matrices excluding tied embeddings and norms, global grad clip `1.0`, Warmup-Stable-Decay (2% linear warmup → constant to 80% → cosine decay to 10% of peak)

## Audited FineWeb-Edu Corpus (`metrics/data_manifest.json`)
- **Tokenizer**: `HuggingFaceTB/SmolLM2-135M` pinned @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (vocab `49,152`)
- **Source**: `HuggingFaceFW/fineweb-edu` (`sample/10BT`) pinned @ `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- **Deduplication**: Exact hash (`40,370` removed) + 128-perm 5-word shingle MinHash LSH (`17,026` verified near-duplicate pairs merged across `3,118,167` clusters)
- **Contamination Audit & Quarantine**: Document-boundary-aware exact span verification against val + sealed test; `49,360` verified 32-gram-overlapping train documents quarantined and shards regenerated
- **Final Splits**:
  - Train: **3,020,802,148 tokens** (`2,925,225` docs)
  - Validation: **5,000,450 tokens** (`4,953` docs)
  - Sealed Test: **5,000,816 tokens** (`4,913` docs)
  - Transfer: WikiText-103 (`Salesforce/wikitext`)

## Measured Results (NVIDIA RTX PRO 6000 Blackwell Server Edition)

### 1. Throughput Optimization (`metrics/benchmark_results.json`)
- Unlocked `torch.compile` on SM 12.0 (`varlen` FlashAttention, `0` graph breaks, `3` unique graphs across variable `T` and packed `cu_seqlens`):
  - **Looped 137M (`varlen`, compiled, BF16)**: **~119,550–122,400 tok/s** (~36% MFU, ~24.8 GB peak VRAM at `T=4`, **~7.0 hours for 3B tokens**) — **1.7× speedup** over eager `69,721 tok/s`
  - **Plain 14L (`varlen`, compiled, BF16)**: **~164,672 tok/s**

### 2. Paired 2×2 Screening (`400` updates = `26.2M` tokens, identical shards & depth order)
| Run | Peak LR | Reinjection | Val NLL `T=1` | Val NLL `T=2` | Val NLL `T=3` | Val NLL `T=4` | Val Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen_lr6e4_reinj1` (Winner)** | `6e-4` | **Yes** | **5.1277** | **5.1141** | **5.1129** | **5.1145** | **5.1173** |
| `screen_lr3e4_reinj1` | `3e-4` | Yes | 5.2579 | 5.2422 | 5.2410 | 5.2433 | 5.2461 |
| `screen_lr6e4_reinj0` | `6e-4` | No | 5.3237 | 5.2972 | 5.2961 | 5.3026 | 5.3049 |
| `screen_lr3e4_reinj0` | `3e-4` | No | 5.4270 | 5.4041 | 5.4031 | 5.4085 | 5.4107 |

### 3. 250M-Token Pilot (`pilot_looped_250m` Complete; `pilot_plain_445m` Running)
- **`pilot_looped_250m`** (`3,815` updates, `250.0M` tokens, checkpoints synced to private HF repo):
  - Step `3,500` (`229.4M` tokens) held-out validation across depths on identical `2.09M`-token subset:
    - **`T=1`**: NLL `3.6897` (PPL `40.03`)
    - **`T=2`**: NLL `3.6389` (PPL `38.05`, `-0.0508` nats)
    - **`T=3`**: NLL **`3.6312`** (PPL **`37.76`**, `-0.0585` nats)
    - **`T=4`**: NLL `3.6334` (PPL `37.84`, `-0.0563` nats)
- **`pilot_plain_445m`** (`looped=False`, FLOP-matched control): actively running (`step 1,259 / 6,790` @ `164.7k tok/s`).

## Live Monitoring & Interactive Dashboard
- Open `docs/index.html` locally (or via GitHub Pages) to inspect all interactive training/validation/screening charts.
- Inside MoLab, open [notebooks/looped_137m_molab.py](notebooks/looped_137m_molab.py) for the native 6-tab Marimo dashboard.
- Optional **Weights & Biases** logging is built directly into `looped137m/trainer.py` (enabled automatically whenever `WANDB_API_KEY` is set in `.env`).
