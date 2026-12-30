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

### 3. Completed 250M vs 445M Pilots (Full 4.99M Val + 301k WikiText-103 Targets)
Evaluated from frozen checkpoints on the **entire** held-out validation split (`4,990,619` targets) and WikiText-103 transfer split (`301,654` targets):

| Model & Budget | Updates | Tokens | Train FLOPs | Eval Depth | Full Val NLL (PPL) | WikiText-103 NLL (PPL) |
|---|---:|---:|---:|---:|---:|---:|
| **`pilot_looped_250m`** | 3,815 | 250.0M | 3.822×10¹⁷ | `T=1` | 3.6007 (36.63) | 4.3868 (80.38) |
| **`pilot_looped_250m`** | 3,815 | 250.0M | 3.822×10¹⁷ | `T=2` | 3.5530 (34.92) | 4.3315 (76.06) |
| **`pilot_looped_250m` (Best)** | 3,815 | 250.0M | 3.822×10¹⁷ | **`T=3`** | **3.5457 (34.66)** | **4.3225 (75.38)** |
| **`pilot_looped_250m`** | 3,815 | 250.0M | 3.822×10¹⁷ | `T=4` | 3.5479 (34.74) | 4.3249 (75.56) |
| **`pilot_looped_250m`** | 3,815 | 250.0M | 3.822×10¹⁷ | `T=6` / `T=8` | 3.5609 / 3.5757 | 4.3388 / 4.3559 |
| `pilot_plain_445m` (token-matched) | 3,814 | 250.0M | 2.135×10¹⁷ | `T=1` | 3.7007 (40.48) | 4.5474 (94.39) |
| `pilot_plain_445m` (FLOP-matched) | 6,790 | 445.0M | 3.801×10¹⁷ | `T=1` | **3.4153 (30.43)** | **4.1649 (64.38)** |

- **Token-matched**: Looped `T=3` outperforms Plain 14L by **-0.155 nats** (`-14.4%` Val PPL, `-20.1%` WikiText-103 PPL).
- **FLOP-matched**: Plain 14L (`445M` tokens) leads by `-0.130 nats` per training FLOP at 250M-token pilot scale.

### 4. Full 3B-Token Pretraining (`looped_137m_3b` — Running Live!)
- **Target**: `45,777` updates × `64` seqs × `1,024` tokens = **`3,000,041,472` positions** (~22 tokens/parameter)
- **Frozen Recipe**: `lr_peak=6e-4`, `use_reinjection=True`, `varlen` compiled BF16 (`mb=64`, `ce_chunk=4096`, `~105–120k tok/s`, **~7.9h total**), rolling verified HF checkpoints (`latest` + `best` + `final`), live W&B telemetry.

## Live Monitoring & Interactive Dashboard
- **Public Live Dashboard (GitHub Pages)**: https://harisundarrajendran.github.io/loopies/
- Inside MoLab, open [notebooks/looped_137m_molab.py](notebooks/looped_137m_molab.py) for the native 6-tab Marimo dashboard.
- Optional **Weights & Biases** logging is built directly into `looped137m/trainer.py` (enabled automatically whenever `WANDB_API_KEY` is set in `.env`).
