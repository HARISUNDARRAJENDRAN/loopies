"""Mandatory integrity tests for Looped-137M (spec + Astra review).

Runnable via ``python3 -m pytest looped137m/tests/test_integrity.py`` or
directly (``python3 looped137m/tests/test_integrity.py``).  Fast on CPU with
small configs; long/full-size checks are limited to parameter counting.
CUDA paths activate automatically when a GPU is present (MoLab).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from looped137m.attention import packed_attention, select_attn_backend
from looped137m.config import ModelConfig, PackedBatch
from looped137m.dataloader import PackedDataLoader, PackedShardDataset, construct_packed_batch
from looped137m.data_prep import duplicate_recall_self_test, write_token_shards
from looped137m.losses import chunked_linear_cross_entropy
from looped137m.model import LoopedDecoderLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def small_config(**overrides) -> ModelConfig:
    """Fast CPU config preserving every architectural mechanism."""
    cfg = ModelConfig(
        vocab_size=256, d_model=64, n_heads=4, n_kv_heads=4, head_dim=16,
        ffn_dim=128, n_prelude=2, n_core=3, n_coda=2, max_seq_len=128,
        attn_backend="sdpa_dense", use_liger_ce=False,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def make_batch(rows_tokens, eos_id, device="cpu", pad_token_id=None) -> PackedBatch:
    """Build a PackedBatch from per-row (tokens, [segment lengths]) pairs."""
    toks, docs, poss = [], [], []
    for tokens, seg_lens in rows_tokens:
        assert sum(seg_lens) == len(tokens)
        doc = np.zeros(len(tokens), dtype=np.int64)
        pos = np.zeros(len(tokens), dtype=np.int64)
        idx = 0
        for sid, ln in enumerate(seg_lens):
            doc[idx:idx + ln] = sid
            pos[idx:idx + ln] = np.arange(ln)
            idx += ln
        toks.append(np.asarray(tokens, dtype=np.int64))
        docs.append(doc)
        poss.append(pos)
    batch = construct_packed_batch(
        np.stack(toks), np.stack(docs), np.stack(poss), eos_id, pad_token_id=pad_token_id
    )
    return batch.to(device) if str(device) != "cpu" else batch


# 1. Exact parameter counts -------------------------------------------------

def _count_total(cfg) -> int:
    try:
        with torch.device("meta"):
            return LoopedDecoderLM(cfg).count_parameters()["total"]
    except Exception:
        model = LoopedDecoderLM(cfg)
        total = model.count_parameters()["total"]
        del model
        return total


def test_parameter_counts():
    assert _count_total(ModelConfig()) == 136_861_440
    assert 136_861_440 - _count_total(ModelConfig(n_kv_heads=4)) == 11_010_048
    assert _count_total(ModelConfig(n_kv_heads=4, ffn_dim=2400)) == 137_205_504


# 2. Hand-verified label shift ----------------------------------------------

def test_label_shift_hand_verified():
    A, B, C, EOS, D, E, PAD = 10, 11, 12, 2, 13, 14, 0
    torch.manual_seed(0)
    model = LoopedDecoderLM(small_config()).eval()
    batch = make_batch(
        [([A, B, C, EOS, D, E, EOS, PAD], [4, 3, 1])], eos_id=EOS
    )
    assert batch.targets[0].tolist() == [B, C, EOS, -100, E, EOS, -100, -100]
    assert batch.positions[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 0]
    assert batch.valid_targets == 5
    with torch.no_grad():
        loss_sum, _ = model.forward_loss(batch, num_passes=2)
        logits = model.forward_logits(
            batch.tokens, batch.positions, batch.cu_seqlens, batch.doc_ids, num_passes=2
        )
        manual = F.cross_entropy(
            logits.float().view(-1, logits.shape[-1]),
            batch.targets.view(-1), ignore_index=-100, reduction="sum",
        )
    assert torch.allclose(loss_sum, manual, rtol=1e-4, atol=1e-4), (loss_sum, manual)


# 3. Causal suffix isolation at every depth ---------------------------------

def test_causal_suffix_isolation():
    torch.manual_seed(1)
    model = LoopedDecoderLM(small_config()).eval()
    S = 32
    tokens = torch.randint(3, 200, (1, S))
    pos = torch.arange(S).unsqueeze(0)
    doc = torch.zeros(1, S, dtype=torch.int32)
    cu = torch.tensor([0, S], dtype=torch.int32)
    for T in (1, 2, 3, 4, 8):
        with torch.no_grad():
            base = model.forward_logits(tokens, pos, cu, doc, num_passes=T)
            changed = tokens.clone()
            changed[0, 20:] = (changed[0, 20:] + 37) % 200 + 3
            mut = model.forward_logits(changed, pos, cu, doc, num_passes=T)
        assert torch.allclose(base[0, :20], mut[0, :20], atol=1e-5), f"T={T} suffix leak"


# 4. Packed-neighbor isolation ----------------------------------------------

def test_packed_neighbor_isolation():
    torch.manual_seed(2)
    model = LoopedDecoderLM(small_config()).eval()
    doc_a = [20, 21, 22, 23, 24, 25, 26, 2]
    doc_b = [40, 41, 42, 43, 2]
    for T in (1, 2, 4, 8):
        b1 = make_batch([(doc_a + doc_b, [len(doc_a), len(doc_b)])], eos_id=2)
        with torch.no_grad():
            l1 = model.forward_logits(b1.tokens, b1.positions, b1.cu_seqlens, b1.doc_ids, num_passes=T)
            doc_b2 = [45, 46, 47, 48, 2]
            b2 = make_batch([(doc_a + doc_b2, [len(doc_a), len(doc_b)])], eos_id=2)
            l2 = model.forward_logits(b2.tokens, b2.positions, b2.cu_seqlens, b2.doc_ids, num_passes=T)
            doc_a2 = [60, 61, 62, 63, 64, 65, 66, 2]
            b3 = make_batch([(doc_a2 + doc_b, [len(doc_a), len(doc_b)])], eos_id=2)
            l3 = model.forward_logits(b3.tokens, b3.positions, b3.cu_seqlens, b3.doc_ids, num_passes=T)
        na = len(doc_a)
        assert torch.allclose(l1[0, :na], l2[0, :na], atol=1e-5), f"T={T} B->A leak"
        assert torch.allclose(l1[0, na:], l3[0, na:], atol=1e-5), f"T={T} A->B leak"


# 5. Loss denominator & padding invariance -----------------------------------

def test_padding_invariance():
    torch.manual_seed(3)
    model = LoopedDecoderLM(small_config()).eval()
    real_row = ([20, 21, 22, 2, 30, 31, 32, 2], [4, 4])
    pad_row = ([0, 0, 0, 0, 0, 0, 0, 0], [8])
    b_real = make_batch([real_row], eos_id=2)
    b_padded = make_batch([real_row, pad_row], eos_id=2, pad_token_id=0)
    # Padding row contributes zero supervised targets by construction.
    assert b_padded.valid_targets == b_real.valid_targets
    with torch.no_grad():
        s1, _ = model.forward_loss(b_real, num_passes=2)
        s2, _ = model.forward_loss(b_padded, num_passes=2)
    assert torch.allclose(s1, s2, rtol=1e-4, atol=1e-4), (s1, s2)
    assert abs(float(s1) / b_real.valid_targets - float(s2) / b_padded.valid_targets) < 1e-4


# 6. Gradient accumulation with unequal valid counts -------------------------

def test_grad_accum_equivalence():
    torch.manual_seed(4)
    cfg = small_config()
    rows = [
        ([20, 21, 22, 2, 30, 31, 2, 0], [4, 3, 1]),   # 5 valid
        ([40, 41, 2, 50, 51, 52, 53, 2], [3, 5]),      # 6 valid
        ([60, 2, 70, 71, 72, 2, 80, 2], [2, 4, 2]),    # 5 valid
        ([90, 91, 92, 93, 94, 95, 96, 2], [8]),        # 7 valid
    ]
    full = make_batch(rows, eos_id=2)
    denom = full.valid_targets
    assert denom > 0

    m1 = LoopedDecoderLM(cfg)
    loss, _ = m1.forward_loss(full, num_passes=2)
    (loss / denom).backward()
    grads_full = {n: p.grad.clone() for n, p in m1.named_parameters()}

    torch.manual_seed(4)
    # Rebuild identical weights: re-seed + reconstruct, then copy state.
    m2 = LoopedDecoderLM(cfg)
    m2.load_state_dict(m1.state_dict())
    halves = [make_batch(rows[:2], eos_id=2), make_batch(rows[2:], eos_id=2)]
    assert halves[0].valid_targets != halves[1].valid_targets  # deliberately unequal
    for half in halves:
        lsum, _ = m2.forward_loss(half, num_passes=2)
        (lsum / denom).backward()
    for n, p in m2.named_parameters():
        assert p.grad is not None, n
        assert torch.allclose(p.grad, grads_full[n], rtol=1e-4, atol=1e-5), n


# 7. Chunked/fused linear CE vs FP32 reference -------------------------------

def test_chunked_ce_vs_reference():
    torch.manual_seed(5)
    V, D, N = 251, 48, 130
    hidden = torch.randn(N, D, requires_grad=True)
    weight = torch.randn(V, D, requires_grad=True)
    tokens_in = torch.randint(0, V, (N,))
    # Tied weight receives gradients from BOTH the output projection (inside
    # the loss) and this input embedding lookup on the same parameter.
    hidden_both = hidden + F.embedding(tokens_in, weight) * 0.1
    targets = torch.randint(0, V, (N,))
    targets[64:] = -100  # second chunk (size 64) is entirely ignored

    loss = chunked_linear_cross_entropy(hidden_both, weight, targets, chunk_size=64, use_liger=False)
    loss.backward()
    grad_h, grad_w = hidden.grad.clone(), weight.grad.clone()

    hidden2 = hidden.detach().clone().requires_grad_(True)
    weight2 = weight.detach().clone().requires_grad_(True)
    hb2 = hidden2 + F.embedding(tokens_in, weight2) * 0.1
    ref = F.cross_entropy(F.linear(hb2, weight2).float(), targets, ignore_index=-100, reduction="sum")
    ref.backward()
    assert math.isfinite(float(loss))
    assert torch.allclose(loss, ref, rtol=1e-4, atol=1e-4), (loss, ref)
    assert torch.allclose(grad_h, hidden2.grad, rtol=1e-4, atol=1e-5)
    assert torch.allclose(grad_w, weight2.grad, rtol=1e-3, atol=1e-4)
    # The all-ignored chunk contributes exact zeros to hidden grads there.
    assert torch.allclose(grad_h[64:], torch.zeros_like(grad_h[64:]), atol=1e-7)
    # Liger path (if installed) must agree; otherwise it must fall back cleanly.
    h3 = hidden.detach().clone().requires_grad_(True)
    w3 = weight.detach().clone().requires_grad_(True)
    loss_l = chunked_linear_cross_entropy(h3 + F.embedding(tokens_in, w3) * 0.1, w3, targets,
                                          chunk_size=64, use_liger=True)
    assert math.isfinite(float(loss_l))
    assert torch.allclose(loss_l, ref, rtol=1e-3, atol=1e-3)


# 8. Backend equivalence on uneven packed documents ---------------------------

def test_backend_equivalence():
    torch.manual_seed(6)
    B, S, H, Dh = 2, 24, 4, 64
    docs = [
        ([5, 6, 7, 2, 9, 10, 11, 12, 2, 15, 16, 2] + [20] * 12, [4, 5, 3, 12]),
        ([30, 31, 2, 35, 36, 37, 38, 39, 2] + [50] * 15, [3, 6, 15]),
    ]
    batch = make_batch(docs, eos_id=2).to(DEVICE)
    dtype = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    q_base = torch.randn(B, H, S, Dh, device=DEVICE, dtype=dtype)
    k_base = torch.randn(B, H, S, Dh, device=DEVICE, dtype=dtype)
    v_base = torch.randn(B, H, S, Dh, device=DEVICE, dtype=dtype)
    grad_out = torch.randn(B, H, S, Dh, device=DEVICE, dtype=dtype)

    q_ref = q_base.detach().clone().requires_grad_(True)
    k_ref = k_base.detach().clone().requires_grad_(True)
    v_ref = v_base.detach().clone().requires_grad_(True)
    ref = packed_attention(q_ref, k_ref, v_ref, backend="sdpa_dense", doc_ids=batch.doc_ids,
                           cu_seqlens=batch.cu_seqlens, max_seqlen=S)
    (ref * grad_out).float().sum().backward()

    for cand in ("varlen", "flash_varlen", "flex"):
        resolved = select_attn_backend(cand, DEVICE, dtype)
        if resolved != cand:
            continue  # backend unavailable on this device; probing fell back safely
        q_c = q_base.detach().clone().requires_grad_(True)
        k_c = k_base.detach().clone().requires_grad_(True)
        v_c = v_base.detach().clone().requires_grad_(True)
        out = packed_attention(q_c, k_c, v_c, backend=cand, doc_ids=batch.doc_ids,
                               cu_seqlens=batch.cu_seqlens, max_seqlen=S)
        (out * grad_out).float().sum().backward()
        atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-3
        assert torch.allclose(ref.float(), out.float(), rtol=rtol, atol=atol), f"forward mismatch: {cand}"
        assert torch.allclose(q_ref.grad.float(), q_c.grad.float(), rtol=rtol, atol=atol), f"dq mismatch: {cand}"
        assert torch.allclose(k_ref.grad.float(), k_c.grad.float(), rtol=rtol, atol=atol), f"dk mismatch: {cand}"
        assert torch.allclose(v_ref.grad.float(), v_c.grad.float(), rtol=rtol, atol=atol), f"dv mismatch: {cand}"
    # GQA shapes run on the reference backend too.
    kg = torch.randn(B, 2, S, Dh, device=DEVICE, dtype=dtype)
    out_g = packed_attention(q_base, kg, kg, backend="sdpa_dense", doc_ids=batch.doc_ids)
    assert out_g.shape == q_base.shape


# 9. Tiny-batch overfit --------------------------------------------------------

def test_tiny_batch_overfit():
    torch.manual_seed(7)
    cfg = small_config(vocab_size=128)
    model = LoopedDecoderLM(cfg)
    row = [10, 11, 12, 13, 2, 20, 21, 22, 2, 30, 31, 2]
    batch = make_batch([(row, [5, 4, 3])] * 4, eos_id=2)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3)
    losses = []
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss_sum, _ = model.forward_loss(batch, num_passes=2)
        loss = loss_sum / batch.valid_targets
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.5 * losses[0], losses
    # Generation smoke test: per-(layer, pass) KV cache stats are reported.
    gen, stats = model.generate(torch.tensor([[10, 11, 12]]), max_new_tokens=4,
                                num_passes=2, temperature=0.0, eos_token_id=None)
    assert gen.shape == (1, 7)
    assert stats["tokens_per_sec"] > 0 and stats["kv_cache_mb"] >= 0


# 10. DataLoader determinism + MinHash recall ---------------------------------

def test_dataloader_resume_and_minhash(tmp_path=None):
    recall = duplicate_recall_self_test()
    assert recall["exact_recall"] and recall["near_recall"] and recall["distinct_separated"], recall

    root = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    docs = []
    rng = np.random.default_rng(0)
    for d in range(40):
        n = int(rng.integers(20, 60))
        docs.append((rng.integers(3, 200, size=n).tolist() + [2]))
    write_token_shards(docs, root, "train", shard_tokens=100_000)
    ds = PackedShardDataset(root / "train", seq_len=32, eos_token_id=2)
    assert ds.num_rows >= 8
    l1 = PackedDataLoader(ds, batch_seqs=2, shuffle_seed=123)
    it = iter(l1)
    first = [next(it) for _ in range(3)]
    state = l1.state_dict()
    expected_next = next(it)
    l2 = PackedDataLoader(ds, batch_seqs=2, shuffle_seed=999)
    l2.load_state_dict(state)
    got_next = next(iter(l2))
    assert torch.equal(expected_next.tokens, got_next.tokens)
    assert torch.equal(expected_next.targets, got_next.targets)
    assert torch.equal(expected_next.cu_seqlens, got_next.cu_seqlens)
    # get_batch_at replays exactly.
    replay = ds.get_batch_at(expected_next.shard_idx, expected_next.sample_offset, 2)
    assert torch.equal(replay.tokens, expected_next.tokens)


# 11. Generate greedy parity with forward_logits (vocab projection + KV cache) -

def test_generate_matches_forward_logits():
    torch.manual_seed(11)
    cfg = small_config(vocab_size=512, d_model=64)  # vocab >> d_model to catch missing LM head!
    model = LoopedDecoderLM(cfg).eval()
    prompt = torch.tensor([[10, 200, 350, 42]], dtype=torch.long)
    for depth in (1, 3):
        gen, stats = model.generate(prompt, max_new_tokens=4, num_passes=depth, temperature=0.0)
        # Verify step-by-step greedy match against full uncached forward_logits
        cur = prompt.clone()
        for step in range(4):
            logits = model.forward_logits(cur, num_passes=depth)
            expected = logits[:, -1].argmax(dim=-1, keepdim=True)
            assert int(gen[0, prompt.shape[1] + step]) == int(expected[0, 0]), (
                f"generate mismatch at depth={depth} step={step}"
            )
            cur = torch.cat([cur, expected], dim=1)
        assert stats["kv_cache_mb"] > 0


# 12. Prefetch bit-exact resume & fixed validation subset across depths --------

def test_prefetch_resume_and_fixed_val_subset(tmp_path=None):
    from looped137m.eval import evaluate_lm_depths
    from looped137m.trainer import Trainer
    from looped137m.config import TrainConfig

    root = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    rng = np.random.default_rng(12)
    docs = [(rng.integers(3, 120, size=int(rng.integers(25, 50))).tolist() + [2]) for _ in range(60)]
    write_token_shards(docs, root, "train", shard_tokens=100_000)
    write_token_shards(docs[:30], root, "val", shard_tokens=100_000)

    ds_tr = PackedShardDataset(root, split="train", seq_len=32, eos_token_id=2)
    l_pf = PackedDataLoader(ds_tr, batch_seqs=2, shuffle=True, shuffle_seed=77, prefetch=True)
    it = iter(l_pf)
    _ = next(it)
    _ = next(it)
    st = l_pf.state_dict()
    expected = next(it)
    it.close()

    l_res = PackedDataLoader(ds_tr, batch_seqs=2, shuffle=True, shuffle_seed=999, prefetch=False)
    l_res.load_state_dict(st)
    got = next(iter(l_res))
    assert torch.equal(expected.tokens, got.tokens), "prefetch state_dict skipped/shifted batches!"

    # Validation must score the IDENTICAL batches at every depth (and identical on repeated calls)
    ds_val = PackedShardDataset(root, split="val", seq_len=32, eos_token_id=2)
    val_loader = PackedDataLoader(ds_val, batch_seqs=2, shuffle=False, prefetch=False)
    cfg = small_config(vocab_size=128)
    model = LoopedDecoderLM(cfg).to(DEVICE).eval()
    r1 = evaluate_lm_depths(model, val_loader, depths=(1, 2, 1), max_batches=3, bf16=False, device=DEVICE)
    assert abs(r1[1]["total_nll"] - evaluate_lm_depths(model, val_loader, depths=(1,), max_batches=3, bf16=False, device=DEVICE)[1]["total_nll"]) < 1e-5
    assert r1[1]["total_scored_tokens"] == r1[2]["total_scored_tokens"]

    # Also verify Trainer.evaluate_depths uses identical tokens for all depths
    tcfg = TrainConfig(
        run_name="val_subset_test", output_dir=str(root / "runs"), upload_to_hf=False,
        global_batch_seqs=4, micro_batch_seqs=2, total_updates=4, bf16=False,
        compile_model=False, eval_batches=3, eval_depths=(1, 2, 3),
    )
    trainer = Trainer(model, cfg, tcfg, l_res, val_loader)
    ev = trainer.evaluate_depths(depths=(1, 2, 3), max_batches=3)
    assert ev["val_targets_T1"] == ev["val_targets_T2"] == ev["val_targets_T3"]


# 13. Checkpoint portability (submodule _orig_mod) & bit-exact Trainer resume --

def test_checkpoint_portability_and_exact_resume(tmp_path=None):
    from looped137m.checkpoint import CheckpointManager, strip_orig_mod_prefix, _adapt_keys_to_model
    from looped137m.config import TrainConfig
    from looped137m.trainer import Trainer

    root = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    # Verify nested _orig_mod key stripping & remapping
    fake_compiled = {"embed.weight": torch.zeros(2), "core._orig_mod.layers.0.norm1.weight": torch.ones(2)}
    stripped = strip_orig_mod_prefix(fake_compiled)
    assert "core.layers.0.norm1.weight" in stripped

    rng = np.random.default_rng(13)
    docs = [(rng.integers(3, 120, size=40).tolist() + [2]) for _ in range(50)]
    write_token_shards(docs, root / "data", "train", shard_tokens=100_000)
    write_token_shards(docs[:20], root / "data", "val", shard_tokens=100_000)

    def make_trainer(run_name: str):
        torch.manual_seed(101)
        cfg = small_config(vocab_size=128)
        m = LoopedDecoderLM(cfg)
        ds_tr = PackedShardDataset(root / "data", split="train", seq_len=32, eos_token_id=2)
        ds_va = PackedShardDataset(root / "data", split="val", seq_len=32, eos_token_id=2)
        tr_l = PackedDataLoader(ds_tr, batch_seqs=2, shuffle=True, shuffle_seed=55)
        va_l = PackedDataLoader(ds_va, batch_seqs=2, shuffle=False)
        tcfg = TrainConfig(
            run_name=run_name, output_dir=str(root / "runs"), upload_to_hf=False,
            global_batch_seqs=4, micro_batch_seqs=2, total_updates=6, warmup_min_steps=2,
            bf16=False, compile_model=False, eval_interval=0, checkpoint_interval=3,
            log_interval=1, diagnostics_interval=10,
        )
        return Trainer(m, cfg, tcfg, tr_l, va_l)

    # Continuous 6-step run
    t_full = make_trainer("full")
    t_full.train(max_steps=6)

    # Split 3-step -> save -> fresh trainer resume -> 3-step run
    t_part = make_trainer("part")
    t_part.train(max_steps=3)
    ckpt_path = root / "runs" / "part" / "checkpoints" / "step-3"
    assert ckpt_path.exists()
    t_res = make_trainer("resumed")
    t_res.resume_from_checkpoint(ckpt_path)
    t_res.train(max_steps=3)

    for (k1, v1), (k2, v2) in zip(t_full.model.state_dict().items(), t_res.model.state_dict().items()):
        assert k1 == k2 and torch.allclose(v1, v2, atol=1e-6), f"resume drift in {k1}"
    assert t_full.tokens_seen == t_res.tokens_seen
    assert t_full.step == t_res.step == 6


# 14. Contamination audit exact verification + real quarantine -----------------

def test_contamination_audit_and_quarantine(tmp_path=None):
    from looped137m.data_prep import contamination_audit

    root = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    shared = list(range(100, 140)) + [2]  # 40-token span shared with val
    clean1 = list(range(200, 240)) + [2]
    clean2 = list(range(300, 340)) + [2]
    write_token_shards([clean1, shared, clean2], root, "train", shard_tokens=100_000)
    write_token_shards([shared], root, "val", shard_tokens=100_000)
    write_token_shards([list(range(400, 440)) + [2]], root, "test", shard_tokens=100_000)

    rep1 = contamination_audit(root, ngrams=(13, 32), quarantine=False)
    assert rep1["contaminated_docs"] == 1 and not rep1["quarantined"], rep1

    rep2 = contamination_audit(root, ngrams=(13, 32), quarantine=True)
    assert rep2["quarantined"] and rep2["quarantined_docs_removed"] == 1, rep2

    # Re-auditing after quarantine MUST find 0 contaminated docs!
    rep3 = contamination_audit(root, ngrams=(13, 32), quarantine=False)
    assert rep3["contaminated_docs"] == 0 and rep3["train_docs"] == 2, rep3


ALL_TESTS = [
    test_parameter_counts,
    test_label_shift_hand_verified,
    test_causal_suffix_isolation,
    test_packed_neighbor_isolation,
    test_padding_invariance,
    test_grad_accum_equivalence,
    test_chunked_ce_vs_reference,
    test_backend_equivalence,
    test_tiny_batch_overfit,
    test_dataloader_resume_and_minhash,
    test_generate_matches_forward_logits,
    test_prefetch_resume_and_fixed_val_subset,
    test_checkpoint_portability_and_exact_resume,
    test_contamination_audit_and_quarantine,
]

if __name__ == "__main__":
    failures = 0
    for fn in ALL_TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"{len(ALL_TESTS) - failures}/{len(ALL_TESTS)} passed")
    sys.exit(1 if failures else 0)
