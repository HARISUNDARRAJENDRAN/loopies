"""Fine-grained base-model next-token error diagnosis on held-out FineWeb-Edu val & WikiText-103."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

sys.path.insert(0, "/home/hxsundr/Desktop/loop_pretrain")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from looped137m.config import ModelConfig
from looped137m.dataloader import PackedDataLoader, PackedShardDataset
from looped137m.model import LoopedDecoderLM

CKPT_DIR = pathlib.Path(
    "/home/hxsundr/molab-results-20261230/looped_137m_3b_step45000/checkpoints/looped_137m_3b/best"
)
DATA_DIR = pathlib.Path("/home/hxsundr/molab-results-20261230/data_audit_local/data_audit")


def strip_orig_mod(sd: dict) -> dict:
    return {".".join(p for p in k.split(".") if p != "_orig_mod"): v for k, v in sd.items()}


def eval_split(model, loader, tok, depths, max_batches: int, label: str):
    out = {}
    eos_id = tok.eos_token_id
    # Collect fixed batches once so every depth sees bit-identical tokens
    loader.reset()
    batches = []
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        batches.append(b)

    # Precompute token categories from tokenizer vocab
    vocab_size = model.config.vocab_size
    is_digit_tok = np.zeros(vocab_size, dtype=bool)
    is_code_sym = np.zeros(vocab_size, dtype=bool)
    is_nl_space = np.zeros(vocab_size, dtype=bool)
    for tid in range(vocab_size):
        s = tok.decode([tid])
        if any(c.isdigit() for c in s):
            is_digit_tok[tid] = True
        if any(c in "{}[]()=<>+-*/_\\:;`#" for c in s):
            is_code_sym[tid] = True
        if s.strip() == "" and len(s) > 0:
            is_nl_space[tid] = True

    with torch.no_grad():
        for T in depths:
            tot_nll = 0.0
            tot_n = 0
            tot_top1 = 0
            tot_top5 = 0
            tot_ent = 0.0
            tot_maxp = 0.0
            # Buckets: position ranges, induction (repeated bigram in doc), digits, code_sym, eos, rare (id>15000)
            buckets = {
                "pos_0_63": [0.0, 0],
                "pos_64_255": [0.0, 0],
                "pos_256_511": [0.0, 0],
                "pos_512_1023": [0.0, 0],
                "in_ctx_repeat_tok": [0.0, 0],
                "in_ctx_new_tok": [0.0, 0],
                "digit_tok": [0.0, 0],
                "code_sym_tok": [0.0, 0],
                "eos_tok": [0.0, 0],
                "rare_id_gt15k": [0.0, 0],
            }
            h_norms_acc = []
            d_norms_acc = []

            for b in batches:
                hidden, diag = model.forward_hidden(
                    b.tokens, b.positions, b.cu_seqlens, b.doc_ids,
                    num_passes=T, max_seqlen=b.max_seqlen, return_diagnostics=True,
                )
                if diag.get("h_norms"):
                    h_norms_acc.append(diag["h_norms"])
                if diag.get("delta_norms"):
                    d_norms_acc.append(diag["delta_norms"])
                logits = F.linear(hidden, model.embed.weight).float()  # (B, S, V)
                B, S, V = logits.shape
                targets = b.targets  # (B, S), -100 masked
                valid = targets != -100

                nll = F.cross_entropy(
                    logits.reshape(-1, V), targets.reshape(-1), ignore_index=-100, reduction="none"
                ).reshape(B, S)
                probs = F.softmax(logits, dim=-1)
                maxp, pred1 = probs.max(dim=-1)
                top5 = logits.topk(5, dim=-1).indices
                hit5 = (top5 == targets.unsqueeze(-1)).any(dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

                vm = valid.numpy()
                nll_np = nll.numpy()
                pos_np = b.positions.numpy()
                tgt_np = targets.numpy()
                tok_np = b.tokens.numpy()
                doc_np = b.doc_ids.numpy()

                tot_nll += float(nll[valid].sum().item())
                tot_n += int(valid.sum().item())
                tot_top1 += int((pred1[valid] == targets[valid]).sum().item())
                tot_top5 += int(hit5[valid].sum().item())
                tot_ent += float(ent[valid].sum().item())
                tot_maxp += float(maxp[valid].sum().item())

                for bi in range(B):
                    seen_in_doc = set()
                    prev_doc = -1
                    for si in range(S):
                        d = int(doc_np[bi, si])
                        if d != prev_doc:
                            seen_in_doc = set()
                            prev_doc = d
                        seen_in_doc.add(int(tok_np[bi, si]))
                        if not vm[bi, si]:
                            continue
                        loss_v = float(nll_np[bi, si])
                        p_v = int(pos_np[bi, si])
                        t_v = int(tgt_np[bi, si])
                        if p_v < 64:
                            buckets["pos_0_63"][0] += loss_v; buckets["pos_0_63"][1] += 1
                        elif p_v < 256:
                            buckets["pos_64_255"][0] += loss_v; buckets["pos_64_255"][1] += 1
                        elif p_v < 512:
                            buckets["pos_256_511"][0] += loss_v; buckets["pos_256_511"][1] += 1
                        else:
                            buckets["pos_512_1023"][0] += loss_v; buckets["pos_512_1023"][1] += 1

                        if t_v in seen_in_doc:
                            buckets["in_ctx_repeat_tok"][0] += loss_v; buckets["in_ctx_repeat_tok"][1] += 1
                        else:
                            buckets["in_ctx_new_tok"][0] += loss_v; buckets["in_ctx_new_tok"][1] += 1
                        if t_v == eos_id:
                            buckets["eos_tok"][0] += loss_v; buckets["eos_tok"][1] += 1
                        if 0 <= t_v < vocab_size and is_digit_tok[t_v]:
                            buckets["digit_tok"][0] += loss_v; buckets["digit_tok"][1] += 1
                        if 0 <= t_v < vocab_size and is_code_sym[t_v]:
                            buckets["code_sym_tok"][0] += loss_v; buckets["code_sym_tok"][1] += 1
                        if t_v > 15000:
                            buckets["rare_id_gt15k"][0] += loss_v; buckets["rare_id_gt15k"][1] += 1

            mean_nll = tot_nll / max(1, tot_n)
            mean_h = np.mean(h_norms_acc, axis=0).tolist() if h_norms_acc else []
            mean_d = np.mean(d_norms_acc, axis=0).tolist() if d_norms_acc else []
            out[str(T)] = {
                "loss": round(mean_nll, 5),
                "ppl": round(math.exp(mean_nll), 3),
                "scored_tokens": tot_n,
                "top1_acc": round(tot_top1 / max(1, tot_n), 4),
                "top5_acc": round(tot_top5 / max(1, tot_n), 4),
                "mean_entropy": round(tot_ent / max(1, tot_n), 4),
                "mean_max_prob": round(tot_maxp / max(1, tot_n), 4),
                "calibration_gap_maxp_minus_top1": round((tot_maxp - tot_top1) / max(1, tot_n), 4),
                "h_norms_mean": [round(x, 3) for x in mean_h],
                "delta_norms_mean": [round(x, 4) for x in mean_d],
                "buckets": {
                    k: {"nll": round(v[0] / max(1, v[1]), 4), "count": v[1]}
                    for k, v in buckets.items()
                },
            }
            print(
                f"[{label}] T={T:2d} loss={mean_nll:.4f} ppl={math.exp(mean_nll):.2f} "
                f"top1={out[str(T)]['top1_acc']:.3f} top5={out[str(T)]['top5_acc']:.3f} "
                f"H={out[str(T)]['mean_entropy']:.3f} cal_gap={out[str(T)]['calibration_gap_maxp_minus_top1']:+.4f} "
                f"pos0_63={out[str(T)]['buckets']['pos_0_63']['nll']:.3f} "
                f"pos512={out[str(T)]['buckets']['pos_512_1023']['nll']:.3f} "
                f"repeat={out[str(T)]['buckets']['in_ctx_repeat_tok']['nll']:.3f} "
                f"new={out[str(T)]['buckets']['in_ctx_new_tok']['nll']:.3f}",
                flush=True,
            )
    return out


def main() -> None:
    t0 = time.time()
    cfg_blob = json.loads((CKPT_DIR / "config.json").read_text())
    mcfg = ModelConfig(**cfg_blob["model_config"])
    mcfg.attn_backend = "sdpa_dense"
    tok = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M",
        revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    )
    model = LoopedDecoderLM(mcfg)
    raw_sd = torch.load(CKPT_DIR / "model_state.pt", map_location="cpu", weights_only=True)
    if "model_state_dict" in raw_sd:
        raw_sd = raw_sd["model_state_dict"]
    model.load_state_dict(strip_orig_mod(raw_sd), strict=True)
    model.eval()

    eos_id = tok.eos_token_id
    val_ds = PackedShardDataset(DATA_DIR / "val", seq_len=1024, eos_token_id=eos_id)
    val_loader = PackedDataLoader(val_ds, batch_seqs=4, shuffle=False, shuffle_seed=0, prefetch=False)
    wt_ds = PackedShardDataset(DATA_DIR / "transfer/wikitext103/test", seq_len=1024, eos_token_id=eos_id)
    wt_loader = PackedDataLoader(wt_ds, batch_seqs=4, shuffle=False, shuffle_seed=0, prefetch=False)

    res = {
        "step": cfg_blob.get("step"),
        "val_16k": eval_split(model, val_loader, tok, [1, 2, 3, 4, 6, 8], max_batches=4, label="val_16k"),
        "wt103_16k": eval_split(model, wt_loader, tok, [1, 2, 3, 4, 6, 8], max_batches=4, label="wt103_16k"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = pathlib.Path("/home/hxsundr/Desktop/loop_pretrain/metrics/step45000_val_diagnosis.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved val diagnosis to", out_p)


if __name__ == "__main__":
    main()
