"""Inspect real-time base-model next-token predictions & depth dynamics (T=1..12) on step-45000."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

sys.path.insert(0, "/home/hxsundr/Desktop/loop_pretrain")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from looped137m.config import ModelConfig
from looped137m.model import LoopedDecoderLM

CKPT_DIR = pathlib.Path(
    "/home/hxsundr/molab-results-20261230/looped_137m_3b_step45000/checkpoints/looped_137m_3b/best"
)

PROMPTS = [
    ("science_fact", "Photosynthesis is the biological process by which green plants convert sunlight into"),
    ("physics", "According to Newton's second law of motion, the acceleration of an object depends on"),
    ("history", "The Industrial Revolution began in Great Britain in the late eighteenth century because"),
    ("math_step", "To solve the linear equation 3x + 7 = 22, we first subtract 7 from both sides to get"),
    ("code_py", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n <= 1:\n        return"),
    ("world_geo", "The capital city of France is Paris, while the capital city of Japan is"),
    ("multi_hop", "Alice handed the blue key to Bob. Bob placed the blue key inside the wooden box. Later, Carol opened the wooden box and found the"),
    ("long_ctx_list", "In a small town, there are four students: Mia studies biology, Liam studies chemistry, Noah studies physics, and Emma studies astronomy. When asked what Liam studies, the teacher answered that Liam studies"),
]


def strip_orig_mod(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        parts = [p for p in k.split(".") if p != "_orig_mod"]
        out[".".join(parts)] = v
    return out


def main() -> None:
    t0 = time.time()
    cfg_blob = json.loads((CKPT_DIR / "config.json").read_text())
    mcfg = ModelConfig(**cfg_blob["model_config"])
    mcfg.attn_backend = "sdpa_dense"  # CPU-compatible exact attention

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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded step={cfg_blob.get('step')} ({n_params:,} params) in {time.time()-t0:.1f}s")

    report = {"step": cfg_blob.get("step"), "prompts": []}

    with torch.no_grad():
        for name, prompt in PROMPTS:
            ids = tok.encode(prompt, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long)
            entry = {"name": name, "prompt": prompt, "n_prompt_tokens": len(ids), "depths": {}}

            # 1. Next-token top-5 distribution & hidden-state contraction across T=1,2,3,4,6,8,12
            for T in [1, 2, 3, 4, 6, 8, 12]:
                hidden, diag = model.forward_hidden(x, num_passes=T, return_diagnostics=True)
                logits = F.linear(hidden[:, -1], model.embed.weight)[0].float()
                probs = F.softmax(logits, dim=-1)
                ent = float(-(probs * (probs.clamp_min(1e-12).log())).sum().item())
                top_p, top_i = torch.topk(probs, 5)
                top5 = [
                    {"token": tok.decode([int(i)]), "id": int(i), "prob": round(float(p), 4)}
                    for p, i in zip(top_p.tolist(), top_i.tolist())
                ]
                d_info = {
                    "entropy": round(ent, 4),
                    "top5": top5,
                    "h_norms": [round(float(v), 3) for v in (diag.get("h_norms") or [])],
                    "delta_norms": [round(float(v), 4) for v in (diag.get("delta_norms") or [])],
                }
                # Greedy 32-token generation at T in {1, 3, 4, 8}
                if T in (1, 3, 4, 8):
                    gen, _gstats = model.generate(
                        x,
                        max_new_tokens=32,
                        num_passes=T,
                        temperature=0.0,
                        eos_token_id=tok.eos_token_id,
                    )
                    cont_ids = gen[0, len(ids):].tolist()
                    # Repetition metric: distinct 4-grams ratio
                    ngrams = [tuple(cont_ids[i:i+4]) for i in range(max(0, len(cont_ids) - 3))]
                    rep4 = 1.0 - (len(set(ngrams)) / len(ngrams)) if ngrams else 0.0
                    d_info["greedy_32"] = tok.decode(cont_ids)
                    d_info["rep4"] = round(rep4, 4)
                    d_info["hit_eos"] = tok.eos_token_id in cont_ids
                entry["depths"][str(T)] = d_info

            report["prompts"].append(entry)
            t1_top = entry["depths"]["1"]["top5"][0]
            t3_top = entry["depths"]["3"]["top5"][0]
            t8_top = entry["depths"]["8"]["top5"][0]
            print(
                f"[{name}] T=1:{t1_top['token']!r}({t1_top['prob']}) H={entry['depths']['1']['entropy']} | "
                f"T=3:{t3_top['token']!r}({t3_top['prob']}) H={entry['depths']['3']['entropy']} | "
                f"T=8:{t8_top['token']!r}({t8_top['prob']}) H={entry['depths']['8']['entropy']}"
            )
            print(f"   T=1 gen: {entry['depths']['1']['greedy_32'][:110]!r}")
            print(f"   T=3 gen: {entry['depths']['3']['greedy_32'][:110]!r}")
            print(f"   T=8 gen: {entry['depths']['8']['greedy_32'][:110]!r}")

    out_p = pathlib.Path("/home/hxsundr/Desktop/loop_pretrain/metrics/step45000_next_token_probe.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved probe to", out_p)


if __name__ == "__main__":
    main()
