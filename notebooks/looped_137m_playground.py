import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium", app_title="Looped-137M Playground (Stage-2 3.5B SWA)")


@app.cell
def _():
    import os
    import pathlib
    import sys
    import time
    import json
    import marimo as mo
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    mo.md(
        """
        # Looped-137M Interactive Playground
        **136.86M-parameter recurrent-depth transformer** (`2 Prelude -> 10 Recurrent Core (T=1..16) -> 2 Coda`),
        trained purely in the causal-LM pretraining domain (`3.500B` tokens + 5-checkpoint FP32 SWA).
        > Note: This is a **pure base language model** (no SFT/chat tuning), so it works best with **continuation-style prompts** (e.g., *"Black holes form when..."*, *"def binary_search(arr, target):"*).
        """
    )
    return F, AutoTokenizer, hf_hub_download, json, mo, os, pathlib, snapshot_download, sys, time, torch


@app.cell
def _(mo, os):
    hf_token_input = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        label="HF Token (leave blank if already set in env / ~/.cache/huggingface/token)",
        kind="password",
        full_width=True,
    )
    ckpt_choice = mo.ui.dropdown(
        options={
            "Stage-2 3.5B SWA (Winner)": "checkpoints/looped_137m_3b_stage2_500m/swa",
            "Stage-2 3.5B Final (step 53,407)": "checkpoints/looped_137m_3b_stage2_500m/final",
            "Stage-1 3.0B Baseline (step 45,777)": "checkpoints/looped_137m_3b/final",
        },
        value="Stage-2 3.5B SWA (Winner)",
        label="Checkpoint",
    )
    mo.vstack([ckpt_choice, hf_token_input])
    return ckpt_choice, hf_token_input


@app.cell
def _(AutoTokenizer, ckpt_choice, hf_token_input, json, mo, os, pathlib, snapshot_download, sys, torch):
    REPO_ID = "Harisundar/looped-137m-pretrain"
    token = hf_token_input.value.strip() or os.environ.get("HF_TOKEN") or None
    cache_dir = pathlib.Path("/tmp/looped137m_playground")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Download model code + chosen checkpoint from HF
    ckpt_rel = ckpt_choice.value
    snapshot_download(
        REPO_ID,
        repo_type="model",
        token=token,
        allow_patterns=[f"{ckpt_rel}/model_state.pt", f"{ckpt_rel}/config.json", f"{ckpt_rel}/code/*"],
        local_dir=str(cache_dir),
    )

    code_pkg = cache_dir / "looped137m"
    code_pkg.mkdir(exist_ok=True)
    (code_pkg / "__init__.py").touch()
    src_code = cache_dir / ckpt_rel / "code"
    if src_code.exists():
        for f in src_code.glob("*.py"):
            (code_pkg / f.name).write_bytes(f.read_bytes())
    if str(cache_dir) not in sys.path:
        sys.path.insert(0, str(cache_dir))

    from looped137m.config import ModelConfig
    from looped137m.model import LoopedDecoderLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_blob = json.loads((cache_dir / ckpt_rel / "config.json").read_text())
    mcfg = ModelConfig(**cfg_blob["model_config"])
    if device == "cpu":
        mcfg.attn_backend = "sdpa_dense"

    model = LoopedDecoderLM(mcfg)
    raw = torch.load(cache_dir / ckpt_rel / "model_state.pt", map_location="cpu", weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    clean = {".".join(p for p in k.split(".") if p != "_orig_mod"): v for k, v in sd.items()}
    model.load_state_dict(clean, strict=True)
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M",
        revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    )
    mo.callout(
        f"Loaded **{ckpt_choice.selected_key}** (`step={cfg_blob.get('step')}`, `{sum(p.numel() for p in model.parameters()):,}` params) on **{device.upper()}**.",
        kind="success",
    )
    return device, model, tok


@app.cell
def _(mo):
    presets = {
        "Black holes (science)": "Black holes form when massive stars collapse at the end of their lives. Inside the event horizon,",
        "Rayleigh scattering": "The sky appears blue during the day because of a phenomenon called Rayleigh scattering, in which",
        "Gutenberg printing press": "When Johannes Gutenberg invented the movable-type printing press in the 15th century, it transformed Europe by",
        "Python binary_search": "def binary_search(arr, target):\n    \"\"\"Return index of target in sorted list arr, or -1.\"\"\"\n    low, high = 0, len(arr) - 1\n    while low <= high:\n",
        "Coastal lighthouse story": "At the edge of the quiet coastal village stood an old lighthouse that hadn't been lit in forty years. One stormy night,",
        "Pythagorean theorem": "The Pythagorean theorem states that in any right triangle, the square of the hypotenuse equals",
    }
    preset = mo.ui.dropdown(options=presets, value="Black holes (science)", label="Quick preset")
    return preset, presets


@app.cell
def _(mo, preset):
    prompt_box = mo.ui.text_area(value=preset.value, label="Prompt (base-model continuation)", rows=4, full_width=True)
    depth_t = mo.ui.slider(1, 16, value=3, step=1, label="Recurrent Depth T (optimal = 3)")
    max_tokens = mo.ui.slider(16, 256, value=80, step=8, label="Max new tokens")
    temperature = mo.ui.slider(0.0, 1.2, value=0.65, step=0.05, label="Temperature (0 = greedy)")
    top_p = mo.ui.slider(0.5, 1.0, value=0.90, step=0.05, label="Top-p")
    rep_penalty = mo.ui.slider(1.0, 1.4, value=1.15, step=0.05, label="Repetition penalty")
    compare_t1 = mo.ui.checkbox(value=True, label="Compare side-by-side with T=1")
    run_btn = mo.ui.run_button(label="Generate")

    mo.vstack([
        preset,
        prompt_box,
        mo.hstack([depth_t, max_tokens, temperature], justify="start"),
        mo.hstack([top_p, rep_penalty, compare_t1, run_btn], justify="start"),
    ])
    return compare_t1, depth_t, max_tokens, prompt_box, rep_penalty, run_btn, temperature, top_p


@app.cell
def _(F, compare_t1, depth_t, device, max_tokens, mo, model, prompt_box, rep_penalty, run_btn, temperature, time, tok, top_p, torch):
    mo.stop(not run_btn.value and not prompt_box.value.strip())

    @torch.no_grad()
    def generate_text(prompt: str, T: int):
        g = torch.Generator(device=device).manual_seed(42)
        ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        L = x.shape[1]
        kv_cache = {}
        out = list(ids)
        t0 = time.perf_counter()

        def pick(logits):
            rp = float(rep_penalty.value)
            if rp > 1.0:
                for tid in set(out[-64:]):
                    logits[tid] = logits[tid] / rp if logits[tid] > 0 else logits[tid] * rp
            temp = float(temperature.value)
            if temp <= 0.0:
                return int(logits.argmax().item())
            probs = F.softmax(logits / temp, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            csum = torch.cumsum(sp, dim=-1)
            sp[(csum - sp) > float(top_p.value)] = 0.0
            sp = sp / sp.sum()
            return int(si[torch.multinomial(sp, 1, generator=g)].item())

        pos = torch.arange(L, device=device).unsqueeze(0)
        doc = torch.zeros(1, L, device=device, dtype=torch.int32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            hidden, _ = model._run(x, pos, None, doc, T, 1024, kv_cache=kv_cache, return_diagnostics=False)
            logits = F.linear(hidden[:, -1], model.embed.weight)[0].float()
        probs0 = F.softmax(logits, dim=-1)
        tp, ti = torch.topk(probs0, 6)
        first_top5 = [(tok.decode([int(i)]), round(float(p) * 100, 2)) for p, i in zip(tp.tolist(), ti.tolist())]
        nxt = pick(logits)

        n_max = int(max_tokens.value)
        for step_i in range(n_max):
            if nxt == tok.eos_token_id:
                break
            out.append(nxt)
            if step_i == n_max - 1:
                break
            p1 = torch.full((1, 1), L + step_i, device=device, dtype=torch.long)
            d1 = torch.zeros(1, 1, device=device, dtype=torch.int32)
            t1 = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                hidden, _ = model._run(t1, p1, None, d1, T, 1024, kv_cache=kv_cache, return_diagnostics=False)
                logits = F.linear(hidden[:, -1], model.embed.weight)[0].float()
            nxt = pick(logits)
        dt = time.perf_counter() - t0
        n_gen = len(out) - len(ids)
        return tok.decode(out[len(ids):]), n_gen / max(1e-6, dt), first_top5

    prompt = prompt_box.value
    T_sel = int(depth_t.value)
    gen_sel, tps_sel, top5_sel = generate_text(prompt, T_sel)

    cards = [
        mo.md(
            f"### Output at `T={T_sel}` ({tps_sel:.1f} tok/s)\n"
            f"**Top next-token predictions:** "
            + ", ".join(f"`{t}` ({p:.1f}%)" for t, p in (top5_sel or []))
            + f"\n\n---\n{prompt}**{gen_sel}**"
        )
    ]
    if compare_t1.value and T_sel != 1:
        gen_t1, tps_t1, top5_t1 = generate_text(prompt, 1)
        cards.insert(
            0,
            mo.md(
                f"### Output at `T=1` ({tps_t1:.1f} tok/s)\n"
                f"**Top next-token predictions:** "
                + ", ".join(f"`{t}` ({p:.1f}%)" for t, p in (top5_t1 or []))
                + f"\n\n---\n{prompt}**{gen_t1}**"
            ),
        )
    mo.hstack(cards, widths="equal", gap=2)
    return


if __name__ == "__main__":
    app.run()
