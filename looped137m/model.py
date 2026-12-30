"""Looped (recurrent-depth) decoder language model — Looped-137M.

Architecture (from Looped-137M-Pretraining.docx):

* vocab 49,152, d_model 768, 12 query heads, 12 KV heads (MHA) or 4 (GQA),
  head_dim 64, SwiGLU 768 -> 2048 -> 768 (bias-free), zero dropout,
  pre-RMSNorm (eps 1e-6), RoPE (theta 10000) on segment-local ``positions``
  with a precomputed cos/sin cache, tied input/output embeddings.
* 14 distinct layers: 2 Prelude -> 10 Core -> 2 Coda, final RMSNorm.
  Default parameter count is exactly 136,861,440.
* Recurrence: ``h0 = prelude(x)``; pass 1 ``h = core(h0)``; pass ``t >= 2``
  ``h = core((h + h0) / sqrt(2))`` (or ``h = core(h)`` without reinjection);
  ``out = final_norm(coda(h))``.  Loss is applied only after the final pass.
  ``config.looped=False`` forces a single pass (plain 14-layer baseline).
* Initialization: Normal(0, 0.02); ``o_proj``/``down_proj`` scaled by
  ``1/sqrt(config.residual_scale_depth)`` (1/sqrt(88)); RMSNorm gains 1.0.
* Generation keeps separate KV-cache entries per ``(layer_idx, pass_idx)``;
  changing depth therefore never reuses a cache entry from another pass.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped137m.attention import (
    apply_rope,
    build_block_mask,
    kv_cache_bytes,
    packed_attention,
    select_attn_backend,
)
from looped137m.config import ModelConfig, PackedBatch
from looped137m.losses import chunked_linear_cross_entropy

INV_SQRT_2 = 1.0 / math.sqrt(2.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + self.eps) * self.weight.float()
        return y.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        d = config.d_model
        self.q_proj = nn.Linear(d, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(d, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(d, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        backend: str,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: int = 1024,
        doc_ids: Optional[torch.Tensor] = None,
        block_mask=None,
        kv_cache: Optional[dict] = None,
        layer_idx: int = 0,
        pass_idx: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        qh = q.permute(0, 2, 1, 3).contiguous()
        kh = k.permute(0, 2, 1, 3).contiguous()
        vh = v.permute(0, 2, 1, 3).contiguous()
        out = packed_attention(
            qh, kh, vh,
            backend=backend,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            doc_ids=doc_ids,
            block_mask=block_mask,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            pass_idx=pass_idx,
            query_positions=positions,
            key_positions=positions,
        )
        out = out.permute(0, 2, 1, 3).reshape(B, S, self.n_heads * self.head_dim)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attn = Attention(config)
        self.norm2 = RMSNorm(config.d_model, config.rms_norm_eps)
        self.mlp = SwiGLU(config.d_model, config.ffn_dim)
        self._ckpt = bool(config.gradient_checkpointing)

    def _forward_impl(self, x, cos, sin, backend, cu_seqlens, max_seqlen, doc_ids, block_mask, kv_cache, pass_idx, positions):
        h = x + self.attn(
            self.norm1(x), cos, sin,
            backend=backend, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
            doc_ids=doc_ids, block_mask=block_mask, kv_cache=kv_cache,
            layer_idx=self.layer_idx, pass_idx=pass_idx, positions=positions,
        )
        return h + self.mlp(self.norm2(h))

    def forward(self, x, cos, sin, **kw) -> torch.Tensor:
        if (
            self._ckpt
            and self.training
            and torch.is_grad_enabled()
            and kw.get("kv_cache") is None
            and kw.get("block_mask") is None
        ):
            return torch.utils.checkpoint.checkpoint(
                lambda inp: self._forward_impl(
                    inp, cos, sin, kw.get("backend", "sdpa_dense"), kw.get("cu_seqlens"),
                    kw.get("max_seqlen", 1024), kw.get("doc_ids"), None, None,
                    kw.get("pass_idx", 0), kw.get("positions"),
                ),
                x,
                use_reentrant=False,
            )
        return self._forward_impl(
            x, cos, sin, kw.get("backend", "sdpa_dense"), kw.get("cu_seqlens"),
            kw.get("max_seqlen", 1024), kw.get("doc_ids"), kw.get("block_mask"),
            kw.get("kv_cache"), kw.get("pass_idx", 0), kw.get("positions"),
        )


class LayerStack(nn.Module):
    """A stack of distinct blocks run once (Prelude, one Core pass, or Coda)."""

    def __init__(self, config: ModelConfig, start_idx: int, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(config, start_idx + i) for i in range(n_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        backend: str = "sdpa_dense",
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: int = 1024,
        doc_ids: Optional[torch.Tensor] = None,
        block_mask=None,
        kv_cache: Optional[dict] = None,
        pass_idx: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(
                x, cos, sin,
                backend=backend, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                doc_ids=doc_ids, block_mask=block_mask, kv_cache=kv_cache,
                pass_idx=pass_idx, positions=positions,
            )
        return x


class LoopedDecoderLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        d = config.d_model

        self.embed = nn.Embedding(config.vocab_size, d)
        self.prelude = LayerStack(config, 0, config.n_prelude)
        self.core = LayerStack(config, config.n_prelude, config.n_core)
        self.coda = LayerStack(config, config.n_prelude + config.n_core, config.n_coda)
        self.final_norm = RMSNorm(d, config.rms_norm_eps)

        # Precomputed RoPE cos/sin cache (segment-local positions index it).
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(config.max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [S, Dh/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [S, Dh]
        self.register_buffer("rope_cos_cache", emb.cos(), persistent=False)
        self.register_buffer("rope_sin_cache", emb.sin(), persistent=False)

        self._compiled = False
        self._backend_cache: Dict[Tuple[str, str], str] = {}
        self._init_weights()

    # ------------------------------------------------------------------ init
    def _init_weights(self) -> None:
        std = self.config.init_std
        scale = 1.0 / math.sqrt(float(self.config.residual_scale_depth))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = std * scale if (name.endswith("o_proj") or name.endswith("down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    # ------------------------------------------------------------- utilities
    def count_parameters(self) -> Dict[str, int]:
        def count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        emb = self.embed.weight.numel()
        pre, core, coda = count(self.prelude), count(self.core), count(self.coda)
        norm = count(self.final_norm)
        total = emb + pre + core + coda + norm  # tied lm_head adds 0 unique params
        return {
            "embedding": emb,
            "prelude": pre,
            "core": core,
            "coda": coda,
            "final_norm": norm,
            "lm_head_tied": 0,
            "total": total,
        }

    def _resolve_backend(self, device: torch.device, dtype: torch.dtype) -> str:
        # Under CUDA autocast, embedding output may still be FP32 while QKV
        # linear projections run in BF16/FP16 — probe the actual attention dtype.
        eff_dtype = dtype
        if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            eff_dtype = torch.get_autocast_dtype("cuda")
        key = (device.type, device.index, str(eff_dtype))
        if key not in self._backend_cache:
            self._backend_cache[key] = select_attn_backend(
                self.config.attn_backend, device, eff_dtype
            )
        return self._backend_cache[key]

    def _rope_cos_sin(self, positions: torch.Tensor, max_seqlen: Optional[int] = None):
        # Fast path: use known static upper bound (no GPU->CPU .max().item() sync!).
        cache_len = self.rope_cos_cache.shape[0]
        if max_seqlen is not None and max_seqlen <= cache_len:
            return self.rope_cos_cache[positions], self.rope_sin_cache[positions]
        max_pos = int(positions.max().item()) if positions.numel() else 0
        if max_pos < cache_len:
            return self.rope_cos_cache[positions], self.rope_sin_cache[positions]
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.float()
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def compile_modules(self, mode: str = "default"):
        """Compile Prelude, one Core pass and Coda independently.

        ``num_passes`` stays a Python loop outside the compiled regions, so a
        changing depth never triggers recompilation.  Only the ``cu_seqlens``
        segment-count dimension is marked dynamic before compiled calls.
        """
        for attr in ("prelude", "core", "coda"):
            mod = getattr(self, attr)
            if mod.__class__.__name__ == "OptimizedModule":
                continue
            setattr(self, attr, torch.compile(mod, mode=mode, dynamic=None))
        self._compiled = True
        return self

    # ----------------------------------------------------------------- core
    def _derive_segmentation(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor],
        doc_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ensure cu_seqlens and doc_ids represent identical document boundaries."""
        B, S = tokens.shape
        device = tokens.device
        if doc_ids is None and cu_seqlens is None:
            # Default: each row is one document (positions 0..S-1).
            doc_ids = torch.zeros((B, S), device=device, dtype=torch.int32)
            cu_seqlens = torch.arange(0, (B + 1) * S, S, device=device, dtype=torch.int32)
            return cu_seqlens, doc_ids
        if doc_ids is not None and cu_seqlens is None:
            # Derive exact segment starts from row starts + doc_id changes.
            new_seg = torch.ones((B, S), device=device, dtype=torch.bool)
            if S > 1:
                new_seg[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
            starts = torch.nonzero(new_seg.reshape(-1), as_tuple=False).flatten()
            cu_seqlens = torch.cat(
                [starts, torch.tensor([B * S], device=device, dtype=starts.dtype)]
            ).to(torch.int32)
            return cu_seqlens, doc_ids
        if doc_ids is None and cu_seqlens is not None:
            # Derive doc_ids from cu_seqlens segments.
            cu_cpu = cu_seqlens.to(torch.long)
            lengths = cu_cpu[1:] - cu_cpu[:-1]
            seg_flat = torch.repeat_interleave(
                torch.arange(lengths.numel(), device=device, dtype=torch.int32), lengths
            )
            doc_ids = seg_flat.view(B, S)
            return cu_seqlens, doc_ids
        return cu_seqlens, doc_ids

    def _run(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor],
        doc_ids: Optional[torch.Tensor],
        num_passes: int,
        max_seqlen: int,
        kv_cache: Optional[dict] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if not self.config.looped:
            num_passes = 1
        num_passes = max(1, int(num_passes))
        device = tokens.device
        x = self.embed(tokens)
        backend = "sdpa_dense" if kv_cache is not None else self._resolve_backend(device, x.dtype)
        if kv_cache is None:
            cu_seqlens, doc_ids = self._derive_segmentation(tokens, positions, cu_seqlens, doc_ids)

        block_mask = None
        if backend == "flex" and kv_cache is None:
            block_mask = build_block_mask(doc_ids, device=device)

        if self._compiled and cu_seqlens is not None and kv_cache is None:
            try:
                torch._dynamo.mark_dynamic(cu_seqlens, 0)
            except Exception:
                pass

        cos, sin = self._rope_cos_sin(positions, max_seqlen=max_seqlen if kv_cache is None else None)
        stack_kw = dict(
            backend=backend, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
            doc_ids=doc_ids, block_mask=block_mask, kv_cache=kv_cache,
            positions=positions,
        )

        # Avoid invoking compiled graphs with mutable Python dict kv_cache during generation.
        prelude_mod = getattr(self.prelude, "_orig_mod", self.prelude) if kv_cache is not None else self.prelude
        core_mod = getattr(self.core, "_orig_mod", self.core) if kv_cache is not None else self.core
        coda_mod = getattr(self.coda, "_orig_mod", self.coda) if kv_cache is not None else self.coda

        h0 = prelude_mod(x, cos, sin, pass_idx=0, **stack_kw)
        h = h0
        snapshots = []
        for t in range(num_passes):
            if t == 0:
                core_in = h
            elif self.config.use_reinjection:
                # Keep the recurrent state's dtype: a Python float scalar does
                # not promote BF16 -> FP32 (unlike a 0-dim FP32 tensor).
                core_in = (h + h0) * INV_SQRT_2
            else:
                core_in = h
            h = core_mod(core_in, cos, sin, pass_idx=t, **stack_kw)
            if return_diagnostics:
                snapshots.append(h.detach())
        out = coda_mod(h, cos, sin, pass_idx=0, **stack_kw)
        hidden = self.final_norm(out)

        diagnostics: Dict[str, Any] = {}
        if return_diagnostics:
            with torch.no_grad():
                def rms(t: torch.Tensor) -> float:
                    return float(t.float().pow(2).mean().sqrt().item())

                diagnostics["h0_norm"] = rms(h0.detach())
                diagnostics["h_norms"] = [rms(s) for s in snapshots]
                prev = h0.detach()
                deltas, coss = [], []
                h0f = h0.detach().float().reshape(-1)
                h0_norm = float(h0f.norm().item()) + 1e-8
                for s in snapshots:
                    sf = s.float()
                    deltas.append(float((sf - prev.float()).norm().item() / (float(prev.float().norm().item()) + 1e-8)))
                    coss.append(float((sf.reshape(-1) @ h0f).item() / (float(sf.norm().item()) * h0_norm + 1e-8)))
                    prev = s
                diagnostics["delta_norms"] = deltas
                diagnostics["cos_h_h0"] = coss
                diagnostics["act_rms"] = rms(hidden.detach())
                diagnostics["num_passes"] = num_passes
        return hidden, diagnostics

    # ------------------------------------------------------------- public API
    def forward_hidden(
        self,
        tokens: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        num_passes: Optional[int] = None,
        max_seqlen: int = 1024,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run embed->prelude->core(T)->coda->final_norm; return normed hidden."""
        B, S = tokens.shape
        if positions is None:
            positions = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S).contiguous()
        if num_passes is None:
            num_passes = 1
        return self._run(tokens, positions, cu_seqlens, doc_ids, num_passes, max_seqlen,
                         kv_cache=None, return_diagnostics=return_diagnostics)

    def forward_logits(
        self,
        tokens: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        num_passes: int = 1,
        max_seqlen: int = 1024,
    ) -> torch.Tensor:
        hidden, _ = self.forward_hidden(tokens, positions, cu_seqlens, doc_ids, num_passes, max_seqlen)
        return F.linear(hidden, self.embed.weight)

    def forward_loss(
        self,
        batch: PackedBatch,
        num_passes: int,
        return_diagnostics: bool = False,
        text_nll_exclude_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Return ``(loss_sum_fp32, diagnostics)`` for a packed microbatch.

        The loss is a summed (not averaged) FP32 NLL; dividing by the global
        valid-target count is the trainer's job.  Targets are used exactly as
        aligned by the dataloader — no additional shift is applied here.
        """
        hidden, diagnostics = self.forward_hidden(
            batch.tokens, batch.positions, batch.cu_seqlens, batch.doc_ids,
            num_passes=num_passes, max_seqlen=batch.max_seqlen,
            return_diagnostics=return_diagnostics,
        )
        B, S, D = hidden.shape
        flat_h = hidden.reshape(B * S, D)
        flat_t = batch.targets.reshape(B * S)
        loss_sum = chunked_linear_cross_entropy(
            flat_h,
            self.embed.weight,
            flat_t,
            chunk_size=self.config.ce_chunk_size,
            use_liger=self.config.use_liger_ce,
        )
        if text_nll_exclude_token_id is not None:
            with torch.no_grad():
                text_t = torch.where(
                    flat_t == int(text_nll_exclude_token_id),
                    torch.full_like(flat_t, -100),
                    flat_t,
                )
                text_loss_sum = chunked_linear_cross_entropy(
                    flat_h.detach(),
                    self.embed.weight.detach(),
                    text_t,
                    chunk_size=self.config.ce_chunk_size,
                    use_liger=False,
                )
                diagnostics = dict(diagnostics)
                diagnostics["text_nll_sum"] = float(text_loss_sum.detach().item())
        if return_diagnostics:
            diagnostics = dict(diagnostics)
            diagnostics["valid_targets"] = batch.valid_targets
            diagnostics["eos_targets"] = batch.eos_targets
            diagnostics["excluded_positions"] = batch.excluded_positions
            diagnostics["loss_sum"] = float(loss_sum.detach().item())
            diagnostics["loss_mean"] = (
                float(loss_sum.detach().item()) / batch.valid_targets if batch.valid_targets else 0.0
            )
        return loss_sum, diagnostics

    def forward(self, *args, **kwargs):
        """Dispatch: ``PackedBatch`` -> forward_loss, tensors -> forward_logits."""
        if args and isinstance(args[0], PackedBatch):
            num_passes = kwargs.pop("num_passes", args[1] if len(args) > 1 else 1)
            return_diagnostics = kwargs.pop("return_diagnostics", False)
            return self.forward_loss(args[0], num_passes, return_diagnostics)
        return self.forward_logits(*args, **kwargs)

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        num_passes: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Generate with separate KV-cache entries per (layer_idx, pass_idx).

        The prompt is treated as a single segment per row (positions are
        ``0..L-1``) and is recomputed from scratch for this ``num_passes``;
        caches are never shared across depths or passes.
        """
        was_training = self.training
        self.eval()
        try:
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            ids = input_ids.long()
            B, L = ids.shape
            device = ids.device
            kv_cache: dict = {}
            generated = ids.clone()
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            t0 = time.perf_counter()
            n_new = 0

            # Prefill: run the whole prompt, populating every (layer, pass).
            positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L).contiguous()
            doc_ids = torch.zeros(B, L, device=device, dtype=torch.int32)
            hidden, _ = self._run(ids, positions, None, doc_ids, num_passes, 1024,
                                  kv_cache=kv_cache, return_diagnostics=False)
            logits = F.linear(hidden[:, -1], self.embed.weight)
            next_tok = self._sample(logits, temperature, top_k)
            for step in range(max_new_tokens):
                tok = next_tok
                if eos_token_id is not None:
                    tok = torch.where(finished, torch.full_like(tok, int(eos_token_id)), tok)
                generated = torch.cat([generated, tok.unsqueeze(1)], dim=1)
                n_new += 1
                if eos_token_id is not None:
                    finished = finished | (tok == int(eos_token_id))
                    if bool(finished.all().item()):
                        break
                if step == max_new_tokens - 1:
                    break
                pos = torch.full((B, 1), L + step, device=device, dtype=torch.long)
                doc1 = torch.zeros(B, 1, device=device, dtype=torch.int32)
                hidden, _ = self._run(tok.unsqueeze(1), pos, None, doc1, num_passes, 1024,
                                      kv_cache=kv_cache, return_diagnostics=False)
                logits = F.linear(hidden[:, -1], self.embed.weight)
                next_tok = self._sample(logits, temperature, top_k)

            elapsed = max(time.perf_counter() - t0, 1e-9)
            total_new = n_new * B
            stats: Dict[str, Any] = {
                "tokens_per_sec": total_new / elapsed,
                "latency_ms_per_token": (elapsed * 1000.0) / max(total_new, 1),
                "kv_cache_mb": kv_cache_bytes(kv_cache) / 1e6,
                "generated_tokens": total_new,
                "num_passes": num_passes if self.config.looped else 1,
                "elapsed_s": elapsed,
            }
            return generated, stats
        finally:
            if was_training:
                self.train()

    def _sample(self, logits: torch.Tensor, temperature: float, top_k: Optional[int]) -> torch.Tensor:
        logits = logits.float()
        if temperature is None or temperature <= 0:
            return logits.argmax(dim=-1)
        logits = logits / float(temperature)
        if top_k is not None and top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1).squeeze(1)
