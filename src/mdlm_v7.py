"""MDLM v7 — the Lean-verified variant of MDLMBPEV4.

Law A (formal/MdlmLaws.lean, `posterior_indep`): with mask-only corruption the posterior over clean tokens does not
depend on the noise level, so the Bayes-optimal denoiser is the same function for every t. The v4 model spends ~31 % of
its parameters (29M config) on the t -> AdaLN path (time_embed MLP + per-block 4*d modulation). v7 drops that path when
`config.time_cond = False`: plain pre-norm blocks (RMSNorm, RoPE, SDPA, SwiGLU), same forward signature as v4 so the
trainers and samplers work unchanged (`t` is accepted and ignored). The freed budget is meant to be spent on depth:
for vocab 4096 / d 512 / d_ff 768, 12 layers without the time path = 28.85M params vs 8 layers with it = 28.86M.

Everything else (embedding tied to the output, RMSNorm, rotate-half RoPE, SwiGLU) is reused from mdlm_v4_optimized.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mdlm_v4_optimized import RMSNorm, MDLMConfig, precompute_rope, apply_rope


class MDLMConfigV7(MDLMConfig):
    """v4 config + `time_cond` (False = no timestep path, Law A)."""

    def __init__(self, *a, time_cond: bool = False, **kw):
        super().__init__(*a, **kw)
        self.time_cond = time_cond
        self.version = "v7"


class MDLMBlockV7(nn.Module):
    def __init__(self, config: MDLMConfigV7):
        super().__init__()
        d = config.d_model
        self.d_model, self.n_heads, self.head_dim = d, config.n_heads, d // config.n_heads
        self.dropout = config.dropout
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False); self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False); self.o_proj = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, config.d_ff, bias=False)
        self.w_up = nn.Linear(d, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, d, bias=False)
        self.time_cond = config.time_cond
        if self.time_cond:
            self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d, bias=True))

    def forward(self, x, t_emb, rope_cos, rope_sin):
        b, s, _ = x.shape
        if self.time_cond:
            sc, sh, fs, fh = self.ada_ln(t_emb).chunk(4, dim=-1)
            h = self.norm1(x) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        else:
            h = self.norm1(x)
        q = self.q_proj(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(apply_rope(q, rope_cos, rope_sin), apply_rope(k, rope_cos, rope_sin), v,
                                           dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, s, self.d_model))
        if self.time_cond:
            h = self.norm2(x) * (1.0 + fs.unsqueeze(1)) + fh.unsqueeze(1)
        else:
            h = self.norm2(x)
        return x + (F.silu(self.w_gate(h)) * self.w_up(h)) @ self.w_down.weight.T


class MDLMV7(nn.Module):
    """Same interface as MDLMBPEV4: forward(tokens, t, return_pre_proj=False) -> logits | hidden states."""

    def __init__(self, config: MDLMConfigV7, pad_id: int = 0, mask_id: int = 1):
        super().__init__()
        self.config, self.pad_id, self.mask_id = config, pad_id, mask_id
        d = config.d_model
        self.token_emb = nn.Embedding(config.vocab_size, d, padding_idx=pad_id)
        if config.time_cond:
            self.time_embed = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([MDLMBlockV7(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(d)
        cos, sin = precompute_rope(d // config.n_heads, config.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def _t_emb(self, t):
        d = self.config.d_model
        half = d // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        ang = t[:, None].float() * freqs[None]
        return self.time_embed(torch.cat([ang.cos(), ang.sin()], dim=-1))

    def forward(self, tokens, t=None, return_pre_proj=False):
        x = self.token_emb(tokens)
        t_emb = self._t_emb(t) if self.config.time_cond else None
        for blk in self.blocks:
            x = blk(x, t_emb, self.rope_cos, self.rope_sin)
        h = self.norm_f(x)
        if return_pre_proj:
            return h
        return F.linear(h, self.token_emb.weight)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def count_params(vocab=4096, d=512, d_ff=768, n_layers=8, time_cond=True):
    """Param count of the v7 architecture (for budget matching)."""
    cfg = MDLMConfigV7(vocab_size=vocab, d_model=d, n_heads=d // 64, n_layers=n_layers, max_seq_len=256, d_ff=d_ff,
                       dropout=0.0, time_cond=time_cond)
    return MDLMV7(cfg).num_params()


if __name__ == "__main__":
    for nl, tc in [(8, True), (12, False), (11, False), (13, False)]:
        n = count_params(n_layers=nl, time_cond=tc)
        print(f"v7 layers={nl} time_cond={tc}: {n:,} params ({n/1e6:.2f}M)")
    cfg = MDLMConfigV7(vocab_size=4096, d_model=512, n_heads=8, n_layers=12, max_seq_len=256, d_ff=768, dropout=0.0)
    m = MDLMV7(cfg).cuda()
    tok = torch.randint(5, 4096, (2, 256), device="cuda")
    out = m(tok, torch.rand(2, device="cuda"))
    hid = m(tok, torch.rand(2, device="cuda"), return_pre_proj=True)
    print("forward ok:", out.shape, hid.shape, "| config dict keys:", sorted(cfg.to_dict().keys()))
