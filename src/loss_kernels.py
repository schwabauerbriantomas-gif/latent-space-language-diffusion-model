"""Triton kernels for the MDLM training loss — Law B (formal/MdlmLaws.lean) made executable.

Law B (`expected_weight`, `second_moment`): the discrete-time NELBO estimator with k ~ U{1..T}, per-token mask
probability k/T and per-token weight T/k has E[w] = 1 and E[w^2] = H_T, i.e. Var[w] = H_T - 1 grows like log T.
Training with it is the *exact* bound; the repo's default (mean CE over masked tokens) is the lower-variance
biased surrogate. Both are implemented here with the same masking so they can be A/B'd at equal budget.

Kernels (Triton 3.x, RTX 3090):
  1. `mask_and_weight`   one pass over the [B, L] tokens: samples nothing (rand, k come from torch so the RNG stays
                         reproducible), writes masked tokens, the target mask and the per-token weight (T/k)·1{target}.
  2. `weighted_ce`       fused weighted cross-entropy over rows of logits [M, V] (online log-sum-exp, one pass),
                         autograd-aware: backward writes grad_logits = w_m · (softmax − onehot) in one pass.
                         PyTorch's eager path (log_softmax → gather → mul → sum → backward) touches the [M, V] buffer
                         ≥ 4 times; this touches it twice (fwd + bwd).
`python src/loss_kernels.py` validates both kernels against the eager reference (fp32) and benchmarks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mask_and_weight_kernel(tok_ptr, rand_ptr, k_ptr, prot_ptr, out_tok_ptr, out_tgt_ptr, out_w_ptr,
                            L, T, mask_pad_input: tl.constexpr, mask_id: tl.constexpr, pad_id: tl.constexpr,
                            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < L
    tok = tl.load(tok_ptr + row * L + offs, mask=m, other=pad_id)
    rnd = tl.load(rand_ptr + row * L + offs, mask=m, other=1.0)
    k = tl.load(k_ptr + row)
    prot = tl.load(prot_ptr + row * L + offs, mask=m, other=1)
    is_pad = tok == pad_id
    mp = (rnd < k.to(tl.float32) / T) & (prot == 0)
    if mask_pad_input:
        mp_in = mp | is_pad
        tgt = mp_in & (~is_pad)
    else:
        mp_in = mp
        tgt = mp
    out = tl.where(mp_in, mask_id, tok)
    tl.store(out_tok_ptr + row * L + offs, out, mask=m)
    tl.store(out_tgt_ptr + row * L + offs, tgt.to(tl.int8), mask=m)
    w = tl.where(tgt, T / k.to(tl.float32), 0.0)
    tl.store(out_w_ptr + row * L + offs, w, mask=m)


def mask_and_weight(tokens, rand, k, protect_mask, T, mask_id, pad_id, mask_pad_input):
    """tokens [B,L] long · rand [B,L] float · k [B] long (1..T) · protect_mask [B,L] bool (True = never masked).
    Returns (masked_tokens long, target_mask bool, weights float32 [B,L] = (T/k)·1{target})."""
    B, L = tokens.shape
    tok16 = tokens.to(torch.int32)
    masked = torch.empty_like(tok16)
    tgt = torch.empty((B, L), dtype=torch.int8, device=tokens.device)
    w = torch.empty((B, L), dtype=torch.float32, device=tokens.device)
    BLOCK = 512
    grid = (B, triton.cdiv(L, BLOCK))
    _mask_and_weight_kernel[grid](tok16, rand, k.to(torch.int32), protect_mask.to(torch.int8), masked, tgt, w,
                                  L, T, mask_pad_input, int(mask_id), int(pad_id), BLOCK=BLOCK, num_warps=4)
    return masked.long(), tgt.bool(), w


@triton.jit
def _wce_fwd_kernel(log_ptr, tgt_ptr, w_ptr, out_ptr, M, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    base = log_ptr + row.to(tl.int64) * V
    mx = -float("inf")
    s = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        x = tl.load(base + offs, mask=offs < V, other=-float("inf"))
        bmx = tl.max(x, 0)
        nmx = tl.maximum(mx, bmx)
        s = s * tl.exp(mx - nmx) + tl.sum(tl.exp(x - nmx), 0)
        mx = nmx
    lse = mx + tl.log(s)
    t = tl.load(tgt_ptr + row)
    w = tl.load(w_ptr + row)
    tl.atomic_add(out_ptr, w * (lse - tl.load(base + t)))


@triton.jit
def _wce_bwd_kernel(log_ptr, tgt_ptr, w_ptr, go_ptr, gout_ptr, M, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    base = log_ptr + row.to(tl.int64) * V
    mx = -float("inf")
    s = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        x = tl.load(base + offs, mask=offs < V, other=-float("inf"))
        nmx = tl.maximum(mx, tl.max(x, 0))
        s = s * tl.exp(mx - nmx) + tl.sum(tl.exp(x - nmx), 0)
        mx = nmx
    lse = mx + tl.log(s)
    t = tl.load(tgt_ptr + row)
    w = tl.load(w_ptr + row) * tl.load(go_ptr)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        m = offs < V
        x = tl.load(base + offs, mask=m, other=-float("inf"))
        g = w * (tl.exp(x - lse) - tl.where(offs == t, 1.0, 0.0))
        tl.store(gout_ptr + row.to(tl.int64) * V + offs, g, mask=m)


class FusedWeightedCE(torch.autograd.Function):
    """loss = Σ_m w_m · CE(logits_m, t_m)  (w_m already includes the normalisation)."""

    @staticmethod
    def forward(ctx, logits, targets, w):
        out = torch.zeros((), device=logits.device, dtype=torch.float32)
        M, V = logits.shape
        _wce_fwd_kernel[(M,)](logits, targets, w, out, M, V, BLOCK_V=2048, num_warps=16)
        ctx.save_for_backward(logits, targets, w)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        logits, targets, w = ctx.saved_tensors
        M, V = logits.shape
        g = torch.empty_like(logits)
        _wce_bwd_kernel[(M,)](logits, targets, w, grad_out, g, M, V, BLOCK_V=2048, num_warps=16)
        return g, None, None


def fused_weighted_ce(logits, targets, w):
    return FusedWeightedCE.apply(logits, targets, w)


# ─────────────────────────── reference (eager) + validation + benchmark ───────────────────────────

def ref_mask_and_weight(tokens, rand, k, protect_mask, T, mask_id, mask_pad_input):
    """Same as train_v5.mask_forward_loss masking, generalised to k/T with per-token weights."""
    mp = (rand < (k.float() / T)[:, None]) & ~protect_mask
    tgt = mp
    if mask_pad_input:
        mp = mp | (tokens == 0)
        tgt = mp & (tokens != 0)
    masked = torch.where(mp, mask_id, tokens)
    w = torch.where(tgt, (T / k.float())[:, None].expand_as(tokens).clone(), torch.zeros_like(tokens, dtype=torch.float32))
    return masked, tgt, w


def validate(device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    B, L, T, V, mask_id, pad_id = 8, 256, 1000, 4096, 1, 0
    tokens = torch.randint(0, V, (B, L), device=device, generator=g)
    tokens[:, -40:] = pad_id  # pad block
    tokens[:, 0] = 2  # a protected special
    rand = torch.rand(B, L, device=device, generator=g)
    k = torch.randint(1, T + 1, (B,), device=device, generator=g)
    prot = torch.isin(tokens, torch.tensor([pad_id, 2], device=device))
    rep = {}
    for mpi in (False, True):
        mt, tt, wt = mask_and_weight(tokens, rand, k, prot, T, mask_id, pad_id, mpi)
        mr, tr, wr = ref_mask_and_weight(tokens, rand, k, prot, T, mask_id, mpi)
        assert torch.equal(mt, mr), "masked tokens differ"
        assert torch.equal(tt, tr), "target mask differs"
        rep[f"mask(pad_input={mpi})"] = {"tokens_equal": True, "targets": int(tt.sum()),
                                         "w_maxabs_err": float((wt - wr).abs().max()),
                                         "mean_w_over_targets": float(wt[tt].mean()) if tt.any() else None}
        # mask-probability sanity (Law B, empirical): E[1{mask}] ≈ k/T
        emp = tt.float().sum(1) / (~prot).float().sum(1)  # empirical mask rate over the maskable tokens
        rep[f"mask(pad_input={mpi})"]["max|emp_mask_rate - k/T|"] = float((emp - k.float() / T).abs().max())
    # CE kernel
    for M in (1000, 4096, 8192):
        logits = torch.randn(M, V, device=device, generator=g, requires_grad=True)
        tgt = torch.randint(0, V, (M,), device=device, generator=g)
        w = torch.rand(M, device=device, generator=g) / M
        lf = fused_weighted_ce(logits, tgt, w)
        gf, = torch.autograd.grad(lf, logits)
        lr = (F.cross_entropy(logits, tgt, reduction="none") * w).sum()
        gr, = torch.autograd.grad(lr, logits)
        rep[f"ce(M={M})"] = {"loss_ref": float(lr), "loss_fused": float(lf),
                             "fwd_abs_err": float((lf - lr).abs()),
                             "bwd_maxabs_err": float((gf - gr).abs().max()),
                             "bwd_maxabs": float(gr.abs().max())}
    # big-row softmax stability: one dominant logit
    logits = torch.randn(64, V, device=device, generator=g) * 0.1
    logits[:, 7] = 60.0
    tgt = torch.full((64,), 7, device=device, dtype=torch.long)
    w = torch.ones(64, device=device) / 64
    lf = fused_weighted_ce(logits, tgt, w)
    rep["ce_dominant"] = {"loss_fused": float(lf), "loss_ref": float((F.cross_entropy(logits, tgt, reduction="none") * w).sum())}
    return rep


def benchmark(device="cuda", V=4096, iters=50):
    res = {}
    for M in (8192, 16384, 32768):
        logits = torch.randn(M, V, device=device) * 2
        tgt = torch.randint(0, V, (M,), device=device)
        w = torch.rand(M, device=device) / M
        base = logits.detach()
        def run(fn):
            for _ in range(5):
                x = base.requires_grad_(True); fn(x).backward()
            torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                x = base.requires_grad_(True); fn(x).backward()
            e.record(); torch.cuda.synchronize()
            return s.elapsed_time(e) / iters
        t_ref = run(lambda x: (F.cross_entropy(x, tgt, reduction="none") * w).sum())
        t_fus = run(lambda x: fused_weighted_ce(x, tgt, w))
        res[f"M={M}"] = {"eager_ms": t_ref, "fused_ms": t_fus, "speedup": t_ref / t_fus}
    return res


if __name__ == "__main__":
    import json, sys
    print(json.dumps(validate(), indent=1))
    if "--bench" in sys.argv:
        print(json.dumps(benchmark(), indent=1))
