"""
sampler_v5 — corrected full-parallel sampler for MDLM v4/v5 checkpoints.

Differences vs sample_full_parallel_v4 (src/mdlm_v4_optimized.py), each one
toggleable so the A/B against the v4 sampler is exact:

  1. confidence = p(sampled token)  (MDLM, Sahoo et al. 2024, Sec. 4.1 /
     LLaDA): the committed token and the ranking statistic are the same
     random variable. v4 ranked by max-prob while committing a *different*
     (sampled) token.
     MEASURED on v4.1 (2026-11-27, eval/reports/gen_v41_C vs sab_v41_B, same seed,
     100 prompts, T0.7/64): sampled-confidence COLLAPSES into repetition on this
     under-trained checkpoint (rep-2 0.52 vs 0.08, distinct-2 0.48 vs 0.92, gen-PPL
     ratio 0.43 = judge-inflated by loops). v4's "inconsistency" (commit a sample,
     rank by max-prob) acts as an implicit loop breaker. Default therefore False;
     only switch on for models that no longer fall into repetition attractors.
  2. ban_specials: <pad>/<mask>/<bos>/<unk> logits = -inf at masked positions
     (SUBS "zero masking probabilities" + never-trained rows). Measured on
     v4.1: P(special) ≈ 1e-4, i.e. negligible — kept for correctness, not
     for a speed/quality claim. <eos> is NOT banned.
  3. decode truncates at the first <eos> after the prompt (same as v4).

Schedule, timestep convention (t = fraction still masked) and the cosine
unmasking curve are identical to v4 so only the above differ.
"""
import math
from typing import List, Optional, Tuple, Union
import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_full_parallel_v5(
    model,
    tokenizer,
    prompt_ids: Optional[List[int]] = None,
    seq_len: int = 128,
    n_samples: int = 1,
    n_steps: int = 32,
    temperature: float = 0.7,
    device: Optional[Union[str, torch.device]] = None,
    sampled_confidence: bool = False,
    ban_specials: bool = True,
    return_ids: bool = False,
    return_full: bool = False,
) -> Union[List[str], List[Tuple[str, List[int]]], Tuple[List, "torch.Tensor"]]:
    """return_full=True -> (results, full) where full is the raw [n_samples, seq_len] tensor BEFORE the
    <eos> truncation, so callers can count samples that produced <eos> (the text/ids are cut at <eos>)."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    mask_id, pad_id = tokenizer.mask_id, tokenizer.pad_id
    banned = [pad_id, mask_id, tokenizer.bos_id, tokenizer.unk_id] if ban_specials else []

    full = torch.full((n_samples, seq_len), mask_id, dtype=torch.long, device=device)
    prompt_len = 0
    if prompt_ids is not None:
        prompt_len = min(len(prompt_ids), seq_len)
        full[:, :prompt_len] = torch.tensor(prompt_ids[:prompt_len], dtype=torch.long, device=device)
    is_masked = (full == mask_id)
    total_masked = is_masked.sum(dim=1)

    steps = torch.arange(0, n_steps + 1, device=device, dtype=torch.float32)
    cumfrac = 0.5 * (1.0 - torch.cos(torch.pi * steps / n_steps))
    delta_frac = cumfrac[1:] - cumfrac[:-1]

    for step in range(n_steps):
        remaining = is_masked.sum(dim=1)
        if remaining.max() == 0:
            break
        t = (remaining.float() / total_masked.clamp(min=1).float()).clamp(min=1e-3, max=1.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(full, t)
        logits = logits.float() / max(temperature, 0.01)
        if banned:
            logits[..., banned] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all():
            probs = torch.nan_to_num(probs, nan=1.0 / probs.shape[-1], posinf=1.0, neginf=0.0)
        flat = probs.reshape(-1, probs.shape[-1])
        sampled = torch.multinomial(flat, 1).squeeze(-1).reshape(n_samples, seq_len)
        if sampled_confidence:
            confidence = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        else:
            confidence = probs.max(dim=-1)[0]
        confidence = confidence.masked_fill(~is_masked, -1.0)

        n_to_unmask = torch.clamp((delta_frac[step] * total_masked.float()).round().long(), min=1)
        n_to_unmask = torch.min(n_to_unmask, remaining)
        k_max = int(n_to_unmask.max().item())
        if k_max == 0:
            continue
        top_conf, top_idx = confidence.topk(k_max, dim=1)
        within_k = torch.arange(k_max, device=device).unsqueeze(0) < n_to_unmask.unsqueeze(1)
        sel = (top_conf >= 0) & within_k                      # [n, k_max]
        tok = torch.gather(sampled, 1, top_idx.clamp(min=0))
        idx_b = torch.arange(n_samples, device=device).unsqueeze(1).expand(-1, k_max)[sel]
        idx_k = top_idx[sel]
        full[idx_b, idx_k] = tok[sel]
        is_masked = (full == mask_id)

    results = []
    for b in range(n_samples):
        ids = full[b].cpu().tolist()
        tail = ids[prompt_len:]
        if tokenizer.eos_id in tail:
            tail = tail[: tail.index(tokenizer.eos_id)]
        text = tokenizer.decode(ids[:prompt_len] + tail)
        results.append(text if not return_ids else (text, ids[:prompt_len] + tail))
    return (results, full) if return_full else results
