"""sampler_v6 — v5 + loop-breakers borrowed from the AR literature, adapted to masked diffusion.

v5 semantics unchanged by default (max-prob confidence, coseno schedule, ban specials, no re-mask).

New knobs (all default OFF, so v6 == v5):
  rep_penalty      CTRL-style (Keskar et al. 2019): logits of every token PRESENT in the committed
                   sequence are divided by theta if >0, multiplied if <0. Pure AR transplant: it acts
                   per masked position on the full bilateral context, no training needed.
  no_repeat_ngram  HF-style no-repeat-n-gram, but BILATERAL: at masked position i, ban token c if
                   (a) the n-1 committed tokens to the LEFT form an n-gram with c somewhere in the
                   committed sequence (AR rule), or (b) the n-1 committed tokens to the RIGHT form
                   an n-gram with c somewhere (only possible in MDLM — the AR cannot look right).
  remask_loops     MDLM-native loop BREAKER (backtracking analogue): every `remask_every` steps,
                   any committed n-gram of the generated tail that already appeared earlier is
                   re-masked (later occurrences only, capped per sample) and denoised again under
                   the active penalties. The AR cannot do this without regenerating the suffix.
"""
from typing import List, Optional, Tuple, Union
import torch
import torch.nn.functional as F


def _repeat_counts(full, is_masked, prompt_len, n):
    """positions (per sample) of LATER occurrences of committed n-grams that already appeared in the tail."""
    out = []
    for b in range(full.shape[0]):
        seq = full[b].tolist(); um = (~is_masked[b]).tolist()
        seen, pos = set(), []
        for i in range(prompt_len, full.shape[1] - n + 1):
            if not all(um[i:i + n]):
                continue
            g = tuple(seq[i:i + n])
            if g in seen:
                pos.extend(range(i, i + n))
            seen.add(g)
        out.append(pos)
    return out


@torch.no_grad()
def sample_full_parallel_v6(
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
    rep_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    remask_loops: int = 0,
    remask_every: int = 4,
    remask_cap: int = 48,
    cfg_scale: float = 1.0,
):
    """cfg_scale > 1: classifier-free guidance à la LLaDA — two passes per step, cond (prompt visible) and
    uncond (prompt replaced by <mask>, t recomputed over the whole sequence); logits = uncond + w*(cond - uncond)
    at generated positions only. Valid without CFG-droput training here because every token was maskable in
    training, so the unconditional pass is in-distribution. Costs 2x forward passes."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    mask_id, pad_id = tokenizer.mask_id, tokenizer.pad_id
    banned = [pad_id, mask_id, tokenizer.bos_id, tokenizer.unk_id] if ban_specials else []
    free_ids = [i for i in range(5) if i != tokenizer.eos_id]            # specials never penalized

    full = torch.full((n_samples, seq_len), mask_id, dtype=torch.long, device=device)
    prompt_len = 0
    if prompt_ids is not None:
        prompt_len = min(len(prompt_ids), seq_len)
        full[:, :prompt_len] = torch.tensor(prompt_ids[:prompt_len], dtype=torch.long, device=device)
    is_masked = (full == mask_id)
    total_masked = is_masked.sum(dim=1)
    remasked = torch.zeros(n_samples, dtype=torch.long, device=device)
    V = logits = None

    steps = torch.arange(0, n_steps + 1, device=device, dtype=torch.float32)
    cumfrac = 0.5 * (1.0 - torch.cos(torch.pi * steps / n_steps))
    delta_frac = cumfrac[1:] - cumfrac[:-1]

    for step in range(n_steps):
        remaining = is_masked.sum(dim=1)
        if remaining.max() == 0 and step < n_steps - 1:
            break
        t = (remaining.float().div(total_masked.clamp(min=1).float() + remasked.float())).clamp(min=1e-3, max=1.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(full, t)
        if cfg_scale != 1.0 and prompt_len > 0:
            uncond_in = full.clone()
            uncond_in[:, :prompt_len] = mask_id
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                uncond = model(uncond_in, torch.clamp((remaining + prompt_len).float() / (total_masked + prompt_len).float(), 1e-3, 1.0))
            uncond[:, :prompt_len] = 0.0
            logits = uncond + cfg_scale * (logits - uncond)
        logits = logits.float() / max(temperature, 0.01)
        if banned:
            logits[..., banned] = float("-inf")
        if V is None:
            V = logits.shape[-1]

        if rep_penalty != 1.0:
            present = torch.zeros(n_samples, V, dtype=torch.bool, device=device)
            present.scatter_(1, torch.where(is_masked, torch.full_like(full, pad_id), full), True)
            present[:, free_ids] = False
            logits = torch.where(present.unsqueeze(1) & (logits > 0), logits / rep_penalty,
                                 torch.where(present.unsqueeze(1), logits * rep_penalty, logits))

        if no_repeat_ngram >= 2:
            n = no_repeat_ngram
            for b in range(n_samples):
                seq = full[b].tolist(); um = (~is_masked[b]).tolist()
                if seq_len < n:
                    continue
                left, right = {}, {}
                for i in range(seq_len - n + 1):
                    if all(um[i:i + n]):
                        g = tuple(seq[i:i + n])
                        left.setdefault(g[:-1], set()).add(g[-1])
                        right.setdefault(g[1:], set()).add(g[0])
                for i in range(seq_len):
                    if um[i]:
                        continue
                    if i - n + 1 >= 0 and all(um[i - n + 1:i]):
                        c = left.get(tuple(seq[i - n + 1:i]))
                        if c:
                            logits[b, i, list(c)] = float("-inf")
                    if i + n <= seq_len and all(um[i + 1:i + n]):
                        c = right.get(tuple(seq[i + 1:i + n]))
                        if c:
                            logits[b, i, list(c)] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all():
            probs = torch.nan_to_num(probs, nan=1.0 / probs.shape[-1], posinf=1.0 / probs.shape[-1], neginf=0.0)
        flat = probs.reshape(-1, probs.shape[-1])
        sampled = torch.multinomial(flat, 1).squeeze(-1).reshape(n_samples, seq_len)
        if sampled_confidence:
            confidence = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        else:
            confidence = probs.max(dim=-1)[0]
        confidence = confidence.masked_fill(~is_masked, -1.0)

        n_to_unmask = torch.clamp((delta_frac[step] * total_masked.float()).round().long(), min=1)
        n_to_unmask = torch.minimum(n_to_unmask, remaining)
        k_max = int(n_to_unmask.max().item())
        if k_max == 0:
            continue
        top_conf, top_idx = confidence.topk(k_max, dim=1)
        within_k = torch.arange(k_max, device=device).unsqueeze(0) < n_to_unmask.unsqueeze(1)
        sel = (top_conf >= 0) & within_k
        tok = torch.gather(sampled, 1, top_idx.clamp(min=0))
        idx_b = torch.arange(n_samples, device=device).unsqueeze(1).expand(-1, k_max)[sel]
        idx_k = top_idx[sel]
        full[idx_b, idx_k] = tok[sel]
        is_masked = (full == mask_id)

        if remask_loops >= 2 and step >= 4 and step % remask_every == 0:
            for b, pos in enumerate(_repeat_counts(full, is_masked, prompt_len, remask_loops)):
                room = int(remask_cap - remasked[b].item())
                pos = pos[:max(room, 0)]
                if pos:
                    full[b, pos] = mask_id
                    remasked[b] += len(pos)
            is_masked = (full == mask_id)

    if is_masked.any():                                    # re-masking may leave residue: greedy fill
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(full, torch.full((n_samples,), 1e-3, device=device))
        logits = logits.float()
        if banned:
            logits[..., banned] = float("-inf")
        full[is_masked] = logits.argmax(-1)[is_masked]

    results = []
    for b in range(n_samples):
        ids = full[b].cpu().tolist()
        tail = ids[prompt_len:]
        if tokenizer.eos_id in tail:
            tail = tail[: tail.index(tokenizer.eos_id)]
        text = tokenizer.decode(ids[:prompt_len] + tail)
        results.append(text if not return_ids else (text, ids[:prompt_len] + tail))
    return (results, full) if return_full else results
