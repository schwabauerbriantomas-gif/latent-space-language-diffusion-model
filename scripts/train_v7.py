"""
train_v5 — recipe-fix training for the MDLM v4 architecture (audit 2026-11-27).

Same model (src/mdlm_v4_optimized.MDLMBPEV4), same optimizer/schedule/precision
as train_v4.py. Each deviation from the v4.1 recipe is an independent flag so
the A/B is attributable; with default flags the run reproduces train_v4.py
(--loss-type plain).

  --t-dist {logitnormal,uniform}   u = mask rate. logitnormal (v4.1): u=sigmoid(N(0,1)),
                                   mean CE over masked positions -> a RE-WEIGHTED objective that
                                   under-trains u->0 and u->1 (P(u>0.9)=1.4%). uniform: unbiased
                                   ELBO estimator (Sahoo et al. 2024 eq.10/12: sum-over-masked with
                                   weight 1/u == mean-over-masked with no weight, u~U(0,1)).
  --dropout FLOAT                  attention dropout (v4.1: 0.1). 0.0 = no regulariser for an
                                   under-trained model.
  --mask-specials                  let <bos>/<eos> be masked and predicted -> trainable document
                                   end. v4.1 never masked them: measured 0/146 <eos> recovered,
                                   -log p(eos|eos)=10.8. <pad> is always protected.
  --no-wd-1d                       AdamW weight decay only on >=2-d params (norms, biases,
                                   embeddings, ada_ln excluded).
  --data PATH                      token .npy [N, seq_len] int16 (v4 cross-doc / v6 intra-doc).
  --max-steps N                    cap optimizer steps (LR schedule sized to this).
  --tag NAME                       checkpoint / result prefix.
"""
import json
import sys
import time
import math
import argparse
import os
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# inductor's compile-worker pool defaults to one worker per core (~500 MB each, kept alive for the
# process lifetime). 2 is enough here and saves ~2 GB of RAM on the 9.9 GB WSL box.
import torch._inductor.config as _ind_cfg
_ind_cfg.compile_threads = 2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_DIR = REPO / "checkpoints"
RESULTS_DIR = REPO / "results"
CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def load_windows(path, seq_len):
    arr = np.load(path, mmap_mode="r")
    assert arr.shape[1] == seq_len, f"{path}: seq_len {arr.shape[1]} != {seq_len}"
    return np.array(arr, dtype=np.int16), len(arr)


def mask_forward_loss(model, tokens, mask_id, t_dist, protect_ids, mask_pad_input=False,
                      loss_kind="mean", kernel="triton", T=1000, emb_w=None):
    """Mean CE over masked targets (train_v5 default) or the exact discrete-time NELBO estimator of Law B
    (k ~ U{1..T}, mask prob k/T, per-token weight T/k, normalised by the number of tokens in the batch).
    kernel="triton": masking + weighted CE via src/loss_kernels.py; kernel="torch": eager reference path.
    t_dist is ignored when loss_kind == "elbo" (the noise level IS k/T); otherwise t ~ t_dist as in train_v5."""
    from loss_kernels import mask_and_weight as k_mask, ref_mask_and_weight, fused_weighted_ce
    B, L = tokens.shape
    prot = torch.isin(tokens, protect_ids) if protect_ids is not None and protect_ids.numel() > 0 else torch.zeros_like(tokens, dtype=torch.bool)
    if loss_kind == "elbo":
        rand = torch.rand(B, L, device=tokens.device)
        k = torch.randint(1, T + 1, (B,), device=tokens.device)
        t = k.float() / T
    else:
        t = torch.rand(B, device=tokens.device) if t_dist == "uniform" else torch.sigmoid(torch.randn(B, device=tokens.device))
        rand = torch.rand(B, L, device=tokens.device)
        k = torch.clamp((t * T).round().long(), min=1)
    if kernel == "triton":
        masked, tgt, w = k_mask(tokens, rand, k, prot, T, mask_id, 0, mask_pad_input)
    else:
        masked, tgt, w = ref_mask_and_weight(tokens, rand, k, prot, T, mask_id, mask_pad_input)
    if not tgt.any():
        return None
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        hidden = model(masked, t, return_pre_proj=True)
    mf = tgt.reshape(-1)
    hm = hidden.reshape(-1, hidden.shape[-1])[mf]
    tm = tokens.reshape(-1)[mf]
    logits = F.linear(hm.float(), (emb_w if emb_w is not None else model.token_emb.weight).float())
    if loss_kind == "mean":
        return F.cross_entropy(logits, tm)
    wm = w.reshape(-1)[mf] / tokens.numel()
    if kernel == "triton":
        return fused_weighted_ce(logits, tm, wm)
    return (F.cross_entropy(logits, tm, reduction="none") * wm).sum()


def quick_eval(model, val_loader, mask_id, protect_ids, n_batches=20, eval_t=0.5, seq_len=128):
    """Deterministic held-out CE at t=eval_t (train_v4 protocol: seed 1234, 20x32, protect specials)."""
    model.eval()
    losses = []
    gen = torch.Generator(device="cpu"); gen.manual_seed(1234)
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break
            tokens = batch[0].to(DEVICE).long()
            rand = torch.rand(tokens.shape, generator=gen).to(tokens.device)
            mp = rand < eval_t
            mp = mp & ~torch.isin(tokens, protect_ids)
            if mp.sum() == 0:
                continue
            masked = torch.where(mp, mask_id, tokens)
            t = torch.full((tokens.shape[0],), float(eval_t), device=tokens.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                hidden = model(masked, t, return_pre_proj=True)
            mf = mp.reshape(-1)
            hm = hidden.reshape(-1, hidden.shape[-1])[mf]
            tm = tokens.reshape(-1)[mf]
            logits = F.linear(hm.float(), model.token_emb.weight.float())
            losses.append(F.cross_entropy(logits, tm).item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def train(args):
    from mdlm_v4_optimized import BPETokenizer
    from sampler_v5 import sample_full_parallel_v5

    tag = args.tag
    print("=" * 70); print(f"TRAINING MDLM (train_v7) — recipe {tag}"); print("=" * 70)
    print(vars(args))

    tokens16, n_seqs = load_windows(args.data, args.seq_len)
    print(f"  Data: {args.data} -> {n_seqs:,} windows x {args.seq_len}")
    if args.val_data:
        val16, n_val = load_windows(args.val_data, args.seq_len)
        val_t = torch.from_numpy(val16); train_t = torch.from_numpy(tokens16)
        print(f"  Held-out: {args.val_data} ({n_val:,} windows, disjoint file)")
    else:
        n_val = max(1, int(n_seqs * args.val_frac))
        val_t = torch.from_numpy(tokens16[:n_val]); train_t = torch.from_numpy(tokens16[n_val:])
        print(f"  Held-out: {n_val:,} windows (first {args.val_frac:.0%}, contiguous)")
    # num_workers=0: the int16 tensor is already in this process; forked workers kept COW copies
    # (~660 MB each on a 9.9 GB WSL box). The per-batch cast is microseconds.
    loader = DataLoader(TensorDataset(train_t), batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0)
    val_loader = DataLoader(TensorDataset(val_t), batch_size=args.batch_size, shuffle=False, drop_last=False)

    tokenizer = BPETokenizer(args.tokenizer) if args.tokenizer else BPETokenizer()
    if args.arch == "v7":
        from mdlm_v7 import MDLMConfigV7, MDLMV7
        config = MDLMConfigV7(vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                              max_seq_len=args.max_seq_len, d_ff=args.d_ff, dropout=args.dropout,
                              use_checkpointing=args.checkpointing, time_cond=args.time_cond)
        model = MDLMV7(config, pad_id=tokenizer.pad_id, mask_id=tokenizer.mask_id).to(DEVICE)
    else:
        from mdlm_v4_optimized import MDLMConfig as MDLMConfigV4, MDLMBPEV4
        config = MDLMConfigV4(vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                              max_seq_len=args.max_seq_len, d_ff=args.d_ff, dropout=args.dropout,
                              use_checkpointing=args.checkpointing)
        model = MDLMBPEV4(config, pad_id=tokenizer.pad_id, mask_id=tokenizer.mask_id).to(DEVICE)
    print(f"  arch={args.arch} time_cond={args.time_cond} loss={args.loss} kernel={args.kernel} T={args.T}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {n_params:,} ({n_params/1e6:.1f}M) dropout={config.dropout}")

    batches_per_epoch = len(loader)
    total_optimizer_steps = min(args.epochs * batches_per_epoch // args.accum, args.max_steps)
    print(f"  Epochs: {args.epochs}, micro-batch: {args.batch_size}, accum: {args.accum} -> "
          f"opt steps: {total_optimizer_steps:,} (epoch = {batches_per_epoch // args.accum:,})")

    if not args.no_compile:
        # max-autotune (train_v4.py default) crashes under torch>=2.7 with grad accumulation when
        # CUDAGraphs are captured ("accessing gradient tensor output of CUDAGraphs ... overwritten").
        print(f"  torch.compile ({args.compile_mode}) ..."); t0 = time.time()
        model = torch.compile(model, mode=args.compile_mode)
        print(f"    compiled in {time.time()-t0:.0f}s")

    if args.no_wd_1d:
        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        groups = [{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}]
        print(f"  AdamW groups: decay={sum(p.numel() for p in decay):,} nodecay={sum(p.numel() for p in nodecay):,}")
    else:
        groups = [{"params": model.parameters(), "weight_decay": 0.01}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                     total_steps=total_optimizer_steps, pct_start=0.05)

    protect_ids = torch.tensor([tokenizer.pad_id], device=DEVICE) if args.mask_specials else \
        torch.tensor([tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id], device=DEVICE)
    eval_protect = torch.tensor([tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id], device=DEVICE)
    print(f"  protect_ids (train) = {protect_ids.tolist()}  t-dist = {args.t_dist}")

    model.train()
    micro_step = opt_step = 0
    best_eval = float('inf'); losses = []; accum_loss = 0.0; ep_loss = ep_count = 0
    start = time.time(); torch.cuda.reset_peak_memory_stats()
    done = False
    for epoch in range(args.epochs):
        if done: break
        for batch in loader:
            micro_step += 1
            bt = batch[0].to(DEVICE, non_blocking=True).long()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
                loss = mask_forward_loss(model, bt, tokenizer.mask_id, args.t_dist, protect_ids,
                                         mask_pad_input=args.mask_pad_input, loss_kind=args.loss, kernel=args.kernel,
                                         T=args.T, emb_w=raw_model.token_emb.weight)
                if loss is None:
                    loss = torch.zeros((), device=DEVICE, requires_grad=True)
                loss = loss / args.accum
            loss.backward()
            accum_loss += loss.item()

            if micro_step % args.accum == 0:
                opt_step += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if opt_step <= total_optimizer_steps:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ep_loss += accum_loss; ep_count += 1; losses.append(accum_loss); accum_loss = 0.0

                if opt_step % 100 == 0:
                    el = time.time() - start
                    print(f"  [{time.strftime('%H:%M:%S')} E{epoch+1} O{opt_step:,}] loss={losses[-1]:.4f} avg={ep_loss/ep_count:.4f} "
                          f"lr={optimizer.param_groups[0]['lr']:.2e} {opt_step/el:.2f} opt/s "
                          f"{micro_step*args.batch_size*args.seq_len/el:,.0f} tok/s "
                          f"VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)

                if opt_step % args.eval_every == 0 or opt_step == total_optimizer_steps:
                    eval_loss = quick_eval(model, val_loader, tokenizer.mask_id, eval_protect, eval_t=args.eval_t)
                    ppl = math.exp(eval_loss)
                    print(f"    -> val CE@t={args.eval_t}={eval_loss:.4f} PPL={ppl:.1f} (step {opt_step:,})", flush=True)
                    if eval_loss < best_eval:
                        best_eval = eval_loss
                        raw = model._orig_mod if hasattr(model, '_orig_mod') else model
                        torch.save({"model_state": raw.state_dict(), "config": config.to_dict(),
                                    "step": opt_step, "eval_loss": eval_loss, "ppl": ppl,
                                    "version": args.arch, "recipe": vars(args)},
                                   CHECKPOINT_DIR / f"{tag}_best.pt")
                        texts = sample_full_parallel_v5(raw, tokenizer, seq_len=args.seq_len, n_samples=2,
                                                        n_steps=32, temperature=0.7, device=DEVICE)
                        for i, s in enumerate(texts):
                            print(f"      [{i}] {s.strip()[:140]}", flush=True)
                if opt_step >= total_optimizer_steps:
                    done = True; break

    el = time.time() - start
    print(f"\n{'='*70}\nDONE {tag}: {el/60:.1f} min, {opt_step:,} opt steps, best val CE {best_eval:.4f} "
          f"(PPL {math.exp(best_eval):.1f}), peak VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    # receipt FIRST: a failed final save (DrvFS I/O error under contention, r1_fixed 2026-11-28) must not
    # lose the training record. The *_best.pt checkpoint was already written during training.
    json.dump({"tag": tag, "recipe": vars(args), "optimizer_steps": opt_step, "time_s": el,
               "best_val_ce": best_eval, "best_val_ppl": math.exp(best_eval), "params": n_params,
               "data_windows": n_seqs, "peak_vram_gb": torch.cuda.max_memory_allocated()/1e9},
              open(RESULTS_DIR / f"{tag}_training.json", "w"), indent=1)
    try:
        torch.save({"model_state": raw.state_dict(), "config": config.to_dict(), "step": opt_step,
                    "losses": losses[-2000:], "version": args.arch, "recipe": vars(args)}, CHECKPOINT_DIR / f"{tag}_final.pt")
    except Exception as e:  # keep the run's verdict; the final weights are not the selected ones
        print(f"WARNING: final checkpoint save failed ({type(e).__name__}: {e}); *_best.pt is intact")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--t-dist", choices=["logitnormal", "uniform"], default="logitnormal")
    ap.add_argument("--mask-specials", action="store_true")
    ap.add_argument("--mask-pad-input", action="store_true",
                    help="show <pad> as <mask> (never a target) so <eos> is learned from content, not from a pad block")
    ap.add_argument("--no-wd-1d", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--eval-t", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=str(REPO / "data" / "train_tokens_v4_128.npy"))
    ap.add_argument("--val-data", default=None, help="explicit held-out .npy (else first --val-frac of --data)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer json (else tokenizer/bpe_tokenizer.json)")
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--d-ff", type=int, default=None, help="SwiGLU hidden size (default 4*d_model rounded)")
    ap.add_argument("--arch", choices=["v4", "v7"], default="v7")
    ap.add_argument("--time-cond", action="store_true", help="keep the t->AdaLN path (Law A says it is dead weight)")
    ap.add_argument("--loss", choices=["mean", "elbo"], default="mean")
    ap.add_argument("--kernel", choices=["triton", "torch"], default="triton")
    ap.add_argument("--T", type=int, default=1000, help="discrete-time steps of the Law-B estimator")
    ap.add_argument("--max-seq-len", type=int, default=256, help="RoPE/context budget (>= --seq-len)")
    ap.add_argument("--tag", default="mdlm_v5")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train(args)
