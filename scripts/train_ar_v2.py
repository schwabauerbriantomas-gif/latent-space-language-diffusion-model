"""
train_ar_v2 — autoregressive CONTROL for the TinyStories MDLM run (scripts/train_v5.py).

Same data file, same windows, same tokenizer, same tokens-per-optimizer-step, same steps, same LR and
scheduler, same weight-decay rule, same dropout (0), parameter count matched by the two configs' own
defaults (d_model 512 / 8 layers: MDLM SwiGLU d_ff≈1365 vs AR GELU d_ff=2048 → both ≈29M).
Loss = next-token CE over non-PAD targets (PAD ignored; EOS is a real target, so the AR model can end).

Usage (matches the MDLM command 1:1):
  python scripts/train_ar_v2.py --tag ar_ts --data data/ts_train_256.npy --val-data data/ts_valid_256.npy \
      --tokenizer tokenizer/bpe_tokenizer_stories_4096.json --seq-len 256 --max-steps 20000 \
      --batch-size 64 --accum 2 --dropout 0.0 --eval-every 1000
Writes checkpoints/<tag>_best.pt (+ receipt results/<tag>_training.json) and 2 samples per eval to the log.
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from ar_control import ARConfig, ARControlModel, BPETokenizer  # noqa

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")
CHECKPOINT_DIR = REPO / "checkpoints"; RESULTS_DIR = REPO / "results"


def ar_loss(model, tokens, pad_id):
    logits = model(tokens[:, :-1])                      # predict tokens[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1),
                           ignore_index=pad_id)


@torch.no_grad()
def quick_eval(model, loader, pad_id, n_batches=30):
    model.eval(); tot = n = 0
    for i, (bt,) in enumerate(loader):
        if i >= n_batches:
            break
        bt = bt.to(DEVICE).long()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(bt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), bt[:, 1:].reshape(-1),
                               ignore_index=pad_id, reduction="sum")
        tot += loss.item(); n += (bt[:, 1:] != pad_id).sum().item()
    model.train()
    return tot / n


@torch.no_grad()
def sample_ar(model, tokenizer, prompt, max_new=150, temp=0.7, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    ids = [tokenizer.bos_id] + tokenizer.encode(prompt, add_special=False)
    out = list(ids)
    model.eval()
    for _ in range(max_new):
        x = torch.tensor([out[-(model.config.max_seq_len - 1):]], device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[0, -1]
        p = F.softmax(logits.float() / temp, -1)
        for sid in (tokenizer.pad_id, tokenizer.mask_id, tokenizer.bos_id, tokenizer.unk_id):
            p[sid] = 0
        nxt = int(torch.multinomial(p / p.sum(), 1, generator=g))
        out.append(nxt)
        if nxt == tokenizer.eos_id:
            break
    model.train()
    return tokenizer.decode(out[len(ids):])


def train(args):
    tag = args.tag
    print("=" * 70); print(f"TRAINING AR CONTROL — {tag}"); print("=" * 70); print(vars(args))
    t16, n_train = (lambda a: (a, a.shape[0]))(np.load(args.data, mmap_mode="r"))
    v16 = np.load(args.val_data, mmap_mode="r")
    assert t16.shape[1] == args.seq_len == v16.shape[1]
    train_t = torch.from_numpy(np.ascontiguousarray(t16)); val_t = torch.from_numpy(np.ascontiguousarray(v16))
    print(f"  Data: {n_train:,} train windows, {val_t.shape[0]:,} held-out windows x {args.seq_len}")
    loader = DataLoader(TensorDataset(train_t), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(val_t), batch_size=args.batch_size, shuffle=False)

    tokenizer = BPETokenizer(args.tokenizer)
    config = ARConfig(vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_heads=args.n_heads,
                      n_layers=args.n_layers, max_seq_len=args.max_seq_len, d_ff=args.d_ff, dropout=args.dropout)
    model = ARControlModel(config, pad_id=tokenizer.pad_id).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {n_params:,} ({n_params/1e6:.1f}M) d_model={config.d_model} layers={config.n_layers} d_ff={config.d_ff}")

    total_steps = min(args.epochs * len(loader) // args.accum, args.max_steps)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.dim() == 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)
    raw = model
    if not args.no_compile:
        model = torch.compile(model)
        print("  compiling...", flush=True)
    t_compile = time.time()

    opt_step = micro = 0; best_eval = 1e9; losses = []; accum_loss = 0.0; start = time.time(); el = 0.0
    done = False
    for epoch in range(args.epochs):
        if done:
            break
        for (bt,) in loader:
            bt = bt.to(DEVICE, non_blocking=True).long()          # npy is int16; nn.Embedding needs Long
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = ar_loss(model, bt, tokenizer.pad_id) / args.accum
            loss.backward()
            accum_loss += loss.item()
            micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1
                losses.append(accum_loss); accum_loss = 0.0
                if opt_step == 1 and not args.no_compile:
                    el = time.time() - start; print(f"  compiled in {time.time()-t_compile:.0f}s", flush=True)
                if opt_step % 100 == 0:
                    el = time.time() - start
                    avg = sum(losses[-100:]) / len(losses[-100:])
                    print(f"  [{time.time()-start:7.0f}s E{epoch} O{opt_step:,}] loss={losses[-1]:.4f} avg={avg:.4f} "
                          f"lr={sched.get_last_lr()[0]:.2e} {opt_step/el:.2f} opt/s "
                          f"{micro*args.batch_size*args.seq_len/el:,.0f} tok/s VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
                if opt_step % args.eval_every == 0 or opt_step == total_steps:
                    ce = quick_eval(model, val_loader, tokenizer.pad_id)
                    print(f"  >> val CE={ce:.4f} PPL={math.exp(ce):.2f} (step {opt_step:,})", flush=True)
                    for s in ("Once upon a time, there was a little girl named Lily.",
                              "One day, Tom found a shiny red ball in the park."):
                        print(f"     sample: {sample_ar(model, tokenizer, s, seed=opt_step)}", flush=True)
                    if ce < best_eval:
                        best_eval = ce
                        torch.save({"model_state": raw.state_dict(), "config": {"vocab_size": config.vocab_size, "d_model": config.d_model,
                                    "n_heads": config.n_heads, "n_layers": config.n_layers, "max_seq_len": config.max_seq_len,
                                    "d_ff": config.d_ff, "dropout": config.dropout}, "step": opt_step, "recipe": vars(args)},
                                   CHECKPOINT_DIR / f"{tag}_best.pt")
                        print("     -> saved best", flush=True)
                if opt_step >= total_steps:
                    done = True
                    break

    el = time.time() - start
    print(f"\n{'='*70}\nDONE {tag}: {el/60:.1f} min, {opt_step:,} opt steps, best val CE {best_eval:.4f} (PPL {math.exp(best_eval):.2f}), "
          f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    json.dump({"tag": tag, "recipe": vars(args), "optimizer_steps": opt_step, "time_s": el, "params": n_params,
               "best_val_ce": best_eval, "best_val_ppl": math.exp(best_eval), "data_windows": n_train,
               "tokens_seen": micro * args.batch_size * args.seq_len,
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}, open(RESULTS_DIR / f"{tag}_training.json", "w"), indent=1)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01, help="matrix weight decay, same as train_v5.py")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--tag", default="ar_ts")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train(args)
