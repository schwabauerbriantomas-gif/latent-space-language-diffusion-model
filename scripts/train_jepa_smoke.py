"""JEPA smoke on the MDLM backbone (TinyStories windows as a stand-in for a state sequence).

Context = first half of the window, target = second half — the H-JEPA / I-JEPA context->target split,
with the MDLM's own machinery: the online pass sees [ctx | <mask>*L/2] (t=0.5), the hidden states at the
masked positions are the prediction z_hat; the target encoder (EMA copy, stop-grad) sees the full window
(t=0) and gives z_target.  Loss = L1(z_hat, sg(z_target)) + VICReg var/cov on z_hat (anti-collapse;
SIGReg from H-JEPA replaced by the simpler VICReg terms).

This is exactly what distinguishes JEPA from masked diffusion: same masking, same backbone, the loss
moved from token space to embedding space with an EMA teacher.  Probes measure whether the CONTEXT
representation became predictive: (a) token id at ctx+1 / +8 / +32 from a linear head on the mean
context hidden state (top-1 acc), (b) mean token-embedding of the target via ridge regression (R2).

Baselines for the same 1.5K steps: random init (--steps 0) and MDLM-ELBO (--init-from ckpt).
Run: python scripts/train_jepa_smoke.py [--steps 1500] [--init-from CKPT] [--tag jepa]
"""
import argparse, copy, json, math, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig
from ar_control import BPETokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ts_train_256.npy")
ap.add_argument("--valid", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ts_valid_256.npy")
ap.add_argument("--tokenizer", default="tokenizer/bpe_tokenizer_stories_4096.json")
ap.add_argument("--cfg-from", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ck_ts_mdlm.pt")
ap.add_argument("--init-from", default="")
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--ema", type=float, default=0.99)
ap.add_argument("--tag", default="jepa"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--feat", choices=["mean", "last"], default="mean", help="context feature: mean over context positions or last context token")
ap.add_argument("--save", default="", help="save trained model state+config here")
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
DEV = "cuda"
cfg = MDLMConfig.from_dict(torch.load(args.cfg_from, map_location="cpu", weights_only=False)["config"])
model = MDLMBPEV4(cfg).to(DEV)
if args.init_from:
    model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["model_state"], strict=True)
    print("init from", args.init_from, flush=True)
ema = copy.deepcopy(model).eval()
for p in ema.parameters(): p.requires_grad_(False)
decay, no_decay = [], []
for n, p in model.named_parameters():
    (no_decay if p.ndim < 2 or "ada_ln" in n or n.endswith("bias") else decay).append(p)
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
train = np.load(args.data, mmap_mode="r"); valid = np.load(args.valid, mmap_mode="r")
L = train.shape[1]; H = L // 2; mask_id = 1
rng = np.random.default_rng(args.seed)

def batches(arr, n, bs, seed):
    r = np.random.default_rng(seed); idx = r.choice(arr.shape[0], n, replace=False)
    for i in range(0, n, bs):
        yield torch.from_numpy(np.ascontiguousarray(arr[idx[i:i + bs]])).long().to(DEV)

@torch.no_grad()
def feats(m, x):                                  # context representation, as seen in training
    inp = x.clone(); inp[:, H:] = mask_id
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(inp, torch.full((x.shape[0],), 0.5, device=DEV), return_pre_proj=True)
    return (h[:, :H].float().mean(1) if args.feat == "mean" else h[:, H - 1].float())   # [B, d]

def vicreg(z):
    zc = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean(), off.pow(2).sum() / z.shape[1]

def probe(m, tag):
    Xtr = torch.cat([feats(m, b) for b in batches(train, 4096, 128, 1)])
    Ytr = torch.cat([b for b in batches(train, 4096, 128, 1)])
    Xva = torch.cat([feats(m, b) for b in batches(valid, 2048, 128, 2)])
    Yva = torch.cat([b for b in batches(valid, 2048, 128, 2)])
    out = {}
    emb = m.token_emb.weight.detach()
    # (a) token at ctx+k
    heads = torch.nn.ModuleList([torch.nn.Linear(Xtr.shape[1], emb.shape[0]) for _ in range(3)]).to(DEV)
    po = torch.optim.AdamW(heads.parameters(), lr=1e-3)
    for _ in range(300):
        i = torch.randint(0, Xtr.shape[0], (1024,), device=DEV)
        loss = sum(F.cross_entropy(heads[j](Xtr[i]), Ytr[i, H + k]) for j, k in enumerate((0, 7, 31))) / 3
        po.zero_grad(); loss.backward(); po.step()
    with torch.no_grad():
        for j, k in enumerate((0, 7, 31)):
            out[f"acc_tok+{k + 1}"] = round((heads[j](Xva).argmax(-1) == Yva[:, H + k]).float().mean().item(), 4)
    # (b) mean embedding of the target window half — ridge regression on standardized features (closed form)
    def tgt_emb(Y):
        return F.embedding(Y[:, H:], emb).float().mean(1)
    Ttr, Tva = tgt_emb(Ytr), tgt_emb(Yva)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    X1 = torch.cat([(Xtr - mu) / sd, torch.ones(Xtr.shape[0], 1, device=DEV)], 1)
    X1v = torch.cat([(Xva - mu) / sd, torch.ones(Xva.shape[0], 1, device=DEV)], 1)
    W = torch.linalg.solve(X1.T @ X1 + 1.0 * torch.eye(X1.shape[1], device=DEV), X1.T @ (Ttr - Ttr.mean(0)))
    P = X1v @ W + Ttr.mean(0)
    out["r2_tgt_emb"] = round((1 - ((Tva - P) ** 2).sum() / ((Tva - Tva.mean(0)) ** 2).sum()).item(), 4)
    out["ctx_feat_std"] = round(Xva.std(0).mean().item(), 3)
    print(tag, out, flush=True)
    return out

results = {}
if args.steps == 0 or args.init_from:
    results["probe_init"] = probe(model, "probe(init)")
t0 = time.time()
for step in range(1, args.steps + 1):
    x = torch.from_numpy(np.ascontiguousarray(train[rng.integers(0, train.shape[0], args.bs)])).long().to(DEV)
    inp = x.clone(); inp[:, H:] = mask_id
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z_hat = model(inp, torch.full((args.bs,), 0.5, device=DEV), return_pre_proj=True)[:, H:].float()
        with torch.no_grad():
            z_tgt = ema(x, torch.zeros(args.bs, device=DEV), return_pre_proj=True)[:, H:].float()
    lv, lc = vicreg(z_hat.reshape(-1, z_hat.shape[-1]))
    loss = (z_hat - z_tgt).abs().mean() + lv + 0.04 * lc
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
    if step % 100 == 0 or step == 1:
        print(f"[{time.time() - t0:5.0f}s step {step:5d}] L1 {(z_hat - z_tgt).abs().mean().item():.3f} var {lv.item():.3f} cov {lc.item():.3f} "
              f"std(z_hat) {z_hat.std(0).mean().item():.3f} std(z_tgt) {z_tgt.std(0).mean().item():.3f}", flush=True)
results["train_s"] = round(time.time() - t0); results["params"] = sum(p.numel() for p in model.parameters())
if args.save:
    torch.save({"config": cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg), "model_state": model.state_dict()}, args.save)
results["probe_jepa"] = probe(model, "probe(jepa)")
json.dump(results, open(f"results/jepa_{args.tag}_{args.feat}.json", "w"), indent=1)
