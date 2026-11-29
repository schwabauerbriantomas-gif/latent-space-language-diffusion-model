"""eval_ce_v7 — held-out CE-vs-mask-rate curve + ELBO_hat for v7 / v4 TinyStories checkpoints (protocol of scripts/eval_ce.py:
seed 1234, 20 batches x 32 windows, specials protected). Answers: does a model trained with the exact ELBO improve its val ELBO
while CE@0.5 gets worse (objective shift), or does everything get worse (overfitting / LR)?
Usage: python scripts/eval_ce_v7.py --ckpts a.pt b.pt ... --val scratch/ts_valid_256.npy --tag name
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig  # noqa
from mdlm_v7 import MDLMV7, MDLMConfigV7  # noqa
DEV = "cuda"
GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}); sd = ck.get("model_state") or ck.get("model") or ck.get("state_dict")
    if ck.get("version") == "v7" or "time_cond" in cfg:
        m = MDLMV7(MDLMConfigV7.from_dict(cfg))
    else:
        m = MDLMBPEV4(MDLMConfig.from_dict(cfg) if hasattr(MDLMConfig, "from_dict") else MDLMConfig(**cfg))
    m.load_state_dict(sd, strict=True); return m.to(DEV).eval(), ck.get("step")

@torch.no_grad()
def ce_at(model, val, u, protect, n_batches=20, bs=32, seed=1234):
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed); out = []
    for i in range(n_batches):
        tok = val[i * bs:(i + 1) * bs].to(DEV)
        mp = (torch.rand(tok.shape, generator=gen).to(DEV) < u) & ~torch.isin(tok, protect)
        if mp.sum() == 0: continue
        t = torch.full((tok.shape[0],), float(u), device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(torch.where(mp, 1, tok), t, return_pre_proj=True)
        mf = mp.reshape(-1)
        logits = F.linear(h.reshape(-1, h.shape[-1])[mf].float(), model.token_emb.weight.float())
        out.append(F.cross_entropy(logits, tok.reshape(-1)[mf]).item())
    return float(np.mean(out))

ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--tag", default="v7"); a = ap.parse_args()
arr = np.load(a.val, mmap_mode="r"); val = torch.from_numpy(np.array(arr[:640], dtype=np.int16)).long()
protect = torch.tensor([0, 2, 3], device=DEV); res = {}
for p in a.ckpts:
    m, step = load(p); t0 = time.time(); r = {"step": step, "ce_vs_u": {}}
    for u in GRID: r["ce_vs_u"][str(u)] = round(ce_at(m, val, u, protect), 4)
    xs = np.array(GRID); ys = np.array([r["ce_vs_u"][str(u)] for u in GRID])
    r["elbo_hat"] = round(float(np.trapezoid(ys, xs)), 4); r["ce_0.5"] = r["ce_vs_u"]["0.5"]; r["sec"] = round(time.time() - t0, 1)
    res[os.path.basename(p)] = r; print(os.path.basename(p), json.dumps(r), flush=True); del m; torch.cuda.empty_cache()
json.dump(res, open(f"results/eval_ce_{a.tag}.json", "w"), indent=1)
print("u:", " ".join(f"{u:>6}" for u in GRID))
for k, r in res.items(): print(f"{k:28s}", " ".join(f"{r['ce_vs_u'][str(u)]:6.3f}" for u in GRID), f"| ELBO_hat {r['elbo_hat']:.4f}")
