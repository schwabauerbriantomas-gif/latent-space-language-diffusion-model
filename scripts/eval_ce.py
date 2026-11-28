"""eval_ce — held-out CE-vs-mask-rate curve + ELBO estimate + <eos> recoverability for a checkpoint.

Protocol identical to train_v4.quick_eval for t=0.5 (seed 1234, 20 batches x 32, <pad>/<bos>/<eos>
protected), so the t=0.5 number is comparable with the published 54.1 (v4.1).
ELBO_hat = trapezoid over the u-grid of mean-CE(u)  (== MDLM NELBO up to the 0..0.05 tail).
eos_cf: mask EVERYTHING (incl. <bos>/<eos>) at u=0.5 and report top-1 accuracy on true-<eos> positions.

Usage: python scripts/eval_ce.py --ckpt checkpoints/mdlm_v4.1_published.pt --tag v41 [--data data/train_tokens_v4_128.npy]
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import torch._inductor.config as _ind_cfg
_ind_cfg.compile_threads = 2  # ~500 MB per worker otherwise (see train_v5.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig  # noqa

DEV = "cuda"
GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


@torch.no_grad()
def ce_at(model, val, u, protect, n_batches=20, bs=32, seed=1234, mask_all=False):
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    out = []
    for i in range(n_batches):
        tokens = val[i * bs:(i + 1) * bs].to(DEV)
        mp = torch.rand(tokens.shape, generator=gen).to(DEV) < u
        if not mask_all:
            mp = mp & ~torch.isin(tokens, protect)
        if mp.sum() == 0:
            continue
        masked = torch.where(mp, 1, tokens)
        t = torch.full((tokens.shape[0],), float(u), device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(masked, t, return_pre_proj=True)
        mf = mp.reshape(-1)
        logits = F.linear(h.reshape(-1, h.shape[-1])[mf].float(), model.token_emb.weight.float())
        tm = tokens.reshape(-1)[mf]
        ce = F.cross_entropy(logits, tm, reduction="none")
        if mask_all:
            is_eos = tm == 3
            out.append((ce[~is_eos].mean().item(), int(is_eos.sum()), int((logits[is_eos].argmax(1) == 3).sum()),
                        float(-torch.log(F.softmax(logits[is_eos], 1)[:, 3].clamp(min=1e-12)).mean()) if is_eos.any() else float("nan")))
        else:
            out.append(ce.mean().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="data/train_tokens_v4_128.npy")
    ap.add_argument("--val-frac", type=float, default=0.05)
    args = ap.parse_args()
    os.chdir(ROOT)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MDLMBPEV4(MDLMConfig.from_dict(ck["config"])).to(DEV).eval()
    model.load_state_dict(ck["model_state"], strict=True)
    arr = np.load(args.data, mmap_mode="r")
    n_val = max(1, int(len(arr) * args.val_frac))
    val = torch.from_numpy(np.array(arr[:n_val], dtype=np.int16)).long()
    protect = torch.tensor([0, 2, 3], device=DEV)
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "data": args.data, "n_val": n_val, "ce_vs_u": {}}
    t0 = time.time()
    for u in GRID:
        res["ce_vs_u"][str(u)] = round(float(np.mean(ce_at(model, val, u, protect))), 4)
    xs = np.array(GRID); ys = np.array([res["ce_vs_u"][str(u)] for u in GRID])
    res["ce_t0.5"] = res["ce_vs_u"]["0.5"]; res["ppl_t0.5"] = round(math.exp(res["ce_t0.5"]), 2)
    res["elbo_hat_nats"] = round(float(np.trapezoid(ys, xs)), 4)
    res["elbo_hat_ppl"] = round(math.exp(res["elbo_hat_nats"]), 1)
    e = ce_at(model, val, 0.5, protect, mask_all=True)
    n_eos = sum(x[1] for x in e); acc = sum(x[2] for x in e)
    res["eos_cf"] = {"n_eos_masked": n_eos, "top1_eos_correct": acc, "acc": round(acc / max(n_eos, 1), 4),
                     "mean_neglogp_eos": round(float(np.nanmean([x[3] for x in e])), 3),
                     "ce_nonspecial_when_all_masked": round(float(np.mean([x[0] for x in e])), 4)}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(f"results/audit_ce_{args.tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
