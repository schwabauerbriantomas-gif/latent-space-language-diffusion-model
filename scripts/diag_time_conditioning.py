"""Does the model USE the time conditioning? CE at mask ratio 0.5 with the reported t varied.
If CE barely moves when t is lied to, the time embedding is dead weight (ada_ln = 32% of the 29M block)."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/d/latent-space-language-diffusion-model/src")
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig
DEV = "cuda"
def run(ck_path, data, n_batches=40, bs=32):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = MDLMBPEV4(MDLMConfig.from_dict(ck["config"])).to(DEV).eval(); model.load_state_dict(ck["model_state"], strict=True)
    arr = np.load(data, mmap_mode="r")
    prot = torch.tensor([0, 2, 3], device=DEV)
    out = {}
    for t_rep in [0.05, 0.2, 0.5, 0.8, 0.95, "shuf"]:
        g = torch.Generator(device=DEV).manual_seed(1234); tot = n = 0
        for i in range(n_batches):
            bt = torch.from_numpy(np.ascontiguousarray(arr[i*bs:(i+1)*bs])).long().to(DEV)
            mp = (torch.rand(bt.shape, device=DEV, generator=g) < 0.5) & ~torch.isin(bt, prot)
            if t_rep == "shuf":
                tt = torch.rand(bt.shape[0], device=DEV, generator=g)
            else:
                tt = torch.full((bt.shape[0],), float(t_rep), device=DEV)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model(torch.where(mp, 1, bt), tt, return_pre_proj=True)
            sel = mp.reshape(-1); logits = F.linear(h.reshape(-1, h.shape[-1])[sel].float(), model.token_emb.weight.float())
            tot += F.cross_entropy(logits, bt.reshape(-1)[sel], reduction="sum").item(); n += sel.sum().item()
        out[str(t_rep)] = tot / n
    return out
for name, ck, data in [("ts_mdlm 29M", "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ck_ts_mdlm.pt",
                        "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ts_valid_256.npy"),
                       ("v4.1 183M", "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ck_v41.pt",
                        "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/val_v4.npy")]:
    r = run(ck, data)
    print(name, "CE@mask50% by REPORTED t:", {k: round(v, 3) for k, v in r.items()}, "| delta(true .5 -> worst lie) =",
          round(max(abs(v - r["0.5"]) for v in r.values()), 3), flush=True)
