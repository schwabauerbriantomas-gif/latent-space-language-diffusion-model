"""Held-out diagnostic of the FourRoom world model: agent-cell accuracy of imagined frames, per noise regime, train vs held-out.
Regimes: (a) planner regime = context frames intact, only the last k frames masked (k = 1, 3); (b) training regime = random mask
over the whole sequence at rate t. Reports argmax hit of the agent cell in the k-th future frame, one forward (no iterative unmasking).
Usage: python scripts/gridworld_wm_diag.py --model scratch/gwh_v4t.pt
"""
import argparse, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gwh_v4t.pt")
ap.add_argument("--no-t", action="store_true"); ap.add_argument("--heldout-seed", type=int, default=999); a = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(REPO, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["gridworld_hier.py", "--steps", "0"] + (["--no-t"] if a.no_t else [])
_ex = {"__name__": "gwh"}; exec(compile(src, "gridworld_hier.py", "exec"), _ex)
import torch, torch.nn.functional as F
torch.manual_seed(0)
DEV = "cuda"; X = _ex["X"]; T = _ex["T"]; G = _ex["G"]; AGENT = _ex["AGENT"]; MASK = _ex["MASK"]; FRAME_MASK_T = _ex["FRAME_MASK_T"]; FIDX_T = _ex["FIDX_T"]
episode, seq_from, make_model = _ex["episode"], _ex["seq_from"], _ex["make_model"]
rng_h = np.random.default_rng(a.heldout_seed)
Xh = torch.tensor(np.array([seq_from(*episode(rng_h, T)[:2]) for _ in range(512)], dtype=np.int64), device=DEV)
m = make_model(); m.load_state_dict(torch.load(a.model, map_location=DEV, weights_only=False)["mdlm"], strict=True); m.eval()

@torch.no_grad()
def hit(x, mp, t_in, k):
    """argmax of the agent cell in future frame k (0-based, frames 0..3 are context) after ONE forward."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(torch.where(mp, MASK, x), t_in, return_pre_proj=True)
    s = (4 + k) * 65; logits = F.linear(h[:, s:s + 64].float(), m.token_emb.weight.float())
    pred = logits.argmax(-1); true_cell = (x[:, s:s + 64] == AGENT).float().argmax(-1)
    agent_pred = (pred == AGENT).float().argmax(-1); return (agent_pred == true_cell).float().mean().item()

g = torch.Generator(device=DEV).manual_seed(7)
print(f"model {os.path.basename(a.model)}  |  T={T} frames/seq  |  future frames 4..{T - 1}")
print(f"{'regime':38s} {'train':>8s} {'held-out':>9s}")
for k in (0, 1, 2):
    mp = ((FIDX_T[None, :] >= 4) & (FIDX_T[None, :] <= 4 + k)) & FRAME_MASK_T[None, :]
    mp = mp.expand(512, X.shape[1]); mph = mp
    ti = torch.full((512,), float((k + 1) * 64) / (T * G * G), device=DEV)
    print(f"{f'planner: context intact, last {k + 1} frames masked':38s} {hit(X[:512], mp, ti, k):8.3f} {hit(Xh, mph, ti, k):9.3f}")
for t in (0.1, 0.3, 0.5, 0.8):
    outs = []
    for xs in (X[:512], Xh):
        mp = (torch.rand(xs.shape, device=DEV, generator=g) < t) & FRAME_MASK_T[None, :]
        ti = (mp.sum(1).float() / (T * G * G))
        outs.append(hit(xs, mp, ti, 0))          # agent cell in frame 4 (first future frame) under random masking of everything
    print(f"{f'training: random mask rate t={t} (whole seq)':38s} {outs[0]:8.3f} {outs[1]:9.3f}")
# per-cell accuracy of the whole future frame, planner regime, k=3 (what the planner actually consumes after unmasking)
@torch.no_grad()
def frame_acc(x, k):
    mp = ((FIDX_T[None, :] >= 4) & (FIDX_T[None, :] <= 4 + k)) & FRAME_MASK_T[None, :]; mp = mp.expand(512, x.shape[1])
    ti = torch.full((512,), float((k + 1) * 64) / (T * G * G), device=DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(torch.where(mp, MASK, x), ti, return_pre_proj=True)
    s = (4 + k) * 65; pred = F.linear(h[:, s:s + 64].float(), m.token_emb.weight.float()).argmax(-1)
    return (pred == x[:, s:s + 64]).float().mean().item()
print(f"{'whole-frame token acc, 4 future frames masked':38s} {frame_acc(X[:512], 3):8.3f} {frame_acc(Xh, 3):9.3f}")
# the planner's actual pipeline: frames decoded ONE BY ONE with the imagined frames committed (decode_ar), 4 rounds of unmasking
_ex["decode_ar"].__globals__["m"] = m
dec = _ex["decode_ar"](m, Xh[:512].clone(), _ex["Layout"](4, 4))
for k in (0, 1, 2, 3):
    s = (4 + k) * 65; pred = dec[:, s:s + 64]; true_cell = (Xh[:512, s:s + 64] == AGENT).float().argmax(-1)
    agent_pred = (pred == AGENT).float().argmax(-1)
    print(f"planner pipeline (sequential decode, held-out): agent cell at t+{k + 1}: hit {(agent_pred == true_cell).float().mean().item():.3f}   whole-frame acc {(pred == Xh[:512, s:s + 64]).float().mean().item():.3f}")
