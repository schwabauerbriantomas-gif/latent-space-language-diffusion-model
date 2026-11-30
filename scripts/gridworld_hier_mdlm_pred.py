"""MDLM backbone as the encoder of a JEPA-style latent predictor ("MDLM + predictor como H-JEPA").

The MDLM backbone (4L d128, ~0.9M) trained by masked diffusion (--load = a gridworld_hier checkpoint: gwh_G8.pt = joint
rollable head, gwh_E3_*.pt = tokens only, gwh_head_push2.pt / gwh_head_door4.pt) is FROZEN and used exactly as H-JEPA's
encoder: z_t = mean hidden state of frame t (single frame, t=0, `encode` of gridworld_hier_jepa2.py). On top:
  predictor P (MLP 0.8M, residual): (z_t, a_t) -> z_{t+1}, trained with the JEPA losses on the FROZEN latents
  (MSE to z_{t+1} + linear probe -> agent cell (+ block cell in push), 1-step and 3-step unrolled), 3000 steps.
  planning: the H-JEPA harness unchanged (run_policy of gridworld_hier_jepa2.py): 125 chunks rolled in latent space,
  10 forwards per decision, NO frame construction. Variants: jepa_hier_sym_exp (E[BFS]) and jepa_hier_sym (argmax).
Isolates the question: is JEPA's Push/Door result a property of latent prediction itself, or of the JEPA-trained encoder?
"""
import argparse, json, os, sys, time
import numpy as np
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_own = argparse.ArgumentParser()
_own.add_argument("--load", required=True, help="gridworld_hier checkpoint (.pt) with the 'mdlm' backbone")
_own.add_argument("--env", default="fourroom", choices=["fourroom", "push", "door"]); _own.add_argument("--distractor-tp", type=float, default=0.05)
_own.add_argument("--steps", type=int, default=3000); _own.add_argument("--configs", type=int, default=100); _own.add_argument("--budget", type=int, default=25)
_own.add_argument("--path-w", type=float, default=0.3); _own.add_argument("--variants", default="jepa_hier_sym_exp,jepa_hier_sym")
_own.add_argument("--load-p", default="", help="eval only: .pt saved by this script (P + probe); use with --steps 0"); _own.add_argument("--tag", default="mdlm_pred"); _own.add_argument("--seed", type=int, default=0); _own.add_argument("--diag", action="store_true")
_own.add_argument("--ctx", type=int, default=1, choices=[1, 3], help="encoder regime: 1 = JEPA's (single frame, t=0); 3 = the MDLM head's roll regime (3 history frames visible, 3 fully masked frames after, t_in=192/576, pooled hidden of the 3rd frame, neutral action token)")
args = _own.parse_args()
sys.argv = ["gridworld_hier_jepa2.py", "--env", args.env, "--distractor-tp", str(args.distractor_tp), "--configs", str(args.configs), "--budget", str(args.budget), "--path-w", str(args.path_w), "--variants", args.variants] + (["--diag"] if args.diag else [])
J = {"__name__": "jepa2_prefix", "__file__": os.path.join(_repo, "scripts", "gridworld_hier_jepa2.py")}
_src = open(os.path.join(_repo, "scripts", "gridworld_hier_jepa2.py")).read().split('report = {"args": vars(A)}')[0]
if args.ctx == 3:   # the regime-3 encoder needs the frame HISTORY: run_policy encodes from its `frames` list, heldout from rows of Xh
    assert _src.count("z0 = encode(E1, fr_now)") == 1 and _src.count("z = encode(E, frame(Xh, 4))") == 1
    _src = _src.replace("z0 = encode(E1, fr_now)", "z0 = encode_hist(E1, frames)").replace("z = encode(E, frame(Xh, 4))", "z = encode_hist_rows(E, Xh, 4)")
exec(compile(_src, "gridworld_hier_jepa2.py", "exec"), J)
import torch, torch.nn.functional as F
DEV, G, T, X, bs, D_MODEL, N_OUT, ENV = J["DEV"], J["G"], J["T"], J["X"], J["bs"], J["D_MODEL"], J["N_OUT"], J["ENV"]
encode, Pred, acts_between, frame_cell, block_cell, pA, heldout, run_policy = J["encode"], J["Pred"], J["acts_between"], J["frame_cell"], J["block_cell"], J["pA"], J["heldout"], J["run_policy"]
MASK, EMPTY = J["_ex"]["MASK"], J["_ex"]["EMPTY"]
def encode_hist(E, frames):
    """Regime-3 state of the current frame from the episode's real frame history (>=1 frame; padded with the first frame)."""
    fs = [np.asarray(f).ravel() for f in frames]; h = ([fs[0]] * 2 + fs)[-3:]
    row = np.concatenate([h[0], [14], h[1], [14], h[2]]).astype(np.int64)
    return encode_hist_rows(E, torch.tensor(row, dtype=torch.long, device=DEV)[None], 2)[0]
def encode_hist_rows(E, rows, t):
    """rows [B, L] token sequences (65 per frame); z of frame t from the 3-frame context [t-2, t-1, t] + 3 fully masked frames (the roll regime)."""
    hist = torch.stack([J["frame"](rows, t - 2), J["frame"](rows, t - 1), J["frame"](rows, t)], 1)      # [B, 3, 64]
    seq = torch.full((rows.shape[0], 6 * 65), MASK, dtype=torch.long, device=DEV)
    for k in range(3): seq[:, k * 65:k * 65 + 64] = hist[:, k]; seq[:, k * 65 + 64] = 14
    for k in (3, 4, 5): seq[:, k * 65 + 64] = 14
    mp = (J["_ex"]["FIDX_T"][None, :seq.shape[1]] > 2) & J["_ex"]["FRAME_MASK_T"][None, :seq.shape[1]]; t_in = mp.sum(1).float() / (T * G * G)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16): hh = E(torch.where(mp, MASK, seq), t_in, return_pre_proj=True)
    return hh[:, 2 * 65:2 * 65 + 64].float().mean(1)
J["encode_hist"] = encode_hist; J["encode_hist_rows"] = encode_hist_rows
report = {"args": vars(args)}
M = J["make_model"](); ck = torch.load(args.load, map_location=DEV, weights_only=False); M.load_state_dict(ck["mdlm"]); M.eval()
for p_ in M.parameters(): p_.requires_grad_(False)
report["params"] = {"E (frozen MDLM backbone)": sum(p.numel() for p in M.parameters()), "P": None}
# ---- cache the frozen latents of every frame of the training data: Z[j] = encode(frame j of every row) [N, d]
t0 = time.time(); N = X.shape[0]
with torch.no_grad():
    if args.ctx == 1: Z = torch.stack([torch.cat([encode(M, J["frame"](X[i:i + 512], j)) for i in range(0, N, 512)]) for j in range(T)])   # [T, N, d]
    else: Z = torch.stack([torch.zeros(N, D_MODEL, device=DEV)] * 2 + [torch.cat([encode_hist_rows(M, X[i:i + 512], j) for i in range(0, N, 512)]) for j in range(2, T)])   # frames 0,1 have no 3-frame history: unused (j >= 2 below)
if args.ctx == 3: Z = Z[2:]   # index shift: Z[j-2] = state of frame j
print(f"cached latents: Z {tuple(Z.shape)} in {time.time() - t0:.0f}s", flush=True)
# ---- probe-only baseline (no predictor): can a linear probe read the agent cell from the frozen z_t?
g = torch.Generator(device=DEV).manual_seed(1); torch.manual_seed(args.seed)
probe = torch.nn.Linear(D_MODEL, N_OUT).to(DEV); P = Pred(1).to(DEV); report["params"]["P"] = sum(p.numel() for p in P.parameters())
opt = torch.optim.AdamW(P.parameters(), lr=3e-4, weight_decay=0.01); popt = torch.optim.AdamW(probe.parameters(), lr=3e-3); base = 3e-4
hist = []; RT = J["A"].roll_train
def cells_of(j, idx): fr = J["frame_gather"](X[idx], j); c = frame_cell(fr); return c, (block_cell(fr) if ENV == "push" else None)
def probe_loss(z, j, idx):
    c, b = cells_of(j, idx); l = F.cross_entropy(pA(probe(z)), c)
    if ENV == "push": l = l + F.cross_entropy(probe(z)[:, G * G:], b)
    return l, c, b
if args.load_p:   # eval only: restore the trained predictor + probe, skip training
    ckp = torch.load(args.load_p, map_location=DEV, weights_only=False); P.load_state_dict(ckp["P"]); probe.load_state_dict(ckp["probe"]); print("loaded P/probe from", args.load_p)
for step in range(1, (0 if args.load_p else args.steps) + 1):
    idx = torch.randint(0, N, (bs,), device=DEV, generator=g); j = torch.randint(2 if args.ctx == 3 else 0, T - RT, (bs,), device=DEV, generator=g); jo = j - (2 if args.ctx == 3 else 0)   # jo: Z index
    z0 = Z[jo, idx]; zt = Z[jo + 1, idx]
    z1 = P(z0, acts_between(X[idx], j, 1))
    loss = ((z1 - zt) ** 2).mean() + probe_loss(z1, j + 1, idx)[0]
    zr = z0
    for k in range(RT): zr = P(zr, acts_between(X[idx], j + k, 1))
    loss = loss + ((zr - Z[jo + RT, idx]) ** 2).mean() + probe_loss(zr, j + RT, idx)[0]
    opt.zero_grad(); popt.zero_grad(); loss.backward(); opt.step(); popt.step()
    if step > args.steps * 0.7:
        for pg in opt.param_groups: pg["lr"] = base * (args.steps - step) / (args.steps * 0.3)
    if step % 500 == 0:
        with torch.no_grad():
            acc1 = (pA(probe(z1)).argmax(-1) == cells_of(j + 1, idx)[0]).float().mean().item(); accr = (pA(probe(zr)).argmax(-1) == cells_of(j + RT, idx)[0]).float().mean().item()
            z0h = Z[j, idx]; acc_z0 = (pA(probe(z0h)).argmax(-1) == cells_of(j, idx)[0]).float().mean().item()
        hist.append(round(loss.item(), 4)); print(f"  step {step} loss {loss.item():.4f}  probe-acc@1 {acc1:.3f}  @3(unrolled) {accr:.3f}  probe on z_t itself {acc_z0:.3f}", flush=True)
report["loss"] = hist
if not args.load_p:
    torch.save({"mdlm": args.load, "P": P.state_dict(), "probe": probe.state_dict()}, os.path.join(_repo, "results", f"gridworld_hier_{args.tag}.pt"))
L1 = (M, M, P, probe)
rng_c = np.random.default_rng(123); cfgs = []
while len(cfgs) < args.configs:
    if ENV == "door": s_, g_ = J["LEFT"][rng_c.integers(len(J["LEFT"]))], J["RIGHT"][rng_c.integers(len(J["RIGHT"]))]
    else: s_, g_ = J["FREE"][rng_c.integers(len(J["FREE"]))], J["FREE"][rng_c.integers(len(J["FREE"]))]
    if s_ != g_:
        aux0 = J["init_aux"](rng_c, s_, g_)
        if ENV == "push" and J["_ex"]["push_dist"]((int(g_[0]), int(g_[1]))).get(((int(s_[0]), int(s_[1])), aux0["block"]), 99) >= 99: continue
        if ENV != "push" or aux0["block"] not in (s_, g_): cfgs.append(((int(s_[0]), int(s_[1])), (int(g_[0]), int(g_[1])), aux0))
report["heldout_imagination_L1"] = heldout(M, P, probe, 1, cfgs); print("held-out imagination (stride 1, t+1..t+4, agent cell):", report["heldout_imagination_L1"], flush=True)
for v in args.variants.split(","):
    J["TRACE"].update(n=0, agent_ok=0, block_ok=0, p_agent_true=0.0, p_block_true=0.0); report[v] = run_policy(v, L1, L1, cfgs)
    if J["TRACE"]["n"]: report[v]["gwh_trace"] = {**J["TRACE"], "agent_acc": round(J["TRACE"]["agent_ok"] / J["TRACE"]["n"], 4), "block_acc": round(J["TRACE"]["block_ok"] / max(1, J["TRACE"]["n"]), 4), "p_agent_true_mean": round(J["TRACE"]["p_agent_true"] / J["TRACE"]["n"], 4), "p_block_true_mean": round(J["TRACE"]["p_block_true"] / max(1, J["TRACE"]["n"]), 4)}
out = os.path.join(_repo, "results", f"gridworld_hier_{args.tag}.json"); json.dump(report, open(out, "w"), indent=1); print("wrote", out)
