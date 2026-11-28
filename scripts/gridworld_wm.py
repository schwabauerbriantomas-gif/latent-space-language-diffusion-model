"""Token gridworld (discrete FourRoom + distractor): does the H-JEPA control recipe transfer to the MDLM?

H-JEPA (Zhang, Terver, Rabbat, LeCun, Balestriero; arXiv 2610.06805): action-conditioned JEPA world model trained with
latent L2 prediction + SIGReg, planned top-down by minimising ||z_hat_H - g||^2 under candidate action sequences.
Here the same backbone (MDLMBPEV4, small) is trained two ways on the SAME trajectories:
  mdlm : masked diffusion (ELBO) over frame tokens, action tokens always visible  -> p(frames | actions, past)
  jepa : H-JEPA level-1 style: predict frame t+1 latents from frames <= t (+ actions), EMA target encoder, VICReg
Planning is flat (one level), closed-loop, exhaustive over the 5^3 candidate action triples per step:
  *_latent   : cost = ||mean_h(frame H) - mean_h(goal frame)||^2   (H-JEPA eq. 4, level-1 cost space)
  mdlm_token : cost = -log p(AGENT at goal cell | imagined final frame)   (probabilistic cost, only a generative model gives it)
  mdlm_decoded: decode the imagined final frame (8 unmasking rounds) and score it with the maze's own metric (BFS dist)
Random policy and BFS shortest path bound the scale. Success is bucketed by initial BFS distance (the level-1
cost-geometry problem H-JEPA reports: flat costs are uninformative far from the goal).
Run: python scripts/gridworld_wm.py [--steps 1500] [--configs 100]
"""
import argparse, copy, json, sys, time
from collections import deque
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--n-traj", type=int, default=20000); ap.add_argument("--configs", type=int, default=100)
ap.add_argument("--budget", type=int, default=25); ap.add_argument("--H", type=int, default=3)
ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--rounds-ar", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--variants", default="random,jepa_latent,mdlm_latent,mdlm_token,mdlm_decoded_ar")
ap.add_argument("--save", default="")
ap.add_argument("--out", default="results/gridworld_wm.json")
args = ap.parse_args()
torch.manual_seed(args.seed)
DEV = "cuda"

# ---------------------------------------------------------------- environment
G = 8
PAD, MASK, BOS, EOS, UNK, EMPTY, WALL, AGENT, GOAL, DIST = range(10)
ACT = {10: (-1, 0), 11: (1, 0), 12: (0, -1), 13: (0, 1), 14: (0, 0)}
ACTS = list(ACT); V = 15
WALLS = np.zeros((G, G), bool); WALLS[4, :] = True; WALLS[:, 4] = True
for (r, c) in [(4, 2), (4, 6), (2, 4), (6, 4)]:
    WALLS[r, c] = False
FREE = [(r, c) for r in range(G) for c in range(G) if not WALLS[r, c]]

def move(pos, a):
    dr, dc = ACT[a]; r, c = pos[0] + dr, pos[1] + dc
    return (r, c) if (0 <= r < G and 0 <= c < G and not WALLS[r, c]) else pos

def render(agent, goal, distr):
    f = np.full((G, G), EMPTY); f[WALLS] = WALL; f[goal] = GOAL
    if distr is not None: f[distr] = DIST
    f[agent] = AGENT
    return f.flatten()

def bfs(src):
    d = {src: 0}; q = deque([src])
    while q:
        p = q.popleft()
        for a in ACTS[:4]:
            n = move(p, a)
            if n not in d:
                d[n] = d[p] + 1; q.append(n)
    return d

def episode(rng, T, start=None, goal=None):
    start = start or FREE[rng.integers(len(FREE))]
    goal = goal or FREE[rng.integers(len(FREE))]
    while goal == start:
        goal = FREE[rng.integers(len(FREE))]
    distr = FREE[rng.integers(len(FREE))]
    frames, acts, pos = [], [], start
    for t in range(T):
        frames.append(render(pos, goal, distr))
        if t == T - 1:
            break
        a = int(ACTS[rng.integers(5)]); acts.append(a); pos = move(pos, a)
        if rng.random() < 0.05: distr = FREE[rng.integers(len(FREE))]
        elif rng.random() < 0.7: distr = move(distr, ACTS[rng.integers(4)])
    return np.array(frames), np.array(acts), start, goal

def seq_from(frames, acts):
    out = []
    for i, f in enumerate(frames):
        out.extend(f.tolist())
        if i < len(acts):
            out.append(int(acts[i]))
    return out

# ---------------------------------------------------------------- data (8-frame trajectories -> 519 tokens)
T = 8; LEN = T * G * G + (T - 1)
fidx = np.full(LEN, -1)                       # frame index of each position (-1 = action)
for i in range(T):
    fidx[i * 65:i * 65 + 64] = i
FRAME_MASK_T = torch.tensor(fidx >= 0, device=DEV)
FIDX_T = torch.tensor(fidx, device=DEV)
rng = np.random.default_rng(args.seed)
X = np.array([seq_from(*episode(rng, T)[:2]) for _ in range(args.n_traj)], dtype=np.int64)
X = torch.tensor(X, device=DEV)
print("data", X.shape, "agent-cell entropy check: mean frames with agent", float((X == AGENT).float().sum(1).mean()), flush=True)

# ---------------------------------------------------------------- models
def make_model():
    return MDLMBPEV4(MDLMConfig(vocab_size=V, d_model=128, n_heads=4, n_layers=4, max_seq_len=640, d_ff=256, dropout=0.0)).to(DEV)

def optimizer(m):
    dec, nodec = [], []
    for n, p in m.named_parameters():
        (nodec if p.ndim < 2 or "ada_ln" in n else dec).append(p)
    return torch.optim.AdamW([{"params": dec, "weight_decay": 0.01}, {"params": nodec, "weight_decay": 0.0}], lr=3e-4)

def vicreg(z):
    zc = z - z.mean(0); std = torch.sqrt(z.var(0) + 1e-4)
    cov = (zc.T @ zc) / (z.shape[0] - 1); off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean(), off.pow(2).sum() / z.shape[1]

def train_mdlm(m, steps):
    opt = optimizer(m); g = torch.Generator(device=DEV).manual_seed(1); hist = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (args.bs,), device=DEV, generator=g); x = X[idx]
        t = torch.rand(args.bs, 1, device=DEV, generator=g)
        mp = (torch.rand(x.shape, device=DEV, generator=g) < t) & FRAME_MASK_T
        t_in = mp.sum(1).float() / (T * G * G)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.where(mp, MASK, x), t_in, return_pre_proj=True)
        logits = F.linear(h[mp].float(), m.token_emb.weight.float())
        loss = F.cross_entropy(logits, x[mp])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0: hist.append(round(loss.item(), 4)); print(f"  mdlm step {step} loss {loss.item():.4f}", flush=True)
    # diagnostics: agent-cell accuracy of the imagined next frame (1-step) and 3 frames ahead (one-shot)
    m.eval(); g = torch.Generator(device=DEV).manual_seed(7)
    with torch.no_grad():
        idx = torch.randint(0, X.shape[0], (512,), device=DEV, generator=g); x = X[idx]
        for k in (1, 3):
            mp = ((FIDX_T[None, :] >= 4) & (FIDX_T[None, :] <= 4 + k - 1)) & FRAME_MASK_T[None, :]   # frames 4..4+k-1 masked, 0..3 visible
            mp = mp.expand_as(x)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m(torch.where(mp, MASK, x), torch.full((x.shape[0],), float(k) / T, device=DEV), return_pre_proj=True)
            logits = F.linear(h[:, (4 + k - 1) * 65:(4 + k - 1) * 65 + 64].float(), m.token_emb.weight.float())
            pred = logits.argmax(-1)
            true_cell = (x[:, (4 + k - 1) * 65:(4 + k - 1) * 65 + 64] == AGENT).float().argmax(-1)
            prev_cell = (x[:, 3 * 65:3 * 65 + 64] == AGENT).float().argmax(-1)
            acc = (pred[torch.arange(x.shape[0], device=DEV), true_cell] == AGENT).float().mean().item()
            agent_pred = (pred == AGENT).float().argmax(-1); hit = (agent_pred == true_cell).float().mean().item()
            print(f"  diag: {k}-step-ahead agent cell: P(true cell=AGENT)={acc:.3f}  argmax-cell hit={hit:.3f}  (copy-previous baseline {(prev_cell == true_cell).float().mean().item():.3f})", flush=True)
            hist.append(f"diag{k}step_hit={hit:.3f}")
    m.train()
    return hist

def train_jepa(m, steps):
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = optimizer(m); g = torch.Generator(device=DEV).manual_seed(1); hist = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (args.bs,), device=DEV, generator=g); x = X[idx]
        j = torch.randint(0, T - 1, (args.bs,), device=DEV, generator=g)         # last visible frame
        mp = ((FIDX_T[None, :] > j[:, None]) & FRAME_MASK_T[None, :])
        t_in = mp.sum(1).float() / (T * G * G)
        sel = (FIDX_T[None, :] == (j + 1)[:, None])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.where(mp, MASK, x), t_in, return_pre_proj=True)
            with torch.no_grad():
                ht = ema(x, torch.zeros(args.bs, device=DEV), return_pre_proj=True)
        z_hat = (h.float() * sel[..., None]).sum(1) / (G * G)
        z_tgt = (ht.float() * sel[..., None]).sum(1) / (G * G)
        lv, lc = vicreg(h.float()[mp])
        loss = ((z_hat - z_tgt) ** 2).mean() + lv + 0.04 * lc
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()):
                pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
        if step % 250 == 0: hist.append(round(loss.item(), 4)); print(f"  jepa step {step} loss {loss.item():.4f} mse {((z_hat - z_tgt) ** 2).mean().item():.4f}", flush=True)
    return hist, ema

# ---------------------------------------------------------------- planning (closed loop, flat, exhaustive candidates)
CTX_F = 5; CTX_LEN = CTX_F * 65 - 1                  # 324
CANDS = torch.tensor([[a, b, c] for a in ACTS for b in ACTS for c in ACTS], device=DEV)   # [125, 3]
H = args.H

def build_batch(ctx, cands):
    n = cands.shape[0]
    seq = torch.full((n, CTX_LEN + H * 65), MASK, dtype=torch.long, device=DEV)
    seq[:, :CTX_LEN] = torch.tensor(ctx, device=DEV)
    for h in range(H):
        seq[:, CTX_LEN + h * 65] = cands[:, h]         # action token; the 64 masked cells follow
    return seq

FUT_START = CTX_LEN + (H - 1) * 65 + 1                 # first cell of the final imagined frame
FUT_POS = slice(FUT_START, FUT_START + G * G)
T_IN = (H * G * G) / (T * G * G)

def frame_latent(m, frame_tokens):
    x = torch.tensor(frame_tokens, dtype=torch.long, device=DEV)[None]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return m(x, torch.zeros(1, device=DEV), return_pre_proj=True)[0].float().mean(0)

def decode_final_frame(m, seq):
    seq = seq.clone()
    mp = (FIDX_EVAL >= CTX_F)[None, :].expand_as(seq).clone()      # future frame positions only
    for r in range(args.rounds):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.where(mp, MASK, seq), torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
        logits = F.linear(h.float(), m.token_emb.weight.float())
        probs = logits.softmax(-1)
        for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT):
            probs[..., tok] = 0.0
        conf, arg = probs.max(-1)
        conf = conf.masked_fill(~mp, -1.0)
        seq = torch.where(mp, arg, seq)
        k = max(int(mp.sum(1).float().mean().item() * (1.0 / (args.rounds - r))), 1)
        top = conf.topk(k, dim=1).indices
        mp.scatter_(1, top, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(torch.where(mp, MASK, seq), torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
    logits = F.linear(h.float(), m.token_emb.weight.float())
    for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT):
        logits[..., tok] = float("-inf")
    return torch.where(mp, logits.argmax(-1), seq)

def decode_autoregressive(m, seq):
    """Generative rollout JEPA cannot do: imagine frame by frame — decode future frame h with the committed
    frames < h as context, commit its tokens, continue. Returns the final frame [n, 64]."""
    seq = seq.clone(); fut = (FIDX_EVAL >= CTX_F)[None, :].expand_as(seq)
    for h in range(H):
        mp = (FIDX_EVAL == CTX_F + h)[None, :].expand_as(seq).clone()
        for r in range(args.rounds_ar):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hh = m(torch.where(mp | (fut & ~mp & (FIDX_EVAL[None, :] > CTX_F + h)), MASK, seq),
                       torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
            logits = F.linear(hh.float(), m.token_emb.weight.float())
            probs = logits.softmax(-1)
            for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT):
                probs[..., tok] = 0.0
            conf, arg = probs.max(-1); conf = conf.masked_fill(~mp, -1.0)
            seq = torch.where(mp, arg, seq)
            k = max(int(mp.sum(1).float().mean().item() / (args.rounds_ar - r)), 1)
            mp.scatter_(1, conf.topk(k, dim=1).indices, False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hh = m(torch.where(mp | (fut & ~mp & (FIDX_EVAL[None, :] > CTX_F + h)), MASK, seq),
                   torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
        logits = F.linear(hh.float(), m.token_emb.weight.float())
        for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT):
            logits[..., tok] = float("-inf")
        seq = torch.where(mp, logits.argmax(-1), seq)
    return seq[:, FUT_POS]

FIDX_EVAL = None
def init_eval_layout():
    global FIDX_EVAL
    L = CTX_LEN + H * 65
    fi = np.full(L, -1)
    for i in range(CTX_F): fi[i * 65:i * 65 + 64] = i
    for h in range(H): fi[CTX_LEN + h * 65 + 1: CTX_LEN + h * 65 + 65] = CTX_F + h
    FIDX_EVAL = torch.tensor(fi, device=DEV)

def run_policy(variant, m, ema, cfgs):
    n_fwd = 0; succ = 0; steps_used = []; per_bucket = {}
    for (start, goal) in cfgs:
        rng_e = np.random.default_rng(hash((start, goal)) % (2 ** 32))
        frames, acts, pos = [render(start, goal, None)], [], start
        distr = FREE[rng_e.integers(len(FREE))]; frames[0] = render(start, goal, distr)
        dist_goal = bfs(goal); d0 = dist_goal[start]; reached = False
        for s in range(args.budget):
            pad = max(0, CTX_F - len(frames))
            ctx_frames = ([frames[0]] * pad + frames)[-CTX_F:]
            ctx_acts = acts[-(CTX_F - 1):] if len(acts) >= CTX_F - 1 else ([14] * (CTX_F - 1 - len(acts)) + acts)
            ctx = seq_from(ctx_frames, ctx_acts)
            if variant == "random":
                a = int(ACTS[rng_e.integers(5)])
            else:
                seq = build_batch(ctx, CANDS)
                if variant in ("mdlm_decoded", "mdlm_decoded_ar"):
                    if variant == "mdlm_decoded":
                        fin = decode_final_frame(m, seq)[:, FUT_POS]; n_fwd += args.rounds + 1
                    else:
                        fin = decode_autoregressive(m, seq); n_fwd += H * (args.rounds_ar + 1)
                    cells = (fin == AGENT).float().argmax(-1)                          # first cell claimed as agent
                    has = (fin == AGENT).any(-1)
                    cost = torch.tensor([dist_goal.get((int(c // G), int(c % G)), 99) for c in cells.tolist()], device=DEV, dtype=torch.float32)
                    cost = torch.where(has, cost, torch.full_like(cost, 99.0))
                elif variant in ("mdlm_latent", "jepa_latent"):
                    enc = m if variant == "mdlm_latent" else ema
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = m(seq, torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
                    z = h[:, FUT_POS].float().mean(1); n_fwd += 1
                    g = frame_latent(enc, render(goal, goal, distr))
                    cost = ((z - g) ** 2).sum(1)
                elif variant == "mdlm_token":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = m(seq, torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
                    n_fwd += 1
                    logits = F.linear(h[:, FUT_POS].float(), m.token_emb.weight.float())
                    cost = -F.log_softmax(logits, -1)[:, goal[0] * G + goal[1], AGENT]
                else:
                    raise ValueError(variant)
                a = int(CANDS[cost.argmin().item(), 0].item())
            acts.append(a); pos = move(pos, a)
            if rng_e.random() < 0.05: distr = FREE[rng_e.integers(len(FREE))]
            elif rng_e.random() < 0.7: distr = move(distr, ACTS[rng_e.integers(4)])
            frames.append(render(pos, goal, distr))
            if pos == goal:
                reached = True; break
        succ += reached; steps_used.append(len(acts))
        b = "short(<=4)" if d0 <= 4 else ("mid(5-9)" if d0 <= 9 else "long(>=10)")
        per_bucket.setdefault(b, []).append(reached)
    res = {"success": round(succ / len(cfgs), 3), "mean_steps": round(sum(steps_used) / len(steps_used), 1),
           "fwd_per_step": round(n_fwd / sum(steps_used), 2),
           "by_bucket": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_bucket.items())}}
    return res

# ---------------------------------------------------------------- main
init_eval_layout()
report = {"args": vars(args)}
print("training mdlm...", flush=True); t0 = time.time(); mdlm = make_model(); report["mdlm_loss"] = train_mdlm(mdlm, args.steps); report["mdlm_train_s"] = round(time.time() - t0)
print("training jepa...", flush=True); t0 = time.time(); jepa = make_model(); report["jepa_loss"], jepa_ema = train_jepa(jepa, args.steps); report["jepa_train_s"] = round(time.time() - t0)
if args.save:
    torch.save({"config": mdlm.__class__.__name__, "mdlm": mdlm.state_dict(), "jepa": jepa.state_dict(), "jepa_ema": jepa_ema.state_dict()}, args.save)
rng_c = np.random.default_rng(123)
cfgs = []
while len(cfgs) < args.configs:
    s, g = FREE[rng_c.integers(len(FREE))], FREE[rng_c.integers(len(FREE))]
    if s != g: cfgs.append(((int(s[0]), int(s[1])), (int(g[0]), int(g[1]))))
oracle = [bfs(g)[s] for s, g in cfgs]
report["bfs_oracle_mean_steps"] = round(float(np.mean(oracle)), 1)
for variant in args.variants.split(","):
    t0 = time.time(); report[variant] = run_policy(variant, mdlm, jepa_ema, cfgs); report[variant]["eval_s"] = round(time.time() - t0)
    print(variant, report[variant], flush=True)
json.dump(report, open(args.out, "w"), indent=1)
print("saved", args.out)
