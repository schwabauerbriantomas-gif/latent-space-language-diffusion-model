"""H-JEPA-style hierarchical planning vs the MDLM hierarchical planner on FourRoom (direct, same everything else).

Same data (20K random episodes, seed as gridworld_hier), same backbone (MDLMBPEV4 4L d128, ~0.9M), same 3000 training steps,
same candidate structure as the MDLM planner: level 1 = 125 chunks of 3 actions, keep k=3; level 2 = each extended with 125
chunks of 3 more actions (horizon 6); execute the FIRST action and replan; budget 25; the same 100 configurations.

JEPA world models (H-JEPA, arXiv 2610.06805, level-1 recipe): the backbone predicts the latents of the masked future
frame(s) from the visible context + action tokens; target = EMA encoder on the real sequence; loss L2 + VICReg. Two strides,
as H-JEPA uses one JEPA per level: stride 1 (frame t+1 from <= t) and stride 2 (frame t+2 from <= t).
Costs:
  latent : ||z_H - g||^2 with g = EMA latent of the goal frame (H-JEPA eq. 4)         -> "H-JEPA as published"
  sym    : linear probe on the predicted latent -> agent cell -> BFS (argmax)          -> same readout as the MDLM planner
  sym_exp: probe softmax -> E[BFS] (the same expected-cost readout that took the MDLM 70 -> 88 %)
Variants: jepa_hier_latent (stride-1 model for both levels), jepa_hier2_latent (stride-2 model for level 2),
jepa_hier_sym, jepa_hier_sym_exp, jepa_hier2_sym_exp, jepa_flat_latent (no hierarchy, reference).
"""
import argparse, copy, json, os, sys, time
import numpy as np
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_own = argparse.ArgumentParser()
_own.add_argument("--variants", default="jepa_hier_latent,jepa_hier2_latent,jepa_hier_sym,jepa_hier_sym_exp,jepa_hier2_sym_exp,jepa_flat_latent")
_own.add_argument("--steps", type=int, default=3000); _own.add_argument("--configs", type=int, default=100); _own.add_argument("--budget", type=int, default=25)
_own.add_argument("--tag", default="jepa_hier"); _own.add_argument("--save", default=""); _own.add_argument("--load", default="")
_own.add_argument("--k-top", type=int, default=3); _own.add_argument("--subgoal-w", type=float, default=0.3); _own.add_argument("--ctx-f", type=int, default=3)
_own.add_argument("--H", type=int, default=3); _own.add_argument("--H2", type=int, default=3); _own.add_argument("--anneal", type=float, default=0.3)
A = _own.parse_args()
src = open(os.path.join(_repo, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["gridworld_hier.py", "--steps", "0"]
_ex = {"__name__": "gwh_prefix"}; exec(compile(src, "gridworld_hier.py", "exec"), _ex)
import torch, torch.nn.functional as F
G, T, DEV = _ex["G"], _ex["T"], _ex["DEV"]; X = _ex["X"]; FIDX_T, FRAME_MASK_T, MASK, AGENT = _ex["FIDX_T"], _ex["FRAME_MASK_T"], _ex["MASK"], _ex["AGENT"]
make_model, optimizer, Layout, CANDS, build_batch = _ex["make_model"], _ex["optimizer"], _ex["Layout"], _ex["CANDS"], _ex["build_batch"]
bfs, move, render, episode, seq_from, FREE, ACTS = _ex["bfs"], _ex["move"], _ex["render"], _ex["episode"], _ex["seq_from"], _ex["FREE"], _ex["ACTS"]
args_bs = 64

def vicreg(z):
    zc = z - z.mean(0); std = torch.sqrt(z.var(0) + 1e-4)
    cov = (zc.T @ zc) / (z.shape[0] - 1); off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean(), off.pow(2).sum() / z.shape[1]

def train_jepa(m, stride, steps):
    """Action-conditioned JEPA with the MDLM backbone: predict the latents of frame j+stride from frames <= j (+ actions)."""
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = optimizer(m); base_lr = 3e-4; g = torch.Generator(device=DEV).manual_seed(1); hist = []
    probe = torch.nn.Linear(m.token_emb.weight.shape[1], G * G).to(DEV); popt = torch.optim.AdamW(probe.parameters(), lr=3e-3)
    d_model = m.token_emb.weight.shape[1]
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (args_bs,), device=DEV, generator=g); x = X[idx]
        j = torch.randint(0, T - stride, (args_bs,), device=DEV, generator=g)
        mp = (FIDX_T[None, :] > j[:, None]) & FRAME_MASK_T[None, :]
        t_in = mp.sum(1).float() / (T * G * G)
        sel = (FIDX_T[None, :] == (j + stride)[:, None])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.where(mp, MASK, x), t_in, return_pre_proj=True)
            with torch.no_grad(): ht = ema(x, torch.zeros(args_bs, device=DEV), return_pre_proj=True)
        z_hat = (h.float() * sel[..., None]).sum(1) / (G * G); z_tgt = (ht.float() * sel[..., None]).sum(1) / (G * G)
        lv, lc = vicreg(h.float()[mp])
        cells = (((x == AGENT) & sel).float().argmax(-1) - (j + stride) * 65).clamp(0, G * G - 1)   # agent cell inside frame j+stride
        loss = ((z_hat - z_tgt) ** 2).mean() + lv + 0.04 * lc + F.cross_entropy(probe(z_hat), cells)
        opt.zero_grad(); popt.zero_grad(); loss.backward(); opt.step(); popt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()): pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
        if A.anneal > 0 and step > steps * (1 - A.anneal):
            frac = (steps - step) / (steps * A.anneal)
            for pg in opt.param_groups: pg["lr"] = base_lr * frac
        if step % 500 == 0:
            with torch.no_grad(): acc = (probe(z_hat).argmax(-1) == cells).float().mean().item()
            hist.append(round(loss.item(), 4)); print(f"  jepa(s{stride}) step {step} loss {loss.item():.4f} mse {((z_hat - z_tgt) ** 2).mean().item():.4f} probe-acc {acc:.3f}", flush=True)
    return hist, ema, probe

def z_of(m, seq, lay, frame_h):
    """One forward: mean hidden state over the cells of future frame frame_h (the predicted latent of that frame)."""
    mp = seq == MASK; t_in = mp.sum(1).float() / (T * G * G)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(seq, t_in, return_pre_proj=True)
    return h[:, lay.frame_slice(frame_h)].float().mean(1)

def frame_latent(ema, frame_tokens):
    x = torch.tensor(frame_tokens, dtype=torch.long, device=DEV)[None]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return ema(x, torch.zeros(1, device=DEV), return_pre_proj=True)[0].float().mean(0)

D_BFS = lambda dist_goal: torch.tensor([dist_goal.get((c // G, c % G), 99) for c in range(G * G)], device=DEV, dtype=torch.float32)

def run_policy(variant, models, cfgs):
    hierarchical = variant.startswith("jepa_hier"); two = "hier2" in variant
    readout = "latent" if variant.endswith("latent") else ("exp" if variant.endswith("exp") else "sym")
    m1, ema1, probe1 = models["s1"]; m2, ema2, probe2 = models["s2"] if two else models["s1"]
    ctx_f = A.ctx_f; lay1 = Layout(ctx_f, A.H); lay2 = Layout(ctx_f, A.H + A.H2)
    n_fwd = 0; succ = 0; steps_used = []; per_bucket = {}; t_dec = []
    for (start, goal) in cfgs:
        rng_e = np.random.default_rng(hash((start, goal)) % (2 ** 32))
        frames, acts, pos = [render(start, goal, None)], [], start
        distr = FREE[rng_e.integers(len(FREE))]; frames[0] = render(start, goal, distr)
        dist_goal = bfs(goal); d0 = dist_goal[start]; reached = False; D = D_BFS(dist_goal)
        for s in range(A.budget):
            t0 = time.time()
            pad = max(0, ctx_f - len(frames)); ctx_frames = ([frames[0]] * pad + frames)[-ctx_f:]
            ctx_acts = acts[-(ctx_f - 1):] if len(acts) >= ctx_f - 1 else ([14] * (ctx_f - 1 - len(acts)) + acts)
            ctx = seq_from(ctx_frames, ctx_acts)
            seq1 = build_batch(ctx, CANDS, lay1); z1 = z_of(m1, seq1, lay1, A.H - 1); n_fwd += 1
            if readout == "latent":
                g1 = frame_latent(ema1, render(goal, goal, distr)); cost1 = ((z1 - g1) ** 2).sum(1)
            else:
                p1 = probe1(z1).softmax(-1); D_ = D[None, :]
                cost1 = (p1 * D_).sum(1) if readout == "exp" else D_[0, p1.argmax(-1)]
            if hierarchical:
                top = cost1.topk(A.k_top, largest=False)
                cands6 = torch.cat([torch.cat([CANDS[i][None].expand(CANDS.shape[0], -1), CANDS], 1) for i in top.indices.tolist()], 0)
                seq2 = build_batch(ctx, cands6, lay2); z2 = z_of(m2, seq2, lay2, lay2.H - 1); n_fwd += 1
                if readout == "latent":
                    g2 = frame_latent(ema2, render(goal, goal, distr)); base2 = ((z2 - g2) ** 2).sum(1)
                else:
                    p2 = probe2(z2).softmax(-1); base2 = (p2 * D_).sum(1) if readout == "exp" else D_[0, p2.argmax(-1)]
                cost2 = base2 + A.subgoal_w * cost1[top.indices].repeat_interleave(CANDS.shape[0], 0)
                best = int(cost2.argmin().item()); i1 = int(top.indices[best // CANDS.shape[0]]); a = int(CANDS[i1, 0].item())
            else:
                a = int(CANDS[cost1.argmin().item(), 0].item())
            t_dec.append(time.time() - t0)
            acts.append(a); pos = move(pos, a)
            if rng_e.random() < 0.05: distr = FREE[rng_e.integers(len(FREE))]
            elif rng_e.random() < 0.7: distr = move(distr, ACTS[rng_e.integers(4)])
            frames.append(render(pos, goal, distr))
            if pos == goal: reached = True; break
        succ += reached; steps_used.append(len(acts))
        b = "short(<=4)" if d0 <= 4 else ("mid(5-9)" if d0 <= 9 else "long(>=10)"); per_bucket.setdefault(b, []).append(reached)
    res = {"variant": variant, "success": round(succ / len(cfgs), 3), "mean_steps": round(sum(steps_used) / len(steps_used), 1),
           "fwd_per_step": round(n_fwd / sum(steps_used), 1), "ms_per_step": round(1000 * sum(t_dec) / len(t_dec), 1),
           "by_bucket": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_bucket.items())}}
    print(f"{variant} {json.dumps(res)}", flush=True); return res

report = {"args": vars(A), "params": sum(p.numel() for p in make_model().parameters())}
models = {}
if A.load:
    ck = torch.load(A.load, map_location=DEV, weights_only=False); print("loaded", A.load)
    for s in ("s1", "s2"):
        if s in ck:
            m = make_model(); m.load_state_dict(ck[s]["m"]); e = make_model(); e.load_state_dict(ck[s]["ema"])
            pr = torch.nn.Linear(ck[s]["probe"]["weight"].shape[1], G * G).to(DEV); pr.load_state_dict(ck[s]["probe"]); models[s] = (m, e, pr)
else:
    for s in ("s1", "s2"):
        print(f"training jepa stride {1 if s == 's1' else 2} ({A.steps} steps)...", flush=True); t0 = time.time(); m = make_model()
        hist, ema, probe = train_jepa(m, 1 if s == "s1" else 2, A.steps); report[f"loss_{s}"] = hist
        models[s] = (m, ema, probe); print(f"  done in {time.time() - t0:.0f}s", flush=True)
    if A.save: torch.save({s: {"m": models[s][0].state_dict(), "ema": models[s][1].state_dict(), "probe": models[s][2].state_dict()} for s in models}, A.save); print("saved", A.save)
cfgs = _ex["cfgs"] if "cfgs" in _ex else None
if cfgs is None:
    rng_c = np.random.default_rng(123); cfgs = []
    while len(cfgs) < A.configs:
        s_, g_ = FREE[rng_c.integers(len(FREE))], FREE[rng_c.integers(len(FREE))]
        if s_ != g_: cfgs.append((s_, g_))
for v in A.variants.split(","): report[v] = run_policy(v, models, cfgs[:A.configs])
out = os.path.join(_repo, "results", f"gridworld_hier_{A.tag}.json"); json.dump(report, open(out, "w"), indent=1); print("wrote", out)
