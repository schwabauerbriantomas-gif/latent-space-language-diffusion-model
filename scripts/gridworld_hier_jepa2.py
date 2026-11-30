"""H-JEPA-style hierarchical planning with a ROLLABLE latent dynamics model vs the MDLM hierarchical planner (FourRoom).

gridworld_hier_jepa.py used the backbone as a masked one-shot predictor of frame t+3 (no latent rollout): every variant fell
to 2-4 %. H-JEPA plans by ROLLING OUT a latent predictor, so this is the faithful version:
  encoder  E : the MDLM backbone (4L d128, ~0.9M) on ONE frame (64 tokens) -> z = mean hidden state
  predictor P1: MLP (z_t, a_t) -> z_{t+1}              (level 1, stride 1)
  predictor P2: MLP (z_t, a_t, a_{t+1}) -> z_{t+2}     (level 2, stride 2; H-JEPA uses one JEPA per level)
  training  : L2(P(E(x_j), a) , E_ema(x_{j+s})) + VICReg on E (no collapse) + EMA target encoder (0.99); 3000 steps,
              batch 64, LR 3e-4 annealed over the last 30 % (same budget as the MDLM). A linear probe on the predictor output
              -> agent cell gives the symbolic readout and the held-out imagination accuracy (the MDLM's metric).
  planning  : same structure as the MDLM planner: level 1 = 125 chunks of 3 actions rolled out with P1, keep k=3;
              level 2 = 375 extensions to t+6 rolled out with P2 (hier2) or P1 (hier); execute the first action, replan.
  costs     : latent = ||z_H - g||^2, g = E_ema(goal frame) (H-JEPA eq. 4) | sym = probe argmax -> BFS | sym_exp = E[BFS].
"""
import argparse, copy, json, os, sys, time
import numpy as np
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_own = argparse.ArgumentParser()
_own.add_argument("--variants", default="jepa_hier_latent,jepa_hier2_latent,jepa_hier_sym,jepa_hier_sym_exp,jepa_hier2_sym_exp,jepa_flat_sym_exp,jepa_flat_latent")
_own.add_argument("--steps", type=int, default=3000); _own.add_argument("--configs", type=int, default=100); _own.add_argument("--budget", type=int, default=25)
_own.add_argument("--tag", default="jepa_hier2"); _own.add_argument("--save", default=""); _own.add_argument("--load", default="")
_own.add_argument("--k-top", type=int, default=3); _own.add_argument("--subgoal-w", type=float, default=0.3)
_own.add_argument("--roll-train", type=int, default=3, help="unrolled predictor steps in the training loss (1-step + k-step rollout)")
_own.add_argument("--diag", action="store_true", help="planning-time imagination check: predicted vs true agent cell per candidate chunk")
_own.add_argument("--oracle", action="store_true", help="replace the model by the true dynamics (ceiling of this planner structure)")
_own.add_argument("--trace", type=int, default=0, help="print the first N configs step by step")
_own.add_argument("--seed", type=int, default=0, help="init seed of E/P/probe (run-to-run and seed robustness)")
_own.add_argument("--path-w", type=float, default=0.0, help="weight of the summed per-step cost along the chunk (tie-breaker: arrive early, no detours)")
_own.add_argument("--env", default="fourroom", choices=["fourroom", "push", "door"]); _own.add_argument("--distractor-tp", type=float, default=0.05)
A = _own.parse_args()
src = open(os.path.join(_repo, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["gridworld_hier.py", "--steps", "0", "--env", A.env, "--distractor-tp", str(A.distractor_tp)]
_ex = {"__name__": "gwh_prefix"}; exec(compile(src, "gridworld_hier.py", "exec"), _ex)
import torch, torch.nn.functional as F
G, T, DEV = _ex["G"], _ex["T"], _ex["DEV"]; X = _ex["X"]; AGENT = _ex["AGENT"]; DIST, KEY, ENV, N_OUT = _ex["DIST"], _ex["KEY"], _ex["ENV"], _ex["N_OUT"]
make_model, bfs, move, render, FREE, ACTS = _ex["make_model"], _ex["bfs"], _ex["move"], _ex["render"], _ex["FREE"], _ex["ACTS"]
step_env, reached_goal, init_aux, d0_of, frame_cost_exp, KEY_PENALTY = _ex["step_env"], _ex["reached_goal"], _ex["init_aux"], _ex["d0_of"], _ex["frame_cost_exp"], _ex["KEY_PENALTY"]
LEFT, RIGHT, BFS_ALL = _ex["LEFT"], _ex["RIGHT"], _ex["BFS_ALL"]
pA = lambda logit: logit[:, :G * G]                                     # agent part of the probe output ([agent | block] in the push env)
def probe_dist(logit):
    """Probe distribution: in push the agent and block cells are softmaxed SEPARATELY (a joint softmax over 128 leaves the block ~1% of the mass -> expected cost ~0 for every chunk -> planner blind: 0%)."""
    return torch.cat([logit[..., :G * G].softmax(-1), logit[..., G * G:].softmax(-1)], -1) if ENV == "push" else logit.softmax(-1)
block_cell = lambda fr: (fr == DIST).float().argmax(-1)
CANDS = _ex["CANDS"]
bs = 64; D_MODEL = 128; A_ONEHOT = torch.eye(5, device=DEV)

def frame(x, j): return x[:, j * 65:j * 65 + 64]                      # tokens of frame j in a sequence row

@torch.amp.autocast("cuda", dtype=torch.bfloat16)
def encode(E, fr):
    """E on a batch of single frames [n, 64] -> z [n, d] (mean hidden state)."""
    return E(fr, torch.zeros(fr.shape[0], device=DEV), return_pre_proj=True).float().mean(1)

class Pred(torch.nn.Module):
    def __init__(self, stride):
        super().__init__(); self.stride = stride
        self.net = torch.nn.Sequential(torch.nn.Linear(D_MODEL + 5 * stride, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, D_MODEL))
    def forward(self, z, acts):                                       # z [n, d], acts [n] or [n, stride]
        a = A_ONEHOT[(acts - 10).clamp(0, 4)]; a = a.flatten(-2) if a.dim() == 3 else a   # action token ids 10..14
        return z + self.net(torch.cat([z, a], -1))                    # residual: identity when nothing predictable

def vicreg(z):
    zc = z - z.mean(0); std = torch.sqrt(z.var(0) + 1e-4)
    cov = (zc.T @ zc) / (z.shape[0] - 1); off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean(), off.pow(2).sum() / z.shape[1]

def train_level(E, stride, steps, g):
    """Encoder shared by both levels (trained with level 1; level 2 trains its own copy so each level has its own latent, as H-JEPA)."""
    Ema = copy.deepcopy(E).eval(); [p.requires_grad_(False) for p in Ema.parameters()]
    P = Pred(stride).to(DEV); opt = torch.optim.AdamW(list(E.parameters()) + list(P.parameters()), lr=3e-4, weight_decay=0.01)
    probe = torch.nn.Linear(D_MODEL, N_OUT).to(DEV); popt = torch.optim.AdamW(probe.parameters(), lr=3e-3); base_lr = 3e-4; hist = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (bs,), device=DEV, generator=g); x = X[idx]
        j = torch.randint(0, T - stride * A.roll_train, (bs,), device=DEV, generator=g)
        z0 = encode(E, frame_gather(x, j)); acts = acts_between(x, j, stride)
        with torch.no_grad(): zt = encode(Ema, frame_gather(x, j + stride))
        z1 = P(z0, acts)
        loss = ((z1 - zt) ** 2).mean()                               # 1-step (stride) latent loss, actions sit between frames j..j+stride
        lv, lc = vicreg(z0); loss = loss + lv + 0.04 * lc
        cells = frame_cell(frame_gather(x, j + stride))
        loss = loss + F.cross_entropy(pA(probe(z1)), cells)
        if ENV == "push": loss = loss + F.cross_entropy(probe(z1)[:, G * G:], block_cell(frame_gather(x, j + stride)))   # second probe output: the block's cell
        if A.roll_train > 1:                                          # unrolled loss: roll the predictor roll_train steps, compare with the reached frame
            zr = z0; jr = j
            for k in range(A.roll_train):
                zr = P(zr, acts_between(x, jr, stride)); jr = jr + stride
            with torch.no_grad(): zt_k = encode(Ema, frame_gather(x, jr))
            loss = loss + ((zr - zt_k) ** 2).mean() + F.cross_entropy(pA(probe(zr)), frame_cell(frame_gather(x, jr)))
            if ENV == "push": loss = loss + F.cross_entropy(probe(zr)[:, G * G:], block_cell(frame_gather(x, jr)))
        opt.zero_grad(); popt.zero_grad(); loss.backward(); opt.step(); popt.step()
        with torch.no_grad():
            for pe, pm in zip(Ema.parameters(), E.parameters()): pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
        if A.anneal_frac and step > steps * (1 - A.anneal_frac):
            frac = (steps - step) / (steps * A.anneal_frac)
            for pg in opt.param_groups: pg["lr"] = base_lr * frac
        if step % 500 == 0:
            with torch.no_grad(): acc = (pA(probe(z1)).argmax(-1) == cells).float().mean().item()
            hist.append(round(loss.item(), 4)); print(f"  jepa2(s{stride}) step {step} loss {loss.item():.4f} probe-acc@1 {acc:.3f}", flush=True)
    return hist, Ema, P, probe

def frame_gather(x, j):
    """Frames j[i] of each row (j tensor [bs]) -> [bs, 64]."""
    off = (j * 65)[:, None] + torch.arange(64, device=DEV)[None, :]
    return torch.gather(x, 1, off)

def acts_between(x, j, stride):
    """The `stride` action tokens between frame j and frame j+stride -> [bs, stride]."""
    off = (j * 65 + 64)[:, None] + torch.arange(stride, device=DEV)[None, :]
    return torch.gather(x, 1, off)

def frame_cell(fr): return (fr == AGENT).float().argmax(-1)

def true_cell(pos, acts):
    """Agent cell after applying action TOKEN IDS to the real dynamics (walls stop)."""
    for a in acts: pos = move(pos, a)                                   # move() takes the action token id
    return pos[0] * G + pos[1]
A.anneal_frac = 0.3

@torch.no_grad()
def roll(P, z, acts):
    """Roll the predictor over acts [n, k, stride] -> latent after k stride-steps."""
    for k in range(acts.shape[1]): z = P(z, acts[:, k])
    return z

@torch.no_grad()
def heldout(E, P, probe, stride, cfgs):
    rng_h = np.random.default_rng(999); episode, seq_from = _ex["episode"], _ex["seq_from"]
    Xh = torch.tensor(np.array([seq_from(*episode(rng_h, T)[:2]) for _ in range(512)], dtype=np.int64), device=DEV)
    z = encode(E, frame(Xh, 4)); acts_all = torch.stack([Xh[:, f * 65 + 64] for f in range(4, T - 1)], 1)   # actions after frames 4..T-2
    out = []
    for k in range(1, (T - 1 - 4) // stride + 1):
        z = P(z, acts_all[:, (k - 1) * stride:k * stride]); acc = (pA(probe(z)).argmax(-1) == frame_cell(frame(Xh, 4 + k * stride))).float().mean().item(); out.append(round(acc, 3))
    return out

TRACE = {"n": 0, "agent_ok": 0, "block_ok": 0, "p_agent_true": 0.0, "p_block_true": 0.0}   # filled under GWH_TRACE

def run_policy(variant, L1, L2, cfgs):
    hierarchical = variant.startswith("jepa_hier"); two = "hier2" in variant
    readout = "latent" if variant.endswith("latent") else ("exp" if variant.endswith("exp") else "sym")
    E1, Ema1, P1, probe1 = L1; E2, Ema2, P2, probe2 = L2 if two else L1
    n_fwd = 0; succ = 0; steps_used = []; per_bucket = {}; t_dec = []; gains = []; diag_n = diag_ok = 0; diag_ent = []; diag_bfs_err = 0.0; diag6_n = diag6_ok = 0
    for ci, cfg in enumerate(cfgs):
        start, goal = cfg[0], cfg[1]
        rng_e = np.random.default_rng(hash((start, goal)) % (2 ** 32))
        aux = dict(cfg[2]) if len(cfg) > 2 else init_aux(rng_e, start, goal); distr = aux.get("distr")
        frames, acts, pos = [render(start, goal, aux=aux)], [], start
        dist_goal = bfs(goal, open_door=True); d0 = int(round(d0_of(start, goal, aux))); reached = False
        key_idx = (aux["key"][0] * G + aux["key"][1]) if (ENV == "door" and aux.get("key") is not None) else -1
        D = torch.tensor([dist_goal.get((c // G, c % G), 99) for c in range(G * G)], device=DEV, dtype=torch.float32)
        for s in range(A.budget):
            t0 = time.time()
            fr_now = torch.tensor(frames[-1], dtype=torch.long, device=DEV)[None]
            z0 = encode(E1, fr_now); n_fwd += 1
            gfr = lambda: render(goal, goal, aux={**aux, "block": goal} if ENV == "push" else aux)
            g1 = encode(Ema1, torch.tensor(gfr(), dtype=torch.long, device=DEV)[None])[0] if readout == "latent" else None
            a1 = CANDS[:, 0]; a2 = CANDS[:, 1]; a3 = CANDS[:, 2]
            z = z0.expand(125, -1); zs = []; zs_true = []
            for k, ak in enumerate((a1, a2, a3)):
                z = P1(z, ak); zs.append(z); n_fwd += 1
                if A.oracle or A.diag: zs_true.append(torch.tensor([true_cell(pos, CANDS[i, :k + 1].tolist()) for i in range(125)], device=DEV))
            z3 = zs[-1]
            def step_cost(z_list, zt_list, readout_, probe_, g_):
                cs = []; taken = torch.zeros(z_list[0].shape[0], dtype=torch.bool, device=DEV)
                for k, zk in enumerate(z_list):
                    if readout_ == "latent": cs.append(((zk - g_[None]) ** 2).sum(1)); continue
                    if A.oracle: pk = torch.eye(G * G, device=DEV)[zt_list[k]]; base = (pk * D[None]).sum(1)
                    else:
                        pk = probe_dist(probe_(zk))
                        oh = torch.cat([F.one_hot(pA(pk).argmax(-1), G * G), F.one_hot(pk[:, G * G:].argmax(-1), G * G)], -1).float() if ENV == "push" else None
                        base = (frame_cost_exp(pk, dist_goal) if readout_ == "exp" else (frame_cost_exp(oh, dist_goal) if ENV == "push" else D[pA(pk).argmax(-1)]))
                    if key_idx >= 0:                                       # door env: true distance = BFS to the key (door closed) + BFS key -> goal (door open); the KEY counts as taken as soon as the imagined agent reaches its cell (deterministic rule, as in the MDLM roll)
                        taken = taken | (pA(pk).argmax(-1) == key_idx); kp = (key_idx // G, key_idx % G)
                        ag = pA(pk).argmax(-1).tolist(); Dkey = torch.tensor([BFS_ALL[kp].get((c // G, c % G), 99) for c in range(G * G)], device=DEV)
                        base = torch.where(taken, base, Dkey[pA(pk).argmax(-1)] + dist_goal.get(kp, 99))
                    cs.append(base)
                return torch.stack(cs, 1)                                                     # [n, steps]
            C1 = step_cost(zs, zs_true, readout, probe1, g1); cost1 = C1[:, -1] + A.path_w * C1.sum(1)
            if A.diag:
                diag_n += 125; diag_ok += int((zs_true[-1] == probe1(zs[-1]).argmax(-1)).sum().item()); diag_bfs_err += float((C1[:, -1] - D[zs_true[-1]]).abs().sum().item())
            if hierarchical:
                top = cost1.topk(A.k_top, largest=False)
                cands6 = torch.cat([torch.cat([CANDS[i][None].expand(125, -1), CANDS], 1) for i in top.indices.tolist()], 0)       # [375, 6]
                g2 = encode(Ema2, torch.tensor(gfr(), dtype=torch.long, device=DEV)[None])[0] if readout == "latent" else None
                if two:   # level 2: stride-2 predictor, 3 steps = 6 frames, from z0 (H-JEPA: top-down, each level from the current state)
                    acts2 = cands6.view(375, 3, 2); z = z0.expand(375, -1); zs6 = []
                    for k in range(3): z = P2(z, acts2[:, k]); zs6.append(z)
                    zs6_true = [torch.tensor([true_cell(pos, cands6[i, :2 * (k + 1)].tolist()) for i in range(375)], device=DEV) for k in range(3)] if (A.oracle or A.diag) else None
                    z6 = zs6[-1]
                else:
                    z = z0.expand(375, -1); zs6 = []
                    for k in range(6): z = P1(z, cands6[:, k]); zs6.append(z)
                    zs6_true = [torch.tensor([true_cell(pos, cands6[i, :k + 1].tolist()) for i in range(375)], device=DEV) for k in range(6)] if (A.oracle or A.diag) else None
                    z6 = zs6[-1]
                n_fwd += 6
                if A.diag:
                    tc6 = zs6_true[-1]; diag6_n += 375; diag6_ok += int((tc6 == probe2(z6).argmax(-1)).sum().item())
                C2 = step_cost(zs6[-3:] if not two else zs6, (zs6_true[-3:] if not two else zs6_true) if zs6_true else [], readout, probe2, g2)   # extension frames only
                base2 = C2[:, -1] + A.path_w * C2.sum(1)
                cost2 = base2 + A.subgoal_w * cost1[top.indices].repeat_interleave(125, 0)
                best = int(cost2.argmin().item()); i1 = int(top.indices[best // 125]); a = int(CANDS[i1, 0].item())
            else:
                a = int(CANDS[cost1.argmin().item(), 0].item())
            if __import__("os").environ.get("GWH_TRACE") and readout != "latent":   # per-step trace of the chosen chunk: imagined vs true agent/block cells (counts into TRACE)
                p_, a_ = pos, dict(aux)
                for k in range(len(zs)):
                    pk = probe_dist(probe1(zs[k]))[i1]; ag_i = int(pA(pk[None]).argmax(-1).item())
                    p_, a_ = step_env(p_, a_, int(CANDS[i1, k].item())); ag_t = true_cell(pos, CANDS[i1, :k + 1].tolist())
                    TRACE["n"] += 1; TRACE["agent_ok"] += int(ag_i == ag_t); TRACE["p_agent_true"] += float(pk[ag_t].item())
                    if ENV == "push":
                        bl_i = int(pk[G * G:].argmax().item()); bl_t = a_["block"][0] * G + a_["block"][1]
                        TRACE["block_ok"] += int(bl_i == bl_t); TRACE["p_block_true"] += float(pk[G * G + bl_t].item())
                        print(f"      GWH_TRACE step {s} k {k}: agent imag {divmod(ag_i, G)} true {divmod(ag_t, G)} p_true {pk[ag_t].item():.3f} | block imag {divmod(bl_i, G)} true {a_['block']} p_true {pk[G * G + bl_t].item():.3f}")
                    else:
                        print(f"      GWH_TRACE step {s} k {k}: agent imag {divmod(ag_i, G)} true {divmod(ag_t, G)} p_true {pk[ag_t].item():.3f}")
            gains.append(float(dist_goal[pos] - (cost1[i1] if hierarchical else cost1.min()).item()) if (readout != "latent" and ENV != "push") else float("nan"))
            t_dec.append(time.time() - t0)
            if ci < A.trace: print(f"    cfg{ci} step{s}: pos={pos} bfs={dist_goal[pos]} chosen={a} chunk1={[int(x) for x in CANDS[i1].tolist()] if hierarchical else None} cost1={[round(float(x),2) for x in cost1[top.indices].tolist()] if hierarchical else None} best2={round(float(cost2[best].item()),2) if hierarchical else None}", flush=True)
            acts.append(a); pos, aux = step_env(pos, aux, a)
            if ENV == "fourroom":
                if rng_e.random() < A.distractor_tp: aux["distr"] = FREE[rng_e.integers(len(FREE))]
                elif rng_e.random() < 0.7: aux["distr"] = move(aux["distr"], ACTS[rng_e.integers(4)])
            if ENV == "door" and aux.get("key") is None: key_idx = -1
            frames.append(render(pos, goal, aux=aux))
            if reached_goal(pos, aux, goal): reached = True; break
        succ += reached; steps_used.append(len(acts))
        if A.trace: print(f"  cfg{ci} {start}->{goal} bfs={d0} reached={reached} steps={len(acts)} final_pos={pos}", flush=True)
        b = "short(<=4)" if d0 <= 4 else ("mid(5-9)" if d0 <= 9 else "long(>=10)"); per_bucket.setdefault(b, []).append(reached)
    res = {"variant": variant, "success": round(succ / len(cfgs), 3), "mean_steps": round(sum(steps_used) / len(steps_used), 1),
           "fwd_per_step": round(n_fwd / sum(steps_used), 1), "ms_per_step": round(1000 * sum(t_dec) / len(t_dec), 1),
           "by_bucket": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_bucket.items())}}
    gn = [x for x in gains if x == x]
    if gn: res["mean_subgoal_gain_bfs"] = round(float(np.mean(gn)), 3)
    if A.diag and diag_n:
        res["diag"] = {"pred_cell_acc@3": round(diag_ok / diag_n, 3), "pred_cell_acc@6": (round(diag6_ok / diag6_n, 3) if diag6_n else None), "mean_abs_BFS_error_per_cand@3": round(diag_bfs_err / diag_n, 3)}
        print(f"  DIAG {variant}: {res['diag']}", flush=True)
    print(f"{variant} {json.dumps(res)}", flush=True); return res

report = {"args": vars(A)}
if A.load:
    ck = torch.load(A.load, map_location=DEV, weights_only=False); print("loaded", A.load)
    def restore(tag, stride):
        E = make_model(); E.load_state_dict(ck[tag]["E"]); Ema = make_model(); Ema.load_state_dict(ck[tag]["Ema"]); P = Pred(stride).to(DEV); P.load_state_dict(ck[tag]["P"])
        pr = torch.nn.Linear(D_MODEL, N_OUT).to(DEV); pr.load_state_dict(ck[tag]["probe"]); return E, Ema, P, pr   # N_OUT: [agent | block] in the push env
    L1 = restore("L1", 1); L2 = restore("L2", 2) if "L2" in ck else L1
else:
    g = torch.Generator(device=DEV).manual_seed(1)
    print(f"training JEPA level 1 (stride 1, {A.steps} steps)...", flush=True); t0 = time.time(); torch.manual_seed(A.seed); E = make_model()
    report["loss_L1"], Ema1, P1, probe1 = train_level(E, 1, A.steps, g); L1 = (E, Ema1, P1, probe1); print(f"  done in {time.time() - t0:.0f}s", flush=True)
    print(f"training JEPA level 2 (stride 2, {A.steps} steps)...", flush=True); t0 = time.time(); E2 = make_model()
    report["loss_L2"], Ema2, P2, probe2 = train_level(E2, 2, A.steps, g); L2 = (E2, Ema2, P2, probe2); print(f"  done in {time.time() - t0:.0f}s", flush=True)
    if A.save:
        torch.save({t: {"E": L[0].state_dict(), "Ema": L[1].state_dict(), "P": L[2].state_dict(), "probe": L[3].state_dict()} for t, L in (("L1", L1), ("L2", L2))}, A.save); print("saved", A.save)
report["params"] = {"E": sum(p.numel() for p in L1[0].parameters()), "P1": sum(p.numel() for p in L1[2].parameters()), "P2": sum(p.numel() for p in L2[2].parameters())}
rng_c = np.random.default_rng(123); cfgs = []
while len(cfgs) < A.configs:
    if ENV == "door": s_, g_ = LEFT[rng_c.integers(len(LEFT))], RIGHT[rng_c.integers(len(RIGHT))]
    else: s_, g_ = FREE[rng_c.integers(len(FREE))], FREE[rng_c.integers(len(FREE))]
    if s_ != g_:
        aux0 = init_aux(rng_c, s_, g_)
        if ENV == "push" and _ex["push_dist"]((int(g_[0]), int(g_[1]))).get(((int(s_[0]), int(s_[1])), aux0["block"]), 99) >= 99: continue   # only solvable pushes
        if ENV != "push" or aux0["block"] not in (s_, g_): cfgs.append(((int(s_[0]), int(s_[1])), (int(g_[0]), int(g_[1])), aux0))
report["heldout_imagination_L1"] = heldout(L1[0], L1[2], L1[3], 1, cfgs); print("held-out imagination (stride 1, t+1..t+4, agent cell):", report["heldout_imagination_L1"], flush=True)
report["heldout_imagination_L2"] = heldout(L2[0], L2[2], L2[3], 2, cfgs); print("held-out imagination (stride 2, t+2..t+4):", report["heldout_imagination_L2"], flush=True)
for v in A.variants.split(","): report[v] = run_policy(v, L1, L2, cfgs)
out = os.path.join(_repo, "results", f"gridworld_hier_{A.tag}.json"); json.dump(report, open(out, "w"), indent=1); print("wrote", out)
