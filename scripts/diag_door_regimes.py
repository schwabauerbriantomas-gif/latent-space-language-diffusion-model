import os, sys, torch, numpy as np
S = os.environ.get("GWH_SCRATCH", ".")  # directory with the gwh_head_*.pt checkpoints
src = open("scripts/gridworld_hier.py").read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["scripts/gridworld_hier.py", "--env", "door", "--steps", "0", "--load", f"{S}/gwh_head_door4.pt", "--dyn-head", "mean", "--dyn-joint", "--dyn-fullmask", "--configs", "1"]
_ex = {"__file__": "/mnt/d/latent-space-language-diffusion-model/scripts/gridworld_hier.py"}; exec(compile(src, "gridworld_hier.py", "exec"), _ex)
g = _ex; DEV = g["DEV"]; G = g["G"]; CANDS = g["CANDS"]
step_env, render, seq_from, build_batch, Layout, roll_dyn, episode = g["step_env"], g["render"], g["seq_from"], g["build_batch"], g["Layout"], g["roll_dyn"], g["episode"]
ck = torch.load(f"{S}/gwh_head_door4.pt", map_location=DEV, weights_only=False)
m = g["make_model"](); m.load_state_dict(ck["mdlm"]); m.eval(); g["DYN"].load_state_dict(ck["head"]); g["DYN"].eval()
FREE, LEFT, RIGHT, KEY, DOOR, WALL = g["FREE"], g["LEFT"], g["RIGHT"], g["KEY"], g["DOOR"], g["WALL"]
rng = np.random.default_rng(0); cov = {"open_left": 0, "open_right": 0, "closed_left": 0, "closed_right": 0, "tot": 0}
for _ in range(2000):
    fr, acts, st, go, aux = episode(rng, 9)
    for f in fr:
        is_open = int(f[DOOR[0] * G + DOOR[1]]) != WALL
        ag = divmod(int((f == 7).nonzero()[0][0]), G); room = "left" if ag[1] < 4 else "right"
        cov[("open_" if is_open else "closed_") + room] += 1; cov["tot"] += 1
print("data coverage:", {k: round(v / cov["tot"], 3) for k, v in cov.items() if k != "tot"})
lay1 = Layout(3, 3); acc = {}
with torch.no_grad():
    for name, is_open, pool in [("closed_left", False, LEFT), ("closed_right", False, RIGHT), ("open_left", True, LEFT), ("open_right", True, RIGHT)]:
        ok = n = 0
        for t in range(60):
            pos = pool[rng.integers(len(pool))]; goal = RIGHT[rng.integers(len(RIGHT))]; key = None if is_open else LEFT[rng.integers(len(LEFT))]
            aux = {"block": None, "distr": None, "key": key, "open": is_open}
            for a in g["ACTS"][:5]:
                ctx = seq_from([render(pos, goal, aux=aux)] * 3, [14, 14]); C5 = torch.tensor([[a, 14, 14]], device=DEV); seq1 = build_batch(ctx, C5, lay1)
                dec1, p1, pf1 = roll_dyn(m, seq1, lay1); p_, a_ = step_env(pos, aux, a)
                ok += int(divmod(int(pf1[0, 0].argmax()), G) == p_); n += 1
        acc[name] = round(ok / n, 3)
print("1-step imagination accuracy by regime:", acc)
