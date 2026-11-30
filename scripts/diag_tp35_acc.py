import os, sys, torch, numpy as np
S = os.environ.get("GWH_SCRATCH", ".")  # directory with the gwh_head_*.pt checkpoints
src = open("scripts/gridworld_hier.py").read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["scripts/gridworld_hier.py", "--env", "fourroom", "--distractor-tp", "0.35", "--steps", "0", "--load", f"{S}/gwh_head_tp35.pt", "--dyn-head", "mean", "--dyn-joint", "--dyn-fullmask", "--configs", "1"]
_ex = {"__file__": "/mnt/d/latent-space-language-diffusion-model/scripts/gridworld_hier.py"}; exec(compile(src, "gridworld_hier.py", "exec"), _ex)
g = _ex; DEV = g["DEV"]; G = g["G"]
step_env, render, seq_from, build_batch, Layout, roll_dyn = g["step_env"], g["render"], g["seq_from"], g["build_batch"], g["Layout"], g["roll_dyn"]
ck = torch.load(f"{S}/gwh_head_tp35.pt", map_location=DEV, weights_only=False)
m = g["make_model"](); m.load_state_dict(ck["mdlm"]); m.eval(); g["DYN"].load_state_dict(ck["head"]); g["DYN"].eval()
FREE, ACTS = g["FREE"], g["ACTS"]
rng = np.random.default_rng(0); lay1 = Layout(3, 3); ok = n = 0; distr_frames = 0
with torch.no_grad():
    for t in range(150):
        pos = FREE[rng.integers(len(FREE))]; goal = FREE[rng.integers(len(FREE))]
        aux = {"block": None, "distr": (FREE[rng.integers(len(FREE))] if rng.random() < 0.5 else None), "key": None, "open": False}
        distr_frames += int(aux["distr"] is not None)
        fr = render(pos, goal, aux=aux); ctx = seq_from([fr] * 3, [14, 14])
        for a in ACTS[:4]:
            seq1 = build_batch(ctx, torch.tensor([[a, 14, 14]], device=DEV), lay1); dec1, p1, pf1 = roll_dyn(m, seq1, lay1)
            p_, _ = step_env(pos, aux, a); ok += int(divmod(int(pf1[0, 0].argmax()), G) == p_); n += 1
print(f"tp35 head: 1-step imagination accuracy from the closed-loop context regime (3 identical real frames, {n} steps, {distr_frames}/150 states with a distractor): {ok / n:.4f}")
