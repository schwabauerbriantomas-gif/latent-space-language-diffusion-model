#!/usr/bin/env python3
"""Export the training episode pools of the paper's world models as compact uint8 .npz, so the Hugging Face
release carries the exact data each reference checkpoint was trained on.

scripts/gridworld_hier.py builds its pool in memory at startup: X = torch.tensor([seq_from(*episode(rng, T)[:2]) for
_ in range(args.n_traj)]) with rng = np.random.default_rng(args.seed) -> [20000, T*64 + (T-1)] int64 (one token per
cell of the 8x8 grid per frame, one action token between frames). Nothing is ever written to disk, so this script
re-generates it with the recorded arguments via the same exec-of-prefix trick as gridworld_hier_video.py
(--steps 0: no training, no closed-loop evaluation), and saves it next to the checkpoints.

Run: python scripts/wm_export_pools.py   (GPU only for the few seconds the prefix spends building X on cuda)"""
import os, sys, subprocess
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "checkpoints", "worldmodel", "data")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
SRC = open(os.path.join(REPO, "scripts", "gridworld_hier.py")).read().split(
    "# ---------------------------------------------------------------- closed-loop evaluation")[0]

# (tag, env, distractor_tp, seed) — one pool per published backbone; the JEPA baselines and the latent predictors
# train on the same pool as the backbone of their row (jepa2 / mdlm_pred build it with the same seed).
POOLS = [
    ("tp05", "fourroom", 0.05, 0), ("tp05", "fourroom", 0.05, 1), ("tp05", "fourroom", 0.05, 2),
    ("tp35", "fourroom", 0.35, 0), ("push2", "push", 0.05, 0), ("door4", "door", 0.05, 0),
    # chain 2 seeds
    ("tp35", "fourroom", 0.35, 1), ("tp35", "fourroom", 0.35, 2),
    ("push2", "push", 0.05, 1), ("push2", "push", 0.05, 2),
    ("door4", "door", 0.05, 1), ("door4", "door", 0.05, 2),
]
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()

for tag, env, tp, seed in POOLS:
    sys.argv = ["gridworld_hier.py", "--steps", "0", "--env", env, "--distractor-tp", str(tp), "--seed", str(seed)]
    ex = {"__name__": "gwh", "__file__": os.path.join(REPO, "scripts", "gridworld_hier.py")}
    exec(compile(SRC, "gridworld_hier.py", "exec"), ex)
    X = ex["X"].cpu().numpy().astype(np.uint8)
    a = ex["args"]
    name = f"train_pool_{tag}_seed{seed}.npz"
    path = os.path.join(OUT, name)
    np.savez_compressed(
        path, tokens=X, tag=tag, env=env, distractor_tp=tp, seed=seed, T=int(a.T), n_traj=int(a.n_traj),
        V=int(ex["V"]), git=git,
        note=("Simulator episodes for the MDLM world model (scripts/gridworld_hier.py, episode()): random/greedy walks "
              "of the environment, NOT oracle demonstrations. tokens[i] = [T*64 + (T-1)] = T frames of the 8x8 grid "
              "(one token per cell: 5 empty, 6 wall, 7 agent, 8 goal, 9 distractor, 15 key) separated by one action "
              "token (10-14). Regenerated deterministically from (env, distractor_tp, seed)."))
    print(f"{name}: {X.shape} {os.path.getsize(path) // 1024} KB  (env={env} tp={tp} seed={seed} T={a.T})")
    del ex, X
print("POOLS_DONE")
