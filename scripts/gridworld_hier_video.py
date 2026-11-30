"""Video of the HIERARCHICAL MDLM planner (H-JEPA-style two levels) in the token FourRoom. Two stages, two venvs:
  data   (embed-server venv, torch): reuse env/model/decode code from gridworld_hier.py, load the trained world model,
                                     run 3 episodes (short/mid/long); per decision dump the real frame, the 6-step plan
                                     (level-1 chunk + level-2 chunk), the imagined subgoal frame (t+3), the imagined final
                                     frame (t+6) of the chosen trajectory and the two next-best level-1 alternatives -> JSON
  render (trading venv, matplotlib): draw the steps -> PNG -> ffmpeg mp4
Run: python scripts/gridworld_hier_video.py --stage data ; python scripts/gridworld_hier_video.py --stage render
"""
import argparse, json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gwh_v4t.pt")
ap.add_argument("--out", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gridworld_hier.mp4")
ap.add_argument("--json", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gwh_video_steps.json")
ap.add_argument("--fps", type=int, default=4); ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--k-top", type=int, default=3); ap.add_argument("--subgoal-w", type=float, default=0.3)
ap.add_argument("--budget", type=int, default=25); ap.add_argument("--stage", default="data", choices=["data", "render"])
ap.add_argument("--no-t", action="store_true")
ap.add_argument("--score", default="argmax", choices=["argmax", "exp", "dyn"]); ap.add_argument("--path-w", type=float, default=0.0)
ap.add_argument("--caption", default=None, help="first suptitle line (which model)"); ap.add_argument("--dyn-roll", action="store_true"); ap.add_argument("--dyn-head", default=None, help="cell|mean|frame (mode of the loaded dynamics head)")
args = ap.parse_args()

G = 8; PAD, MASK, BOS, EOS, UNK, EMPTY, WALL, AGENT, GOAL, DIST = range(10)
ACT = {10: (-1, 0), 11: (1, 0), 12: (0, -1), 13: (0, 1), 14: (0, 0)}; ACTS = list(ACT); V = 15
ANAME = {10: "U", 11: "D", 12: "L", 13: "R", 14: "-"}
WALLS = np.zeros((G, G), bool); WALLS[4, :] = True; WALLS[:, 4] = True
for (r, c) in [(4, 2), (4, 6), (2, 4), (6, 4)]:
    WALLS[r, c] = False
FREE = [(r, c) for r in range(G) for c in range(G) if not WALLS[r, c]]

# ----------------------------------------------------------------------------- render stage (no torch)
if args.stage == "render":
    import shutil
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrow, Circle
    COL = {EMPTY: "#f4f1ea", WALL: "#1f2a30", GOAL: "#3a9d5d", AGENT: "#1f6feb", DIST: "#e07a1f"}

    def draw(ax, frame, title, arrows=None, agent_color=None, ring=None):
        f = np.array(frame).reshape(G, G)
        for r in range(G):
            for c in range(G):
                v = int(f[r, c]); col = COL.get(v, "#f4f1ea")
                if v == AGENT and agent_color: col = agent_color
                ax.add_patch(plt.Rectangle((c, r), 1, 1, color=col))
        ax.set_xlim(0, G); ax.set_ylim(G, 0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
        if arrows:
            for (a, (x, y), col_) in arrows:
                dr, dc = ACT[a]; ax.add_patch(FancyArrow(x + 0.5, y + 0.5, dc * 0.8, dr * 0.8, width=0.06, color=col_, alpha=0.75))
        if ring:
            ax.add_patch(Circle((ring[1] + 0.5, ring[0] + 0.5), 0.55, fill=False, color="#d6336c", lw=2.5))

    steps = json.load(open(args.json))
    tmpd = os.path.dirname(args.json) + "/gwh_frames"; shutil.rmtree(tmpd, ignore_errors=True); os.makedirs(tmpd)
    k = 0
    for st in steps:
        if "done" in st:
            fig, ax = plt.subplots(figsize=(10, 3)); ax.axis("off"); ax.text(0.5, 0.5, st["done"], ha="center", va="center", fontsize=16)
            fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=80); plt.close(fig); k += 1; continue
        fig = plt.figure(figsize=(10, 6.6)); ax0 = fig.add_subplot(2, 1, 1)
        draw(ax0, st["real"], st["title"], arrows=[(a, tuple(p), c) for a, p, c in st["arrows"]], ring=tuple(st["ring"]) if st.get("ring") else None)
        for i in range(4):
            ax = fig.add_subplot(2, 4, 5 + i); draw(ax, st["imag"][i], st["labels"][i], agent_color="#d6336c")
        fig.suptitle((args.caption or "MDLM como world model JERÁRQUICO (estilo H-JEPA, FourRoom de tokens)") + "\n"
                     "nivel 1: imagina t+3 para 125 chunks de 3 acciones · nivel 2: extiende los 3 mejores hasta t+6 · se ejecuta la 1ª acción",
                     fontsize=8, y=0.995)
        fig.text(0.5, 0.045, "azul = agente real · verde = goal · naranja = distractor que se teletransporta · rosa = agente IMAGINADO", ha="center", fontsize=7)
        fig.text(0.5, 0.015, "flechas oscuras = chunk nivel 1 (t+1..t+3) · flechas claras = chunk nivel 2 (t+4..t+6) · aro rosa = subgoal imaginado", ha="center", fontsize=7)
        fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=80); plt.close(fig); k += 1
    os.system(f"ffmpeg -y -loglevel error -framerate {args.fps} -i {tmpd}/f%04d.png -c:v libx264 -pix_fmt yuv420p -crf 23 {args.out}")
    print("frames", k, "->", args.out, os.path.getsize(args.out)); sys.exit(0)

# ----------------------------------------------------------------------------- data stage (torch)
import torch, torch.nn.functional as F
from collections import deque
sys.path.insert(0, os.path.join(REPO, "src"))
# reuse env + data + Layout/build_batch/decode_ar/frame_cost from gridworld_hier.py (everything before the closed-loop eval)
src = open(os.path.join(REPO, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["gridworld_hier.py", "--steps", "0", "--rounds-ar", str(args.rounds), "--k-top", str(args.k_top),
            "--subgoal-w", str(args.subgoal_w), "--score", args.score, "--path-w", str(args.path_w)] + (["--no-t"] if args.no_t else []) + (["--dyn-head", args.dyn_head] if args.dyn_head else [])
_exec = {"__name__": "gwh"}
exec(compile(src, "gridworld_hier.py", "exec"), _exec)
DEV = "cuda"; Layout = _exec["Layout"]; build_batch = _exec["build_batch"]; decode_ar = _exec["decode_ar"]; frame_cost = _exec["frame_cost"]
frame_cost_exp = _exec["frame_cost_exp"]; ROLL = args.score == "dyn" and args.dyn_roll
DEC = _exec["roll_dyn"] if ROLL else decode_ar; FWD_PER_FRAME = 1 if ROLL else (args.rounds + 1)   # same choice as run_policy
move = _exec["move"]; render_frame = _exec["render"]; bfs = _exec["bfs"]; seq_from = _exec["seq_from"]; CANDS = _exec["CANDS"]
H = 3; CTX_F = 3
lay1, lay2 = Layout(CTX_F, H), Layout(CTX_F, 2 * H)

m = _exec["make_model"]()
_ck = torch.load(args.models, map_location=DEV, weights_only=False)
m.load_state_dict(_ck["mdlm"], strict=True); m.eval()
if _exec.get("DYN") is not None: _exec["DYN"].load_state_dict(_ck["head"]); _exec["DYN"].eval()

def plan(ctx, dist_goal):
    seq1 = build_batch(ctx, CANDS, lay1)
    dec1 = DEC(m, seq1, lay1)
    EXP = args.score in ("exp", "dyn")
    if EXP: dec1, p1, pf1 = dec1
    cost1 = frame_cost_exp(p1, dist_goal) if EXP else frame_cost(dec1[:, lay1.frame_slice(H - 1)], dist_goal)
    if args.path_w > 0: cost1 = cost1 + args.path_w * (sum(frame_cost_exp(pf1[:, k], dist_goal) for k in range(pf1.shape[1])) if EXP else sum(frame_cost(dec1[:, lay1.frame_slice(k)], dist_goal) for k in range(H)))
    top = cost1.topk(args.k_top, largest=False)
    pref = dec1[top.indices].repeat_interleave(CANDS.shape[0], 0)
    seq2 = build_batch(None, CANDS.repeat(args.k_top, 1), lay2, prefix=pref)
    dec2 = DEC(m, seq2, lay2, h0=H)
    if EXP: dec2, p2, pf2 = dec2
    cost2 = (frame_cost_exp(p2, dist_goal) if EXP else frame_cost(dec2[:, lay2.frame_slice(2 * H - 1)], dist_goal))
    if args.path_w > 0: cost2 = cost2 + args.path_w * (sum(frame_cost_exp(pf2[:, k], dist_goal) for k in range(pf2.shape[1])) if EXP else sum(frame_cost(dec2[:, lay2.frame_slice(H + k)], dist_goal) for k in range(H)))
    cost2 = cost2 + args.subgoal_w * cost1[top.indices].repeat_interleave(CANDS.shape[0], 0)
    best = int(cost2.argmin().item()); i1 = best // CANDS.shape[0]
    order1 = cost1.argsort()
    return {"c1": CANDS[int(top.indices[i1])].tolist(), "c2": CANDS[best % CANDS.shape[0]].tolist(),
            "subgoal": dec1[int(top.indices[i1]), lay1.frame_slice(H - 1)].cpu().tolist(), "cost1": float(cost1[int(top.indices[i1])]),
            "final": dec2[best, lay2.frame_slice(2 * H - 1)].cpu().tolist(), "cost2": float(cost2[best]),
            "alts": [(dec1[int(order1[j]), lay1.frame_slice(H - 1)].cpu().tolist(), CANDS[int(order1[j])].tolist(), float(cost1[int(order1[j])])) for j in (1, 2)],
            "n_fwd": int(CANDS.shape[0] * H * FWD_PER_FRAME + seq2.shape[0] * H * FWD_PER_FRAME)}

def cell_of(frame):
    c = int((np.array(frame) == AGENT).argmax()); return (c // G, c % G)

rng = np.random.default_rng(5)
episodes = []
for want in ("short", "mid", "long"):
    while True:
        s, g = FREE[rng.integers(len(FREE))], FREE[rng.integers(len(FREE))]
        if s == g: continue
        d = bfs(g)[s]
        if (want == "short" and d <= 4) or (want == "mid" and 5 <= d <= 9) or (want == "long" and d >= 10):
            episodes.append(((int(s[0]), int(s[1])), (int(g[0]), int(g[1])), d)); break

steps = []
for (start, goal, d0) in episodes:
    dist_goal = bfs(goal); pos = start; distr = FREE[rng.integers(len(FREE))]
    frames = [np.array(render_frame(start, goal, distr))]; acts = []; n_fwd = 0
    for step in range(args.budget):
        pad = max(0, CTX_F - len(frames)); ctx_frames = ([frames[0]] * pad + frames)[-CTX_F:]
        ctx_acts = acts[-(CTX_F - 1):] if len(acts) >= CTX_F - 1 else ([14] * (CTX_F - 1 - len(acts)) + acts)
        pl = plan(seq_from(ctx_frames, ctx_acts), dist_goal); n_fwd += pl["n_fwd"]
        a = int(pl["c1"][0])
        p = pos; arrows = []
        for h, a_h in enumerate(pl["c1"]):
            arrows.append((int(a_h), [int(p[0]), int(p[1])], "#111")); p = move(p, int(a_h))
        for a_h in pl["c2"]:
            arrows.append((int(a_h), [int(p[0]), int(p[1])], "#7a7a7a")); p = move(p, int(a_h))
        sub = cell_of(pl["subgoal"])
        title0 = f"MUNDO REAL  paso {step + 1}/{args.budget} · BFS al goal {dist_goal[pos]} (inicio {d0}) · subgoal t+3: celda {sub}, BFS {pl['cost1']:.0f} · t+6: BFS {pl['cost2'] - args.subgoal_w * pl['cost1']:.0f}"
        if step == 0: title0 += f"  · episodio {'CORTO' if d0 <= 4 else ('MEDIO' if d0 <= 9 else 'LARGO')}"
        nm = lambda c: " ".join(ANAME[int(x)] for x in c)
        labels = [f"t+3 · {nm(pl['c1'])} · BFS {pl['cost1']:.0f}",
                  f"t+6 · {nm(pl['c1'])}|{nm(pl['c2'])} · BFS {pl['cost2'] - args.subgoal_w * pl['cost1']:.0f}",
                  f"alt · {nm(pl['alts'][0][1])} · BFS {pl['alts'][0][2]:.0f}",
                  f"alt · {nm(pl['alts'][1][1])} · BFS {pl['alts'][1][2]:.0f}"]
        steps.append({"real": frames[-1].tolist(), "title": title0, "arrows": arrows, "ring": [sub[1], sub[0]],
                      "imag": [pl["subgoal"], pl["final"], pl["alts"][0][0], pl["alts"][1][0]], "labels": labels})
        acts.append(a); pos = move(pos, a)
        if rng.random() < 0.05: distr = FREE[rng.integers(len(FREE))]
        elif rng.random() < 0.7: distr = move(distr, ACTS[rng.integers(4)])
        frames.append(np.array(render_frame(pos, goal, distr)))
        if pos == goal:
            steps.append({"done": f"GOAL ALCANZADO en {len(acts)} pasos (BFS óptimo {d0}) · {n_fwd / len(acts):.0f} forwards por paso"}); break
    else:
        steps.append({"done": f"FRACASO en {args.budget} pasos (BFS óptimo {d0}) · {n_fwd / len(acts):.0f} forwards por paso"})
json.dump(steps, open(args.json, "w"))
print("steps", len(steps), "->", args.json)
