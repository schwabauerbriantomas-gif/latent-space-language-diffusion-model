"""Video v2 of the HIERARCHICAL MDLM planner (H-JEPA-style two levels) in the token FourRoom. Two stages, two venvs,
one JSON in between — every text is produced in the data stage, the render only draws:

  data   (embed-server venv, torch): same planning code as v1 (exec of the gridworld_hier.py prefix, --steps 0), but
         per decision dumps EVERY imagined step of the chosen trajectory (frames t+1..t+6 and the imagined agent cell in
         each), the two next-best level-1 alternatives, and — after executing the first action — whether the imagined
         t+1 cell matched the real one. Episodes: short / mid / long, same configs as v1 (rng seed 5).
  render (trading venv, matplotlib, no torch): per decision 8 frames — plan (numbered path, no fat arrows), the
         imagined rollout t+1..t+6 (ghost agent on the real map + the model's imagined observation), the execution
         frame with the t+1 verdict — plus a verdict card per episode. PNG -> ffmpeg.

Run: python scripts/gridworld_hier_video2.py --stage data --models <ckpt> --score dyn --dyn-roll --dyn-head mean --path-w 0.3 \
          --json <out.json> --caption "..." ; python scripts/gridworld_hier_video2.py --stage render --json <out.json> --out <out.mp4>
"""
import argparse, json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="")
ap.add_argument("--out", default="gridworld_hier_v2.mp4")
ap.add_argument("--json", default="gwh_video_v2_steps.json")
ap.add_argument("--fps", type=int, default=4); ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--k-top", type=int, default=3); ap.add_argument("--subgoal-w", type=float, default=0.3)
ap.add_argument("--budget", type=int, default=25); ap.add_argument("--stage", default="data", choices=["data", "render"])
ap.add_argument("--no-t", action="store_true")
ap.add_argument("--score", default="argmax", choices=["argmax", "exp", "dyn"]); ap.add_argument("--path-w", type=float, default=0.0)
ap.add_argument("--caption", default=None, help="first suptitle line (which model)")
ap.add_argument("--dyn-roll", action="store_true"); ap.add_argument("--dyn-head", default=None, help="cell|mean|frame (mode of the loaded dynamics head)")
ap.add_argument("--agent-mask", action="store_true", help="teleport mask in the decode (gridworld_hier.py --agent-mask): the imagined agent can only move to a reachable cell")
ap.add_argument("--adaptive", action="store_true", help="adaptive horizon (gridworld_hier.py --adaptive): level 1 imagines min(3, distance-to-goal) frames and level 2 is skipped when a level-1 chunk already ends at the goal")
ap.add_argument("--frames", default="scratch/gwh_v2_frames", help="render: directory for the PNG frames")
args = ap.parse_args()

G = 8; PAD, MASK, BOS, EOS, UNK, EMPTY, WALL, AGENT, GOAL, DIST = range(10)
KEY = 15
ACT = {10: (-1, 0), 11: (1, 0), 12: (0, -1), 13: (0, 1), 14: (0, 0)}; ACTS = list(ACT)
ANAME = {10: "↑", 11: "↓", 12: "←", 13: "→", 14: "•"}
WALLS = np.zeros((G, G), bool); WALLS[4, :] = True; WALLS[:, 4] = True
for (r, c) in [(4, 2), (4, 6), (2, 4), (6, 4)]:
    WALLS[r, c] = False
FREE = [(r, c) for r in range(G) for c in range(G) if not WALLS[r, c]]

# ----------------------------------------------------------------------------- render stage (no torch)
if args.stage == "render":
    import shutil
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle, Polygon

    FIG_W, FIG_H, DPI = 12.0, 6.8, 100            # 1200 x 680 (libx264 needs even sizes)
    BG, FLOOR, GRID = "#faf8f3", "#f4f1ea", "#e4dfd3"
    WALLC, GOALC, AGENTC, DISTC = "#1f2a30", "#3a9d5d", "#1f6feb", "#e07a1f"
    GHOSTC, L1C, L2C = "#d6336c", "#0b3d91", "#6c757d"
    COL = {EMPTY: FLOOR, WALL: WALLC, GOAL: GOALC, AGENT: AGENTC, DIST: DISTC, KEY: "#b08900"}
    LAYOUT = {"real": [0.025, 0.105, 0.345, 0.613], "right": [0.395, 0.105, 0.345, 0.613],
              "alt0": [0.765, 0.265, 0.090, 0.160], "alt1": [0.880, 0.265, 0.090, 0.160]}
    TEXT_X, TEXT_SIZE = 0.765, 8.8

    def grid(ax, fr, title=None, size=9.5):
        f = np.array(fr).reshape(G, G)
        for r in range(G):
            for c in range(G):
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=COL.get(int(f[r, c]), FLOOR), edgecolor=GRID, lw=0.7))
        # static markers taken from the frame itself (goal star, distractor diamond, key)
        for r in range(G):
            for c in range(G):
                v = int(f[r, c])
                if v == GOAL:
                    ax.plot(c + 0.5, r + 0.5, marker="*", ms=17, color="white", mec="#1e6b3a", mew=0.8, ls="none", zorder=3)
                elif v == DIST:
                    ax.plot(c + 0.5, r + 0.5, marker="D", ms=9, color="white", mec="#9a5410", mew=0.8, ls="none", zorder=3)
                elif v == KEY:
                    ax.plot(c + 0.5, r + 0.5, marker="P", ms=11, color="white", mec="#7a5d00", mew=0.8, ls="none", zorder=3)
        ax.set_xlim(0, G); ax.set_ylim(G, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if title:
            ax.set_title(title, fontsize=size, pad=6, color="#222", linespacing=1.1)

    def agent_disc(ax, cell, color=AGENTC, r=0.30, alpha=1.0, z=4):
        ax.add_patch(Circle((cell[1] + 0.5, cell[0] + 0.5), r, facecolor=color, edgecolor="white", lw=1.4, alpha=alpha, zorder=z))

    def overlay(ax, ov, pos, kind="plan"):
        path = ov.get("path") or []
        k_done = 0 if kind != "imag" else (max(g[1] for g in ov["ghosts"]) if ov.get("ghosts") else 0)
        for c in ov.get("trail") or []:            # cells the real agent already visited
            ax.add_patch(Circle((c[1] + 0.5, c[0] + 0.5), 0.11, facecolor=AGENTC, edgecolor="white", lw=0.8, alpha=0.55, zorder=3))
        pts = [tuple(pos)] + [tuple(c) for c, _, _, _ in path]
        for i in range(1, len(pts)):
            if pts[i] == pts[i - 1]:
                continue
            lvl = path[i - 1][3]
            (r0, c0), (r1, c1) = pts[i - 1], pts[i]
            ax.annotate("", xy=(c1 + 0.5, r1 + 0.5), xytext=(c0 + 0.5, r0 + 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=L1C if lvl == 1 else L2C, lw=2.0 if lvl == 1 else 1.6,
                                        linestyle="-" if lvl == 1 else (0, (3, 3)), shrinkA=11, shrinkB=13, alpha=0.9), zorder=5)
        for c, k1, k2, lvl in path:        # numbered discs inside the cells; the ghost discs carry the numbers of the steps already imagined
            if k2 <= k_done:
                continue
            lab = str(k1) if k1 == k2 else f"{k1}-{k2}"
            if list(c) == list(pos):       # back on the agent's cell: a small disc in the corner, clear of the agent disc (r 0.30)
                ax.add_patch(Circle((c[1] + 0.17, c[0] + 0.17), 0.13, facecolor=L1C if lvl == 1 else L2C, edgecolor="white", lw=0.8, zorder=9.5))
                ax.text(c[1] + 0.17, c[0] + 0.17, lab, ha="center", va="center", fontsize=4.8, color="white", fontweight="bold", zorder=9.6)
                continue
            small = (k1 != k2)             # several steps on one cell: slightly larger disc for the range label
            rr, fs = (0.24, 6.5) if small else (0.21, 7.5)
            ax.add_patch(Circle((c[1] + 0.5, c[0] + 0.5), rr, facecolor=L1C if lvl == 1 else L2C, edgecolor="white", lw=1.0, zorder=6))
            ax.text(c[1] + 0.5, c[0] + 0.5, lab, ha="center", va="center", fontsize=fs, color="white", fontweight="bold", zorder=7)
        for c, k, a in ov.get("ghosts") or []:   # imagined agent along the rollout (current step opaque, trail translucent)
            if a < 0.9 and list(c) == list(pos):   # a trail ghost on the agent's current cell adds nothing under the agent disc
                continue
            agent_disc(ax, c, color=GHOSTC, r=0.30 if a >= 0.9 else 0.22, alpha=a, z=6.5 if a < 0.9 else 8)
            ax.text(c[1] + 0.5, c[0] + 0.5, str(k), ha="center", va="center", fontsize=8 if a >= 0.9 else 6.5, color="white", fontweight="bold", zorder=8, alpha=min(1, a + 0.3))
        if kind == "exec":                         # execution frame: ring around the real agent when the imagined t+1 was right
            if ov.get("match"):
                ax.add_patch(Circle((pos[1] + 0.5, pos[0] + 0.5), 0.42, fill=False, edgecolor=GHOSTC, lw=2.4, zorder=8))
            else:
                m = ov["imag_t1"]
                ax.add_patch(Circle((m[1] + 0.5, m[0] + 0.5), 0.30, facecolor=GHOSTC, edgecolor="white", lw=1.2, ls="--", alpha=0.85, zorder=6))
                ax.text(m[1] + 0.5, m[0] + 0.5, "1", ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=7)
        if ov.get("ring"):
            rg = ov["ring"]
            ax.add_patch(Circle((rg[1] + 0.5, rg[0] + 0.5), 0.47, fill=False, edgecolor=GHOSTC, lw=2.6, zorder=6))

    frames = json.load(open(args.json))
    tmpd = args.frames if os.path.isabs(args.frames) else os.path.join(REPO, args.frames)
    shutil.rmtree(tmpd, ignore_errors=True); os.makedirs(tmpd, exist_ok=True)
    k = 0
    for fr in frames:
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
        if fr["kind"] == "done":
            ax = fig.add_axes([0.05, 0.25, 0.90, 0.50]); ax.axis("off")
            ax.add_patch(Rectangle((0.02, 0.05), 0.96, 0.90, transform=ax.transAxes, facecolor="white", edgecolor=GRID, lw=1.2))
            ax.text(0.5, 0.72, fr["ep_label"], ha="center", va="center", fontsize=15, color="#444", transform=ax.transAxes)
            ax.text(0.5, 0.47, fr["done"], ha="center", va="center", fontsize=21, fontweight="bold",
                    color="#1e6b3a" if fr["done"].startswith("GOAL") else "#b02a37", transform=ax.transAxes)
            ax.text(0.5, 0.22, fr["sub"], ha="center", va="center", fontsize=11.5, color="#333", transform=ax.transAxes)
            fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=DPI, facecolor=BG); plt.close(fig); k += 1; continue

        for yy, line, size, bold, col in ((0.975, fr["suptitle"][0], 10.5, True, "#222"), (0.935, fr["suptitle"][1], 8.5, False, "#555")):
            size = min(size, size * 112 / max(1, len(line)))       # long captions shrink instead of being cut
            fig.text(0.5, yy, line, ha="center", va="top", fontsize=size, fontweight="bold" if bold else "normal", color=col)
        ax_r = fig.add_axes(LAYOUT["real"]); grid(ax_r, fr["real"], fr["real_title"])
        # real agent on top of everything static
        f_real = np.array(fr["real"]).reshape(G, G)
        for r in range(G):
            for c in range(G):
                if f_real[r, c] == AGENT:
                    agent_disc(ax_r, (r, c), z=9)
        overlay(ax_r, fr.get("overlay") or {}, fr["pos"], fr["kind"])
        badge = fr.get("badge")
        if badge:  # execution verdict, top-right of the real map
            ax_r.text(G - 0.15, 0.25, badge[0], ha="right", va="center", fontsize=11, fontweight="bold",
                      color="#1e6b3a" if badge[1] else "#b02a37", transform=ax_r.transData,
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID, alpha=0.95), zorder=9)
        ax_i = fig.add_axes(LAYOUT["right"]); grid(ax_i, fr["right"]["frame"], fr["right"]["title"])
        f_i = np.array(fr["right"]["frame"]).reshape(G, G)
        for r in range(G):
            for c in range(G):
                if f_i[r, c] == AGENT:
                    agent_disc(ax_i, (r, c), color=GHOSTC)
        # text column
        y = 0.90
        for line in fr["text"]:
            if line == "":
                y -= 0.03; continue
            bold = line.startswith("decisión") or line.startswith("alternativas") or line.startswith("paso imaginado") or line.startswith("se ejecuta")
            col = "#888" if line == fr["ep_label"] else ("#b02a37" if "NO coincide" in line else ("#1e6b3a" if "COINCIDE" in line else "#222"))
            size = min(TEXT_SIZE, TEXT_SIZE * 40 / len(line))     # a line longer than the column shrinks instead of being cut
            fig.text(TEXT_X, y, line, fontsize=size, fontweight="bold" if bold else "normal", color=col, va="top", family="DejaVu Sans Mono")
            y -= 0.0275
        if fr.get("alts"):
            fig.text(TEXT_X, 0.505, f"alternativas de nivel 1 · t+{fr.get('alts_h', 3)}", fontsize=8.5, color="#555", va="top", family="DejaVu Sans Mono")
        for j, alt in enumerate(fr.get("alts") or []):
            ax_a = fig.add_axes(LAYOUT[f"alt{j}"]); grid(ax_a, alt["frame"], alt["label"], size=7.5)
            fa = np.array(alt["frame"]).reshape(G, G)
            for r in range(G):
                for c in range(G):
                    if fa[r, c] == AGENT:
                        agent_disc(ax_a, (r, c), color=GHOSTC, r=0.28)
        fig.text(0.5, 0.055, fr["legend"][0], ha="center", fontsize=8.2, color="#444")
        fig.text(0.5, 0.022, fr["legend"][1], ha="center", fontsize=8.2, color="#444")
        fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=DPI, facecolor=BG); plt.close(fig); k += 1
    out = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.system(f"ffmpeg -y -loglevel error -framerate {args.fps} -i {tmpd}/f%04d.png -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart {out}")
    print("frames", k, "->", out, os.path.getsize(out)); sys.exit(0)

# ----------------------------------------------------------------------------- data stage (torch)
import torch, torch.nn.functional as F
from collections import deque
sys.path.insert(0, os.path.join(REPO, "src"))
src = open(os.path.join(REPO, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
sys.argv = ["gridworld_hier.py", "--steps", "0", "--rounds-ar", str(args.rounds), "--k-top", str(args.k_top),
            "--subgoal-w", str(args.subgoal_w), "--score", args.score, "--path-w", str(args.path_w)] + (["--no-t"] if args.no_t else []) + (["--dyn-head", args.dyn_head] if args.dyn_head else []) + (["--agent-mask"] if args.agent_mask else []) + (["--adaptive"] if args.adaptive else [])
_exec = {"__name__": "gwh", "__file__": os.path.join(REPO, "scripts", "gridworld_hier.py")}
exec(compile(src, "gridworld_hier.py", "exec"), _exec)
DEV = "cuda"; Layout = _exec["Layout"]; build_batch = _exec["build_batch"]; decode_ar = _exec["decode_ar"]; frame_cost = _exec["frame_cost"]
frame_cost_exp = _exec["frame_cost_exp"]; ROLL = args.score == "dyn" and args.dyn_roll
DEC = _exec["roll_dyn"] if ROLL else decode_ar; FWD_PER_FRAME = 1 if ROLL else (args.rounds + 1)
move = _exec["move"]; render_frame = _exec["render"]; bfs = _exec["bfs"]; seq_from = _exec["seq_from"]; CANDS = _exec["CANDS"]
H = 3; CTX_F = 3
lay1, lay2 = Layout(CTX_F, H), Layout(CTX_F, 2 * H)

m = _exec["make_model"]()
_ck = torch.load(args.models, map_location=DEV, weights_only=False)
m.load_state_dict(_ck["mdlm"], strict=True); m.eval()
if _exec.get("DYN") is not None: _exec["DYN"].load_state_dict(_ck["head"]); _exec["DYN"].eval()

def plan(ctx, dist_goal, pos=None):
    seq1 = build_batch(ctx, CANDS, lay1)
    H1 = int(max(1, min(H, int(dist_goal[tuple(pos)])))) if (args.adaptive and pos is not None) else H   # --adaptive: nothing beyond the goal
    dec1 = DEC(m, seq1, lay1, 0, H1)
    EXP = args.score in ("exp", "dyn")
    if EXP: dec1, p1, pf1 = dec1
    base1 = frame_cost_exp(p1, dist_goal) if EXP else frame_cost(dec1[:, lay1.frame_slice(H1 - 1)], dist_goal)
    cost1 = base1
    if args.path_w > 0: cost1 = cost1 + args.path_w * (sum(frame_cost_exp(pf1[:, k], dist_goal) for k in range(pf1.shape[1])) if EXP else sum(frame_cost(dec1[:, lay1.frame_slice(k)], dist_goal) for k in range(H1)))
    if args.adaptive and float(base1.min()) <= 0.02:        # a level-1 chunk already ends at the goal: extending it cannot beat cost 0 -> no level 2
        i1 = int(cost1.argmin().item()); order1 = cost1.argsort()
        frames_l1 = [dec1[i1, lay1.frame_slice(k)].cpu().tolist() for k in range(H1)]
        return {"c1": CANDS[i1].tolist(), "c2": [], "imag_frames": frames_l1, "sub": frames_l1[-1], "cost1": float(cost1[i1]), "final_bfs": float(base1[i1]),
                "alts": [(dec1[int(order1[j]), lay1.frame_slice(H1 - 1)].cpu().tolist(), CANDS[int(order1[j])].tolist(), float(cost1[int(order1[j])])) for j in (1, 2)],
                "n_fwd": int(CANDS.shape[0] * H1 * FWD_PER_FRAME), "skipped_l2": True}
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
    # every imagined step of the chosen trajectory: level-1 frames t+1..t+3 from dec1, level-2 frames t+4..t+6 from dec2
    frames_l1 = [dec1[int(top.indices[i1]), lay1.frame_slice(k)].cpu().tolist() for k in range(H)]
    frames_l2 = [dec2[best, lay2.frame_slice(H + k)].cpu().tolist() for k in range(H)]
    return {"c1": CANDS[int(top.indices[i1])].tolist(), "c2": CANDS[best % CANDS.shape[0]].tolist(),
            "imag_frames": frames_l1 + frames_l2,
            "sub": dec1[int(top.indices[i1]), lay1.frame_slice(H - 1)].cpu().tolist(), "cost1": float(cost1[int(top.indices[i1])]),
            "final_bfs": float(cost2[best] - args.subgoal_w * cost1[int(top.indices[i1])]),
            "alts": [(dec1[int(order1[j]), lay1.frame_slice(H - 1)].cpu().tolist(), CANDS[int(order1[j])].tolist(), float(cost1[int(order1[j])])) for j in (1, 2)],
            "n_fwd": int(CANDS.shape[0] * H * FWD_PER_FRAME + seq2.shape[0] * H * FWD_PER_FRAME), "skipped_l2": False}

def cell_of(frame):
    c = int((np.array(frame) == AGENT).argmax()); return [c // G, c % G]

rng = np.random.default_rng(5)
episodes = []
for want in ("short", "mid", "long"):
    while True:
        s, g = FREE[rng.integers(len(FREE))], FREE[rng.integers(len(FREE))]
        if s == g: continue
        d = bfs(g)[s]
        if (want == "short" and d <= 4) or (want == "mid" and 5 <= d <= 9) or (want == "long" and d >= 10):
            episodes.append(((int(s[0]), int(s[1])), (int(g[0]), int(g[1])), d, want)); break

KIND = {"short": "CORTO", "mid": "MEDIO", "long": "LARGO"}
LEGEND = ["azul = agente real · ★ verde = goal · ◆ naranja = distractor (se teletransporta) · rosa = agente IMAGINADO por el modelo · aro rosa = subgoal (t+3)",
          "números 1-6 = posición imaginada en t+1..t+6 · línea azul = chunk de nivel 1 que se ejecuta · línea gris punteada = extensión de nivel 2 · a la derecha: la OBSERVACIÓN imaginada paso a paso"]
frames = []; nm = lambda c: " ".join(ANAME[int(x)] for x in c)
for (start, goal, d0, kind) in episodes:
    dist_goal = bfs(goal); pos = start; distr = FREE[rng.integers(len(FREE))]
    f0 = np.array(render_frame(start, goal, distr)); frames_real = [f0]; acts = []; n_fwd = 0; hits = 0; n_exec = 0
    frames_real_cells = [[int(start[0]), int(start[1])]]       # cells the real agent visited (trail)
    ep_label = f"EPISODIO {KIND[kind]} · start {start} → goal {goal} · BFS óptimo {d0}"
    for step in range(args.budget):
        pad = max(0, CTX_F - len(frames_real)); ctx_frames = ([frames_real[0]] * pad + frames_real)[-CTX_F:]
        ctx_acts = acts[-(CTX_F - 1):] if len(acts) >= CTX_F - 1 else ([14] * (CTX_F - 1 - len(acts)) + acts)
        pl = plan(seq_from(ctx_frames, ctx_acts), dist_goal, pos); n_fwd += pl["n_fwd"]
        a = int(pl["c1"][0])
        nplan = len(pl["imag_frames"]); l2 = pl["c2"]                                    # imagined steps of this plan (adaptive: fewer near the goal, no level 2 once reached)
        # cells along the imagined trajectory (real map): pos -> c1 -> c2
        cells = []; p = pos
        for i, a_h in enumerate(pl["c1"] + pl["c2"]):
            p = move(p, int(a_h)); cells.append([int(p[0]), int(p[1])])
        path = []                                   # consecutive steps that land on the same cell ("stay") become one disc "k1-k2"
        for i, c in enumerate(cells):
            if path and path[-1][0] == c:
                path[-1][2] = i + 1; continue
            path.append([c, i + 1, i + 1, 1 if i < H else 2])
        real_trail = [[int(f[0]), int(f[1])] for f in frames_real_cells]
        sub = cell_of(pl["sub"])
        bfs_now = int(dist_goal[pos])
        head = [f"{ep_label}", "", f"decisión {step + 1} / {args.budget}", f"BFS al goal ahora: {bfs_now}"]
        h1 = H if l2 else nplan                                                                              # frame the level-1 cost refers to (t+3, or the adaptive horizon)
        cost_line = f"BFS(t+{h1}) = {pl['cost1']:.0f}" + (f"   BFS(t+{nplan}) = {pl['final_bfs']:.0f}" if l2 else "")
        plan_txt = head + ["", f"chunk elegido t+1..t+{len(pl['c1'])}: {nm(pl['c1'])}",
                           (f"extensión   t+{len(pl['c1']) + 1}..t+{nplan}: {nm(l2)}" if l2 else "extensión:  —  nivel 2 OMITIDO: un chunk ya termina en el goal"),
                           cost_line, "", f"{n_fwd / max(1, step + 1):,.0f} forwards / decisión",
                           ("125 chunks × 3 → top 3 → 375 ext." if l2 else f"125 chunks × {len(pl['c1'])} frame(s) · sin nivel 2 · {pl['n_fwd']:,} forwards esta decisión")]
        alts = [{"frame": pl["alts"][j][0], "label": f"alt {j + 1} · BFS {pl['alts'][j][2]:.0f}\n{nm(pl['alts'][j][1])}"} for j in range(2)]
        suptitle = [args.caption or "MDLM como world model JERÁRQUICO (estilo H-JEPA, FourRoom de tokens)",
                    ("nivel 1: imagina t+3 para 125 chunks de 3 acciones · nivel 2: extiende los 3 mejores hasta t+6 · se ejecuta la 1ª acción del mejor" if l2 else
                     f"nivel 1: imagina t+{len(pl['c1'])} (distancia al goal) para 125 chunks · nivel 2 OMITIDO: el goal ya está dentro del chunk · se ejecuta la 1ª acción del mejor")]
        common = {"suptitle": suptitle, "ep_label": ep_label, "legend": LEGEND, "alts": alts, "goal": list(goal), "alts_h": (H if l2 else nplan)}
        # frame 1: the plan
        frames.append(dict(common, kind="plan", step=step, pos=[int(pos[0]), int(pos[1])], real=frames_real[-1].tolist(),
                           real_title=f"MUNDO REAL · paso {step + 1} · plan de {nplan} paso{'s' if nplan > 1 else ''}",
                           overlay={"path": path, "ring": sub, "trail": real_trail}, text=plan_txt, budget=args.budget,
                           right={"frame": pl["imag_frames"][-1], "title": f"IMAGINADO t+{nplan} · final del plan"}))
        # frames 2-7: the imagined rollout, one imagined step per frame (the full plan stays visible, the steps already imagined become ghosts)
        for k_, fr_ in enumerate(pl["imag_frames"]):
            c_ = cell_of(fr_)
            ghosts = [[cells[j], j + 1, 0.45 if j < k_ else 0.0] for j in range(k_)] + [[c_, k_ + 1, 1.0]]
            lvl = 1 if k_ < H else 2
            txt = head + ["", f"paso imaginado t+{k_ + 1} de {len(pl['imag_frames'])} · {'nivel 1' if lvl == 1 else 'nivel 2'}",
                          f"acción imaginada: {ANAME[int((pl['c1'] + pl['c2'])[k_])]}",
                          f"agente imaginado en {c_}", f"BFS al goal desde ahí: {int(dist_goal[tuple(c_)])}",
                          "", cost_line]
            frames.append(dict(common, kind="imag", step=step, pos=[int(pos[0]), int(pos[1])], real=frames_real[-1].tolist(),
                               real_title=f"MUNDO REAL · imaginando t+{k_ + 1} · fantasma en {tuple(c_)}",
                               overlay={"path": path, "ghosts": ghosts, "ring": sub, "trail": real_trail}, text=txt,
                               right={"frame": fr_, "title": f"IMAGINADO t+{k_ + 1} · lo que el modelo predice"}))
        # execute the first action; compare with the imagined t+1
        acts.append(a); prev_pos = pos; pos = move(pos, a); n_exec += 1; frames_real_cells.append([int(pos[0]), int(pos[1])])
        imag_t1 = cell_of(pl["imag_frames"][0]); ok = (list(pos) == imag_t1); hits += int(ok)
        if rng.random() < 0.05: distr = FREE[rng.integers(len(FREE))]
        elif rng.random() < 0.7: distr = move(distr, ACTS[rng.integers(4)])
        frames_real.append(np.array(render_frame(pos, goal, distr)))
        txt = head + ["", f"se ejecuta la 1ª acción: {ANAME[a]}", f"agente real ahora en {list(pos)}", "",
                      f"imaginado t+1: {imag_t1}  →  {'COINCIDE' if ok else 'NO coincide'}", "",
                      f"aciertos t+1 en el episodio: {hits}/{n_exec}"]
        frames.append(dict(common, kind="exec", step=step, pos=[int(pos[0]), int(pos[1])], real=frames_real[-1].tolist(),
                           real_title=f"MUNDO REAL · paso {step + 1} ejecutado · vs t+1 imaginado",
                           overlay={"match": ok, "imag_t1": imag_t1, "ring": sub, "trail": real_trail + [[int(pos[0]), int(pos[1])]]},
                           badge=[("✓ imaginado = real" if ok else "✗ imaginado ≠ real"), ok], text=txt,
                           right={"frame": pl["imag_frames"][0], "title": "IMAGINADO t+1 · lo que había predicho"}))
        if pos == goal:
            frames.append({"kind": "done", "ep_label": ep_label,
                           "done": f"GOAL en {len(acts)} pasos (óptimo {d0})",
                           "sub": f"{n_fwd / len(acts):,.0f} forwards por decisión · imaginación a t+1 acertada {hits}/{n_exec}"})
            break
    else:
        frames.append({"kind": "done", "ep_label": ep_label, "done": f"SIN GOAL en {args.budget} pasos (óptimo {d0})",
                       "sub": f"{n_fwd / len(acts):,.0f} forwards por decisión · imaginación a t+1 acertada {hits}/{n_exec}"})

json.dump(frames, open(args.json, "w"))
print("frames", len(frames), "->", args.json)
