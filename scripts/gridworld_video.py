"""Video of the flat MDLM planner in the token FourRoom (two stages, two venvs):
  data   (embed-server venv, torch): run 3 episodes; per planning step dump the real frame, the chosen 3-action plan
                                     and the 4 best IMAGINED frames (decoded autoregressively) -> JSON
  render (trading venv, matplotlib): draw the steps -> PNG -> ffmpeg mp4
Run: python scripts/gridworld_video.py --stage data ; python scripts/gridworld_video.py --stage render
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gw_models.pt")
ap.add_argument("--out", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gridworld_planner.mp4")
ap.add_argument("--json", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/gw_video_steps.json")
ap.add_argument("--fps", type=int, default=4); ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--budget", type=int, default=25); ap.add_argument("--stage", default="data", choices=["data", "render"])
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
    from matplotlib.patches import FancyArrow
    COL = {EMPTY: "#f4f1ea", WALL: "#1f2a30", GOAL: "#3a9d5d", AGENT: "#1f6feb", DIST: "#e07a1f"}

    def draw(ax, frame, title, arrows=None, agent_color=None):
        f = np.array(frame).reshape(G, G)
        for r in range(G):
            for c in range(G):
                v = int(f[r, c]); col = COL.get(v, "#f4f1ea")
                if v == AGENT and agent_color: col = agent_color
                ax.add_patch(plt.Rectangle((c, r), 1, 1, color=col))
        ax.set_xlim(0, G); ax.set_ylim(G, 0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
        if arrows:
            for (a, (x, y)) in arrows:
                dr, dc = ACT[a]; ax.add_patch(FancyArrow(x + 0.5, y + 0.5, dc * 0.8, dr * 0.8, width=0.06, color="#111", alpha=0.65))

    steps = json.load(open(args.json))
    tmpd = os.path.dirname(args.json) + "/gw_frames"; shutil.rmtree(tmpd, ignore_errors=True); os.makedirs(tmpd)
    k = 0
    for st in steps:
        if "done" in st:
            fig, ax = plt.subplots(figsize=(10, 3)); ax.axis("off"); ax.text(0.5, 0.5, st["done"], ha="center", va="center", fontsize=18)
            fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=80); plt.close(fig); k += 1; continue
        fig = plt.figure(figsize=(10, 8.6)); ax0 = fig.add_subplot(3, 1, 1)
        draw(ax0, st["real"], st["title"], arrows=[(a, tuple(p)) for a, p in st["arrows"]])
        for i in range(4):
            ax = fig.add_subplot(3, 4, 5 + i); draw(ax, st["imag"][i], st["labels"][i], agent_color="#d6336c")
        fig.suptitle("MDLM como world model (FourRoom de tokens): imagina el frame t+3 para 125 planes de 3 acciones y elige el de menor distancia BFS al goal", fontsize=9)
        fig.text(0.5, 0.02, "azul = agente real · verde = goal · naranja = distractor que se teletransporta · rosa = agente IMAGINADO por el modelo", ha="center", fontsize=8)
        fig.savefig(os.path.join(tmpd, f"f{k:04d}.png"), dpi=80); plt.close(fig); k += 1
    os.system(f"ffmpeg -y -loglevel error -framerate {args.fps} -i {tmpd}/f%04d.png -c:v libx264 -pix_fmt yuv420p -crf 23 {args.out}")
    print("frames", k, "->", args.out, os.path.getsize(args.out)); sys.exit(0)

# ----------------------------------------------------------------------------- data stage (torch)
import torch, torch.nn.functional as F
from collections import deque
sys.path.insert(0, "src")
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig
DEV = "cuda"

def move(pos, a):
    dr, dc = ACT[a]; r, c = pos[0] + dr, pos[1] + dc
    return (r, c) if (0 <= r < G and 0 <= c < G and not WALLS[r, c]) else pos

def render_frame(agent, goal, distr):
    f = np.full((G, G), EMPTY); f[WALLS] = WALL; f[goal] = GOAL
    if distr is not None: f[distr] = DIST
    if agent is not None: f[agent] = AGENT
    return f.flatten().tolist()

def bfs(src):
    d = {src: 0}; q = deque([src])
    while q:
        p = q.popleft()
        for a in ACTS[:4]:
            n = move(p, a)
            if n not in d: d[n] = d[p] + 1; q.append(n)
    return d

def seq_from(frames, acts):
    out = []
    for i, f in enumerate(frames):
        out.extend(f.tolist() if hasattr(f, "tolist") else list(f))
        if i < len(acts): out.append(int(acts[i]))
    return out

m = MDLMBPEV4(MDLMConfig(vocab_size=V, d_model=128, n_heads=4, n_layers=4, max_seq_len=640, d_ff=256, dropout=0.0)).to(DEV).eval()
m.load_state_dict(torch.load(args.models, map_location=DEV, weights_only=False)["mdlm"], strict=True)
CTX_F = 5; CTX_LEN = CTX_F * 65 - 1; H = 3
CANDS = torch.tensor([[a, b, c] for a in ACTS for b in ACTS for c in ACTS], device=DEV)
FUT_START = CTX_LEN + (H - 1) * 65 + 1
L = CTX_LEN + H * 65
fidx = np.full(L, -1)
for i in range(CTX_F): fidx[i * 65:i * 65 + 64] = i
for h in range(H): fidx[CTX_LEN + h * 65 + 1: CTX_LEN + h * 65 + 65] = CTX_F + h
FIDX = torch.tensor(fidx, device=DEV)
T_IN = (H * G * G) / (8 * G * G)

def build_batch(ctx):
    seq = torch.full((CANDS.shape[0], L), MASK, dtype=torch.long, device=DEV)
    seq[:, :CTX_LEN] = torch.tensor(ctx, device=DEV)
    for h in range(H): seq[:, CTX_LEN + h * 65] = CANDS[:, h]
    return seq

def decode_final(seq):
    """autoregressive imagination of frames t+1..t+3 (commit each decoded frame before the next); returns the final frame per candidate."""
    seq = seq.clone()
    for h in range(H):
        mp = (FIDX == CTX_F + h)[None, :].expand_as(seq).clone()
        later = (FIDX > CTX_F + h)[None, :].expand_as(seq)
        for r in range(args.rounds):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hh = m(torch.where(mp | later, MASK, seq), torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
            probs = F.linear(hh.float(), m.token_emb.weight.float()).softmax(-1)
            for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT): probs[..., tok] = 0.0
            conf, arg = probs.max(-1); conf = conf.masked_fill(~mp, -1.0)
            seq = torch.where(mp, arg, seq)
            k = max(int(mp.sum(1).float().mean().item() / (args.rounds - r)), 1)
            mp.scatter_(1, conf.topk(k, dim=1).indices, False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hh = m(torch.where(mp | later, MASK, seq), torch.full((seq.shape[0],), T_IN, device=DEV), return_pre_proj=True)
        logits = F.linear(hh.float(), m.token_emb.weight.float())
        for tok in (PAD, MASK, BOS, EOS, UNK) + tuple(ACT): logits[..., tok] = float("-inf")
        seq = torch.where(mp, logits.argmax(-1), seq)
    return seq[:, FUT_START:FUT_START + G * G]

def plan(ctx, dist_goal):
    fin = decode_final(build_batch(ctx))
    cells = (fin == AGENT).float().argmax(-1); has = (fin == AGENT).any(-1)
    cost = torch.tensor([dist_goal.get((int(c // G), int(c % G)), 99) for c in cells.tolist()], device=DEV, dtype=torch.float32)
    cost = torch.where(has, cost, torch.full_like(cost, 99.0))
    order = cost.argsort()
    return order, cost, fin[order[:4]].cpu().numpy().tolist()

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
    frames = [np.array(render_frame(start, goal, distr))]; acts = []
    for step in range(args.budget):
        pad = max(0, CTX_F - len(frames)); ctx_frames = ([frames[0]] * pad + frames)[-CTX_F:]
        ctx_acts = acts[-(CTX_F - 1):] if len(acts) >= CTX_F - 1 else ([14] * (CTX_F - 1 - len(acts)) + acts)
        order, cost, top4 = plan(seq_from(ctx_frames, ctx_acts), dist_goal)
        best = int(order[0].item()); a = int(CANDS[best, 0].item())
        p = pos; arrows = []
        for h in range(H):
            a_h = int(CANDS[best, h].item()); arrows.append((a_h, [int(p[0]), int(p[1])])); p = move(p, a_h)
        title0 = f"MUNDO REAL  paso {step + 1}/{args.budget} · distancia BFS al goal {dist_goal[pos]} · inicio {d0}"
        if step == 0: title0 += f"  · episodio {'CORTO' if d0 <= 4 else ('MEDIO' if d0 <= 9 else 'LARGO')}"
        labels = [" ".join(ANAME[int(x)] for x in CANDS[int(order[i].item())].tolist()) + f" · costo {cost[int(order[i].item())].item():.0f}" for i in range(4)]
        steps.append({"real": frames[-1].tolist(), "title": title0, "arrows": arrows, "imag": top4, "labels": labels})
        acts.append(a); pos = move(pos, a)
        if rng.random() < 0.05: distr = FREE[rng.integers(len(FREE))]
        elif rng.random() < 0.7: distr = move(distr, ACTS[rng.integers(4)])
        frames.append(np.array(render_frame(pos, goal, distr)))
        if pos == goal:
            steps.append({"done": f"GOAL ALCANZADO en {len(acts)} pasos (BFS óptimo {d0})"}); break
    else:
        steps.append({"done": f"FRACASO en {args.budget} pasos: el planificador PLANO no ve más allá de 3 pasos (H-JEPA: por eso la jerarquía)"})
json.dump(steps, open(args.json, "w"))
print("steps", len(steps), "->", args.json)
