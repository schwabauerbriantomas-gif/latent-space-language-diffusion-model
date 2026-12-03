"""Token gridworld (FourRoom + distractor): H-JEPA's HIERARCHY with the MDLM as the simulator (+ Law A control).

§7 (gridworld_wm.py) showed: every flat planner fails at BFS >= 10 (0/13); the best MDLM planner is the generative one
(imagine with decoded rollouts -> score with the maze's own metric, 36 %). H-JEPA fixes its flat planner (18 % AntMaze)
with a two-level scheme: a high level that picks a temporally-extended subgoal and a low level that reaches it.
Token analogue implemented here (`hier`):
  level 1 (high) : 125 candidate 3-action chunks, decoded frame-by-frame with the MDLM (ctx = 3 frames, 6 imagined frames
                   fit in the model's 640 positions); keep the k chunks whose final decoded frame is closest to the goal (BFS).
  level 2 (low)  : extend each kept chunk with 125 more 3-action chunks (the decoded chunk-1 frames are committed as context),
                   decode, and choose the 6-step trajectory minimising BFS(final) + 0.3 * BFS(subgoal frame). Execute its
                   first action, replan (receding horizon, like the flat planner, but with a 6-step effective horizon).
Controls: `flat_c5` (= §7 mdlm_decoded_ar, 5-frame context), `flat` (3-frame context, same as level 1 alone).
Law A control: --no-t trains the world model as MDLMV7 without the t->AdaLN path (time_cond=False).
Run: python scripts/gridworld_hier.py --steps 3000 --configs 100 --variants flat_c5,flat,hier
"""
import argparse, json, os, sys, time
from collections import deque
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--bb-lr", type=float, default=3e-4, help="backbone LR (0 = frozen: train the dynamics head post hoc on a loaded backbone)")
ap.add_argument("--n-traj", type=int, default=20000); ap.add_argument("--configs", type=int, default=100)
ap.add_argument("--budget", type=int, default=25); ap.add_argument("--H", type=int, default=3)
ap.add_argument("--rounds-ar", type=int, default=4); ap.add_argument("--k-top", type=int, default=3)
ap.add_argument("--subgoal-w", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--variants", default="flat_c5,flat,hier")
ap.add_argument("--no-t", action="store_true", help="train the world model without the time path (Law A)")
ap.add_argument("--tag", default="v4t"); ap.add_argument("--out", default="")
ap.add_argument("--save", default=""); ap.add_argument("--load", default="")
ap.add_argument("--verbose", action="store_true")
ap.add_argument("--chunk", type=int, default=125)
ap.add_argument("--path-w", type=float, default=0.0, help="weight of the summed per-frame cost along the chunk: tie-breaker that prefers arriving early and not detouring (0 = off, the original planner)")
ap.add_argument("--dyn-joint", action="store_true", help="let the dynamics head backprop into the backbone (default: read-only head)")
ap.add_argument("--dyn-fullmask", action="store_true", help="train with frame j+1 fully masked: the exact regime of --dyn-roll")
ap.add_argument("--dyn-roll", action="store_true", help="plan with the rollable head (constructed frames, 1 forward per step) instead of the token decode")
ap.add_argument("--dyn-head", nargs="?", const="cell", default=None, help="[cell|frame] train a dynamics head: pooled hidden state of frame t + action token -> agent cell of frame t+1 (the JEPA-style rollable predictor, on the MDLM backbone)")
ap.add_argument("--score", default="argmax", choices=["argmax", "exp", "dyn"], help="argmax: BFS of the decoded agent cell (original); exp: EXPECTED BFS under the model's own distribution of the agent cell in the scored frame (hallucinated cells weighted by their probability)")
ap.add_argument("--agent-mask", action="store_true", help="teleport mask: in every decoded future frame the agent cell is restricted to the cells physically reachable in one step from the agent cell of the previous frame (the cell itself + the free neighbours; the door cell once the KEY is gone in the door env) — an imagined jump is impossible. Applies to the confidence unmasking, to the final argmax and to the --score exp distribution of every decoded frame.")
ap.add_argument("--adaptive", action="store_true", help="adaptive horizon: level 1 imagines min(H, distance-to-goal) frames (nothing beyond the goal) and level 2 is skipped when a level-1 chunk already ends at the goal (last-frame cost <= --reach-eps): the forwards per decision shrink with the distance")
ap.add_argument("--reach-eps", type=float, default=0.02, help="--adaptive: last-frame cost of a level-1 chunk counted as 'the goal is reached' (0 = exactly at the goal)")
ap.add_argument("--commit-steps", type=int, default=1, help="actions of the chosen plan executed before replanning (1 = replan after every step, the paper's planner). Every executed step is checked against the imagined agent cell: a mismatch stops the sequence and the planner replans from the real position. Capped at the number of imagined frames (with --adaptive, fewer near the goal)")
ap.add_argument("--T", type=int, default=9, help="frames per training sequence (9 = room for the planner's level-2 layout: 3 ctx + 6 future)")
ap.add_argument("--mask-mode", default="train", choices=["train", "planner", "planner2"], help="train: random mask rate over the whole sequence (original); planner: context intact, last 1..4 future frames masked WHOLLY (breaks the iterative decode: the model never sees partial frames); planner2: context intact, last 1..4 future frames masked cell-wise with u ~ U(0,1) (what the 4-round unmasking actually shows the model)")
ap.add_argument("--anneal", type=float, default=0.0, help="linear LR decay to 0 over the last fraction of steps (0 = constant LR, original)")
ap.add_argument("--dyn-w", type=float, default=1.0, help="loss weight of the AGENT cell relative to the other cells (the distractor is partly random: weighting it x10 hurt, see C_dynw10)")
ap.add_argument("--dist-w", type=float, default=1.0, help="loss weight of the DIST cell in Push (the block: a deterministic entity). Default 1.0 because in FourRoom DIST is the random distractor and weighting it hurt")
ap.add_argument("--ctx-f", type=int, default=3, help="real frames of context (2..5)")
ap.add_argument("--H2", type=int, default=0, help="level-2 extension length in frames (0 = same as --H)")
ap.add_argument("--commit", default="all", choices=["all", "final"], help="what level 2 sees of the level-1 chunk: all decoded frames or only the subgoal (t+H) frame")
ap.add_argument("--time-one", action="store_true", help="time one hierarchical decision stage by stage and exit")
ap.add_argument("--env", default="fourroom", choices=["fourroom", "push", "door"], help="fourroom: agent + distractor (H-JEPA FourRoomDistractors); push: the second entity is a BLOCK the agent pushes (Push-T analog: two entities whose state depends on the actions; goal = block on the GOAL cell); door: two rooms, a locked door that opens when the agent takes a KEY (slow state change: the dynamics themselves change)")
ap.add_argument("--distractor-tp", type=float, default=0.05, help="per-step teleport probability of the distractor (H-JEPA's FourRoomDistractors tp35: 0.35)")
args = ap.parse_args()
torch.manual_seed(args.seed)
DEV = "cuda"

# ---------------------------------------------------------------- environment (fourroom identical to gridworld_wm.py; --env push|door add a second entity / a slow state change)
G = 8
PAD, MASK, BOS, EOS, UNK, EMPTY, WALL, AGENT, GOAL, DIST = range(10)
KEY = 15                                                             # door env only
ACT = {10: (-1, 0), 11: (1, 0), 12: (0, -1), 13: (0, 1), 14: (0, 0)}
ACTS = list(ACT); ENV = args.env; V = 16 if ENV == "door" else 15
N_OUT = G * G * (2 if ENV == "push" else 1)                          # head / probe outputs: agent cell (+ block cell in push)
WALLS = np.zeros((G, G), bool); DOOR = None
if ENV == "door":
    WALLS[:, 4] = True; DOOR = (3, 4); WALLS[DOOR] = True            # the ONLY crossing between the two rooms; locked (= wall) until the key is taken
else:
    WALLS[4, :] = True; WALLS[:, 4] = True
    for (r, c) in [(4, 2), (4, 6), (2, 4), (6, 4)]:
        WALLS[r, c] = False
FREE = [(r, c) for r in range(G) for c in range(G) if not WALLS[r, c]]
LEFT = [c for c in FREE if c[1] < 4]; RIGHT = [c for c in FREE if c[1] > 4]   # door env: the two rooms
BFS_ALL = {}                                                         # BFS_ALL[src][dst]: shortest path with walls (door closed in the door env)

def passable(cell, aux=None):
    return (0 <= cell[0] < G and 0 <= cell[1] < G) and (not WALLS[cell] or (cell == DOOR and aux is not None and aux.get("open")))

def move(pos, a, aux=None):
    dr, dc = ACT[a]; r, c = pos[0] + dr, pos[1] + dc
    return (r, c) if passable((r, c), aux) else pos

def bfs(src, open_door=False):
    """Shortest-path distances from src with the walls; open_door=True treats the door as passable (the planner's belief once the key is taken)."""
    d = {src: 0}; q = deque([src])
    while q:
        p_ = q.popleft()
        for a in ACTS[:4]:
            n = (p_[0] + ACT[a][0], p_[1] + ACT[a][1])
            ok = 0 <= n[0] < G and 0 <= n[1] < G and (not WALLS[n] or (open_door and n == DOOR))
            if ok and n not in d: d[n] = d[p_] + 1; q.append(n)
    return d

for _s in FREE: BFS_ALL[_s] = bfs(_s)

PUSH_REV = None
def push_rev():
    """Reverse edges of the joint (agent, block) dynamics of the push env, built once (every joint state x action -> successor)."""
    global PUSH_REV
    if ENV != "push" or PUSH_REV is not None: return PUSH_REV
    rev = {}
    for ag in FREE:
        for bl in FREE:
            if bl == ag: continue
            for a in ACTS[:4]:
                p2, ax2 = step_env(ag, {"block": bl, "distr": None, "key": None, "open": False}, a)
                if (p2, ax2["block"]) != (ag, bl): rev.setdefault((p2, ax2["block"]), []).append((ag, bl))
    PUSH_REV = rev; return rev

_PUSH_CACHE = {}
def push_dist(goal):
    """Exact optimal cost of the push task for this goal: number of agent steps to bring the block onto `goal`, by multi-source BFS over
    the joint (agent, block) space with the reverse edges (sources: every state with block == goal). A TRUE distance, so Law C applies."""
    if ENV != "push": return {}
    if goal in _PUSH_CACHE: return _PUSH_CACHE[goal]
    rev = push_rev(); d = {(ag, goal): 0 for ag in FREE if ag != goal}; q = deque(d.keys())
    while q:
        st = q.popleft()
        for prev in rev.get(st, []):
            if prev not in d: d[prev] = d[st] + 1; q.append(prev)
    _PUSH_CACHE[goal] = d; return d

def step_env(pos, aux, a):
    """One environment step with the env-specific rules (aux: dict with block / key / open / distr)."""
    aux = dict(aux); dr, dc = ACT[a]; tgt = (pos[0] + dr, pos[1] + dc); new = pos
    if ENV == "push" and aux.get("block") == tgt:
        b2 = (tgt[0] + dr, tgt[1] + dc)
        if passable(b2, aux): aux["block"] = b2; new = tgt    # push: the block moves one cell further if that cell is free
    elif passable(tgt, aux): new = tgt
    if ENV == "door" and aux.get("key") == new: aux["key"] = None; aux["open"] = True   # taking the key opens the door
    if ENV == "push" and new == aux.get("block"): new = pos   # cannot walk into the block without pushing it
    return new, aux

def render(agent, goal, distr=None, aux=None):
    f = np.full((G, G), EMPTY); f[WALLS] = WALL
    if ENV == "door" and aux is not None and aux.get("open"): f[DOOR] = EMPTY
    f[goal] = GOAL
    if aux is not None:
        if aux.get("block") is not None: f[aux["block"]] = DIST
        if aux.get("key") is not None: f[aux["key"]] = KEY
        if aux.get("distr") is not None: f[aux["distr"]] = DIST
    elif distr is not None: f[distr] = DIST
    f[agent] = AGENT
    return f.flatten()

def init_aux(rng, start, goal):
    if ENV == "push":
        b = FREE[rng.integers(len(FREE))]
        while b in (start, goal): b = FREE[rng.integers(len(FREE))]
        return {"block": b, "distr": None, "key": None, "open": False}
    if ENV == "door":
        k = LEFT[rng.integers(len(LEFT))]
        while k == start: k = LEFT[rng.integers(len(LEFT))]
        return {"block": None, "distr": None, "key": k, "open": False}
    return {"block": None, "distr": FREE[rng.integers(len(FREE))], "key": None, "open": False}

def reached_goal(pos, aux, goal):
    return (aux.get("block") == goal) if ENV == "push" else (pos == goal)

def episode(rng, T, start=None, goal=None, aux=None):
    """Random-walk training episode (50% random / 50% greedy toward the task-relevant entity in push and door, so that pushes / key pickups are in the data)."""
    if ENV == "door":
        start = start or LEFT[rng.integers(len(LEFT))]
        goal = goal or RIGHT[rng.integers(len(RIGHT))]
        if aux is not None and aux.get("open") and rng.random() < 0.5: goal = FREE[rng.integers(len(FREE))]   # open-door episodes: the goal is anywhere (it is just a walk)
    else:
        start = start or FREE[rng.integers(len(FREE))]
        goal = goal or FREE[rng.integers(len(FREE))]
        while goal == start: goal = FREE[rng.integers(len(FREE))]
    aux = init_aux(rng, start, goal) if aux is None else dict(aux)
    if ENV == "door" and aux is not None and rng.random() < 0.35:   # v4 data: 35% of the episodes start with the door already open in EITHER room (v2/v3 started them only in the right room: the head learned "door open -> agent in the right room" and predicted the agent's column in 5-7 wherever it was -> 6% / 2%)
        start = FREE[rng.integers(len(FREE))]; aux = {"block": None, "distr": None, "key": None, "open": True}
    push_focus = False
    if ENV == "push":
        push_focus = rng.random() < 0.5                             # v2 data: half the episodes are push-focused (block close, 80% greedy -> pushes), half are free random walks with the block anywhere (coverage of the approach / open-space motion the planner needs: v1 with push-focused data only -> 2% in eval, agent cell 29% right outside the training regime)
        if push_focus:
            for _ in range(30):
                if bfs(aux["block"])[start] <= 4: break
                aux["block"] = FREE[rng.integers(len(FREE))]
            while aux["block"] in (start, goal): aux["block"] = FREE[rng.integers(len(FREE))]
    frames, acts, pos = [], [], start
    for t in range(T):
        frames.append(render(pos, goal, aux=aux))
        if t == T - 1: break
        if rng.random() < ((0.8 if push_focus else 0.15) if ENV == "push" else 0.5):   # greedy toward the block (push) / the key then the goal (door)
            tgt = aux["block"] if ENV == "push" else (aux["key"] if aux.get("key") is not None else goal)
            if pos == tgt and ENV == "door": tgt = FREE[rng.integers(len(FREE))]   # v3 data: never sit on the target (the "post-key -> agent on the goal" shortcut made the head hallucinate the goal cell: door2 head 6%)
            dm = bfs(tgt, open_door=bool(aux.get("open"))); a = min(ACTS[:4], key=lambda a_: (dm.get(move(pos, a_, aux), 99), rng.random()))
        else: a = int(ACTS[rng.integers(5)])
        acts.append(a); pos, aux = step_env(pos, aux, a)
        if ENV == "fourroom":
            if rng.random() < args.distractor_tp: aux["distr"] = FREE[rng.integers(len(FREE))]
            elif rng.random() < 0.7: aux["distr"] = move(aux["distr"], ACTS[rng.integers(4)])
    return np.array(frames), np.array(acts), start, goal, aux

def seq_from(frames, acts):
    out = []
    for i, f in enumerate(frames):
        out.extend(f.tolist())
        if i < len(acts):
            out.append(int(acts[i]))
    return out

# ---------------------------------------------------------------- data (8-frame trajectories -> 519 tokens)
T = args.T; LEN = T * G * G + (T - 1)
fidx = np.full(LEN, -1)
for i in range(T):
    fidx[i * 65:i * 65 + 64] = i
FRAME_MASK_T = torch.tensor(fidx >= 0, device=DEV)
FIDX_T = torch.tensor(fidx, device=DEV)
rng = np.random.default_rng(args.seed)
X = torch.tensor(np.array([seq_from(*episode(rng, T)[:2]) for _ in range(args.n_traj)], dtype=np.int64), device=DEV)

# ---------------------------------------------------------------- model: v4 (with t path) or v7 without it (Law A)
def make_model():
    if args.no_t:
        from mdlm_v7 import MDLMConfigV7, MDLMV7
        return MDLMV7(MDLMConfigV7(vocab_size=V, d_model=128, n_heads=4, n_layers=4, max_seq_len=640, d_ff=256, dropout=0.0,
                                   time_cond=False), pad_id=PAD, mask_id=MASK).to(DEV)
    from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig
    return MDLMBPEV4(MDLMConfig(vocab_size=V, d_model=128, n_heads=4, n_layers=4, max_seq_len=640, d_ff=256, dropout=0.0),
                     pad_id=PAD, mask_id=MASK).to(DEV)

class DynHead(torch.nn.Module):
    """Dynamics head (Ley C, formal/PlannerLaws.lean): z_t = [hidden state at the agent's cell of frame t, mean hidden state of its 64 cells]
    (from the planner-regime forward: frames <= t visible, later frames masked) + action token a_t -> logits over the 64 cells of frame t+1.
    Read-only (z detached): joint backprop into the backbone wrecked the token decode; the frame mean alone carries no position
    (head at chance), the agent-cell hidden state does."""
    def __init__(self, d, mode="cell"):
        super().__init__()
        self.mode = mode; self.act_emb = torch.nn.Embedding(V, 16)
        zin = {"mean": d, "cell": 2 * d}.get(mode, G * G * d)           # mean: frame mean (JEPA's z); cell: [agent-cell hidden, frame mean]; frame: all 64 cell hidden states
        hid = 512 if mode == "frame" else 256
        self.net = torch.nn.Sequential(torch.nn.Linear(zin + 16, hid), torch.nn.GELU(), torch.nn.Linear(hid, N_OUT))
    def forward(self, z, a):
        return self.net(torch.cat([z.float(), self.act_emb(a)], -1))

_rng = torch.get_rng_state(); DYN = DynHead(128, args.dyn_head or "cell").to(DEV) if (args.dyn_head or args.score == "dyn") else None; torch.set_rng_state(_rng)
CELL_POS = [torch.arange(f * 65, f * 65 + 64, device=DEV) for f in range(args.T)]   # positions of the 64 cells of frame f (action token at f*65+64)   # the head must not shift the backbone's init

def optimizer(m, lr=3e-4):
    dec, nodec = [], []
    for n, p in m.named_parameters():
        (nodec if p.ndim < 2 or "ada_ln" in n else dec).append(p)
    return torch.optim.AdamW([{"params": dec, "weight_decay": 0.01}, {"params": nodec, "weight_decay": 0.0}], lr=lr)

def train_mdlm(m, steps):
    opt = optimizer(m, args.bb_lr); g = torch.Generator(device=DEV).manual_seed(1); hist = []; base_lr = args.bb_lr   # --bb-lr 0 = frozen backbone (post-hoc head)
    hopt = torch.optim.AdamW(DYN.parameters(), lr=3e-4) if DYN is not None else None; head_acc = []
    fr = (FIDX_T[None, :] - 4)
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (args.bs,), device=DEV, generator=g); x = X[idx]
        if args.mask_mode == "planner":                       # context intact, mask the last k future frames, k ~ U{1..4}
            kf = torch.randint(1, 5, (args.bs, 1), device=DEV, generator=g)
            mp = ((fr >= 0) & (fr < kf)) & FRAME_MASK_T[None, :]
        elif args.mask_mode == "planner2":                    # what the planner's decode shows: a context of c ~ U{2..5} real frames, then v visible
            c = torch.randint(2, 6, (args.bs, 1), device=DEV, generator=g)   # (committed) future frames, then the last frames masked cell-wise (u ~ U(0,1)).
            v = (torch.rand(args.bs, 1, device=DEV, generator=g) * (T - 1 - c)).long()   # c varies (planner ctx 3, diag ctx 4); v covers level 1 (v=0) and level 2 (v=3)
            u = torch.rand(args.bs, 1, device=DEV, generator=g)
            mp = (FIDX_T[None, :] >= c + v) & (torch.rand(x.shape, device=DEV, generator=g) < u) & FRAME_MASK_T[None, :]   # FIDX_T is not offset by 4 (fr is)
            if DYN is not None and args.dyn_fullmask: mp = mp | ((FIDX_T[None, :] == c + v) & FRAME_MASK_T[None, :])   # head trained in exactly the roll regime (frame j+1 fully masked; the token decode is not used with --dyn-roll)
        else:
            t = torch.rand(args.bs, 1, device=DEV, generator=g)
            mp = (torch.rand(x.shape, device=DEV, generator=g) < t) & FRAME_MASK_T
        t_in = mp.sum(1).float() / (T * G * G)
        if step == 1 and os.environ.get("GWH_MEMDEBUG"): print("  mem before fwd: free/total MB", [q // 2**20 for q in torch.cuda.mem_get_info()], "reserved", torch.cuda.memory_reserved() // 2**20, flush=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.where(mp, MASK, x), t_in, return_pre_proj=True)
        logits = F.linear(h[mp].float(), m.token_emb.weight.float())
        if args.dyn_w != 1.0 or args.dist_w != 1.0:
            w = torch.where(x[mp] == AGENT, args.dyn_w, 1.0)
            if ENV == "push" and args.dist_w != 1.0:            # the Push block is a deterministic entity (unlike the FourRoom distractor): weight its cell too
                w = torch.where(x[mp] == DIST, args.dist_w, w)
            loss = (F.cross_entropy(logits, x[mp], reduction="none") * w).sum() / w.sum()
        else:
            loss = F.cross_entropy(logits, x[mp])
        loss_mdlm = loss
        if DYN is not None and args.mask_mode == "planner2":
            j = c + v - 1                                           # last visible frame; its pooled hidden state + action j -> agent cell of frame j+1
            selj = (FIDX_T[None, :] == j)
            tgt_pos = ((x == AGENT) & (FIDX_T[None, :] == c + v)).float().argmax(-1)   # position of the agent cell in frame j+1
            rows = mp.gather(1, tgt_pos[:, None])[:, 0]             # train the head only where that cell is MASKED: no "copy the visible next frame" shortcut
            if rows.any():
                hf = h.float(); zmean = (hf * selj[..., None]).sum(1) / (G * G)   # [bs, d] frame mean = JEPA's z
                if DYN.mode == "mean": z = zmean
                elif DYN.mode == "cell": z = torch.cat([hf[torch.arange(args.bs, device=DEV), ((x == AGENT) & selj).float().argmax(-1)], zmean], -1)
                else: z = hf[selj].reshape(args.bs, G * G * 128)                     # frame mode: the 64 cell hidden states of frame j
                z = z[rows]
                if not args.dyn_joint: z = z.detach()   # default: read-only head (--dyn-joint: backprop into the backbone)   # read-only head: joint backprop into the backbone wrecked the decode (held-out 0.45 at t+1)
                a_tok = torch.gather(x, 1, j * 65 + 64)[:, 0][rows]
                cell = (tgt_pos - (c + v)[:, 0] * 65).clamp(0, G * G - 1)[rows]
                hlog = DYN(z, a_tok).view(-1, 2, G * G) if ENV == "push" else DYN(z, a_tok)
                hloss = F.cross_entropy(hlog if ENV != "push" else hlog[:, 0], cell)
                if ENV == "push":
                    bpos = ((x == DIST) & (FIDX_T[None, :] == c + v)).float().argmax(-1); bcell = (bpos - (c + v)[:, 0] * 65).clamp(0, G * G - 1)
                    hloss = hloss + F.cross_entropy(hlog[rows, 1], bcell[rows])
                if not os.environ.get("GWH_HEAD_SEPARATE"): loss = loss + hloss
                else: _ = (hopt.zero_grad(), hloss.backward(), hopt.step())   # GWH_HEAD_SEPARATE: the head trains in its own backward, never touching `loss`
                head_acc.append(float((hlog.argmax(-1) == cell).float().mean().item()) if ENV != "push" else 0.5 * (float((hlog[:, 0].argmax(-1) == cell).float().mean().item()) + float((hlog[:, 1].argmax(-1) == bcell[rows]).float().mean().item())))
        opt.zero_grad(); (hopt.zero_grad() if hopt is not None else None); loss.backward(); opt.step(); (hopt.step() if hopt is not None else None)
        if args.anneal > 0 and step > steps * (1 - args.anneal):
            frac = (steps - step) / (steps * args.anneal)
            for pg in opt.param_groups: pg["lr"] = base_lr * frac
            if hopt is not None:
                for pg in hopt.param_groups: pg["lr"] = base_lr * frac
        if step % 500 == 0:
            hist.append(round(loss_mdlm.item(), 4)); print(f"  mdlm step {step} loss {loss_mdlm.item():.4f}" + (f"  head-acc {np.mean(head_acc[-500:]):.4f}" if head_acc else ""), flush=True)
            if head_acc: hist.append(f"head_acc={np.mean(head_acc[-500:]):.4f}")
    m.eval(); g = torch.Generator(device=DEV).manual_seed(7)
    with torch.no_grad():
        idx = torch.randint(0, X.shape[0], (512,), device=DEV, generator=g); x = X[idx]
        for k in (1, 3):
            mp = ((FIDX_T[None, :] >= 4) & (FIDX_T[None, :] <= 4 + k - 1)) & FRAME_MASK_T[None, :]
            mp = mp.expand_as(x)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m(torch.where(mp, MASK, x), torch.full((x.shape[0],), float(k) / T, device=DEV), return_pre_proj=True)
            logits = F.linear(h[:, (4 + k - 1) * 65:(4 + k - 1) * 65 + 64].float(), m.token_emb.weight.float())
            pred = logits.argmax(-1)
            true_cell = (x[:, (4 + k - 1) * 65:(4 + k - 1) * 65 + 64] == AGENT).float().argmax(-1)
            agent_pred = (pred == AGENT).float().argmax(-1); hit = (agent_pred == true_cell).float().mean().item()
            print(f"  diag: {k}-step-ahead agent cell argmax hit={hit:.3f}", flush=True)
            hist.append(f"diag{k}step_hit={hit:.3f}")
    # held-out proxy (what the planner actually consumes): sequential decode of the 4 future frames, agent-cell hit per depth
    rng_h = np.random.default_rng(999)
    Xh = torch.tensor(np.array([seq_from(*episode(rng_h, T)[:2]) for _ in range(512)], dtype=np.int64), device=DEV)
    for c_ctx in (4, 3):                                      # ctx 4 = diag protocol; ctx 3 = exactly what the planner feeds (level 1 and 2)
        dec = decode_ar(m, Xh.clone(), Layout(c_ctx, T - c_ctx)); dec = dec[0] if isinstance(dec, tuple) else dec; hits = []
        for k in range(T - c_ctx):
            s_ = (c_ctx + k) * 65; pred = dec[:, s_:s_ + 64]; tc = (Xh[:, s_:s_ + 64] == AGENT).float().argmax(-1)
            hits.append(((pred == AGENT).float().argmax(-1) == tc).float().mean().item())
        print(f"  held-out pipeline agent-cell hit (ctx {c_ctx}) t+1..t+{T - c_ctx}: " + " ".join(f"{x:.3f}" for x in hits) + f"  (mean {np.mean(hits):.3f})", flush=True)
        hist.append(f"heldout_pipeline_hit_ctx{c_ctx}=" + "/".join(f"{x:.3f}" for x in hits))
    m.train()
    return hist

# ---------------------------------------------------------------- planning layouts
class Layout:
    def __init__(self, ctx_f, H):
        self.ctx_f, self.H = ctx_f, H
        self.ctx_len = ctx_f * 65 - 1; self.L = self.ctx_len + H * 65
        fi = np.full(self.L, -1)
        for i in range(ctx_f): fi[i * 65:i * 65 + 64] = i
        for h in range(H): fi[self.ctx_len + h * 65 + 1: self.ctx_len + h * 65 + 65] = ctx_f + h
        self.fidx = torch.tensor(fi, device=DEV)
    def frame_slice(self, h):                       # cells of future frame h (0-based)
        s = self.ctx_len + h * 65 + 1; return slice(s, s + 64)

CANDS = torch.tensor([[a, b, c] for a in ACTS for b in ACTS for c in ACTS], device=DEV)   # [125, 3]
BAN = (PAD, MASK, BOS, EOS, UNK) + tuple(ACT)
WALL_T = torch.tensor(WALLS.reshape(-1), device=DEV); DOOR_T = (DOOR[0] * G + DOOR[1]) if DOOR is not None else -1
_ROFFS = torch.tensor([0, -G, G, -1, 1], device=DEV)                     # stay, up, down, left, right (cell indices)

def reach_masks(pos, open_door=None):
    """--agent-mask: [n, 64] bool of the agent cells physically reachable in ONE step from the agent cells pos [n]: the cell
    itself + its free neighbours (a move against a wall leaves the agent in place). open_door [n] bool (door env): the door
    cell is passable for those rows. The support of the dynamics, nothing more: WHERE the agent goes is still the model's."""
    cand = pos[:, None] + _ROFFS[None, :]
    ok = torch.ones_like(cand, dtype=torch.bool)
    ok[:, 1] = pos // G > 0; ok[:, 2] = pos // G < G - 1; ok[:, 3] = pos % G > 0; ok[:, 4] = pos % G < G - 1   # no wrap at the borders
    same = pos[:, None].expand_as(cand); cand = torch.where(ok, cand, same)
    wall = WALL_T[cand].clone()
    if ENV == "door" and open_door is not None:
        wall = wall & ~(open_door[:, None] & (cand == DOOR_T))
    cand = torch.where(wall, same, cand)
    m = torch.zeros((pos.shape[0], G * G), dtype=torch.bool, device=DEV); m.scatter_(1, cand, True)
    return m

def build_batch(ctx, cands, lay, prefix=None):
    """prefix: [n_prefix, ctx_len + 3*65] already-decoded level-1 sequences (level 2), else None."""
    n = cands.shape[0]
    seq = torch.full((n, lay.L), MASK, dtype=torch.long, device=DEV)
    if prefix is None:
        seq[:, :lay.ctx_len] = torch.tensor(ctx, device=DEV); h0 = 0
    else:
        seq[:, :prefix.shape[1]] = prefix; h0 = lay.H - 3
    for h in range(h0, lay.H):
        seq[:, lay.ctx_len + h * 65] = cands[:, h - h0]
    return seq

def decode_ar(m, seq, lay, h0=0, h_end=None):
    """Inference only: no graph is kept (the returned distributions used to retain every forward's activations).
    h_end: decode only frames h0..h_end-1 (--adaptive: nothing is imagined beyond the goal)."""
    with torch.no_grad():
        return _decode_ar(m, seq, lay, h0, h_end)

def roll_dyn(m, seq, lay, h0=0, h_end=None):
    """Rollable dynamics head (Laws C/D): frames <= f visible (real, or constructed from the head's own predictions: the static
    walls/goal of frame 0 + the agent at the predicted cell), later frames masked -> ONE forward -> z = mean hidden over the 64 cells
    of frame f + action token f -> distribution of the agent over the 64 cells of frame f+1. No token decode: the imagined frames
    are exact by construction (only the agent moves in FourRoom), so the only error is the head's own (Law D hypothesis).
    Same contract as decode_ar with EXP: (sequence with frames h0..H-1 filled, distribution of the last frame, [n, H-h0, 64])."""
    with torch.no_grad():
        seq = seq.clone(); n, L = seq.shape; p_dyn = []; h_end = h_end or lay.H
        f0 = seq[:, CELL_POS[0]]
        static = torch.where((f0 == AGENT) | ((f0 == DIST) if ENV == "push" else torch.zeros_like(f0, dtype=torch.bool)), torch.full_like(f0, EMPTY), f0)   # walls/goal never move; in push the BLOCK is dynamic too (it is re-inserted at the predicted cell: leaving its frame-0 cell in `static` produced frames with two blocks and the agent token overwritten -> imagined cost 90 on the optimal chunk)
        ar = torch.arange(n, device=DEV)
        for h in range(h0, h_end):
            f = lay.ctx_f + h - 1                                                # last visible frame (h=0: the last real frame)
            mp = (FIDX_T[None, :L] > f) & FRAME_MASK_T[None, :L]; t_in = mp.sum(1).float() / (T * G * G)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hh = m(torch.where(mp, MASK, seq), t_in, return_pre_proj=True)
            zf = hh[:, CELL_POS[f]].float(); zm = zf.mean(1)
            selj = FIDX_T[None, :L] == f; apos = ((seq == AGENT) & selj).float().argmax(-1)
            zin = zm if DYN.mode == "mean" else (torch.cat([zf[ar, apos], zm], -1) if DYN.mode == "cell" else zf.reshape(n, -1))
            pr = DYN(zin, seq[:, f * 65 + 64]).float()
            if ENV == "push": pr2 = pr.view(n, 2, G * G).softmax(-1); pr = pr2.reshape(n, -1); pa, pb = pr2[:, 0], pr2[:, 1]
            else: pr = pr.softmax(-1); pa = pr
            p_dyn.append(pr)
            if ENV == "door":                                       # deterministic slow state change, exact by construction: reaching the KEY cell removes it and opens the door
                hask = (static == KEY).any(-1); kc = (static == KEY).float().argmax(-1); hit = hask & (pa.argmax(-1) == kc)
                if hit.any(): static[hit, kc[hit]] = EMPTY; static[hit, DOOR[0] * G + DOOR[1]] = EMPTY
            cells = static.clone(); cells[ar, pa.argmax(-1)] = AGENT
            if ENV == "push": cells[ar, pb.argmax(-1)] = DIST
            seq[:, CELL_POS[f + 1]] = cells   # construct frame f+1: static cells + the predicted agent (+ block); also the last one: level 2 reads it as a constructed frame (the head's training regime)
        return seq, p_dyn[-1], torch.stack(p_dyn, 1)

def _decode_ar(m, seq, lay, h0=0, h_end=None):
    """Decode future frames h0..h_end-1 one by one (each with the committed earlier frames as context; h_end defaults to
    lay.H) and return the full decoded sequence [n, L] with the frames h0..h_end-1 filled (greedy argmax after rounds of
    confidence unmasking); frames beyond h_end stay MASK.
    Rows are processed in chunks of --chunk: on this WSL box a [375, 584] batch made the host-side VRAM allocator thrash
    (dxg -12, 126 s vs 0.5 s for [125, 389]); same work in chunks of 125 runs at full speed."""
    EXP = args.score in ("exp", "dyn"); h_end = h_end or lay.H
    if seq.shape[0] > args.chunk:
        parts = [_decode_ar(m, seq[i:i + args.chunk], lay, h0, h_end) for i in range(0, seq.shape[0], args.chunk)]
        return (torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts]), torch.cat([q[2] for q in parts])) if EXP else torch.cat(parts)
    seq = seq.clone(); p_last = None; p_dyn = []; reach = {}
    if args.agent_mask:
        selp = (lay.fidx == lay.ctx_f - 1)[None, :]; last_pos = (((seq == AGENT) & selp).float().argmax(-1) - (lay.ctx_f - 1) * 65).clamp(0, G * G - 1)   # agent CELL index of the last real frame (sequence position - frame start)
    for h in range(h0, h_end):
        sl = lay.frame_slice(h)
        if args.agent_mask:                                     # reachable set of frame h from the agent of frame h-1 (real, or decoded in the previous iteration)
            fprev = lay.ctx_f + h - 1; selp = (lay.fidx == fprev)[None, :]; hasp = ((seq == AGENT) & selp).any(-1)
            last_pos = torch.where(hasp, (((seq == AGENT) & selp).float().argmax(-1) - fprev * 65).clamp(0, G * G - 1), last_pos)   # cell index = position - fprev*65 (context and future frames alike)
            reach[h] = reach_masks(last_pos, (hasp & ~((seq == KEY) & selp).any(-1)) if ENV == "door" else None)
        mp = (lay.fidx == lay.ctx_f + h)[None, :].expand_as(seq).clone()
        later = ((lay.fidx >= lay.ctx_f + h + 1) & (lay.fidx >= lay.ctx_f))[None, :].expand_as(seq)
        t_in = torch.full((seq.shape[0],), float((lay.H - h) * 64) / (T * 64), device=DEV)
        for r in range(args.rounds_ar):
            if args.time_one: torch.cuda.synchronize(); t_ = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hh = m(torch.where(mp | later, MASK, seq), t_in, return_pre_proj=True)
            if r == 0: hh0 = hh   # all future frames still masked: the regime the head is trained in
            if args.time_one: torch.cuda.synchronize(); print(f"    fwd h={h} r={r} n={seq.shape[0]} L={seq.shape[1]}: {time.time()-t_:.2f}s", flush=True)
            logits = F.linear(hh.float(), m.token_emb.weight.float())
            probs = logits.softmax(-1)
            for tok in BAN: probs[..., tok] = 0.0
            if args.agent_mask: probs[:, sl, AGENT] = torch.where(reach[h], probs[:, sl, AGENT], torch.zeros_like(probs[:, sl, AGENT]))   # no agent outside the reachable set
            conf, arg = probs.max(-1); conf = conf.masked_fill(~mp, -1.0)
            seq = torch.where(mp, arg, seq)
            k = max(int(mp.sum(1).float().mean().item() / (args.rounds_ar - r)), 1)
            mp.scatter_(1, conf.topk(k, dim=1).indices, False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hh = m(torch.where(mp | later, MASK, seq), t_in, return_pre_proj=True)
        logits = F.linear(hh.float(), m.token_emb.weight.float())
        for tok in BAN: logits[..., tok] = float("-inf")
        if args.agent_mask: logits[:, sl, AGENT] = torch.where(reach[h], logits[:, sl, AGENT], torch.full_like(logits[:, sl, AGENT], float("-inf")))
        seq = torch.where(mp, logits.argmax(-1), seq)
        if args.score == "dyn":                                # dynamics head: pooled hidden state of frame h-1 + action token -> agent cell of frame h
            sl = slice((lay.ctx_f + h - 1) * 65, (lay.ctx_f + h - 1) * 65 + 64); a_tok = seq[:, lay.ctx_len + h * 65]
            selj = (FIDX_T[None, :seq.shape[1]] == lay.ctx_f + h - 1); hf = hh0.float()
            zm = hf[:, sl].mean(1)
            zin = zm if DYN.mode == "mean" else (torch.cat([hf[torch.arange(seq.shape[0], device=DEV), ((seq == AGENT) & selj).float().argmax(-1)], zm], -1) if DYN.mode == "cell"
                   else hf[:, sl].reshape(seq.shape[0], -1))
            pr = DYN(zin, a_tok).float()
            pr = (pr.view(-1, 2, G * G).softmax(-1).reshape(seq.shape[0], -1) if ENV == "push" else pr.softmax(-1)); p_dyn.append(pr)
        if EXP and h == h_end - 1:                             # distribution of the agent over the 64 cells of every decoded frame
            p_frames = []
            for kk in range(h0, h_end):
                if args.score == "dyn": p_frames.append(p_dyn[kk - h0])
                else:
                    pr = logits[:, lay.frame_slice(kk)].float().softmax(-1)[..., AGENT]
                    if args.agent_mask: pr = torch.where(reach[kk], pr, torch.zeros_like(pr))   # the planner's expectation never runs through a teleport
                    pr = pr / pr.sum(-1, keepdim=True).clamp_min(1e-9)
                    if ENV == "push":
                        pb = logits[:, lay.frame_slice(kk)].float().softmax(-1)[..., DIST]; pr = torch.cat([pr, pb / pb.sum(-1, keepdim=True).clamp_min(1e-9)], -1)
                    p_frames.append(pr)
            p_frames = torch.stack(p_frames, 1); p_last = p_frames[:, -1]
    return (seq, p_last, p_frames) if EXP else seq

KEY_PENALTY = 3.0   # door env: a frame that still shows the KEY is 3 steps from "being able to cross" (go and take it first)

def goal_cell(dist_goal):
    return min(dist_goal, key=dist_goal.get)                          # the only cell at distance 0

def _push_cost(block_cells, agent_cells, dist_goal):
    """push: EXACT optimal cost push_dist(goal)[(agent, block)] (joint-space BFS); 99 if the block cannot reach the goal from there."""
    PD = push_dist(goal_cell(dist_goal)); out = []
    for b, a_ in zip(block_cells, agent_cells):
        bp, ap = (int(b // G), int(b % G)), (int(a_ // G), int(a_ % G))
        out.append(PD.get((ap, bp), 99))
    return out

def _door_cost(agent_cells, has_key, dist_goal, key_cells):
    """door: with the key: BFS to the goal through the open door; without it: BFS to the key (door closed) + BFS key -> goal (door open): the true distance."""
    out = []
    for a_, hk, k in zip(agent_cells, has_key, key_cells):
        ap = (int(a_ // G), int(a_ % G))
        kc_ = (int(k // G), int(k % G))
    out.append(dist_goal.get(ap, 99) if (not hk or kc_ not in BFS_ALL) else BFS_ALL[kc_].get(ap, 99) + dist_goal.get(kc_, 99))   # a decoded frame may put the KEY token on a non-free cell (seen: the door cell) -> no key there
    return out

def frame_cost_exp(p_agent, dist_goal, tokens=None):
    """Expected BFS-to-goal over the model's distribution of the agent cell (p_agent: [n, 64], rows sum to 1).
    push: p is [n, 128] = [agent | block]; cost = E_block[BFS(block->target)] + 0.5 * E_agent[BFS(agent->argmax block)].
    door: + KEY_PENALTY if the frame still shows the KEY (tokens = the frame's 64 tokens)."""
    p = p_agent.float()
    if ENV == "push":
        pa, pb = p[:, :G * G], p[:, G * G:]; PD = push_dist(goal_cell(dist_goal))
        DP = torch.tensor([[PD.get(((ag // G, ag % G), (c // G, c % G)), 99) for c in range(G * G)] for ag in pa.argmax(-1).tolist()], device=DEV)
        return (pb * DP).sum(-1)
    if ENV == "door":
        ag = p.argmax(-1).tolist(); hk = (tokens == KEY).any(-1).tolist() if tokens is not None else [False] * p.shape[0]
        kc = (tokens == KEY).float().argmax(-1).tolist() if tokens is not None else [0] * p.shape[0]
        cost = torch.tensor(_door_cost(ag, hk, dist_goal, kc), device=DEV, dtype=torch.float32)
        D = torch.tensor([dist_goal.get((c // G, c % G), 99) for c in range(G * G)], device=DEV, dtype=torch.float32)
        return torch.where(torch.tensor(hk, device=DEV), cost, (p * D[None, :]).sum(-1))     # key already taken: expected BFS over the agent distribution
    D = torch.tensor([dist_goal.get((c // G, c % G), 99) for c in range(G * G)], device=DEV, dtype=torch.float32)
    return (p * D[None, :]).sum(-1)

def frame_cost(frame_tokens, dist_goal):
    cells = (frame_tokens == AGENT).float().argmax(-1)
    has = (frame_tokens == AGENT).any(-1)
    if ENV == "push":
        blk = (frame_tokens == DIST).float().argmax(-1); has = has & (frame_tokens == DIST).any(-1)
        cost = torch.tensor(_push_cost(blk.tolist(), cells.tolist(), dist_goal), device=DEV, dtype=torch.float32)
        return torch.where(has, cost, torch.full_like(cost, 99.0))
    if ENV == "door":
        hk = (frame_tokens == KEY).any(-1).tolist(); kc = (frame_tokens == KEY).float().argmax(-1).tolist()
        cost = torch.tensor(_door_cost(cells.tolist(), hk, dist_goal, kc), device=DEV, dtype=torch.float32)
        return torch.where(has, cost, torch.full_like(cost, 99.0))
    cost = torch.tensor([dist_goal.get((int(c // G), int(c % G)), 99) for c in cells.tolist()], device=DEV, dtype=torch.float32)
    return torch.where(has, cost, torch.full_like(cost, 99.0))

def d0_of(start, goal, aux):
    """Initial difficulty of a config (bucket key): BFS to the goal; push: BFS(block->target) + 0.5 BFS(agent->block)."""
    if ENV == "push": return push_dist(goal).get((start, aux["block"]), 99)
    if ENV == "door": return bfs(goal, open_door=True)[start] if aux.get("key") is None else BFS_ALL[aux["key"]][start] + bfs(goal, open_door=True)[aux["key"]]
    return bfs(goal, open_door=True)[start]

# ---------------------------------------------------------------- closed-loop evaluation
def time_one(m):
    lay1 = Layout(3, args.H); lay2 = Layout(3, 2 * args.H)
    ctx = seq_from([render((0, 0), (7, 7), (1, 1))] * 3, [14, 14]); dist_goal = bfs((7, 7))
    def tm(label, fn):
        torch.cuda.synchronize(); t0 = time.time(); out = fn(); torch.cuda.synchronize(); print(f"  {label}: {time.time()-t0:.2f}s", flush=True); return out
    seq1 = tm("build1", lambda: build_batch(ctx, CANDS, lay1))
    dec1 = tm("decode1 (125 x 3 frames x 5 fwd)", lambda: decode_ar(m, seq1, lay1)); dec1 = dec1[0] if isinstance(dec1, tuple) else dec1
    cost1 = tm("cost1", lambda: frame_cost(dec1[:, lay1.frame_slice(args.H - 1)], dist_goal))
    top = cost1.topk(args.k_top, largest=False)
    pref = dec1[top.indices].repeat_interleave(CANDS.shape[0], 0)
    seq2 = tm("build2", lambda: build_batch(None, CANDS.repeat(args.k_top, 1), lay2, prefix=pref))
    dec2 = tm("decode2 (375 x 3 frames x 5 fwd)", lambda: decode_ar(m, seq2, lay2, h0=args.H)); dec2 = dec2[0] if isinstance(dec2, tuple) else dec2
    tm("cost2", lambda: frame_cost(dec2[:, lay2.frame_slice(2 * args.H - 1)], dist_goal) + args.subgoal_w * cost1[top.indices].repeat_interleave(CANDS.shape[0], 0))

ROLL = args.score == "dyn" and args.dyn_roll
DEC = (lambda m_, s_, l_, h0=0, h_end=None: roll_dyn(m_, s_, l_, h0, h_end)) if ROLL else decode_ar
FWD_PER_FRAME = 1 if ROLL else (args.rounds_ar + 1)

def run_policy(variant, m, cfgs):
    ctx_f = 5 if variant == "flat_c5" else args.ctx_f
    H2 = args.H2 or args.H
    lay1 = Layout(ctx_f, args.H); lay2 = Layout(ctx_f + (args.commit == "final"), args.H + H2 - (args.H if args.commit == "final" else 0))
    n_fwd = 0; succ = 0; steps_used = []; per_bucket = {}; subgoal_gain = []; n_abort = 0
    for cfg in cfgs:
        start, goal = cfg[0], cfg[1]
        tc = time.time()
        rng_e = np.random.default_rng(hash((start, goal)) % (2 ** 32))
        aux = dict(cfg[2]) if len(cfg) > 2 else init_aux(rng_e, start, goal)
        frames, acts, pos = [render(start, goal, aux=aux)], [], start
        dist_goal = bfs(goal, open_door=True); d0 = int(round(d0_of(start, goal, aux))); reached = False
        for s in range(args.budget):
            pad = max(0, ctx_f - len(frames))
            ctx_frames = ([frames[0]] * pad + frames)[-ctx_f:]
            ctx_acts = acts[-(ctx_f - 1):] if len(acts) >= ctx_f - 1 else ([14] * (ctx_f - 1 - len(acts)) + acts)
            ctx = seq_from(ctx_frames, ctx_acts)
            seq1 = build_batch(ctx, CANDS, lay1)
            H1 = int(max(1, min(args.H, round(d0_of(pos, goal, aux))))) if args.adaptive else args.H   # --adaptive: imagine nothing beyond the goal
            dec1 = DEC(m, seq1, lay1, 0, H1); n_fwd += CANDS.shape[0] * H1 * FWD_PER_FRAME
            if args.score in ("exp", "dyn"): dec1, p1, pf1 = dec1
            fsl1 = lambda k: dec1[:, lay1.frame_slice(k)]
            base1 = frame_cost_exp(p1, dist_goal, fsl1(H1 - 1)) if args.score in ("exp", "dyn") else frame_cost(fsl1(H1 - 1), dist_goal)
            cost1 = base1
            if args.path_w > 0:   # summed cost along the chunk: prefers trajectories that get close early and stay (breaks the detour ties)
                cost1 = cost1 + args.path_w * (sum(frame_cost_exp(pf1[:, k], dist_goal, fsl1(k)) for k in range(pf1.shape[1])) if args.score in ("exp", "dyn") else sum(frame_cost(fsl1(k), dist_goal) for k in range(H1)))
            if variant == "hier" and args.adaptive and float(base1.min()) <= args.reach_eps:   # a level-1 chunk already ends at the goal: extending it cannot beat cost 0
                i1 = int(cost1.argmin().item()); a = int(CANDS[i1, 0].item())
                if ENV != "push": subgoal_gain.append(float(dist_goal[pos] - cost1[i1]))
                plan_actions = CANDS[i1].tolist()[:H1]; imag_cells = [divmod(int((fsl1(k)[i1, :G * G] == AGENT).float().argmax().item()), G) for k in range(H1)]   # only the imagined actions can be committed
            elif variant == "hier":
                top = cost1.topk(args.k_top, largest=False)
                # level 2: commit the decoded level-1 frames of the kept chunks, extend each with 125 new chunks
                if args.commit == "final":   # keep ctx + [action, subgoal frame t+H]; the intermediate imagined frames are dropped
                    sl = slice(lay1.ctx_len + (args.H - 1) * 65, lay1.ctx_len + args.H * 65)
                    pref = torch.cat([dec1[:, :lay1.ctx_len], dec1[:, sl]], 1)[top.indices].repeat_interleave(CANDS.shape[0], 0)
                else:
                    pref = dec1[top.indices].repeat_interleave(CANDS.shape[0], 0)                 # [k*125, L1]
                seq2 = build_batch(None, CANDS.repeat(args.k_top, 1), lay2, prefix=pref)
                dec2 = DEC(m, seq2, lay2, h0=lay2.H - H2); n_fwd += seq2.shape[0] * H2 * FWD_PER_FRAME
                if args.score in ("exp", "dyn"): dec2, p2, pf2 = dec2
                fsl2 = lambda k: dec2[:, lay2.frame_slice(k)]
                base2 = frame_cost_exp(p2, dist_goal, fsl2(lay2.H - 1)) if args.score in ("exp", "dyn") else frame_cost(fsl2(lay2.H - 1), dist_goal)
                if args.path_w > 0:
                    base2 = base2 + args.path_w * (sum(frame_cost_exp(pf2[:, k], dist_goal, fsl2(k)) for k in range(pf2.shape[1])) if args.score in ("exp", "dyn") else sum(frame_cost(fsl2(k), dist_goal) for k in range(lay2.H - H2, lay2.H)))
                cost2 = base2 + args.subgoal_w * cost1[top.indices].repeat_interleave(CANDS.shape[0], 0)
                best = int(cost2.argmin().item()); i1 = int(top.indices[best // CANDS.shape[0]]); i2 = best % CANDS.shape[0]
                a = int(CANDS[i1, 0].item())                       # execute the FIRST action of the level-1 chunk (t+1), not of the t+4 chunk
                if ENV != "push": subgoal_gain.append(float(dist_goal[pos] - cost1[i1]))  # BFS(current) - BFS(imagined t+H): gain the planner EXPECTS in H steps (> H = over-optimistic imagination)
                plan_actions = CANDS[i1].tolist() + CANDS[i2].tolist()
                imag_cells = [divmod(int((fsl1(k)[i1, :G * G] == AGENT).float().argmax().item()), G) for k in range(H1)] + [divmod(int((fsl2(k)[best, :G * G] == AGENT).float().argmax().item()), G) for k in range(lay2.H - H2, lay2.H)]
            else:
                i1 = int(cost1.argmin().item()); a = int(CANDS[i1, 0].item())
                plan_actions = CANDS[i1].tolist()[:H1]; imag_cells = [divmod(int((fsl1(k)[i1, :G * G] == AGENT).float().argmax().item()), G) for k in range(H1)]
            if os.environ.get("GWH_TRACE"):                          # per-step trace of the chosen chunk: imagined vs true agent/block cells and costs
                tr = []
                for k in range(pf1.shape[1]):
                    pk = pf1[i1, k].float(); ag_ = int(pk[:G * G].argmax().item()); bl_ = int(pk[G * G:].argmax().item()) if ENV == "push" else -1
                    p_, a_ = pos, dict(aux)
                    for aa in CANDS[i1, :k + 1].tolist(): p_, a_ = step_env(p_, a_, aa)
                    tr.append((divmod(ag_, G), p_) if ENV != "push" else (divmod(ag_, G), p_, divmod(bl_, G), a_.get("block")))
                p_, a_ = pos, dict(aux)
                for aa in CANDS[i1].tolist(): p_, a_ = step_env(p_, a_, aa)
                print(f"      step {s}: goal {goal} pos {pos} blk {aux.get('block')} key {aux.get('key')} open {aux.get('open')} true_cost {d0_of(pos, goal, aux)} imag_cost {float(cost1[i1]):.2f} exact_chunk_end_cost {d0_of(p_, goal, a_)} top3 {[round(float(c), 1) for c in cost1[top.indices].tolist()]} chunk {CANDS[i1].tolist()} imag/true per k {tr}", flush=True)
            k_c = max(1, min(args.commit_steps, len(plan_actions), len(imag_cells), args.budget - len(acts)))   # --commit-steps: execute the plan open loop, checking every step
            for j in range(k_c):
                a = int(plan_actions[j]); acts.append(a); pos, aux = step_env(pos, aux, a)
                if ENV == "fourroom":
                    if rng_e.random() < args.distractor_tp: aux["distr"] = FREE[rng_e.integers(len(FREE))]
                    elif rng_e.random() < 0.7: aux["distr"] = move(aux["distr"], ACTS[rng_e.integers(4)])
                frames.append(render(pos, goal, aux=aux))
                if ENV != "push" and tuple(pos) != tuple(imag_cells[j]):   # the real agent is not where the plan imagined it: stop here and replan from the real position
                    n_abort += 1; break
                if reached_goal(pos, aux, goal):
                    reached = True; break
            if reached or len(acts) >= args.budget: break
        succ += reached; steps_used.append(len(acts))
        if args.verbose:
            print(f"    [{variant}] cfg {len(steps_used)}: d0={d0} reached={reached} steps={len(acts)} t={time.time()-tc:.1f}s", flush=True)
        b = "short(<=4)" if d0 <= 4 else ("mid(5-9)" if d0 <= 9 else "long(>=10)")
        per_bucket.setdefault(b, []).append(reached)
    res = {"ctx_f": ctx_f, "H": args.H, "H2": H2, "k_top": args.k_top, "subgoal_w": args.subgoal_w, "commit": args.commit, "rounds_ar": args.rounds_ar, "score": args.score, "path_w": args.path_w, "agent_mask": bool(args.agent_mask), "adaptive": bool(args.adaptive),
           "success": round(succ / len(cfgs), 3), "mean_steps": round(sum(steps_used) / len(steps_used), 1),
           "fwd_per_step": round(n_fwd / sum(steps_used), 1), "commit_steps": args.commit_steps, "plan_aborts": n_abort,
           "by_bucket": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_bucket.items())}}
    if subgoal_gain:
        res["mean_subgoal_gain_bfs"] = round(float(np.mean(subgoal_gain)), 3)
    return res

# ---------------------------------------------------------------- main
report = {"args": vars(args)}
if args.load:
    ck = torch.load(args.load, map_location=DEV, weights_only=False)
    mdlm = make_model(); mdlm.load_state_dict(ck["mdlm"] if args.no_t == ("no_t" in ck) else ck["mdlm"]); print("loaded", args.load)
    if DYN is not None and ck.get("head"): DYN.load_state_dict(ck["head"]); print("loaded dynamics head")
    if args.score == "dyn" and not ck.get("head"): raise SystemExit("--score dyn needs a checkpoint trained with --dyn-head")
if args.steps > 0 or not args.load:                           # --load + --steps > 0 (+ --bb-lr 0): train the dynamics head post hoc on a frozen backbone
    if not args.load: mdlm = make_model()
    print(f"training mdlm ({'v7 no-t' if args.no_t else 'v4 with t'}{' on a loaded backbone' if args.load else ''})...", flush=True); t0 = time.time()
    report["params"] = sum(p.numel() for p in mdlm.parameters())
    report["mdlm_loss"] = train_mdlm(mdlm, args.steps); report["mdlm_train_s"] = round(time.time() - t0)
if args.save:
    torch.save({"mdlm": mdlm.state_dict(), "no_t": args.no_t, "head": (DYN.state_dict() if DYN is not None else None)}, args.save)
if args.time_one:
    time_one(mdlm); sys.exit(0)
rng_c = np.random.default_rng(123)
cfgs = []
while len(cfgs) < args.configs:
    if ENV == "door":
        s_, g_ = LEFT[rng_c.integers(len(LEFT))], RIGHT[rng_c.integers(len(RIGHT))]
    else:
        s_, g_ = FREE[rng_c.integers(len(FREE))], FREE[rng_c.integers(len(FREE))]
    if s_ != g_:
        aux0 = init_aux(rng_c, s_, g_)
        if ENV == "push" and push_dist((int(g_[0]), int(g_[1]))).get(((int(s_[0]), int(s_[1])), aux0["block"]), 99) >= 99: continue   # only solvable pushes (a block on the border cannot reach every cell): the task ceiling stays 100 %
        if ENV != "push" or aux0["block"] not in (s_, g_): cfgs.append(((int(s_[0]), int(s_[1])), (int(g_[0]), int(g_[1])), aux0))
report["bfs_oracle_mean_steps"] = round(float(np.mean([d0_of(s_, g_, a_["block"] and a_ or a_) for (s_, g_, *rest) in cfgs for a_ in [rest[0] if rest else {"block": None, "key": None}]])), 1)
for variant in args.variants.split(","):
    t0 = time.time(); report[variant] = run_policy(variant, mdlm, cfgs); report[variant]["eval_s"] = round(time.time() - t0)
    print(args.tag, variant, report[variant], flush=True)
out = args.out or f"results/gridworld_hier_{args.tag}.json"
json.dump(report, open(out, "w"), indent=1)
print("saved", out)
