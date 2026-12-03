#!/usr/bin/env python3
"""Teleport diagnostic of the imagination, from the demo JSONs of scripts/gridworld_hier_video2.py (every imagined frame
of the chosen trajectory is in the JSON, so this is CPU-only).

A "teleport" is a consecutive pair of imagined frames (t+k-1 -> t+k, k = 1..6, the real position for k = 1) whose
agent cells are not adjacent (Manhattan distance > 1): the model imagined the agent jumping. Reports the rate per
arm and per imagined step, where the jumps land (BFS gain toward the goal), whether the imagined cells agree with the
action-derived cells, and the longest run of identical decisions (a planner loop).
Usage: python scripts/wm_teleport_diag.py  ->  results/wm_teleport_diag.json (+ prints a table)"""
import json, os
from collections import deque
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = 8; ACT = {10: (-1, 0), 11: (1, 0), 12: (0, -1), 13: (0, 1), 14: (0, 0)}; ANAME = {v: k for k, v in {10: "↑", 11: "↓", 12: "←", 13: "→", 14: "•"}.items()}
AGENT, GOAL = 7, 8
WALLS = np.zeros((G, G), bool); WALLS[4, :] = True; WALLS[:, 4] = True
for (r, c) in [(4, 2), (4, 6), (2, 4), (6, 4)]:
    WALLS[r, c] = False


def move(p, a):
    q = (p[0] + ACT[a][0], p[1] + ACT[a][1]); return q if not WALLS[q] else tuple(p)


def bfs(g):
    d = {g: 0}; q = deque([g])
    while q:
        p = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (p[0] + dr, p[1] + dc)
            if 0 <= n[0] < G and 0 <= n[1] < G and not WALLS[n] and n not in d:
                d[n] = d[p] + 1; q.append(n)
    return d


def cell_of(fr, v):
    c = int((np.array(fr) == v).argmax()); return (c // G, c % G)


def analyse(path):
    fr = json.load(open(path)); out = {"file": os.path.relpath(path, REPO), "decisions": 0, "transitions": 0, "teleports": 0,
                                      "moves": 0, "stays": 0, "teleports_by_step": [0] * 6, "consistent_with_actions": 0,
                                      "teleport_gain_hist": {}, "teleports_goalward": 0, "longest_identical_decision_run": 0, "episodes": {}}
    i = 0; last_key = None; run = 0
    while i < len(fr):
        f = fr[i]
        if f["kind"] != "plan":
            i += 1; continue
        ep = [k for k in ("CORTO", "MEDIO", "LARGO") if k in f["ep_label"]][0]
        E = out["episodes"].setdefault(ep, {"decisions": 0, "teleports": 0, "transitions": 0})
        D = bfs(cell_of(f["real"], GOAL)); pos = tuple(f["pos"])
        cells, j = [], i + 1                                                               # the imagined frames of THIS decision (adaptive: fewer than 6)
        while j < len(fr) and fr[j]["kind"] == "imag":
            cells.append(cell_of(fr[j]["right"]["frame"], AGENT)); j += 1
        c1 = [ANAME[x] for x in [t for t in f["text"] if t.startswith("chunk")][0].split(": ")[1].split()]
        ext = [t for t in f["text"] if t.startswith("extensión   t+")]                       # --adaptive: no extension when the goal is inside the chunk
        c2 = [ANAME[x] for x in ext[0].split(": ")[1].split()] if ext else []
        exp, p = [], pos
        for a in c1 + c2:
            p = move(p, a); exp.append(p)
        key = (ep, pos, tuple(c1), tuple(c2), cells[1] if len(cells) > 1 else None)
        run = run + 1 if key == last_key else 1; last_key = key
        out["longest_identical_decision_run"] = max(out["longest_identical_decision_run"], run)
        out["decisions"] += 1; E["decisions"] += 1
        prev = pos
        for k, c in enumerate(cells):
            d = abs(prev[0] - c[0]) + abs(prev[1] - c[1]); out["transitions"] += 1; E["transitions"] += 1
            out["consistent_with_actions"] += int(c == exp[k])
            if d > 1:
                out["teleports"] += 1; E["teleports"] += 1; out["teleports_by_step"][k] += 1
                gain = D[prev] - D[c]; out["teleport_gain_hist"][str(gain)] = out["teleport_gain_hist"].get(str(gain), 0) + 1
                out["teleports_goalward"] += int(gain > 0)
            elif d == 1:
                out["moves"] += 1
            else:
                out["stays"] += 1
            prev = c
        i += 1
    out["teleport_rate"] = out["teleports"] / max(1, out["transitions"])
    out["consistency_rate"] = out["consistent_with_actions"] / max(1, out["transitions"])
    return out


if __name__ == "__main__":
    import glob
    res = {}
    for p in sorted(glob.glob(os.path.join(REPO, "checkpoints", "worldmodel", "demos", "*.json"))):   # every demo JSON incl. the --agent-mask ones (*_am)
        res[os.path.basename(p)[:-5]] = analyse(p)
    json.dump(res, open(os.path.join(REPO, "results", "wm_teleport_diag.json"), "w"), indent=1)
    for k, r in res.items():
        print(f"{k:28s} decisions {r['decisions']:3d} | teleports {r['teleports']:3d}/{r['transitions']} = {100 * r['teleport_rate']:.0f}% "
              f"(moves {r['moves']}, stays {r['stays']}) | by step t+1..t+6 {r['teleports_by_step']} | goalward {r['teleports_goalward']}/{r['teleports']} "
              f"| gain hist {r['teleport_gain_hist']} | imagined==action cell {100 * r['consistency_rate']:.0f}% | longest identical-decision run {r['longest_identical_decision_run']}")
        for e, v in r["episodes"].items():
            print(f"    {e:7s} decisions {v['decisions']:3d} teleports {v['teleports']}/{v['transitions']}")
