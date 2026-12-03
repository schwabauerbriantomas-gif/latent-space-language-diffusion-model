#!/usr/bin/env python3
"""Push-conditional imagination (Brian, 2026-12-03: "para Push importara mas el entrenamiento del MDLM para estas acciones concretas?").
Same protocol as the training script's held-out proxy (seed 999, future frames decoded sequentially from the TRUE action tokens, so this
is imagination, not planning), scored on the BLOCK cell and split by whether a push (the block moves) happens at the scored horizon:
the held-out averages of the logs are dominated by the ~91 % of transitions in which the block does not move.
Readouts: --readout decode (tokens-only backbones, 5 forwards per frame) or --readout head (joint backbones, rolled dynamics head).
Windows: every episode of 9 frames gives three (ctx 3/4/5 frames, future 6/5/4 frames). Receipt: results/wm_push_cond_<readout>.json
  python scripts/wm_push_cond.py --readout decode --models checkpoints/worldmodel/gwh_E3_push2{_r2,_s1_r2,_s2_r2}.pt
  python scripts/wm_push_cond.py --readout head   --models checkpoints/worldmodel/gwh_G8_push2{_r2,_s1_r2,_s2_r2}.pt
"""
import os, sys, json, argparse, numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--readout", choices=["decode", "head"], required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n-ep", type=int, default=1200)
ap.add_argument("--out", default=None)
args = ap.parse_args()
OUT = args.out or f"results/wm_push_cond_{args.readout}.json"
sys.argv = ["gridworld_hier.py", "--steps", "0", "--env", "push", "--distractor-tp", "0.05", "--rounds-ar", "4", "--k-top", "3",
            "--subgoal-w", "0.3", "--path-w", "0.3", "--score", "dyn", "--dyn-roll", "--dyn-head", "mean"] if args.readout == "head" else \
           ["gridworld_hier.py", "--steps", "0", "--env", "push", "--distractor-tp", "0.05", "--rounds-ar", "4", "--k-top", "3",
            "--subgoal-w", "0.3", "--path-w", "0.3", "--score", "exp"]
src = open(os.path.join(REPO, "scripts", "gridworld_hier.py")).read().split("# ---------------------------------------------------------------- closed-loop evaluation")[0]
E = {"__name__": "gwh", "__file__": os.path.join(REPO, "scripts", "gridworld_hier.py")}
exec(compile(src, "gridworld_hier.py", "exec"), E)
DEV = "cuda"; T = 9; AGENT, DIST = E["AGENT"], E["DIST"]
Layout, build_batch, seq_from, episode, make_model = E["Layout"], E["build_batch"], E["seq_from"], E["episode"], E["make_model"]
DEC = E["roll_dyn"] if args.readout == "head" else E["decode_ar"]

rng = np.random.default_rng(999)
eps = [episode(rng, T) for _ in range(args.n_ep)]                     # (frames[T,64], acts[T-1], start, goal, aux) — same generator as the pools
windows = []                                                          # (ctx_seq, future_actions[H], true_future_frames[H,64])
for frames, acts, *_ in eps:
    for c in (3, 4, 5):
        H = T - c
        windows.append((seq_from(frames[:c], acts[:c - 1]), acts[c - 1:c - 1 + H], frames[c:c + H]))
print(f"{len(eps)} episodes, {len(windows)} windows", flush=True)

def cell(frame_tokens, tok):                                          # flat cell index of token `tok` in a 64-token frame [n,64]
    return (frame_tokens == tok).float().argmax(-1)

def run(model_path):
    m = make_model()
    ck = torch.load(model_path, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["mdlm"], strict=True); m.eval()
    if args.readout == "head": E["DYN"].load_state_dict(ck["head"]); E["DYN"].eval()
    rec = {h: {"block_ok": [], "agent_ok": [], "push": [], "stays": [], "false_push": [], "p_true_block": []} for h in range(1, 7)}
    with torch.no_grad():
        for c in (3, 4, 5):
            H = T - c; lay = Layout(c, H)
            ws = [w for w in windows if len(w[1]) == H]
            for i in range(0, len(ws), 125):
                chunk = ws[i:i + 125]
                seq = torch.cat([build_batch(torch.tensor(w[0], dtype=torch.long, device=DEV), torch.tensor(np.array(w[1])[None], dtype=torch.long, device=DEV), lay) for w in chunk], 0)
                dec = DEC(m, seq, lay); dec = dec[0] if isinstance(dec, tuple) else dec
                for j, (ctx, acts, truth) in enumerate(chunk):
                    ctx_last = torch.tensor(np.array(ctx[-64:]), device=DEV)      # the last context frame: the "previous" state of the first future frame
                    tb_ctx = cell(ctx_last, DIST).item(); ta_ctx = cell(ctx_last, AGENT).item()
                    for h in range(H):
                        pf = dec[j, lay.frame_slice(h)]                        # j indexes the decoded chunk (<= 125 rows)
                        pb, pa = cell(pf, DIST).item(), cell(pf, AGENT).item()
                        tf = torch.tensor(np.array(truth[h]), device=DEV)
                        tb, ta = cell(tf, DIST).item(), cell(tf, AGENT).item()
                        prev_b = cell(torch.tensor(np.array(truth[h - 1]), device=DEV), DIST).item() if h > 0 else tb_ctx
                        push = (tb != prev_b)
                        r = rec[h + 1]
                        r["block_ok"].append(pb == tb); r["agent_ok"].append(pa == ta); r["push"].append(push)
                        r["stays"].append(pb == prev_b); r["false_push"].append((not push) and (pb != prev_b))
                        r["p_true_block"].append(None)
    # the first future frame compares with the last CONTEXT frame
    out = {}
    for h, r in rec.items():
        if not r["block_ok"]: continue
        bo, ao, pu, st, fp = (np.array(r["block_ok"]), np.array(r["agent_ok"]), np.array(r["push"]), np.array(r["stays"]), np.array(r["false_push"]))
        out[h] = {"n": int(len(bo)), "block_acc": float(bo.mean()), "agent_acc": float(ao.mean()),
                  "push_n": int(pu.sum()), "push_rate": float(pu.mean()),
                  "block_acc_push": float(bo[pu].mean()) if pu.any() else None, "block_acc_nopush": float(bo[~pu].mean()),
                  "agent_acc_push": float(ao[pu].mean()) if pu.any() else None, "agent_acc_nopush": float(ao[~pu].mean()),
                  "push_err_stays_share": float(st[pu & ~bo].mean()) if (pu & ~bo).any() else None,   # wrong block at a push: the model said "it stays" where it was
                  "false_push_rate": float(fp.mean())}                                              # no push in the truth, model moved the block off its previous cell
    return out

res = {"readout": args.readout, "n_ep": args.n_ep, "n_windows": len(windows), "seed_rng": 999, "models": {}}
for pth in args.models:
    print(f"== {pth}", flush=True)
    res["models"][os.path.basename(pth)] = run(pth)
    for h, s in res["models"][os.path.basename(pth)].items():
        print(f"   t+{h}: n={s['n']} pushes={s['push_n']} ({100*s['push_rate']:.1f}%) | block acc all {100*s['block_acc']:.1f}%  PUSH {100*(s['block_acc_push'] or 0):.1f}%  no-push {100*s['block_acc_nopush']:.1f}% | agent PUSH {100*(s['agent_acc_push'] or 0):.1f}% | wrong-at-push 'stays' {100*(s['push_err_stays_share'] or 0):.0f}% | false pushes {100*s['false_push_rate']:.1f}%", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
