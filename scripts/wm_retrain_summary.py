#!/usr/bin/env python3
"""Side-by-side: the paper's numbers (results/*.json cited by Tables 1-2) vs the retrained reference checkpoints
(results/*_r2*.json written by scripts/wm_retrain_chain.sh). Read-only; prints a table and writes
results/wm_retrain_r2_summary.json. The retrained weights are NOT the ones behind the paper's tables."""
import json, glob, os, statistics

PAPER = {  # retrained tag -> (paper json, variant key inside it)
    "jepa_tp05_r2": ("results/gridworld_hier_jepa_tp05_v2set_pw.json", None),
    "jepa_tp05_s1_r2": ("results/gridworld_hier_jepa_hier2_seed1_pw.json", None),
    "jepa_tp05_s2_r2": ("results/gridworld_hier_jepa_hier2_seed2_pw.json", None),
    "jepa_tp35_r2": ("results/gridworld_hier_jepa_tp35_pw.json", None),
    "jepa_push2_r2": ("results/gridworld_hier_jepa_push2v2_pw.json", None),
    "jepa_door4_r2": ("results/gridworld_hier_jepa_door4_pw.json", None),
    "mdlm_pred3_tp05_r2": ("results/gridworld_hier_mdlm_pred3_G8.json", None),
    "mdlm_pred3_tp35_r2": ("results/gridworld_hier_mdlm_pred3_tp35.json", None),
    "mdlm_pred3_push2_r2": ("results/gridworld_hier_mdlm_pred3_push2.json", None),
    "mdlm_pred3_door4_r2": ("results/gridworld_hier_mdlm_pred3_door4.json", None),
    "mdlm_pred3_E3s1_r2": ("results/gridworld_hier_mdlm_pred3_E3s1.json", None),
    "mdlm_pred_tp05_r2": ("results/gridworld_hier_mdlm_pred_G8.json", None),
    "mdlm_pred_E3s1_r2": ("results/gridworld_hier_mdlm_pred_E3s1.json", None),
    "head_tp05_r2_roll_pw0.3": ("results/gridworld_hier_G8_roll_pw0.3_v2set.json", None),
    "head_tp05_s1_r2_roll_pw0.3": ("results/gridworld_hier_G8_seed1_roll_pw0.3.json", None),
    "head_tp35_r2_roll_pw0.3": ("results/gridworld_hier_head_tp35_roll_pw0.3.json", None),
    "head_push2_r2_roll_pw0.3": ("results/gridworld_hier_head_push2v2_roll_pw0.3.json", None),
    "head_door4_r2_roll_pw0.3": ("results/gridworld_hier_head_door4_roll_pw0.3.json", None),
    "E3_tp05_r2_pw_exp": ("results/gridworld_hier_E3_tp05_v2set_pw_exp.json", None),
    "E3_tp05_s1_r2_pw_exp": ("results/gridworld_hier_E3_seed1_pw_exp.json", None),
    "E3_tp05_s2_r2_pw_exp": ("results/gridworld_hier_E3_seed2_pw_exp.json", None),
    "E3_tp35_r2_pw_exp": ("results/gridworld_hier_E3_tp35_pw_exp.json", None),
    "E3_tp35_s1_r2_pw_exp": ("results/gridworld_hier_E3_tp35_pw_exp.json", None),
    "E3_tp35_s2_r2_pw_exp": ("results/gridworld_hier_E3_tp35_pw_exp.json", None),
    "E3_push2_r2_pw_exp": ("results/gridworld_hier_E3_push2_pw_exp.json", None),
    "E3_door4_r2_pw_exp": ("results/gridworld_hier_E3_door4_pw_exp.json", None),
    # chain 2 (seeds of the three rows whose first retraining came out below the paper)
    "head_push2_s1_r2_roll_pw0.3": ("results/gridworld_hier_head_push2v2_roll_pw0.3.json", None),
    "head_push2_s2_r2_roll_pw0.3": ("results/gridworld_hier_head_push2v2_roll_pw0.3.json", None),
    "head_door4_s1_r2_roll_pw0.3": ("results/gridworld_hier_head_door4_roll_pw0.3.json", None),
    "head_door4_s2_r2_roll_pw0.3": ("results/gridworld_hier_head_door4_roll_pw0.3.json", None),
}


def planning(d):
    """Return {variant: (success, mean_steps)} from a gridworld_hier_* report, tolerating both layouts."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and ("success" in v or "succ" in v):
            s = v.get("success", v.get("succ"))
            st = v.get("mean_steps", v.get("steps"))
            out[k] = (s, st)
    return out


rows = []
for tag, (paper_json, _) in PAPER.items():
    r2 = f"results/gridworld_hier_{tag}.json"
    row: dict = {"tag": tag, "paper_file": paper_json, "retrained_file": r2}
    try:
        row["oracle"] = json.load(open(paper_json)).get("bfs_oracle_mean_steps")
    except Exception:
        pass
    try:
        p = planning(json.load(open(paper_json)))
    except Exception:
        p = {}
    try:
        r = planning(json.load(open(r2)))
    except Exception as e:
        r = {}
        row["retrained_error"] = str(e)
    variants: dict = {}
    for k in sorted(set(p) | set(r)):
        if k in p or k in r:
            variants[k] = {"paper": p.get(k), "retrained": r.get(k)}
    if variants:
        row["variants"] = variants
    rows.append(row)

json.dump({"note": "retrained reference checkpoints (2026-12-02) vs the paper's receipts; NOT the same weights",
           "rows": rows}, open("results/wm_retrain_r2_summary.json", "w"), indent=1)
print(f"{'tag':34s} {'variant':22s} {'paper':>14s} {'retrained':>14s}")
for row in rows:
    if "retrained_error" in row:
        print(f"{row['tag']:34s} (no retrained result: {row['retrained_error']})"); continue
    for k, v in row.get("variants", {}).items():
        f = lambda x: f"{x[0]:.2f} / {x[1]:.1f}" if x else "—"
        print(f"{row['tag']:34s} {k:22s} {f(v['paper']):>14s} {f(v['retrained']):>14s}")
    print(f"{'':34s} oracle mean steps: {row.get('oracle')}")
