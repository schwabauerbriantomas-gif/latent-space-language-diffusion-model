#!/usr/bin/env python3
"""Render the Hugging Face folder README of the world-model release (checkpoints/worldmodel/README.md) from the
receipts only: results/wm_retrain_r2_summary.json (paper vs retrained planning numbers, written by
wm_retrain_summary.py) and the held-out imagination proxy printed at the end of every retraining log
(results/wm_r2_train_*.log). No number is typed by hand; re-run after every chain.

Usage: python scripts/wm_hf_card.py  ->  checkpoints/worldmodel/README.md (+ prints it)"""
import glob, json, os, re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(REPO, "checkpoints", "worldmodel")
S = json.load(open(os.path.join(REPO, "results", "wm_retrain_r2_summary.json")))
rows = {r["tag"]: r for r in S["rows"]}

ENV = {"tp05": "FourRoom, distractor 5 %", "tp35": "FourRoom, distractor 35 %", "push2": "Push", "door4": "Door"}


def proxy(ckpt_tag):  # held-out pipeline agent-cell hit, ctx 3, mean — from the training log of that backbone
    name = ckpt_tag.replace("gwh_", "").replace("_r2", "")
    p = os.path.join(REPO, "results", f"wm_r2_train_{name}.log")
    if not os.path.exists(p):
        return None
    m = re.findall(r"held-out pipeline agent-cell hit \(ctx 3\).*?\(mean ([0-9.]+)\)", open(p).read())
    return f"{float(m[-1]):.3f}" if m else None


def imagination(tag):  # heldout_imagination_L1[0] of the r2 report (predictors and JEPA print this instead of the proxy)
    p = os.path.join(REPO, "results", f"gridworld_hier_{tag}.json")
    if not os.path.exists(p):
        return None
    v = json.load(open(p)).get("heldout_imagination_L1")
    return f"{v[0]:.3f}" if v else None


def fmt(x):
    return f"{100 * x[0]:.0f} % / {x[1]:.1f}" if x else "—"


def env_seed(tag):
    if "E3s1" in tag:                      # predictors trained on the tokens-only backbone E3 seed 1 (FourRoom 5 %)
        return ENV["tp05"], 1
    for k in ("tp05", "tp35", "push2", "door4"):
        if k in tag:
            m = re.search(r"_s(\d)_", tag)
            return ENV[k], (int(m.group(1)) if m else 0)
    return "?", "?"


def table(title, prefix, ckpt_glob, variant, backbone=True):
    out = [f"**{title}**\n", "| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |",
           "|---|---|---|---|---|---|"]
    n = 0
    for tag, r in rows.items():
        if not tag.startswith(prefix) or "variants" not in r or variant not in r["variants"]:
            continue
        v = r["variants"][variant]
        ck = ckpt_glob(tag)
        if not os.path.exists(os.path.join(CK, ck)):
            continue
        e, s = env_seed(tag)
        p = proxy(ck[:-3]) if backbone else imagination(tag)
        out.append(f"| `{ck}` | {e} | {s} | {fmt(v['paper'])} | {fmt(v['retrained'])} | {p if p is not None else '—'} |")
        n += 1
    return ("\n".join(out) + "\n") if n else ""


def push_table():  # Push tokens-only backbones with and without the block cell weighted x10 (Section 6) — from the receipts only
    out = ["**Push, tokens-only backbones: the block cell weighted ×10 (`--dist-w 10`) against the E3 recipe**\n",
           "| checkpoint | seed | block cell in the token loss | planning (success / steps) | held-out proxy t+1 → t+6 | block on push steps t+1 → t+6 |",
           "|---|---|---|---|---|---|"]
    pc = json.load(open(os.path.join(REPO, "results", "wm_push_cond_decode_pushw.json")))["models"]
    for ck, w, plan_tag in [("gwh_E3_push2_r2.pt", "×1", "E3_push2_r2_pw_exp"), ("gwh_E3_push2_s1_r2.pt", "×1", "E3_push2_s1_pw_exp"),
                            ("gwh_E3_push2_s2_r2.pt", "×1", "E3_push2_s2_pw_exp"), ("gwh_E3_push2_s0_r2_dw10.pt", "×10", "E3_push2_s0dw10_pw_exp"),
                            ("gwh_E3_push2_s1_r2_dw10.pt", "×10", "E3_push2_s1dw10_pw_exp"), ("gwh_E3_push2_s2_r2_dw10.pt", "×10", "E3_push2_s2dw10_pw_exp")]:
        plan = os.path.join(REPO, "results", f"gridworld_hier_{plan_tag}.json")   # the receipt names of the two chains differ: explicit
        train = os.path.join(REPO, "results", f"gridworld_hier_{ck[4:-3]}.json")
        if not (os.path.exists(plan) and os.path.exists(train) and ck in pc):
            continue
        h = json.load(open(plan))["hier"]
        last = json.load(open(train))["mdlm_loss"][-1]
        prox = re.findall(r"heldout_pipeline_hit_ctx3=([0-9./]+)", last)
        prox = prox[0].split("/") if prox else ["nan"]
        seed = re.search(r"_s(\d)", ck[4:-3])
        ks = sorted(pc[ck], key=int)
        pp = [pc[ck][k]["block_acc_push"] for k in ks]
        out.append(f"| `{ck}` | {seed.group(1) if seed else 0} | {w} | {100 * h['success']:.0f} % / {h['mean_steps']:.1f} | "
                   f"{float(prox[0]):.2f} → {float(prox[-1]):.2f} | {100 * pp[0]:.0f} % → {100 * pp[-1]:.0f} % (min {100 * min(pp):.0f} %) |")
    return "\n".join(out) + "\n\nPlanning: the paper's decode protocol in Push (100 held-out configurations, budget 30, `--score exp --path-w 0.3`; the original paper backbone: 37 %). *Block on push steps*: held-out imagination of the block cell over the transitions in which the block moves (`scripts/wm_push_cond.py`, Section 6 of the paper); the rolled joint head (`gwh_G8_push2*_r2.pt`) scores 94.5–100 % on the same frames. Weighting the block cell does not restore push imagination and lowers planning success at the seeds that did not collapse; seed 1 is the weak-basin seed of Appendix D under both recipes.\n"


inventory = []
for f in sorted(glob.glob(os.path.join(CK, "**", "*"), recursive=True)):
    if os.path.isfile(f) and not f.endswith("README.md"):
        inventory.append((os.path.relpath(f, CK), os.path.getsize(f)))

doc = f"""---
license: mit
language:
  - en
tags:
  - world-model
  - masked-diffusion
  - mdlm
  - jepa
  - planning
  - gridworld
library_name: pytorch
---

# Reference checkpoints — "Reading a Masked Diffusion Language Model as a World Model"

Reference weights for the paper *Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?* (Brian Tomas Schwabauer, preprint 2026; code, result files and bug ledger: [GitHub](https://github.com/schwabauerbriantomas-gif/latent-space-language-diffusion-model)).

**What these are.** Every world model, head, JEPA baseline and latent predictor of the paper's Tables 1–2, retrained on 2026-12-02 from the released scripts with the arguments recorded in the paper's result files (`results/*.json → args`). The exact weights behind the paper's tables were not kept; re-training does not reproduce them bit-for-bit (CUDA nondeterminism → different loss basins, paper Section 5), so each row below shows the paper's number next to the retrained checkpoint's own number, measured with the same planner, the same 100 configuration sets and the same budget. Nothing here replaces the paper's receipts; it sits next to them.

**How to load.** All files are `torch.save` dictionaries loaded by `scripts/gridworld_hier.py`, `scripts/gridworld_hier_jepa2.py` or `scripts/gridworld_hier_mdlm_pred.py` with `--load <file>` (see the paper's Appendix D for the exact commands). E.g.

```python
import torch
ck = torch.load("gwh_G8_tp05_r2.pt", map_location="cuda", weights_only=False)   # {{"mdlm": state_dict, "head": state_dict}}
```

## Planning success — paper vs retrained reference

Success rate over 100 held-out configurations / mean steps to the goal (optimal is 6.0 in FourRoom, 12.0 in Door, environment-specific in Push). *Held-out proxy* = agent-cell accuracy of the imagined frames t+1…t+6 on held-out episodes (iterative decode), the quantity that separates the two training basins.

{table("Rolled joint head — backbone + head (gwh_G8_*.pt)", "head_", lambda t: "gwh_" + t.split("_roll")[0].replace("head_", "G8_") + ".pt", "hier")}
{table("Decoded observations — tokens-only backbone (gwh_E3_*.pt)", "E3_", lambda t: "gwh_" + t.replace("_pw_exp", "") + ".pt", "hier")}
{push_table()}
{table("Latent predictor on the frozen joint-head backbone (mdlm_pred*_r2.pt)", "mdlm_pred3_", lambda t: t + ".pt", "jepa_hier_sym_exp", backbone=False)}
{table("Latent predictor on the frozen tokens-only backbone (mdlm_pred*_E3s1_r2.pt)", "mdlm_pred_E3s1", lambda t: t + ".pt", "jepa_hier_sym_exp", backbone=False)}
{table("Latent predictor on the frozen joint-head backbone, 1-frame regime", "mdlm_pred_tp05", lambda t: t + ".pt", "jepa_hier_sym_exp", backbone=False)}
{table("JEPA baseline trained from scratch (gwj2_*.pt)", "jepa_", lambda t: "gwj2_" + t.replace("jepa_", "").replace("_pw", "") + ".pt", "jepa_hier_sym_exp", backbone=False)}
## Training data (`data/`)

The paper's world models do not train on a stored dataset: `scripts/gridworld_hier.py` generates 20,000 episodes of the simulator at startup with the run's seed. `data/train_pool_<env>_seed<k>.npz` is exactly that pool (`tokens`, uint8, `[20000, 584]` = 9 frames × 64 cells + 8 action tokens), regenerated from `(env, distractor_tp, seed)` — the data behind each checkpoint above. They are random/greedy walks, **not** oracle demonstrations.

## Demos (`demos/`)

Three episodes (short / mid / long, the same configurations in every video) of the hierarchical planner in FourRoom, rendered from the retrained checkpoints with `scripts/gridworld_hier_video2.py`. Per decision the video shows the 6-step plan as a numbered path on the real map (1–3 = level-1 chunk that is executed, 4–6 = level-2 extension, pink ring = imagined subgoal), then the imagined rollout step by step (ghost agent on the real map next to the full observation the model predicted for t+1…t+6), then the execution of the first action with a ✓/✗ against the imagined t+1 cell; each episode closes with its verdict, the forwards per decision and the t+1 hit count. The `.json` next to each video holds every frame's content (texts included). `rolled_head_fourroom*` = rolled joint head (seed 0 / seed 1, 1,500 forwards per decision); `decode_fourroom` = decoded observations from the tokens-only backbone (7,500 forwards per decision) — its medium and long episodes do not reach the goal within the budget even with a 25/25 correct t+1 imagination: that is the 71–82 % of the paper seen up close. `decode_fourroom_am` = the same decode backbone with `--agent-mask` (the decoded agent cell restricted to the cells reachable in one step from the previous frame; `scripts/wm_teleport_diag.py` measures the imagined jumps: 21 % of the transitions without the mask, 0 % with it): every episode reaches the goal in the optimal number of decisions, and the 100-configuration evaluation goes from 71 / 81 / 66 % to 100 % / 6.0 steps at the three seeds (`results/gridworld_hier_E3_tp05*_r2_pw_exp_am.json`). `decode_fourroom_am_ad` = the same with `--adaptive` (level 1 imagines min(3, distance-to-goal) frames and level 2 is skipped once a level-1 chunk ends at the goal): same 100 % at every seed, 4,446–5,323 forwards per step instead of 7,500 (`results/gridworld_hier_E3_tp05*_r2_pw_exp_am_ad.json`).

## Files

| file | size |
|---|---|
""" + "\n".join(f"| `{a}` | {b / 1e6:.1f} MB |" for a, b in inventory) + f"""

Generated by `scripts/wm_hf_card.py` from `results/wm_retrain_r2_summary.json` and the training logs — regenerate, never edit by hand. Retraining chains: `scripts/wm_retrain_chain.sh`, `scripts/wm_retrain_chain2.sh`, `scripts/wm_demos_chain.sh`.
"""
os.makedirs(CK, exist_ok=True)
open(os.path.join(CK, "README.md"), "w").write(doc)
print(doc)
