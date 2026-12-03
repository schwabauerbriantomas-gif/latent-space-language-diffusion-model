---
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
ck = torch.load("gwh_G8_tp05_r2.pt", map_location="cuda", weights_only=False)   # {"mdlm": state_dict, "head": state_dict}
```

## Planning success — paper vs retrained reference

Success rate over 100 held-out configurations / mean steps to the goal (optimal is 6.0 in FourRoom, 12.0 in Door, environment-specific in Push). *Held-out proxy* = agent-cell accuracy of the imagined frames t+1…t+6 on held-out episodes (iterative decode), the quantity that separates the two training basins.

**Rolled joint head — backbone + head (gwh_G8_*.pt)**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `gwh_G8_tp05_r2.pt` | FourRoom, distractor 5 % | 0 | 100 % / 6.0 | 100 % / 6.0 | 0.919 |
| `gwh_G8_tp05_s1_r2.pt` | FourRoom, distractor 5 % | 1 | 100 % / 6.4 | 100 % / 6.0 | 0.939 |
| `gwh_G8_tp35_r2.pt` | FourRoom, distractor 35 % | 0 | 100 % / 6.0 | 100 % / 6.0 | 0.667 |
| `gwh_G8_push2_r2.pt` | Push | 0 | 87 % / 17.0 | 44 % / 23.5 | 0.622 |
| `gwh_G8_door4_r2.pt` | Door | 0 | 100 % / 14.0 | 73 % / 16.5 | 0.341 |
| `gwh_G8_push2_s1_r2.pt` | Push | 1 | 87 % / 17.0 | 43 % / 22.8 | 0.515 |
| `gwh_G8_push2_s2_r2.pt` | Push | 2 | 87 % / 17.0 | 39 % / 23.4 | 0.232 |
| `gwh_G8_door4_s1_r2.pt` | Door | 1 | 100 % / 14.0 | 73 % / 16.5 | 0.415 |
| `gwh_G8_door4_s2_r2.pt` | Door | 2 | 100 % / 14.0 | 73 % / 16.5 | 0.820 |

**Decoded observations — tokens-only backbone (gwh_E3_*.pt)**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `gwh_E3_tp05_r2.pt` | FourRoom, distractor 5 % | 0 | 82 % / 9.0 | 71 % / 11.1 | 0.948 |
| `gwh_E3_tp05_s1_r2.pt` | FourRoom, distractor 5 % | 1 | 67 % / 12.7 | 81 % / 9.5 | 0.945 |
| `gwh_E3_tp05_s2_r2.pt` | FourRoom, distractor 5 % | 2 | 83 % / 9.8 | 66 % / 11.9 | 0.929 |
| `gwh_E3_tp35_r2.pt` | FourRoom, distractor 35 % | 0 | 60 % / 13.1 | 15 % / 22.6 | 0.136 |
| `gwh_E3_tp35_s1_r2.pt` | FourRoom, distractor 35 % | 1 | 60 % / 13.1 | 64 % / 12.0 | 0.929 |
| `gwh_E3_tp35_s2_r2.pt` | FourRoom, distractor 35 % | 2 | 60 % / 13.1 | 76 % / 10.1 | 0.956 |
| `gwh_E3_push2_r2.pt` | Push | 0 | 37 % / 24.7 | 58 % / 21.4 | 0.814 |
| `gwh_E3_door4_r2.pt` | Door | 0 | 74 % / 15.4 | 69 % / 15.7 | 0.998 |

**Push, tokens-only backbones: the block cell weighted ×10 (`--dist-w 10`) against the E3 recipe**

| checkpoint | seed | block cell in the token loss | planning (success / steps) | held-out proxy t+1 → t+6 | block on push steps t+1 → t+6 |
|---|---|---|---|---|---|
| `gwh_E3_push2_r2.pt` | 0 | ×1 | 58 % / 21.4 | 0.89 → 0.80 | 92 % → 51 % (min 51 %) |
| `gwh_E3_push2_s1_r2.pt` | 1 | ×1 | 0 % / 30.0 | 0.36 → 0.21 | 64 % → 1 % (min 1 %) |
| `gwh_E3_push2_s2_r2.pt` | 2 | ×1 | 34 % / 25.0 | 0.95 → 0.88 | 83 % → 42 % (min 42 %) |
| `gwh_E3_push2_s0_r2_dw10.pt` | 0 | ×10 | 35 % / 24.6 | 0.94 → 0.81 | 100 % → 62 % (min 58 %) |
| `gwh_E3_push2_s1_r2_dw10.pt` | 1 | ×10 | 0 % / 30.0 | 0.31 → 0.20 | 94 % → 3 % (min 3 %) |
| `gwh_E3_push2_s2_r2_dw10.pt` | 2 | ×10 | 17 % / 27.2 | 0.71 → 0.37 | 96 % → 16 % (min 16 %) |

Planning: the paper's decode protocol in Push (100 held-out configurations, budget 30, `--score exp --path-w 0.3`; the original paper backbone: 37 %). *Block on push steps*: held-out imagination of the block cell over the transitions in which the block moves (`scripts/wm_push_cond.py`, Section 6 of the paper); the rolled joint head (`gwh_G8_push2*_r2.pt`) scores 94.5–100 % on the same frames. Weighting the block cell does not restore push imagination and lowers planning success at the seeds that did not collapse; seed 1 is the weak-basin seed of Appendix D under both recipes.

**Latent predictor on the frozen joint-head backbone (mdlm_pred*_r2.pt)**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `mdlm_pred3_tp05_r2.pt` | FourRoom, distractor 5 % | 0 | 100 % / 6.0 | 100 % / 6.0 | 1.000 |
| `mdlm_pred3_tp35_r2.pt` | FourRoom, distractor 35 % | 0 | 100 % / 6.0 | 99 % / 6.2 | 1.000 |
| `mdlm_pred3_push2_r2.pt` | Push | 0 | 0 % / 30.0 | 2 % / 29.6 | 0.998 |
| `mdlm_pred3_door4_r2.pt` | Door | 0 | 99 % / 12.2 | 100 % / 12.0 | 1.000 |
| `mdlm_pred3_E3s1_r2.pt` | FourRoom, distractor 5 % | 1 | 20 % / 21.4 | 18 % / 21.3 | 0.225 |

**Latent predictor on the frozen tokens-only backbone (mdlm_pred*_E3s1_r2.pt)**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `mdlm_pred_E3s1_r2.pt` | FourRoom, distractor 5 % | 1 | 38 % / 18.6 | 26 % / 20.4 | 0.408 |

**Latent predictor on the frozen joint-head backbone, 1-frame regime**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `mdlm_pred_tp05_r2.pt` | FourRoom, distractor 5 % | 0 | 88 % / 8.3 | 90 % / 8.4 | 0.939 |

**JEPA baseline trained from scratch (gwj2_*.pt)**

| checkpoint | environment | seed | paper (success / steps) | retrained (success / steps) | held-out proxy (retrained) |
|---|---|---|---|---|---|
| `gwj2_tp05_r2.pt` | FourRoom, distractor 5 % | 0 | 100 % / 6.0 | 100 % / 6.0 | 1.000 |
| `gwj2_tp05_s1_r2.pt` | FourRoom, distractor 5 % | 1 | 100 % / 6.4 | 100 % / 6.0 | 1.000 |
| `gwj2_tp05_s2_r2.pt` | FourRoom, distractor 5 % | 2 | 99 % / 6.6 | 100 % / 6.0 | 1.000 |
| `gwj2_tp35_r2.pt` | FourRoom, distractor 35 % | 0 | 100 % / 6.0 | 100 % / 6.0 | 1.000 |
| `gwj2_push2_r2.pt` | Push | 0 | 0 % / 30.0 | 0 % / 30.0 | 0.992 |
| `gwj2_door4_r2.pt` | Door | 0 | 100 % / 12.0 | 99 % / 12.2 | 1.000 |

## Training data (`data/`)

The paper's world models do not train on a stored dataset: `scripts/gridworld_hier.py` generates 20,000 episodes of the simulator at startup with the run's seed. `data/train_pool_<env>_seed<k>.npz` is exactly that pool (`tokens`, uint8, `[20000, 584]` = 9 frames × 64 cells + 8 action tokens), regenerated from `(env, distractor_tp, seed)` — the data behind each checkpoint above. They are random/greedy walks, **not** oracle demonstrations.

## Demos (`demos/`)

Three episodes (short / mid / long, the same configurations in every video) of the hierarchical planner in FourRoom, rendered from the retrained checkpoints with `scripts/gridworld_hier_video2.py`. Per decision the video shows the 6-step plan as a numbered path on the real map (1–3 = level-1 chunk that is executed, 4–6 = level-2 extension, pink ring = imagined subgoal), then the imagined rollout step by step (ghost agent on the real map next to the full observation the model predicted for t+1…t+6), then the execution of the first action with a ✓/✗ against the imagined t+1 cell; each episode closes with its verdict, the forwards per decision and the t+1 hit count. The `.json` next to each video holds every frame's content (texts included). `rolled_head_fourroom*` = rolled joint head (seed 0 / seed 1, 1,500 forwards per decision); `decode_fourroom` = decoded observations from the tokens-only backbone (7,500 forwards per decision) — its medium and long episodes do not reach the goal within the budget even with a 25/25 correct t+1 imagination: that is the 71–82 % of the paper seen up close. `decode_fourroom_am` = the same decode backbone with `--agent-mask` (the decoded agent cell restricted to the cells reachable in one step from the previous frame; `scripts/wm_teleport_diag.py` measures the imagined jumps: 21 % of the transitions without the mask, 0 % with it): every episode reaches the goal in the optimal number of decisions, and the 100-configuration evaluation goes from 71 / 81 / 66 % to 100 % / 6.0 steps at the three seeds (`results/gridworld_hier_E3_tp05*_r2_pw_exp_am.json`). `decode_fourroom_am_ad` = the same with `--adaptive` (level 1 imagines min(3, distance-to-goal) frames and level 2 is skipped once a level-1 chunk ends at the goal): same 100 % at every seed, 4,446–5,323 forwards per step instead of 7,500 (`results/gridworld_hier_E3_tp05*_r2_pw_exp_am_ad.json`).

## Files

| file | size |
|---|---|
| `data/train_pool_door4_seed0.npz` | 0.8 MB |
| `data/train_pool_door4_seed1.npz` | 0.8 MB |
| `data/train_pool_door4_seed2.npz` | 0.8 MB |
| `data/train_pool_push2_seed0.npz` | 0.8 MB |
| `data/train_pool_push2_seed1.npz` | 0.8 MB |
| `data/train_pool_push2_seed2.npz` | 0.8 MB |
| `data/train_pool_tp05_seed0.npz` | 1.0 MB |
| `data/train_pool_tp05_seed1.npz` | 1.0 MB |
| `data/train_pool_tp05_seed2.npz` | 1.0 MB |
| `data/train_pool_tp35_seed0.npz` | 1.1 MB |
| `data/train_pool_tp35_seed1.npz` | 1.1 MB |
| `data/train_pool_tp35_seed2.npz` | 1.1 MB |
| `demos/decode_fourroom.json` | 1.1 MB |
| `demos/decode_fourroom.mp4` | 1.5 MB |
| `demos/decode_fourroom_am.json` | 0.4 MB |
| `demos/decode_fourroom_am.mp4` | 0.7 MB |
| `demos/decode_fourroom_am_ad.json` | 0.4 MB |
| `demos/decode_fourroom_am_ad.mp4` | 0.7 MB |
| `demos/rolled_head_fourroom.json` | 0.4 MB |
| `demos/rolled_head_fourroom.mp4` | 0.7 MB |
| `demos/rolled_head_fourroom_seed1.json` | 0.4 MB |
| `demos/rolled_head_fourroom_seed1.mp4` | 0.7 MB |
| `gwh_E3_door4_r2.pt` | 3.8 MB |
| `gwh_E3_push2_r2.pt` | 3.8 MB |
| `gwh_E3_push2_s0_r2_dw10.pt` | 3.8 MB |
| `gwh_E3_push2_s1_r2.pt` | 3.8 MB |
| `gwh_E3_push2_s1_r2_dw10.pt` | 3.8 MB |
| `gwh_E3_push2_s2_r2.pt` | 3.8 MB |
| `gwh_E3_push2_s2_r2_dw10.pt` | 3.8 MB |
| `gwh_E3_tp05_r2.pt` | 3.8 MB |
| `gwh_E3_tp05_s1_r2.pt` | 3.8 MB |
| `gwh_E3_tp05_s2_r2.pt` | 3.8 MB |
| `gwh_E3_tp35_r2.pt` | 3.8 MB |
| `gwh_E3_tp35_s1_r2.pt` | 3.8 MB |
| `gwh_E3_tp35_s2_r2.pt` | 3.8 MB |
| `gwh_G8_door4_r2.pt` | 4.1 MB |
| `gwh_G8_door4_s1_r2.pt` | 4.1 MB |
| `gwh_G8_door4_s2_r2.pt` | 4.1 MB |
| `gwh_G8_push2_r2.pt` | 4.1 MB |
| `gwh_G8_push2_s1_r2.pt` | 4.1 MB |
| `gwh_G8_push2_s2_r2.pt` | 4.1 MB |
| `gwh_G8_tp05_r2.pt` | 4.1 MB |
| `gwh_G8_tp05_s1_r2.pt` | 4.1 MB |
| `gwh_G8_tp35_r2.pt` | 4.1 MB |
| `gwj2_door4_r2.pt` | 18.6 MB |
| `gwj2_push2_r2.pt` | 18.7 MB |
| `gwj2_tp05_r2.pt` | 18.6 MB |
| `gwj2_tp05_s1_r2.pt` | 18.6 MB |
| `gwj2_tp05_s2_r2.pt` | 18.6 MB |
| `gwj2_tp35_r2.pt` | 18.6 MB |
| `mdlm_pred3_E3s1_r2.pt` | 1.6 MB |
| `mdlm_pred3_door4_r2.pt` | 1.6 MB |
| `mdlm_pred3_push2_r2.pt` | 1.7 MB |
| `mdlm_pred3_tp05_r2.pt` | 1.6 MB |
| `mdlm_pred3_tp35_r2.pt` | 1.6 MB |
| `mdlm_pred_E3s1_r2.pt` | 1.6 MB |
| `mdlm_pred_tp05_r2.pt` | 1.6 MB |

Generated by `scripts/wm_hf_card.py` from `results/wm_retrain_r2_summary.json` and the training logs — regenerate, never edit by hand. Retraining chains: `scripts/wm_retrain_chain.sh`, `scripts/wm_retrain_chain2.sh`, `scripts/wm_demos_chain.sh`.
