# Paper outline (academic-paper · outline-only mode) — arXiv preprint, conference-paper pattern

*Generated 2026-11-30 from `phase3_synthesis.md` (citation keys = `included.json`). Pattern: Conference Paper (ICLR/NeurIPS style). Target: ~5,500 words main text + appendix. Repository evidence: `/mnt/d/latent-space-language-diffusion-model` @ `839af8a` (`results/*.json`, `docs/mdlm_analysis_2026-11-28.md` §9.7–9.8, `docs/mdlm_vs_hjepa_envs.pdf`).*

## Title (3 candidates; strongest first)

1. **Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?**
2. What Makes the Hidden State of a Masked Diffusion LM a Usable World State? A Same-Backbone Comparison with JEPA-Style Latent Planning
3. Silent Imagination: Planning from the Hidden States of a Frozen Masked Diffusion LM

## Abstract (draft, 170 words)

Masked diffusion language models (MDLMs) are generative sequence models; whether their hidden states can serve as a *state* for planning — without decoding — is open. We train a 0.9M-parameter MDLM as an action-conditioned world model over gridworld observations (FourRoom with distractor tokens, Push, Door) and compare, on the same backbone and with the same planner, three ways to read it: decoding observations (7500 forwards per decision), a rolled prediction head on the current frame's hidden state (1500), and a JEPA-style latent predictor on the frozen backbone (10). The latent predictor reaches the JEPA ceiling in every environment (FourRoom 100 % success at the optimal cost of 6.0; Door 100 % at 12.0, better than the rolled head's 14.0), including under 35 % distractors, and the same ceiling in Push (32 % argmax / 0 % under expected-cost scoring; JEPA 28 % / 0 %). A linear probe shows what the comparison hides: the tokens-only backbone's hidden state is unreadable (1.6 % cell accuracy), joint training with a state-prediction head makes it readable (100 %), and it is readable only in the visible-history-plus-masked-future regime (33 % with one frame vs 100 % with three). The contribution is a measurement: the generative objective alone does not make an MDLM a world model; a joint head and the right regime do, and once they do, latent planning costs ~750× less than decoding.

## Structure Overview

```
1 Introduction (600 w)          the question, three interfaces, two findings, contributions
2 Related work (700 w)          five paragraphs mapped to Synthesis Themes 1–5
3 Setting (500 w)               environments, tokenization, backbone, three readouts, JEPA baseline, planner
4 What makes the hidden state a state (900 w)   probe experiments: objective × regime (Table 1, Fig 2)
5 Planning from the latent (1,100 w)            same-backbone comparison, 4 environments, costs (Table 2, Fig 1)
6 Why Push fails and what fixes it (500 w)      cost landscape, sentinel 99, roll head 87 %, unresolved attribution
7 Limitations & threats to validity (350 w)
8 Conclusion (200 w)
Appendix A Laws (Lean, 0 sorry) · B Harness and bug ledger · C Full result tables · D Reproducibility
```

## Detailed Outline

### 1 Introduction — 600 words
- Hook: planning with generative world models pays for decoding; JEPA-style latent WMs skip decoding but depend on representation geometry; MDLMs sit between (generative sequence models whose hidden states might be read directly).
- Question: can the hidden state of an MDLM world model be a usable world state for planning, and what does it take?
- Approach: same backbone, same planner, three readouts (decode / rolled head / latent predictor) + JEPA baseline; exact ground-truth distances; formal laws in Lean.
- Finding F1: planning parity with JEPA in all four environments at 10 forwards per decision (vs 1500 / 7500).
- Finding F2: readability is produced by the joint head and the 3-frame regime, not by the diffusion objective alone (probe 1.6 % → 100 %; 33 % → 100 %).
- Contributions: (i) same-backbone diffusion-LM vs JEPA comparison absent from the corpus; (ii) the objective × regime measurement for MDLM hidden states; (iii) Push as a concrete instance of the latent-geometry problem with an exact-cost analysis; (iv) open harness + verified laws.

### 2 Related work — 700 words
- 2.1 Reading generative WMs without decoding: zhao2026silentwam, huang2026forewam, ang2026adaptivewam, li2026leanwam, lou2026mwm, baldassarre2025dinoworld, qiu2026foresight; cost side: cohen2024pop, meo2024gitstorm, xu2026costgrad, micheli2023iris, robine2023twm. Closing gap: one-shot readouts only; no JEPA baseline.
- 2.2 JEPA WMs and representation geometry: lecun2022path, zhou2024dinowm, assran2025vjepa2, maes2026lewm, zhang2026hjepa, xiang2026subgoals, yu2026t2g, hu2026scale, ren2026contentgeometry, kang2026anisotropic, thil2026sdjepa, yan2026psgjepa, wang2026anchorwm, terver2025drives, song2026lalaworld, caselli2026hilewm, singh2026repro, vasilev2026actiongeometry.
- 2.3 Diffusion as representation learner: yu2024repa, yun2025lsep, hansenestruch2024umd, hudson2023soda, zheng2025rae, li2025reprdynamics, pynadath2026twostream, pang2026maskalign, peng2026retrain, li2023zeroshot, yang2023dprepr. Closing gap: untested for discrete MDLMs.
- 2.4 Emergent world representations and state tracking: li2023othello, hazineh2023linear, yuan2025othello, karvonen2024chess, harang2025chess, kamel2025poker, feng2024probes, luo2026fliptest, brenner2026gridwalkers. Closing: fidelity ≠ state.
- 2.5 Discrete diffusion as planner / WM: ye2024ddp, liu2024ddpd, ye2025diffusesearch, israel2025planned, casado2026binary, zhang2023copilot4d, syed2026suave, deshpande2026mdlmwm; foundations austin2021d3pm, lou2024sedd, sahoo2024mdlm, shi2024simplified, chen2024forcing, zheng2024timeagnostic, ghazvininejad2019maskpredict. Closing: plan generation / environment simulation, not closed-loop imagination.

### 3 Setting — 500 words
- Environments: FourRoom 8×8 (distractor tokens 5 % / 35 %), Push, Door v4 (door may open in any room, 35 %); exact BFS distances as ground truth.
- Tokenization and regime: grid + agent + box + door tokens; 3-frame regime = 3 visible history frames + 3 masked future frames (t_in 192/576, separator token 14, sequence 6×65); 1-frame regime = JEPA's interface.
- Backbone: 0.9M MDLM (absorbing/mask diffusion), trained either tokens-only or jointly with a state-prediction head (`--dyn-joint --dyn-fullmask`).
- Three readouts: (a) decode observations → re-encode → distance; (b) rolled head: iterative masked-frame completion with dynamic blocking; (c) latent predictor: frozen backbone + 0.8M residual MLP P(z_t, a_t) → z_{t+1} + linear probe, JEPA losses.
- JEPA baseline: H-JEPA-style latent WM trained from scratch on the same inputs; planner shared (`run_policy`).
- Planner: candidate-action expansion with exact distances; budgets 25 (FourRoom/tp35/Door) / 30 (Push); path weight 0.3; 100 configurations.

### 4 What makes the hidden state a state — 900 words
- 4.1 Objective (Table 1a): linear probe on z_t — tokens-only backbone 1.6 % cell accuracy; joint-head backbone 100 % (FourRoom and Door); imagination on held-out trajectories 1.000 (agent) / 0.693 closed_right (Door regime without coverage — reported).
- 4.2 Regime (Table 1b): 1-frame interface → 33 % (FourRoom) / 6 % (Door); 3-frame regime → 100 % / 100 %. Interpretation (MNC-2: association only): mirrors LSEP (probe-in-the-loop) and the unimodal representation dynamics (readability peaks in a regime, not monotonically).
- 4.3 Interface non-interchangeability: the JEPA-style predictor applied to a 1-frame latent loses the state (post-predictor probe 94 % / 0 %); the 3-frame regime restores it.
- Figure 2: regime diagram (history frames visible, future masked, readout positions) + probe bars.

### 5 Planning from the latent — 1,100 words
- 5.1 Protocol: 100 configurations per environment; success and cost (sum of exact distances), argmax and E[costo] scoring; baselines JEPA (10 fwd/decision), roll head (1500), decode (7500).
- 5.2 Results (Table 2, Fig 1):
  - FourRoom tp05: latent 100 % · 6.0 = JEPA 100 % · 6.0 = oracle optimum; head 100 % · 6.0; decode 100 %.
  - tp35: latent 100 % · 6.0 (E[costo]; 99 % · 6.2 argmax); JEPA 100 % · 6.0; head 100 % · 6.0; decode 60 % · 13.1.
  - Door: latent 100 % · 12.0 (optimum; head 14.0); JEPA 100 % · 12.0; decode 74 % · 15.4.
  - Push: latent 32 % argmax / 0 % E[costo]; JEPA 28 % / 0 %; head 87 % · 17.0 (oracle 14.8–15.2); decode 37 %.
- 5.3 Cost: forwards per decision 10 / 1500 / 7500; wall-clock on the RTX 3090 (head 185 s tp35 / 275 s Door / 399 s Push; decode 2095 / 1572 / 4296 s; JEPA ≈ seconds); predictor training 3000 steps ≈ 1 min on cached latents.
- 5.4 Statement of the comparison's meaning: the latent predictor inherits JEPA's ceilings (Push) and its floors (none in FourRoom/Door) — the diffusion backbone is not the bottleneck once the state is readable.

### 6 Why Push fails and what fixes it — 500 words
- Cost landscape: Euclidean distance in latent space vs BFS distance with sentinel 99 for unreachable cells; a soft probe over 64 cells cannot represent 99; E[costo] collapses to 0 %.
- Fix A (generative side): roll head with constructed frames reaches 87 % — re-encoding a concrete frame restores the exact distance readout.
- Fix B (literature): temporal metrics (yu2026t2g), anisotropic regularisation (kang2026anisotropic), progression subspaces (thil2026sdjepa) — not tried here; stated as follow-up.
- Unresolved (CP-004): which property of the roll fixes Push is not isolated (frame construction vs distance semantics).

### 7 Limitations & threats to validity — 350 words
- Scale: 8×8 gridworlds, 0.9M parameters, one seed per configuration; baselines (H-JEPA) are our reimplementation in the same harness.
- Decode non-reproducibility (bf16 + AdamW + atomics) → decode numbers carry seed variance.
- Self-reported corpus numbers (2026 preprints) used only in Related Work, never as baselines.
- Search-bounded novelty claims (MNC-1); no mechanism claim (MNC-2).
- Door v4 regime without coverage: imagination 0.693 on closed_right (reported, not hidden).

### 8 Conclusion — 200 words
- Two findings restated; what it would take to scale (H-JEPA benchmarks FourRoomDistractors / Visual AntMaze / Push-T / OGBench Cube with released checkpoints; 3 seeds; a one-shot readout baseline in the SilentWAM style; a text-environment extension connecting to deshpande2026mdlmwm).

### Appendices
- A: Laws (Lean, `PlannerLaws.lean`, 0 sorry): optimality of exact-distance rollout selection; cost monotonicity; sentinel semantics.
- B: Harness and bug ledger: data coverage (Push 2 %/0 % → 87 %/28 %; Door 42→6→2→100 %), probe softmax split, roll blocking static→dynamic, KEY-token guard, d0_of KeyError.
- C: Full result tables (all JSON in `results/`).
- D: Reproducibility: seeds, timings, GPU (RTX 3090 24 GB), command lines.

## Evidence Map (claims → corpus + repo)

| Claim | Corpus support (keys) | Repo evidence |
|---|---|---|
| K1 Hidden-state readouts of diffusion WMs exist but are one-shot, no JEPA baseline | zhao2026silentwam, huang2026forewam, ang2026adaptivewam, li2026leanwam, lou2026mwm | `docs/lit/phase3_synthesis.md` Theme 1 |
| K2 Latent-WM success depends on representation geometry | yu2026t2g, hu2026scale, ren2026contentgeometry, kang2026anisotropic, thil2026sdjepa, zhang2026hjepa | Synthesis Theme 2 |
| K3 Generative objective alone → weak readability; auxiliary objectives fix it (images) | yu2024repa, yun2025lsep, hudson2023soda, zheng2025rae, li2025reprdynamics | Synthesis Theme 3 |
| K4 Fidelity ≠ state tracking | luo2026fliptest, qiu2026foresight, li2023othello, hazineh2023linear, brenner2026gridwalkers | Synthesis Theme 4 |
| K5 Discrete diffusion used for plan generation / env. simulation, not imagination control | ye2024ddp, liu2024ddpd, deshpande2026mdlmwm, zhang2023copilot4d, syed2026suave | Synthesis Theme 5 |
| R1 Probe: tokens-only 1.6 %, joint head 100 %; regime 33 % vs 100 % | — (new measurement) | `results/gridworld_hier_mdlm_pred3_*.json`, `gridworld_hier_mdlm_pred_*.json`, `scripts/gridworld_hier_mdlm_pred.py` |
| R2 Planning parity with JEPA at 10 fwd/decision | — | `results/gridworld_hier_mdlm_pred3_{G8,tp35,door4,push2}.json`, `scripts/wm_envs_compare.py` row `pred` |
| R3 Costs 10 / 1500 / 7500 | cohen2024pop (bottleneck framing) | `docs/mdlm_analysis_2026-11-28.md` §9.7–9.8 |
| R4 Push ceiling analysis | yu2026t2g, kang2026anisotropic | `results/gridworld_hier_head_push2v2_roll_pw0.3.json`, `gridworld_hier_jepa_push2v2_*.json` |
| R5 Laws verified | — | `PlannerLaws.lean` (0 sorry) |

## Word Count Summary

| Section | Target (words) |
|---|---|
| 1 Introduction | 600 |
| 2 Related work | 700 |
| 3 Setting | 500 |
| 4 What makes the hidden state a state | 900 |
| 5 Planning from the latent | 1,100 |
| 6 Why Push fails | 500 |
| 7 Limitations | 350 |
| 8 Conclusion | 200 |
| **Main text total** | **4,850** (+ abstract 170, captions ~300 → ~5,300) |
| Appendices A–D | ~2,500 |

## Figure / table plan

- **Figure 1** (page 1): success vs forwards-per-decision, four environments × four methods (from `docs/mdlm_vs_hjepa_envs.pdf` page 1).
- **Figure 2**: regime diagram + probe bars (objective × regime).
- **Table 1**: probe accuracy (objective × regime × environment).
- **Table 2**: success / cost / forwards per decision, all methods and environments.

## Next steps (academic-paper full mode)

1. Full-draft mode section by section from this outline (evidence-map constrained; every citation already verified in `verification.json`).
2. Internal review pass with `academic-paper-reviewer` (three perspectives: methodology, novelty vs SilentWAM/LaLa-World, clarity).
3. Format check against the arXiv/ICLR template; upload of code/results links (pending the user's push approval).
