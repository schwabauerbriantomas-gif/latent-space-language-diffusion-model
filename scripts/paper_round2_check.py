#!/usr/bin/env python3
"""Mechanical closure check of the round-1 evaluator findings (paper/phase6b_review.md) against paper/main.md,
plus the (a)-(g) verifications requested for round 2 and a number spot-check against paper/results_table.json.
This is a string-level verification of fixes written by the writer (NOT an independent review). Exit 1 if any check fails.
"""
import json, re, sys
from pathlib import Path

P = Path("paper"); s = (P / "main.md").read_text(); T = json.load(open(P / "results_table.json")); C = json.load(open(P / "citation_check.json"))
def sec(n):
    m = re.search(rf"\n## {n} (.*?)(?=\n## |\Z)", s, re.S); return m.group(1) if m else ""
body = s.split("# References", 1)[0].split("## Acknowledgements", 1)[0]   # main text only: appendices excluded from the paragraph rule
appD = s.split("## Appendix D", 1)[1].split("# References", 1)[0] if "## Appendix D" in s else ""
paras = [p for p in re.split(r"\n\n", body.split("## 1 Introduction", 1)[1]) if p.strip() and not p.startswith("|") and not p.startswith("#") and not p.startswith("**Table")]   # abstract exempt (single paragraph by convention)
longest = max(paras, key=lambda p: len(p.split()))
d05 = T["planning"]["decode"]["fourroom"]
checks = [
 ("1 Abstract numbers", "reads 1.6 %" in s and "only 31.2 %" in s and "never exceeds 35.9 %" in s and "1.6 % cell accuracy after a latent predictor" not in s and "16–36 % in every regime" not in s),
 ("2 provenance at claim site", "30 arXiv queries" in sec(1) and "30 November 2026" in sec(1)),
 ("3 forward counts derived", "125 × 3 × 5 + 375 × 3 × 5 = 7,500" in sec(3) and "(125 + 375) × 3 = 1,500" in sec(3) and "1 + 3 + 6 = 10" in sec(3)),
 ("4 budget / w / beam justified", "at least twice the longest optimal path" in sec(3) and "inherited unchanged from the H-JEPA harness" in sec(3) and "5³ lookahead" in sec(3)),
 ("5 hyperparameters (App. D)", "AdamW, learning rate 3e-4" in appD and "EMA target 0.99" in appD and "batch 64" in appD and "3,000 steps for the tokens-only backbones and 6,000" in appD),
 ("6 gridworld scale engaged", "What gridworld scale limits" in sec(7) and "compress" in sec(7)),
 ("7 table coverage sentence", "both backbones in both regimes in FourRoom" in sec(4) and "three (backbone, regime) combinations" not in s),
 ("8 Roll arm in Conclusion", "the rolled head is the answer" in sec(8) and "the only readout that must generate" in sec(8) and "predicting in latent space is the answer" in sec(8)),
 ("9 paragraph length", len(longest.split()) <= 250 and "**Remedies and independent checks.**" in sec(2)),
 ("10 dangling figure", "The comparison figure is produced by" not in s),
 ("11 block-misplacement sourced (trace file)", not re.search(r"(?<![\d.])1\.3 %", s) and "0.5 %, 6.8 % and 22.3 %" in s and "results/trace_latent_pred_push.log" in s and abs(T["trace_latent_pred_push_greedy"]["block_acc"] - (1 - 0.099)) < 0.001),
 ("18a tokens-only planning row in Table 2", "| 47 % · 17.7 / 38 % · 18.6 |" in s and f"{T['planning']['tokens_only_1frame']['fourroom']['argmax']['succ']:.0f} % · {T['planning']['tokens_only_1frame']['fourroom']['argmax']['steps']:.1f}" in s),
 ("18b retrain/sampler sources cited", "gridworld_hier_E3_seed0_A.log" in s and "gridworld_hier_E3_seed*.log" in s and T["retrain_ledger_E3_recipe"]["ctx4_means"]["seed0_A"] == 0.890),
 ("18c earlier-set JEPA/rolled-head files named", "gridworld_hier_jepa_*pw.json" in s and "gridworld_hier_G8*_roll_pw0.3*.json" in s),
 ("19 forward-count wording", "network forwards: backbone passes for decode and the rolled head, one encoder plus nine predictor passes" in s and "so re-encoding needs no separate pass" in s),
 ("20 direction slip", "no better than the 1-frame one" in s and "barely better" not in s),
 ("21 Sec. 8 looseness", "(31.2 % / 57.8 % after the predictor)" in s and "tens of points" not in s and "the only readout that must generate" in s and "up to 22 and 19 points" in s),
 ("22 terminology/precision", "all four configuration sets (three environments)" in s and "74 entries" not in s and "only 31.2 %" in s and "seeds_set" in T["planning"]["decode"]["fourroom"]),
 ("23 JEPA encoder specified", "(955,648 parameters), initialised at random" in s),
 ("25 one format for imagination accuracies", not re.search(r"(?<![\d.%])[01]\.\d{3}(?!\d)(?! %)", s.split("## 6 ")[1].split("## 6 ")[0].split("## Appendix")[0]) and "82–99.7 %" in s and "89.0 % versus 84.9 %" in s and "100.0 %" not in s),
 ("26 App. A Push bound per planner", "the JEPA planner's ≥ 96.1 %" in s),
 ("27 'sharper' hedged", "plausibly sharper than a probe's" in s and "so its cell softmax is sharper" not in s),
 ("28 wall-clock ledger cited", "(ledger: `docs/mdlm_analysis_2026-11-28.md`)" in s),
 ("24 Sec. 5 lead sentence", sec(5).split("\n\n", 1)[1].startswith("Table 2 plans with that configuration")),
 ("12 format nits", "100.0 %" not in s and "~750" not in s and s.lower().count("masked diffusion language models (mdlms)") == 1 and "(MDLM) over gridworld" not in s),
 ("13 APA overrides", "Xiang, K., & Liu, Q." in s and "Casado Noguerales, R." in s),
 ("14 acronyms expanded", "Joint-Embedding Predictive Architecture (JEPA)" in sec(1) and "breadth-first search (BFS)" in sec(1)),
 ("15 'exactly' removed", "ceiling exactly" not in s),
 ("16 scoring rule / set identity in Abstract", "expected-cost scoring" in s.split("## 1 Introduction")[0] and "identical configuration sets" in s.split("## 1 Introduction")[0]),
 ("17 z_t range", "15.6–35.9 %" in sec(4) and "15.6–29.7 %" not in s),
 ("a Abstract vs Table 1", "| tokens-only | 3-frame | FourRoom tp05 | 1.6 % | 31.2 %" in s and "29.1 % · 25.0 % · 27.1 % · 21.3 %" in s),
 ("f tp05 decode cell same-set", f"{d05['succ']:.0f} % · {d05['steps']:.1f}" in s and "[seeds 1–2, earlier set: 67–83 % · 11.3]" in s and d05["seeds_other_set"] == [67.0, 83.0]),
 ("g citations resolve", C["missing"] == [] and C["unused"] == []),
]
M = T["planning"]; nums = {
 "decode tp35": (M["decode"]["tp35"]["succ"], M["decode"]["tp35"]["steps"]), "decode push": (M["decode"]["push"]["succ"], M["decode"]["push"]["steps"]), "decode door": (M["decode"]["door"]["succ"], M["decode"]["door"]["steps"]),
 "head push": (M["roll_head"]["push"]["succ"], M["roll_head"]["push"]["steps"]), "head door": (M["roll_head"]["door"]["succ"], M["roll_head"]["door"]["steps"]), "head tp05 (same-set)": (M["roll_head"]["fourroom"]["succ"], M["roll_head"]["fourroom"]["steps"]),
 "jepa tp05 (same-set)": (M["jepa"]["fourroom"]["argmax"]["succ"], M["jepa"]["fourroom"]["argmax"]["steps"]), "jepa push argmax": (M["jepa"]["push"]["argmax"]["succ"], M["jepa"]["push"]["argmax"]["steps"]), "jepa door": (M["jepa"]["door"]["succ"], M["jepa"]["door"]["steps"]),
 "pred push argmax": (M["latent_pred"]["push"]["argmax"]["succ"], M["latent_pred"]["push"]["argmax"]["steps"]), "pred door greedy": (M["latent_pred"]["door"]["argmax"]["succ"], M["latent_pred"]["door"]["argmax"]["steps"]), "pred tp35 greedy": (M["latent_pred"]["tp35"]["argmax"]["succ"], M["latent_pred"]["tp35"]["argmax"]["steps"]),
}
for k, (a, b) in nums.items(): checks.append((f"num {k}", f"{a:.0f} %" in s and f"{b:.1f}" in s))
rows = "\n".join(f"| {i+1} | {n} | {'✓' if ok else '✗'} |" for i, (n, ok) in enumerate(checks))
fails = [n for n, ok in checks if not ok]
doc = f"""# Phase 6b round 2 — mechanical closure check (writer-side, NOT independent)

Generated by `scripts/paper_round2_check.py` from `paper/main.md`, `paper/results_table.json`, `paper/citation_check.json`.
Each row verifies, at string level, that a round-1 finding (`paper/phase6b_review.md`) is fixed or that a requested round-2 verification holds.
The independent evaluator round 2 is a separate artifact (`paper/phase6b_review_round2.md`) when it exists.

| # | Check | OK |
|---|---|---|
{rows}

Longest main-text paragraph: {len(longest.split())} words. Main-text words: prose {C.get('prose_words')} (table rows excluded), {C['main_words']} with table rows. Failures: {fails if fails else 'none'}.
"""
(P / "phase6b_round2_mechanical_check.md").write_text(doc); print(doc); sys.exit(1 if fails else 0)
