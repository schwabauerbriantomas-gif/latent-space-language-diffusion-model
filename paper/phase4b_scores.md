# Phase 4b — Writer paper-visible drafting + self-scoring (academic_paper/writer_full/v1)

## Draft Body

`paper/main.md` (assembled by `scripts/paper_assemble.py` from `main_part1.md` [title, abstract, §1], `main_part1b.md` [§2–3], `main_part2.md` [§4–6], `main_part3.md` [§7–8, appendices] and `references.md`). Numbers: `paper/results_table.json`. Citation check: `paper/citation_check.json` (73 in-text labels, 0 missing entries, 0 unused references).

## Dimension Scores

| Dimension | Priority | Score | Evidence |
|---|---|---|---|
| D1 section_completeness | mandatory | **pass** | All 8 sections + Appendices A–D written; `grep -c "MATERIAL GAP" paper/main.md` = 0. |
| D2 citation_density | mandatory | **pass** | 73 distinct in-text labels, every one with an arXiv-ID-verified reference entry; every own-number traceable to `paper/results_table.json` (`scripts/paper_tables.py` check: 14 planning cells, 16 probe cells, 4 bucket counts, 2 parameter counts present and equal to the JSON). |
| D3 argument_blueprint_fidelity | mandatory | **pass** (with one wording deviation, declared) | F1 and F2 are stated in §1, evidenced in §4–5, qualified in §6–7, restated in §8. Deviation: the outline's F2 said "readable 33 % with one frame vs 100 % with three"; the logs show the 100 % is the probe on the *predictor's output*, not on z_t (z_t stays 16–36 % in all regimes). The draft states the corrected version and says so in §4; the claim is weaker and more precise than planned. |
| D4 total_word_count | high | **pass** | 5,606 words main text (abstract and appendices excluded) vs 5,500 target: +1.9 %. |
| D5 per_section_word_count | high | **warn** (after one revision pass) | §1 687/600 (+15 %, at the bound); §2 991/700 (+42 %); §3 666/500 (+33 %); §4 1,013/900 (+13 %); §5 955/1,100 (−13 %); §6 582/500 (+16 %); §7 473/350 (+35 %); §8 239/200 (+20 %). Revision pass 1 cut §2 from 1,101 → 991, §3 from 759 → 666, §7 from 501 → 473. Remaining overrun is citation-dense gap analysis (§2: 73 references must be placed) and replication detail (§3, §7) that a measurement paper needs; cutting further would remove named nearest priors or disclosures. Escalated to the evaluator rather than resolved by deletion. |
| D6 paragraph_structure | normal | **pass** | Each body paragraph makes one point with its cited source or table cell and links to the paper's question; no list-only sections in the main text. |
| D7 register_consistency | normal | **pass** | Academic English throughout; consistent number formatting (success %, steps, forwards/decision); hedging only where single-seed / gridworld / search-bounded claims require it. |

## Failure Condition Checks

| Condition | Expression | Triggered? | Evidence |
|---|---|---|---|
| F1 | any mandatory dimension scores 'block' | **No** | D1–D3 pass. |
| F4 | any mandatory dimension scores 'warn' | **No** | D1–D3 pass. |
| F2 | any high-priority dimension scores 'block' | **No** | D4 pass, D5 warn. |
| F3 | any high-priority dimension scores 'warn' | **Yes** | D5 warn (per-section overruns in §2, §3, §7). |
| F0 | every mandatory dimension scores 'pass' | **Yes** | D1–D3 pass. |

## Writer Decision

F3 is triggered → `writer_decision = revise_in_phase_4b` was executed once (round 1 revision: §2 −110 words, §3 −93, §7 −28). D5 remains `warn` after the revision; no mandatory dimension is below pass, so no escalation tag is required. The draft is handed to Phase 5a (citation compliance) with D5 flagged for the evaluator: the per-section reallocation (§2 and §3 larger, §5 smaller than planned) is a declared deviation, not an unresolved gap.

## Round 2 (after Phase 6b: evaluator `request_revision`, D3 block + D2/D1/D4/D5 warn)

All 17 findings of `paper/phase6b_review.md` addressed; several had already been caught by the independent claims audit (`docs/paper_audit_2026-11-30.md`, commit `451a60d`):

| Finding | Fix |
|---|---|
| 1 [block] Abstract "1.6 % after a latent predictor" | Rewritten: probe on z_t 1.6 %, after P 31 %, held-out 21–29 %; "16–36 % in every regime" → "never exceeds 35.9 %"; §1 scoped to 15.6–35.9 % (3-frame) / 6.2–32.8 % (1-frame). |
| 2 provenance at claim site | §1 (i) now carries 30 queries / 188 records / 75 sources / 30 Nov 2026. |
| 3 forward counts derived | §3: 125×3×5 + 375×3×5 = 7,500; (125+375)×3 = 1,500; 1+3+6 = 10; repeated in Appendix D. |
| 4 budget / path weight / beam justified | §3 Protocol: budget ≥ 2× longest optimal path; w and beam inherited unchanged for every method; 5³ lookahead + 375 extensions. |
| 5 hyperparameters | Appendix D "Optimisers and schedules" (AdamW 3e-4, wd, batch 64×9 frames, 3,000/6,000 steps, probe 3e-3, EMA 0.99, VICReg, decay schedule). |
| 6 gridworld scale engaged | §7 new paragraph: capacity/compression is what 8×8 cannot test. |
| 7 table coverage overstated | §4 sentence corrected. |
| 8 "Roll" missing from Conclusion | §8 now answers the three-way question explicitly. |
| 9 331-word paragraph | Split into "Remedies and independent checks". |
| 10 dangling figure | Appendix C sentence now points to `docs/mdlm_vs_hjepa_envs.pdf`. |
| 11 "1.3 %" source | Cited to the per-step traces (`GWH_TRACE=1`, Appendix B). |
| 12–17 format nits | "100.0 %" → "100 %"; "~750×" → "750×"; MDLM defined once; JEPA/BFS expanded at first use; "exactly" removed; "under expected-cost scoring" added; same-set statement updated (tp05 row closed by re-evaluation, audit A7). |
| 13 reference rendering | `APA_OVERRIDES` in `scripts/paper_refs.py`: "Xiang, K., & Liu, Q.", "Casado Noguerales, R."; list sorted by label surname. |

Scores after round 2: D1 pass · D2 pass · D3 pass (declared deviation on F2 wording carried from round 1) · D4 **pass** — 5,785 words prose (table rows excluded; 6,189 with table rows, +12.5 %), declared · D5 warn (per-section overruns in §2/§3/§7 remain, declared) · D6 pass · D7 pass. Failure conditions: F3 only (D5). Writer decision: hand to evaluator round 2.

## Round 3 (after evaluator round 2: request_revision, D3 warn + D5 warn; D1/D2/D4 pass; 15/17 round-1 findings resolved)

Findings 18–24 and the two partials (11, 12) addressed. **One measured correction:** the unsourced "1.3 %" (§6) was re-measured with a persisted per-step trace (`results/trace_latent_pred_push.log`, 7,131 imagined frames): the block sits in the wrong cell in 9.9 % of imagined frames overall (0.5 / 6.8 / 22.3 % by horizon); the paper now reports that table with the file as source (audit A8). The tokens-only 1-frame planning numbers (38–47 %) are now a Table 2 row backed by a same-set re-evaluation (`gridworld_hier_E3s1_latent_v2set.json`). Retrain and sampler figures cite their log files; the earlier-set JEPA / rolled-head values cite their file families. Forward-count wording fixed in the Table 2 caption and in the decode sentence (refinement passes condition on sampled tokens — no separate re-encoding pass); §4 direction slip ("no better than"); §8 characterisations tightened to the reported numbers (31.2 % / 57.8 %; "only readout that must generate"; "up to 22 and 19 points"); "all four configuration sets (three environments)"; 31.2 % everywhere; header 73 entries; `seeds_set` label in results_table.json; JEPA encoder architecture and parameter count stated (same 4-layer width-128 transformer, 955,648, random init); §5 lead sentence before Table 2.

Mechanical check (`scripts/paper_round2_check.py`, 41 checks incl. findings 18–24): 41/41 pass. Words: prose 5,955 (+8.3 %), 6,384 with table rows; longest main-text paragraph 240. Scores: D1 pass · D2 pass · D3 pass · D4 pass (declared) · D5 warn (per-section overruns) · D6 pass · D7 pass. Writer decision: hand to evaluator round 3 (final).

## Round 3 — evaluator verdict and final polish

Evaluator round 3 (`paper/phase6b_review_round3.md`): **accept_with_dissent_note** — D1 pass · D2 pass · D3 pass · D4 pass · D5 warn (F4 only). All nine round-2 findings resolved; the trace figures recounted line by line by the evaluator (7,131 frames; 0.5/6.8/22.3 %; 0/2.1/10.2 %; p 0.94 → 0.71) with exact agreement.

Polish applied after the verdict (findings 25–28): one format for held-out-imagination accuracies — percentages everywhere (Table 1 cells, §5 "82–99.7 %", "89.0 % versus 84.9 %"); probabilities p(true cell) in §6 stay fractions; Appendix A Push bound stated per planner (latent predictor ≥ 97.9 %, JEPA ≥ 96.1 %); "sharper" hedged as "plausibly sharper"; wall-clock figures cite the ledger. Header → "Draft v2 … evaluator rounds 1–3: accept_with_dissent_note". Mechanical check 45/45. Final: prose 5,961 words (+8.4 %), longest main-text paragraph 240. Writer decision: **closed for author review**; push and release pending the author's explicit OK.
