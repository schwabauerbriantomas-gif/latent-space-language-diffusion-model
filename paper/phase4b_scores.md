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
