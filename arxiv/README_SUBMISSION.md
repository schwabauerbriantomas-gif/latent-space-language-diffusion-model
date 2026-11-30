# arXiv submission package — generated 2026-11-30

**Paper:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?

## What to upload
`arxiv_submission.tar.gz` (contains `main.tex`, self-contained: `thebibliography` inline, no figures). Compiled locally with Tectonic 0.17 (XeTeX): 15 pages, 0 missing glyphs, worst overfull box 2.7 pt (`arxiv/main.pdf` is that local build — arXiv recompiles with pdfLaTeX on their side; the preamble is plain `article` + `geometry, booktabs, amsmath, amssymb, array, hyperref, url` so it should match).

## Fields to paste (also in `submission_metadata.json`)
- **Title:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?
- **Author:** Brian Schwabauer (independent researcher; no affiliation)  ← adjust the exact form you want on the record (middle name/initial?)
- **Abstract:** see `submission_metadata.json` (plain text, 257 words).
- **Comments:** 15 pages, 2 tables. Code, checkpoints, results and a bug ledger are public (GitHub); model card on Hugging Face. Draft v2 after three rounds of internal adversarial review.
- **Primary category:** cs.LG (Machine Learning)
- **Cross-lists:** cs.AI (Artificial Intelligence); cs.CL (Computation and Language)
- **License:** arXiv.org perpetual, non-exclusive license (default) — or CC BY 4.0 if you want reuse with attribution

## Steps
1. arXiv.org → Log in (create the account with your real name; it is the author account) → Submit → New submission.
2. Archive: **cs**. Check "I have read the instructions" and confirm the license.
3. Upload the `.tar.gz` (or `main.tex` directly). Wait for the arXiv compile; open the PDF preview and check: title/author block, Tables 1–2 (pages 5–6), references (73 entries).
4. Metadata: paste the fields above. Leave "Report number" empty. Institutional affiliation: blank (independent).
5. **Endorsement:** cs.LG requires an endorsement for a first-time submitter. arXiv shows an endorsement code on the submission page; send it to a researcher who has authored in cs.LG (e.g., authors of the H-JEPA / MDLM lines you cite, or a local contact). Submission goes to "on hold" until the endorsement is registered — that is normal and can take days.
6. After endorsement the paper gets a moderator pass and appears with an identifier (next announce cycle, ~weekday evenings UTC).

## Before you press submit (honest checklist)
- Read the abstract once more: every number is a Table 1/2 cell; the Push margin is stated as 32 % vs 28 % (both under greedy scoring).
- The paper is single-author and single-seed; the limitations section says so. Keep the same language in any post or README you write.
- Decide the license (default perpetual vs CC BY). CC BY is friendlier for reuse; the default is fine.
