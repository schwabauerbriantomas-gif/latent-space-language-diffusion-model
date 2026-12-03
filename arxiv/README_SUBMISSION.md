# arXiv submission package — generated 2026-11-30, revised 2026-12-02

**Paper:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?

## What to upload
`arxiv_submission.tar.gz` (contains `main.tex` only, self-contained: `thebibliography` inline, no figures). Local build with Tectonic 0.17.0 (XeTeX) on 2026-12-02: **15 pages, 0 missing glyphs, 0 overfull boxes, 0 undefined references** (`arxiv/main.pdf` + `main.log` are that build). arXiv recompiles with pdfLaTeX; the preamble is plain `article` + `geometry, booktabs, amsmath, amssymb, array, hyperref, url, xurl, graphicx` (all in TeX Live), so it should match — still check arXiv's own PDF in the preview step.

2026-12-02 change: the internal citation-verification tags (`[arXiv-ID yes · S2 degraded · OpenAlex matched]`, present on all 73 entries) are now stripped by `scripts/paper_arxiv.py`; the bibliography ends at the arXiv ID / venue.

## Fields to paste (also in `submission_metadata.json`)
- **Title:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?
- **Authors:** `Brian Tomas Schwabauer` — ONLY the name (decided 2026-12-02: full name, same as the README BibTeX and ORCID). Leave affiliation empty (arXiv accepts an author with no affiliation; the `(independent researcher; no affiliation)` in older versions was a note, not text to paste). It is identical to `\author{}` in `main.tex`.
- **Abstract:** copy the `abstract` field of `submission_metadata.json`. It is **ASCII only** (1569 chars / 257 words; arXiv's hard limit is 1920 chars and the form rejects any non-ASCII character with *Bad character(s)* — em dashes, `×`, `→` were converted to `---`, `$\times$`, `$\rightarrow$`). Content identical to the PDF abstract.
- **Comments:** 15 pages, 2 tables. Code, result files and the bug ledger are public (GitHub); reference checkpoints retrained from the recorded arguments (three seeds where the retraining disagreed with the tables) are on Hugging Face, and backbones retrain in minutes with the released scripts. Draft v2 after three rounds of internal adversarial review.
- **Primary category:** cs.LG (Machine Learning)
- **Cross-lists:** cs.AI (Artificial Intelligence); cs.CL (Computation and Language)
- **License:** see "License" below. Per version, irrevocable once announced; a later replacement version may carry a different license (arXiv help, *Can I change the license on a work?*).

## Steps
1. arXiv.org → Log in (create the account with your real name; it is the author account; an ORCID in the profile is the persistent identity for an unaffiliated author) → Submit → New submission.
2. Archive: **cs**. Check "I have read the instructions" and confirm the license.
3. Upload the `.tar.gz` (or `main.tex` directly). Wait for the arXiv compile; open the PDF preview and check: title/author block, Tables 1–2, references (73 entries, no trailing tags).
4. Metadata: paste the fields above (ASCII only). Leave "Report number" empty. Institutional affiliation: blank (independent).
5. **Endorsement** (required for a first-time submitter). Start the submission first: arXiv e-mails you an **endorsement request e-mail with a six-character code / link**. Forward that e-mail, as is, to an established arXiv author in the `cs` domain, with a short note and the PDF (see `endorsement_request_draft.md`). The submission stays *on hold* until one positive endorsement is registered — normal, can take days.
   - One endorsement in the `cs` endorsement domain covers cs.LG and the cs.AI / cs.CL cross-lists ("at least one positive endorsement is required per endorsement domain"; cs is one domain).
   - Since **2026-01-21** an institutional e-mail alone no longer qualifies a new author; personal endorsement by an established author is the only path for an independent researcher, and arXiv staff cannot waive it (blog.arxiv.org/2026/01/21/attention-authors-updated-endorsement-policy).
   - Who can endorse: authors of a (not published) number of papers in the domain submitted 3 months–5 years ago; the authoritative check is the link *Which authors of this paper are endorsers?* at the bottom of any arXiv abstract page.
   - Etiquette: do not e-mail many endorsers at once or repeat to the same one; a decline is recorded as a negative vote, silence is an abstention.
6. After endorsement the paper gets a moderator pass and appears with an identifier (next announce cycle, ~weekday evenings UTC).

## Before you press submit (honest checklist)
- Read the abstract once more: every number is a Table 1/2 cell; the Push margin is stated as 32 % vs 28 % (both under greedy scoring).
- The paper is single-author; its tables are single-seed, the limitations section says so, and the three-seed retrainings of the baselines that moved are reported in Appendix D (rolled head in Push/Door, decode in tp35). Section 5 also reports the decode arm's failure analysis (imagined teleports), the one-step reachability mask that removes them and the adaptive horizon / committed execution that cut its cost — tp05 only. Keep the same language in any post or README you write.
- **License (decided 2026-12-02):** `arXiv.org perpetual, non-exclusive license` (default). Per version and irrevocable once announced; a later replacement version may switch to CC BY (the reverse is not possible). CC BY 4.0 would let anyone reuse with attribution.
- **Generative-AI disclosure (arXiv moderation policy):** added 2026-12-02 to the Acknowledgements (arXiv requires authors to report any significant use of text-to-text generative AI, and the author takes full responsibility for the content): "Generative AI language tools (LLM-based agents) were used to draft and revise the text, to run the internal adversarial review rounds, and to generate the tables from the result files; the author designed the study, ran the experiments, verified every number against the result files and takes full responsibility for the content."
- **Categories (confirmed 2026-12-02):** primary cs.LG; cross-lists cs.AI and cs.CL.
