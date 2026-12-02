# arXiv submission package — generated 2026-11-30, revised 2026-12-02

**Paper:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?

## What to upload
`arxiv_submission.tar.gz` (contains `main.tex` only, self-contained: `thebibliography` inline, no figures). Local build with Tectonic 0.17.0 (XeTeX) on 2026-12-02: **15 pages, 0 missing glyphs, 0 overfull boxes, 0 undefined references** (`arxiv/main.pdf` + `main.log` are that build). arXiv recompiles with pdfLaTeX; the preamble is plain `article` + `geometry, booktabs, amsmath, amssymb, array, hyperref, url, xurl, graphicx` (all in TeX Live), so it should match — still check arXiv's own PDF in the preview step.

2026-12-02 change: the internal citation-verification tags (`[arXiv-ID yes · S2 degraded · OpenAlex matched]`, present on all 73 entries) are now stripped by `scripts/paper_arxiv.py`; the bibliography ends at the arXiv ID / venue.

## Fields to paste (also in `submission_metadata.json`)
- **Title:** Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?
- **Authors:** `Brian Schwabauer` — ONLY the name. Leave affiliation empty (arXiv accepts an author with no affiliation; the `(independent researcher; no affiliation)` in older versions was a note, not text to paste). Decide the exact form *before* submitting: `Brian Schwabauer` (as in `main.tex`) or `Brian Tomas Schwabauer` (as in the README BibTeX). Author metadata is permanent; the name must match the PDF.
- **Abstract:** copy the `abstract` field of `submission_metadata.json`. It is **ASCII only** (1569 chars / 257 words; arXiv's hard limit is 1920 chars and the form rejects any non-ASCII character with *Bad character(s)* — em dashes, `×`, `→` were converted to `---`, `$\times$`, `$\rightarrow$`). Content identical to the PDF abstract.
- **Comments:** 15 pages, 2 tables. Code, checkpoints, results and a bug ledger are public (GitHub); model card on Hugging Face. Draft v2 after three rounds of internal adversarial review.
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
- The paper is single-author and single-seed; the limitations section says so. Keep the same language in any post or README you write.
- **License:** `arXiv.org perpetual, non-exclusive license` (default) grants arXiv the right to distribute and limits reuse by others; `CC BY 4.0` lets anyone reuse with attribution (most ML preprints with public code choose it). Both are irrevocable for that version; a replacement can switch from the default to CC BY later, but a CC BY version cannot be un-licensed.
- **Generative-AI disclosure (arXiv moderation policy):** arXiv requires authors to *report any significant use of text-to-text generative AI* in preparing the work, and the author takes full responsibility for the content. The current Acknowledgements mention only the hardware and the H-JEPA reimplementation; decide whether to add one sentence stating how AI tools were used (drafting/review rounds/tables) before submitting — this is an author statement, so it is Brian's call, not the pipeline's.
