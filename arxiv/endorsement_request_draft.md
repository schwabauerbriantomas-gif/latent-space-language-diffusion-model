# Endorsement request — whom to ask and what to send (draft)

**How it works.** arXiv e-mailed you a message with the endorsement code. Forward *that e-mail as is* (it carries the code and the endorsement link) to the endorser, with a short note. The endorser logs in to arXiv, clicks the link, confirms that the submission is appropriate for cs.LG — nothing more: endorsement attests *appropriateness for the category*, not quality. One endorsement is enough; you can ask several people in parallel; a refusal has no cost.

**Who qualifies.** Someone who authored an arXiv-determined number of papers in the `cs` endorsement domain between 3 months and 5 years ago (arXiv does not publish the threshold). On any arXiv abstract page, the link "Which authors of this paper are endorsers?" (bottom) lists exactly who. Prefer someone connected to you (colleague, collaborator, someone you exchanged issues/PRs with); otherwise, an author whose work you build on.

**Policy since 2026-01-21:** an institutional e-mail alone no longer qualifies a new submitter; personal endorsement by an established author in the domain is the only path for an independent researcher, and arXiv staff cannot waive it (blog.arxiv.org/2026/01/21/attention-authors-updated-endorsement-policy). One positive endorsement per endorsement domain; `cs` is one domain, so it covers the cs.LG primary and the cs.AI/cs.CL cross-lists.

## Candidates from your own reference list (closest priors — check who can endorse on each abstract page)

| Paper (cited in yours) | arXiv | Why them |
|---|---|---|
| H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning — Zhang, Terver, Rabbat, LeCun, Balestriero | arxiv.org/abs/2610.06805 | Your harness reimplements their recipe; your paper is the discrete-token counterpart. Ask a first author (Zhang / Terver), not LeCun or Balestriero. |
| SilentWAM: Planning in the Masked State of a Diffusion World Model — Zhao, Sun, Wang, Ma, Zhang, Lu | arxiv.org/abs/2611.29125 | Nearest prior (masked state of a diffusion world model for planning). Very recent — check that the authors qualify. |
| Simple and Effective Masked Diffusion Language Models — Sahoo, Arriola, Schiff, Gokaslan, Marroquin, Chiu, Rush, Kuleshov | arxiv.org/abs/2406.07524 | The MDLM line your model comes from; Rush and Kuleshov certainly qualify. |
| No Alignment Needed for Generation (LSEP) — Yun, Alçalar, Akçakaya | arxiv.org/abs/2509.21565 | Your §4 frames the joint head as the discrete-token counterpart of LSEP. |
| LaLa-World — Song, Gu, Park, Nam, Maes, Heo, Han, Yun | arxiv.org/abs/2610.27851 | You position against their video-generation baseline. |

Also check your own network first: anyone you have worked with in AgTech with an arXiv record, or maintainers of repositories you contributed to (PRs/issues) — arXiv explicitly prefers endorsers "connected with you".

## Draft note (English) — send with the forwarded arXiv e-mail

Subject: arXiv endorsement request (cs.LG) — MDLM as a world model, discrete counterpart of H-JEPA

Dear Prof. [Name],

I am an independent researcher (industry background, precision agriculture) and I would like to ask whether you would be willing to endorse my arXiv submission to cs.LG. Endorsement only attests that the work is appropriate for the category; the paper is attached and is fully reproducible from the public repository below.

Title: *Reading a Masked Diffusion Language Model as a World Model: Decode, Roll, or Predict in Latent Space?*

In one paragraph: I train a 0.96M-parameter MDLM as an action-conditioned world model over 8×8 gridworlds (FourRoom with distractors, Push, Door) and compare, on the same backbone and with the same H-JEPA-style two-level planner, three ways to read it — decoding observations, a rolled prediction head, and a JEPA-style latent predictor on the frozen backbone — against a JEPA world model trained from scratch. The latent predictor matches JEPA in every configuration set at 10 forwards per decision (750× fewer than decoding) and inherits its ceiling in Push; a linear probe shows that the tokens-only objective leaves the agent's state unrecoverable from the hidden state (1.6 % / 31.2 % after a latent predictor), while a joint state-prediction head and the visible-history-plus-masked-future regime make the predictor's output readable (100 %). The contribution is a controlled measurement, not a method: small gridworlds, single seed, every number generated from result files by a script, planner selection laws verified in Lean, and a bug ledger. The draft went through three rounds of internal adversarial review; the abstract and the tables were checked number by number against the result files.

Preprint: [attach arxiv/main.pdf] · Code, result files and the bug ledger: https://github.com/schwabauerbriantomas-gif/latent-space-language-diffusion-model (checkpoints are not distributed; every backbone retrains in minutes with the released scripts) · Model card: https://huggingface.co/brianschwabauer/latent-space-language-diffusion-model

I am forwarding arXiv's endorsement e-mail with the code. If you prefer not to endorse, I completely understand — a one-line reply is enough.

Best regards,
Brian Schwabauer
[your affiliation / city, if you want]

## Notas

- El código de endorsement viaja en el e-mail de arXiv que reenviás; **no** lo pegues en el repo ni en mensaje público.
- Si el endorser es de Argentina/latinoamérica, escribí en español el mismo contenido — no cambia nada para arXiv.
- **Etiqueta oficial (info.arxiv.org/help/endorsement.html):** está mal visto "escribirle a gran cantidad de endorsers de una vez" o "reiterarle al mismo endorser". Mandá como máximo 2–3 notas *personalizadas* (cada una con el paper del destinatario mencionado), escalonadas; si no responden en ~1–2 semanas, recién ahí seguís con la lista.
- Un "no" **no es neutro**: si el endorser declina en el formulario, queda como voto negativo; si no hace nada, es abstención. Por eso, elegí gente con motivo real para decir que sí, y en la nota dejá explícito "si preferís no hacerlo, no hace falta que respondas".
- Un endorsement en cs.LG cubre todo el dominio cs (los cross-list cs.AI/cs.CL no necesitan otro).
- El endorser debe poder ver el paper (no es peer review: verifica que es apropiado para el área y que el autor conoce el campo). Por eso la nota nombra los papers previos y adjunta el PDF.
- ORCID: creáte uno (gratis, 5 min, ORCID.org) y ponelo en la nota y en los metadatos de arXiv: te da una identidad de autor persistente sin institución — exactamente tu caso.
- Mientras esperás, la submission queda "On hold" en tu cuenta de arXiv; no la canceles.
