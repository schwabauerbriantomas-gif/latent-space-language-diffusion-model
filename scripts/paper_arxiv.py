#!/usr/bin/env python3
"""Build arxiv/main.tex from paper/main.tex for arXiv submission: named author, dated v2, the internal
pipeline note replaced by the code/model URLs. Everything else is byte-identical to paper/main.tex."""
import re
from pathlib import Path
s = Path("paper/main.tex").read_text()
assert s.count("\\author{Anonymous}") == 1 and s.count("\\date{Draft v1, 30 November 2026}") == 1
s = s.replace("\\author{Anonymous}", "\\author{Brian Tomas Schwabauer}")
s = s.replace("\\date{Draft v1, 30 November 2026}", "\\date{Draft v2, 2 December 2026}")
# drop the internal draft note (first \emph{Draft ...} paragraph) and put the artifact URLs in its place
urls = ("\\noindent\\small Code, checkpoints, results and the bug ledger:\\par\\noindent\\small\\url{https://github.com/schwabauerbriantomas-gif/latent-space-language-diffusion-model};\\par"
        "\\noindent\\small model card: \\url{https://huggingface.co/brianschwabauer/latent-space-language-diffusion-model}.\\par\\medskip\n")
m = re.search(r"\\emph\{Draft v2 .*?\}\n", s, re.S)            # internal pipeline note, if the converter left it
if m: s = s[:m.start()] + urls + s[m.end():]
else:
    assert s.count("\\maketitle\n") == 1; s = s.replace("\\maketitle\n", "\\maketitle\n" + urls)
assert "academic-paper" not in s and "Anonymous" not in s
# strip the citation-verification tags that scripts/paper_refs.py writes into references.md
# ("[arXiv-ID yes $\cdot$ S2 degraded $\cdot$ OpenAlex matched]"): internal provenance, meaningless to a reader.
tags = re.findall(r" \[arXiv-ID [^\]]*\]", s)
s = re.sub(r" \[arXiv-ID [^\]]*\]", "", s)
assert "[arXiv-ID" not in s
Path("arxiv").mkdir(exist_ok=True); Path("arxiv/main.tex").write_text(s)
print("wrote arxiv/main.tex", len(s), "chars;", len(tags), "verification tags removed")
