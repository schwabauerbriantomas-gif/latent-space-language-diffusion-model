#!/usr/bin/env python3
"""Assemble paper/main.md from the part files + references, then run the citation-compliance check.

Check (APA 7, author-year): every in-text label 'Surname et al. (2026a)' / 'Surname & X (2026)' / 'Surname (2026)' found in the body
must exist in paper/cite_keys.json values; every reference key must be cited at least once (unused -> warning).
Also counts words per section. Exit code 1 if any in-text citation lacks a reference entry.
"""
import json, re, sys
from pathlib import Path

P = Path("paper")
part1 = (P / "main_part1.md").read_text()
head, intro = part1.split("## 1 Introduction", 1)
intro = "## 1 Introduction" + intro.split("## 2 Related work", 1)[0]   # part1.md still carries the first (untrimmed) draft of Secs. 2-3: drop it
body = head + intro + "\n" + (P / "main_part1b.md").read_text() + "\n" + (P / "main_part2.md").read_text() + "\n" + (P / "main_part3.md").read_text()
refs = (P / "references.md").read_text()
main = body.rstrip() + "\n\n" + refs
(P / "main.md").write_text(main)

labels = json.load(open(P / "cite_keys.json"))
valid = set(labels.values())
# in-text patterns: "Zhao et al., 2026" / "Zhao et al. (2026)" / "Dawid & LeCun, 2023" / "Deshpande, 2026" / "Li et al., 2025"
cits = set()
for m in re.finditer(r"([A-Z][\w\-]+(?: [A-Z][\w\-]+)?(?: et al\.)?(?: & [A-Z][\w\-]+)?), (\d{4}[ab]?)", body):
    cits.add(f"{m.group(1)} ({m.group(2)})")
for m in re.finditer(r"([A-Z][\w\-]+(?: [A-Z][\w\-]+)?(?: et al\.)?(?: & [A-Z][\w\-]+)?) \((\d{4}[ab]?)\)", body):
    cits.add(f"{m.group(1)} ({m.group(2)})")
missing = sorted(c for c in cits if c not in valid and not re.match(r".* (Table|Section|Appendix|Figure|November|Thursday).*", c))
unused = sorted(k for k, v in labels.items() if v not in cits)
# word counts per section
counts = [(len(q.split()), q.split("\n", 1)[0][:48]) for q in re.split(r"\n(?=## )", body)]
def _prose(txt):  # word count excluding table rows (lines starting with '|')
    return len(" ".join(l for l in txt.split("\n") if not l.startswith("|")).split())
main_words = sum(w for w, t in counts if not t.startswith("## Appendix") and "Acknowledgements" not in t and not t.startswith("## Abstract") and not t.startswith("# "))
prose_words = sum(_prose(q) for q in re.split(r"\n(?=## )", body) if not q.startswith("## Appendix") and "Acknowledgements" not in q[:30] and not q.startswith("## Abstract") and not q.startswith("# "))
print("sections:", counts)
print("main-text words (excl. appendices/acknowledgements):", main_words, "| prose only (table rows excluded):", prose_words)
print("in-text labels:", len(cits), "| missing reference entries:", missing)
print("unused references:", unused)
json.dump({"main_words": main_words, "prose_words": prose_words, "sections": counts, "missing": missing, "unused": unused, "n_intext": len(cits)}, open(P / "citation_check.json", "w"), indent=1)
sys.exit(1 if missing else 0)
