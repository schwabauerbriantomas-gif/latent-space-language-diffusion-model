#!/usr/bin/env python3
"""Minimal, deterministic Markdown -> LaTeX (arXiv article) converter for paper/main.md.

Handles exactly what the draft uses: '# ' title, '## ' sections, '### ' subsections, paragraphs, **bold**, *italic*, `code`,
pipe tables (first row header, second row separator), '- ' bullets, and the reference list ('- **Label** `key` — APA. [checks]'),
which becomes thebibliography with the APA string and the verification note in a footnote-free comment. Output: paper/main.tex.
"""
import re
from pathlib import Path

ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
       "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$", "→": r"$\rightarrow$", "≈": r"$\approx$",
       "·": r"$\cdot$", "—": "---", "–": "--", "§": r"\S{}", "’": "'", "“": "``", "”": "''", "±": r"$\pm$", "✓": "yes", "✗": "no"}
UNI = {"ø": '\\"o', "Ø": '\\"O', "ö": '\\"o', "ä": '\\"a', "ü": '\\"u', "é": '\\"e', "á": '\\"a', "í": '\\"i', "ó": '\\"o', "ú": '\\"u', "ñ": '\\"n', "ß": '\\ss{}'}


def tex(s):
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "`":  # code span -> \texttt
            j = s.index("`", i + 1); out.append(r"\texttt{" + "".join(ESC.get(ch, ch) for ch in s[i + 1:j]) + "}"); i = j + 1; continue
        if c == "*" and i + 1 < len(s) and s[i + 1] == "*":
            j = s.index("**", i + 2); out.append(r"\textbf{" + tex(s[i + 2:j]) + "}"); i = j + 2; continue
        if c == "*":
            j = s.index("*", i + 1); out.append(r"\emph{" + tex(s[i + 1:j]) + "}"); i = j + 1; continue
        if c in UNI and c not in ESC: out.append(UNI[c]); i += 1; continue
        out.append(ESC.get(c, c)); i += 1
    return "".join(out)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|[-| ]+\|$", r.strip())]
    n = len(cells[0]); colspec = "l" + "r" * (n - 1)
    if n == 7: colspec = "lllrrrr"
    body = []
    for k, r in enumerate(cells):
        r = r + [""] * (n - len(r))
        body.append(" & ".join(tex(c) for c in r) + r" \\")
        if k == 0: body.append(r"\hline")
    cap = "Planning results" if n == 6 else "Probe results"
    return ("\\begin{table*}[t]\\centering\\footnotesize\n\\begin{tabular}{" + colspec + "}\n\\hline\n" + "\n".join(body) + "\n\\hline\n\\end{tabular}\n"
            "\\caption{" + cap + ". See the text for the full caption.}\n\\end{table*}\n")


def main():
    lines = Path("paper/main.md").read_text().split("\n")
    out = [r"\documentclass[11pt]{article}", r"\usepackage[margin=1in]{geometry}", r"\usepackage{booktabs,amsmath,amssymb,hyperref,url}",
           r"\usepackage{graphicx}", r"\title{" , None, r"}", r"\author{Anonymous}", r"\date{Draft v1, 30 November 2026}", r"\begin{document}", r"\maketitle"]
    title = lines[0][2:].strip() if lines[0].startswith("# ") else "Untitled"
    out[5] = tex(title)
    i = 1; in_refs = False; in_tab = False; tab_rows = []; para = []
    def flush():
        if para:
            out.append(tex(" ".join(para)) + "\n"); para.clear()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("*Draft v1"): i += 1; continue          # italic production note: dropped from the LaTeX
        if ln.startswith("|"):
            tab_rows.append(ln); in_tab = True; i += 1
            if i >= len(lines) or not lines[i].startswith("|"):
                flush(); out.append(table(tab_rows)); tab_rows = []; in_tab = False
            continue
        if ln.startswith("# References") or ln.startswith("## References"):
            flush(); in_refs = True; out.append("\\begin{thebibliography}{99}"); i += 1; continue
        if in_refs:
            m = re.match(r"- \*\*(.+?)\*\* `(\w+)` — (.+?) \[(.+?)\]$", ln.strip())
            if m:
                out.append("\\bibitem{" + m.group(2) + "} " + tex(m.group(3)) + " " + tex("[" + m.group(4) + "]"))
            i += 1; continue
        if ln.startswith("## "):
            flush(); h = ln[3:].strip()
            if h == "Abstract":
                out.append("\\begin{abstract}")
                i += 1
                while i < len(lines) and lines[i].strip() != "": out.append(tex(lines[i].strip())); i += 1
                out.append("\\end{abstract}"); continue
            h = re.sub(r"^\d+\s+", "", h)
            if h.startswith("Appendix") or h == "Acknowledgements": out.append("\\section*{" + tex(h) + "}")
            else: out.append("\\section{" + tex(h) + "}")
            i += 1; continue
        if ln.startswith("### "):
            flush(); out.append("\\subsection{" + tex(ln[4:].strip()) + "}"); i += 1; continue
        if ln.startswith("- "):
            flush(); out.append("\\begin{itemize}"); out.append("\\item " + tex(ln[2:])); 
            i += 1
            while i < len(lines) and lines[i].startswith("- "): out.append("\\item " + tex(lines[i][2:])); i += 1
            out.append("\\end{itemize}"); continue
        if ln.strip() == "":
            flush(); i += 1; continue
        para.append(ln.strip()); i += 1
    flush()
    if in_refs: out.append("\\end{thebibliography}")
    out.append(r"\end{document}")
    Path("paper/main.tex").write_text("\n".join(out))
    print("wrote paper/main.tex:", len("\n".join(out).split()), "tokens;", "bibitems:", sum(1 for o in out if o.startswith("\\bibitem")))


if __name__ == "__main__":
    main()
