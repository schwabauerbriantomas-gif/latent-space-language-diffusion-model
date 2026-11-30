#!/usr/bin/env python3
"""Markdown -> XHTML -> PDF for paper/main.md using PyMuPDF's Story engine (no LaTeX toolchain needed).
Handles exactly what the draft uses: headings, paragraphs, **bold**, *italic*, `code`, pipe tables, '- ' bullets, references.
Output: paper/main.pdf (A4, serif, numbered-free headings as in the markdown)."""
import html, re, sys
from pathlib import Path
import fitz

SRC = Path("paper/main.md"); OUT = Path("paper/main.pdf")
CSS = """
@page { size: a4; margin: 2.2cm 2cm 2.2cm 2cm; }
body { font-family: serif; font-size: 10.5pt; line-height: 1.38; text-align: justify; }
h1 { font-size: 17pt; text-align: center; margin-bottom: 0.2em; }
h2 { font-size: 13pt; margin-top: 1.1em; margin-bottom: 0.3em; text-align: left; }
h3 { font-size: 11pt; margin-top: 0.8em; margin-bottom: 0.2em; text-align: left; }
p { margin-top: 0.25em; margin-bottom: 0.25em; }
table { font-size: 8pt; margin: 0.6em 0; border-top: 1px solid #000; border-bottom: 1px solid #000; }
th { border-bottom: 1px solid #000; text-align: left; font-weight: bold; }
td { padding: 2px 5px; }
li { margin-bottom: 0.15em; }
code { font-family: monospace; font-size: 9pt; }
"""

def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", s)
    return s

def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|[-| ]+\|$", r.strip())]
    out = ["<table>"]
    for k, r in enumerate(cells):
        tag = "th" if k == 0 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)

def convert(md):
    lines = md.split("\n"); out = []; i = 0; para = []
    def flush():
        if para: out.append("<p>" + inline(" ".join(para)) + "</p>"); para.clear()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            flush(); out.append(table(rows)); continue
        if ln.startswith("# "): flush(); out.append(f"<h1>{inline(ln[2:])}</h1>"); i += 1; continue
        if ln.startswith("## "): flush(); out.append(f"<h2>{inline(ln[3:])}</h2>"); i += 1; continue
        if ln.startswith("### "): flush(); out.append(f"<h3>{inline(ln[4:])}</h3>"); i += 1; continue
        if ln.startswith("- "):
            flush(); out.append("<ul>")
            while i < len(lines) and lines[i].startswith("- "): out.append(f"<li>{inline(lines[i][2:])}</li>"); i += 1
            out.append("</ul>"); continue
        if ln.strip() == "": flush(); i += 1; continue
        if re.match(r"^\*Draft v1", ln): i += 1; continue
        para.append(ln.strip()); i += 1
    flush()
    return "".join(out)

def main():
    md = SRC.read_text()
    doc_html = "<html><body>" + convert(md) + "</body></html>"
    Path("paper/main.html").write_text(doc_html)
    story = fitz.Story(html=doc_html, user_css=CSS)
    writer = fitz.DocumentWriter(str(OUT))
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (56, 56, -56, -56)
    more, pages = 1, 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev); writer.end_page(); pages += 1
    writer.close()
    print(f"wrote {OUT}: {pages} pages")

if __name__ == "__main__":
    main()
