#!/usr/bin/env python3
"""Literature harvest for the related-work review (deep-research lit-review, Phase 2).

Reproducible search: arXiv API (export.arxiv.org, 1 req / 3 s per ToU) over a fixed list of
(theme, query) pairs + a fixed list of arXiv IDs already known from the working session.
Writes docs/lit/raw/*.json (one per query, raw Atom entries projected) and docs/lit/candidates.json
(deduplicated by arXiv id).  Verification against Semantic Scholar / OpenAlex / Crossref is a
separate step (scripts/lit_verify.py).

Usage: python scripts/lit_harvest.py [--max 20] [--out docs/lit]
"""
import argparse, json, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path

ATOM = "{http://www.w3.org/2005/Atom}"
ARX = "{http://arxiv.org/schemas/atom}"
API = "http://export.arxiv.org/api/query"

# (theme, arXiv search_query) -- fixed at search time; do not edit retroactively without a new run id.
QUERIES = [
    ("T1_token_wm", 'all:"world model" AND all:transformer AND all:discrete AND all:tokens AND all:imagination'),
    ("T1_token_wm", 'all:"token-based world model" OR all:"token-based world models"'),
    ("T1_token_wm", 'all:"world model" AND all:MaskGIT AND all:reinforcement'),
    ("T1_token_wm", 'all:"world model" AND all:"parallel" AND all:"observation prediction" AND all:token'),
    ("T2_hidden_state_planning", 'all:"world model" AND all:diffusion AND all:"hidden states" AND all:planning AND all:decoding'),
    ("T2_hidden_state_planning", 'all:"world-action model" AND all:hidden AND all:policy AND all:video'),
    ("T2_hidden_state_planning", 'all:"world model" AND all:diffusion AND all:masked AND all:"future frames" AND all:planning'),
    ("T2_hidden_state_planning", 'all:"video world model" AND all:"frozen" AND all:encoder AND all:latent AND all:planning AND all:action'),
    ("T2_hidden_state_planning", 'all:"discrete diffusion" AND all:"world model" AND all:driving'),
    ("T2_hidden_state_planning", 'all:"diffusion world model" AND all:policy AND all:"without decoding"'),
    ("T3_jepa", 'all:JEPA AND all:"world model" AND all:planning AND all:latent'),
    ("T3_jepa", 'all:"latent world model" AND all:"generative world model" AND all:planning AND all:comparison'),
    ("T3_jepa", 'all:JEPA AND all:planning AND all:collapse AND all:representation'),
    ("T3_jepa", 'all:"joint embedding predictive" AND all:"world model" AND all:hierarchical'),
    ("T3_jepa", 'all:"pre-trained" AND all:"visual features" AND all:"world model" AND all:"zero-shot planning"'),
    ("T4_diffusion_representations", 'all:diffusion AND all:"representation learning" AND all:"linear probe" AND all:"hidden"'),
    ("T4_diffusion_representations", 'all:diffusion AND all:"linearly separable" AND all:probe AND all:training AND all:representations'),
    ("T4_diffusion_representations", 'all:diffusion AND all:"representation alignment" AND all:transformer AND all:generative'),
    ("T4_diffusion_representations", 'all:"masked diffusion" AND all:representation AND all:language AND all:hidden'),
    ("T4_diffusion_representations", 'all:diffusion AND all:"representation dynamics" AND all:features AND all:timestep'),
    ("T4_diffusion_representations", 'all:"diffusion model" AND all:"representation learner" AND all:"self-supervised"'),
    ("T5_emergent_world_rep", 'all:"world model" AND all:"language model" AND all:probe AND all:board AND all:linear'),
    ("T5_emergent_world_rep", 'all:"emergent world representations" OR all:"linear latent world models"'),
    ("T5_emergent_world_rep", 'all:"masked diffusion" AND all:"world model" AND all:text AND all:agent'),
    ("T5_emergent_world_rep", 'all:"discrete diffusion" AND all:planning AND all:"language model" AND all:tokens'),
    ("T5_emergent_world_rep", 'all:"language models" AND all:"world models" AND all:probing AND all:state'),
    ("T6_mdlm_foundations", 'all:"masked diffusion" AND all:"language models" AND all:masking AND all:simplified'),
    ("T6_mdlm_foundations", 'all:"discrete diffusion" AND all:"ratio matching" OR all:"score entropy"'),
    ("T6_mdlm_foundations", 'all:"diffusion forcing" OR all:"masked diffusion" AND all:autoregressive AND all:"full-sequence"'),
    ("T6_mdlm_foundations", 'all:"masked diffusion" AND all:language AND all:survey'),
]
KNOWN_IDS = {  # arXiv ids surfaced in the working session; fetched by id_list (title cross-check later)
    "2611.29125", "2608.11605", "2604.19683", "2607.16204", "2610.06805", "2610.27851", "2512.24497",
    "2608.16287", "2610.26179", "2611.05847", "2509.21565", "2411.04983", "2507.19468", "2610.23984",
    "2608.06799", "2410.14157", "2402.05643", "2406.07524", "2406.07524", "2410.06940", "2406.17688",
    "2210.13382", "2310.07582", "2309.12288", "2306.16948", "2402.05643",
}


def fetch(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa
            print(f"  retry {k+1} after error: {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    return None


def parse_atom(xml_bytes, theme, query):
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.findall(ATOM + "entry"):
        g = lambda t: (e.find(t).text or "").strip() if e.find(t) is not None else ""
        out.append({
            "theme": theme, "query": query,
            "arxiv_id": g(ATOM + "id").rsplit("/", 1)[-1],
            "title": " ".join(g(ATOM + "title").split()),
            "published": g(ATOM + "published")[:10],
            "authors": [a.find(ATOM + "name").text for a in e.findall(ATOM + "author")],
            "abstract": " ".join(g(ATOM + "summary").split()),
            "comment": g(ARX + "comment"), "journal_ref": g(ARX + "journal_ref"),
            "doi": g(ARX + "doi"),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--out", default="docs/lit")
    a = ap.parse_args()
    out = Path(a.out); (out / "raw").mkdir(parents=True, exist_ok=True)
    log = []
    allentries = {}
    # 1) known ids, one request (id_list accepts comma-separated)
    url = f"{API}?id_list={','.join(sorted(KNOWN_IDS))}&max_results={len(KNOWN_IDS)}"
    print("known ids:", url)
    ents = parse_atom(fetch(url), "KNOWN", "id_list") or []
    (out / "raw" / "arxiv_known_ids.json").write_text(json.dumps(ents, indent=1))
    log.append({"theme": "KNOWN", "query": "id_list", "n": len(ents), "date": time.strftime("%Y-%m-%d")})
    for e in ents: allentries.setdefault(e["arxiv_id"].split("v")[0], e)
    time.sleep(3)
    # 2) theme queries
    for i, (theme, q) in enumerate(QUERIES):
        url = f"{API}?search_query={urllib.parse.quote(q)}&max_results={a.max}&sortBy=relevance"
        xml = fetch(url)
        ents = parse_atom(xml, theme, q) if xml else []
        (out / "raw" / f"arxiv_{i:02d}_{theme}.json").write_text(json.dumps({"url": url, "entries": ents}, indent=1))
        log.append({"theme": theme, "query": q, "n": len(ents), "date": time.strftime("%Y-%m-%d")})
        print(f"[{i:02d}] {theme}: {len(ents)} hits")
        for e in ents:
            k = e["arxiv_id"].split("v")[0]
            if k not in allentries:
                e["arxiv_id"] = k; allentries[k] = e
            else:
                allentries[k]["theme"] += "," + theme
        time.sleep(3)
    (out / "search_log.json").write_text(json.dumps(log, indent=1))
    (out / "candidates.json").write_text(json.dumps(list(allentries.values()), indent=1))
    print("unique candidates:", len(allentries))


if __name__ == "__main__":
    main()
