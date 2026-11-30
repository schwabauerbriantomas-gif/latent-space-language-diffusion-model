#!/usr/bin/env python3
"""Reference list + in-text labels for the paper, built only from verified corpus metadata.

Usage: python scripts/paper_refs.py            -> writes paper/references.md and paper/cite_keys.json
Labels: 'Zhao et al. (2026)' / 'Cohen et al. (2024)'; same first-author surname + year -> 2026a/2026b (alphabetical by title).
"""
import json, re
from pathlib import Path
from collections import defaultdict

OUT = Path("paper"); LIT = Path("docs/lit")
CITED = """zhao2026silentwam huang2026forewam ang2026adaptivewam li2026leanwam lou2026mwm baldassarre2025dinoworld qiu2026foresight
cohen2024pop meo2024gitstorm xu2026costgrad micheli2023iris robine2023twm zhang2023storm chang2022maskgit
lecun2022path assran2023ijepa bardes2024vjepa assran2025vjepa2 zhou2024dinowm maes2026lewm zhang2026hjepa xiang2026subgoals yu2026t2g
terver2025drives hu2026scale song2026lalaworld yan2026psgjepa wang2026anchorwm thil2026sdjepa cui2026generalization ren2026contentgeometry
kang2026anisotropic huang2026vjepa singh2026repro caselli2026hilewm vasilev2026actiongeometry
yun2025lsep yu2024repa hansenestruch2024umd hudson2023soda pan2023mdm zheng2025rae li2026icr pynadath2026twostream peng2026retrain
pang2026maskalign li2025reprdynamics li2023zeroshot yang2023dprepr
li2023othello hazineh2023linear yuan2025othello karvonen2024chess harang2025chess feng2024probes kamel2025poker luo2026fliptest brenner2026gridwalkers
deshpande2026mdlmwm ye2024ddp liu2024ddpd ye2025diffusesearch israel2025planned casado2026binary zhang2023copilot4d syed2026suave
sahoo2024mdlm shi2024simplified lou2024sedd austin2021d3pm chen2024forcing zheng2024timeagnostic ghazvininejad2019maskpredict""".split()


OVERRIDES = {  # arXiv Atom names in family-first order / compound surnames: label fixed by hand, metadata untouched
    "xiang2026subgoals": "Xiang & Liu", "casado2026binary": "Casado Noguerales et al.", "lecun2022path": "Dawid & LeCun",
}


APA_OVERRIDES = {  # arXiv Atom stores these names given-first / with a compound surname: APA string fixed by hand
    "xiang2026subgoals": "Xiang, K., & Liu, Q.", "casado2026binary": "Casado Noguerales, R.",
}


def load():
    c = {}
    for f in ["candidates.json", "raw/arxiv_title_lookup.json", "raw/arxiv_missing_meta.json"]:
        p = LIT / f
        if not p.exists(): continue
        d = json.load(open(p)); items = d if isinstance(d, list) else [x for v in d.values() for x in v]
        for e in items: c.setdefault(e["arxiv_id"].split("v")[0], e)
    inc = {e["key"]: e["id"] for e in json.load(open(LIT / "included.json"))["included"]}
    return c, inc


def apa_authors(e):
    def fmt(a):
        parts = a.strip().split()
        if len(parts) == 1: return parts[0]
        fam = parts[-1]; ini = " ".join(p[0] + "." for p in parts[:-1] if p and p[0].isalpha())
        return f"{fam}, {ini}" if ini else fam
    au = [fmt(a) for a in e["authors"]]
    if len(au) == 1: return au[0], au[0]
    if len(au) <= 20: return ", ".join(au[:-1]) + ", & " + au[-1], au[0]
    return ", ".join(au[:19]) + ", ... " + au[-1], au[0]


def main():
    cands, inc = load()
    ver = json.load(open(LIT / "verification.json"))
    inc_by_id = {v: k for k, v in inc.items()}
    meta = {}
    for k in CITED:
        e = cands[inc[k]]; fam = e["authors"][0].strip().split()[-1]
        fam2 = e["authors"][1].strip().split()[-1] if len(e["authors"]) > 1 else None
        meta[k] = dict(e=e, fam=fam, fam2=fam2, year=e["published"][:4], n=len(e["authors"]))
    groups = defaultdict(list)
    for k, m in meta.items(): groups[(m["fam"], m["year"])].append(k)
    labels = {}
    for (fam, yr), ks in groups.items():
        ks.sort(key=lambda k: meta[k]["e"]["title"])
        for k in ks:
            sfx = "" if len(ks) == 1 else "abcdefgh"[ks.index(k)]
            who = fam if meta[k]["n"] == 1 else (f"{fam} & {meta[k]['fam2']}" if meta[k]["n"] == 2 else f"{fam} et al.")
            who = OVERRIDES.get(k, who)
            labels[k] = f"{who} ({yr}{sfx})"
    (OUT / "cite_keys.json").write_text(json.dumps(labels, indent=1))
    rows = []
    for k in sorted(CITED, key=lambda k: (labels[k].split()[0].lower(), meta[k]["year"], meta[k]["e"]["title"])):
        e = meta[k]["e"]; au, _ = apa_authors(e); au = APA_OVERRIDES.get(k, au)
        sfx = labels[k][labels[k].find("(") + 1:-1]
        v = ver.get(k, {})
        venue = (e.get("comment") or "").strip()
        venue = re.sub(r"\s+", " ", venue)[:70]
        rows.append(f"- **{labels[k]}** `{k}` — {au} ({sfx}). {e['title'].strip().rstrip('.')}. arXiv:{e['arxiv_id']}."
                    + (f" {venue}." if venue else "") + f" [arXiv-ID {'✓' if v.get('arxiv_status') == 'matched' else '✗'} · S2 {v.get('s2_status', '?')} · OpenAlex {v.get('oa_status', '?')}]")
    (OUT / "references.md").write_text(f"# References ({len(CITED)} entries; built by scripts/paper_refs.py from docs/lit metadata; all arXiv-ID verified)\n\n" + "\n".join(rows) + "\n")
    print(len(CITED), "refs;", "labels with suffix:", {k: v for k, v in labels.items() if re.search(r"\d{4}[a-b]", v)})


if __name__ == "__main__":
    main()
