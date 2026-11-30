#!/usr/bin/env python3
"""Cross-index reference verification for the included set (deep-research lit-review, Phase 2).

For every entry in docs/lit/included.json: (1) arXiv id lookup + title cross-check (>=0.70 difflib ratio),
(2) Semantic Scholar lookup by arXiv id (Tier 0 pass = exact normalized title + first-author family name),
(3) OpenAlex lookup by title (retraction flag, type, venue), (4) Crossref bibliographic query (published version).
Degradation follows the ARS protocols: a failed index is recorded as 'degraded' (absent != false).
Writes docs/lit/verification.json + docs/lit/phase2_source_verification.md.

Pacing: arXiv 1 req/3 s, S2 1 req/s (unauthenticated), OpenAlex/Crossref polite mailto.
"""
import json, re, sys, time, urllib.parse, urllib.request, difflib
from pathlib import Path

OUT = Path("docs/lit")
UA = {"User-Agent": "lit-verify/1.0 (mailto:deepharness@local)"}


def get(url, tries=3, backoff=2.0):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and k < tries - 1:
                time.sleep(backoff * (k + 1)); continue
            return e.code, None
        except Exception as e:  # noqa
            if k < tries - 1:
                time.sleep(backoff * (k + 1)); continue
            return None, None
    return None, None


def norm(t):
    if not t:
        return ""
    t = t.lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def sim(a, b):
    if norm(a) == norm(b):
        return 1.0
    return max(difflib.SequenceMatcher(None, norm(a), norm(b)).ratio(), 0.0)


def family(name):
    return norm(name.split()[-1]) if name.strip() else ""


def main():
    inc = json.load(open(OUT / "included.json"))["included"]
    cands = {}
    for f in ["candidates.json", "raw/arxiv_title_lookup.json"]:
        d = json.load(open(OUT / f))
        items = d if isinstance(d, list) else [e for v in d.values() for e in v]
        for e in items:
            cands.setdefault(e["arxiv_id"].split("v")[0], e)
    filled = []
    results = json.load(open(OUT / "verification.json")) if (OUT / "verification.json").exists() else {}
    inc = [e for e in inc if e["key"] not in results]   # resume: skip entries already verified
    print("resuming;", len(inc), "entries left", flush=True)
    for n, e in enumerate(inc):
        aid, key = e["id"], e["key"]
        c = cands.get(aid)
        r = {"key": key, "arxiv_id": aid, "title_ref": c["title"] if c else None, "authors_ref": c["authors"] if c else None, "year_ref": c["published"][:4] if c else None}
        # (1) arXiv id lookup (also fills metadata for entries absent from the harvest files)
        st, body = get(f"http://export.arxiv.org/api/query?id_list={aid}")
        if body:
            import xml.etree.ElementTree as ET
            A = "{http://www.w3.org/2005/Atom}"; AX = "{http://arxiv.org/schemas/atom}"
            ents = ET.fromstring(body).findall(A + "entry")
            t = " ".join(ents[0].find(A + "title").text.split()) if ents else ""
            au = [a.find(A + "name").text for a in ents[0].findall(A + "author")] if ents else []
            pub = ents[0].find(A + "published").text[:10] if ents else ""
            com = (ents[0].find(AX + "comment").text if ents and ents[0].find(AX + "comment") is not None else "") or ""
            if c is None and t:
                c = {"theme": e["theme"], "query": "id_list(fill)", "arxiv_id": aid, "title": t, "published": pub, "authors": au,
                     "abstract": " ".join(ents[0].find(A + "summary").text.split()) if ents else "", "comment": com, "journal_ref": "", "doi": ""}
                cands[aid] = c; filled.append(c)
                r.update(title_ref=t, authors_ref=au, year_ref=pub[:4])
            r["arxiv_title"] = t; r["arxiv_sim"] = round(sim(t, r["title_ref"]), 3) if t else 0.0
            r["arxiv_first_author"] = au[0] if au else ""
            r["arxiv_status"] = "matched" if r["arxiv_sim"] >= 0.70 else ("unmatched" if t else "empty")
        else:
            r["arxiv_status"] = "degraded"
        time.sleep(3)
        # (2) Semantic Scholar by arXiv id
        st, body = get(f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{aid}?fields=title,authors,year,externalIds,venue,publicationDate,citationCount")
        if st == 200 and body:
            j = json.loads(body); a0 = (j.get("authors") or [{}])[0].get("name", "")
            exact = norm(j.get("title", "")) == norm(r["title_ref"])
            fam = family(a0) == family(r["authors_ref"][0]) if a0 and r["authors_ref"] else False
            r.update(s2_id=j.get("paperId"), s2_title=j.get("title"), s2_year=j.get("year"), s2_venue=j.get("venue"), s2_cites=j.get("citationCount"),
                     s2_exact_title=exact, s2_first_author_match=fam,
                     s2_status="S2_VERIFIED" if (exact and fam) else "S2_FOUND_NOT_TIER0")
        elif st == 404:
            r["s2_status"] = "S2_NOT_FOUND"
        else:
            r["s2_status"] = "degraded"
        time.sleep(1.2)
        # (3) OpenAlex by title search
        q = urllib.parse.quote(r["title_ref"])
        st, body = get(f"https://api.openalex.org/works?search={q}&per-page=3&mailto=deepharness@local")
        if st == 200 and body:
            best, bs = None, 0.0
            for w in json.loads(body).get("results", []):
                s = sim(w.get("title") or "", r["title_ref"])
                if s > bs: best, bs = w, s
            if best and bs >= 0.9:
                r.update(oa_id=best["id"].rsplit("/", 1)[-1], oa_sim=round(bs, 3), oa_type=best.get("type"), oa_retracted=best.get("is_retracted"),
                         oa_venue=((best.get("primary_location") or {}).get("source") or {}).get("display_name"), oa_year=best.get("publication_year"),
                         oa_status="matched")
            else:
                r["oa_status"] = "unmatched"
        else:
            r["oa_status"] = "degraded"
        # (4) Crossref bibliographic query
        st, body = get(f"https://api.crossref.org/works?query.bibliographic={q}&rows=3&mailto=deepharness@local")
        if st == 200 and body:
            items = json.loads(body)["message"]["items"]; best, bs = None, 0.0
            for w in items:
                t = (w.get("title") or [""])[0]; s = sim(t, r["title_ref"])
                if s > bs: best, bs = w, s
            if best and bs >= 0.9:
                r.update(cr_doi=best.get("DOI"), cr_sim=round(bs, 3), cr_type=best.get("type"), cr_container=(best.get("container-title") or [""])[0], cr_status="matched")
            else:
                r["cr_status"] = "unmatched"
        else:
            r["cr_status"] = "degraded"
        results[key] = r
        print(f"[{n+1:2d}/{len(inc)}] {key:28s} arxiv={r['arxiv_status']} s2={r['s2_status']} oa={r['oa_status']} cr={r['cr_status']}", flush=True)
        json.dump(results, open(OUT / "verification.json", "w"), indent=1)
    if filled:
        prev = json.load(open(OUT / "raw" / "arxiv_missing_meta.json")) if (OUT / "raw" / "arxiv_missing_meta.json").exists() else []
        json.dump(prev + filled, open(OUT / "raw" / "arxiv_missing_meta.json", "w"), indent=1)
    # summary
    from collections import Counter
    summ = {k: Counter(v[f"{k}_status"] for v in results.values()) for k in ("arxiv", "s2", "oa", "cr")}
    json.dump({k: dict(v) for k, v in summ.items()}, open(OUT / "verification_summary.json", "w"), indent=1)
    print("SUMMARY", {k: dict(v) for k, v in summ.items()})


if __name__ == "__main__":
    main()
