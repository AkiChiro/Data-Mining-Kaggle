"""Fetch public metadata for every paper from OpenAlex (https://openalex.org, CC0).

Papers with a DOI are looked up in batches of 50 via the `doi` filter.
Papers that only have a Semantic Scholar / other URL are looked up by title search
and accepted only on an exact normalized-title match (fallback: same year ±1 and
title similarity >= 0.93). Output: one JSON line per competition paper id.
No labels are sent or retrieved; only bibliographic metadata.

Usage: python src/fetch_openalex.py data data/external/openalex.jsonl
"""
import sys, json, re, time, difflib, urllib.parse, urllib.request
sys.path.insert(0, "src")
from io_utils import load_train, load_test
import pandas as pd

API = "https://api.openalex.org/works"
FIELDS = ("id,doi,title,publication_year,cited_by_count,abstract_inverted_index,primary_topic,"
          "topics,keywords,concepts,referenced_works_count,type,counts_by_year")


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(2 * (i + 1))
    raise RuntimeError("failed: " + url)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def abstract_text(inv):
    if not inv:
        return ""
    pos = {}
    for w, idx in inv.items():
        for i in idx:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


def slim(w):
    pt = w.get("primary_topic") or {}
    return {
        "oa_id": w.get("id"), "oa_title": w.get("title"), "oa_year": w.get("publication_year"),
        "cited_by_count": w.get("cited_by_count"), "referenced_works_count": w.get("referenced_works_count"),
        "type": w.get("type"), "abstract": abstract_text(w.get("abstract_inverted_index")),
        "primary_topic": (pt.get("display_name"), (pt.get("subfield") or {}).get("display_name"),
                          (pt.get("field") or {}).get("display_name")),
        "topics": [t.get("display_name") for t in (w.get("topics") or [])],
        "keywords": [k.get("display_name") for k in (w.get("keywords") or [])],
        "concepts": [(c.get("display_name"), c.get("level"), round(c.get("score", 0), 3)) for c in (w.get("concepts") or [])],
        "counts_by_year": w.get("counts_by_year"),
    }


def main(data_dir, out_path):
    tr = load_train(f"{data_dir}/train.csv"); te = load_test(f"{data_dir}/test.csv")
    al = pd.concat([tr[["id", "title", "year", "doi"]], te[["id", "title", "year", "doi"]]], ignore_index=True)
    out = {}
    # 1) DOI batches
    doi_rows = al[al.doi.str.startswith("10.")]
    doi_map = {}
    for _, r in doi_rows.iterrows():
        doi_map.setdefault(r.doi.lower(), []).append(r.id)
    dois = list(doi_map)
    for i in range(0, len(dois), 50):
        chunk = dois[i:i + 50]
        f = "doi:" + "|".join("https://doi.org/" + d for d in chunk)
        url = f"{API}?per-page=50&select={FIELDS}&filter=" + urllib.parse.quote(f, safe=":/|")
        for w in get(url).get("results", []):
            d = (w.get("doi") or "").lower().replace("https://doi.org/", "")
            for pid in doi_map.get(d, []):
                out[pid] = dict(slim(w), matched_by="doi")
        time.sleep(0.15)
        print(f"doi {i + len(chunk)}/{len(dois)} matched {len(out)}", flush=True)
    # 2) title search for the rest
    rest = al[~al.id.isin(out.keys())]
    for k, (_, r) in enumerate(rest.iterrows()):
        q = re.sub(r"[,:|()\[\]!?\"]", " ", r.title).strip().rstrip(".")
        url = f"{API}?per-page=5&select={FIELDS}&search=" + urllib.parse.quote(q)
        try:
            res = get(url).get("results", [])
        except RuntimeError:
            res = []
        best = None
        for w in res:
            if norm(w.get("title")) == norm(r.title.rstrip(".")):
                best = (w, "title_exact"); break
        if best is None:
            for w in res:
                sim = difflib.SequenceMatcher(None, norm(w.get("title")), norm(r.title)).ratio()
                if sim >= 0.93 and abs((w.get("publication_year") or 0) - int(r.year)) <= 1:
                    best = (w, f"title_fuzzy_{sim:.2f}"); break
        if best:
            out[r.id] = dict(slim(best[0]), matched_by=best[1])
        time.sleep(0.12)
        if k % 100 == 0:
            print(f"title {k}/{len(rest)} matched total {len(out)}", flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for pid in al.id:
            rec = out.get(pid, {"matched_by": None})
            fh.write(json.dumps(dict(id=int(pid), **rec), ensure_ascii=False) + "\n")
    print("done", len(out), "/", len(al))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
