"""Join OpenAlex metadata (fetched by fetch_openalex.py) onto the competition frames."""
import json, re
import numpy as np
import pandas as pd


def load_openalex(path):
    oa = pd.DataFrame([json.loads(l) for l in open(path, encoding="utf-8")])
    oa["abstract"] = oa["abstract"].fillna("")
    tok = lambda s: re.sub(r"\W+", "_", str(s).lower()).strip("_")
    def tags(r):
        out = []
        for k in r["keywords"] if isinstance(r["keywords"], list) else []:
            out.append("K_" + tok(k))
        for t in r["topics"] if isinstance(r["topics"], list) else []:
            out.append("T_" + tok(t))
        pt = r["primary_topic"] if isinstance(r["primary_topic"], list) else [None] * 3
        if pt[1]: out.append("SF_" + tok(pt[1]))
        if pt[2]: out.append("F_" + tok(pt[2]))
        for c in r["concepts"] if isinstance(r["concepts"], list) else []:
            if c[2] >= 0.3: out.append(f"C{c[1]}_" + tok(c[0]))
        return " ".join(out)
    oa["oa_tags"] = oa.apply(tags, axis=1)
    oa["oa_matched"] = oa["matched_by"].notna().astype(int)
    oa["has_abs"] = (oa["abstract"].str.len() > 50).astype(int)
    oa["log_cites"] = np.log1p(oa["cited_by_count"].fillna(0))
    oa["n_refs"] = np.log1p(oa["referenced_works_count"].fillna(0))
    return oa[["id", "abstract", "oa_tags", "oa_matched", "has_abs", "log_cites", "n_refs"]]


def attach(df, oa):
    d = df.merge(oa, on="id", how="left")
    d["abstract"] = d["abstract"].fillna(""); d["oa_tags"] = d["oa_tags"].fillna("")
    for c in ["oa_matched", "has_abs", "log_cites", "n_refs"]:
        d[c] = d[c].fillna(0)
    d["cites_per_year"] = np.log1p(np.expm1(d["log_cites"]) / (2026.9 - d["year"]))
    return d
