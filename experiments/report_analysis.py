"""Numbers used in the report: data analysis (section 2-3), cutoff curve and error analysis
of the final recipe (section 5). Runs in about 1 minute from cached out-of-fold predictions.

    python experiments/report_analysis.py
"""
import sys, re, collections
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from io_utils import load_train, load_test
from features import add_basic
from external import load_openalex, attach
from cv import best_fraction
from metric import score_split

oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
te = attach(add_basic(load_test("data/test.csv")), oa).reset_index(drop=True)

print("== Section 2: data")
print("train", len(tr), "test", len(te))
print("label counts", tr.Label.value_counts().sort_index().to_dict())
ct = pd.crosstab(tr.venue, tr.Label)
ct["n"] = ct.sum(1); ct["P(y>1)"] = (1 - ct[1] / ct.n).round(3)
print(ct)
print("test venues", te.venue.value_counts().to_dict())
print("share of papers <= 2019: train %.3f test %.3f" % ((tr.year <= 2019).mean(), (te.year <= 2019).mean()))
print("missing authors: train %d test %d" % ((tr.n_auth == 0).sum(), (te.n_auth == 0).sum()))
seen = collections.Counter(a for l in tr.author_list for a in l)
print("test papers with a known author %.3f" % np.mean([any(a in seen for a in l) for l in te.author_list]))
print("abstract coverage: train %.3f test %.3f" % (tr.has_abs.mean(), te.has_abs.mean()))
print("corr(label, log citations) %.3f, title length %.3f, n authors %.3f" % (
    tr[["Label", "log_cites"]].corr().iloc[0, 1], tr[["Label", "title_len"]].corr().iloc[0, 1],
    tr[["Label", "n_auth"]].corr().iloc[0, 1]))
for pat in ["&apos;", "&amp;", "&quot;"]:
    print(pat, "train", tr.title.str.contains(pat, regex=False).sum(), "test", te.title.str.contains(pat, regex=False).sum())

print("== Section 3: topic words (non-ICLP train)")
d = tr[tr.venue != "iclp"]
print("base P(y>1) %.3f over %d papers" % ((d.Label > 1).mean(), len(d)))
for w in ["answer set", "neural", "explanation", "probabilistic", "ontolog", "learning", "argumentation",
          "knowledge", "verification", "automata", "games", "type theory", "smt", "ltl", "quantum", "proceedings"]:
    m = d.tnorm.str.contains(r"\b" + w, regex=True)
    print(f"  {w:14s} n={m.sum():4d}  P(y>1)={(d.Label[m] > 1).mean():.3f}")

print("== Section 5: final recipe (file L) on out-of-fold predictions, seed-0 folds")
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item()
r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda x: rankdata(x) / len(x)
E = 0.7 * sum(rk(r10[k][2][0]) for k in TOP6) / 6 + 0.3 * rk(r8["sparseX"][0])
FT = sum(rk(np.load(f"cache/ft/{n}_s0.npy")) for n in ["bgesmall", "minilm12", "e5small", "minilm6", "paraminilm"]) / 5
L = 0.5 * E + 0.5 * FT
curve = best_fraction(tr, L, fracs=np.arange(0.3, 1.001, 0.05), n_iter=800)
print(curve[["frac", "F", "Q", "R"]].round(4).to_string(index=False))

d = tr[tr.venue != "iclp"].copy(); d["s"] = L[d.index]; d["r"] = d.s.rank(pct=True)
d["sel"] = d.s >= d.s.quantile(1 - 0.55)
print("share recommended by label", d.groupby("Label").sel.mean().round(3).to_dict())
print("Spearman(score, label) %.3f" % spearmanr(d.s, d.Label).correlation)
for v, g in d.groupby("venue"):
    F, Q, R = score_split(g.id.values, np.where(g.sel, g.s - g.s.min() + 1, 0), g.Label.values, True)
    print(f"  {v:6s} n={len(g)} P(y>1)={(g.Label > 1).mean():.2f} recommended={g.sel.mean():.2f} "
          f"Q={Q:.3f} R={R:.3f} F={F:.3f} spearman={spearmanr(g.s, g.Label).correlation:.2f}")
print("missing authors: recommended %.2f, P(y>1) %.2f" % (d[d.n_auth == 0].sel.mean(), (d[d.n_auth == 0].Label > 1).mean()))
print("Label 1 ranked highest:"); print(d[d.Label == 1].nlargest(8, "s")[["venue", "year", "title", "r"]].to_string())
print("Label 5 ranked lowest:"); print(d[d.Label == 5].nsmallest(8, "s")[["venue", "year", "title", "r"]].to_string())
