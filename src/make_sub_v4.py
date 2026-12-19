"""Day-2 submissions: ensemble E (6 KRR title-embedding models + OpenAlex sparse ridge)
blended with a fine-tuned bge-small regressor (seed-averaged)."""
import os; os.makedirs("out", exist_ok=True)
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_test
from make_sub import to_priority, check

TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
te = load_test("data/test.csv"); ss = pd.read_csv("data/sample_submission.csv")
rk = lambda x: rankdata(x) / len(x)
v3 = np.load("cache/test_scores_v3.npy", allow_pickle=True).item()       # same row order as te
E = 0.7 * np.mean([rk(v3[k]) for k in TOP6], axis=0) + 0.3 * rk(v3["sparse"])
fts = []
for f in sorted(glob.glob("cache/ft/bgesmall_full_s*.npy")):
    d = np.load(f, allow_pickle=True).item(); assert (d["id"] == te.id.values).all(); fts.append(d["pred"])
print("fine-tuned seeds used:", len(fts))
FT = rk(np.mean(fts, axis=0))
print("corr(E, FT) =", round(np.corrcoef(E, FT)[0, 1], 3))
plan = [("day2_F_E075_FT025_f0600.csv", 0.75 * E + 0.25 * FT, 0.600),
        ("day2_G_E050_FT050_f0625.csv", 0.50 * E + 0.50 * FT, 0.625)]
for name, s, frac in plan:
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(s, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left"); check(sub, te.id)
    sub.to_csv("out/" + name, index=False)
    print(name, "recommended", int((sub.priority > 0).sum()))
