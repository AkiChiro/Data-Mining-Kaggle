"""Day-3 candidates: ensemble E blended with the average of three fine-tuned title regressors
(bge-small, MiniLM-L12, e5-small; each averaged over the available full-fit seeds)."""
import os; os.makedirs("out", exist_ok=True)
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_test
from make_sub import to_priority, check

TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
te = load_test("data/test.csv"); ss = pd.read_csv("data/sample_submission.csv")
rk = lambda x: rankdata(x) / len(x)
v3 = np.load("cache/test_scores_v3.npy", allow_pickle=True).item()
E = 0.7 * np.mean([rk(v3[k]) for k in TOP6], axis=0) + 0.3 * rk(v3["sparse"])
ft = {}
for m in ["bgesmall", "minilm12", "e5small"]:
    preds = []
    for f in sorted(glob.glob(f"cache/ft/{m}_full_s*.npy")):
        d = np.load(f, allow_pickle=True).item(); assert (d["id"] == te.id.values).all(); preds.append(d["pred"])
    ft[m] = rk(np.mean(preds, axis=0)); print(m, "seeds:", len(preds))
FT = np.mean(list(ft.values()), axis=0)
print("corr(E, FT3) =", round(np.corrcoef(E, FT)[0, 1], 3))
plan = [("day3_H_E050_FT3_050_f0600.csv", 0.5 * E + 0.5 * FT, 0.600),
        ("day3_I_E060_FT3_040_f0550.csv", 0.6 * E + 0.4 * FT, 0.550)]
for name, s, frac in plan:
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(s, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left"); check(sub, te.id)
    sub.to_csv("out/" + name, index=False)
    print(name, "recommended", int((sub.priority > 0).sum()))
