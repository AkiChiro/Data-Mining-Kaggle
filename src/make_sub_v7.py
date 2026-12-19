"""Day-5 candidates: E blended ~50/50 with the 5-model fine-tune average, every fine-tuned model
averaged over 3 seeds (variance reduction; FT-only file K showed FT predictions alone are unstable)."""
import os; os.makedirs("out", exist_ok=True)
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_test
from make_sub import to_priority, check

TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
FT5 = ["bgesmall", "minilm12", "e5small", "minilm6", "paraminilm"]
te = load_test("data/test.csv"); ss = pd.read_csv("data/sample_submission.csv")
rk = lambda x: rankdata(x) / len(x)
v3 = np.load("cache/test_scores_v3.npy", allow_pickle=True).item()
E = 0.7 * np.mean([rk(v3[k]) for k in TOP6], axis=0) + 0.3 * rk(v3["sparse"])
ft = {}
for m in FT5:
    preds = []
    for f in sorted(glob.glob(f"cache/ft/{m}_full_s*.npy")):
        d = np.load(f, allow_pickle=True).item(); assert (d["id"] == te.id.values).all(); preds.append(d["pred"])
    ft[m] = rk(np.mean(preds, axis=0)); print(m, "seeds:", len(preds))
FT = np.mean(list(ft.values()), axis=0)
plan = [("day5_M_E050_FT5s3_050_f0550.csv", 0.5 * E + 0.5 * FT, 0.550),
        ("day5_N_E060_FT5s3_040_f0550.csv", 0.6 * E + 0.4 * FT, 0.550),
        ("day5_O_E050_FT5s3_050_f0575.csv", 0.5 * E + 0.5 * FT, 0.575)]
L = pd.read_csv("submissions/day4_L_E050_FT5_050_f0550.csv")
for name, s, frac in plan:
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(s, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left"); check(sub, te.id)
    sub.to_csv("out/" + name, index=False)
    m = sub.merge(L, on="id")
    print(name, "recommended", int((sub.priority > 0).sum()),
          "| same selection as L:", int(((m.priority_x > 0) == (m.priority_y > 0)).sum()), "/ 596",
          "| spearman vs L:", round(m[["priority_x", "priority_y"]].corr("spearman").iloc[0, 1], 3))
