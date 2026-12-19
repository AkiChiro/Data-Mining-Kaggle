"""Rebuild all 15 submitted files from cached model predictions and check them byte by byte.

Run from the repository root:
    python reproduce_final.py            # writes to out/ and compares with submissions/

Inputs (all included in the repo except the Kaggle CSVs):
    data/test.csv, data/sample_submission.csv           (download from Kaggle)
    cache/test_scores_day1.npy   ridge + LightGBM test scores          (src/make_sub.py)
    cache/test_scores_v2.npy     KRR(MiniLM) + sparse ridge            (src/make_sub_v2.py)
    cache/test_scores_v3.npy     6 KRR embedding models + sparse ridge (src/make_sub_v3.py)
    cache/ft/<model>_full_s<seed>.npy  fine-tuned test predictions    (src/finetune.py full ...)

The seed lists below are explicit because more seeds were trained after some files were
submitted (e.g. file L used seeds 0-1 for four of the five fine-tuned models).
"""
import os, sys, filecmp
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_test
from make_sub import to_priority, check

TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
S01, S012 = [0, 1], [0, 1, 2]
FT1 = {"bgesmall": S012}
FT3 = {"bgesmall": S012, "minilm12": S01, "e5small": S01}
FT5 = {"bgesmall": S012, "minilm12": S01, "e5small": S01, "minilm6": S01, "paraminilm": S01}
FT5S3 = {m: S012 for m in FT5}

te = load_test("data/test.csv")
ss = pd.read_csv("data/sample_submission.csv")
rk = lambda x: rankdata(x) / len(x)

d1 = np.load("cache/test_scores_day1.npy", allow_pickle=True).item()
v2 = np.load("cache/test_scores_v2.npy", allow_pickle=True).item()
v3 = np.load("cache/test_scores_v3.npy", allow_pickle=True).item()
E = 0.7 * np.mean([rk(v3[k]) for k in TOP6], axis=0) + 0.3 * rk(v3["sparse"])


def ft(models):
    """Average of per-model ranks; each model = mean prediction over its seeds."""
    ranks = []
    for m, seeds in models.items():
        preds = []
        for s in seeds:
            d = np.load(f"cache/ft/{m}_full_s{s}.npy", allow_pickle=True).item()
            assert (d["id"] == te.id.values).all()
            preds.append(d["pred"])
        ranks.append(rk(np.mean(preds, axis=0)))
    return np.mean(ranks, axis=0)


PLAN = [  # (file, score, fraction recommended)
    ("day1_A_ridge_f0625.csv", d1["ridge"], 0.625),
    ("day1_B_ridge_f0750.csv", d1["ridge"], 0.750),
    ("day1_C_blend_f0650.csv", rankdata(d1["ridge"]) + rankdata(d1["lgb"]), 0.650),
    ("day1_D_krrminilm_sparseX_f0625.csv", 0.5 * rk(v2["krr_minilm"]) + 0.5 * rk(v2["sparseX"]), 0.625),
    ("day1_E_ens6emb_sparseX_f0650.csv", E, 0.650),
    ("day2_F_E075_FT025_f0600.csv", 0.75 * E + 0.25 * ft(FT1), 0.600),
    ("day2_G_E050_FT050_f0625.csv", 0.50 * E + 0.50 * ft(FT1), 0.625),
    ("day3_H_E050_FT3_050_f0600.csv", 0.5 * E + 0.5 * ft(FT3), 0.600),
    ("day3_I_E060_FT3_040_f0550.csv", 0.6 * E + 0.4 * ft(FT3), 0.550),
    ("day4_J_E030_FT5_070_f0550.csv", 0.3 * E + 0.7 * ft(FT5), 0.550),
    ("day4_K_FT5_f0575.csv", ft(FT5), 0.575),
    ("day4_L_E050_FT5_050_f0550.csv", 0.5 * E + 0.5 * ft(FT5), 0.550),
    ("day5_M_E050_FT5s3_050_f0550.csv", 0.5 * E + 0.5 * ft(FT5S3), 0.550),
    ("day5_N_E060_FT5s3_040_f0550.csv", 0.6 * E + 0.4 * ft(FT5S3), 0.550),
    ("day5_O_E050_FT5s3_050_f0575.csv", 0.5 * E + 0.5 * ft(FT5S3), 0.575),
]

os.makedirs("out", exist_ok=True)
ok = 0
for name, score, frac in PLAN:
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(score, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left")
    check(sub, te.id)
    sub.to_csv(os.path.join("out", name), index=False)
    same = filecmp.cmp(os.path.join("out", name), os.path.join("submissions", name), shallow=False)
    ok += same
    print(f"{name:40s} recommended {int((sub.priority > 0).sum()):3d}/596  identical: {same}")
print(f"{ok}/{len(PLAN)} files identical to the submitted ones")
