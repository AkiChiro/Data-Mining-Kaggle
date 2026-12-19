"""Does a fine-tuned bge-base add to the 5-model fine-tune ensemble? (seed-0 folds)"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import best_fraction
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item(); r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda x: rankdata(x) / len(x)
E = 0.7 * sum(rk(r10[k][2][0]) for k in TOP6) / 6 + 0.3 * rk(r8["sparseX"][0])
ft = {n: rk(np.load(f"cache/ft/{n}_s0.npy")) for n in ["bgesmall", "minilm12", "e5small", "minilm6", "paraminilm", "bgebase"]}
FT5 = sum(ft[n] for n in ["bgesmall", "minilm12", "e5small", "minilm6", "paraminilm"]) / 5
FT6 = (5 * FT5 + ft["bgebase"]) / 6
FT6w = (5 * FT5 + 2 * ft["bgebase"]) / 7           # bge-base counted twice
fr = np.arange(0.5, 0.676, 0.025)
cands = {"FT bge-base alone": ft["bgebase"], "FT bge-small alone": ft["bgesmall"], "avg FT5": FT5, "avg FT6": FT6,
         "0.5E+0.5FT5 (=L)": 0.5 * E + 0.5 * FT5, "0.5E+0.5FT6": 0.5 * E + 0.5 * FT6,
         "0.5E+0.5FT6w": 0.5 * E + 0.5 * FT6w, "0.6E+0.4FT6": 0.6 * E + 0.4 * FT6}
rows = {}
for k, s in cands.items():
    t = best_fraction(tr, s, fracs=fr, n_iter=800); rows[k] = t.set_index("frac").F
T = pd.DataFrame(rows)
print(T.round(4).to_string())
print("\nplateau mean (frac 0.55-0.60):"); print(T.loc[0.55:0.6].mean().round(4).to_string())
print("corr(bgebase, FT5) =", round(np.corrcoef(ft["bgebase"], FT5)[0, 1], 3), "corr(bgebase, bgesmall) =", round(np.corrcoef(ft["bgebase"], ft["bgesmall"])[0, 1], 3))
