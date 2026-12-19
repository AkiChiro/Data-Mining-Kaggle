import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import oof, report
from emb_models import *
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
E = "cache/emb/"; S = (0, 1, 2)
r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
res = {}
for a, g in [(0.3, 0.7), (0.3, 1.0), (1.0, 1.0)]:
    k = f"krr specter_titleabs a={a} g={g}"; res[k] = oof(tr, emb_krr_fp([E + "specter_titleabs.npy"], a, g), seeds=S); report(tr, k, res[k])
k = "krr minilm_title+specter_titleabs"; res[k] = oof(tr, emb_krr_fp([E + "minilm_title.npy", E + "specter_titleabs.npy"], 0.3, 0.5), seeds=S); report(tr, k, res[k])
rk = lambda M: np.vstack([rankdata(x) / len(x) for x in M])
best = max([k for k in res if k.startswith("krr specter")], key=lambda k: 0)
for k in res:
    report(tr, f"3-way: krr_minilm + sparseX + [{k}]", (rk(r8["krr_minilm"]) + rk(r8["sparseX"]) + rk(res[k])) / 3)
np.save("cache/oof/oof_exp09.npy", res, allow_pickle=True)
