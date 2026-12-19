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
E = "cache/emb/"
S = (0,)
res = {}
for nm in ["minilm_title", "mpnet_title"]:
    for a in [1, 3, 10]:
        k = f"ridge {nm} a={a}"; res[k] = oof(tr, emb_ridge_fp([E + nm + ".npy"], a), seeds=S); report(tr, k, res[k])
    for al, g in [(0.3, 1.0), (1.0, 1.0), (0.3, 0.5)]:
        k = f"krr {nm} a={al} g={g}"; res[k] = oof(tr, emb_krr_fp([E + nm + ".npy"], al, g), seeds=S); report(tr, k, res[k])
    k = f"knn {nm}"; res[k] = oof(tr, emb_knn_fp([E + nm + ".npy"]), seeds=S); report(tr, k, res[k])
np.save("cache/oof/oof_exp06.npy", res, allow_pickle=True)
