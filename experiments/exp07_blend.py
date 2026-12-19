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
E = "cache/emb/"; S = (0,)
r6 = np.load("cache/oof/oof_exp06.npy", allow_pickle=True).item(); r4 = np.load("cache/oof/oof_exp04.npy", allow_pickle=True).item()
res = {}
for g in [0.7, 1.0, 1.5, 2.0]:
    k = f"krr specter_title a=0.3 g={g}"; res[k] = oof(tr, emb_krr_fp([E + "specter_title.npy"], 0.3, g), seeds=S); report(tr, k, res[k])
for g in [1.5, 2.0]:
    k = f"krr minilm_title a=0.3 g={g}"; res[k] = oof(tr, emb_krr_fp([E + "minilm_title.npy"], 0.3, g), seeds=S); report(tr, k, res[k])
rk = lambda x: rankdata(x) / len(x)
sparse = r4["+all abs_w=0.6"][0]; krr = r6["krr minilm_title a=0.3 g=1.0"][0]
for w in [0.3, 0.5, 0.7]:
    report(tr, f"blend {w}*krr_minilm + sparse_ridge", (w * rk(krr) + (1 - w) * rk(sparse))[None])
np.save("cache/oof/oof_exp07.npy", res, allow_pickle=True)
