import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic, author_te
from external import load_openalex, attach
from cv import oof, report, report2, folds
from emb_models import *
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
E = "cache/emb/"; S = (0, 1, 2)
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item(); r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda M: np.vstack([rankdata(x) / len(x) for x in M])
emb6 = sum(rk(r10[k][2]) for k in TOP6) / 6; sp = rk(r8["sparseX"])
base = 0.7 * emb6 + 0.3 * sp
report(tr, "E (reference)", base)

# 1) binary-target KRR ensemble for selection
pos = {}
for k in TOP6:
    pos[k] = oof(tr, emb_krr_target_fp([E + k + ".npy"], lambda y: (y > 1)), seeds=S)
pos6 = sum(rk(v) for v in pos.values()) / 6
report2(tr, "select by P(pos) emb6, order by E", 0.7 * pos6 + 0.3 * sp, base)
report2(tr, "select by avg(E, P(pos)), order by E", 0.5 * base + 0.5 * (0.7 * pos6 + 0.3 * sp), base)

# 2) author target-encoding residual (out-of-fold)
ate = np.zeros((len(S), len(tr))); akn = np.zeros((len(S), len(tr)))
for si, s in enumerate(S):
    for ti, vi in folds(tr, 5, s):
        a, b = tr.iloc[ti], tr.iloc[vi]
        t = author_te(a, b, "Label", prior_w=3.0)
        ate[si, vi] = t.iloc[:, 0].values - a.Label.mean(); akn[si, vi] = t.iloc[:, 3].values
for w in [0.05, 0.1, 0.2]:
    report(tr, f"E + {w} * author residual (z)", base + w * (ate / ate.std()))
np.save("cache/oof/oof_exp12.npy", {"pos": pos, "ate": ate, "akn": akn}, allow_pickle=True)
