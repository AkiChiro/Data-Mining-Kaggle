"""3-seed OOF for the main candidates (for more reliable comparisons)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic, SparseBuilderX
from external import load_openalex, attach
from cv import oof, report
from emb_models import *
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
E = "cache/emb/"; S = (0, 1, 2)
def rx(alpha=5, **kw):
    def f(a, b):
        sb = SparseBuilderX(**kw); X = sb.fit_transform(a)
        return Ridge(alpha=alpha).fit(X, a.Label).predict(sb.transform(b))
    return f
from models import ridge_fp
res = {}
res["ridge_day1"] = oof(tr, ridge_fp(5), seeds=S)
res["sparseX"] = oof(tr, rx(5, abs_w=0.6), seeds=S)
res["krr_minilm"] = oof(tr, emb_krr_fp([E + "minilm_title.npy"], 0.3, 1.0), seeds=S)
for k, v in res.items(): report(tr, k, v)
rk = lambda M: np.vstack([rankdata(x) / len(x) for x in M])
report(tr, "blend .5 krr_minilm + .5 sparseX", 0.5 * rk(res["krr_minilm"]) + 0.5 * rk(res["sparseX"]))
np.save("cache/oof/oof_exp08.npy", res, allow_pickle=True)
