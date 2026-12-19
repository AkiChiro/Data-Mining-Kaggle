import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic, SparseBuilderX
from external import load_openalex, attach
from cv import oof, report
from sklearn.linear_model import Ridge

oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)

def rx(alpha=5, **kw):
    def f(a, b):
        sb = SparseBuilderX(**kw); X = sb.fit_transform(a)
        return Ridge(alpha=alpha).fit(X, a.Label).predict(sb.transform(b))
    return f
S = (0,)
res = {}
cfgs = {
  "base (no OA)": dict(use_abs=False, use_tags=False, use_cites=False),
  "+abstract": dict(use_abs=True, use_tags=False, use_cites=False),
  "+tags": dict(use_abs=False, use_tags=True, use_cites=False),
  "+cites": dict(use_abs=False, use_tags=False, use_cites=True),
  "+abs+tags": dict(use_abs=True, use_tags=True, use_cites=False),
  "+all": dict(),
  "+all tag_w=1": dict(tag_w=1.0),
  "+all abs_w=0.6": dict(abs_w=0.6),
}
for k, c in cfgs.items():
    res[k] = oof(tr, rx(5, **c), seeds=S); report(tr, k, res[k])
np.save("cache/oof/oof_exp04.npy", res, allow_pickle=True)
