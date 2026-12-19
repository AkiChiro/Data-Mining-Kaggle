import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic, SparseBuilderX, norm_title
from external import load_openalex, attach
from cv import oof, report
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import rankdata

oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
txt = lambda d: (d.tnorm + " " + d.tnorm + " " + d.abstract.map(norm_title) + " " + d.oa_tags.str.lower())

def knn_fp(k=20, power=1.0, venue_resid=False):
    def f(a, b):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5, sublinear_tf=True, stop_words="english")
        A = v.fit_transform(txt(a)); B = v.transform(txt(b))
        S = (B @ A.T).toarray()
        y = a.Label.values.astype(float)
        if venue_resid:
            vm = a.groupby("venue").Label.mean(); y = y - a.venue.map(vm).values
        idx = np.argsort(-S, axis=1)[:, :k]
        w = np.take_along_axis(S, idx, 1) ** power + 1e-6
        pred = (w * y[idx]).sum(1) / w.sum(1)
        if venue_resid:
            pred = pred + b.venue.map(vm).fillna(a.Label.mean()).values
        return pred
    return f

def rx(alpha=5, **kw):
    def f(a, b):
        sb = SparseBuilderX(**kw); X = sb.fit_transform(a)
        return Ridge(alpha=alpha).fit(X, a.Label).predict(sb.transform(b))
    return f
S = (0,)
res = np.load("cache/oof/oof_exp04.npy", allow_pickle=True).item()
ridge = res["+all abs_w=0.6"][0]
for k in [10, 30, 60]:
    for vr in [False, True]:
        o = oof(tr, knn_fp(k, 1.0, vr), seeds=S)
        report(tr, f"knn k={k} venue_resid={vr}", o)
        rk = lambda x: rankdata(x) / len(x)
        for wt in [0.3, 0.5]:
            report(tr, f"   blend ridge + {wt}*knn", ((1 - wt) * rk(ridge) + wt * rk(o[0]))[None])
