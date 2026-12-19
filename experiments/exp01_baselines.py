import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic, SparseBuilder
from cv import oof, report
from sklearn.linear_model import Ridge, LogisticRegression

tr = add_basic(load_train("data/train.csv")).reset_index(drop=True)
rng = np.random.default_rng(0)

def venue_mean(a, b):
    m = a.groupby("venue").Label.mean(); return b.venue.map(m).fillna(a.Label.mean()).values + rng.normal(0, 1e-6, len(b))

def venue_year_auth(a, b):
    m = a.groupby(["venue", "has_auth"]).Label.mean()
    return np.array([m.get((v, h), a.Label.mean()) for v, h in zip(b.venue, b.has_auth)]) + rng.normal(0, 1e-6, len(b))

def ridge_factory(alpha, **kw):
    def f(a, b):
        sb = SparseBuilder(**kw); X = sb.fit_transform(a); m = Ridge(alpha=alpha).fit(X, a.Label)
        return m.predict(sb.transform(b))
    return f

def logit_factory(C, **kw):
    def f(a, b):
        sb = SparseBuilder(**kw); X = sb.fit_transform(a)
        m = LogisticRegression(C=C, max_iter=3000).fit(X, (a.Label > 1).astype(int))
        return m.predict_proba(sb.transform(b))[:, 1]
    return f

report(tr, "random", rng.random((1, len(tr))))
report(tr, "venue mean", oof(tr, venue_mean, seeds=(0,)))
report(tr, "venue x has_auth mean", oof(tr, venue_year_auth, seeds=(0,)))
for a in [1, 3, 10]:
    report(tr, f"ridge a={a} (word+char+auth)", oof(tr, ridge_factory(a), seeds=(0,)))
report(tr, "ridge a=3 no auth", oof(tr, ridge_factory(3, use_auth=False), seeds=(0,)))
report(tr, "ridge a=3 no char", oof(tr, ridge_factory(3, use_char=False), seeds=(0,)))
for C in [0.3, 1, 3]:
    report(tr, f"logit C={C} P(y>1)", oof(tr, logit_factory(C), seeds=(0,)))
