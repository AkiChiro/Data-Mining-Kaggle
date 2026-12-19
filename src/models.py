"""Model zoo: each returns fit_predict(train_df, apply_df) -> scores."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from features import SparseBuilder, author_te


def ridge_fp(alpha=5, train_filter=None, **kw):
    def f(a, b):
        if train_filter is not None:
            a = a[train_filter(a)]
        sb = SparseBuilder(**kw); X = sb.fit_transform(a)
        return Ridge(alpha=alpha).fit(X, a.Label).predict(sb.transform(b))
    return f


def multinom_gain_fp(C=1.0, **kw):
    """Multinomial logistic over 5 ratings -> expected gain and P(y>1)."""
    def f(a, b, both=False):
        sb = SparseBuilder(**kw); X = sb.fit_transform(a)
        m = LogisticRegression(C=C, max_iter=4000).fit(X, a.Label)
        P = m.predict_proba(sb.transform(b))
        eg = P @ ((m.classes_ - 1) / 4.0)
        return (eg, 1 - P[:, 0]) if both else eg
    return f


def level1(a, b, n_inner=5, seed=0, svd_k=30, n_clusters=12):
    """Build stacked dense features for rows of a (inner OOF) and b (fit on a)."""
    A = pd.DataFrame(index=a.index); B = pd.DataFrame(index=b.index)
    # sparse linear models
    def fit_pred(tr, ap):
        sb = SparseBuilder(); X = sb.fit_transform(tr); Xa = sb.transform(ap)
        r = Ridge(alpha=5).fit(X, tr.Label).predict(Xa)
        lg = LogisticRegression(C=1, max_iter=3000).fit(X, (tr.Label > 1).astype(int)).predict_proba(Xa)[:, 1]
        hi = LogisticRegression(C=1, max_iter=3000).fit(X, (tr.Label >= 4).astype(int)).predict_proba(Xa)[:, 1]
        return np.c_[r, lg, hi]
    cols = ["ridge", "p_pos", "p_hi"]
    oofA = np.zeros((len(a), 3))
    for ti, vi in KFold(n_inner, shuffle=True, random_state=seed).split(a):
        oofA[vi] = fit_pred(a.iloc[ti], a.iloc[vi])
    A[cols] = oofA; B[cols] = fit_pred(a, b)
    # author target encodings: inner K-fold for a (avoids leave-one-out leakage), full fit for b
    a2 = a.assign(pos=(a.Label > 1).astype(float))
    te_cols = None; teA = []
    for ti, vi in KFold(n_inner, shuffle=True, random_state=seed + 7).split(a2):
        x = author_te(a2.iloc[ti], a2.iloc[vi], "Label").join(author_te(a2.iloc[ti], a2.iloc[vi], "pos").iloc[:, :1])
        teA.append(x)
    A = A.join(pd.concat(teA))
    B = B.join(author_te(a2, b, "Label")).join(author_te(a2, b, "pos").iloc[:, :1])
    # LSA topics + KMeans clusters on titles (clustering = taught approach)
    sb = SparseBuilder(use_char=False, use_auth=False)
    Xa = sb.wv.fit_transform(a.tnorm); Xb = sb.wv.transform(b.tnorm)
    svd = TruncatedSVD(svd_k, random_state=seed).fit(Xa)
    Za, Zb = svd.transform(Xa), svd.transform(Xb)
    Za /= np.linalg.norm(Za, axis=1, keepdims=True) + 1e-9; Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-9
    km = KMeans(n_clusters, n_init=10, random_state=seed).fit(Za)
    ca, cb = km.predict(Za), km.predict(Zb)
    # cluster target encoding: inner K-fold for a, full fit for b
    g = a.Label.mean(); cte = np.zeros(len(a)); yv = a.Label.values
    for ti, vi in KFold(n_inner, shuffle=True, random_state=seed + 11).split(a):
        s_ = pd.DataFrame({"c": ca[ti], "y": yv[ti]}).groupby("c").y.agg(["sum", "count"])
        cte[vi] = [(s_.loc[c, "sum"] + 5 * g) / (s_.loc[c, "count"] + 5) if c in s_.index else g for c in ca[vi]]
    A["clu_te"] = cte
    s_ = pd.DataFrame({"c": ca, "y": yv}).groupby("c").y.agg(["sum", "count"])
    B["clu_te"] = [(s_.loc[c, "sum"] + 5 * g) / (s_.loc[c, "count"] + 5) if c in s_.index else g for c in cb]
    for k in range(min(svd_k, 10)):
        A[f"svd{k}"] = Za[:, k]; B[f"svd{k}"] = Zb[:, k]
    # metadata
    for df, D in ((a, A), (b, B)):
        D["year"] = df.year.values; D["n_auth"] = df.n_auth.values; D["is_s2"] = df.is_s2.values
        D["title_len"] = df.title_len.values
        for v in ["cav", "iclp", "kr", "lics", "lpnmr"]:
            D["v_" + v] = (df.venue == v).astype(int).values
    return A, B


def lgb_fp(target="Label", params=None, n_rounds=300, seed=0, return_both=False):
    p = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=30,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=seed)
    if params: p.update(params)
    def f(a, b):
        A, B = level1(a, b, seed=seed)
        y = a.Label.values if target == "Label" else (a.Label.values > 1).astype(int)
        if target != "Label": p["objective"] = "binary"
        m = lgb.train(p, lgb.Dataset(A, y), n_rounds)
        return m.predict(B)
    return f


def stack_ridge_fp(seed=0):
    """Level-2 linear model on stacked features (more stable than trees on 2k rows)."""
    from sklearn.preprocessing import StandardScaler
    def f(a, b):
        A, B = level1(a, b, seed=seed)
        sc = StandardScaler().fit(A)
        return Ridge(alpha=10).fit(sc.transform(A), a.Label).predict(sc.transform(B))
    return f
