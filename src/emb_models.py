import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_ridge import KernelRidge

_cache = {}
def load_emb(path):
    if path not in _cache:
        d = np.load(path, allow_pickle=True).item()
        _cache[path] = dict(zip(d["id"], d["E"]))
    return _cache[path]

def emb_matrix(df, paths):
    mats = []
    for p in paths:
        m = load_emb(p); mats.append(np.vstack([m[i] for i in df.id.values]))
    return np.hstack(mats)

def meta(df):
    V = np.c_[[(df.venue == v).values for v in ["cav", "iclp", "kr", "lics", "lpnmr"]]].T.astype(float)
    return np.c_[V, df.has_auth.values, (df.year.values - 2020) / 5.0]

def emb_ridge_fp(paths, alpha=3.0, meta_w=1.0):
    def f(a, b):
        A = np.c_[emb_matrix(a, paths), meta(a) * meta_w]; B = np.c_[emb_matrix(b, paths), meta(b) * meta_w]
        return Ridge(alpha=alpha).fit(A, a.Label).predict(B)
    return f

def emb_krr_fp(paths, alpha=1.0, gamma=1.0, meta_w=0.5):
    """RBF kernel ridge on embeddings (+ venue one-hot)."""
    def f(a, b):
        A = np.c_[emb_matrix(a, paths), meta(a) * meta_w]; B = np.c_[emb_matrix(b, paths), meta(b) * meta_w]
        mu = a.Label.mean()
        return KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(A, a.Label - mu).predict(B) + mu
    return f

def emb_knn_fp(paths, k=30, temp=20.0):
    def f(a, b):
        A = emb_matrix(a, paths); B = emb_matrix(b, paths)
        A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
        S = B @ A.T; idx = np.argsort(-S, 1)[:, :k]
        w = np.exp(temp * np.take_along_axis(S, idx, 1)); y = a.Label.values[idx]
        return (w * y).sum(1) / w.sum(1)
    return f


def emb_krr_target_fp(paths, target_fn, alpha=0.3, gamma=1.0, meta_w=0.5):
    """Kernel ridge on an arbitrary transformed target (e.g. 1[y>1] or gain^2)."""
    def f(a, b):
        A = np.c_[emb_matrix(a, paths), meta(a) * meta_w]; B = np.c_[emb_matrix(b, paths), meta(b) * meta_w]
        t = target_fn(a.Label.values).astype(float); mu = t.mean()
        return KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(A, t - mu).predict(B) + mu
    return f
