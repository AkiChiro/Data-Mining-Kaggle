"""(1) Level-2 stacking of seed-0 OOF predictions, evaluated with a second CV.
(2) KRR trained with iclp papers down-weighted (test has no iclp)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import best_fraction, oof, folds
from emb_models import emb_matrix, meta
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
FTN = ["bgesmall", "minilm12", "e5small", "minilm6", "paraminilm"]
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item(); r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda x: rankdata(x) / len(x)
cols = {k: rk(r10[k][2][0]) for k in TOP6}; cols["sparseX"] = rk(r8["sparseX"][0])
for n in FTN: cols["ft_" + n] = rk(np.load(f"cache/ft/{n}_s0.npy"))
X = pd.DataFrame(cols)
E = 0.7 * X[TOP6].mean(1) + 0.3 * X["sparseX"]; FT5 = X[["ft_" + n for n in FTN]].mean(1)
L = (0.5 * E + 0.5 * FT5).values
fr = np.arange(0.525, 0.626, 0.025)
def plateau(s): return best_fraction(tr, np.asarray(s), fracs=fr, n_iter=600).F.mean()
print("L recipe (fixed 0.5/0.5)      plateau F =", round(plateau(L), 4))
# second-level CV with different fold seed (7) so level-2 weights are learned out-of-fold
for alpha in [1.0, 10.0, 100.0]:
    st = np.zeros(len(tr))
    for ti, vi in folds(tr, 5, 7):
        m = Ridge(alpha=alpha, positive=True).fit(X.iloc[ti], tr.Label.iloc[ti]); st[vi] = m.predict(X.iloc[vi])
    m = Ridge(alpha=alpha, positive=True).fit(X, tr.Label)
    print(f"stack ridge alpha={alpha:<6} plateau F = {plateau(st):.4f} | weights:", dict(zip(X.columns, np.round(m.coef_ / m.coef_.sum(), 2))))
# (2) iclp down-weighting for KRR on bge-small embedding (3 seeds)
E_ = "cache/emb/"
def krr_w(w_iclp):
    def f(a, b):
        A = np.c_[emb_matrix(a, [E_ + "bgesmall_title.npy"]), meta(a) * 0.5]; B = np.c_[emb_matrix(b, [E_ + "bgesmall_title.npy"]), meta(b) * 0.5]
        sw = np.where(a.venue == "iclp", w_iclp, 1.0); mu = np.average(a.Label, weights=sw)
        return KernelRidge(alpha=0.3, kernel="rbf", gamma=1.0).fit(A, a.Label - mu, sample_weight=sw).predict(B) + mu
    return f
for w in [1.0, 0.5, 0.2]:
    o = oof(tr, krr_w(w), seeds=(0, 1, 2))
    vals = [best_fraction(tr, o[i], fracs=fr, n_iter=400, seed=i).F.mean() for i in range(3)]
    print(f"KRR bge-small, iclp weight {w}: plateau F = {np.mean(vals):.4f}")
