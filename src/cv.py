"""Cross-validation helpers and evaluation under test-like pseudo-splits."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from metric import simulate, score_split

# venue composition of one hidden split (596 test papers / 2)
TEST_STRATA = {"cav": 110, "lics": 94, "kr": 75, "lpnmr": 19}


def folds(df, n_splits=5, seed=0):
    groups = df["tnorm"].str.replace(r"\s+", " ", regex=True).str.strip()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strat = df["venue"] + "_" + df["Label"].astype(str)
    return list(skf.split(df, strat, groups))


def oof(df, fit_predict, seeds=(0, 1, 2), n_splits=5):
    """fit_predict(train_df, valid_df) -> np.array of scores for valid_df.
    Returns array (n_seeds, n) of out-of-fold predictions."""
    out = np.zeros((len(seeds), len(df)))
    for si, s in enumerate(seeds):
        for tr_idx, va_idx in folds(df, n_splits, s):
            out[si, va_idx] = fit_predict(df.iloc[tr_idx], df.iloc[va_idx])
    return out


def best_fraction(df, score, fracs=np.arange(0.40, 1.001, 0.025), n_iter=300, seed=0):
    """Given a ranking score, include the top `frac` (by global quantile) and
    measure the metric on test-like pseudo-splits from non-iclp papers."""
    d = df[df.venue != "iclp"].copy()
    d["s"] = score[d.index.values] if len(score) == len(df) else score
    res = []
    for f in fracs:
        thr = np.quantile(d["s"], 1 - f) if f < 1 else -np.inf
        d["prio"] = np.where(d["s"] >= thr, d["s"] - d["s"].min() + 1, 0.0)
        (F, Q, R), sd = simulate(d, "prio", n_iter=n_iter, seed=seed, strata=TEST_STRATA)
        res.append((round(f, 3), F, Q, R, sd))
    return pd.DataFrame(res, columns=["frac", "F", "Q", "R", "sd"])


def report(df, name, score_mat, n_iter=300):
    """score_mat: (n_seeds, n). Evaluate each seed's OOF and average."""
    tabs = [best_fraction(df, s, n_iter=n_iter, seed=i) for i, s in enumerate(score_mat)]
    t = pd.concat(tabs).groupby("frac").mean().reset_index()
    b = t.loc[t.F.idxmax()]
    print(f"{name:40s} bestF={b.F:.4f} (Q={b.Q:.3f} R={b.R:.3f}) frac={b.frac:.3f} | F@all={t.F.iloc[-1]:.4f}")
    return t


def best_fraction2(df, select_score, order_score, fracs=np.arange(0.5, 0.801, 0.025), n_iter=300, seed=0):
    """Select the top `frac` by select_score, order the selected papers by order_score."""
    d = df[df.venue != "iclp"].copy()
    d["sel"] = select_score[d.index.values]; d["ord"] = order_score[d.index.values]
    o = d["ord"] - d["ord"].min() + 1
    res = []
    for f in fracs:
        thr = np.quantile(d["sel"], 1 - f)
        d["prio"] = np.where(d["sel"] >= thr, o, 0.0)
        (F, Q, R), sd = simulate(d, "prio", n_iter=n_iter, seed=seed, strata=TEST_STRATA)
        res.append((round(f, 3), F, Q, R, sd))
    return pd.DataFrame(res, columns=["frac", "F", "Q", "R", "sd"])


def report2(df, name, sel_mat, ord_mat, n_iter=300):
    tabs = [best_fraction2(df, s, o, n_iter=n_iter, seed=i) for i, (s, o) in enumerate(zip(sel_mat, ord_mat))]
    t = pd.concat(tabs).groupby("frac").mean().reset_index()
    b = t.loc[t.F.idxmax()]
    print(f"{name:40s} bestF={b.F:.4f} (Q={b.Q:.3f} R={b.R:.3f}) frac={b.frac:.3f}")
    return t
