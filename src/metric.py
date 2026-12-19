"""Exact re-implementation of the competition metric (Evaluation tab)."""
import numpy as np


def score_split(ids, priority, y, return_parts=False):
    ids = np.asarray(ids); priority = np.asarray(priority, float); y = np.asarray(y)
    n_pos_total = int((y > 1).sum())
    sel = priority > 0
    if sel.sum() == 0 or n_pos_total == 0:
        return (0.0, 0.0, 0.0) if return_parts else 0.0
    sid, sp, sy = ids[sel], priority[sel], y[sel]
    # sort by descending priority, ties by ascending id treated as text
    order = sorted(range(len(sid)), key=lambda i: (-sp[i], str(sid[i])))
    sy = sy[order]
    r = np.arange(1, len(sy) + 1)
    w = 1.0 / np.log2(r + 1)
    g = (sy - 1) / 4.0
    Q = float((w * g).sum() / w.sum())
    R = float((sy > 1).sum() / n_pos_total)
    F = 0.0 if Q == 0 or R == 0 else 2 * Q * R / (Q + R)
    return (F, Q, R) if return_parts else F


def simulate(df, priority_col, n_iter=400, size=298, seed=0, strata=None):
    """Average metric over random pseudo-splits of `size` papers drawn from df
    (df must contain id, Label and priority_col). If strata is a dict
    venue->count, each pseudo-split is drawn with that venue composition."""
    rng = np.random.default_rng(seed)
    out = []
    groups = {v: g.index.values for v, g in df.groupby("venue")} if strata else None
    for _ in range(n_iter):
        if strata:
            idx = np.concatenate([rng.choice(groups[v], size=c, replace=False)
                                  for v, c in strata.items()])
        else:
            idx = rng.choice(df.index.values, size=size, replace=False)
        s = df.loc[idx]
        out.append(score_split(s["id"].values, s[priority_col].values, s["Label"].values, True))
    out = np.array(out)
    return out.mean(0), out[:, 0].std()
