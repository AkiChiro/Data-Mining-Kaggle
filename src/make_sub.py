"""Fit on full train, predict test, write id,priority CSVs."""
import os; os.makedirs("out", exist_ok=True)
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_train, load_test
from features import add_basic
from models import ridge_fp, lgb_fp


def to_priority(score, frac):
    """Top `frac` of test papers get priority in (0.1, 10]; the rest get 0."""
    r = rankdata(score, method="ordinal") / len(score)          # (0,1]
    keep = r > 1 - frac
    return np.where(keep, np.round(0.1 + 9.9 * (r - (1 - frac)) / frac, 6), 0.0)


def check(sub, test_ids):
    assert list(sub.columns) == ["id", "priority"]
    assert len(sub) == 596 and sub.id.is_unique and set(sub.id) == set(test_ids)
    assert np.isfinite(sub.priority).all() and (sub.priority >= 0).all()


if __name__ == "__main__":
    tr = add_basic(load_train("data/train.csv")).reset_index(drop=True)
    te = add_basic(load_test("data/test.csv")).reset_index(drop=True)
    ss = pd.read_csv("data/sample_submission.csv")
    s_ridge = ridge_fp(5)(tr, te)
    s_lgb = np.mean([lgb_fp("Label", seed=s)(tr, te) for s in range(3)], axis=0)
    s_blend = rankdata(s_ridge) + rankdata(s_lgb)
    np.save("cache/test_scores_day1.npy", {"ridge": s_ridge, "lgb": s_lgb}, allow_pickle=True)
    plan = [("day1_A_ridge_f0625.csv", s_ridge, 0.625),
            ("day1_B_ridge_f0750.csv", s_ridge, 0.75),
            ("day1_C_blend_f0650.csv", s_blend, 0.65)]
    for name, s, f in plan:
        sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(s, f)})
        sub = ss[["id"]].merge(sub, on="id", how="left")       # keep sample order
        check(sub, te.id)
        sub.to_csv("out/" + name, index=False)
        print(name, "recommended:", int((sub.priority > 0).sum()), "/ 596")
    print("pred label by venue (ridge):", pd.Series(s_ridge).groupby(te.venue).mean().round(2).to_dict())
