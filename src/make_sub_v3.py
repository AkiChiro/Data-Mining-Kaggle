"""Ensemble: kernel ridge (RBF) on 6 pretrained title embeddings + OpenAlex-augmented sparse ridge."""
import os; os.makedirs("out", exist_ok=True)
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from io_utils import load_train, load_test
from features import add_basic, SparseBuilderX
from external import load_openalex, attach
from emb_models import emb_krr_fp
from sklearn.linear_model import Ridge
from make_sub import to_priority, check

E = "cache/emb/"
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
te = attach(add_basic(load_test("data/test.csv")), oa).reset_index(drop=True)
ss = pd.read_csv("data/sample_submission.csv")
rk = lambda x: rankdata(x) / len(x)

sb = SparseBuilderX(abs_w=0.6); X = sb.fit_transform(tr)
s_sparse = Ridge(alpha=5).fit(X, tr.Label).predict(sb.transform(te))
s_emb = {n: emb_krr_fp([E + n + ".npy"], 0.3, 1.0)(tr, te) for n in TOP6}
score = 0.7 * np.mean([rk(v) for v in s_emb.values()], axis=0) + 0.3 * rk(s_sparse)
np.save("cache/test_scores_v3.npy", dict(sparse=s_sparse, **s_emb), allow_pickle=True)
for name, frac in [("day1_E_ens6emb_sparseX_f0650.csv", 0.65)]:
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(score, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left"); check(sub, te.id)
    sub.to_csv("out/" + name, index=False)
    print(name, "recommended", int((sub.priority > 0).sum()))
d1 = pd.read_csv("submissions/day1_A_ridge_f0625.csv").merge(pd.read_csv("submissions/day1_E_ens6emb_sparseX_f0650.csv"), on="id")
print("overlap of recommended sets A vs E:", int(((d1.priority_x > 0) & (d1.priority_y > 0)).sum()),
      "spearman(all):", round(d1[["priority_x", "priority_y"]].corr("spearman").iloc[0, 1], 3))
