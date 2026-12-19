"""Day-1b submissions: OpenAlex-augmented sparse ridge + kernel ridge on sentence embeddings."""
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
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
te = attach(add_basic(load_test("data/test.csv")), oa).reset_index(drop=True)
ss = pd.read_csv("data/sample_submission.csv")

def sparseX(a, b):
    sb = SparseBuilderX(abs_w=0.6); X = sb.fit_transform(a)
    return Ridge(alpha=5).fit(X, a.Label).predict(sb.transform(b))

comps = {"sparseX": sparseX(tr, te),
         "krr_minilm": emb_krr_fp([E + "minilm_title.npy"], 0.3, 1.0)(tr, te)}
extra = sys.argv[1:]  # optional extra embedding files for KRR, e.g. specter_titleabs:0.3:0.7
for spec in extra:
    f, a, g = spec.split(":"); comps["krr_" + f] = emb_krr_fp([E + f + ".npy"], float(a), float(g))(tr, te)
np.save("cache/test_scores_v2.npy", comps, allow_pickle=True)
rk = lambda x: rankdata(x) / len(x)

def write(name, score, frac):
    sub = pd.DataFrame({"id": te.id.values, "priority": to_priority(score, frac)})
    sub = ss[["id"]].merge(sub, on="id", how="left"); check(sub, te.id)
    sub.to_csv("out/" + name, index=False)
    print(name, "recommended", int((sub.priority > 0).sum()))

if __name__ == "__main__":
    write("day1_D_krrminilm_sparseX_f0625.csv", 0.5 * rk(comps["krr_minilm"]) + 0.5 * rk(comps["sparseX"]), 0.625)
    print({k: np.round(np.corrcoef(v, comps["sparseX"])[0, 1], 3) for k, v in comps.items()})
