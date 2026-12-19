import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import report
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item(); r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda M: np.vstack([rankdata(x) / len(x) for x in M])
K = {k: rk(v[2]) for k, v in r10.items()}
sp = rk(r8["sparseX"])
top6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
all10 = list(K)
emb6 = sum(K[k] for k in top6) / 6; emb10 = sum(K[k] for k in all10) / 10
report(tr, "emb top6 avg", emb6)
report(tr, "emb all10 avg", emb10)
for w in [0.3, 0.4, 0.5]:
    report(tr, f"top6 avg + {w} sparseX", (1 - w) * emb6 + w * sp)
    report(tr, f"all10 avg + {w} sparseX", (1 - w) * emb10 + w * sp)
