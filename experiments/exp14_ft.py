import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import report
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
TOP6 = ["bgesmall_title", "bgebase_title", "e5base_title", "minilm12_title", "paraminilm_title", "minilm_title"]
r10 = np.load("cache/oof/oof_exp10.npy", allow_pickle=True).item(); r8 = np.load("cache/oof/oof_exp08.npy", allow_pickle=True).item()
rk = lambda x: rankdata(x) / len(x)
seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
ft = np.vstack([np.load(f"cache/ft/{sys.argv[1]}_s{s}.npy") for s in seeds])
emb6 = np.vstack([sum(rk(r10[k][2][s]) for k in TOP6) / 6 for s in seeds])
sp = np.vstack([rk(r8["sparseX"][s]) for s in seeds])
E = 0.7 * emb6 + 0.3 * sp
ftr = np.vstack([rk(x) for x in ft])
print("corr(ft, E) =", np.round(np.corrcoef(ft[0], E[0])[0, 1], 3))
report(tr, "E (same seeds)", E)
report(tr, f"FT {sys.argv[1]}", ft)
for w in [0.25, 0.4, 0.5, 0.6]:
    report(tr, f"(1-{w})*E + {w}*FT", (1 - w) * E + w * ftr)
