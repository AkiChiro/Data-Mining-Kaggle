"""Ensemble E (seed-0 folds) with several fine-tuned models (seed-0 folds)."""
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
E = (0.7 * sum(rk(r10[k][2][0]) for k in TOP6) / 6 + 0.3 * rk(r8["sparseX"][0]))[None]
fts = {n: rk(np.load(f"cache/ft/{n}_s0.npy")) for n in sys.argv[1:]}
FT = sum(fts.values())[None] / len(fts)
report(tr, "E", E)
report(tr, f"avg FT {list(fts)}", FT)
for w in [0.25, 0.4, 0.5, 0.6]:
    report(tr, f"(1-{w})E + {w} avgFT", (1 - w) * E + w * FT)
