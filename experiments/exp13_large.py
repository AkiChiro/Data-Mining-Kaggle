import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, os
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import oof, report
from emb_models import *
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
E = "cache/emb/"; S = (0, 1, 2)
names = sys.argv[1:]
store = "cache/oof/oof_exp13.npy"
res = np.load(store, allow_pickle=True).item() if os.path.exists(store) else {}
for nm in names:
    best = None
    for g in [0.7, 1.0, 1.5]:
        o = oof(tr, emb_krr_fp([E + nm + ".npy"], 0.3, g), seeds=S)
        t = report(tr, f"krr {nm} g={g}", o)
        if best is None or t.F.max() > best[0]: best = (t.F.max(), g, o)
    res[nm] = best
np.save(store, res, allow_pickle=True)
