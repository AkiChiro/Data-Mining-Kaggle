import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from external import load_openalex, attach
from cv import oof, report
from emb_models import *
from scipy.stats import rankdata
oa = load_openalex("data/external/openalex.jsonl")
tr = attach(add_basic(load_train("data/train.csv")), oa).reset_index(drop=True)
E = "cache/emb/"; S = (0, 1, 2)
names = ["minilm_title", "minilm12_title", "bgesmall_title", "bgebase_title", "e5base_title", "gtebase_title",
         "paraminilm_title", "mqaminilm_title", "mpnet_title", "specter_title"]
res = {}
# kernel scale differs by model (cosine sims concentrate differently), so try 2 gammas
for nm in names:
    best = None
    for g in [1.0, 2.0]:
        o = oof(tr, emb_krr_fp([E + nm + ".npy"], 0.3, g), seeds=S)
        t = report(tr, f"krr {nm} g={g}", o)
        if best is None or t.F.max() > best[0]: best = (t.F.max(), g, o)
    res[nm] = best
np.save("cache/oof/oof_exp10.npy", {k: (v[0], v[1], v[2]) for k, v in res.items()}, allow_pickle=True)
