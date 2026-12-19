import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from cv import oof, report
from models import *
tr = add_basic(load_train("data/train.csv")).reset_index(drop=True)
S=(0,)
res = np.load("cache/oof/oof_exp02.npy", allow_pickle=True).item()
res["lgb_reg_fix"] = oof(tr, lgb_fp("Label"), seeds=S)
res["lgb_bin_fix"] = oof(tr, lgb_fp("pos"), seeds=S)
res["stack_ridge_fix"] = oof(tr, stack_ridge_fp(), seeds=S)
for k in ["ridge5","lgb_reg_fix","lgb_bin_fix","stack_ridge_fix"]:
    report(tr, k, res[k])
from scipy.stats import rankdata
rk=lambda x: rankdata(x)/len(x)
report(tr, "blend ridge+lgb_reg", (rk(res["ridge5"][0])+rk(res["lgb_reg_fix"][0]))[None])
report(tr, "blend ridge+stack", (rk(res["ridge5"][0])+rk(res["stack_ridge_fix"][0]))[None])
np.save("cache/oof/oof_exp03.npy", res, allow_pickle=True)
