import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from io_utils import load_train
from features import add_basic
from cv import oof, report
from models import *

tr = add_basic(load_train("data/train.csv")).reset_index(drop=True)
S = (0,)
res = {}
res["ridge5"] = oof(tr, ridge_fp(5), seeds=S)
res["ridge5_noiclp_train"] = oof(tr, ridge_fp(5, train_filter=lambda d: d.venue != "iclp"), seeds=S)
res["multinom_eg"] = oof(tr, multinom_gain_fp(1.0), seeds=S)
res["lgb_reg"] = oof(tr, lgb_fp("Label"), seeds=S)
res["stack_ridge"] = oof(tr, stack_ridge_fp(), seeds=S)
for k, v in res.items():
    report(tr, k, v)
np.save("cache/oof/oof_exp02.npy", res, allow_pickle=True)
