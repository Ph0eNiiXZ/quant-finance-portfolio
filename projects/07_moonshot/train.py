"""Project 7, step 2: can anything known at a month-end flag a future 10x (within 3 years)?
Walk-forward: refit each January Y (2014-2023) only on months whose 3-year label was fully known by then
(month <= January Y minus 37 months).
Models: volatility-only, small-size-only, logistic, LightGBM. Targets: 10x in 3y (main), 5x in 3y (more examples)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import warnings

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
H = HERE
D = pd.read_parquet(os.path.join(H, "data_moon.parquet"))
NEW = ["dist52", "dist52lo", "vsurge", "ret5", "vol21", "big10", "skew126", "age"]
for c in NEW:
    D["r_" + c] = D.groupby("month")[c].rank(pct=True)
FEAT = [c for c in D.columns if c.startswith("r_")]
D = D.dropna(subset=["up36"]).copy()
D["y10"] = (D.up36 >= 10).astype(int)
D["y5"] = (D.up36 >= 5).astype(int)
D[FEAT] = D[FEAT].fillna(0.5)
out = []
for Y in range(2014, 2024):
    test = D[D.month.dt.year == Y]
    cut = pd.Timestamp(f"{Y}-01-01") - pd.DateOffset(months=37)  # label of a month needs 36 months to be known
    tr = D[D.month <= cut]
    s = test[["ticker", "month", "up36", "fwd36", "dn6", "y10", "y5", "r_vol63", "r_log_mcap"]].copy()
    s["p_vol"] = test.r_vol63
    s["p_small"] = 1 - test.r_log_mcap
    for tgt in ["y10", "y5"]:
        lr = LogisticRegression(C=0.1, max_iter=500, class_weight="balanced").fit(tr[FEAT], tr[tgt])
        s[f"p_lr_{tgt}"] = lr.predict_proba(test[FEAT])[:, 1]
        m = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=20,
            verbose=-1,
        )
        m.fit(tr[FEAT], tr[tgt])
        s[f"p_gb_{tgt}"] = m.predict_proba(test[FEAT])[:, 1]
    out.append(s)
    print(Y, len(tr), len(test), "pos10 test", test.y10.sum(), flush=True)
S = pd.concat(out)
S.to_parquet(os.path.join(H, "preds.parquet"))
# feature importance of the last model fitted (5x target, test year 2023)
imp = pd.Series(m.feature_importances_, FEAT).sort_values(ascending=False)
imp.to_csv(os.path.join(H, "lgbm_importance.csv"))
