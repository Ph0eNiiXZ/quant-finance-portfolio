"""Project 7, step 3: score the 10x flags. Hit rate of the top picks, AUC, and the 'lottery ticket' test:
put the same small amount into each month's top-10 picks and hold 3 years, vs the same money in QQQ."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

H = HERE
S = pd.read_parquet(os.path.join(H, "preds.parquet"))
f = os.path.join(H, "qqq.parquet")
if not os.path.exists(f):
    j = requests.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/QQQ",
        params={"period1": 1167609600, "period2": 1900000000, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    ).json()["chart"]["result"][0]
    q = pd.Series(
        j["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(j["timestamp"], unit="s").normalize()
    )
    q.to_frame("adj").to_parquet(f)
q = pd.read_parquet(f).adj
qm = q.resample("ME").last()
q36 = (qm.shift(-36) / qm).rename("qqq36")
S = S.merge(q36, left_on="month", right_index=True, how="left")
S["fwd36"] = S.fwd36.clip(upper=200)
MODELS = {
    "random": None,
    "volatility only": "p_vol",
    "small size only": "p_small",
    "logistic (10x)": "p_lr_y10",
    "LightGBM (10x)": "p_gb_y10",
    "logistic (5x)": "p_lr_y5",
    "LightGBM (5x)": "p_gb_y5",
}
rng = np.random.default_rng(0)
S["p_rand"] = rng.random(len(S))
MODELS["random"] = "p_rand"
rows = []
for name, c in MODELS.items():
    auc = roc_auc_score(S.y10, S[c])
    auc5 = roc_auc_score(S.y5, S[c])
    yr = S.groupby(S.month.dt.year).apply(lambda g: roc_auc_score(g.y10, g[c]) if g.y10.nunique() > 1 else np.nan)
    for k in (10, 50):
        top = S.sort_values(c, ascending=False).groupby("month").head(k)
        rows.append(
            dict(
                model=name,
                top=k,
                auc_10x=auc,
                auc_5x=auc5,
                auc_worst_year=yr.min(),
                hit10x=top.y10.mean(),
                hit5x=top.y5.mean(),
                mean_x3y=top.fwd36.mean(),
                median_x3y=top.fwd36.median(),
                qqq_x3y=top.qqq36.mean(),
                lost_half=(top.fwd36 < 0.5).mean(),
                beat_qqq=(top.fwd36 > top.qqq36).mean(),
                halved_6m=(top.dn6 <= 0.5).mean(),
            )
        )
R = pd.DataFrame(rows)
base = dict(
    model="all stocks",
    top=0,
    hit10x=S.y10.mean(),
    hit5x=S.y5.mean(),
    mean_x3y=S.fwd36.mean(),
    median_x3y=S.fwd36.median(),
    qqq_x3y=S.qqq36.mean(),
    lost_half=(S.fwd36 < 0.5).mean(),
    beat_qqq=(S.fwd36 > S.qqq36).mean(),
    halved_6m=(S.dn6 <= 0.5).mean(),
)
R = pd.concat([pd.DataFrame([base]), R])
R.to_csv(os.path.join(H, "scores.csv"), index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
# per-year hit rate of LightGBM 10x top-10 vs base
top = S.sort_values("p_gb_y10", ascending=False).groupby("month").head(10)
print(
    pd.DataFrame(
        {
            "base": S.groupby(S.month.dt.year).y10.mean(),
            "gb_top10": top.groupby(top.month.dt.year).y10.mean(),
            "vol_top10": S.sort_values("p_vol", ascending=False)
            .groupby("month")
            .head(10)
            .pipe(lambda t: t.groupby(t.month.dt.year).y10.mean()),
        }
    )
    .round(3)
    .to_string()
)
# where did famous 10x names rank (percentile of LightGBM score that month)?
S["pct"] = S.groupby("month").p_gb_y10.rank(pct=True)
w = (
    S[S.y10 == 1]
    .groupby("ticker")
    .agg(first=("month", "min"), months=("month", "size"), best_pct=("pct", "max"), median_pct=("pct", "median"))
    .sort_values("months", ascending=False)
)
w.to_csv(os.path.join(H, "tenbaggers.csv"))
print(w.head(25).round(2).to_string())
print("tenbagger stocks:", len(w), "median of median pct", w.median_pct.median().round(2))
