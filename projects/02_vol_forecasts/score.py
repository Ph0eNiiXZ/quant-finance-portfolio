"""Project 02, step 2: forecast accuracy. QLIKE loss vs realised next-month variance, gain over the 21-day window,
block-bootstrap p-value, R^2 on logs and bias, for three periods.

Needs: forecasts.pkl (from forecasts.py). Writes: forecast_scores.csv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


import numpy as np
import pandas as pd

import honesty_kit as hk

F = pd.read_pickle("forecasts.pkl").dropna()
y = F.pop("target")


def qlike(f):
    return y / f - np.log(y / f) - 1


def mse_log(f):
    return (np.log(f) - np.log(y)) ** 2


rows = {}
for per, (a, b) in {
    "1993-2026": ("1993", "2026"),
    "2000-2026": ("2000", "2026"),
    "2016-2026": ("2016", "2026"),
}.items():
    s = slice(a, b)
    for k in F:
        L = qlike(F[k]).loc[s]
        Lb = qlike(F["hist21"]).loc[s]
        bt = hk.bootstrap_diff(Lb, L, "mean", n=3000, periods=1)  # positive = k beats hist21
        mz = np.corrcoef(np.log(F[k].loc[s]), np.log(y.loc[s]))[0, 1] ** 2
        rows[(per, k)] = dict(
            qlike=L.mean(),
            gain_vs_21d=1 - L.mean() / Lb.mean(),
            p_not_better=bt["p"],
            R2_log=mz,
            bias=np.exp((np.log(F[k].loc[s]) - np.log(y.loc[s])).mean() / 2) - 1,
        )
T = pd.DataFrame(rows).T
for per in T.index.levels[0]:
    print(
        f"\n== {per} ({len(y.loc[per[:4] : per[5:]])} months). QLIKE lower is better; gain = QLIKE cut vs 21-day; p = chance it is not really better; bias = forecast vol vs realised"
    )
    print(T.loc[per].sort_values("qlike").round(3).to_string())
T.to_csv("forecast_scores.csv")
