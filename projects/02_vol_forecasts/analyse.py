"""Project 02, step 4: score each forecast as the signal inside the strategy (end value, Sharpe, sub-periods),
bootstrap the Sharpe gap against the plain 21-day window, and run the honesty report.

Needs: strat_runs.pkl (from strat.py). Writes: strategy_scores.csv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import pickle

import pandas as pd

import honesty_kit as hk
from data import px

RES = pickle.load(open("strat_runs.pkl", "rb"))
rf = (px("^IRX") / 100).ffill() / 252
idx = RES["QQQ buy and hold"]["tw"].index
rf_m = ((rf.reindex(idx).ffill().fillna(0.02 / 252)) + 1).resample("ME").prod() - 1
M = pd.DataFrame({n: x["tw"].resample("ME").last().pct_change() for n, x in RES.items()}).iloc[1:-1]
X = M.sub(rf_m.reindex(M.index), axis=0)
q = RES["QQQ buy and hold"]["end"]
c = RES["hist21"]["end"]
T = pd.DataFrame(
    {
        n: dict(
            end=x["end"],
            vs_QQQ=x["end"] / q - 1,
            vs_current=x["end"] / c - 1,
            cagr=x["cagr"],
            maxDD=x["dd"],
            worst_paid=x["worst_paid"],
            turn=x["turn"],
            sharpe=hk.sharpe(X[n]),
            sh_00_15=hk.sharpe(X[n].loc[:"2015"]),
            sh_16_26=hk.sharpe(X[n].loc["2016":]),
        )
        for n, x in RES.items()
    }
).T
print(T.sort_values("sharpe", ascending=False).round(3).to_string())
T.to_csv("strategy_scores.csv")
print()
for pick in ("combo", "HAR", "GJR", "implied_raw", "combo matched", "HAR matched"):
    if pick not in X:
        continue
    b = hk.bootstrap_diff(X[pick], X["hist21"], "sharpe", n=3000)
    m = hk.bootstrap_diff(X[pick], X["hist21"], "mean", n=3000)
    print(
        f"{pick:16} vs current 21-day: Sharpe gap {b['diff']:+.3f} (95% {b['lo']:+.3f} to {b['hi']:+.3f}, chance <=0 {b['p']:.0%}); return gap {m['diff']:+.2%}/yr (chance <=0 {m['p']:.0%})"
    )
print()
fam = [c for c in X if c != "QQQ buy and hold"]
o = hk.report(
    "Best-looking forecast family (all 26 variants as trials): combo", X["combo"], X["QQQ buy and hold"], M=X[fam]
)
