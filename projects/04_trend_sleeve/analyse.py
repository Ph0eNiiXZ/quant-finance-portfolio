"""Project 04, step 2: score all 36 core + trend-sleeve versions (end value, Sharpe, crash falls), trend's behaviour
in QQQ's worst months, honesty report, and the real managed-futures ETF (DBMF) check.

Needs: runs.pkl and runs_dbmf.pkl (from trend.py). Writes: scores.csv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import pickle
import re

import pandas as pd

import honesty_kit as hk
from data import px

RES = pickle.load(open("runs.pkl", "rb"))
idx = RES["QQQ buy and hold"]["tw"].index
rf_m = ((px("^IRX") / 100 / 252).reindex(idx).ffill().fillna(0.0001) + 1).resample("ME").prod() - 1
M = pd.DataFrame({n: x["tw"].resample("ME").last().pct_change() for n, x in RES.items()}).iloc[1:-1]
X = M.sub(rf_m.reindex(M.index), axis=0)
crash = {
    "2008": ("2007-10-09", "2009-03-09"),
    "2020": ("2020-02-19", "2020-03-23"),
    "2022": ("2021-11-19", "2022-12-30"),
    "2025": ("2025-02-19", "2025-04-08"),
}


def cdd(tw, a, b):
    s = tw.loc[a:b]
    return (s / s.cummax() - 1).min()


q = RES["QQQ buy and hold"]["end"]
c = RES["Core alone"]["end"]
rows = {}
for n, x in RES.items():
    r = dict(
        end=x["end"],
        vs_QQQ=x["end"] / q - 1,
        vs_core=x["end"] / c - 1,
        cagr=x["cagr"],
        maxDD=x["dd"],
        worst_paid=x["worst_paid"],
        sharpe=hk.sharpe(X[n]),
        turn=x["turn"],
    )
    for k, (a, b) in crash.items():
        r["dd" + k] = cdd(x["tw"], a, b)
    rows[n] = r
T = pd.DataFrame(rows).T
T.to_csv("scores.csv")
pd.set_option("display.width", 250)
base = ["QQQ buy and hold", "SPY buy and hold", "Core alone"]
print("== Benchmarks and trend sleeves on their own (from Jun 2007)")
print(T.loc[base + [i for i in T.index if i.endswith("(alone)")]].round(3).to_string())
print("\n== Core + trend sleeve, by sleeve size (12 trend variants each)")
for sz in (10, 20, 30):
    rr = T[[bool(re.search(rf" {sz}$", i)) and i.startswith("core") for i in T.index]]
    print(
        f"\n-- {sz}% sleeve: beats core on end value {int((rr.vs_core > 0).sum())}/12, on Sharpe {int((rr.sharpe > T.loc['Core alone', 'sharpe']).sum())}/12, "
        f"shallower max fall {int((rr.maxDD > T.loc['Core alone', 'maxDD']).sum())}/12; beats QQQ DCA {int((rr.vs_QQQ > 0).sum())}/12"
    )
    print(
        rr[
            [
                "end",
                "vs_QQQ",
                "vs_core",
                "cagr",
                "maxDD",
                "worst_paid",
                "sharpe",
                "dd2008",
                "dd2020",
                "dd2022",
                "dd2025",
            ]
        ]
        .sort_values("end", ascending=False)
        .round(3)
        .to_string()
    )
print("\n== Crash table, core alone vs QQQ:")
print(T.loc[base, ["dd2008", "dd2020", "dd2022", "dd2025"]].round(3).to_string())
tr = [i for i in X if i.endswith("(alone)")]
print("\n== Trend sleeve vs QQQ: monthly correlation and return in QQQ's 20 worst months")
w = X["QQQ buy and hold"].nsmallest(20).index
for t in tr:
    print(
        f"  {t:32} corr {X[t].corr(X['QQQ buy and hold']):+.2f}   avg in QQQ worst months {X.loc[w, t].mean():+.1%} (QQQ {X.loc[w, 'QQQ buy and hold'].mean():+.1%})"
    )
combos = [i for i in X if i.startswith("core ")]
best = max(combos, key=lambda n: hk.sharpe(X[n]))
print()
o = hk.report(f"Best-looking combo: {best}", X[best], X["Core alone"], M=X[combos + ["Core alone"]])
o2 = hk.report(
    "Plain choice: core 80 + trend U8 12m iv 20",
    X["core 80 + trend U8 12m iv 20"],
    X["Core alone"],
    M=X[combos + ["Core alone"]],
)
R2 = pickle.load(open("runs_dbmf.pkl", "rb"))
print("\n== Real managed-futures ETF check, from Jul 2019 (DCA end value)")
q2 = R2["QQQ buy and hold"]["end"]
for n, x in R2.items():
    print(
        f"  {n:32} end {x['end']:>9,.0f} ({x['end'] / q2 - 1:+.1%} vs QQQ)  max fall {x['dd']:.0%}  2022 fall {cdd(x['tw'], *crash['2022']):.0%}"
    )
