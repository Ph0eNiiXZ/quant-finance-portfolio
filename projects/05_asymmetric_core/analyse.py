"""Project 05, step 2: score the 11 asymmetric versions against the current rule on QQQ (2000+) and the Nasdaq-100
(1986+, includes 1987): end value, Sharpe by sub-period, falls in six crashes, honesty report.

Needs: runs.pkl (from asym.py). Writes: scores_QQQ_2000.csv, scores_NDX_1986.csv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import pickle

import numpy as np
import pandas as pd

import honesty_kit as hk
from data import px

out = pickle.load(open("runs.pkl", "rb"))
crash = {
    "1987": ("1987-08-25", "1987-12-04"),
    "2000-02": ("2000-03-24", "2002-10-09"),
    "2008": ("2007-10-31", "2009-03-09"),
    "2020": ("2020-02-19", "2020-03-23"),
    "2022": ("2021-11-19", "2022-12-30"),
    "2025": ("2025-02-19", "2025-04-08"),
}


def cdd(tw, a, b):
    s = tw.loc[a:b]
    return np.nan if len(s) < 3 else (s / s.cummax() - 1).min()


pd.set_option("display.width", 250)
for tag, RES in out.items():
    idx = RES["buy and hold"]["tw"].index
    rf_m = ((px("^IRX") / 100 / 252).reindex(idx).ffill().fillna(0.0001) + 1).resample("ME").prod() - 1
    M = pd.DataFrame({n: x["tw"].resample("ME").last().pct_change() for n, x in RES.items()}).iloc[1:-1]
    X = M.sub(rf_m.reindex(M.index), axis=0)
    b = RES["buy and hold"]["end"]
    c = RES["current (21d)"]["end"]
    rows = {}
    for n, x in RES.items():
        r = dict(
            end=x["end"],
            vs_index=x["end"] / b - 1,
            vs_current=x["end"] / c - 1,
            cagr=x["cagr"],
            maxDD=x["dd"],
            worst_paid=x["worst_paid"],
            turn=x["turn"],
            sharpe=hk.sharpe(X[n]),
            sh_early=hk.sharpe(X[n].loc[:"2012"]),
            sh_late=hk.sharpe(X[n].loc["2013":]),
        )
        for k, (a, bb) in crash.items():
            v = cdd(x["tw"], a, bb)
            if not np.isnan(v):
                r["dd" + k] = v
        rows[n] = r
    T = pd.DataFrame(rows).T.sort_values("end", ascending=False)
    T.to_csv(f"scores_{tag.replace(' ', '_')}.csv")
    print(f"\n==================== {tag} (DCA 265 USD/month, 0.16% broker costs)")
    print(T.round(3).to_string())
    fam = [n for n in X if n != "buy and hold"]
    alt = [n for n in fam if n != "current (21d)"]
    print(
        f"\nVersions beating current on end value: {(T.loc[alt, 'vs_current'] > 0).sum()}/{len(alt)}; on Sharpe: {(T.loc[alt, 'sharpe'] > T.loc['current (21d)', 'sharpe']).sum()}/{len(alt)}; "
        f"shallower max fall: {(T.loc[alt, 'maxDD'] > T.loc['current (21d)', 'maxDD']).sum()}/{len(alt)}"
    )
    best = max(alt, key=lambda n: hk.sharpe(X[n]))
    hk.report(
        f"{tag}: best-looking asymmetric version = {best}, vs current rule", X[best], X["current (21d)"], M=X[fam]
    )
