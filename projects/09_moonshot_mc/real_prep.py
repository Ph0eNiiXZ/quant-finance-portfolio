"""Project 09, step 5: next-day-fill monthly returns for the real stock panel.

The panel's fwd1 runs from the signal month-end close to the next month-end close (a same-close fill).
Here fwd1d runs from the close of the first trading day after the month-end to the close of the first
trading day after the next month-end, i.e. the trade happens one day after the signal, like the engine.
Writes real_panel.parquet (panel signals + fwd1d).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import warnings

import numpy as np
import pandas as pd

REPO = ROOT
PX = os.path.join(ROOT, ".cache", "qdata", "px")  # the daily price cache that project 07 uses
warnings.filterwarnings("ignore")

D = pd.read_parquet(f"{REPO}/projects/07_moonshot/data_moon.parquet")
D["month"] = pd.to_datetime(D.month)
cols = ["ticker", "month", "mcap", "fwd1", "vol63", "mom12_1", "rev_g", "gpa", "log_mcap", "up36"]
cols += [c for c in D.columns if c.startswith("r_")]
D = D[cols]


def lagged(t, months):
    f = f"{PX}/{t}.parquet"
    if not os.path.exists(f):
        return None
    a = pd.read_parquet(f).adj.astype(float).dropna()
    a = a[~a.index.duplicated()].sort_index()
    idx = a.index.values
    # first trading day strictly after each month-end
    pos = np.searchsorted(idx, (months + pd.Timedelta(days=1)).values)
    p = np.where(pos < len(a), a.values[np.minimum(pos, len(a) - 1)], np.nan)
    s = pd.Series(p, index=months)
    return s


out = []
for t, g in D.groupby("ticker"):
    months = pd.DatetimeIndex(sorted(g.month.unique()))
    allm = pd.date_range(months.min(), months.max() + pd.offsets.MonthEnd(1), freq="ME")
    s = lagged(t, allm)
    if s is None:
        continue
    f = s.shift(-1) / s - 1
    out.append(pd.DataFrame({"ticker": t, "month": allm, "fwd1d": f.values}))
F = pd.concat(out)
D = D.merge(F, on=["ticker", "month"], how="left")
D["fwd1d"] = D.fwd1d.clip(-0.95, 3.0)
D.to_parquet(f"{HERE}/real_panel.parquet")
print(
    len(D),
    "rows; fwd1d coverage",
    D.fwd1d.notna().mean().round(3),
    "corr with fwd1",
    D[["fwd1", "fwd1d"]].corr().iloc[0, 1].round(3),
)
