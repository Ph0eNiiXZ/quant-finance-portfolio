"""Project 07, step 1: labels and extra daily price/volume features, added to the project-06 monthly panel.

Labels, from each month-end close (all look forward, used only as targets):
  up36 / up60  highest close in the next 756 / 1260 trading days divided by today's close
               (the main target is up36 >= 10: a "10x within 3 years")
  up6, up12    the same over 126 / 252 days;  dn6 = lowest close in the next 126 days / today's
  fwd6, fwd36  plain return 126 / 756 days later
Features (all look backward): distance to the 52-week high and low, volume surge, 5-day return,
21-day volatility, count of +10% days, return skew, years since listing.

Needs: projects/06_ml_ranker/data/panel.parquet and the daily price cache in .cache/qdata/px
Writes: data_moon.parquet
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
QD = os.path.join(ROOT, ".cache", "qdata")  # raw download cache

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

H = HERE
PX = os.path.join(QD, "px")
warnings.filterwarnings("ignore")
P = pd.read_parquet(os.path.join(H, "..", "06_ml_ranker", "data", "panel.parquet"))
P["month"] = pd.to_datetime(P.month)


def one(t):
    f = f"{PX}/{t}.parquet"
    if not os.path.exists(f):
        return None
    d = pd.read_parquet(f)
    if len(d) < 300:
        return None
    a = d.adj.astype(float)
    v = d.v.astype(float).fillna(0)
    r = a.pct_change()
    n = len(a)
    A = a.values

    def fmax(h):
        s = pd.Series(A[::-1]).rolling(h, min_periods=1).max().values[::-1]  # max of a[i..i+h-1]
        out = np.full(n, np.nan)
        out[:-1] = s[1:]  # max over next h days
        out[n - h :] = np.nan
        return out

    def fmin(h):
        s = pd.Series(A[::-1]).rolling(h, min_periods=1).min().values[::-1]
        out = np.full(n, np.nan)
        out[:-1] = s[1:]
        out[n - h :] = np.nan
        return out

    f = pd.DataFrame(index=a.index)
    f["up6"] = fmax(126) / A
    f["up12"] = fmax(252) / A
    f["up36"] = fmax(756) / A
    f["up60"] = fmax(1260) / A
    f["dn6"] = fmin(126) / A
    f["fwd36"] = pd.Series(A).shift(-756).values / A
    f["fwd6"] = pd.Series(A).shift(-126).values / A
    f["dist52"] = a / a.rolling(252, min_periods=120).max()
    f["dist52lo"] = a / a.rolling(252, min_periods=120).min()
    f["vsurge"] = v.rolling(21).mean() / (v.rolling(126).mean() + 1)
    f["ret5"] = a / a.shift(5) - 1
    f["vol21"] = r.rolling(21).std() * np.sqrt(252)
    f["big10"] = (r > 0.10).rolling(126).sum()
    f["skew126"] = r.rolling(126).skew()
    f["age"] = np.arange(n) / 252.0
    m = f.resample("ME").last()
    m["ticker"] = t
    return m.reset_index(names="month")


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        parts = [x for x in ex.map(one, P.ticker.unique(), chunksize=20) if x is not None]
    F = pd.concat(parts)
    D = P.merge(F, on=["ticker", "month"], how="left")
    D.to_parquet(os.path.join(H, "data_moon.parquet"))
    lab = D.dropna(subset=["up6"])
    print(D.shape, "labelled rows", len(lab))
    print(
        "base rate doubles in 6m: %.3f, 12m: %.3f, halves in 6m: %.3f"
        % ((lab.up6 >= 2).mean(), (D.dropna(subset=["up12"]).up12 >= 2).mean(), (lab.dn6 <= 0.5).mean())
    )
    for c, k in [("up36", 10), ("up60", 10), ("up36", 5)]:
        x = D.dropna(subset=[c])
        print(
            c,
            k,
            "x rate %.4f" % ((x[c] >= k).mean()),
            "stocks ever:",
            x[x[c] >= k].ticker.nunique(),
            "of",
            x.ticker.nunique(),
        )
    print(lab.groupby(lab.month.dt.year).apply(lambda g: (g.up6 >= 2).mean()).round(3).to_string())
