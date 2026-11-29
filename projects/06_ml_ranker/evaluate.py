"""Project 06, step 5: evaluate the walk-forward predictions. Monthly rank IC, top-20/top-50 equal-weight portfolios
after costs, top-minus-bottom decile spreads, DCA end value vs QQQ, honesty report.

Needs: data/predictions.parquet (from train.py). Writes: portfolio_scores.csv, portfolio_returns.csv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import honesty_kit as hk

D = f"{HERE}/data"
from data import px

P = pd.read_parquet(f"{D}/predictions.parquet").dropna(subset=["fwd1"])
P["month"] = pd.to_datetime(P.month)
MODELS = [c for c in P if c.startswith("p_")]
COST = 0.0016  # broker fee incl. tax, one way
rf = (px("^IRX") / 100 / 12).resample("ME").last()
q = px("QQQ").resample("ME").last().pct_change().shift(-1)  # return over the month after each decision month
print(
    f"Test months {P.month.min().date()} to {P.month.max().date()}, avg stocks/month {P.groupby('month').size().mean():.0f}\n"
)
# ---- 1. information coefficient
rows = {}
for m in MODELS:
    ic = P.groupby("month").apply(lambda g: spearmanr(g[m], g.fwd1, nan_policy="omit")[0], include_groups=False)
    rows[m] = dict(
        IC=ic.mean(),
        t=ic.mean() / ic.std() * np.sqrt(len(ic)),
        pos=(ic > 0).mean(),
        IC_12_18=ic.loc[:"2018"].mean(),
        IC_19_26=ic.loc["2019":].mean(),
    )
print("== Monthly rank IC (prediction vs next-month return)")
print(pd.DataFrame(rows).T.round(4).to_string())


# ---- 2. portfolios
def port(m, top=None, bottom=False, dec=None):
    rets = []
    prev = set()
    turn = []
    for d, g in P.groupby("month"):
        g = g.sort_values(m, ascending=bottom)
        if dec is not None:
            n = len(g) // 10
            sel = g.iloc[:n] if dec == "top" else g.iloc[-n:]
        else:
            sel = g.iloc[:top]
        s = set(sel.ticker)
        t = 1 - len(s & prev) / max(len(s), 1) if prev else 1.0
        prev = s
        rets.append((d, sel.fwd1.mean() - 2 * COST * t))
        turn.append(t)
    return pd.Series(dict(rets)), np.mean(turn) * 12


R = {}
TURN = {}
for m in MODELS:
    for top in (20, 50):
        R[f"{m} top{top}"], TURN[f"{m} top{top}"] = port(m, top)
    t_, _ = port(m, dec="top")
    b_, _ = port(m, dec="bottom")
    R[f"{m} D10-D1"] = t_ - b_
R["EW universe"] = P.groupby("month").fwd1.mean()
R["QQQ"] = q.reindex(R["EW universe"].index)
Rt = pd.DataFrame(R)
Xs = Rt.sub(rf.reindex(Rt.index).fillna(0), axis=0)
summ = {}
for c in Rt:
    r = Rt[c].dropna()
    dca_v = 0.0
    for x in r:
        dca_v = (dca_v + 265) * (1 + x)
    summ[c] = dict(
        ann_ret=(1 + r).prod() ** (12 / len(r)) - 1,
        vol=r.std() * np.sqrt(12),
        sharpe=hk.sharpe(Xs[c].dropna()) if not c.endswith("D10-D1") else hk.sharpe(r),
        maxDD=((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min(),
        dca_end=dca_v,
        turnover=TURN.get(c, np.nan),
        ann_12_18=(1 + r.loc[:"2018"]).prod() ** (12 / len(r.loc[:"2018"])) - 1,
        ann_19_26=(1 + r.loc["2019":]).prod() ** (12 / len(r.loc["2019":])) - 1,
    )
S = pd.DataFrame(summ).T
S["dca_vs_QQQ"] = S.dca_end / S.loc["QQQ", "dca_end"] - 1
print("\n== Portfolios (equal weight, monthly rebalance, 0.16% per trade)")
print(S.round(3).to_string())
S.to_csv(f"{HERE}/portfolio_scores.csv")
Rt.to_csv(f"{HERE}/portfolio_returns.csv")
# ---- 3. honesty
longs = [c for c in Rt if c.endswith(("top20", "top50"))]
best = max(longs, key=lambda c: hk.sharpe(Xs[c].dropna()))
print()
hk.report(f"Best long-only: {best}, vs EW universe (same survivorship)", Xs[best], Xs["EW universe"], M=Xs[longs])
hk.report(f"Best long-only: {best}, vs QQQ", Xs[best], Xs["QQQ"], M=Xs[longs])
sp = [c for c in Rt if c.endswith("D10-D1")]
pv = [hk.bootstrap_diff(Rt[c], Rt[c] * 0, "mean", n=2000)["p"] for c in sp]
print(
    "\nTop-minus-bottom decile spreads: p (mean<=0) raw / Holm:",
    {c: (round(a, 3), round(b, 3)) for c, a, b in zip(sp, pv, hk.holm(pv))},
)
