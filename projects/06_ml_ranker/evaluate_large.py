"""Robustness: a large-cap universe (largest 500 by market cap) and quarterly rebalancing (lower turnover)."""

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

P = pd.read_parquet(f"{D}/predictions.parquet")
P["month"] = pd.to_datetime(P.month)
pan = pd.read_parquet(f"{D}/panel.parquet", columns=["ticker", "month", "mcap", "fwd3"])
pan["month"] = pd.to_datetime(pan.month)
P = P.merge(pan, on=["ticker", "month"])
P["fwd3"] = P.fwd3.clip(-0.95, 5)
MODELS = [c for c in P if c.startswith("p_")]
COST = 0.0016
q = px("QQQ").resample("ME").last()
out = {}
for uni in ("all", "top500"):
    G = P if uni == "all" else P[P.groupby("month").mcap.rank(ascending=False) <= 500]
    Gq = G[G.month.dt.month.isin([1, 4, 7, 10])].dropna(subset=["fwd3"])
    for m in MODELS:
        ic = Gq.groupby("month").apply(lambda g: spearmanr(g[m], g.fwd3)[0], include_groups=False)
        for top in (20, 50):
            rets = []
            prev = set()
            for d, g in Gq.groupby("month"):
                sel = g.nlargest(top, m)
                s = set(sel.ticker)
                t = 1 - len(s & prev) / top if prev else 1
                prev = s
                rets.append((d, sel.fwd3.mean() - 2 * COST * t))
            r = pd.Series(dict(rets))
            out[(uni, m, top)] = r
            out[(uni, m, top)].attrs["ic"] = (ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)))
    out[(uni, "EW", "all")] = Gq.groupby("month").fwd3.mean()
months = out[("all", "EW", "all")].index
qq = (q.shift(-3) / q - 1).reindex(months)
rows = {}
for k, r in list(out.items()) + [(("-", "QQQ", "-"), qq)]:
    v = 0.0
    for x in r:
        v = (v + 795) * (1 + x)  # 265/month paid quarterly
    rows[" ".join(map(str, k))] = dict(
        ann=(1 + r).prod() ** (4 / len(r)) - 1,
        ann_12_18=(1 + r.loc[:"2018"]).prod() ** (4 / len(r.loc[:"2018"])) - 1,
        ann_19_26=(1 + r.loc["2019":]).prod() ** (4 / len(r.loc["2019":])) - 1,
        maxDD=((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min(),
        dca=v,
        IC=r.attrs.get("ic", (np.nan, np.nan))[0],
        IC_t=r.attrs.get("ic", (np.nan, np.nan))[1],
    )
T = pd.DataFrame(rows).T
T["dca_vs_QQQ"] = T.dca / T.loc["- QQQ -", "dca"] - 1
print("== Quarterly rebalancing, 3-month holds (2012-26)")
print(T.round(3).to_string())
T.to_csv(f"{HERE}/portfolio_scores_quarterly.csv")
lg = [k for k in out if k[1] != "EW"]
Mx = pd.DataFrame({" ".join(map(str, k)): out[k] for k in lg})
best = Mx.apply(lambda c: hk.sharpe(c, 4)).idxmax()
print()
hk.report(f"Best quarterly variant: {best} vs QQQ", Mx[best], qq, M=Mx, periods=4)
hk.report(f"{best} vs its own equal-weight universe", Mx[best], out[(best.split()[0], "EW", "all")], M=Mx, periods=4)
