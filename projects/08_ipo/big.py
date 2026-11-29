"""Project 8, step 4: split by IPO size. 'Big' = first-day dollar volume >= $100M (proxy for a major deal: ARM, RDDT, CRWV...)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
QD = os.path.join(ROOT, ".cache", "qdata")  # raw download cache


import numpy as np
import pandas as pd

H = HERE
pd.set_option("display.width", 250)
X = pd.read_csv(os.path.join(H, "ipo_table.csv"), parse_dates=["first"])
dv = []
for t in X.ticker:
    d = pd.read_parquet(f"{QD}/ipo_d/{t}.parquet")
    dv.append(float(d.close.iloc[0] * d.volume.iloc[0]))
X["dvol1"] = dv
X["size"] = np.where(
    X.dvol1 >= 1e8, "big (day-1 trading >= $100M)", np.where(X.dvol1 >= 1e7, "mid ($10-100M)", "small (< $10M)")
)
print(X["size"].value_counts().to_string())
rows = []
for s, G in X.groupby("size"):
    for e in [
        "day-1 open",
        "day-1 close",
        "day 5",
        "day 21",
        "day 63",
        "day 126",
        "day 252",
        "base breakout",
        "lockup+trend",
    ]:
        g = G.dropna(subset=[f"r_{e}"])
        rows.append(
            dict(
                size=s,
                entry=e,
                n=len(g),
                median_1y=g[f"r_{e}"].median() - 1,
                mean_1y=g[f"r_{e}"].mean() - 1,
                mean_vs_qqq=(g[f"r_{e}"] - g[f"q_{e}"]).mean(),
                beat_qqq=(g[f"r_{e}"] > g[f"q_{e}"]).mean(),
                lost_half=(g[f"r_{e}"] < 0.5).mean(),
            )
        )
B = pd.DataFrame(rows)
B.to_csv(os.path.join(H, "entry_scores_by_size.csv"), index=False)
print(B.round(2).to_string(index=False))
print(
    X.groupby("size").agg(d1_up=("d1_ret", lambda s: (s > 0).mean()), d1_med=("d1_ret", "median")).round(3).to_string()
)
big = X[X["size"].str.startswith("big")].copy()
big["xs"] = big["r_day-1 close"] - big["q_day-1 close"]
print(
    big.sort_values("first")[["ticker", "first", "d1_ret", "r_day-1 close", "q_day-1 close"]]
    .tail(40)
    .round(2)
    .to_string(index=False)
)
X.to_csv(os.path.join(H, "ipo_table.csv"), index=False)
