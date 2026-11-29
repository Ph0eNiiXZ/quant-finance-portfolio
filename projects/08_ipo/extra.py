"""Project 8, step 3: results by IPO year, by size of day-1 move, and intraday (hourly) timing for recent IPOs."""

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
X["xs"] = X["r_day-1 close"] - X["q_day-1 close"]
print(
    X.groupby(X["first"].dt.year)
    .agg(
        n=("ticker", "size"),
        d1_up=("d1_ret", lambda s: (s > 0).mean()),
        med_1y=("r_day-1 close", lambda s: s.median() - 1),
        mean_vs_qqq=("xs", "mean"),
        beat=("xs", lambda s: (s > 0).mean()),
    )
    .round(2)
    .to_string()
)
X["d1_bucket"] = pd.cut(
    X.d1_ret,
    [-1, -0.1, -0.02, 0.02, 0.1, 0.3, 10],
    labels=["< -10%", "-10 to -2%", "flat", "+2 to +10%", "+10 to +30%", "> +30%"],
)
print(
    X.groupby("d1_bucket")
    .agg(
        n=("ticker", "size"),
        med_1y=("r_day-1 close", lambda s: s.median() - 1),
        mean_vs_qqq=("xs", "mean"),
        beat=("xs", lambda s: (s > 0).mean()),
    )
    .round(2)
    .to_string()
)
X["worst_fall_1y"] = 1 - X["dd_day-1 close"]
print("median worst fall within a year of day-1 close: %.0f%%" % (100 * X.worst_fall_1y.median()))
X["below_d1_at_252"] = X["r_day-1 close"] < 1
print("below day-1 close after a year: %.0f%%" % (100 * X.below_d1_at_252.mean()))
# hourly: when is the day-1 high and low?
rows = []
for t in X.ticker:
    f = f"{QD}/ipo_h/{t}.parquet"
    if not os.path.exists(f):
        continue
    h = pd.read_parquet(f)
    h.index = h.index.tz_localize("UTC").tz_convert("America/New_York")
    first_day = X.loc[X.ticker == t, "first"].iloc[0].date()
    d = h[h.index.date == first_day]
    if len(d) < 2:
        continue
    o = d.open.iloc[0]
    rows.append(
        dict(
            ticker=t,
            bars=len(d),
            hi_bar=int(np.argmax(d.high.values)),
            lo_bar=int(np.argmin(d.low.values)),
            first_bar_ret=d.close.iloc[0] / o - 1,
            rest_ret=d.close.iloc[-1] / d.close.iloc[0] - 1,
            day_ret=d.close.iloc[-1] / o - 1,
            first_hour=d.index[0].strftime("%H:%M"),
        )
    )
Hh = pd.DataFrame(rows)
Hh.to_csv(os.path.join(H, "day1_hourly.csv"), index=False)
print("hourly day-1 sample:", len(Hh), "median bars", Hh.bars.median())
print(
    "day-1 HIGH in first bar: %.0f%%, last bar: %.0f%%"
    % (100 * (Hh.hi_bar == 0).mean(), 100 * (Hh.hi_bar == Hh.bars - 1).mean())
)
print(
    "day-1 LOW  in first bar: %.0f%%, last bar: %.0f%%"
    % (100 * (Hh.lo_bar == 0).mean(), 100 * (Hh.lo_bar == Hh.bars - 1).mean())
)
print(
    "first bar up -> rest of day up: %.2f ; first bar down -> rest up: %.2f; corr %.2f"
    % (
        (Hh[Hh.first_bar_ret > 0].rest_ret > 0).mean(),
        (Hh[Hh.first_bar_ret <= 0].rest_ret > 0).mean(),
        Hh.first_bar_ret.corr(Hh.rest_ret),
    )
)
print(Hh.hi_bar.value_counts().sort_index().to_string())
