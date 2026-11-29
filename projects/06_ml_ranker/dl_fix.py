"""Fixes found after the first panel: (1) Yahoo 'close' is split-adjusted, so market cap needs the split history;
(2) dei share counts are patchy before ~2011, so add us-gaap share counts as fallbacks."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
QD = os.path.join(ROOT, ".cache", "qdata")  # raw download cache
for _d in ("frames", "subs", "px", "splits"):
    os.makedirs(os.path.join(QD, _d), exist_ok=True)
os.makedirs("data", exist_ok=True)

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
Y = requests.Session()
Y.headers["User-Agent"] = "Mozilla/5.0"
U = pd.read_parquet(f"{D}/universe.parquet")


def spl(t):
    f = f"{QD}/splits/{t}.json"
    if os.path.exists(f):
        return t, json.load(open(f))
    for k in range(4):
        try:
            r = Y.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
                params={"period1": 1167609600, "period2": 1900000000, "interval": "3mo", "events": "split"},
                timeout=30,
            )
            if r.status_code == 200:
                ev = (r.json()["chart"]["result"][0].get("events") or {}).get("splits", {})
                out = [(v["date"], v["numerator"] / v["denominator"]) for v in ev.values()]
                json.dump(out, open(f, "w"))
                return t, out
            if r.status_code == 404:
                json.dump([], open(f, "w"))
                return t, []
        except Exception:
            pass
        time.sleep(1 + k)
    return t, []


rows = []
with ThreadPoolExecutor(6) as ex:
    for i, (t, ev) in enumerate(ex.map(spl, U.ticker)):
        for d, r in ev:
            rows.append((t, pd.to_datetime(d, unit="s").normalize(), r))
        if i % 500 == 0:
            print("splits", i, flush=True)
S = pd.DataFrame(rows, columns=["ticker", "date", "ratio"])
S.to_parquet(f"{D}/splits.parquet")
print("split events", len(S))
# monthly split factor: product of ratios of splits AFTER the month end (multiply adjusted close by it to get the price as quoted then)
P = pd.read_parquet(f"{D}/prices_monthly.parquet")
f = np.ones(len(P))
for t, g in S.groupby("ticker"):
    idx = np.where(P.ticker.values == t)[0]
    m = P.month.values[idx]
    fac = np.ones(len(idx))
    for d, r in zip(g.date.values, g.ratio.values):
        fac *= np.where(m < d, r, 1.0)
    f[idx] = fac
P["split_f"] = f
P.to_parquet(f"{D}/prices_monthly.parquet")
print("split factor added; months with factor!=1:", (P.split_f != 1).mean().round(3))
# extra SEC share frames
S2 = requests.Session()
S2.headers.update(
    {"User-Agent": "research-script/1.0 (personal academic backtest)", "Accept-Encoding": "gzip, deflate"}
)
rows = []
for tg, per_fmt, item in (
    ("CommonStockSharesOutstanding", "CY{y}Q4I", "sh_common"),
    ("WeightedAverageNumberOfDilutedSharesOutstanding", "CY{y}", "sh_diluted"),
):
    for y in range(2007, 2026):
        per = per_fmt.format(y=y)
        fn = f"{QD}/frames/{tg}_{per}.json"
        if os.path.exists(fn):
            j = json.load(open(fn))
        else:
            r = S2.get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tg}/shares/{per}.json", timeout=60)
            j = r.json() if r.status_code == 200 else {}
            json.dump(j, open(fn, "w"))
            time.sleep(0.15)
        for d in j.get("data", []):
            rows.append((item, per, d["cik"], d.get("end"), d.get("val"), y))
F = pd.read_parquet(f"{D}/sec_frames.parquet")
F = pd.concat(
    [
        F[~F.item.isin(["sh_common", "sh_diluted"])],
        pd.DataFrame(rows, columns=["item", "period", "cik", "end", "val", "year"]),
    ]
)
F.to_parquet(f"{D}/sec_frames.parquet")
print(F.groupby("item").size())
