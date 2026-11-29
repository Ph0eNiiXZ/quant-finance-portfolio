"""Yahoo daily prices for every SEC filer with a NYSE/Nasdaq ticker -> monthly table (adj close, raw close, vol, dollar volume)."""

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

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

Q = os.path.join(QD, "px")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0"
M = pd.read_parquet(f"{OUT}/sec_companies.parquet")
rows = []
for _, r in M.iterrows():
    tk = [t for t in r.tickers.split(",") if t]
    ex = r.exch.split(",")
    for t, e in zip(tk, ex + [""] * len(tk)):
        if e in ("NYSE", "Nasdaq") and not any(c in t for c in "-."):
            rows.append((r.cik, t, e))
            break  # first common-stock ticker
U = pd.DataFrame(rows, columns=["cik", "ticker", "exch"]).drop_duplicates("ticker")
U.to_parquet(f"{OUT}/universe.parquet")
print("tickers", len(U), flush=True)


def one(t):
    f = f"{Q}/{t}.parquet"
    if os.path.exists(f):
        return t, "cached"
    for k in range(4):
        try:
            r = S.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
                params={"period1": 1167609600, "period2": 1900000000, "interval": "1d"},
                timeout=30,
            )
            if r.status_code == 404:
                pd.DataFrame().to_parquet(f)
                return t, "404"
            if r.status_code != 200:
                time.sleep(1 + k)
                continue
            j = r.json()["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            adj = j["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
            d = pd.DataFrame(
                {"c": q["close"], "adj": adj, "v": q["volume"]},
                index=pd.to_datetime(j["timestamp"], unit="s").normalize(),
            )
            d = d[~d.index.duplicated()].dropna(subset=["c"])
            d.to_parquet(f)
            return t, "ok"
        except Exception:
            time.sleep(1 + k)
    return t, "fail"


st = {}
with ThreadPoolExecutor(6) as ex:
    for i, (t, s) in enumerate(ex.map(one, U.ticker)):
        st[s] = st.get(s, 0) + 1
        if i % 300 == 0:
            print(i, st, flush=True)
print(st)
out = []
for t in U.ticker:
    f = f"{Q}/{t}.parquet"
    if not os.path.exists(f):
        continue
    d = pd.read_parquet(f)
    if len(d) < 100:
        continue
    r = d.adj.pct_change()
    m = pd.DataFrame(
        {
            "adj": d.adj.resample("ME").last(),
            "close": d.c.resample("ME").last(),
            "vol63": (r.rolling(63).std() * np.sqrt(252)).resample("ME").last(),
            "dvol": (d.c * d.v).rolling(21).mean().resample("ME").last(),
            "maxret": r.rolling(21).max().resample("ME").last(),
            "ndays": d.c.resample("ME").count(),
        }
    )
    m["ticker"] = t
    out.append(m.reset_index(names="month"))
P = pd.concat(out)
P.to_parquet(f"{OUT}/prices_monthly.parquet")
print("monthly rows", len(P), "tickers", P.ticker.nunique())
