"""Daily open/high/low/close (plus adjusted close) from Yahoo, cached in .cache/ohlc/. Used for range-based volatility."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


import pandas as pd
import requests

ses = requests.Session()
ses.headers["User-Agent"] = "Mozilla/5.0"


def ohlc(t):
    _c = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".cache", "ohlc")
    os.makedirs(_c, exist_ok=True)
    f = os.path.join(_c, f"{t.replace('^', '_')}.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    r = ses.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
        params={"period1": 0, "period2": 1900000000, "interval": "1d"},
        timeout=30,
    ).json()["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    adj = r["indicators"].get("adjclose", [{}])[0].get("adjclose")
    d = pd.DataFrame(
        {"o": q["open"], "h": q["high"], "l": q["low"], "c": q["close"], "adj": adj or q["close"]},
        index=pd.to_datetime(r["timestamp"], unit="s").normalize(),
    )
    d = d[~d.index.duplicated()].dropna(subset=["c"])
    d.to_pickle(f)
    return d


if __name__ == "__main__":
    for t in ["QQQ", "^NDX", "^VXN", "^VIX"]:
        d = ohlc(t)
        print(t, d.index[0].date(), d.index[-1].date(), len(d), (d.h == d.l).mean().round(3))
