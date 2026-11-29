"""Daily adjusted closes from Yahoo Finance, cached on disk in .cache/prices/ (one pickle per ticker).

px("QQQ") -> pd.Series of adjusted closes indexed by date (None if the download fails).
Delete .cache/prices/ to force fresh downloads.
"""

import os

import pandas as pd
import requests

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "prices")
_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0"


def px(ticker):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{ticker.replace('^', '_')}.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    err = None
    for _ in range(4):
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            params = {"period1": 0, "period2": 1900000000, "interval": "1d"}
            r = _session.get(url, params=params, timeout=30).json()["chart"]["result"][0]
            close = r["indicators"].get("adjclose", [{}])[0].get("adjclose") or r["indicators"]["quote"][0]["close"]
            s = pd.Series(close, index=pd.to_datetime(r["timestamp"], unit="s").normalize()).dropna()
            s = s[~s.index.duplicated()]
            s.to_pickle(f)
            return s
        except Exception as e:  # network hiccup or Yahoo rate limit: retry
            err = e
    print("download failed", ticker, err)
    return None


if __name__ == "__main__":
    for t in ["QQQ", "SPY", "^IRX", "^NDX", "^GSPC", "IEF", "GLD"]:
        s = px(t)
        print(t, None if s is None else (s.index[0].date(), s.index[-1].date(), len(s)))
