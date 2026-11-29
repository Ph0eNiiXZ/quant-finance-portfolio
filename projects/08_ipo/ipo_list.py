"""Project 8, step 1: IPO list from free data.
An IPO = a NYSE/Nasdaq common stock whose first Yahoo trading day is 2008+ AND whose SEC filings show a 424B4/424B1
(final IPO prospectus) 0-30 days before that first day. Blank-check companies (SPACs, SIC 6770) are dropped."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
QD = os.path.join(ROOT, ".cache", "qdata")  # raw download cache

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

H = HERE
R6 = os.path.join(H, "..", "06_ml_ranker", "data")
U = pd.read_parquet(f"{R6}/universe.parquet")
M = pd.read_parquet(f"{R6}/sec_companies.parquet")[["cik", "name", "sic", "sicdesc"]]
U = U.merge(M, on="cik", how="left")
rows = []
for _, r in U.iterrows():
    f = f"{QD}/px/{r.ticker}.parquet"
    if not os.path.exists(f):
        continue
    d = pd.read_parquet(f)
    if len(d) < 5:
        continue
    first = d.index[0]
    if first < pd.Timestamp("2008-02-01"):
        continue
    try:
        j = json.load(open(f"{QD}/subs/{int(r.cik)}.json"))
    except Exception:
        continue
    fl = pd.DataFrame(
        {"form": j["filings"]["recent"]["form"], "date": pd.to_datetime(j["filings"]["recent"]["filingDate"])}
    )
    p = fl[fl.form.isin(["424B4", "424B1"])]
    lag = (first - p.date).dt.days
    ok = p[(lag >= 0) & (lag <= 30)]
    if len(ok) == 0:
        continue
    if str(r.sic) == "6770" or "ACQUISITION" in str(r.name).upper():
        continue
    rows.append(
        dict(
            ticker=r.ticker,
            cik=r.cik,
            name=r["name"],
            sic=r.sic,
            sicdesc=r.sicdesc,
            exch=r.exch,
            first_day=first,
            prospectus=ok.date.max(),
        )
    )
I = pd.DataFrame(rows).sort_values("first_day")
I.to_csv(os.path.join(H, "ipo_list.csv"), index=False)
print("IPOs:", len(I))
print(I.groupby(I.first_day.dt.year).size().to_string())

# daily OHLC (full) for every IPO, hourly bars for IPOs inside Yahoo's 730-day intraday window
os.makedirs(os.path.join(QD, "ipo_d"), exist_ok=True)
os.makedirs(os.path.join(QD, "ipo_h"), exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0"


def get(t, interval, p1, p2, folder):
    f = f"{QD}/{folder}/{t}.parquet"
    if os.path.exists(f):
        return "cached"
    for k in range(4):
        try:
            r = S.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
                params={"period1": int(p1), "period2": int(p2), "interval": interval},
                timeout=30,
            )
            if r.status_code != 200:
                time.sleep(1 + k)
                continue
            j = r.json()["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            d = pd.DataFrame(
                {k2: q[k2] for k2 in ["open", "high", "low", "close", "volume"]},
                index=pd.to_datetime(j["timestamp"], unit="s"),
            )
            if interval == "1d":
                d["adj"] = j["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
            d.dropna(subset=["close"]).to_parquet(f)
            return "ok"
        except Exception:
            time.sleep(1 + k)
    return "fail"


now = time.time()
with ThreadPoolExecutor(6) as ex:
    st = pd.Series(list(ex.map(lambda t: get(t, "1d", 1167609600, 1900000000, "ipo_d"), I.ticker))).value_counts()
    print("daily", st.to_dict())
    rec = I[I.first_day >= pd.Timestamp.now() - pd.Timedelta(days=725)]
    st = pd.Series(list(ex.map(lambda t: get(t, "60m", now - 729 * 86400, now, "ipo_h"), rec.ticker))).value_counts()
    print("hourly", len(rec), st.to_dict())
