"""Free point-in-time-ish fundamentals from SEC XBRL 'frames' (one call = one tag x one period for every filer),
plus CIK -> ticker/exchange/SIC from SEC submissions. Raw caches go to ROOT/.cache/qdata."""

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

import pandas as pd
import requests

S = requests.Session()
S.headers.update({"User-Agent": "research-script/1.0 (personal academic backtest)", "Accept-Encoding": "gzip, deflate"})
Q = QD
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DUR = {
    "rev": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "gp": ["GrossProfit"],
    "ebit": ["OperatingIncomeLoss"],
    "ni": ["NetIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
}
INST = {
    "assets": ["Assets"],
    "eq": ["StockholdersEquity"],
    "ltd": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
}
YEARS = range(2007, 2026)


def get(url, f):
    if os.path.exists(f):
        return json.load(open(f))
    for k in range(5):
        r = S.get(url, timeout=60)
        if r.status_code == 200:
            json.dump(r.json(), open(f, "w"))
            time.sleep(0.12)
            return r.json()
        if r.status_code == 404:
            json.dump({}, open(f, "w"))
            return {}
        time.sleep(1 + 2 * k)
    return {}


rows = []
jobs = []
for k, tags in DUR.items():
    for tg in tags:
        for y in YEARS:
            jobs.append((k, tg, "USD", f"CY{y}"))
for k, tags in INST.items():
    for tg in tags:
        for y in YEARS:
            jobs.append((k, tg, "USD", f"CY{y}Q4I"))
for y in YEARS:
    jobs.append(("shares", "EntityCommonStockSharesOutstanding", "shares", f"CY{y}Q4I"))
for i, (k, tg, unit, per) in enumerate(jobs):
    tax = "dei" if tg.startswith("Entity") else "us-gaap"
    j = get(f"https://data.sec.gov/api/xbrl/frames/{tax}/{tg}/{unit}/{per}.json", f"{Q}/frames/{tg}_{per}.json")
    for d in j.get("data", []):
        rows.append((k, tg, per, d["cik"], d.get("end"), d.get("val")))
    if i % 40 == 0:
        print("frames", i, len(jobs), len(rows), flush=True)
F = pd.DataFrame(rows, columns=["item", "tag", "period", "cik", "end", "val"])
# one value per item/cik/period: first tag in the preference list wins
pref = {tg: i for v in list(DUR.values()) + list(INST.values()) for i, tg in enumerate(v)}
pref["EntityCommonStockSharesOutstanding"] = 0
F["p"] = F.tag.map(pref)
F = F.sort_values("p").drop_duplicates(["item", "cik", "period"]).drop(columns=["p", "tag"])
F["year"] = F.period.str.slice(2, 6).astype(int)
F.to_parquet(f"{OUT}/sec_frames.parquet")
print("frames rows", len(F))
# CIK -> ticker via submissions, for filers with revenue in any year 2015+
ciks = sorted(F[(F.item == "rev") & (F.year >= 2015)].cik.unique())
print("ciks", len(ciks), flush=True)


def sub(c):
    j = get(f"https://data.sec.gov/submissions/CIK{c:010d}.json", f"{Q}/subs/{c}.json")
    if not j:
        return None
    return dict(
        cik=c,
        name=j.get("name"),
        tickers=",".join(j.get("tickers") or []),
        exch=",".join([e or "" for e in (j.get("exchanges") or [])]),
        sic=j.get("sic"),
        sicdesc=j.get("sicDescription"),
        state=j.get("stateOfIncorporation"),
        cat=j.get("category"),
    )


out = []
with ThreadPoolExecutor(4) as ex:
    for i, r in enumerate(ex.map(sub, ciks)):
        if r:
            out.append(r)
        if i % 500 == 0:
            print("subs", i, flush=True)
M = pd.DataFrame(out)
M.to_parquet(f"{OUT}/sec_companies.parquet")
print("companies", len(M), "with ticker", (M.tickers != "").sum())
