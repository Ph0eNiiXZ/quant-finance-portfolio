"""Month-end forecasts of next-month (21 trading day) Nasdaq-100 volatility. Every forecast uses only data up to the decision day."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from arch import arch_model

from data_ohlc import ohlc

N = ohlc("^NDX")
N = N[N.index >= "1985-10-01"]
r = np.log(N.c).diff().dropna()
o, h, l, c = [np.log(N[x]) for x in "ohlc"]
gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2  # Garman-Klass daily variance (open-to-close part)
on = (o - c.shift(1)) ** 2  # overnight gap
gk = (gk + on).reindex(r.index).clip(lower=1e-10)
bad = (N.h <= N.l) | (N.o.isna())
gk[bad.reindex(gk.index).fillna(True)] = r[bad.reindex(gk.index).fillna(True)] ** 2  # early NDX lacks open/high/low
idx = r.index
me = pd.Series(idx).groupby(idx.to_period("M")).last().values
me = [d for d in me if d >= pd.Timestamp("1990-01-31")]
H = 21
# realised variance over the next H days (annualised), the target
fut = r.pow(2)[::-1].rolling(H).sum()[::-1].shift(-1) * 252 / H
F = pd.DataFrame(index=pd.DatetimeIndex(me))
F["target"] = fut.reindex(F.index)
ann = lambda v: v * 252
for d in (10, 21, 63, 126):
    F[f"hist{d}"] = ann(r.pow(2).rolling(d).mean()).reindex(F.index)
for lam in (0.94, 0.97):
    F[f"ewma{lam}"] = ann(r.pow(2).ewm(alpha=1 - lam, adjust=False).mean()).reindex(F.index)
F["range21"] = ann(gk.rolling(21).mean()).reindex(F.index)
# HAR on log Garman-Klass variance, target = log next-21d realised variance; expanding OLS refit monthly
lgk = np.log(gk)
X = pd.DataFrame(
    {
        "d": np.log(gk),
        "w": np.log(gk.rolling(5).mean()),
        "m": np.log(gk.rolling(22).mean()),
        "q": np.log(gk.rolling(66).mean()),
    }
)
y = np.log(r.pow(2)[::-1].rolling(H).mean()[::-1].shift(-1))
har = []
for d in F.index:
    pos = idx.get_loc(d)
    tr = slice(66, pos - H)  # targets fully known by d
    Xt = X.iloc[tr]
    yt = y.iloc[tr]
    ok = Xt.notna().all(1) & yt.notna() & np.isfinite(yt)
    A = np.c_[np.ones(ok.sum()), Xt[ok].values]
    b = np.linalg.lstsq(A, yt[ok].values, rcond=None)[0]
    res = yt[ok].values - A @ b
    pred = b[0] + X.loc[d].values @ b[1:]
    har.append(np.exp(pred + res.var() / 2) * 252)  # log-normal bias fix
F["HAR"] = har
# GARCH family, refit every month on an expanding window (Student-t errors)
for name, kw in (("GARCH", dict(p=1, q=1)), ("GJR", dict(p=1, o=1, q=1))):
    out = []
    for d in F.index:
        x = r.loc[:d] * 100
        try:
            m = arch_model(x, vol="GARCH", dist="t", mean="Constant", **kw).fit(disp="off", show_warning=False)
            out.append(m.forecast(horizon=H, reindex=False).variance.values[-1].mean() / 1e4 * 252)
        except Exception:
            out.append(np.nan)
    F[name] = out
    print(name, "done", flush=True)
# implied vol: VXN (2001+) else VIX; raw and calibrated by expanding regression of log target on log implied
V = ohlc("^VXN").c.combine_first(ohlc("^VIX").c * 1.25)  # before 2001, VIX scaled to VXN's typical level
F["implied_raw"] = (V.reindex(idx).ffill().reindex(F.index) / 100) ** 2
cal = []
for i, d in enumerate(F.index):
    past = F.iloc[:i]
    past = past[past.index <= d - pd.Timedelta(days=35)].dropna(subset=["target", "implied_raw"])
    if len(past) < 36:
        cal.append(np.nan)
        continue
    a, b = np.polyfit(np.log(past.implied_raw), np.log(past.target), 1)
    s2 = np.var(np.log(past.target) - (a * np.log(past.implied_raw) + b))
    cal.append(np.exp(b + a * np.log(F.implied_raw.iloc[i]) + s2 / 2))
F["implied_cal"] = cal
F["combo"] = np.exp(np.log(F[["HAR", "GJR", "implied_cal"]]).mean(1))
F.to_pickle("forecasts.pkl")
print(F.dropna().tail(3) ** 0.5)
