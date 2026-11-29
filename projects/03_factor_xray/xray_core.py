"""Factor X-ray of a volatility-managed Nasdaq strategy (run 02_vol_forecasts/strat.py first). Factors are ETF long-short proxies (the Ken French data library could not be reached from the build environment)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import pickle

B = os.path.dirname(os.path.dirname(HERE))
import numpy as np
import pandas as pd
import statsmodels.api as sm

from data import px


def ser(t):
    s = px(t)
    return s if s is not None and len(s) > 30 else None


def rets(t, freq):
    s = ser(t)
    return None if s is None else s.resample(freq).last().pct_change()


def factors(freq):
    R = {t: rets(t, freq) for t in ["IVV", "IJR", "IVE", "IVW", "QQQ", "MTUM", "QUAL", "USMV"]}
    rf = (px("^IRX") / 100).resample(freq).last().shift(1) / (12 if freq == "ME" else 52)
    F = pd.DataFrame(
        {
            "MKT": R["IVV"] - rf,
            "SIZE": R["IJR"] - R["IVV"],
            "VALUE": R["IVE"] - R["IVW"],
            "NASDAQ": R["QQQ"] - R["IVV"],
            "MOM": R["MTUM"] - R["IVV"],
            "QUALITY": R["QUAL"] - R["IVV"],
            "LOWVOL": R["USMV"] - R["IVV"],
        }
    )
    return F, rf, R["QQQ"] - rf


def reg(y, X, lags):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    m = sm.OLS(d.y, sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m, len(d)


def show(name, y, F, qx, freq, models):
    per = 12 if freq == "ME" else 52
    lags = 3 if freq == "ME" else 8
    print(f"\n=== {name}  ({y.dropna().index[0].date()} to {y.dropna().index[-1].date()})")
    out = {}
    for lab, cols in models.items():
        X = F[cols] if cols != "QQQ" else qx.rename("QQQ").to_frame()
        m, n = reg(y, X, lags)
        a = m.params["const"] * per
        at = m.tvalues["const"]
        betas = ", ".join(
            f"{k} {m.params[k]:+.2f}{'*' if abs(m.tvalues[k]) > 2 else ''}" for k in m.params.index if k != "const"
        )
        print(f"  {lab:28} alpha {a:+6.1%}/yr (t {at:+.1f})  {betas}  R2 {m.rsquared:.2f}  n={n}")
        out[lab] = dict(alpha=a, t=at, r2=m.rsquared, n=n, **{k: m.params[k] for k in m.params.index if k != "const"})
    return out


RES = {}
# ---------- 1. core (monthly, from the vol-forecast runs: hist21 = the base rule) and its parts
Fm, rfm, qm = factors("ME")
runs = pickle.load(open(os.path.join(os.path.dirname(HERE), "02_vol_forecasts", "strat_runs.pkl"), "rb"))
core = runs["hist21"]["tw"].resample("ME").last().pct_change() - rfm
long = dict(CAPM=["MKT"], **{"vs QQQ": "QQQ"}, **{"MKT+SIZE+VALUE+NASDAQ": ["MKT", "SIZE", "VALUE", "NASDAQ"]})
full = {
    "vs QQQ": "QQQ",
    "MKT+SIZE+VALUE+NASDAQ": ["MKT", "SIZE", "VALUE", "NASDAQ"],
    "+MOM+QUALITY+LOWVOL": ["MKT", "SIZE", "VALUE", "NASDAQ", "MOM", "QUALITY", "LOWVOL"],
}
RES["core 2000-26"] = show("Core: swing-managed QQQ/QLD (base rule)", core, Fm, qm, "ME", long)
RES["core 2014-26"] = show("Core, 2014-26 (all factors)", core.loc["2014":], Fm, qm, "ME", full)
RES["QQQ 2014-26"] = show(
    "QQQ itself, 2014-26",
    qm.loc["2014":],
    Fm,
    qm,
    "ME",
    {
        "MKT+SIZE+VALUE+NASDAQ(excl)": ["MKT", "SIZE", "VALUE"],
        "+MOM+QUALITY+LOWVOL": ["MKT", "SIZE", "VALUE", "MOM", "QUALITY", "LOWVOL"],
    },
)
# timing: does the core load more on the market when the market then rises? (Treynor-Mazuy)
d = pd.concat([core.rename("y"), qm.rename("q")], axis=1).dropna()
d["q2"] = d.q**2
tm = sm.OLS(d.y, sm.add_constant(d[["q", "q2"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
print(
    f"  Timing test (Treynor-Mazuy) vs QQQ: beta {tm.params.q:.2f}, timing {tm.params.q2:+.2f} (t {tm.tvalues.q2:+.1f}), alpha {tm.params.const * 12:+.1%}/yr (t {tm.tvalues.const:+.1f})"
)
roll = pd.Series({d2: np.polyfit(d.q.loc[:d2].iloc[-36:], d.y.loc[:d2].iloc[-36:], 1)[0] for d2 in d.index[35:]})
print(
    "  Rolling 36m beta vs QQQ: min %.2f  median %.2f  max %.2f; now %.2f"
    % (roll.min(), roll.median(), roll.max(), roll.iloc[-1])
)
RES["core_timing"] = dict(timing=tm.params.q2, t=tm.tvalues.q2, beta=tm.params.q)

pickle.dump(RES, open("xray_results.pkl", "wb"))
roll.rename("beta_vs_qqq").to_csv("rolling_beta.csv")  # for the chart
