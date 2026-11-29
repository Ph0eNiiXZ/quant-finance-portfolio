"""Project 01: honesty audit of a volatility-managed Nasdaq strategy.

Strategy: exposure = 20% / 21-day volatility of QQQ, capped at 2x (the part above 1x held in a
synthetic 2x fund), set at each month-end and traded at the next day's close. Every variant tried
(48 settings of target / window / cap, plus 8 simple alternatives) is kept, so the honesty kit can
count them all as trials.

Run:     python audit_core.py          (about 10 minutes the first time; results are cached)
Writes:  core_runs.pkl (cache), core_variants.csv, core_report.pkl
"""

import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common")]
os.chdir(HERE)  # outputs are written next to this script

import pandas as pd

import honesty_kit as hk
from data import px
from engine import core_guard, gem, hold, panel, simulate, synth_leveraged, volman, voltarget

START = "2000-04-01"
PICK = "swing t20 d21 cap2.0"  # the setting used in practice


def build_panel():
    """QQQ, SPY, IEF, GLD plus synthetic 2x and 3x QQQ funds."""
    P = panel(["QQQ", "SPY", "IEF", "GLD"])
    for L in (2, 3):
        P[f"QQQ{L}x"] = synth_leveraged(px("QQQ"), L).reindex(P.index)
    return P


def ma_lev(core="QQQ", lev="QQQ2x", days=200):
    """2x when above the 200-day average, otherwise cash."""

    def f(h):
        s = h[core].dropna()
        return {lev: 1.0} if len(s) < days or s.iloc[-1] > s.iloc[-days:].mean() else {}

    return f


def all_rules():
    rules = {
        "QQQ buy and hold": hold("QQQ"),
        "SPY": hold("SPY"),
        "QQQ2x always": hold("QQQ2x"),
        "2x above 200d": ma_lev(),
        "QQQ half brake": core_guard("QQQ", out=0.5),
        "QQQ full brake": core_guard("QQQ"),
        "QQQ/SPY momentum": gem(risk=("QQQ", "SPY")),
        "QQQ voltarget 20 no lev": voltarget("QQQ", 0.20),
    }
    for t in (0.15, 0.18, 0.20, 0.22, 0.25, 0.30):
        for d in (10, 21, 42, 63):
            for cap in (1.5, 2.0):
                rules[f"swing t{int(t * 100)} d{d} cap{cap}"] = volman(target=t, d=d, cap=cap)
    return rules


def main():
    P = build_panel()
    cache = "core_runs.pkl"
    RES = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for name, rule in all_rules().items():
        if name in RES:
            continue
        x = simulate(P, rule, START)
        RES[name] = {k: x[k] for k in ("end", "cagr", "dd", "tw", "path")}
        pickle.dump(RES, open(cache, "wb"))
        print("ran", name, flush=True)

    # monthly excess returns of every variant (time-weighted, so deposits don't matter)
    rf_m = (1 + (px("^IRX") / 100).reindex(P.index).ffill().fillna(0.02) / 252).resample("ME").prod() - 1
    M = pd.DataFrame({n: x["tw"].resample("ME").last().pct_change() for n, x in RES.items()}).iloc[1:-1]
    X = M.sub(rf_m.reindex(M.index), axis=0)
    swing = [c for c in X if c.startswith("swing")]

    print("\n######## The strategy vs QQQ, all variants tried counted")
    o = hk.report("Vol-managed core (target 20%, 21d, cap 2x)", X[PICK], X["QQQ buy and hold"], M=X)
    print("\n######## Same, but only the 48 swing variants count as trials")
    o2 = hk.report("Vol-managed core, swing family only", X[PICK], X["QQQ buy and hold"], M=X[swing])

    print("\n######## DCA end values, 265 USD/month from", START)
    q = RES["QQQ buy and hold"]["end"]
    tab = pd.DataFrame(
        {
            n: dict(end=x["end"], vs_QQQ=x["end"] / q - 1, cagr=x["cagr"], maxDD=x["dd"], sharpe=hk.sharpe(X[n]))
            for n, x in RES.items()
        }
    ).T.sort_values("end", ascending=False)
    print(tab.round(3).to_string())
    tab.to_csv("core_variants.csv")

    print("\nSwing variants beating QQQ DCA end value: %d of %d" % ((tab.loc[swing, "vs_QQQ"] > 0).sum(), len(swing)))
    for a, b in (("2000", "2007"), ("2008", "2015"), ("2016", "2026")):
        s = X.loc[a:b]
        beat = (s[swing].apply(hk.sharpe) > hk.sharpe(s["QQQ buy and hold"])).mean()
        print(
            f"{a}-{b}: core Sharpe {hk.sharpe(s[PICK]):.2f} vs QQQ {hk.sharpe(s['QQQ buy and hold']):.2f}; "
            f"swing variants beating QQQ Sharpe: {beat:.0%}"
        )
    pickle.dump(dict(o=o, o2=o2), open("core_report.pkl", "wb"))


if __name__ == "__main__":
    main()
