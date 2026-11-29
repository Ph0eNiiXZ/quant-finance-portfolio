"""Rebuild every chart in charts/ from the outputs the project scripts write.

Run after the projects (see the README's "Reproduce" section):   python charts/make_charts.py
Each chart is skipped with a message if its project hasn't been run yet.
"""

import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = os.path.join(ROOT, "projects")

BLUE, ORANGE, GREY, GREEN, LIGHT, DARK = "#2a6fdb", "#e8702a", "#9a9a9a", "#1aa37a", "#8fb8f0", "#1b4a9c"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)


def save(fig, name, caption=None):
    if caption:
        fig.text(0.01, 0.01, caption, fontsize=8, color="#555", wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(HERE, name))
    plt.close(fig)
    print("wrote", name)


def need(*paths):
    missing = [p for p in paths if not os.path.exists(os.path.join(P, p))]
    if missing:
        print("skip: run the project first, missing", missing)
    return not missing


def chart01():
    if not need("01_honesty_audit/core_runs.pkl", "01_honesty_audit/core_report.pkl"):
        return
    R = pickle.load(open(os.path.join(P, "01_honesty_audit/core_runs.pkl"), "rb"))
    rep = pickle.load(open(os.path.join(P, "01_honesty_audit/core_report.pkl"), "rb"))
    core, qqq = R["swing t20 d21 cap2.0"]["path"], R["QQQ buy and hold"]["path"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(core.index, core["eq"] / 1e3, color=BLUE, lw=1.8, label="Volatility-managed Nasdaq (20% target, 2x cap)")
    ax.plot(qqq.index, qqq["eq"] / 1e3, color=ORANGE, lw=1.8, label="Buy QQQ every month")
    ax.plot(core.index, core["inv"] / 1e3, color=GREY, lw=1.5, ls="--", label="Money paid in")
    ax.set_ylabel("Account value, $k")
    ax.legend(loc="upper left")
    ax.set_title("01  Same monthly deposits since 2000: managed exposure vs plain QQQ")
    o, o2 = rep["o"], rep["o2"]
    cap = (
        f"Trades at the close the day after each month-end signal. Sharpe {o['sharpe']:.2f} vs {o['bench_sharpe']:.2f}; "
        f"{1 - o['boot']['p']:.0%} likely better; ~{o['mintrl_vs_bench_years']:.0f} years of data needed to be 95% sure. "
        f"PBO across 48 settings: {o2['pbo']:.0%}."
    )
    save(fig, "01_honesty_core_vs_qqq.png", cap)


def chart02():
    if not need("02_vol_forecasts/forecast_scores.csv", "02_vol_forecasts/strategy_scores.csv"):
        return
    F = pd.read_csv(os.path.join(P, "02_vol_forecasts/forecast_scores.csv"), index_col=[0, 1]).loc["1993-2026"]
    S = pd.read_csv(os.path.join(P, "02_vol_forecasts/strategy_scores.csv"), index_col=0)
    names = {
        "combo": "Combo",
        "GJR": "GJR-GARCH",
        "HAR": "HAR",
        "GARCH": "GARCH",
        "implied_cal": "VXN implied",
        "ewma0.94": "EWMA 0.94",
        "ewma0.97": "EWMA 0.97",
        "range21": "Range 21d",
        "hist63": "63-day",
        "hist21": "21-day (current)",
    }
    keys = sorted(names, key=lambda k: F.loc[k, "gain_vs_21d"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    y = np.arange(len(keys))
    a.barh(y, [100 * F.loc[k, "gain_vs_21d"] for k in keys], color=BLUE, height=0.6)
    a.set_yticks(y, [names[k] for k in keys])
    a.set_xlabel("Forecast error cut vs 21-day, % (QLIKE)")
    a.set_title("02  Better forecasts...")
    b.barh(y, [100 * S.loc[k, "vs_current"] for k in keys], color=ORANGE, height=0.6)
    b.axvline(0, color="#444", lw=0.8)
    b.set_xlabel("Strategy end value vs current rule, %")
    b.set_title("...don't make more money")
    save(fig, "02_vol_forecasts.png")


def chart03():
    if not need("03_factor_xray/rolling_beta.csv", "03_factor_xray/xray_results.pkl"):
        return
    rb = pd.read_csv(os.path.join(P, "03_factor_xray/rolling_beta.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    X = pickle.load(open(os.path.join(P, "03_factor_xray/xray_results.pkl"), "rb"))
    a1, a2 = X["core 2000-26"]["vs QQQ"], X["core 2014-26"]["+MOM+QUALITY+LOWVOL"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(rb.index, rb.values, color=BLUE, lw=1.8)
    ax.axhline(1, color=GREY, ls="--", lw=1)
    ax.set_ylabel("Beta to QQQ (rolling 36 months)")
    ax.set_title("03  Factor X-ray: the strategy is QQQ with time-varying exposure")
    cap = (
        f"Alpha vs QQQ {a1['alpha']:+.1%}/yr (t {a1['t']:.1f}) over 2000-26; {a2['alpha']:+.1%}/yr (t {a2['t']:.1f}) over 2014-26 "
        "with six ETF factor proxies. The edge is timing, not a hidden factor."
    )
    save(fig, "03_xray_rolling_beta.png", cap)


def chart04():
    if not need("04_trend_sleeve/scores.csv"):
        return
    T = pd.read_csv(os.path.join(P, "04_trend_sleeve/scores.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for sz, col in ((10, LIGHT), (20, BLUE), (30, DARK)):
        g = T[[i.startswith("core ") and i.endswith(f" {sz}") for i in T.index]]
        ax.scatter(100 * g.maxDD, g.end / 1e3, color=col, s=28, edgecolor="white", label=f"Core + {sz}% trend")
    for name, col, lab in (("Core alone", ORANGE, "Core alone"), ("QQQ buy and hold", GREY, "Buy QQQ")):
        ax.scatter(100 * T.loc[name, "maxDD"], T.loc[name, "end"] / 1e3, color=col, s=36, label=lab)
        ax.annotate(
            lab,
            (100 * T.loc[name, "maxDD"], T.loc[name, "end"] / 1e3),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel("Deepest fall, %")
    ax.set_ylabel("End value, $k")
    ax.legend(loc="upper right")
    ax.set_title("04  Trend sleeve: every version trades growth for smaller falls")
    save(
        fig,
        "04_trend_sleeve.png",
        "Monthly DCA of 265 USD from June 2007, 0.16% per trade, trades the day after each signal.",
    )


def chart05():
    if not need("05_asymmetric_core/scores_QQQ_2000.csv"):
        return
    T = pd.read_csv(os.path.join(P, "05_asymmetric_core/scores_QQQ_2000.csv"), index_col=0)
    alt = T.drop(index=["buy and hold", "current (21d)"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(100 * alt.maxDD, alt.end / 1e3, color=BLUE, s=30, label="Asymmetric versions")
    for name, col, lab in (("current (21d)", ORANGE, "Current rule"), ("buy and hold", GREY, "Buy QQQ")):
        ax.scatter(100 * T.loc[name, "maxDD"], T.loc[name, "end"] / 1e3, color=col, s=36, label=lab)
    best = alt.end.idxmax()
    ax.annotate(
        f"best alternative ({best}) sits on top of the current rule",
        (100 * alt.loc[best, "maxDD"], alt.loc[best, "end"] / 1e3),
        xytext=(-8, -16),
        textcoords="offset points",
        fontsize=9,
        ha="right",
    )
    ax.set_xlabel("Deepest fall, %")
    ax.set_ylabel("End value, $k")
    ax.legend(loc="lower left")
    ax.set_title("05  Re-levering slowly: shallower falls, lower end value")
    save(
        fig,
        "05_asymmetric_core.png",
        "QQQ from April 2000, monthly DCA of 265 USD, 0.16% per trade, trades the day after each signal.",
    )


def chart06():
    if not need("06_ml_ranker/portfolio_returns.csv", "06_ml_ranker/data/predictions.parquet"):
        return
    R = pd.read_csv(os.path.join(P, "06_ml_ranker/portfolio_returns.csv"), index_col=0, parse_dates=True)
    pr = pd.read_parquet(os.path.join(P, "06_ml_ranker/data/predictions.parquet")).dropna(subset=["fwd1"])
    ic = {
        m: pr.groupby("month")[[m, "fwd1"]].apply(lambda g: g[m].corr(g.fwd1, method="spearman")).mean()
        for m in ("p_composite", "p_lgbm")
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, lab, c in (
        ("QQQ", "QQQ", ORANGE),
        ("EW universe", "Every stock, equal weight", GREY),
        ("p_lgbm top50", "LightGBM top 50", BLUE),
        ("p_composite top50", "Factor composite top 50", GREEN),
    ):
        g = (1 + R[col].dropna()).cumprod()
        ax.plot(g.index, g.values, color=c, lw=1.8, label=lab)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8, 12], ["$1", "$2", "$4", "$8", "$12"])
    ax.minorticks_off()
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend(loc="upper left")
    ax.set_title("06  ML stock ranker 2012-26: no model beats the plain universe")
    cap = (
        f"Walk-forward, refit yearly, 0.16% per trade. Rank IC: composite {ic['p_composite']:.3f}, LightGBM {ic['p_lgbm']:.3f}; "
        "real but too small to pay for the turnover."
    )
    save(fig, "06_ranker_growth.png", cap)


def chart07():
    if not need("07_moonshot/scores.csv"):
        return
    S = pd.read_csv(os.path.join(P, "07_moonshot/scores.csv"))
    rows = [
        ("all stocks", 0, "No flag"),
        ("volatility only", 10, "Volatility only"),
        ("small size only", 10, "Small size only"),
        ("logistic (10x)", 10, "Logistic, 29 features"),
        ("LightGBM (10x)", 10, "LightGBM, 29 features"),
    ]
    v = [S[(S.model == m) & (S.top == k)].iloc[0] for m, k, _ in rows]
    y = np.arange(len(rows))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    a.barh(y, [100 * r.hit10x for r in v], color=BLUE, height=0.6)
    a.set_yticks(y, [lab for *_, lab in rows])
    for yy, r in zip(y, v):
        a.text(100 * r.hit10x + 0.05, yy, f"{100 * r.hit10x:.1f}%", va="center", fontsize=9)
    a.set_xlabel("picks that reached 10x within 3 years, %")
    a.set_title("Hit rate of a 10x", fontweight="normal")
    b.barh(y, [r.mean_x3y for r in v], color=ORANGE, height=0.6)
    q = v[1].qqq_x3y
    b.axvline(q, color="#555", ls="--")
    b.text(q, len(rows) - 0.45, f" QQQ {q:.2f}x", fontsize=9, color="#555")
    b.set_xlabel("average multiple after 3 years")
    b.set_title("What $1 per pick became", fontweight="normal")
    fig.suptitle(
        "07  Flagging future 10x stocks (top 10 per month, 2014-2023 entries)", x=0.01, ha="left", fontweight="bold"
    )
    save(fig, "07_moonshot.png")


def chart08():
    if not need("08_ipo/life_curve.csv", "08_ipo/ipo_table.csv"):
        return
    L = pd.read_csv(os.path.join(P, "08_ipo/life_curve.csv"), index_col=0)
    n = len(pd.read_csv(os.path.join(P, "08_ipo/ipo_table.csv")))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(1, color=GREY, lw=1.2)
    ax.text(500, 1.02, "same as QQQ", ha="right", color="#666", fontsize=9)
    ax.plot(L.index, L["median"], color=BLUE, lw=2, label="typical (median) IPO")
    ax.plot(L.index, L["mean"], color=ORANGE, lw=2, label="average IPO (pulled up by a few big winners)")
    for k, lab in ((126, "lockups end\n(~6 months)"), (252, "1 year")):
        ax.axvline(k, color="#ddd", lw=1, ls="--")
        ax.text(k + 4, ax.get_ylim()[1], lab, fontsize=9, color="#666", va="top")
    ax.set_xlabel("trading days after the first day")
    ax.set_ylabel("value vs QQQ (1 = day-1 close)")
    ax.set_title(f"08  {n} US IPOs, 2008-2026: value relative to QQQ after buying at the day-1 close")
    ax.legend(loc="lower left")
    save(fig, "08_ipo_life_curve.png")


def chart09():
    if not need("09_moonshot_mc/out/summary_base.csv", "09_moonshot_mc/out/real_check.csv"):
        return
    S = pd.read_csv(os.path.join(P, "09_moonshot_mc/out/summary_base.csv"), index_col=0)
    Q = pd.read_csv(os.path.join(P, "09_moonshot_mc/out/real_check.csv")).set_index("rule")
    rows = [
        ("C1 best picker top 10", "ML picker, top 10"),
        ("C1 best picker top 50", "ML picker, top 50"),
        ("R7 let winners run", "Let winners run"),
        ("R3 top 50 momentum", "Momentum, top 50"),
        ("R8 80% index + 20% top 10", "80% index + 20% picks"),
    ]
    y = np.arange(len(rows))[::-1]
    sim = [100 * S.loc[r, "median_vs_B1"] for r, _ in rows]
    real = [100 * Q.loc[r, "end_vs_QQQ"] for r, _ in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    a.barh(y, np.minimum(sim, 100), color=BLUE, height=0.6)
    a.set_yticks(y, [lab for _, lab in rows])
    for yy, v in zip(y, sim):
        a.text(min(v, 100) + 2 if v >= 0 else 2, yy, f"{v:+.0f}%", va="center", fontsize=9)
    a.axvline(0, color="#555", lw=1)
    a.set_xlim(-10, 130)
    a.set_xlabel("median end value vs the simulated index, %")
    a.set_title("Simulation: 1,000 15-year markets", fontweight="normal")
    b.barh(y, real, color=ORANGE, height=0.6)
    for yy, v in zip(y, real):
        b.text(v + 1.5, yy, f"{v:+.0f}%", va="center", ha="left", fontsize=9, color="white")
    b.axvline(0, color="#555", lw=1)
    b.set_xlim(-85, 5)
    b.set_xlabel("end value vs QQQ DCA, %")
    b.set_title("Real US stocks, 2012-2026", fontweight="normal")
    fig.suptitle(
        "09  Moonshot Monte Carlo: winners in the simulation, losers in real data", x=0.01, ha="left", fontweight="bold"
    )
    save(
        fig,
        "09_moonshot_mc.png",
        "The ML picker's simulated result (+269%) is cut off at 100%. "
        "Same rules, same costs, monthly DCA, trades filled the day after each signal.",
    )


if __name__ == "__main__":
    for f in (chart01, chart02, chart03, chart04, chart05, chart06, chart07, chart08, chart09):
        f()
