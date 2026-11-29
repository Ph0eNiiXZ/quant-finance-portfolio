"""Project 09, step 6, real-data check: the best non-oracle rules from the simulation on the real US stock panel,
Jan 2012 - Oct 2026, monthly DCA with next-day fills, against QQQ DCA (same deposits, fills and costs).

The real panel is put in the same shape as a simulated history so the very same rule code runs on it:
  R = next-day-fill monthly return (fwd1d), signals: vol = 63-day vol, mom = 12-1 momentum,
  growth = revenue growth, quality = gross profit / assets, size = log market cap.
C1 on real data is a rank-only version of the picker (trained on 200 simulated histories with the true
moonshot labels, using only the cross-sectional ranks, since raw signal units differ between sim and real).

Survivor universe: the panel holds stocks listed today, so every rule here is flattered by survivorship.

usage: python real.py "R3 top 50 momentum" "R7 let winners run" ...
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import rules  # noqa: E402
from sim import simulate, xrank  # noqa: E402

from honesty_kit import bootstrap_diff, holm, sharpe  # noqa: E402

START_MONTH = "2012-01-31"
END_MONTH = "2026-09-30"  # the last month whose next-day-fill return is complete


def real_history():
    D = pd.read_parquet("real_panel.parquet")
    D = D[(D.month <= END_MONTH)].copy()
    months = pd.DatetimeIndex(sorted(D.month.unique()))
    tick = sorted(D.ticker.unique())
    ti = {t: i for i, t in enumerate(tick)}
    mi = {m: i for i, m in enumerate(months)}
    T, M = len(months), len(tick)
    r, c = D.month.map(mi).values, D.ticker.map(ti).values

    def mat(col):
        x = np.full((T, M), np.nan)
        x[r, c] = D[col].values
        return x

    R = mat("fwd1d")
    alive = ~np.isnan(R)
    sig = {
        "vol": mat("vol63"),
        "mom": mat("mom12_1"),
        "growth": mat("rev_g"),
        "quality": mat("gpa"),
        "size": mat("log_mcap"),
    }
    for k in sig:
        sig[k] = np.where(alive, sig[k], np.nan)
    P = np.cumprod(1 + np.nan_to_num(R), axis=0)
    P0 = np.vstack([np.ones(M), P[:-1]])
    h = dict(
        R=np.where(alive, R, np.nan),
        alive=alive,
        sig=sig,
        mcap=np.where(alive, mat("mcap"), np.nan),
        moon=np.zeros((T, M), bool),
        P=np.where(alive, P, np.nan),
        P0=P0,
    )
    return h, months


# ---------- rank-only C1 picker
def rank_features(h):
    rk = rules.ranks(h)
    return np.stack([rk["vol"], rk["mom"], rk["growth"], rk["quality"], xrank(h["sig"]["size"])], axis=-1)


def _train_rows(seed):
    rng = np.random.default_rng(seed + 7)
    h = simulate({"T": 192}, seed=seed)
    X, y = rank_features(h), h["moon"]
    ok = h["alive"] & ~np.isnan(X).any(-1)
    ok[:12] = False
    keep = ok & (y | (rng.random(ok.shape) < 0.04))
    return X[keep], y[keep], np.where(y[keep], 1.0, 25.0)


def train_rank_picker():
    from sklearn.ensemble import HistGradientBoostingClassifier

    with Pool(4) as pool:
        parts = pool.map(_train_rows, [10_000 + s for s in range(200)])
    X, y, w = (np.concatenate([p[i] for p in parts]) for i in range(3))
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    return m.fit(X, y, sample_weight=w)


def score_with(model, h):
    X = rank_features(h)
    T, M, F = X.shape
    flat = X.reshape(-1, F)
    ok = ~np.isnan(flat).any(1)
    s = np.full(len(flat), np.nan)
    s[ok] = model.predict_proba(flat[ok])[:, 1]
    return s.reshape(T, M)


def qqq_monthly(months):
    """QQQ return from the first trading day after each month-end to the first after the next (next-day fill)."""
    from data import px

    q = px("QQQ").sort_index()
    ext = months.append(pd.DatetimeIndex([months[-1] + pd.offsets.MonthEnd(1)]))
    pos = np.searchsorted(q.index.values, (ext + pd.Timedelta(days=1)).values)
    p = q.values[np.minimum(pos, len(q) - 1)]
    return p[1:] / p[:-1] - 1


def dca_end(rets):
    v = 0.0
    for r in rets:
        v = (v + rules.MONTHLY * (1 - rules.C)) * (1 + r)
    return v


if __name__ == "__main__":
    wanted = sys.argv[1:]
    h, months = real_history()
    rules.START = int(np.searchsorted(months, pd.Timestamp(START_MONTH)))
    picker = None
    if any(w.startswith("C1") for w in wanted):
        model = train_rank_picker()
        S = score_with(model, h)
        picker = lambda _h: S  # noqa: E731
    out = rules.run_all(h, picker)
    q = qqq_monthly(months)[rules.START :]
    q_end = dca_end(q)
    rows, pvals = [], []
    for name in ["B1 index (cap-weighted)", "B2 equal-weight all"] + wanted:
        end, tw, buys, held = out[name]
        r = tw[1:] / tw[:-1] - 1  # months START+1 .. end (the first month's NAV is the base)
        qr = q[1 : len(tw)]
        bd = bootstrap_diff(r, qr, stat="sharpe", n=5000)
        m = rules.metrics(h, out[name])
        rows.append(
            dict(
                rule=name,
                end=end,
                end_vs_QQQ=end / q_end - 1,
                cagr=m["cagr"],
                worst_fall=m["dd"],
                sharpe=sharpe(r),
                sharpe_QQQ=sharpe(qr),
                p_sharpe_gap_le_0=bd["p"],
                rides10=m["rides10"],
                picks10=m["picks10"],
                passes=(end > q_end) and bd["p"] < 0.10,
            )
        )
        pvals.append(bd["p"])
    df = pd.DataFrame(rows)
    df["holm_p"] = holm(np.array(pvals))
    qq = dict(rule="QQQ DCA", end=q_end, end_vs_QQQ=0.0, cagr=np.prod(1 + q) ** (12 / len(q)) - 1)
    df = pd.concat([pd.DataFrame([qq]), df])
    os.makedirs("out", exist_ok=True)
    df.to_csv("out/real_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"real data {months[rules.START].date()} .. {months[-1].date()}, {len(q)} months")
    print(df.round(3).to_string(index=False))
