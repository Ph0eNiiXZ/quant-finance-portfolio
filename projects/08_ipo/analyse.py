"""Project 8, step 2: (A) day-1 shape, (B) can it be predicted at the open, (C) when is it 'safe' to enter vs QQQ."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
QD = os.path.join(ROOT, ".cache", "qdata")  # raw download cache

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
H = HERE
I = pd.read_csv(os.path.join(H, "ipo_list.csv"), parse_dates=["first_day", "prospectus"])
q = pd.read_parquet(os.path.join(H, "..", "07_moonshot", "qqq.parquet")).adj
q.index = q.index.normalize()
qr = q.pct_change()
recs = []
paths = {}
for _, r in I.iterrows():
    d = pd.read_parquet(f"{QD}/ipo_d/{r.ticker}.parquet")
    d.index = d.index.normalize()
    d = d[~d.index.duplicated()]
    if len(d) < 2:
        continue
    o, h, l, c = d.iloc[0][["open", "high", "low", "close"]]
    if not o or o <= 0:
        continue
    adj = d.adj / d.adj.iloc[0] * c  # adjusted path, scaled so day-1 close = c (splits/dividends handled)
    x = dict(
        ticker=r.ticker,
        first=d.index[0],
        sic=r.sic,
        exch=r.exch,
        open=o,
        d1_ret=c / o - 1,
        d1_up=h / o - 1,
        d1_dn=l / o - 1,
        n=len(d),
    )
    # entries: day index k at close (k=0 = day-1 close), plus day-1 open; hold 252 days
    ent = {"day-1 open": (0, o), "day-1 close": (0, c)}
    for k in (5, 21, 63, 126, 252):
        ent[f"day {k}"] = (k, None)
    for name, (k, px) in ent.items():
        if k + 252 >= len(d):
            continue
        p0 = px if px else adj.iloc[k]
        p1 = adj.iloc[k + 252]
        if name == "day-1 open":
            p0 = o * adj.iloc[0] / c
        seg = adj.iloc[k : k + 253]
        t0, t1 = adj.index[k], adj.index[k + 252]
        qx = q.asof(t1) / q.asof(t0) if name != "day-1 open" else q.asof(t1) / q.asof(t0 - pd.Timedelta(days=1))
        x[f"r_{name}"] = p1 / p0
        x[f"q_{name}"] = qx
        x[f"dd_{name}"] = (
            (seg / seg.cummax()).min()
            if name != "day-1 open"
            else min((seg / np.maximum.accumulate(np.r_[p0, seg.values])[1:]).min(), seg.min() / p0)
        )
    # rule: first close above day-1 close after day 21 (an "IPO base" breakout), hold 252
    after = adj.iloc[22:]
    br = after[after > adj.iloc[0]]
    if len(br) and adj.index.get_loc(br.index[0]) + 252 < len(d):
        k = adj.index.get_loc(br.index[0])
        x["r_base breakout"] = adj.iloc[k + 252] / adj.iloc[k]
        x["q_base breakout"] = q.asof(adj.index[k + 252]) / q.asof(adj.index[k])
        seg = adj.iloc[k : k + 253]
        x["dd_base breakout"] = (seg / seg.cummax()).min()
        x["k_breakout"] = k
    # rule: after lockup (day 126) only if above 50-day average
    if len(d) > 126 + 252:
        ma = adj.rolling(50).mean()
        cand = [k for k in range(126, min(len(d) - 252, 400)) if adj.iloc[k] > ma.iloc[k]]
        if cand:
            k = cand[0]
            x["r_lockup+trend"] = adj.iloc[k + 252] / adj.iloc[k]
            x["q_lockup+trend"] = q.asof(adj.index[k + 252]) / q.asof(adj.index[k])
            seg = adj.iloc[k : k + 253]
            x["dd_lockup+trend"] = (seg / seg.cummax()).min()
    recs.append(x)
    # life curve vs QQQ, relative to day-1 close, first 504 days
    a = adj.iloc[:505] / adj.iloc[0]
    qq = (q.reindex(a.index).ffill() / q.asof(a.index[0])).values
    paths[r.ticker] = pd.Series(a.values / qq)
X = pd.DataFrame(recs)
X.to_csv(os.path.join(H, "ipo_table.csv"), index=False)
print("IPOs with data:", len(X))


# (A) day-1 shape
def shape(r):
    if r.d1_up >= 0.10 and r.d1_ret < 0:
        return "pop then fade below open"
    if r.d1_ret >= 0.05:
        return "up and holds (+5% or more)"
    if r.d1_up < 0.03 and r.d1_ret <= -0.05:
        return "straight down"
    if r.d1_ret < 0:
        return "drifts lower"
    return "flat to small gain"


X["shape"] = X.apply(shape, axis=1)
A = X.groupby("shape").agg(
    n=("ticker", "size"),
    avg_close_vs_open=("d1_ret", "median"),
    avg_high=("d1_up", "median"),
    avg_low=("d1_dn", "median"),
    next_year_vs_qqq=("r_day-1 close", lambda s: np.nan),
)
A["share"] = A.n / A.n.sum()
X["xs_close"] = X["r_day-1 close"] / X["q_day-1 close"]
A["median_1y_after_vs_qqq"] = X.groupby("shape").xs_close.median()
A["beat_qqq_1y"] = X.groupby("shape").apply(lambda g: (g.xs_close > 1).mean())
A = A.drop(columns="next_year_vs_qqq").sort_values("n", ascending=False)
A.to_csv(os.path.join(H, "day1_shapes.csv"))
print(A.round(3).to_string())
print(
    "day-1 close above open: %.0f%%; median close/open %.1f%%; median high %.1f%%; median low %.1f%%"
    % (100 * (X.d1_ret > 0).mean(), 100 * X.d1_ret.median(), 100 * X.d1_up.median(), 100 * X.d1_dn.median())
)

# (B) predict day-1 direction at the open
X = X.sort_values("first").reset_index(drop=True)


# average day-1 return of the 10 most recent IPOs that listed on an EARLIER day (same-day IPOs are not known yet)
def heat(t, k=10):
    prev = X[X["first"] < t].tail(k)
    return prev.d1_ret.mean() if len(prev) >= 5 else np.nan


X["heat10"] = [heat(t) for t in X["first"]]
X["count90"] = [((X["first"] < t) & (X["first"] >= t - pd.Timedelta(days=90))).sum() for t in X["first"]]
X["q21"] = [q.asof(t - pd.Timedelta(days=1)) / q.asof(t - pd.Timedelta(days=31)) - 1 for t in X["first"]]
X["qvol"] = [qr[: t - pd.Timedelta(days=1)].tail(21).std() * np.sqrt(252) for t in X["first"]]
X["logopen"] = np.log(X.open)
X["tech"] = X.sic.astype(str).str[:2].isin(["35", "36", "73", "38"]).astype(int)
X["bio"] = X.sic.astype(str).isin(["2834", "2836", "8731", "3841"]).astype(int)
X["nyse"] = (X.exch == "NYSE").astype(int)
X["y"] = (X.d1_ret > 0).astype(int)
F = ["heat10", "count90", "q21", "qvol", "logopen", "tech", "bio", "nyse"]
Z = X.dropna(subset=F)
pr_lr = []
pr_gb = []
ys = []
for Y in range(2016, 2027):
    tr = Z[Z["first"].dt.year < Y]
    te = Z[Z["first"].dt.year == Y]
    if len(te) == 0:
        continue
    lr = LogisticRegression(C=0.5, max_iter=500).fit((tr[F] - tr[F].mean()) / tr[F].std(), tr.y)
    pr_lr += list(lr.predict_proba((te[F] - tr[F].mean()) / tr[F].std())[:, 1])
    gb = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=30, verbose=-1).fit(
        tr[F], tr.y
    )
    pr_gb += list(gb.predict_proba(te[F])[:, 1])
    ys += list(te.y)
ys = np.array(ys)
print(
    f"(B) day-1 up/down at the open, {len(ys)} out-of-sample IPOs 2016-26: base up rate {ys.mean():.2f}; AUC logistic {roc_auc_score(ys, pr_lr):.3f}, LightGBM {roc_auc_score(ys, pr_gb):.3f}"
)
pl = np.array(pr_lr)
print(
    "   top third by logistic: up rate %.2f; bottom third %.2f"
    % (ys[pl >= np.quantile(pl, 2 / 3)].mean(), ys[pl <= np.quantile(pl, 1 / 3)].mean())
)
print(Z[F + ["y"]].corr()["y"].round(3).to_string())

# (C) when to enter
rows = []
for e in [
    "day-1 open",
    "day-1 close",
    "day 5",
    "day 21",
    "day 63",
    "day 126",
    "day 252",
    "base breakout",
    "lockup+trend",
]:
    g = X.dropna(subset=[f"r_{e}"])
    xs = g[f"r_{e}"] / g[f"q_{e}"]
    rows.append(
        dict(
            entry=e,
            n=len(g),
            median_1y=g[f"r_{e}"].median() - 1,
            mean_1y=g[f"r_{e}"].mean() - 1,
            qqq_mean=g[f"q_{e}"].mean() - 1,
            mean_vs_qqq=(g[f"r_{e}"] - g[f"q_{e}"]).mean(),
            beat_qqq=(xs > 1).mean(),
            lost_half=(g[f"r_{e}"] < 0.5).mean(),
            median_worst_fall=g[f"dd_{e}"].median(),
        )
    )
C = pd.DataFrame(rows)
C.to_csv(os.path.join(H, "entry_scores.csv"), index=False)
print(C.round(3).to_string(index=False))
P = pd.DataFrame(paths)
life = pd.DataFrame({"median": P.median(axis=1), "mean": P.mean(axis=1), "n": P.count(axis=1)})
life.to_csv(os.path.join(H, "life_curve.csv"))
print(life.iloc[[0, 1, 5, 21, 63, 126, 189, 252, 378, 504]].round(3).to_string())
X.to_csv(os.path.join(H, "ipo_table.csv"), index=False)
