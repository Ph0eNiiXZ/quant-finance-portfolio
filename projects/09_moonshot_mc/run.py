"""Project 09: train the best realistic picker (C1) on 200 training histories, then run every rule on 1,000
separate test histories. Writes results_by_history.csv and summary.csv.

usage: python run.py [n_test] [tag] [json overrides for the simulator]
"""

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool, get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
warnings.filterwarnings("ignore")

from rules import metrics, ranks, run_all  # noqa: E402
from sim import simulate  # noqa: E402

T = 192  # 12 months of signal history, then 15 years of investing
N_TRAIN = 200
FEATS = ["vol", "mom", "growth", "quality", "size"]


def features(h):
    """Stock-month feature tensor (T, M, F): ranks and raw values of the observable signals."""
    rk = ranks(h)
    from sim import xrank

    size_rank = xrank(h["sig"]["size"])
    parts = [rk["vol"], rk["mom"], rk["growth"], rk["quality"], size_rank]
    parts += [h["sig"][k] for k in ["vol", "mom", "growth", "quality"]]
    return np.stack(parts, axis=-1)


def train_rows(seed, p, label):
    rng = np.random.default_rng(seed + 7)
    h = simulate({**p, "T": T}, seed=seed)
    X = features(h)
    y = h[label]
    ok = h["alive"] & ~np.isnan(X).any(-1)
    ok[:12] = False
    if label == "fut10":
        ok[T - 36 :] = False
    keep = ok & ((y & ok) | (rng.random(ok.shape) < 0.04))  # all positives, 4% of negatives
    w = np.where(y[keep], 1.0, 1 / 0.04)
    return X[keep], y[keep], w


def train_picker(p, label="moon"):
    from sklearn.ensemble import HistGradientBoostingClassifier

    with Pool(4) as pool:
        parts = pool.starmap(train_rows, [(10_000 + s, p, label) for s in range(N_TRAIN)])
    X = np.concatenate([a for a, _, _ in parts])
    y = np.concatenate([b for _, b, _ in parts])
    w = np.concatenate([c for _, _, c in parts])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    model.fit(X, y, sample_weight=w)
    return model


MODEL = None
P = {}


def picker(h):
    X = features(h)
    T_, M, F = X.shape
    flat = X.reshape(-1, F)
    ok = ~np.isnan(flat).any(1)
    s = np.full(len(flat), np.nan)
    s[ok] = MODEL.predict_proba(flat[ok])[:, 1]
    return s.reshape(T_, M)


def one(seed):
    h = simulate({**P, "T": T}, seed=seed)
    out = run_all(h, picker if MODEL is not None else None)
    rows = []
    for name, res in out.items():
        m = metrics(h, res)
        m.update(rule=name, seed=seed)
        rows.append(m)
    return rows


def init(model, p):
    global MODEL, P
    MODEL, P = model, p


def summarise(df):
    b1 = df[df.rule.str.startswith("B1")].set_index("seed").end
    df = df.assign(vs_b1=df.end / df.seed.map(b1) - 1)
    g = df.groupby("rule", sort=False)
    s = pd.DataFrame(
        dict(
            median_end=g.end.median(),
            median_vs_B1=g.vs_b1.median(),
            share_beat_B1=g.vs_b1.apply(lambda x: (x > 0).mean()),
            p_ride_10x=g.rides10.apply(lambda x: (x > 0).mean()),
            mean_10x_rides=g.rides10.mean(),
            p_pick_10x=g.picks10.apply(lambda x: (x > 0).mean()),
            p_fall_50=g.dd.apply(lambda x: (x <= -0.5).mean()),
            median_cagr=g.cagr.median(),
            median_worst_fall=g.dd.median(),
        )
    )
    s["passes_sim"] = (s.median_vs_B1 > 0) & (s.share_beat_B1 >= 0.6)
    return s


if __name__ == "__main__":
    n_test = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    tag = sys.argv[2] if len(sys.argv) > 2 else "base"
    p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    t0 = time.time()
    model = train_picker(p)
    print(f"[{tag}] picker trained in {time.time() - t0:.0f}s", flush=True)
    # fresh worker processes (forking after the OpenMP model fit can hang), one thread each
    os.environ["OMP_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(4, initializer=init, initargs=(model, p)) as pool:
        rows = [r for rs in pool.imap_unordered(one, range(n_test), chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    os.makedirs("out", exist_ok=True)
    df.to_csv(f"out/results_by_history_{tag}.csv", index=False)
    s = summarise(df)
    s.to_csv(f"out/summary_{tag}.csv")
    pd.set_option("display.width", 220)
    print(s.round(3).to_string())
    print(f"[{tag}] done in {time.time() - t0:.0f}s")
