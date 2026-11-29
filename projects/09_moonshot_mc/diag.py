"""Project 09 diagnostic: is the gap between simulation and real data about the picker or about the world?

1. The rank-only picker (the version used on real data) run in the simulation on 200 test histories.
2. How well its score finds future 10x stocks: AUC in the simulation vs in the real panel.
Writes out/diag.csv.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script
warnings.filterwarnings("ignore")

import real  # noqa: E402
import rules  # noqa: E402
from sim import simulate  # noqa: E402

MODEL = None


def init(m):
    global MODEL
    MODEL = m


def one(seed):
    from sklearn.metrics import roc_auc_score

    h = simulate({"T": 192}, seed=seed)
    S = real.score_with(MODEL, h)
    ends = {}
    for k in (10, 50):
        ends[k] = rules.run_rebalanced(h, rules.equal_top(h, S, k))[0]
    b1 = rules.run_rebalanced(h, lambda t: rules.cw_weights(h, t))[0]
    ok = h["alive"] & ~np.isnan(S)
    ok[:12] = False
    ok[192 - 36 :] = False
    auc10 = roc_auc_score(h["fut10"][ok], S[ok])
    auc_vol = roc_auc_score(h["fut10"][ok], np.nan_to_num(rules.ranks(h)["vol"][ok]))
    return dict(seed=seed, vs_b1_10=ends[10] / b1 - 1, vs_b1_50=ends[50] / b1 - 1, auc10=auc10, auc10_vol=auc_vol)


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score

    model = real.train_rank_picker()
    os.environ["OMP_NUM_THREADS"] = "1"
    from multiprocessing import get_context

    with get_context("spawn").Pool(4, initializer=init, initargs=(model,)) as pool:
        sim = pd.DataFrame(pool.map(one, range(200)))
    h, months = real.real_history()
    S = real.score_with(model, h)
    D = pd.read_parquet("real_panel.parquet")
    D = D[D.month <= "2023-09-30"].dropna(subset=["up36"])
    mi = {m: i for i, m in enumerate(months)}
    tick = sorted(pd.read_parquet("real_panel.parquet").query("month <= @real.END_MONTH").ticker.unique())
    ti = {t: i for i, t in enumerate(tick)}
    s = S[D.month.map(mi).values, D.ticker.map(ti).values]
    ok = ~np.isnan(s)
    y = (D.up36.values >= 10)[ok]
    real_auc = roc_auc_score(y, s[ok])
    real_auc_vol = roc_auc_score(y, D.r_vol63.fillna(0.5).values[ok])
    out = pd.DataFrame(
        {
            "sim (200 histories)": [
                sim.vs_b1_10.median(),
                (sim.vs_b1_10 > 0).mean(),
                sim.vs_b1_50.median(),
                (sim.vs_b1_50 > 0).mean(),
                sim.auc10.mean(),
                sim.auc10_vol.mean(),
            ],
            "real 2012-2026": [np.nan, np.nan, np.nan, np.nan, real_auc, real_auc_vol],
        },
        index=[
            "rank-only C1 top 10: median vs B1",
            "top 10: share beating B1",
            "top 50: median vs B1",
            "top 50: share beating B1",
            "AUC of picker score for a future 10x",
            "AUC of volatility rank alone",
        ],
    )
    out.to_csv("out/diag.csv")
    print(out.round(3).to_string())
