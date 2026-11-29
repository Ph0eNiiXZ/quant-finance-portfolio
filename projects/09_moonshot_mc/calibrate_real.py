"""Project 09, step 1: the real-market numbers the simulation must reproduce (2009-2026 panel from projects 06/07)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr

R = os.path.join(ROOT, "projects")
D = pd.read_parquet(f"{R}/07_moonshot/data_moon.parquet")
D["month"] = pd.to_datetime(D.month)
D = D[D.month <= "2026-10-31"]
out = {}
r = D.fwd1.dropna()
out["stocks_per_month"] = D.groupby("month").size().median()
ew = D.groupby("month").fwd1.mean()
cw = D.groupby("month").apply(lambda g: np.average(g.fwd1.fillna(0), weights=g.mcap))
out["ew_ann_ret"] = (1 + ew.dropna()).prod() ** (12 / ew.notna().sum()) - 1
out["ew_ann_vol"] = ew.std() * 12**0.5
out["cw_ann_ret"] = (1 + cw).prod() ** (12 / len(cw)) - 1
out["cw_ann_vol"] = cw.std() * 12**0.5
# idiosyncratic: stock return minus EW market that month
D["idio"] = D.fwd1 - D.month.map(ew)
out["median_stock_ann_vol"] = D.vol63.median()
out["p90_stock_ann_vol"] = D.vol63.quantile(0.9)
out["p10_stock_ann_vol"] = D.vol63.quantile(0.1)
out["monthly_ret_kurtosis_excess"] = kurtosis(D.idio.dropna().clip(-0.95, 3))
out["share_month_up_50pct"] = (D.fwd1 > 0.5).mean()
out["share_month_down_30pct"] = (D.fwd1 < -0.3).mean()
x = D.dropna(subset=["up36"])
out["p10x_36m"] = (x.up36 >= 10).mean()
out["p5x_36m"] = (x.up36 >= 5).mean()
out["p2x_36m"] = (x.up36 >= 2).mean()
x = D.dropna(subset=["dn6"])
out["p_halve_6m"] = (x.dn6 <= 0.5).mean()
x = D.dropna(subset=["fwd36"])
out["median_fwd36"] = x.fwd36.median()
out["p_fwd36_below_half"] = (x.fwd36 < 0.5).mean()
# vol persistence: correlation of vol63 now vs 12 months later
D = D.sort_values(["ticker", "month"])
D["vol_lead12"] = D.groupby("ticker").vol63.shift(-12)
out["vol_rank_persist_12m"] = D[["vol63", "vol_lead12"]].corr(method="spearman").iloc[0, 1]
# signal ICs vs next month
for c in ["r_mom12_1", "r_vol63", "r_rev_g", "r_gpa"]:
    ic = D.dropna(subset=[c, "fwd1"]).groupby("month").apply(lambda g: spearmanr(g[c], g.fwd1)[0])
    out["IC_" + c] = ic.mean()
# IC of the signals for 10x in 36m (AUC-like: mean rank of 10x names)
x = D.dropna(subset=["up36"])
for c in ["r_vol63", "r_rev_g", "r_mom12_1", "r_log_mcap"]:
    out["mean_rank_of_10x_" + c] = x.loc[x.up36 >= 10, c].mean()
# entry/exit counts
first = D.groupby("ticker").month.min()
last = D.groupby("ticker").month.max()
out["new_names_per_year"] = first[first > "2010-01-01"].groupby(first.dt.year).size().median()
out["names_leaving_per_year"] = last[last < "2026-01-01"].groupby(last.dt.year).size().median()
S = pd.Series(out)
S.to_csv("real_targets.csv")
print(S.round(4).to_string())
