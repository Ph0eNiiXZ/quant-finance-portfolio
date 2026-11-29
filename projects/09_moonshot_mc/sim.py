"""Project 09: a simulated US stock market with crashes, rate shocks, sector booms and busts, stock spikes and
collapses, mergers, bankruptcies and a hidden set of true moonshots. Monthly, vectorised over stocks.

simulate(p, seed) returns one history:
  R[t, i]     return of stock slot i in month t (NaN when not listed); a bankruptcy month has -80..-100%
  alive[t, i] listed at the start of month t (can be bought at the month-t decision)
  sig[name][t, i]  signals known at the start of month t (vol, mom, growth, quality, size)
  moon[t, i]  stock is a true moonshot at the start of month t (hidden from rules except the oracle)
  mcap[t, i]  market cap at the start of month t
  fut10[t, i] the stock's price reaches >= 10x its month-t start price within the next 36 months
  halve6[t,i] its price falls to <= 0.5x within the next 6 months
"""

import numpy as np

BASE = dict(
    T=180,
    N=1200,
    sectors=10,
    # market regimes: monthly log mean / sd (calibrated 29 Nov 2026 to real_targets.csv, see calibration.csv)
    calm_mu=0.0205,
    calm_sd=0.035,
    storm_mu=-0.012,
    storm_sd=0.06,
    p_calm_stay=0.97,
    p_storm_stay=0.85,
    p_crash=0.006,
    crash_lo=-0.25,
    crash_hi=-0.12,
    p_rate_shock=0.02,
    rate_mkt=-0.04,
    rate_growth=-0.08,
    p_boom=0.005,
    boom_mu=0.015,
    boom_len=(6, 24),
    bust_mu=-0.015,
    # stocks
    beta_sd=0.15,
    beta_vol=0.25,
    size_vol=0.5,
    idio_med=0.07,
    idio_disp=0.45,
    vol_ar=0.9,
    vol_shock=0.1,
    t_df=6,
    alpha_sd=0.003,
    alpha_mean=0.0,
    vol_alpha=-0.004,
    p_spike=0.001,
    spike=(0.4, 1.0),
    p_collapse=0.008,
    collapse=(-0.9, -0.4),
    fail_rate=0.02,
    merge_rate=0.035,
    merge_prem=0.25,
    # moonshots
    q_list=0.02,
    h_moon=0.0004,
    moon_alpha=0.04,
    moon_len=(24, 60),
    moon_vol=2.0,
    post_alpha=-0.03,
    post_len=12,
    # observable signal noise (bigger = less informative)
    growth_noise=4.0,
    quality_noise=1.0,
    vol_obs_noise=0.15,
)


def simulate(p=None, seed=0):
    p = {**BASE, **(p or {})}
    rng = np.random.default_rng(seed)
    T, N = p["T"], p["N"]
    M = int(N * (1 + 0.12 * T / 12)) + 50  # slots incl. future IPOs
    # ---- market
    calm = np.empty(T, bool)
    calm[0] = True
    for t in range(1, T):
        stay = p["p_calm_stay"] if calm[t - 1] else p["p_storm_stay"]
        calm[t] = calm[t - 1] if rng.random() < stay else not calm[t - 1]
    m = np.where(
        calm,
        p["calm_mu"] + p["calm_sd"] * rng.standard_normal(T),
        p["storm_mu"] + p["storm_sd"] * rng.standard_normal(T),
    )
    crash = rng.random(T) < p["p_crash"]
    m += crash * rng.uniform(p["crash_lo"], p["crash_hi"], T)
    rate = rng.random(T) < p["p_rate_shock"]
    m += rate * p["rate_mkt"]
    # sector booms and busts
    sec_eff = np.zeros((T, p["sectors"]))
    for k in range(p["sectors"]):
        t = 0
        while t < T:
            if rng.random() < p["p_boom"]:
                L = rng.integers(*p["boom_len"])
                sec_eff[t : t + L, k] += p["boom_mu"]
                sec_eff[t + L : t + 2 * L, k] += p["bust_mu"]
                t += 2 * L
            else:
                t += 1
    # ---- stock slots
    born = np.full(M, T + 1)
    born[:N] = 0
    sector = rng.integers(0, p["sectors"], M)
    zs = rng.standard_normal(M)
    sig0 = p["idio_med"] * np.exp(p["idio_disp"] * zs)
    beta = 1 + p["beta_vol"] * zs + p["beta_sd"] * rng.standard_normal(M)  # riskier stocks have higher beta
    alpha0 = (
        p["alpha_mean"] + p["alpha_sd"] * rng.standard_normal(M) + p["vol_alpha"] * zs
    )  # lottery stocks are overpriced (low-vol anomaly)
    qual = rng.standard_normal(M)  # true quality (higher = safer)
    fail_h = p["fail_rate"] / 12 * np.exp(-0.8 * qual) / np.exp(0.32)  # mean ~ fail_rate
    zsize = -p["size_vol"] * zs + np.sqrt(1 - p["size_vol"] ** 2) * rng.standard_normal(M)  # small caps are riskier
    mc0 = np.exp(np.log(2e9) + 1.5 * zsize)
    mc0[N:] = np.exp(np.log(1e9) + 1.2 * zsize[N:])
    moon_left = np.zeros(M, int)
    post_left = np.zeros(M, int)
    first = rng.random(M) < p["q_list"]
    moon_left[first] = rng.integers(*p["moon_len"], first.sum())
    lv = np.zeros(M)  # log-vol deviation (clustering)
    R = np.full((T, M), np.nan)
    alive = np.zeros((T, M), bool)
    moon = np.zeros((T, M), bool)
    mcap = np.full((T, M), np.nan)
    alpha_true = np.zeros((T, M))
    sig_true = np.zeros((T, M))
    listed = born == 0
    dead = np.zeros(M, bool)
    mc = mc0.copy()
    next_slot = N
    for t in range(T):
        alive[t] = listed & ~dead
        a = alive[t]
        moon[t] = a & (moon_left > 0)
        mcap[t, a] = mc[a]
        alpha = (
            alpha0
            + np.where(moon_left > 0, p["moon_alpha"], 0)
            + np.where((moon_left == 0) & (post_left > 0), p["post_alpha"], 0)
        )
        alpha_true[t] = alpha
        lv = p["vol_ar"] * lv + p["vol_shock"] * rng.standard_normal(M)
        sig = (
            sig0
            * np.exp(lv - p["vol_shock"] ** 2 / (2 * (1 - p["vol_ar"] ** 2)))
            * np.where(moon_left > 0, p["moon_vol"], 1)
        )
        sig_true[t] = np.sqrt(sig**2 + (beta * (p["calm_sd"] if calm[t] else p["storm_sd"])) ** 2)
        z = np.clip(rng.standard_t(p["t_df"], M) / np.sqrt(p["t_df"] / (p["t_df"] - 2)), -8, 8)
        jump = (rng.random(M) < p["p_spike"]) * rng.uniform(*p["spike"], M) + (
            rng.random(M) < p["p_collapse"]
        ) * rng.uniform(*p["collapse"], M)
        growthy = (alpha - alpha.mean()) / (alpha.std() + 1e-9)
        lr = (
            beta * m[t]
            + sec_eff[t, sector]
            + alpha
            - 0.5 * sig**2
            + sig * z
            + jump
            + rate[t] * p["rate_growth"] * np.clip(growthy, 0, 3)
        )
        r = np.expm1(np.clip(lr, -4.0, 1.6))  # cap one month at about -98% / +400%
        fail = a & (rng.random(M) < fail_h * (1 + (sig > 0.2)))
        merge = a & ~fail & (rng.random(M) < p["merge_rate"] / 12)
        r[fail] = -rng.uniform(0.8, 1.0, fail.sum())
        r[merge] = p["merge_prem"]
        R[t, a] = r[a]
        mc[a] *= 1 + r[a]
        dead |= fail | merge
        # moonshot clocks
        ending = moon_left == 1
        post_left[ending] = p["post_len"]
        moon_left = np.maximum(moon_left - 1, 0)
        post_left = np.where(moon_left == 0, np.maximum(post_left - 1, 0), post_left)
        new_moon = a & (moon_left == 0) & (post_left == 0) & (rng.random(M) < p["h_moon"])
        moon_left[new_moon] = rng.integers(*p["moon_len"], new_moon.sum())
        # IPOs replace leavers
        k = int((fail | merge).sum())
        if k and next_slot + k <= M:
            idx = np.arange(next_slot, next_slot + k)
            listed[idx] = True
            born[idx] = t + 1
            next_slot += k
    # ---- prices, outcomes and signals
    lr = np.log1p(np.nan_to_num(R, nan=0.0))
    P = np.exp(np.cumsum(lr, axis=0))  # price at end of month t (relative)
    P0 = np.vstack([np.ones(M), P[:-1]])  # price at start of month t
    fut10 = np.zeros((T, M), bool)
    halve6 = np.zeros((T, M), bool)
    Pm = np.where(alive, P, np.nan)
    for h in range(36):
        sh = np.full_like(Pm, np.nan)
        sh[: T - h] = Pm[h:]
        fut10 |= sh >= 10 * P0
        if h < 6:
            halve6 |= sh <= 0.5 * P0
    fut10[T - 36 :] = False  # unknown outcome: not used
    sig = {}
    Rz = np.where(alive, R, np.nan)
    # observable volatility: like a 63-trading-day estimate from daily data, i.e. last month's true
    # volatility measured with small error (a monthly-return std over 6 points would be far noisier)
    vol = np.full((T, M), np.nan)
    mom = np.full((T, M), np.nan)
    vol[1:] = sig_true[:-1] * np.sqrt(12) * np.exp(p["vol_obs_noise"] * rng.standard_normal((T - 1, M)))
    vol[1:][~alive[:-1]] = np.nan
    for t in range(12, T):
        mom[t] = np.nanprod(1 + Rz[t - 12 : t - 1], axis=0) - 1
    sig["vol"] = vol
    sig["mom"] = mom
    sig["growth"] = alpha_true / 0.01 + p["growth_noise"] * rng.standard_normal((T, M))
    sig["quality"] = qual[None, :] + p["quality_noise"] * rng.standard_normal((T, M))
    sig["size"] = np.log(mcap)
    for k in sig:
        sig[k] = np.where(alive, sig[k], np.nan)
    return dict(
        P=Pm,
        P0=P0,
        R=R,
        alive=alive,
        sig=sig,
        moon=moon,
        mcap=mcap,
        fut10=fut10,
        halve6=halve6,
        born=born,
        p=p,
        calm=calm,
        crash=crash,
    )


def xrank(x):
    """Cross-sectional percentile rank per month (NaN stays NaN)."""
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        v = x[t]
        ok = ~np.isnan(v)
        if ok.sum() > 1:
            o = v[ok].argsort().argsort()
            out[t, ok] = o / (ok.sum() - 1)
    return out


def calib_stats(H):
    """The same statistics as real_targets.csv, from one or more simulated histories."""
    from scipy.stats import kurtosis, spearmanr

    s = {
        k: []
        for k in [
            "p10x_36m",
            "p_halve_6m",
            "median_stock_ann_vol",
            "p90_stock_ann_vol",
            "ew_ann_ret",
            "ew_ann_vol",
            "cw_ann_ret",
            "cw_ann_vol",
            "kurt",
            "share_month_up_50pct",
            "share_month_down_30pct",
            "mean_rank_of_10x_vol",
            "mean_rank_of_10x_growth",
            "IC_mom",
            "IC_vol",
            "IC_growth",
            "fail_per_year",
        ]
    }
    for h in H:
        R, A = h["R"], h["alive"]
        T = R.shape[0]
        valid = A[: T - 36]
        s["p10x_36m"].append(h["fut10"][: T - 36][valid].mean())
        s["p_halve_6m"].append(h["halve6"][: T - 6][A[: T - 6]].mean())
        v = h["sig"]["vol"][12:][A[12:]]
        s["median_stock_ann_vol"].append(np.nanmedian(v))
        s["p90_stock_ann_vol"].append(np.nanquantile(v, 0.9))
        ew = np.nanmean(R, axis=1)
        w = np.where(A, h["mcap"], 0)
        cw = np.nansum(np.nan_to_num(R) * w, axis=1) / w.sum(1)
        s["ew_ann_ret"].append(np.prod(1 + ew) ** (12 / T) - 1)
        s["ew_ann_vol"].append(ew.std() * 12**0.5)
        s["cw_ann_ret"].append(np.prod(1 + cw) ** (12 / T) - 1)
        s["cw_ann_vol"].append(cw.std() * 12**0.5)
        idio = (R - ew[:, None])[A]
        s["kurt"].append(kurtosis(np.clip(idio, -0.95, 3)))
        s["share_month_up_50pct"].append((R[A] > 0.5).mean())
        s["share_month_down_30pct"].append((R[A] < -0.3).mean())
        rv = xrank(h["sig"]["vol"])
        rg = xrank(h["sig"]["growth"])
        f = h["fut10"].copy()
        f[:12] = False
        s["mean_rank_of_10x_vol"].append(np.nanmean(rv[f]))
        s["mean_rank_of_10x_growth"].append(np.nanmean(rg[f]))
        for k in ["mom", "vol", "growth"]:
            x = h["sig"][k]
            ics = []
            for t in range(13, T, 3):
                ok = A[t] & ~np.isnan(x[t]) & ~np.isnan(R[t])
                ics.append(spearmanr(x[t][ok], R[t][ok])[0])
            s["IC_" + k].append(np.nanmean(ics))
        s["fail_per_year"].append(((R <= -0.8) & A).sum() / (T / 12) / A.sum(1).mean())
    return {k: float(np.mean(v)) for k, v in s.items()}


if __name__ == "__main__":
    import time

    t0 = time.time()
    H = [simulate(seed=s) for s in range(4)]
    print("4 histories in %.1fs" % (time.time() - t0))
    for k, v in calib_stats(H).items():
        print(f"{k:26} {v:.4f}")
