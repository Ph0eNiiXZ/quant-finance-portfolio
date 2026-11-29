"""Backtest honesty kit.

Answers one question about any backtest: "how much of this result is skill, and how much is luck
from trying many things?"  Pure numpy/pandas/scipy, so it runs in the test bench, in Colab or on Spark.

Tools (each one has a short docstring with the paper it comes from):
  sharpe, sharpe_se        Sharpe ratio and its error bar, allowing for skew and fat tails (Lo 2002, Mertens 2002)
  psr                      chance the true Sharpe is above a hurdle (Bailey & Lopez de Prado 2012)
  min_track_record         how many periods you need before a Sharpe is believable
  effective_trials         how many truly different ideas a pile of correlated backtests counts as
  expected_max_sharpe      the best Sharpe you'd expect from N tries of pure noise
  dsr                      deflated Sharpe: PSR with the hurdle set to that best-of-N noise level (Bailey & LdP 2014)
  pbo                      probability of backtest overfitting via CSCV (Bailey, Borwein, LdP, Zhu 2017)
  bootstrap_diff           stationary block bootstrap of "strategy minus benchmark" (Politis & Romano 1994)
  holm, bh                 multiple-testing fixes for a list of p-values (Holm 1979, Benjamini-Hochberg 1995)
  report                   all of the above in plain words for one strategy
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def _arr(r):
    r = np.asarray(pd.Series(r).dropna(), dtype=float)
    if len(r) < 8:
        raise ValueError("need at least 8 returns")
    return r


# ---------------------------------------------------------------- Sharpe and its error bar
def sharpe(r, periods=12):
    """Annualised Sharpe of excess returns r (per period). periods=12 monthly, 252 daily."""
    r = _arr(r)
    s = r.std(ddof=1)
    return 0.0 if s == 0 else r.mean() / s * np.sqrt(periods)


def _moments(r):
    r = _arr(r)
    s = r.std(ddof=1)
    sr = 0.0 if s == 0 else r.mean() / s  # per-period Sharpe
    g3 = stats.skew(r, bias=False)
    g4 = stats.kurtosis(r, fisher=False, bias=False)
    return sr, g3, g4, len(r)


def sharpe_se(r, periods=12):
    """Standard error of the annualised Sharpe. Var(SR) = (1 - g3*SR + (g4-1)/4*SR^2)/(T-1),
    per-period, then scaled by sqrt(periods). With normal returns this is about sqrt((1+SR^2/2)/T)."""
    sr, g3, g4, T = _moments(r)
    v = max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12) / (T - 1)
    return np.sqrt(v) * np.sqrt(periods)


def psr(r, sr_star=0.0, periods=12):
    """Probabilistic Sharpe ratio: P(true Sharpe > sr_star), sr_star annualised."""
    sr, g3, g4, T = _moments(r)
    s0 = sr_star / np.sqrt(periods)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - s0) * np.sqrt(T - 1) / den))


def min_track_record(r, sr_star=0.0, conf=0.95, periods=12):
    """Periods of data needed for P(true Sharpe > sr_star) >= conf, given this series' Sharpe, skew, kurtosis."""
    sr, g3, g4, T = _moments(r)
    s0 = sr_star / np.sqrt(periods)
    if sr <= s0:
        return np.inf
    z = stats.norm.ppf(conf)
    return 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (z / (sr - s0)) ** 2


# ---------------------------------------------------------------- many tries
def effective_trials(M):
    """M: T x N returns of every variant you tried. Correlated variants are not independent ideas.
    Uses the eigenvalue participation ratio (sum l)^2 / sum l^2 of the correlation matrix:
    N identical variants -> 1, N uncorrelated variants -> N."""
    C = pd.DataFrame(M).dropna().corr().values
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(lam.sum() ** 2 / (lam**2).sum())


def expected_max_sharpe(n_trials, sr_std):
    """Expected best Sharpe out of n_trials of pure noise whose Sharpes spread with std sr_std
    (False Strategy Theorem). sr_std in the same units you pass in (annualised or per-period)."""
    n = max(float(n_trials), 1.0)
    if n <= 1:
        return 0.0
    return sr_std * ((1 - EULER) * stats.norm.ppf(1 - 1 / n) + EULER * stats.norm.ppf(1 - 1 / (n * np.e)))


def dsr(r, n_trials, sr_std=None, periods=12, M=None):
    """Deflated Sharpe ratio: P(true Sharpe > what the best of n_trials noise strategies would show).
    sr_std = spread of annualised Sharpes across the trials; if M (T x N trials) is given it is measured
    from M, otherwise the noise level sqrt(periods/T) is used (honest lower bound)."""
    r = _arr(r)
    if sr_std is None:
        sr_std = (
            pd.DataFrame(M).apply(lambda c: sharpe(c, periods)).std(ddof=1)
            if M is not None
            else np.sqrt(periods / len(r))
        )
    hurdle = expected_max_sharpe(n_trials, sr_std)
    return psr(r, hurdle, periods), hurdle


def pbo(M, S=16, periods=12):
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV).
    M: T x N returns, one column per variant. Cut time into S blocks; for every way of picking S/2 blocks
    as 'in-sample', pick the variant with the best in-sample Sharpe and see where it ranks on the other half.
    PBO = share of splits where the in-sample winner lands in the bottom half out of sample.
    Returns (pbo, logits, perf_degradation_slope)."""
    X = pd.DataFrame(M).dropna().values
    T, N = X.shape
    if N < 2:
        raise ValueError("need at least 2 variants")
    S = int(S) - int(S) % 2
    blocks = np.array_split(np.arange(T), S)
    mu = np.array([X[b].sum(0) for b in blocks])
    sq = np.array([(X[b] ** 2).sum(0) for b in blocks])
    cnt = np.array([len(b) for b in blocks])

    def sr(sel):
        n = cnt[sel].sum()
        m = mu[sel].sum(0) / n
        v = np.maximum(sq[sel].sum(0) / n - m**2, 1e-18) * n / (n - 1)
        return m / np.sqrt(v)

    logits, isb, oosb = [], [], []
    for c in combinations(range(S), S // 2):
        ins = np.zeros(S, bool)
        ins[list(c)] = True
        a, b = sr(ins), sr(~ins)
        k = int(np.argmax(a))
        w = (stats.rankdata(b)[k]) / (N + 1)  # relative OOS rank of the IS winner, in (0,1)
        logits.append(np.log(w / (1 - w)))
        isb.append(a[k])
        oosb.append(b[k])
    logits = np.array(logits)
    slope = np.polyfit(np.array(isb) * np.sqrt(periods), np.array(oosb) * np.sqrt(periods), 1)[0]
    return float((logits <= 0).mean()), logits, float(slope)


# ---------------------------------------------------------------- bootstrap vs a benchmark
def _stationary_idx(T, L, rng):
    """Politis-Romano stationary bootstrap: blocks of random length (mean L), wrapping around."""
    idx = np.empty(T, int)
    idx[0] = rng.integers(T)
    new = rng.random(T) < 1 / L
    jumps = rng.integers(T, size=T)
    for t in range(1, T):
        idx[t] = jumps[t] if new[t] else (idx[t - 1] + 1) % T
    return idx


def bootstrap_diff(a, b, stat="sharpe", n=5000, L=None, periods=12, seed=7):
    """Is strategy a really better than benchmark b?  Resamples the PAIRED series in blocks (keeps
    volatility clustering and the a-b correlation). stat: 'sharpe' (Sharpe a - Sharpe b),
    'mean' (annualised mean of a-b) or a function f(a,b).
    Returns dict(diff, lo, hi, p) where p = one-sided P(diff <= 0) under the bootstrap."""
    df = pd.concat([pd.Series(a), pd.Series(b)], axis=1).dropna().values
    T = len(df)
    L = L or max(2, int(round(T ** (1 / 3))))
    rng = np.random.default_rng(seed)
    if stat == "sharpe":
        f = lambda x, y: sharpe(x, periods) - sharpe(y, periods)
    elif stat == "mean":
        f = lambda x, y: (x - y).mean() * periods
    else:
        f = stat
    d0 = f(df[:, 0], df[:, 1])
    ds = np.empty(n)
    for i in range(n):
        j = _stationary_idx(T, L, rng)
        ds[i] = f(df[j, 0], df[j, 1])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = float((ds <= 0).mean())
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), p=p, L=L)


# ---------------------------------------------------------------- multiple testing
def holm(p):
    """Holm step-down adjusted p-values (controls the chance of ANY false discovery)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m)
    out[o] = adj
    return out


def bh(p):
    """Benjamini-Hochberg adjusted p-values (controls the share of false discoveries)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1].clip(max=1)
    out = np.empty(m)
    out[o] = adj
    return out


# ---------------------------------------------------------------- one-page verdict
def report(name, r, bench=None, M=None, n_trials=None, periods=12, S=16, quiet=False):
    """r: excess returns of the chosen strategy (per period). bench: excess returns of the bar to beat.
    M: T x N excess returns of every variant tried (should include r). n_trials overrides the count."""
    out = {"name": name}
    r = pd.Series(r).dropna()
    out["T"] = len(r)
    out["sharpe"] = sharpe(r, periods)
    out["se"] = sharpe_se(r, periods)
    out["psr0"] = psr(r, 0, periods)
    if M is not None:
        M = pd.DataFrame(M).loc[r.index].dropna(axis=1, how="any")
        out["n_raw"] = M.shape[1]
        out["n_eff"] = effective_trials(M)
        out["pbo"], _, out["degr_slope"] = pbo(M, S, periods)
    n = n_trials or out.get("n_eff") or 1
    out["dsr"], out["hurdle"] = dsr(r, n, periods=periods, M=M)
    if bench is not None:
        b = pd.Series(bench).reindex(r.index)
        out["bench_sharpe"] = sharpe(b.dropna(), periods)
        out["boot"] = bootstrap_diff(r, b, "sharpe", periods=periods)
        out["boot_mean"] = bootstrap_diff(r, b, "mean", periods=periods)
        out["mintrl_vs_bench_years"] = min_track_record(r - b, 0, 0.95, periods) / periods
    if not quiet:
        print(verdict(out, periods))
    return out


def verdict(o, periods=12):
    unit = {12: "months", 52: "weeks", 252: "days"}.get(periods, "periods")
    L = [
        f"== {o['name']}  ({o['T']} {unit})",
        f"Sharpe {o['sharpe']:.2f} +/- {1.96 * o['se']:.2f} (95% range {o['sharpe'] - 1.96 * o['se']:.2f} to {o['sharpe'] + 1.96 * o['se']:.2f}); "
        f"chance it is really above 0: {o['psr0']:.0%}",
    ]
    if "n_eff" in o:
        L.append(
            f"Variants tried: {o['n_raw']}, worth about {o['n_eff']:.1f} independent ideas. "
            f"Best-of-that-many noise would show Sharpe {o['hurdle']:.2f}; chance this beats it (deflated Sharpe): {o['dsr']:.0%}"
        )
        L.append(
            f"Overfitting check (PBO): the in-sample winner lands in the bottom half out of sample {o['pbo']:.0%} of the time "
            f"(0% great, 50% = picking at random). In-sample to out-of-sample slope {o['degr_slope']:.2f} (1 = no decay)."
        )
    else:
        L.append(f"Deflated Sharpe with {o.get('n_trials', 1)} trial(s): {o['dsr']:.0%}")
    if "boot" in o:
        b, m = o["boot"], o["boot_mean"]
        L.append(
            f"Vs benchmark (Sharpe {o['bench_sharpe']:.2f}): Sharpe gap {b['diff']:+.2f} (95% {b['lo']:+.2f} to {b['hi']:+.2f}), "
            f"chance the gap is really <= 0: {b['p']:.0%}"
        )
        yrs = o["mintrl_vs_bench_years"]
        need = "never at this edge" if not np.isfinite(yrs) else f"{yrs:.0f}"
        L.append(
            f"  Return gap {m['diff']:+.1%}/yr (95% {m['lo']:+.1%} to {m['hi']:+.1%}); chance <= 0: {m['p']:.0%}. "
            f"Years of data to be 95% sure it beats the benchmark: {need}"
        )
    return "\n".join(L)
