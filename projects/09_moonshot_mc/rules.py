"""Project 09: the pre-registered picking rules, run as a monthly DCA plan on one simulated history.

Timing: signals in sig[...][t] are known at the start of month t (they use data up to month t-1). The rule
picks at the start of month t, the deposit is added, trades pay C on the traded amount, and the portfolio
then earns R[t]. A stock that goes bankrupt or is taken over in month t pays out its last return and the cash
is reinvested at the next decision. Investing starts at month START (signals need 12 months of history).

Every runner returns (end value, time-weighted NAV path, purchases, held) where purchases is a list of
(month, stock) entries and held[t, i] says stock i was owned during month t. These feed the 10x metric.
"""

import warnings

import numpy as np
from sim import xrank

C = 0.0015 * 1.07  # cost per unit traded (same as the real-data engine)
MONTHLY = 265.0
START = 12


# ---------- helpers
def ranks(h):
    """Cross-sectional percentile ranks of the observable signals (cached on the history)."""
    if "rk" not in h:
        s = h["sig"]
        rk = {k: xrank(s[k]) for k in ["vol", "mom", "growth", "quality"]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # all-NaN columns (stocks with no signals yet) are expected
            rk["composite"] = np.nanmean(np.stack([rk["growth"], rk["quality"], rk["mom"]]), axis=0)
        h["rk"] = rk
    return h["rk"]


def top(score_row, alive_row, k):
    """Indices of the k highest scores among listed stocks (NaN scores are never picked)."""
    s = np.where(alive_row & ~np.isnan(score_row), score_row, -np.inf)
    k = min(k, int(np.isfinite(s).sum()))
    if k == 0:
        return np.array([], int)
    return np.argpartition(-s, k - 1)[:k]


def cw_weights(h, t):
    w = np.where(h["alive"][t], np.nan_to_num(h["mcap"][t]), 0.0)
    return w / w.sum()


def index_returns(h):
    """Monthly return of the cap-weighted index of all listed stocks (bankruptcies included)."""
    if "idx_r" not in h:
        R = np.nan_to_num(h["R"])
        h["idx_r"] = np.array([cw_weights(h, t) @ R[t] for t in range(R.shape[0])])
    return h["idx_r"]


def _next_alive(h, t):
    A = h["alive"]
    return A[t + 1] if t + 1 < A.shape[0] else np.zeros(A.shape[1], bool)


# ---------- runners
def run_rebalanced(h, target):
    """Rebalance every month to ``target(t) -> weights`` (sum 1)."""
    R, T, M = h["R"], h["R"].shape[0], h["R"].shape[1]
    hold = np.zeros(M)
    cash = 0.0
    tw, path, buys = 1.0, [], []
    held = np.zeros((T, M), bool)
    for t in range(START, T):
        V_old = hold.sum() + cash
        V = V_old + MONTHLY * (1 - C)  # the deposit pays the broker fee once
        w = target(t)
        new = V * w
        scaled = hold * (V / V_old) if V_old > 0 else hold
        cost = C * np.abs(new - scaled).sum()
        new *= 1 - cost / V
        held[t] = w > 0
        prev = held[t - 1] if t > START else np.zeros(M, bool)
        buys += [(t, i) for i in np.flatnonzero(held[t] & ~prev)]
        grown = new * (1 + np.nan_to_num(R[t]))
        if t > START:
            tw *= (1 - cost / V) * grown.sum() / new.sum()
        leaving = ~_next_alive(h, t)
        cash = grown[leaving].sum()
        grown[leaving] = 0.0
        hold = grown
        path.append(tw)
    return hold.sum() + cash, np.array(path), buys, held


def equal_top(h, score, k):
    """Target: equal weight in the top k by ``score``."""
    A, M = h["alive"], h["alive"].shape[1]

    def f(t):
        w = np.zeros(M)
        idx = top(score[t], A[t], k)
        w[idx] = 1.0 / len(idx)
        return w

    return f


def run_lottery(h, score, k=10, hold_months=36):
    """R6: each month's deposit buys the top k (equal weight), held hold_months, then moved into the index."""
    R, T, M = h["R"], h["R"].shape[0], h["R"].shape[1]
    A, ir = h["alive"], index_returns(h)
    lots = []  # [t0, stock indices, dollars]
    index_val, cash, tw, path, buys = 0.0, 0.0, 1.0, [], []
    held = np.zeros((T, M), bool)
    for t in range(START, T):
        keep = []
        for lot in lots:
            if t - lot[0] >= hold_months:
                index_val += lot[2].sum() * (1 - 2 * C)  # sell the lot, buy the index
            else:
                keep.append(lot)
        lots = keep
        index_val += cash * (1 - C)
        cash = 0.0
        idx = top(score[t], A[t], k)
        lots.append([t, idx, np.full(len(idx), MONTHLY * (1 - C) ** 2 / len(idx))])
        buys += [(t, i) for i in idx]
        for lot in lots:
            held[t, lot[1][lot[2] > 0]] = True
        V0 = index_val + sum(lot[2].sum() for lot in lots)
        index_val *= 1 + ir[t]
        nxt = _next_alive(h, t)
        for lot in lots:
            lot[2] = lot[2] * (1 + np.nan_to_num(R[t, lot[1]]))
            gone = ~nxt[lot[1]]
            cash += lot[2][gone].sum()
            lot[2][gone] = 0.0
        V1 = index_val + cash + sum(lot[2].sum() for lot in lots)
        if t > START:
            tw *= V1 / V0
        path.append(tw)
    return index_val + cash + sum(lot[2].sum() for lot in lots), np.array(path), buys, held


def run_let_winners_run(h, score, k=10, stop=0.5):
    """R7: each deposit buys the top k (equal); winners are never trimmed; a position worth <= stop x its
    cost is sold into the index. Proceeds from takeovers and bankruptcies also go to the index."""
    R, T, M = h["R"], h["R"].shape[0], h["R"].shape[1]
    A, ir = h["alive"], index_returns(h)
    val, basis = np.zeros(M), np.zeros(M)
    index_val, tw, path, buys = 0.0, 1.0, [], []
    held = np.zeros((T, M), bool)
    for t in range(START, T):
        idx = top(score[t], A[t], k)
        buys += [(t, i) for i in idx]
        val[idx] += MONTHLY * (1 - C) ** 2 / len(idx)
        basis[idx] += MONTHLY / len(idx)
        held[t] = val > 0
        V0 = index_val + val.sum()
        index_val *= 1 + ir[t]
        val *= 1 + np.nan_to_num(R[t])
        gone = (val > 0) & ~_next_alive(h, t)
        index_val += val[gone].sum() * (1 - C)
        val[gone] = basis[gone] = 0.0
        cut = (val > 0) & (val <= stop * basis)
        index_val += val[cut].sum() * (1 - 2 * C)
        val[cut] = basis[cut] = 0.0
        V1 = index_val + val.sum()
        if t > START:
            tw *= V1 / V0
        path.append(tw)
    return index_val + val.sum(), np.array(path), buys, held


def ten_x_rides(h, buys, held):
    """Purchases whose stock reached >= 10x the purchase price within 36 months while still owned."""
    P, P0, T = h["P"], h["P0"], h["P"].shape[0]
    n = 0
    for t0, i in buys:
        p0 = P0[t0, i]
        for t in range(t0, min(t0 + 36, T)):
            if not held[t, i]:
                break
            if P[t, i] >= 10 * p0:
                n += 1
                break
    return n


def ten_x_picks(h, buys):
    """Purchases of a stock that went on to reach 10x within 36 months (whether or not it was still held)."""
    P, P0, T = h["P"], h["P0"], h["P"].shape[0]
    n = 0
    for t0, i in buys:
        w = P[t0 : min(t0 + 36, T), i]
        if np.nanmax(w) >= 10 * P0[t0, i]:
            n += 1
    return n


# ---------- the rule set (PREREG.md)
def oracle_target(h, k=10):
    """C2: equal weight in up to k stocks that are moonshots right now. Keeps the ones it holds while they
    stay moonshots and fills spaces by the growth signal. Any unfilled share sits in the index."""
    A, moon = h["alive"], h["moon"]
    g = h["sig"]["growth"]
    state = {"held": np.array([], int)}

    def f(t):
        cur = state["held"]
        cur = cur[moon[t, cur] & A[t, cur]] if len(cur) else cur
        if len(cur) < k:
            cand = np.flatnonzero(moon[t] & A[t])
            cand = np.setdiff1d(cand, cur)
            extra = cand[np.argsort(-g[t, cand])][: k - len(cur)]
            cur = np.concatenate([cur, extra]).astype(int)
        state["held"] = cur
        w = cw_weights(h, t) * (1 - len(cur) / k)
        if len(cur):
            w[cur] += 1.0 / k
        return w

    return f


def run_all(h, picker=None):
    """Run every rule on history h. ``picker(h) -> score matrix`` is the trained C1 model (optional)."""
    rk = ranks(h)
    A = h["alive"]
    out = {}

    def reb(name, target):
        out[name] = run_rebalanced(h, target)

    reb("B1 index (cap-weighted)", lambda t: cw_weights(h, t))
    reb("B2 equal-weight all", lambda t: A[t] / A[t].sum())
    reb("R1 top 10 volatility", equal_top(h, rk["vol"], 10))
    reb("R2 top 50 volatility", equal_top(h, rk["vol"], 50))
    reb("R3 top 50 momentum", equal_top(h, rk["mom"], 50))
    reb("R4 top 50 growth", equal_top(h, rk["growth"], 50))
    reb("R5 top 50 composite", equal_top(h, rk["composite"], 50))
    out["R6 lottery 10 vol, 36m"] = run_lottery(h, rk["vol"])
    out["R7 let winners run"] = run_let_winners_run(h, rk["composite"])
    sat = equal_top(h, rk["composite"], 10)
    reb("R8 80% index + 20% top 10", lambda t: 0.8 * cw_weights(h, t) + 0.2 * sat(t))
    if picker is not None:
        s = picker(h)
        reb("C1 best picker top 10", equal_top(h, s, 10))
        reb("C1 best picker top 50", equal_top(h, s, 50))
    reb("C2 oracle (knows moonshots now)", oracle_target(h))
    return out


def metrics(h, res):
    """Per-history numbers for one rule result."""
    end, tw, buys, held = res
    years = len(tw) / 12
    return dict(
        end=end,
        cagr=tw[-1] ** (1 / years) - 1,
        dd=(tw / np.maximum.accumulate(tw) - 1).min(),
        rides10=ten_x_rides(h, buys, held),
        picks10=ten_x_picks(h, buys),
        n_buys=len(buys),
    )
