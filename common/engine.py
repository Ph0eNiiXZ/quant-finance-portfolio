"""Monthly dollar-cost-averaging (DCA) test bench.

A *rule* is a function ``rule(history) -> {ticker: weight}``. ``history`` is a DataFrame of adjusted
closes up to and including the decision day. Weights sum to at most 1; the rest sits in T-bills.

How a simulation runs (``simulate``):
  * A fixed amount is added on the first trading day of every month (after broker costs).
  * The rule is asked for new weights at each month-end close.
  * The trade happens ``delay`` trading days later, at that day's close (default 1 = the next
    trading day). A delay of 0 would trade at the very close the signal was read from, which is not
    achievable in practice and flatters fast-moving signals.
  * Between rebalances the weights drift with prices.
  * Every trade pays ``C`` (0.15% broker fee + 7% VAT, about 0.16%) on the traded fraction.

Two return series are tracked: ``eq`` (the DCA account, including deposits) and ``tw`` (time-weighted
growth of 1 unit, i.e. the strategy's own return, unaffected by deposits).
"""

import numpy as np
import pandas as pd

from data import px

C = 0.0015 * 1.07  # cost per unit of turnover
STATE = {}  # account state visible to rules (used by when_big)


def panel(tickers):
    """Adjusted closes for ``tickers``, from QQQ's first day (1999-03-10)."""
    P = pd.DataFrame({t: px(t) for t in tickers})
    return P[P.index >= "1999-03-10"]


def tbill_daily(index):
    """Daily T-bill return from the 13-week yield (^IRX), aligned to ``index``."""
    return (px("^IRX") / 100).reindex(index).ffill().fillna(0.02) / 252


def synth_leveraged(prices, L, fee=0.0095, spread=0.005, rf=None):
    """Price path of a daily-reset L-times fund: L x daily return, minus borrowing at
    T-bill + ``spread`` on the extra (L-1) and a yearly ``fee`` (0.95%, like QLD/TQQQ).
    ``rf`` is the yearly T-bill yield as a decimal (default: ^IRX)."""
    r = prices.pct_change().fillna(0)
    rf = (px("^IRX") / 100 if rf is None else rf).reindex(prices.index).ffill().fillna(0.02)
    return (1 + L * r - ((L - 1) * (rf + spread) + fee) / 252).cumprod()


def simulate(P, rule, start, end=None, monthly=265.0, delay=1, rf=None):
    """Run ``rule`` as a monthly DCA plan on price panel ``P`` from ``start``. See module docstring."""
    P = P.loc[:end] if end else P
    idx = P.loc[start:].index
    R = P.pct_change()
    rf = tbill_daily(P.index) if rf is None else rf.reindex(P.index).fillna(0)  # daily cash return
    by_month = pd.Series(idx).groupby(idx.to_period("M"))
    month_ends = set(by_month.last().values)
    month_starts = set(by_month.first().values)

    w = pd.Series(dtype=float)  # current weights
    queue = []  # [days_left, weights] for decided but not yet executed trades
    eq = inv = turn = 0.0
    tw = 1.0
    rows, tw_path = [], []
    for d in idx:
        # 1. execute a pending trade at today's close? (it then earns returns from tomorrow)
        #    With delay=0 the trade is executed before today's return is applied (same-close fill).
        if queue and queue[0][0] == 0 and delay == 0:
            w, t = _trade(w, queue.pop(0)[1])
            eq *= 1 - t * C
            tw *= 1 - t * C
            turn += t
        # 2. today's return on the current weights, then let the weights drift
        if len(w):
            day = R.loc[d, w.index].fillna(0)
            r = float((w * day).sum()) + (1 - w.sum()) * rf[d]
            eq *= 1 + r
            tw *= 1 + r
            grown = w * (1 + day)
            w = grown / (grown.sum() + (1 - w.sum()) * (1 + rf[d]))
        # 3. trades with delay >= 1 fill at today's close, after today's return
        if delay > 0:
            for q in queue:
                q[0] -= 1
            if queue and queue[0][0] == 0:
                w, t = _trade(w, queue.pop(0)[1])
                eq *= 1 - t * C
                tw *= 1 - t * C
                turn += t
        # 4. monthly deposit
        if d in month_starts:
            eq += monthly * (1 - C)
            inv += monthly
        # 5. month-end decision
        if np.datetime64(d) in month_ends:
            STATE["eq"], STATE["inv"], STATE["monthly"] = eq, inv, monthly
            target = rule(P.loc[:d])
            queue.append([delay, pd.Series({k: v for k, v in target.items() if v > 1e-6}, dtype=float)])
        rows.append((eq, inv))
        tw_path.append(tw)

    a = pd.DataFrame(rows, index=idx, columns=["eq", "inv"])
    tw = pd.Series(tw_path, index=idx)
    gain_vs_paid = (a["eq"] / a["inv"] - 1)[a["inv"] > monthly * 12]
    yrs = len(idx) / 252
    return dict(
        end=a["eq"].iloc[-1],
        cagr=tw.iloc[-1] ** (1 / yrs) - 1,
        dd=(tw / tw.cummax() - 1).min(),
        worst_paid=gain_vs_paid.min(),
        under=(gain_vs_paid < 0).mean(),
        turn=turn / yrs,
        path=a,
        tw=tw,
    )


def _trade(w, target):
    """Replace weights ``w`` by ``target``; return the new weights and the turnover."""
    keys = set(w.index) | set(target.index)
    return target, sum(abs(target.get(k, 0) - w.get(k, 0)) for k in keys)


# ---------- helpers used inside rules (all look only at the history passed in)
def ret(h, t, m):
    """Return of ``t`` over the last ``m`` months (21 trading days each)."""
    s = h[t].dropna()
    n = m * 21
    return s.iloc[-1] / s.iloc[-n - 1] - 1 if len(s) > n else np.nan


def blend(h, t, ms=(1, 3, 6, 12)):
    """Average of the 1, 3, 6 and 12-month returns."""
    v = [ret(h, t, m) for m in ms]
    return np.nan if any(pd.isna(x) for x in v) else float(np.mean(v))


def above(h, t, m=10):
    """Is the last close above its ``m``-month average?"""
    s = h[t].dropna()
    n = m * 21
    return (s.iloc[-1] > s.iloc[-n:].mean()) if len(s) >= n else True


def vol(h, t, d=63):
    """Annualised volatility of daily returns over the last ``d`` days."""
    return h[t].dropna().pct_change().iloc[-d:].std() * 252**0.5


# ---------- rules
def hold(t):
    """Always 100% in ``t``."""
    return lambda h: {t: 1.0}


def volman(core="QQQ", lev="QQQ2x", target=0.20, cap=2.0, d=21):
    """Volatility-managed exposure (Moreira & Muir 2017): exposure = target / ``d``-day volatility,
    capped at ``cap``. Exposure above 1x is held through the 2x fund ``lev``."""

    def f(h):
        e = min(cap, target / max(vol(h, core, d), 1e-6))
        return {core: 1.0 - (e - 1), lev: e - 1} if e >= 1 else {core: e}

    return f


def best_def(h, defs, m=6):
    """The defensive asset with the best positive ``m``-month return, or None."""
    c = {t: ret(h, t, m) for t in defs if t in h and not pd.isna(ret(h, t, m))}
    c = {t: v for t, v in c.items() if v > 0}
    return max(c, key=c.get) if c else None


def core_guard(core, defs=("IEF", "GLD"), m=12, out=0.0):
    """``core`` unless its m-month return is negative; then (1-out) of it goes to the best rising
    safe asset, else cash."""

    def f(h):
        r = ret(h, core, m)
        if pd.isna(r) or r > 0:
            return {core: 1.0}
        d = best_def(h, defs)
        w = {core: out}
        if d:
            w[d] = 1 - out
        return w

    return f


def gem(risk=("QQQ", "SPY", "EFA", "EEM"), defs=("IEF", "GLD"), m=12, top=1):
    """Dual momentum: hold the best ``top`` risk assets by m-month return if positive, else a safe asset."""

    def f(h):
        c = {t: ret(h, t, m) for t in risk if t in h}
        c = {t: v for t, v in c.items() if not pd.isna(v)}
        if not c:
            return {}
        w = {}
        for t in sorted(c, key=c.get, reverse=True)[:top]:
            if c[t] > 0:
                w[t] = w.get(t, 0) + 1 / top
            else:
                d = best_def(h, defs)
                if d:
                    w[d] = w.get(d, 0) + 1 / top
        return w

    return f


def voltarget(core, target=0.20, cap=1.0):
    """Volatility target on 63-day volatility, no leverage by default."""

    def f(h):
        v = vol(h, core)
        return {core: min(cap, target / v) if v > 0 else cap}

    return f


def mix(*parts):
    """Blend rules: ``mix((0.8, rule_a), (0.2, rule_b))``."""

    def f(h):
        w = {}
        for a, r in parts:
            for k, v in r(h).items():
                w[k] = w.get(k, 0) + a * v
        return w

    return f
