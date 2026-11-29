"""Checks the DCA test bench on tiny made-up price paths (no downloads; run: pytest -q)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
import engine as E  # noqa: E402

DAYS = pd.bdate_range("2020-01-01", "2020-06-30")
NO_CASH = pd.Series(0.0, index=DAYS)


def flat_panel():
    return pd.DataFrame({"A": 100.0, "B": 100.0}, index=DAYS)


def test_flat_prices_only_costs_are_lost():
    # prices never move: the account ends at deposits minus the 0.16% deposit cost and the first trade's cost
    res = E.simulate(flat_panel(), E.hold("A"), DAYS[0], monthly=100, rf=NO_CASH)
    deposits = 100 * 6
    assert res["end"] < deposits
    assert res["end"] == pytest.approx(deposits * (1 - E.C), rel=0.01)
    assert res["tw"].iloc[-1] == pytest.approx(1 - E.C, rel=1e-9)  # one full trade from cash into A


def test_rule_only_sees_history_up_to_the_decision_day():
    seen = []

    def spy_rule(h):
        seen.append(h.index[-1])
        return {"A": 1.0}

    E.simulate(flat_panel(), spy_rule, DAYS[0], rf=NO_CASH)
    month_ends = pd.Series(DAYS).groupby(DAYS.to_period("M")).last().tolist()
    assert seen == month_ends


def test_trade_fills_after_the_signal_day_not_on_it():
    # A jumps +10% on the first trading day after the January month-end decision
    P = flat_panel()
    jump_day = DAYS[DAYS > pd.Timestamp("2020-01-31")][0]
    P.loc[jump_day:, "A"] = 110.0
    rule = lambda h: {"A": 1.0} if h.index[-1] >= pd.Timestamp("2020-01-31") else {}
    same_close = E.simulate(P, rule, DAYS[0], delay=0, rf=NO_CASH)["tw"].iloc[-1]
    next_close = E.simulate(P, rule, DAYS[0], delay=1, rf=NO_CASH)["tw"].iloc[-1]
    assert same_close == pytest.approx(1.10 * (1 - E.C), rel=1e-9)  # delay=0 catches the jump (not achievable live)
    assert next_close == pytest.approx(1.00 * (1 - E.C), rel=1e-9)  # delay=1 buys at the new price


def test_volman_exposure_and_cap():
    rng = np.random.default_rng(0)
    calm = pd.DataFrame({"QQQ": 100 * np.cumprod(1 + rng.normal(0, 0.003, 300))})  # ~5% vol -> capped at 2x
    wild = pd.DataFrame({"QQQ": 100 * np.cumprod(1 + rng.normal(0, 0.04, 300))})  # ~60% vol -> ~0.33x
    w_calm = E.volman()(calm)
    w_wild = E.volman()(wild)
    assert w_calm == pytest.approx({"QQQ": 0.0, "QQQ2x": 1.0})
    assert set(w_wild) == {"QQQ"} and 0.2 < w_wild["QQQ"] < 0.5


def test_synthetic_leveraged_fund_doubles_daily_moves():
    p = pd.Series([100.0, 101.0, 99.99], index=DAYS[:3])
    rf = pd.Series(0.0, index=DAYS[:3])
    lev = E.synth_leveraged(p, 2, fee=0.0, spread=0.0, rf=rf)
    assert lev.pct_change().iloc[1] == pytest.approx(0.02)
    assert lev.pct_change().iloc[2] == pytest.approx(-0.02)
