"""Checks the project-09 market simulator and DCA rule runners on small histories (no downloads)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "projects", "09_moonshot_mc"))
import rules  # noqa: E402
from sim import simulate  # noqa: E402

SMALL = {"T": 60, "N": 200}


@pytest.fixture(scope="module")
def h():
    return simulate(SMALL, seed=1)


def test_shapes_and_listing(h):
    T, M = h["R"].shape
    assert T == 60
    assert np.isnan(h["R"][~h["alive"]]).all()  # unlisted slots have no return
    assert not np.isnan(h["R"][h["alive"]]).any()
    n = h["alive"].sum(1)
    assert n.min() >= 190 and n.max() <= 200  # IPOs refill the slots of leavers


def test_bankrupt_stocks_are_delisted(h):
    A, R = h["alive"], h["R"]
    bust = (R[:-1] <= -0.8) & A[:-1]
    assert bust.any()
    assert not (bust & A[1:]).any()  # a -80..-100% month is the last one


def test_momentum_uses_only_past_months(h):
    R, mom = np.where(h["alive"], h["R"], np.nan), h["sig"]["mom"]
    t = 30
    i = np.flatnonzero(h["alive"][t - 12 : t + 1].all(0))[0]
    expected = np.prod(1 + R[t - 12 : t - 1, i]) - 1  # months t-12 .. t-2 (skips the latest month)
    assert mom[t, i] == pytest.approx(expected)


def test_index_dca_on_flat_prices_loses_only_costs():
    T, M = 30, 3
    flat = dict(R=np.zeros((T, M)), alive=np.ones((T, M), bool), mcap=np.ones((T, M)))
    end, tw, _, _ = rules.run_rebalanced(flat, lambda t: rules.cw_weights(flat, t))
    months = T - rules.START
    first_trade = rules.MONTHLY * (1 - rules.C) * rules.C  # the first deposit is traded from cash, as in engine.py
    assert end == pytest.approx(months * rules.MONTHLY * (1 - rules.C) - first_trade)
    assert tw[-1] == pytest.approx(1.0)


def test_ten_x_counts_only_while_held():
    T = 40
    P = np.ones((T, 1))
    P[20:] = 12.0  # the stock jumps 12x in month 20
    hh = dict(P=P, P0=np.vstack([np.ones((1, 1)), P[:-1]]))
    held_all = np.ones((T, 1), bool)
    held_early = held_all.copy()
    held_early[15:] = False  # sold before the jump
    assert rules.ten_x_rides(hh, [(5, 0)], held_all) == 1
    assert rules.ten_x_rides(hh, [(5, 0)], held_early) == 0
    assert rules.ten_x_picks(hh, [(5, 0)]) == 1
