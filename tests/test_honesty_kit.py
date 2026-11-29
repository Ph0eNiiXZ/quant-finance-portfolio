"""Checks the honesty kit against cases with a known answer (run: pytest -q)."""

import numpy as np
import pandas as pd
import pytest

import honesty_kit as hk

rng = np.random.default_rng(1)
T = 240


def test_sharpe_se_matches_monte_carlo():
    mu, sd = 0.5 / 12**0.5 * 0.04, 0.04
    sims = [hk.sharpe(rng.normal(mu, sd, T)) for _ in range(3000)]
    assert hk.sharpe_se(rng.normal(mu, sd, T)) == pytest.approx(np.std(sims), rel=0.08)


def test_expected_max_sharpe_matches_simulation():
    N = 100
    mx = [max(hk.sharpe(c) for c in rng.normal(0, 0.04, (N, T))) for _ in range(200)]
    assert hk.expected_max_sharpe(N, np.sqrt(12 / T)) == pytest.approx(np.mean(mx), rel=0.05)


def test_pbo_noise_near_half_and_real_edge_low():
    M = pd.DataFrame(rng.normal(0, 0.04, (T, 50)))
    assert 0.25 < hk.pbo(M, S=12)[0] < 0.75
    M[0] = rng.normal(1.0 / 12**0.5 * 0.04, 0.04, T)
    assert hk.pbo(M, S=12)[0] < 0.2


def test_effective_trials():
    base = rng.normal(0, 1, (T, 1))
    assert hk.effective_trials(pd.DataFrame(base + 0.1 * rng.normal(0, 1, (T, 20)))) < 1.5
    assert hk.effective_trials(pd.DataFrame(rng.normal(0, 1, (T, 50)))) > 30


def test_multiple_testing_against_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = rng.uniform(0, 0.2, 15)
    assert np.allclose(hk.holm(p), multipletests(p, method="holm")[1])
    assert np.allclose(hk.bh(p), multipletests(p, method="fdr_bh")[1])


def test_bootstrap_detects_known_edge():
    b = rng.normal(0.005, 0.04, T)
    a = b + rng.normal(0.004, 0.01, T)
    r = hk.bootstrap_diff(a, b, "mean", n=1000)
    assert r["lo"] > 0 and r["p"] < 0.01
