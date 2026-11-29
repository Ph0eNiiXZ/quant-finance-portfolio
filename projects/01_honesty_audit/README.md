# 01 Backtest honesty audit

**Question:** a volatility-managed Nasdaq strategy beat buying QQQ every month in a backtest. How much of that is skill, and how much is luck from trying many settings?

**Answer:** it is probably better than QQQ, but it can't be proven. Sharpe 0.57 vs 0.39, about 91% likely better, and about 57 years of data would be needed to be 95% sure. The whole edge came from the 2000 and 2008 crashes. Since 2016 it ties QQQ. The best setting doesn't stay best (PBO 65%), so pick a sensible one and leave it alone.

## Strategy
Exposure = 20% / (21-day volatility of QQQ), capped at 2x. It is set at each month-end close and traded at the **next day's close**. The part above 1x is held in a synthetic 2x fund that pays T-bill + 0.5% on the borrowed half and a 0.95% yearly fee. Deposits are 265 USD a month from April 2000, and every trade costs 0.16%. The test bench is `common/engine.py`.

## Results (April 2000 to November 2026)
| | Vol-managed | QQQ every month |
|---|---|---|
| End value of the DCA account | $1.08M (+16.5%) | $0.92M |
| Sharpe (monthly excess returns) | 0.57 | 0.39 |
| Deepest fall (time-weighted) | −51% | −80% |

- **Honesty kit** (`honesty_kit/`), with all 56 variants counted as trials: the Sharpe gap is +0.18 (95% range −0.08 to +0.38). The bootstrap gives a 9% chance the gap is really ≤ 0, and the return gap is +2.5% a year (95% range −1.5% to +7.0%). The deflated Sharpe passes easily, because the variants are nearly all the same idea (about 1 effective trial).
- **Overfitting:** PBO is 65% across the 48 target/window/cap settings. The in-sample best lands in the bottom half out of sample more often than not.
- **Sub-periods:** the Sharpe was −0.07 vs −0.22 in 2000-07, 0.73 vs 0.64 in 2008-15, and 0.89 vs 0.91 in 2016-26.
- **Later starts** (`sub_start.py`), lead over QQQ DCA: +16.5% from 2000, +13.8% from 2005, +5.7% from 2010, +3.7% from 2016, +5.0% from 2020.

## Trading delay matters (found in the 29 Nov 2026 audit)
The first version of the test bench traded at the same close the signal was read from, which can't be done in practice. Lead over QQQ DCA from 2000, by trading delay:

| Trade at | Lead over QQQ DCA |
|---|---|
| Same close as the signal (not achievable) | +25.7% |
| Next day's close (now the default) | +16.5% |
| 2 days later | +14.9% |
| 3 days later | +17.9% |
| 5 days later | +1.0% |
| 10 days later | +13.5% |

The edge survives every delay tested, but its size depends on a few crash days. In practice, trade as soon as possible after the month-end signal.

## Run
```bash
python audit_core.py     # ~10 min first time (56 simulations), cached in core_runs.pkl
python sub_start.py      # later start dates + the delay table
```
Writes `core_variants.csv` and `core_report.pkl`. The chart is made by `charts/make_charts.py`.
