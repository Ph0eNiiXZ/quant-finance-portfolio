# 05 Asymmetric exposure rule

**Question:** should the strategy cut exposure fast but re-lever slowly after a volatility spike?

**Answer:** no. 10 of 11 versions end with less money. The one that ties (a +0.5x-a-month cap on increases) does so with about 18% fewer trades, so it is an optional tidy-up, not an improvement.

## Versions (all target 20%, cap 2x, trade the day after the signal)
- **Partial:** increases move 25%, 50% or 75% of the way up each month.
- **Step cap:** increases are capped at +0.25x or +0.5x a month.
- **Max of two windows:** use the higher of two volatility windows (10/63, 21/63, 21/126, 5/21 days).
- **Cool-off:** after a cut, hold exposure flat for 1 or 2 months.

## Results
| | QQQ, 2000-2026 | Nasdaq-100 index, 1986-2026 |
|---|---|---|
| Versions beating the current rule on end value | 0 / 11 | 1 / 11 (step cap 0.5x: +0.5%) |
| Versions with a higher Sharpe | 7 / 11 | 7 / 11 |
| Versions with a shallower deepest fall | 10 / 11 | 10 / 11 |
| Current rule vs buy and hold | +16.5% | +27.5% |
| Step cap 0.5x vs current | −0.0%, turnover 6.1x → 5.0x a year | +0.5% |

- The best months come right after volatility falls back, so re-levering slowly misses them.
- **1987:** every version fell 43% against 40% for the index. A one-day crash from a calm market is the known weak spot of volatility management.
- The Nasdaq-100 series is a price index with no dividends. That affects every rule equally.

## Run
```bash
python asym.py && python analyse.py      # ~3 min
```
