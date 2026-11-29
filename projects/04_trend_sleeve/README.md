# 04 Trend-following sleeve

**Question:** does putting part of the money in an ETF trend-following sleeve beside the vol-managed core help?

**Answer:** it makes falls shallower and raises the Sharpe a little, but every one of the 36 versions ends with less money than the core alone, and none beats QQQ DCA.

## Method
- **Trend rules:** long-only and monthly on two ETF sets:
  - U5: SPY, EFA, IEF, GLD, DBC
  - U8: U5 plus EEM, VNQ, TLT
- **Versions:** 3 signals (12-month return > 0, a blend of 1/3/6/12-month returns, price above its 10-month average) × 2 weightings (equal, inverse volatility) × 3 sleeve sizes (10, 20, 30%) = 36 versions. When a signal is off, that slice sits in T-bills.
- **Account setup:** DCA of 265 USD a month from June 2007, 0.16% per trade, each trade the day after its signal.
- **Reality check:** a real managed-futures ETF (DBMF), from July 2019.

## Results
| | End value vs core alone | Sharpe vs core | Shallower deepest fall | Beat QQQ DCA |
|---|---|---|---|---|
| 10% sleeve (12 versions) | median −15% | 12/12 higher | 12/12 | 0/12 |
| 20% sleeve | median −28% | 12/12 higher | 12/12 | 0/12 |
| 30% sleeve | median −38% | 12/12 higher | 12/12 | 0/12 |

- **Core alone vs QQQ DCA since 2007:** +9.2% end value, deepest fall −40% vs −53%. Falls by crash: 2008 −40% vs −53%, 2020 −25% vs −29%, 2022 −27% vs −35%, 2025 −21% vs −23%.
- **DBMF check (2019-26):** the core alone is +5.3% vs QQQ. 80% core + 20% DBMF is −0.8% vs QQQ, though its 2022 fall was only −18%.
- **Conclusion:** under a "beat DCA into QQQ" goal, the core already provides the crash protection, and trend only adds drag.

## Run
```bash
python trend.py && python analyse.py      # ~4 min
```
