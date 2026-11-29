# 02 Volatility forecasting

**Question:** the strategy in project 01 sizes exposure from a crude 21-day volatility. Do better volatility forecasts make it better?

**Answer:** the forecasts get much better (about a third less error), but the strategy doesn't. Every model-based forecast gives a lower end value than the plain 21-day window.

## Method
- **Forecasts:** month-end forecasts of next-month (21-day) Nasdaq-100 variance since 1990, all strictly out of sample:
  - rolling 10, 21, 63 and 126-day windows
  - EWMA with λ = 0.94 and 0.97
  - Garman-Klass range variance
  - HAR on log range variance (expanding OLS, refit monthly, using only targets already known)
  - GARCH(1,1) and GJR-GARCH with Student-t errors (refit monthly on an expanding window)
  - VXN implied volatility, raw and calibrated by an expanding regression
  - a combination of HAR, GJR and calibrated implied
- **Scoring:** QLIKE loss, with a block-bootstrap p-value against the 21-day window (`score.py`).
- **Strategy test:** each forecast is used as the signal inside the strategy, both as it is and rescaled to the same average exposure (`strat.py`, `analyse.py`). The rescaled "matched" versions use one number fitted with hindsight, so they are a diagnostic only.

## Results
| Forecast | Error cut vs 21-day (QLIKE, 1993-2026) | Strategy end value vs 21-day rule |
|---|---|---|
| Combination | 35% | −28% |
| HAR | 33% | −33% |
| GARCH | 32% | −16% |
| GJR-GARCH | 32% | −21% |
| EWMA 0.94 | 19% | −7% |
| VXN implied (calibrated) | 17% | −31% |
| 63-day window | 3% | −14% |
| Range 21d | 1% | +3% |

All the model forecasts are significantly better at forecasting (p < 0.01). In the strategy, the combination's Sharpe gap against the 21-day rule is −0.02 (64% chance it is ≤ 0), and its return gap is −2.0% a year. Why: the model forecasts run higher on average and react later after a spike. The strategy makes its money by cutting exposure fast, and the raw window already does that.

## Run
```bash
python data_ohlc.py && python forecasts.py && python score.py    # forecasts (~2 min, GARCH refits)
python strat.py && python analyse.py                             # 26 strategy runs (~2 min)
```
