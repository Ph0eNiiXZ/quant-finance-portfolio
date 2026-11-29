# 03 Factor X-ray

**Question:** where does the vol-managed strategy's edge come from? Is it a hidden factor tilt (value, momentum, quality, low volatility)?

**Answer:** no hidden factor. It is QQQ with exposure that changes over time. The alpha against QQQ is +4.5% a year over 2000-26 (t 2.3) and zero over 2014-26 once factors are included.

## Method
- **Factors:** ETF long-short proxies (the Ken French data library could not be reached from the build environment):
  - market: IVV minus T-bills
  - size: IJR − IVV
  - value: IVE − IVW
  - Nasdaq tilt: QQQ − IVV
  - momentum: MTUM − IVV
  - quality: QUAL − IVV
  - low volatility: USMV − IVV
- **Tests:** OLS with Newey-West (HAC) standard errors on monthly excess returns, a Treynor-Mazuy market-timing test, and a rolling 36-month beta to QQQ.
- **Input:** the strategy's returns come from project 02 (`hist21`, the base rule), so run 02 first.

## Results
| Model | Period | Alpha per year (t) |
|---|---|---|
| vs QQQ | 2000-26 | +4.5% (2.3) |
| Market + size + value + Nasdaq | 2000-26 | +3.6% (1.9) |
| vs QQQ | 2014-26 | +0.2% (0.1) |
| All seven factors | 2014-26 | −0.1% (0.0) |

- Treynor-Mazuy timing coefficient +0.56 (t 1.2): there is a hint of timing, but it isn't significant.
- The rolling beta to QQQ ranges from 0.39 to 1.52 (median 1.02). The edge is when that beta is low, which is during crashes.

## Run
```bash
python xray_core.py      # needs ../02_vol_forecasts/strat_runs.pkl
```
