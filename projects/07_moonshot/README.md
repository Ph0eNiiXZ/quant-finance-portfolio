# 07 Spotting future 10x stocks

**Question:** can anything known at a month-end flag a stock that will rise 10x within 3 years (the next NVDA)?

**Answer:** the odds can be raised from about 1 in 200 to about 1 in 35, but only by picking the most volatile stocks, and a basket of them still ends below QQQ. NVDA-type winners look ordinary beforehand.

## Setup
- **Universe:** the project-06 stocks, monthly entries from 2014 to 2023. That is 154,000 stock-months on about 2,100 stocks, each with a 3-year future that is already known.
- **Target:** the highest close in the next 3 years is at least 10x the month-end close. An easier 5x target is also tested. A 10x happens in 0.5% of stock-months, across 109 different stocks.
- **Flags:**
  - volatility only
  - small size only
  - logistic regression and LightGBM on 29 features: the 21 from project 06, plus distance to the 52-week high and low, volume surge, 5-day return, 21-day volatility, the count of +10% days, return skew and listing age
- **Walk-forward:** refit every January using only months whose 3-year outcome was already known (a 37-month gap).
- **The lottery test:** the same small amount goes into each month's top 10 flagged stocks and is held for 3 years. It is compared with the same money in QQQ over the same dates.

## Results (2014-2023 entry months)
| Flag (top 10 a month) | Hit 10x | Hit 5x | Average multiple after 3y | Median multiple | Lost half | Beat QQQ | AUC (10x) |
|---|---|---|---|---|---|---|---|
| All stocks (no flag) | 0.5% | 2.6% | 1.41x | 1.22x | 12% | 26% | |
| **Volatility only** | **2.9%** | **10.3%** | 1.50x | **0.73x** | **40%** | 22% | **0.78** |
| Small size only | 1.2% | 6.2% | 1.36x | 0.99x | 23% | 26% | 0.63 |
| Logistic, 29 features | 2.4% | 9.6% | 1.29x | 0.66x | 41% | 20% | 0.74 |
| LightGBM, 29 features | 1.8% | 7.3% | 1.41x | 0.80x | 38% | 22% | 0.69 |
| QQQ over the same windows | | | **1.71x** | | | | |

- **The best flag is simply the most volatile stocks.** The ML models add nothing on top of it, and LightGBM's skill swings from year to year (worst-year AUC 0.14).
- **The lottery doesn't pay.** Even with the 10x winners included, $1 per high-volatility pick became $1.50 against $1.71 in QQQ. The median pick lost money, and 26% halved within 6 months.
- **Hits come in waves:** 2018-20 and 2022-23. Most years before 2018, and 2021, caught almost nothing.
- **Famous names:** NVDA was a 10x from 23 entry months but scored around the 35th percentile beforehand. TSLA, APP, CVNA and CRDO scored high, but they shared the top of the list with many stocks that collapsed.

## Caveats
- **Survivorship:** lottery stocks that went to zero and delisted are missing. That flatters the lottery a lot, which makes the failure stronger.
- A 10x is measured at the highest close, and nobody sells exactly at the top. The 3-year multiple columns are the realistic number.
- **Audit (29 Nov 2026):** rerun on the corrected project-06 panel (the market cap fix). The conclusions are unchanged.

## Run
```bash
python build.py && python train.py && python evaluate.py     # needs project 06's data; ~1 min
```
Writes `data_moon.parquet`, `preds.parquet`, `scores.csv` and `tenbaggers.csv`.
