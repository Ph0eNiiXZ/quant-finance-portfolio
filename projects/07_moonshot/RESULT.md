# Project 7: can we spot the next 10x stock? (28 Nov 2026)

**In one line: we can raise the odds of holding a future 10x from about 1 in 200 to about 1 in 35, but only by picking the wildest stocks, and a basket of them still ends up below QQQ. NVDA-type winners look ordinary beforehand.**

## Setup
- Universe: the 2,400 US stocks from project 6, monthly from 2014 to 2023. That is 156,000 stock-months, each with a 3-year future that is already known.
- Target: the stock's highest close in the next 3 years is at least 10x the month-end price. There is also an easier version with 5x.
- How often it happens: 0.5% of stock-months, across 110 different stocks. Over 5 years the rate is 1.1%.
- Flags tried:
  - Volatility only
  - Small size only
  - Logistic regression and LightGBM on 29 features: the 21 from project 6, plus distance from the 52-week high and low, volume surge, 5-day return, 21-day volatility, the count of +10% days, skew and listing age.
- Each flag is refit every January using only months whose 3-year outcome was already known at the time, which leaves a 37-month gap.
- The lottery test: put the same small amount into each month's top 10 flagged stocks, hold for 3 years, and compare with the same money in QQQ.

## Results (2014-2023 entry months)
| Flag (top 10 per month) | Hit 10x | Hit 5x | Average multiple after 3y | Typical (median) | Lost half | Beat QQQ | AUC |
|---|---|---|---|---|---|---|---|
| All stocks (no flag) | 0.5% | 2.6% | 1.41x | 1.22x | 12% | 26% | |
| **Volatility only** | **2.9%** | **10.3%** | 1.48x | **0.71x** | **41%** | 21% | **0.78** |
| Small size only | 1.3% | 6.2% | 1.36x | 0.99x | 23% | 26% | 0.63 |
| Logistic, 29 features | 2.3% | 9.6% | 1.27x | 0.65x | 41% | 20% | 0.74 |
| LightGBM, 29 features | 1.3% | 6.3% | 1.35x | 0.99x | 30% | 26% | 0.66 |
| QQQ over the same windows | | | **1.71x** | | | | |

- The best flag is just "the most volatile stocks right now". The ML models add nothing on top of it, and LightGBM's skill swings wildly from year to year: its worst year has an AUC of 0.14.
- The lottery doesn't pay. Even with the 10x winners included, the average high-volatility pick turns $100 into about $148 in 3 years, against $171 in QQQ. The typical pick loses money, and 28% of them halve within 6 months.
- Hits come in waves: 2018-20 and 2022-23 (AI, crypto, small-cap rebounds). In 2014-17 and 2021 the top 10 caught almost nothing.
- NVDA was a 10x from 23 entry months, yet the model scored it at the 20th percentile (median). It looked like a calm large company, and there was nothing to flag. TSLA, ENPH, CVNA, APP and CRDO did score high, but they shared the top of the list with many stocks that collapsed.
- SanDisk (spun off in Feb 2025) is too new to be in the test.

## Honest caveats
- The universe is stocks listed today, so lottery stocks that went to zero and delisted are missing. This flatters the lottery a lot, which makes the failure stronger.
- A 10x is measured at the highest close. Nobody sells exactly at the top. The 3-year end value (the "multiple" columns) is the realistic number.

## What it means
- There is no reliable way to spot the next NVDA. What looks like a tenbagger beforehand is mostly a volatile stock, and those lose more often than they win.
- A basket of the most volatile stocks is a lottery ticket: roughly a 3% chance of a 10x per pick, a 41% chance of losing half, and a lower expected value than QQQ.

Files: `build.py` (labels + features), `train.py` (walk-forward), `evaluate.py`, `scores.csv`, `tenbaggers.csv`.
