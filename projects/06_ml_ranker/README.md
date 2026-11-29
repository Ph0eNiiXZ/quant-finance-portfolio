# 06 PySpark ML stock ranker

**Question:** can a machine-learning model rank US stocks well enough that its top picks beat the index?

**Answer:** there is a small real signal (rank IC 0.02-0.03), but after costs no portfolio beats simply owning every stock in the universe on a risk-adjusted basis, and all of them trail QQQ by a wide margin. ML does no better than a fixed textbook factor composite.

## Pipeline
1. **Data:** `dl_sec.py`, `dl_px.py` and `dl_fix.py`.
   - Fundamentals: SEC XBRL "frames" (one call = one tag × one year for every filer), 2007-2025.
   - Company list: CIK → ticker / exchange / SIC from SEC submissions.
   - Prices: Yahoo daily prices and split histories for about 4,000 NYSE/Nasdaq common stocks.
   - Raw downloads are cached in `.cache/qdata/`, and tables go to `data/`.
2. **Features:** `features.py`, PySpark.
   - Point-in-time as-of join: a fiscal year can only be used 120 days after it ends.
   - 21 features: momentum (12-1, 6-1), 1-month reversal, long-term reversal, 63-day volatility, max daily return, size, dollar volume, E/P, B/M, S/P, FCF/P, gross profit/assets, ROA, accruals, leverage, revenue growth, asset growth, earnings change, share issuance, cash/assets.
   - Each feature becomes a monthly cross-sectional percentile rank.
   - Universe each month: non-financial stocks, price ≥ $5, market cap ≥ $300M, ≥ $1M a day traded. That is 1,000-2,000 stocks a month, 2009-2026.
3. **Models:** `train.py`, refit every January from 2012 to 2026 on all earlier months, with training stopping in November of the year before.
   - A factor composite with textbook signs and no fitting.
   - Spark MLlib ridge.
   - Spark MLlib gradient-boosted trees.
   - LightGBM with early stopping on the last 24 training months.
   - The target is next month's return rank.
4. **Evaluation:** `evaluate.py` and `evaluate_large.py`.
   - Monthly rank IC.
   - Top-20 and top-50 equal-weight portfolios, monthly, with 0.16% per trade.
   - Top-minus-bottom decile spreads with a Holm correction.
   - A largest-500 universe with quarterly rebalancing.
   - The honesty kit.

## Results (2012-2026, test months only)
| Model | Rank IC (t) | Top 50, % a year | Top 20, % a year |
|---|---|---|---|
| Factor composite | 0.029 (2.7) | 10.5 | 9.9 |
| Ridge (Spark) | 0.010 (1.1) | 7.3 | 4.3 |
| GBT (Spark) | 0.014 (2.5) | 11.1 | 12.2 |
| LightGBM | 0.019 (2.6) | 10.2 | 14.3 |
| Every stock in the universe, equal weight | | 12.5 | |
| QQQ | | 18.4 | |

- The best-looking portfolio (LightGBM top 20) earned more than the universe but took more risk. Its Sharpe is lower (0.61 vs 0.66), and the bootstrap gives a 63% chance it isn't better. Against QQQ the Sharpe gap is −0.35, with a 98% chance it is really worse.
- No decile spread is significant after the Holm correction. Annual turnover is 6-8x.
- Among the 500 largest stocks the IC is close to zero (0.00-0.02).

## Caveats
- **Survivorship:** the universe is today's listed stocks, so delisted companies are missing. That flatters every portfolio about equally. It can't create an edge between models, but it inflates absolute returns.
- **Restatements:** SEC frames hold the latest reported values, which can include restatements, so the fundamentals are "point-in-time-ish". The 120-day lag is conservative rather than exact.
- **Audit fix (29 Nov 2026):** market cap used the current month's split factor with a fiscal-year share count. That was wrong for about 2.5% of stock-months after a split, which mis-sized size, value ratios and the $300M filter. It is fixed in `features.py`. ICs and conclusions barely moved: the old composite IC was 0.029 and LightGBM 0.018.

## Run
```bash
python dl_sec.py && python dl_px.py && python dl_fix.py     # downloads: a few hours the first time (SEC rate limits)
python features.py && python train.py                       # PySpark, ~7 min on 4 cores, 10 GB driver memory
python evaluate.py && python evaluate_large.py
```
Edit the User-Agent in `dl_sec.py` to include your contact details before downloading, as the SEC asks.
