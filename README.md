# Honest quant research: eight projects on free data

Eight end-to-end quantitative finance projects, built to answer real questions about a long-term investing plan and to show **how to tell a real edge from a lucky backtest**. Every result is put through the same honesty checks, which cover multiple testing, overfitting and block-bootstrap confidence intervals. Most of the clever ideas fail, and the write-ups say so.

**Stack:** Python (numpy, pandas, scipy, statsmodels, arch), PySpark (window functions, as-of joins, MLlib), LightGBM, matplotlib.
**Data:** free only. Yahoo Finance prices, SEC XBRL filings through the `data.sec.gov` frames API, and Cboe VIX/VXN.
**Benchmark used throughout:** monthly dollar-cost averaging into QQQ, after broker costs (0.16% per trade).

| # | Project | Question | Answer |
|---|---|---|---|
| 01 | [Backtest honesty kit](#01-backtest-honesty-kit) | How much of a backtest is luck? | A tested toolkit; the volatility-managed strategy is likely, but not provably, better than QQQ |
| 02 | [Volatility forecasting](#02-volatility-forecasting) | Do better volatility forecasts improve volatility management? | Forecasts improve 35–48%; strategy returns don't |
| 03 | [Factor X-ray](#03-factor-x-ray) | Where does the strategy's edge come from? | Exposure timing, not a hidden factor; alpha ≈ 0 since 2014 |
| 04 | [Trend-following sleeve](#04-trend-following-sleeve) | Does adding ETF trend-following help? | Shallower crashes, lower end value in all 36 versions |
| 05 | [Asymmetric exposure rule](#05-asymmetric-exposure-rule) | Cut fast, re-lever slowly? | Costs end value in 10 of 11 versions |
| 06 | [PySpark ML stock ranker](#06-pyspark-ml-stock-ranker) | Can ML pick stocks that beat the index? | Small real signal (IC 0.02–0.03), gone after costs |
| 07 | [Spotting future 10x stocks](#07-spotting-future-10x-stocks) | Can we flag the next tenbagger in advance? | Volatility raises the hit rate 6x, but the basket still trails QQQ |
| 08 | [IPO day one and entry timing](#08-ipo-day-one-and-entry-timing) | Can day one be predicted, and when is an IPO safe to buy? | Day one is a coin flip; no entry point beats QQQ |

---

## 01 Backtest honesty kit
`honesty_kit/` is a single dependency-light module with unit tests (`pytest -q`). It provides:
- **Sharpe error bars** that allow for skew and fat tails (Lo 2002; Mertens 2002)
- the **probabilistic and deflated Sharpe ratio**, plus the minimum track record length (Bailey & López de Prado 2012, 2014)
- an **effective number of trials** from the eigenvalues of the correlation matrix of the variants tried
- the **probability of backtest overfitting** by combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu 2017)
- a **stationary block bootstrap** of strategy-minus-benchmark (Politis & Romano 1994)
- **Holm** and **Benjamini-Hochberg** corrections
- `report()`, which prints a plain-English verdict

The tests check each tool against a known answer: the Sharpe error bar against Monte Carlo (0.226 vs 0.229), the best-of-100 noise Sharpe against simulation (0.566 vs 0.572), PBO on pure noise (≈0.5) and with one real edge hidden in noise (≈0.06), and the corrections against statsmodels.

**Audit of a volatility-managed Nasdaq strategy** (Moreira & Muir 2017: exposure = 20% ÷ 21-day volatility, capped at 2x through a 2x fund; `projects/01_honesty_audit`):

![core vs QQQ](charts/01_honesty_core_vs_qqq.png)

- Sharpe 0.60 ± 0.39 against 0.39 for QQQ. The bootstrap says it is 93% likely to be better, and about 40 years of data would be needed to be 95% sure.
- All of the edge came from the 2000 and 2008 crashes. From 2016 to 2026 the strategy ties QQQ.
- PBO is 70% across 48 settings, so the best target or window in one half of history doesn't stay best in the other. Pick a sensible setting and don't tune it.

## 02 Volatility forecasting
`projects/02_vol_forecasts`: month-end forecasts of next-month Nasdaq-100 volatility since 1990, all strictly out of sample. The methods are rolling-window, EWMA, GARCH and GJR-GARCH (re-fitted monthly), HAR on Garman-Klass range variance, VXN implied volatility with an expanding calibration, and a combination. They are scored by QLIKE with block-bootstrap significance, then each is run as the signal inside the strategy.

![vol forecasts](charts/02_vol_forecasts.png)

The textbook result holds: model forecasts beat the 21-day window by 35–48% (p < 0.001). The strategy still earns less with them. They sit higher on average and react later after a spike, and the strategy's value comes from cutting exposure fast, which the raw window already does.

## 03 Factor X-ray
`projects/03_factor_xray`: regressions with Newey-West standard errors on ETF long-short factor proxies (market, size, value, Nasdaq tilt, momentum, quality and low volatility), a Treynor-Mazuy timing test and rolling betas.

![rolling beta](charts/03_xray_rolling_beta.png)

Alpha against QQQ is +4.8%/yr (t 2.4) over 2000–2026 and 0.0% over 2014–2026 with all factors. Nothing is hiding in the factors: the strategy is QQQ with exposure that varies over time.

## 04 Trend-following sleeve
`projects/04_trend_sleeve`: long-only monthly trend rules on two ETF sets (stocks, bonds, REITs, gold, commodities), with three signals × two weighting schemes × three sleeve sizes (10/20/30%) = 36 versions, from 2007 to 2026. A real managed-futures ETF (DBMF) is the reality check.

![trend sleeve](charts/04_trend_sleeve.png)

Every version makes the falls in 2008, 2020, 2022 and 2025 shallower and raises Sharpe slightly. Every version also lowers end value, by about 14% for each 10% given to trend. Under a "beat DCA into QQQ" goal, the strategy already provides the crash protection.

## 05 Asymmetric exposure rule
`projects/05_asymmetric_core`: 11 cut-fast, re-lever-slow variants (partial re-levering, step caps, maximum of short- and long-window volatility, cool-off periods), tested on QQQ from 2000 and on the Nasdaq-100 from 1986, which includes 1987.

![asymmetric](charts/05_asymmetric_core.png)

10 of the 11 lose end value, because the best months come right after volatility falls back. A 0.5x-a-month step cap ties the base rule with about 18% fewer trades. In 1987 every version fell further than the index: a one-day crash from a calm market is the known weak spot of volatility management.

## 06 PySpark ML stock ranker
`projects/06_ml_ranker` runs in seven steps:
1. **Data (`dl_sec.py`, `dl_px.py`, `dl_fix.py`):** SEC XBRL frames for every US filer from 2007 to 2025, CIK→ticker mapping from SEC submissions, and Yahoo prices plus split histories for 4,030 stocks. Market cap is corrected for splits.
2. **Features (`features.py`, PySpark):** a point-in-time as-of join, so a fiscal year is usable only 120 days after it ends. 21 features covering momentum, reversal, volatility, size, liquidity, value, quality, growth, investment and issuance, as monthly cross-sectional percentile ranks over 1,000–2,000 stocks a month.
3. **Models (`train.py`):** refit every January from 2012 to 2026 with a one-month purge gap. They are a classic factor composite, Spark MLlib ridge, Spark MLlib gradient-boosted trees, and LightGBM with early stopping on a purged validation block.
4. **Evaluation (`evaluate.py`, `evaluate_large.py`):** rank IC, decile spreads, long-only portfolios after costs, a large-cap and quarterly robustness check, and the honesty kit.

![ranker](charts/06_ranker_growth.png)

| Model | Rank IC (t) | Top-50 portfolio, %/yr |
|---|---|---|
| Factor composite | 0.029 (2.8) | 10.6 |
| Ridge (Spark) | 0.011 (1.1) | 6.9 |
| GBT (Spark) | 0.006 (1.1) | 6.0 |
| LightGBM | 0.018 (2.4) | 12.0 |
| Every stock, equal weight | | 12.4 |
| QQQ | | 18.4 |

The signal is real but small. It doesn't survive about 7x annual turnover, and among the 500 largest stocks it is roughly zero. ML did no better than a fixed textbook composite.

**Limitations:** the universe is stocks listed today, so delisted companies are missing (survivorship). That flatters every portfolio about equally and can't create an edge between models. The SEC frames are annual, and the 120-day lag is conservative rather than exact.

## 07 Spotting future 10x stocks
`projects/07_moonshot`: the target is a stock whose highest close in the next 3 years is at least 10x its month-end price. That happens in 0.5% of 156,000 stock-months (2014–2023 entries, 110 different stocks). Flags tried: volatility alone, small size alone, and logistic regression and LightGBM on 29 features (the project-6 set plus 52-week distance, volume surge, count of +10% days, skew and listing age), refit yearly with a 37-month purge so no label leaks.

![moonshot](charts/07_moonshot.png)

Picking the 10 most volatile stocks each month raises the 10x hit rate from 0.5% to 2.9% (AUC 0.78), and the ML models add nothing on top. The basket still loses: $1 per pick became $1.48 after 3 years against $1.71 in QQQ, the median pick lost money, and 41% halved. NVDA, a 10x from 23 different entry months, scored around the 20th percentile beforehand. Survivorship (no delisted stocks) flatters the lottery, which makes the failure stronger.

## 08 IPO day one and entry timing
`projects/08_ipo`: an IPO list built from free data, using NYSE/Nasdaq stocks whose first Yahoo trading day is 2008+ and whose SEC filings show a final prospectus (424B4/424B1) within 30 days before it, with SPACs excluded. That gives 651 IPOs, with daily bars for all and hourly bars for the 104 inside Yahoo's 730-day intraday window.

![ipo](charts/08_ipo_life_curve.png)

Only 46% close above their first open, and a walk-forward model using IPO heat, market mood, price, sector and exchange can't predict the direction (AUC 0.51). Entering at day-1 open, day-1 close, day 5, 21, 63, 126 (lockup), 252, or on a post-IPO breakout all trail QQQ over the next year by 20–28 points on average. The typical IPO is down 22% a year later. Large deals and waiting a year are the least bad, and day-1 pops above 30% are the worst (−79% median a year later).

---

## Running it
```bash
python -m venv .venv && . .venv/bin/activate     # a clean venv avoids a pyspark build issue on some distro Pythons
pip install -r requirements.txt
pytest -q                                         # honesty kit tests
python projects/02_vol_forecasts/data_ohlc.py && python projects/02_vol_forecasts/forecasts.py && python projects/02_vol_forecasts/score.py
python projects/02_vol_forecasts/strat.py && python projects/02_vol_forecasts/analyse.py
python projects/03_factor_xray/xray_core.py       # needs 02's strat_runs.pkl
python projects/01_honesty_audit/audit_core.py
python projects/04_trend_sleeve/trend.py && python projects/04_trend_sleeve/analyse.py
python projects/05_asymmetric_core/asym.py && python projects/05_asymmetric_core/analyse.py
cd projects/06_ml_ranker && python dl_sec.py && python dl_px.py && python dl_fix.py && python features.py && python train.py && python evaluate.py && python evaluate_large.py && cd ../..
python projects/07_moonshot/build.py && python projects/07_moonshot/train.py && python projects/07_moonshot/evaluate.py      # needs 06's data
python projects/08_ipo/ipo_list.py && python projects/08_ipo/analyse.py && python projects/08_ipo/extra.py && python projects/08_ipo/big.py && python projects/08_ipo/chart.py   # needs 06 and 07
```
Prices are cached in `.cache/`, and outputs are written next to each script. The SEC API asks for a descriptive User-Agent; edit the one in `dl_sec.py` before running. Results will move slightly as Yahoo revises history.

Licensed under MIT (see `LICENSE`).

*Research for personal education. Not investment advice.*
