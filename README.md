# Honest quant research: nine projects on free data

![tests](https://github.com/Ph0eNiiXZ/quant-finance-portfolio/actions/workflows/tests.yml/badge.svg)

Nine end-to-end quantitative finance projects. Each one answers a real question about a long-term investing plan, and together they show **how to tell a real edge from a lucky backtest**. Every result goes through the same honesty checks: multiple testing, overfitting and block-bootstrap confidence intervals. Most of the clever ideas fail, and the write-ups say so.

**Stack:** Python (numpy, pandas, scipy, statsmodels, arch), PySpark (window functions, as-of joins, MLlib), LightGBM, matplotlib.
**Data:** free only. Yahoo Finance prices, SEC XBRL filings through the `data.sec.gov` frames API, and Cboe VIX/VXN.
**Benchmark used throughout:** monthly dollar-cost averaging (DCA) into QQQ, after broker costs (0.16% per trade).

| # | Project | Question | Answer |
|---|---|---|---|
| 01 | [Backtest honesty audit](projects/01_honesty_audit) | How much of a backtest is luck? | A tested toolkit. The volatility-managed strategy is likely, but not provably, better than QQQ |
| 02 | [Volatility forecasting](projects/02_vol_forecasts) | Do better volatility forecasts improve volatility management? | Forecast error drops by a third, but strategy returns don't improve |
| 03 | [Factor X-ray](projects/03_factor_xray) | Where does the strategy's edge come from? | Exposure timing, not a hidden factor. Alpha ≈ 0 since 2014 |
| 04 | [Trend-following sleeve](projects/04_trend_sleeve) | Does adding ETF trend-following help? | Shallower crashes, but lower end value in all 36 versions |
| 05 | [Asymmetric exposure rule](projects/05_asymmetric_core) | Cut fast, re-lever slowly? | Costs end value in 10 of 11 versions |
| 06 | [PySpark ML stock ranker](projects/06_ml_ranker) | Can ML pick stocks that beat the index? | A small real signal (IC 0.02–0.03) that's gone after costs |
| 07 | [Spotting future 10x stocks](projects/07_moonshot) | Can we flag the next tenbagger in advance? | Volatility raises the hit rate 6x, but the basket still trails QQQ |
| 08 | [IPO day one and entry timing](projects/08_ipo) | Can day one be predicted, and when is an IPO safe to buy? | Day one is a coin flip, and no entry point beats QQQ |
| 09 | [Moonshot Monte Carlo](projects/09_moonshot_mc) | In a simulated market with hidden moonshots, which picking rules win, and do they win for real? | Several win in the simulation; all lose to QQQ on real stocks, by 41–75% |

Each project folder has its own README with the method, full results, caveats and run commands.

## Repository layout
```
honesty_kit/        the statistics toolkit: Sharpe error bars, deflated Sharpe, PBO, block bootstrap, Holm/BH
common/data.py      Yahoo price download with an on-disk cache
common/engine.py    monthly DCA test bench: deposits, trades the day after each signal, costs, drift
projects/NN_*/      one folder per project; scripts are numbered in run order in each README
charts/             the nine charts below, rebuilt from project outputs by charts/make_charts.py
tests/              pytest checks of the toolkit and the test bench against known answers
```

---

## 01 Backtest honesty audit
`honesty_kit/` is a single dependency-light module with unit tests. It provides:
- **Sharpe error bars** that allow for skew and fat tails (Lo 2002; Mertens 2002)
- the **probabilistic and deflated Sharpe ratio**, plus the minimum track record length (Bailey & López de Prado 2012, 2014)
- an **effective number of trials** from the eigenvalues of the correlation matrix of the variants tried
- the **probability of backtest overfitting** by combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu 2017)
- a **stationary block bootstrap** of strategy minus benchmark (Politis & Romano 1994)
- **Holm** and **Benjamini-Hochberg** corrections

It is used here to audit a volatility-managed Nasdaq strategy (Moreira & Muir 2017). Exposure is 20% ÷ 21-day volatility, capped at 2x, set at each month-end and traded at the next day's close.

![core vs QQQ](charts/01_honesty_core_vs_qqq.png)

- The strategy's Sharpe is 0.57 against 0.39 for QQQ. The bootstrap says it is about 91% likely to be better, and about 57 years of data would be needed to be 95% sure.
- All of the edge came from the 2000 and 2008 crashes. From 2016 to 2026 it ties QQQ.
- PBO is 65% across 48 settings, so the best setting in one half of history doesn't stay best in the other. Pick a sensible setting and don't tune it.
- **The trading delay matters.** Filling at the signal's own close (which isn't achievable) shows a +26% lead over QQQ DCA. Filling at the next day's close shows +16%, and filling 5 days later shows +1%.

## 02 Volatility forecasting
Month-end forecasts of next-month Nasdaq-100 volatility since 1990, all strictly out of sample. The methods are rolling windows, EWMA, range-based, HAR, GARCH and GJR-GARCH (refit monthly), VXN implied volatility, and a combination of models.

![vol forecasts](charts/02_vol_forecasts.png)

The textbook result holds: model forecasts beat the 21-day window by 32–35% on QLIKE (p < 0.01). The strategy still earns less with them. They run higher on average and react later after a spike, and the strategy's value comes from cutting exposure fast, which the raw window already does.

## 03 Factor X-ray
Regressions with Newey-West standard errors on ETF long-short factor proxies (market, size, value, Nasdaq tilt, momentum, quality, low volatility), a Treynor-Mazuy timing test and rolling betas.

![rolling beta](charts/03_xray_rolling_beta.png)

Alpha against QQQ is +4.5% a year (t 2.3) over 2000–2026, and −0.1% over 2014–2026 once all factors are included. Nothing is hiding in the factors: the strategy is QQQ with exposure that varies over time.

## 04 Trend-following sleeve
Long-only monthly trend rules on two ETF sets (stocks, bonds, REITs, gold, commodities): three signals × two weightings × three sleeve sizes = 36 versions, 2007–2026. A real managed-futures ETF (DBMF) is the reality check.

![trend sleeve](charts/04_trend_sleeve.png)

Every version makes the falls shallower and raises the Sharpe slightly. Every version also lowers end value, by about 15% for each 10% given to trend, and none beats QQQ DCA.

## 05 Asymmetric exposure rule
11 cut-fast, re-lever-slow variants, tested on QQQ from 2000 and on the Nasdaq-100 from 1986.

![asymmetric](charts/05_asymmetric_core.png)

10 of 11 lose end value, because the best months come right after volatility falls back. A cap of +0.5x a month on increases ties the base rule with about 18% fewer trades. In 1987 every version fell further than the index: a one-day crash from a calm market is the known weak spot of volatility management.

## 06 PySpark ML stock ranker
SEC XBRL fundamentals and Yahoo prices for about 4,000 stocks. A point-in-time PySpark feature pipeline builds 21 features as monthly percentile ranks. Walk-forward models (a factor composite, Spark ridge and GBT, LightGBM) are refit yearly from 2012 to 2026.

![ranker](charts/06_ranker_growth.png)

| Model | Rank IC (t) | Top-50 portfolio, % a year |
|---|---|---|
| Factor composite | 0.029 (2.7) | 10.5 |
| Ridge (Spark) | 0.010 (1.1) | 7.3 |
| GBT (Spark) | 0.014 (2.5) | 11.1 |
| LightGBM | 0.019 (2.6) | 10.2 |
| Every stock, equal weight | | 12.5 |
| QQQ | | 18.4 |

The signal is real but small. It doesn't survive 6–8x annual turnover, and among the 500 largest stocks it is roughly zero. ML did no better than a fixed textbook composite.

## 07 Spotting future 10x stocks
The target is a stock whose highest close in the next 3 years is at least 10x its month-end price. That happens in 0.5% of 154,000 stock-months. Flags tried: volatility, small size, and logistic regression and LightGBM on 29 features, refit yearly with a 37-month gap so no label leaks.

![moonshot](charts/07_moonshot.png)

Picking the 10 most volatile stocks each month raises the 10x hit rate from 0.5% to 2.9% (AUC 0.78), and the ML models add nothing on top. The basket still loses: $1 per pick became $1.50 after 3 years against $1.71 in QQQ, and the median pick lost money.

## 08 IPO day one and entry timing
An IPO list built from free data: 651 NYSE/Nasdaq IPOs from 2008 onward, each matched to a final SEC prospectus filed within 30 days before its first trading day, with SPACs excluded.

![ipo](charts/08_ipo_life_curve.png)

Only 46% of IPOs close above their first open, and a walk-forward model can't predict the direction at the open (AUC 0.51). Every entry tested, from the day-1 open to a year later, trails QQQ over the next year by 20–28 points on average. The typical IPO is down 22% a year later.

## 09 Moonshot Monte Carlo
A simulated US market (regimes, crashes, rate shocks, sector booms and busts, fat tails, spikes, takeovers, bankruptcies and IPOs) with a hidden set of true moonshots, calibrated to the real panel: 10x within 3 years in 0.44% of stock-months (real 0.39%). Twelve pre-registered rules run as monthly DCA over 1,000 simulated 15-year histories, then the best ones run on real stocks with the same code.

![moonshot monte carlo](charts/09_moonshot_mc.png)

In the simulation, letting winners run beats the index in 84% of histories, and a picker trained on the true moonshot labels in 95%. On real stocks from 2012 to 2026 every rule loses to QQQ DCA, by 41–75%. Future 10x stocks are about as findable in real data (AUC 0.68) as in the simulation (0.74). But in the simulation the findable bucket earns more on average, while in real data it is mostly volatile stocks that lose. Matching base rates isn't enough to make a simulation honest.

---

## Reproduce
```bash
python -m venv .venv && . .venv/bin/activate     # Python 3.13; a clean venv avoids a pyspark build issue on some distro Pythons
pip install -r requirements.txt
pytest -q                                         # toolkit + test bench checks (~3 s)
```
Then run each project's scripts in the order given in its README. Roughly:

| Project | Depends on | Time (4 cores) |
|---|---|---|
| 01, 02, 04, 05 | price downloads only | 2–10 min each |
| 03 | 02 | < 1 min |
| 06 | SEC + Yahoo downloads (hours the first time), Java for PySpark | ~7 min after downloads |
| 07 | 06 | ~1 min |
| 08 | 06, 07 | ~1 min |
| 09 | 06, 07 | ~35 min (1,000 simulated histories plus sensitivity runs) |

Finally, `python charts/make_charts.py` rebuilds every chart. Raw downloads are cached in `.cache/`, and outputs are written next to each script (they are git-ignored). Results move slightly as Yahoo revises its history. Every number in this README was produced by the code in this repository on 29 Nov 2026.

## Known limitations
- **Survivorship (06, 07, 08, and the real-data check in 09):** the stock universe is companies listed today, so delisted stocks are missing. This flatters stock picking and IPOs, which makes the negative conclusions stronger.
- **Fundamentals (06):** SEC frames carry the latest reported values, which may include restatements. The 120-day availability lag is conservative but not exact.
- **Index history:** before the ETFs existed, the backtests use price indices (Nasdaq-100, S&P 500) with estimated dividends or none. This affects every rule equally.
- **Synthetic 2x fund:** daily 2x returns minus T-bill + 0.5% on the borrowed half and a 0.95% fee. Real funds track slightly differently.
- **Simulation (09):** one set of assumptions about how markets work. The real-data check is the verdict, not the simulated results.
- **Factors (03):** the factors are ETF long-short proxies, not the academic Fama-French series.

## Audit log (29 Nov 2026)
A line-by-line review found and fixed four issues. Every project was then rerun from this code, and all numbers and charts above are from that rerun.
1. **Test bench fill timing (01–05).** Trades filled at the same close the signal was computed from. They now fill at the next day's close (`delay=1`), and a test checks that a rule can't profit from a jump on the day after its signal. This lowered the strategy's lead over QQQ DCA from 2000 from +26% to +16%. The conclusions of 02–05 are unchanged.
2. **Market cap after splits (06, 07).** The fiscal-year share count was multiplied by a price in current-month share units. That was wrong for about 2.5% of stock-months, and the conclusions are unchanged.
3. **Same-day IPO leak (08).** The IPO "heat" feature could include another IPO from the same day. The AUC is unchanged (0.51).
4. **Broken script (01).** `sub_start.py` re-ran part of another file with `exec`. It now imports the shared setup.

Other changes in the same pass:
- consistent formatting and linting (ruff)
- shared helpers moved into `common/engine.py`
- a docstring on every script and a README in every project folder
- a script that rebuilds every chart
- pinned package versions
- tests running on every push

Licensed under MIT (see `LICENSE`).

*Research for personal education. Not investment advice.*
