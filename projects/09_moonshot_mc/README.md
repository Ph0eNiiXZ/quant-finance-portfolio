# 09 Moonshot Monte Carlo

**Question:** in a simulated stock market where we know which stocks are true moonshots, can a picking rule beat the index under monthly DCA, how often does it catch a 10x, and what is the best any picker could do? Do the rules that win there also win on real US stocks?

**Answer:** in the simulation, several rules win, and a picker that knows the true moonshots is worth almost 85x the index. On real US stocks from 2012 to 2026, every one of those rules loses to QQQ DCA by 41-75%. The simulation flatters stock picking in one specific way: it assumes moonshots can be found **and** pay on average. In real data future 10x stocks can be found about as well as in the simulation, but as a group they lose money.

All rules, metrics and pass marks were fixed in [PREREG.md](PREREG.md) before any rule was run.

## The simulated market
Monthly, 16 years (1 year of signal history, then 15 years of investing), about 1,200 listed stocks at a time. Every part is in `sim.py`:
- **Market:** calm and stormy regimes, rare crash months, rate shocks that hit high-growth stocks hardest, and sector booms followed by busts.
- **Stocks:** beta (higher for riskier and smaller stocks), fat-tailed idiosyncratic returns (Student-t) with volatility clustering, random spikes and collapses, takeovers at a 25% premium, and bankruptcies (-80 to -100%, then delisted). IPOs replace the stocks that leave, so survivorship is not assumed away.
- **Hidden moonshots:** about 2% of stocks at a time have a persistent extra growth rate of 4% a month for 2-5 years, with twice the volatility, then fade for a year.
- **What a rule can see:** volatility (like a 63-day estimate), 12-1 momentum, a noisy growth signal, a noisy quality signal (linked to bankruptcy risk) and size.

### Calibration to the real panel (projects 06/07, 2009-2026)
| | Simulation | Real |
|---|---|---|
| Stock-months that reach 10x within 3 years | 0.44% | 0.39% |
| Stock-months that halve within 6 months | 4.4% | 4.5% |
| Cap-weighted index return | 13.8%/yr | 13.5%/yr |
| Equal-weight return | 11.3%/yr | 14.9%/yr |
| Mean volatility rank of 10x stocks | 0.80 | 0.78 |
| Mean growth rank of 10x stocks | 0.53 | 0.55 |
| Signal ICs (momentum, volatility, growth) | 0.020, -0.031, 0.011 | 0.005, -0.019, -0.001 |
| Median stock volatility | 28% | 34% |

Two gaps are expected: the real panel is survivors only, which lifts its equal-weight return, and real volatility is measured from daily data, which runs higher than monthly volatility. The simulation's momentum IC is a little stronger than the real one, which flatters momentum rules.

## Rules (265 USD a month, 0.16% per trade, 1,000 test histories)
| Rule | Median end vs index | Beats index | Holds a 10x stock through its 10x | Fall of 50%+ | Median CAGR |
|---|---|---|---|---|---|
| B1 cap-weighted index (benchmark) | 0 | | 100% (at tiny weight) | 7% | 14.7% |
| B2 equal-weight all | -17% | 12% | 100% | 18% | 12.7% |
| R1 top 10 by volatility | -25% | 39% | 62% | **93%** | 11.1% |
| R2 top 50 by volatility | -8% | 42% | 97% | 58% | 13.8% |
| R3 top 50 by momentum | +12% | 65% | 92% | 23% | 16.0% |
| R4 top 50 by growth signal | -18% | 15% | 0% | 17% | 12.7% |
| R5 top 50 by composite | -1% | 48% | 3% | 14% | 14.7% |
| R6 lottery: top 10 vol, held 36 months | +2% | 53% | 100% | 43% | 15.1% |
| R7 let winners run, cut at -50% | **+16%** | **84%** | 100% | 12% | 17.5% |
| R8 80% index + 20% top 10 composite | +5% | 70% | 100% | 7% | 15.4% |
| C1 best realistic picker, top 10 | +269% | 95% | 43% | 44% | 29.9% |
| C1 best realistic picker, top 50 | +56% | 89% | 96% | 28% | 20.4% |
| C2 oracle (knows today's moonshots) | +8,495% | 100% | 99% | 6% | 66.7% |

- **C1** is gradient boosting trained on 200 separate histories with the true moonshot labels, using only the observable signals. No real investor gets those labels, so it is a ceiling for realistic pickers. **C2** knows which stocks are moonshots right now (not the future) and is the ceiling of "knowing the winners".
- Pass mark in the simulation (median above the index and beating it in at least 60% of histories): R3, R7, R8, C1 and C2.
- **Catching a 10x is easy and doesn't decide the result.** The 36-month lottery held a stock through a 10x in every history and only tied the index. A rebalanced top-10 volatility basket caught one in 62% of histories and lost in most of them.

### Sensitivity (200 histories each, picker retrained)
Median end vs index / share of histories beating it:

| Rule | Base | No bankruptcies | 2x bankruptcies | Half the moonshots | 2x moonshots | Half signal noise | 2x signal noise |
|---|---|---|---|---|---|---|---|
| R3 momentum | +12% / 65% | +14% / 67% | +10% / 66% | 0% / 49% | +40% / 86% | +14% / 66% | +14% / 66% |
| R7 let winners run | +16% / 84% | +13% / 74% | +25% / 88% | +13% / 84% | +22% / 88% | +25% / 92% | +11% / 80% |
| R8 80/20 | +5% / 70% | +4% / 70% | +6% / 76% | +1% / 54% | +16% / 90% | +15% / 96% | 0% / 48% |
| C1 top 10 | +269% / 95% | +374% / 97% | +255% / 95% | +84% / 77% | +1,019% / 100% | +1,886% / 100% | +122% / 82% |

Inside the simulation the ranking is stable. Growth-based rules (R4, R5) only win when the growth signal is made twice as clean.

## Real data: the best rules against QQQ
The three best non-oracle rules by simulated median (C1 top 10, C1 top 50, R7), plus R3 and R8 for context, run on the real panel with the **same code**: the panel is put in the same shape as a simulated history. January 2012 to September 2026, monthly DCA, trades filled at the close of the first trading day after each month-end, survivor universe (which flatters every rule). C1 on real data uses only cross-sectional ranks, because raw signal units differ.

| Rule | End value | vs QQQ DCA | CAGR | Worst fall | Sharpe | P(Sharpe gap ≤ 0) |
|---|---|---|---|---|---|---|
| QQQ DCA | 218,800 | | 18.8% | | 1.00 | |
| Real cap-weighted index | 121,900 | -44% | 11.8% | -34% | 0.76 | 0.99 |
| C1 picker top 10 | 55,600 | -75% | 5.3% | -87% | 0.33 | 1.00 |
| C1 picker top 50 | 117,300 | -46% | 11.7% | -73% | 0.49 | 1.00 |
| R7 let winners run | 93,000 | -58% | 10.2% | -32% | 0.59 | 1.00 |
| R3 top 50 momentum | 128,900 | -41% | 13.4% | -43% | 0.56 | 0.99 |
| R8 80% index + 20% picks | 110,100 | -50% | 11.0% | -31% | 0.67 | 1.00 |

Pass mark: end value above QQQ and a bootstrap chance below 10% that the Sharpe gap is zero or less. **No rule passes.** Even against the real cap-weighted index of the same stocks, only momentum is ahead (+6%), and the picker's top 10 is 54% behind.

## Why the simulation winners fail (`diag.py`)
| | Simulation | Real 2012-2026 |
|---|---|---|
| Rank-only picker, top 10: median vs index | +290% (96% of histories) | -54% |
| AUC of the picker's score for a future 10x | 0.74 | 0.68 |
| AUC of volatility rank alone | 0.81 | 0.76 |

Future 10x stocks are about as findable in real data as in the simulation, mostly because they are volatile. The difference is what else is in that bucket. In the simulation the high-score bucket is rich in true moonshots that earn 4% a month on average. In real data it is mostly volatile stocks that halve more often than they 10x (the same finding as project 07). The oracle's +8,495% is the value of knowing which stocks really are moonshots, and observable signals don't carry that knowledge in real markets.

**Lesson:** a Monte Carlo test is only as honest as its assumptions about where returns come from. Matching base rates (how often 10x happens, which stocks it happens to) isn't enough: the simulation also has to match what a findable bucket earns on average, and only real data can check that.

## Run
```bash
python calibrate_real.py   # 1. real base rates from the project-07 panel -> real_targets.csv
python real_prep.py        # 2. next-day-fill monthly returns from the daily price cache -> real_panel.parquet
python run.py 1000 base    # 3. train C1, run all rules on 1,000 histories -> out/summary_base.csv (~12 min on 4 cores)
python real.py "C1 best picker top 10" "C1 best picker top 50" "R7 let winners run" "R3 top 50 momentum" "R8 80% index + 20% top 10"
python diag.py             # 5. sim vs real diagnostic -> out/diag.csv
bash sensitivity.sh        # 6. six sensitivity runs -> out/summary_<tag>.csv (~20 min)
```
`sim.py` (the market) and `rules.py` (the rules and DCA runners) are imported by the others. Needs projects 06 and 07 to have been run first. Every history uses a fixed seed, so results reproduce exactly.

## Limitations
- The simulation is one set of assumptions. The real-data test, not the simulation, is the verdict.
- Real data is a survivor universe and runs only 15 years, in which QQQ beat the broad market by 7 points a year.
- The sensitivity runs use 200 histories, so their numbers move by a few points between seeds.
