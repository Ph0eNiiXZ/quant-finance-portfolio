# Project 09 pre-registration: Moonshot Monte Carlo (written 29 Nov 2026, before any rule is run)

## Question
In a simulated US stock market where we know which stocks are true moonshots, can any picking rule beat a plain index fund on DCA, and how often does it catch a 10x? How much could even the best possible picker achieve (the ceiling)?

## Simulated market (monthly, 15 years, ~1,200 listed stocks, refilled by IPOs)
- **Market:** a calm/stormy regime switch, rare crash months, rate shocks that hit high-growth/high-volatility stocks harder, and sector booms followed by busts.
- **Stocks:** market beta, fat-tailed (Student-t) idiosyncratic returns with volatility clustering, random spikes and collapses, mergers at a premium, and bankruptcies (−80 to −100%, then delisted). This means survivorship is NOT assumed away.
- **Hidden moonshots:** a small share of stocks get a persistent high growth rate for 2–5 years, with higher volatility. Their growth shows up partly in an observable (noisy) growth signal.
- **Observable signals each month:** past volatility, 12-1 momentum, a noisy growth signal, a noisy quality signal (linked to bankruptcy risk) and size.
- **Calibration targets (real panel 2009-26, `real_targets.csv`):**
  - 10x within 36 months in ~0.4% of stock-months
  - halving within 6 months ~4.5%
  - median stock volatility ~34%/yr
  - equal-weight return ~13-15%/yr with volatility ~17-19%
  - most volatile decile holds the 10x names (mean volatility rank of 10x names ~0.78)
  - next-month signal ICs within ±0.03

## Rules (all monthly, 265 USD deposit a month, 0.16% per trade)
- B1 cap-weighted index of all stocks: **the benchmark**
- B2 equal-weight all stocks
- R1 top 10 by volatility; R2 top 50 by volatility
- R3 top 50 by momentum
- R4 top 50 by growth signal
- R5 top 50 by composite (growth + quality + momentum ranks)
- R6 lottery: each month's deposit buys the top 10 by volatility, held 36 months, then moved into the index
- R7 let winners run: each month's deposit buys the top 10 by composite; never trim winners; sell any position down 50% from cost into the index
- R8 core-satellite: 80% index + 20% in the top 10 by composite
- C1 **best realistic picker**: a model trained on 200 separate simulated histories with the TRUE moonshot labels, using only observable signals; top 10 and top 50 by predicted probability
- C2 **oracle**: knows which stocks are moonshots right now (not the future); top 10 current moonshots. This is the absolute ceiling of "knowing the winners".

## Metrics, over 1,000 test histories
- median end value vs B1, and the share of histories beating B1
- the chance the portfolio held at least one stock that reached 10x within 36 months of purchase
- the chance of a fall of 50% or more (time-weighted)
- median CAGR

## Pass marks (fixed now)
- **Simulation:** median end value > B1 AND beats B1 in at least 60% of histories.
- **Real data** (best 1-3 non-oracle rules, 2012-2026, survivor universe, vs QQQ DCA): end value > QQQ AND honesty-kit bootstrap chance that the Sharpe gap is ≤ 0 below 10%.

## Sensitivity (reported whatever happens)
Bankruptcy rate 0% / baseline / double; moonshot share half / double; signal noise half / double.
