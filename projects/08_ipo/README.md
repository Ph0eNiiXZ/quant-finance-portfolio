# 08 IPO day one and entry timing

**In one line: the day-1 shape is a coin flip that nothing known at the open predicts, and there's no "safe" entry point. At every entry from day 1 to a year later, the typical IPO trails QQQ over the next year.**

## Data
- The IPO list comes from free sources: NYSE/Nasdaq stocks whose first Yahoo trading day is in 2008 or later and whose SEC filings show a final IPO prospectus (424B4/424B1) within 30 days before that day. SPACs are excluded. That gives 651 IPOs, mostly from 2014 to 2026.
- Prices are daily OHLC for all 651. Hourly bars exist only for the 104 IPOs from the last two years, because that's as far back as Yahoo's free intraday data goes.
- The offer price isn't in free data, so day 1 is measured from the first open. That is the earliest price a retail buyer can get anyway.

## A. Day-1 shape
| Shape (from the first open) | Share | Median close vs open | Beat QQQ the next year |
|---|---|---|---|
| Drifts lower | 29% | −3% | 32% |
| Up and holds (+5% or more) | 27% | +13% | 22% |
| Flat to small gain | 24% | +1% | 29% |
| Straight down | 12% | −10% | 22% |
| Pops 10%+, then closes below the open | 9% | −9% | 14% |

- Only 46% close above their open, and the median day is 0%. Big deals do a little better: those with at least $100M traded on day 1 close up 60% of the time, against 33% for small ones.
- Hourly data for the recent 104 IPOs:
  - The day's high comes in the first hour 41% of the time and in the last hour 14% of the time.
  - The day's low comes in the first hour 53% of the time.
  - The first hour tells you nothing about the rest of the day (correlation 0.05).
- **Can it be predicted at the open?** No. A walk-forward test on 528 IPOs from 2016 to 2026 used IPO "heat" (how the last 10 IPOs did), the number of recent IPOs, QQQ's last month and volatility, the open price, the sector and the exchange. The AUC was 0.51 for logistic regression and 0.49 for LightGBM, the same as guessing.
- A huge day-1 pop is a warning sign. IPOs that close more than 30% above the open have a median of −79% a year later, and only 15% beat QQQ.

## B. When is it "safe" to enter? (hold 1 year after entry, vs QQQ over the same dates)
![life curve](../../charts/08_ipo_life_curve.png)

| Entry | IPOs | Median 1y return | Average vs QQQ | Beat QQQ | Lost half |
|---|---|---|---|---|---|
| Day-1 open | 632 | −21% | −21 pts | 26% | 35% |
| Day-1 close | 632 | −23% | −22 pts | 26% | 36% |
| Day 5 | 632 | −22% | −21 pts | 26% | 36% |
| Day 21 | 625 | −24% | −24 pts | 24% | 36% |
| Day 63 | 604 | −24% | −22 pts | 24% | 34% |
| Day 126 (lockups end) | 583 | −28% | −28 pts | 23% | 35% |
| Day 252 (1 year) | 528 | −22% | −22 pts | 25% | 29% |
| First close back above the day-1 close, after day 21 | 518 | −19% | −20 pts | 28% | 32% |
| After the lockup, once the price is above its 50-day average | 574 | −26% | −27 pts | 23% | 34% |

- Big deals ($100M+ traded on day 1) are the least bad. Buying at the day-1 open trails QQQ by 14 points, and waiting a full year trails it by 4 points, with 31% beating QQQ. Small IPOs are the worst: after the lockup they trail by 50 points.
- 61% of IPOs are below their day-1 close a year later. The typical one falls 63% from its peak at some point in that year.
- It depends heavily on when: IPOs from 2012-20 were roughly even with the market, while IPOs from 2021-25 lost a median 60-80% in their first year. Big winners exist (ARM, RDDT, KRMN and BTSG all doubled or more), but they are the minority that lifts the average.

## Caveats
- The list covers only companies still listed today. IPOs that went bust and delisted are missing, so the real picture is worse.
- The IPO list misses some names, for example CoreWeave, because it relies on our SEC company snapshot.
- Hourly results rest on only 104 recent IPOs.
- **Audit (29 Nov 2026):** the IPO "heat" feature used to average the last 10 IPOs by row order, which could include another IPO listing on the same day, whose day-1 result isn't known at the open. It now uses only IPOs from earlier days. AUCs were 0.51 and 0.48 before and 0.51 and 0.49 after.

## What it means
- Don't try to trade the day-1 shape. Nothing seen at the open forecasts it.
- For IPOs there is no safe moment, only less bad ones. If you want one anyway, stick to big deals, skip anything that popped more than 30% on day 1, and waiting about a year is the smallest handicap.

## Run
```bash
python ipo_list.py && python analyse.py && python extra.py && python big.py     # needs project 06's company data and 07's qqq.parquet
```
Writes `ipo_list.csv`, `ipo_table.csv`, `day1_shapes.csv`, `entry_scores.csv`, `entry_scores_by_size.csv`, `day1_hourly.csv` and `life_curve.csv`. The chart is made by `charts/make_charts.py`.
