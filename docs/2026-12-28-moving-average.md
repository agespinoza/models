# Moving-average crossover (2026-12-28)

Script: [`models/2026-12-28-moving-average.py`](../models/2026-12-28-moving-average.py)

## Question
Is the euro currently in an uptrend or downtrend against the US dollar, and when did the trend last change direction?

## Who can use it
- Treasurers and importers/exporters watching whether a currency is drifting in their favor.
- Retail and operations analysts smoothing daily sales or web traffic to see the underlying trend.
- Energy, health or environmental analysts smoothing noisy daily readings (demand, cases, temperature).
- Anyone with a dated CSV of one numeric column who wants a quick, explainable trend signal.

## Data
- Source: Frankfurter API, serving European Central Bank (ECB) euro foreign exchange reference rates.
- URL: https://api.frankfurter.dev/v1/2024-01-01..2026-12-28?base=EUR&symbols=USD
- License: ECB reference rates are free to reuse with attribution; Frankfurter is open source and needs no key.
- Retrieved: 2026-12-28.
- Columns used: `date`, `eur_usd` (USD per 1 EUR).
- Rows: 765 business days, 2023-12-29 to 2026-12-28. Snapshot: `data/2026-12-28-moving-average.csv` (about 14 KB).

## Method
1. Compute a trailing simple moving average over a fast window (20 observations) and a slow window (100).
2. A crossover is a day when the sign of (fast − slow) changes: fast above slow means uptrend, below means downtrend.
3. Report the latest averages, the last crossovers and how long the current trend has lasted.
4. Backtest: hold the currency only while fast > slow, using yesterday's signal for today's change (no look-ahead), and compare with buy-and-hold.

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-28-moving-average.py
```

Your own CSV:

```
python3 models/2026-12-28-moving-average.py --csv my.csv --date-col day --value-col sales --fast 7 --slow 28
```

`moving_average`, `find_crossovers` and `backtest` take plain lists and can be imported.

## Output
```
Question: is 'eur_usd' trending up or down, and when did the trend last flip?
n=765 observations, 2023-12-29 to 2026-12-28
Fast window: 20 obs, slow window: 100 obs

Last observation (2026-12-28): 1.0677
  20-obs average: 1.0780
  100-obs average: 1.1225
  fast vs slow: -3.97%

Crossovers found: 12
  2025-12-19  fast crossed above slow (1.1712)
  2026-03-16  fast crossed below slow (1.1478)
  2026-05-04  fast crossed above slow (1.1700)
  2026-05-20  fast crossed below slow (1.1600)
  2026-08-26  fast crossed above slow (1.1669)
  2026-09-28  fast crossed below slow (1.1378)

Backtest (hold only while fast > slow): -1.36% vs buy-and-hold -1.41%

Answer: the series is in a downtrend since the crossover on 2026-09-28 (64 observations ago).
  A crossover is a lagging signal that smooths noise; it does not predict the future.
```

## How to read the result
- The 20-day average (1.0780) is about 4% below the 100-day average (1.1225), so the recent trend is down.
- The last flip was a downward crossover on 2026-09-28, 64 observations earlier.
- Twelve crossovers in three years, several only weeks apart, show frequent false signals.
- The crossover rule ended about level with buy-and-hold (−1.36% vs −1.41%), so here it added no clear value.

## Limitations
- Moving averages lag: they confirm trends after they start and give false signals in sideways markets.
- Window lengths (20/100) are a choice; other windows give different crossovers.
- The backtest ignores transaction costs and interest-rate differentials, and is not investment advice.
- Rows are treated as equally spaced; gaps (weekends, holidays) are not adjusted for.
