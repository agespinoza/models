# Exponential smoothing / Holt-Winters (2026-12-30)

Script: [`models/2026-12-30-exponential-smoothing.py`](../models/2026-12-30-exponential-smoothing.py)

## Question
What will the average monthly temperature in Berlin be over the next 12 months, and is a Holt-Winters forecast more accurate than simply repeating last year's values?

## Who can use it
- Energy and utility planners forecasting seasonal demand (heating, electricity, gas).
- Retail and operations analysts forecasting monthly sales, visits or call volumes with yearly seasons.
- Agriculture, tourism and facilities managers planning around seasonal weather.
- Anyone with a monthly (or weekly, daily) numeric series who needs a simple, explainable forecast with a baseline comparison.

## Data
- Source: Open-Meteo Historical Weather API (ERA5 reanalysis), Berlin (52.52 N, 13.41 E), daily mean temperature averaged by month.
- URL: https://archive-api.open-meteo.com/v1/archive?latitude=52.52&longitude=13.41&start_date=2010-01-01&end_date=2026-11-30&daily=temperature_2m_mean&timezone=UTC
- License: CC BY 4.0 (attribution to Open-Meteo.com; no key needed).
- Retrieved: 2026-12-30.
- Columns used: `month` (YYYY-MM), `mean_temp_c` (°C); `days` (days averaged) is informational.
- Rows: 203 months, 2010-01 to 2026-11. Snapshot: `data/2026-12-30-exponential-smoothing.csv` (about 4 KB).

## Method
1. Additive Holt-Winters: a smoothed level, a trend and 12 seasonal offsets are updated each month with weights alpha, beta, gamma.
2. Initial values come from the first two years.
3. Weights are chosen by grid search to minimise one-step-ahead squared error.
4. Backtest: fit on all but the last 24 months, forecast those 24, and compare RMSE with a seasonal-naive baseline (repeat the last 12 months).
5. Refit on all data, forecast 12 months; the range is ±1.28 × the one-step error standard deviation (rough 80%).

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-30-exponential-smoothing.py
```

Your own CSV:

```
python3 models/2026-12-30-exponential-smoothing.py --csv my.csv --label-col month --value-col sales --period 12 --horizon 6
```

`holt_winters`, `forecast`, `fit_parameters` and `simple_smoothing` take plain lists and can be imported. Labels of the form `YYYY-MM` are continued automatically; otherwise `+1`, `+2`, … are used.

## Output
```
Question: how will 'mean_temp_c' evolve over the next 12 steps, and does Holt-Winters beat repeating last season?
n=203 observations, 2010-01 to 2026-11, season length 12

Backtest on the last 24 observations (parameters fitted on earlier data only):
  alpha=0.10 beta=0.05 gamma=0.30
  Holt-Winters RMSE:   2.11
  Seasonal naive RMSE: 2.31

Refit on all data: alpha=0.10 beta=0.05 gamma=0.30, one-step error sd=2.23
Forecast (approx. 80% range = +/-2.85):
  2026-12    2.77   [-0.08, 5.63]
  2027-01    0.64   [-2.21, 3.50]
  2027-02    2.13   [-0.72, 4.98]
  2027-03    5.95   [3.10, 8.81]
  2027-04    9.50   [6.64, 12.35]
  2027-05   14.39   [11.54, 17.25]
  2027-06   19.36   [16.50, 22.21]
  2027-07   19.52   [16.67, 22.38]
  2027-08   19.69   [16.84, 22.55]
  2027-09   15.90   [13.05, 18.75]
  2027-10   10.68   [7.83, 13.53]
  2027-11    4.47   [1.62, 7.33]

Answer: forecast peaks at 19.69 (2027-08) and bottoms at 0.64 (2027-01).
  On the backtest Holt-Winters was more accurate (2.11 vs 2.31 RMSE).
  Trend per step: -0.0166. Ranges are rough and assume similar error size ahead.
```

## How to read the result
- The forecast follows the yearly cycle: coldest in January (about 0.6 °C), warmest in July–August (about 19.5 °C).
- Holt-Winters cut the backtest error from 2.31 to 2.11 °C RMSE versus repeating last year, a modest gain: monthly temperature is mostly seasonal with noisy year-to-year swings.
- The typical one-step error is about 2.2 °C, so each month's 80% range is roughly ±2.9 °C.
- The small negative trend (−0.017 °C/month) is an artifact of the last few cool months, not a climate claim.

## Limitations
- Additive seasonality only; series whose seasonal swings grow with the level need a multiplicative variant or a log transform.
- Parameters come from a coarse grid, and initialisation uses only the first two seasons.
- Prediction ranges assume forecast errors do not grow with the horizon, so they are optimistic for later months.
- The backtest covers only 24 months; the difference between 2.11 and 2.31 is not statistically tested.
- Monthly means of ERA5 reanalysis are not station measurements.
