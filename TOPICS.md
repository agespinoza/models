# Topics tracker

Source of truth for which daily model was done on which day. A topic is never repeated.

## Done

| Date       | Topic               | File                                       | Summary                                              | Data      | Docs |
|------------|---------------------|--------------------------------------------|------------------------------------------------------|-----------|------|
| 2026-12-21 | k-nearest-neighbors | `models/2026-12-21-k-nearest-neighbors.py` | Identify penguin species by k nearest neighbors      | Palmer Penguins (vega-datasets) | [doc](docs/2026-12-21-k-nearest-neighbors.md) |
| 2026-12-22 | ab-test             | `models/2026-12-22-ab-test.py`             | Did job training raise employment? A/B z-test | NSW job-training experiment (causaldata/Rdatasets) | [doc](docs/2026-12-22-ab-test.md) |
| 2026-12-23 | monte-carlo-pi      | `models/2026-12-23-monte-carlo-pi.py`      | Estimate pi and country areas with random darts | Natural Earth 110m countries | [doc](docs/2026-12-23-monte-carlo-pi.md) |
| 2026-12-24 | decision-stump      | `models/2026-12-24-decision-stump.py`      | Best one-measurement rule to flag tumors | Breast Cancer Wisconsin Diagnostic (UCI) | [doc](docs/2026-12-24-decision-stump.md) |
| 2026-12-25 | kde                 | `models/2026-12-25-kde.py`                 | Old Faithful: do waits have two typical values? | Old Faithful geyser (Rdatasets) | [doc](docs/2026-12-25-kde.md) |
| 2026-12-26 | naive-bayes         | `models/2026-12-26-naive-bayes.py`         | Poisonous or edible? Naive Bayes on mushroom traits | Mushroom (UCI) | [doc](docs/2026-12-26-naive-bayes.md) |
| 2026-12-27 | k-means             | `models/2026-12-27-k-means.py`             | Group countries by development indicators | World Bank WDI | [doc](docs/2026-12-27-k-means.md) |
| 2026-12-28 | moving-average      | `models/2026-12-28-moving-average.py`      | Is the euro trending up or down vs the dollar? | ECB rates via Frankfurter | [doc](docs/2026-12-28-moving-average.md) |
| 2026-12-29 | linear-regression   | `models/2026-12-29-linear-regression.py`   | How much mpg does extra car weight cost? | Auto MPG (UCI via vega-datasets) | [doc](docs/2026-12-29-linear-regression.md) |
| 2026-12-30 | exponential-smoothing | `models/2026-12-30-exponential-smoothing.py` | Forecast Berlin monthly temperature (Holt-Winters) | Open-Meteo archive (ERA5) | [doc](docs/2026-12-30-exponential-smoothing.md) |
| 2026-12-31 | markov-chain        | `models/2026-12-31-markov-chain.py`        | London rain: tomorrow's weather from today's | Open-Meteo archive (ERA5) | [doc](docs/2026-12-31-markov-chain.md) |
| 2027-01-01 | logistic-regression | `models/2027-01-01-logistic-regression.py` | Which health signals predict diabetes? Odds ratios | Pima diabetes (NIDDK via MASS/Rdatasets) | [doc](docs/2027-01-01-logistic-regression.md) |

## Pending ideas (pick one at random each day, then move it to Done)

- pca
- bootstrap-ci
- arima-lite
- zscore-outliers
