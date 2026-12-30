"""Daily model 2026-12-30: Exponential smoothing / Holt-Winters (pure Python, no dependencies).

Real question: what will the average monthly temperature in Berlin be over the
next 12 months, and is a Holt-Winters forecast better than simply repeating
last year's values (seasonal naive)?

Data: Open-Meteo Historical Weather API (https://open-meteo.com), daily mean
temperature for Berlin averaged by month, snapshot in
data/2026-12-30-exponential-smoothing.csv (columns: month, mean_temp_c, days).

Run:
    python3 models/2026-12-30-exponential-smoothing.py
    python3 models/2026-12-30-exponential-smoothing.py --csv my.csv --value-col sales --period 12 --horizon 6
"""

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-30-exponential-smoothing.csv")


def simple_smoothing(values, alpha):
    """Simple exponential smoothing; returns the smoothed level after each point."""
    level = values[0]
    out = [level]
    for v in values[1:]:
        level = alpha * v + (1 - alpha) * level
        out.append(level)
    return out


def holt_winters(values, period, alpha, beta, gamma):
    """Additive Holt-Winters. Returns (state, one_step_errors).

    state = (level, trend, seasonal list). Needs at least 2 full periods.
    Initial level/trend/seasonals come from the first two periods.
    """
    if len(values) < 2 * period:
        raise ValueError("need at least two full seasonal periods")
    m1 = sum(values[:period]) / period
    m2 = sum(values[period:2 * period]) / period
    level = m1
    trend = (m2 - m1) / period
    seasonal = [values[i] - m1 for i in range(period)]
    errors = []
    for t in range(period, len(values)):
        s = seasonal[t % period]
        pred = level + trend + s
        errors.append(values[t] - pred)
        prev_level = level
        level = alpha * (values[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        seasonal[t % period] = gamma * (values[t] - level) + (1 - gamma) * s
    return (level, trend, seasonal), errors


def forecast(state, n_obs, period, horizon):
    """Forecast `horizon` steps after a series of length n_obs."""
    level, trend, seasonal = state
    return [level + (h + 1) * trend + seasonal[(n_obs + h) % period] for h in range(horizon)]


def fit_parameters(values, period, grid=None):
    """Grid-search alpha, beta, gamma minimising one-step squared error."""
    grid = grid or [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    best = None
    for a in grid:
        for b in (0.0, 0.01, 0.05, 0.1, 0.2):
            for g in grid:
                _, errs = holt_winters(values, period, a, b, g)
                sse = sum(e * e for e in errs)
                if best is None or sse < best[0]:
                    best = (sse, a, b, g)
    return best[1], best[2], best[3]


def seasonal_naive(values, period, horizon):
    """Repeat the last full period."""
    n = len(values)
    return [values[n - period + (h % period)] for h in range(horizon)]


def rmse(actual, predicted):
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def next_months(label, horizon):
    """Next `horizon` labels after a 'YYYY-MM' label."""
    y, m = int(label[:4]), int(label[5:7])
    out = []
    for _ in range(horizon):
        m += 1
        if m > 12:
            y, m = y + 1, 1
        out.append("%04d-%02d" % (y, m))
    return out


def load_series(path, label_col, value_col):
    labels, values = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                v = float(row[value_col])
            except (ValueError, KeyError):
                continue
            labels.append(row[label_col])
            values.append(v)
    return labels, values


def main():
    p = argparse.ArgumentParser(description="Holt-Winters exponential smoothing forecast.")
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--label-col", default="month")
    p.add_argument("--value-col", default="mean_temp_c")
    p.add_argument("--period", type=int, default=12, help="season length in observations")
    p.add_argument("--horizon", type=int, default=12, help="steps to forecast")
    p.add_argument("--holdout", type=int, default=24, help="observations held out for the backtest")
    args = p.parse_args()

    labels, values = load_series(args.csv, args.label_col, args.value_col)
    n, per = len(values), args.period
    if n - args.holdout < 2 * per:
        raise SystemExit("not enough data for this period/holdout")

    print("Question: how will '%s' evolve over the next %d steps, and does Holt-Winters beat repeating last season?"
          % (args.value_col, args.horizon))
    print("n=%d observations, %s to %s, season length %d" % (n, labels[0], labels[-1], per))

    train, test = values[:-args.holdout], values[-args.holdout:]
    a, b, g = fit_parameters(train, per)
    state, _ = holt_winters(train, per, a, b, g)
    hw_pred = forecast(state, len(train), per, args.holdout)
    sn_pred = [values[len(train) - per + (h % per)] for h in range(args.holdout)]
    print("\nBacktest on the last %d observations (parameters fitted on earlier data only):" % args.holdout)
    print("  alpha=%.2f beta=%.2f gamma=%.2f" % (a, b, g))
    hw_err, sn_err = rmse(test, hw_pred), rmse(test, sn_pred)
    print("  Holt-Winters RMSE:   %.2f" % hw_err)
    print("  Seasonal naive RMSE: %.2f" % sn_err)

    a, b, g = fit_parameters(values, per)
    state, errs = holt_winters(values, per, a, b, g)
    sigma = math.sqrt(sum(e * e for e in errs) / len(errs))
    fc = forecast(state, n, per, args.horizon)
    try:
        names = next_months(labels[-1], args.horizon)
    except ValueError:
        names = ["+%d" % (h + 1) for h in range(args.horizon)]
    print("\nRefit on all data: alpha=%.2f beta=%.2f gamma=%.2f, one-step error sd=%.2f" % (a, b, g, sigma))
    print("Forecast (approx. 80%% range = +/-%.2f):" % (1.28 * sigma))
    for name, f in zip(names, fc):
        print("  %s  %6.2f   [%.2f, %.2f]" % (name, f, f - 1.28 * sigma, f + 1.28 * sigma))

    winner = "Holt-Winters" if hw_err < sn_err else "the seasonal naive rule"
    print("\nAnswer: forecast peaks at %.2f (%s) and bottoms at %.2f (%s)."
          % (max(fc), names[fc.index(max(fc))], min(fc), names[fc.index(min(fc))]))
    print("  On the backtest %s was more accurate (%.2f vs %.2f RMSE)." % (winner, min(hw_err, sn_err), max(hw_err, sn_err)))
    print("  Trend per step: %+.4f. Ranges are rough and assume similar error size ahead." % state[1])


if __name__ == "__main__":
    main()
