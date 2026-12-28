"""Daily model 2026-12-28: Moving-average crossover (pure Python, no dependencies).

Real question: is the euro currently in a short-term uptrend or downtrend against
the US dollar, and when did the trend last change direction? A fast moving
average (default 20 days) is compared with a slow one (default 100 days); when
the fast one crosses the slow one, the trend is said to have flipped.

Data: ECB reference exchange rates via Frankfurter (https://frankfurter.dev),
snapshot in data/2026-12-28-moving-average.csv (columns: date, eur_usd).

Run:
    python3 models/2026-12-28-moving-average.py
    python3 models/2026-12-28-moving-average.py --csv my.csv --date-col day --value-col sales --fast 7 --slow 28
"""

import argparse
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-28-moving-average.csv")


def moving_average(values, window):
    """Trailing simple moving average; entries before a full window are None."""
    if window < 1:
        raise ValueError("window must be >= 1")
    out = [None] * len(values)
    total = 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out[i] = total / window
    return out


def find_crossovers(fast, slow):
    """Return (index, direction) where fast crosses slow; direction is 'up' or 'down'."""
    events = []
    prev = None
    for i, (f, s) in enumerate(zip(fast, slow)):
        if f is None or s is None or f == s:
            continue
        sign = 1 if f > s else -1
        if prev is not None and sign != prev:
            events.append((i, "up" if sign > 0 else "down"))
        prev = sign
    return events


def backtest(values, fast, slow):
    """Compare 'hold while fast > slow' (else cash) with buy-and-hold, on returns.

    The signal at day i is applied to the change from day i to i+1 (no look-ahead).
    Returns (strategy_growth, buy_hold_growth) as multiplicative factors.
    """
    strat = hold = 1.0
    start = None
    for i in range(len(values) - 1):
        if fast[i] is None or slow[i] is None:
            continue
        if start is None:
            start = i
        ratio = values[i + 1] / values[i]
        hold *= ratio
        if fast[i] > slow[i]:
            strat *= ratio
    return strat, hold


def load_csv(path, date_col, value_col):
    dates, values = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                v = float(row[value_col])
            except (ValueError, TypeError):
                continue
            dates.append(row[date_col])
            values.append(v)
    order = sorted(range(len(dates)), key=lambda i: dates[i])
    return [dates[i] for i in order], [values[i] for i in order]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="eur_usd")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=100)
    a = p.parse_args()
    if a.fast >= a.slow:
        p.error("--fast must be smaller than --slow")

    dates, values = load_csv(a.csv, a.date_col, a.value_col)
    if len(values) <= a.slow:
        p.error("need more rows than the slow window")
    fast = moving_average(values, a.fast)
    slow = moving_average(values, a.slow)
    events = find_crossovers(fast, slow)

    print(f"Question: is '{a.value_col}' trending up or down, and when did the trend last flip?")
    print(f"n={len(values)} observations, {dates[0]} to {dates[-1]}")
    print(f"Fast window: {a.fast} obs, slow window: {a.slow} obs\n")

    print(f"Last observation ({dates[-1]}): {values[-1]:.4f}")
    print(f"  {a.fast}-obs average: {fast[-1]:.4f}")
    print(f"  {a.slow}-obs average: {slow[-1]:.4f}")
    gap = (fast[-1] / slow[-1] - 1) * 100
    print(f"  fast vs slow: {gap:+.2f}%\n")

    print(f"Crossovers found: {len(events)}")
    for i, d in events[-6:]:
        print(f"  {dates[i]}  fast crossed {'above' if d == 'up' else 'below'} slow ({values[i]:.4f})")

    state = "uptrend" if fast[-1] > slow[-1] else "downtrend"
    if events:
        i, _ = events[-1]
        since = f"since the crossover on {dates[i]} ({len(values) - 1 - i} observations ago)"
    else:
        since = "with no crossover in the data"
    strat, hold = backtest(values, fast, slow)
    print(f"\nBacktest (hold only while fast > slow): {100 * (strat - 1):+.2f}% "
          f"vs buy-and-hold {100 * (hold - 1):+.2f}%\n")

    print(f"Answer: the series is in a {state} {since}.")
    print("  A crossover is a lagging signal that smooths noise; it does not predict the future.")


if __name__ == "__main__":
    main()
