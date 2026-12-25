#!/usr/bin/env python3
"""Daily model 2026-12-25: Kernel density estimation (pure Python, no dependencies).

Real question: how long do you wait between Old Faithful eruptions, and is there
one typical wait or several? A mean alone hides that the waits form two groups.
A kernel density estimate (KDE) shows the shape of the distribution, its modes
(typical values) and the valley between them.

Data: Old Faithful geyser waiting times in minutes (272 eruptions), snapshot in
data/2026-12-25-kde.csv (R datasets 'faithful', Azzalini & Bowman 1990).

Run:
    python3 models/2026-12-25-kde.py
    python3 models/2026-12-25-kde.py --csv my.csv --column price --unit EUR
"""

import argparse
import csv
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-25-kde.csv")


def gaussian_kde(data, x, bandwidth):
    """Density of the Gaussian kernel estimate built from `data`, evaluated at x."""
    c = 1.0 / (len(data) * bandwidth * math.sqrt(2 * math.pi))
    return c * sum(math.exp(-0.5 * ((x - d) / bandwidth) ** 2) for d in data)


def silverman_bandwidth(data):
    """Silverman's rule of thumb: 0.9 * min(sd, IQR/1.34) * n^(-1/5)."""
    q = statistics.quantiles(data, n=4)
    spread = min(statistics.stdev(data), (q[2] - q[0]) / 1.34)
    return 0.9 * spread * len(data) ** -0.2


def density_grid(data, bandwidth, points=400, pad=3.0):
    """Return (xs, ys) of the KDE on an even grid covering the data +- pad*bandwidth."""
    lo, hi = min(data) - pad * bandwidth, max(data) + pad * bandwidth
    xs = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
    return xs, [gaussian_kde(data, x, bandwidth) for x in xs]


def find_modes(xs, ys):
    """Local maxima (modes) and minima (valleys) of a gridded density as (x, y) lists."""
    modes, valleys = [], []
    for i in range(1, len(xs) - 1):
        if ys[i] > ys[i - 1] and ys[i] >= ys[i + 1]:
            modes.append((xs[i], ys[i]))
        elif ys[i] < ys[i - 1] and ys[i] <= ys[i + 1]:
            valleys.append((xs[i], ys[i]))
    return modes, valleys


def area_between(xs, ys, a, b):
    """Probability mass of the gridded density between a and b (trapezoid rule)."""
    total = 0.0
    for i in range(1, len(xs)):
        if xs[i - 1] >= a and xs[i] <= b:
            total += (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]) / 2
    return total


def modes_by_bandwidth(data, base, factors=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    """Number of modes for several bandwidths (multiples of `base`)."""
    out = []
    for f in factors:
        xs, ys = density_grid(data, base * f)
        out.append((f, base * f, len(find_modes(xs, ys)[0])))
    return out


def text_plot(xs, ys, rows=12, cols=64):
    """Small ASCII plot of the density."""
    step = max(1, len(xs) // cols)
    px, py = xs[::step], ys[::step]
    top = max(py)
    lines = []
    for r in range(rows, 0, -1):
        lines.append("".join("#" if y / top * rows >= r - 0.5 else " " for y in py))
    lines.append("-" * len(px))
    lines.append(f"{px[0]:<{len(px) // 2}.0f}{px[-1]:>{len(px) - len(px) // 2}.0f}")
    return "\n".join(lines)


def load_column(path, column):
    """Read one numeric column from a CSV, skipping blank or non-numeric cells."""
    values = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                values.append(float(row[column]))
            except (ValueError, KeyError, TypeError):
                continue
    return values


def main():
    ap = argparse.ArgumentParser(description="Kernel density estimate and mode finder.")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="CSV file (default: snapshot in data/)")
    ap.add_argument("--column", default="waiting", help="numeric column to analyze")
    ap.add_argument("--unit", default="min", help="unit label for printing")
    ap.add_argument("--bandwidth", type=float, default=None, help="kernel bandwidth (default: Silverman)")
    args = ap.parse_args()

    data = load_column(args.csv, args.column)
    if len(data) < 5:
        raise SystemExit("Need at least 5 numeric values in column %r." % args.column)
    u = args.unit
    h = args.bandwidth or silverman_bandwidth(data)
    xs, ys = density_grid(data, h)
    modes, valleys = find_modes(xs, ys)

    print(f"Question: how is '{args.column}' distributed - one typical value or several?")
    print(f"n={len(data)} mean={statistics.mean(data):.1f} median={statistics.median(data):.1f} "
          f"min={min(data):.1f} max={max(data):.1f} {u}; bandwidth={h:.2f}\n")
    print(text_plot(xs, ys))
    print(f"\nModes found: {len(modes)}")
    for x, y in modes:
        print(f"  peak at {x:.1f} {u} (density {y:.4f})")
    for x, y in valleys:
        print(f"  valley at {x:.1f} {u} (density {y:.4f})")

    print("\nStability of the mode count across bandwidths:")
    for f, bw, k in modes_by_bandwidth(data, h):
        print(f"  bandwidth {bw:5.2f} (x{f:<4}) -> {k} mode(s)")

    print()
    if len(modes) >= 2 and valleys:
        cut = valleys[0][0]
        low = [d for d in data if d < cut]
        high = [d for d in data if d >= cut]
        print(f"Answer: the data has {len(modes)} typical values, split by a valley near {cut:.1f} {u}.")
        print(f"  Below it: {len(low)} cases ({len(low) / len(data):.0%}), centered at {statistics.mean(low):.1f} {u}.")
        print(f"  Above it: {len(high)} cases ({len(high) / len(data):.0%}), centered at {statistics.mean(high):.1f} {u}.")
        mean_dens = gaussian_kde(data, statistics.mean(data), h)
        print(f"  The mean ({statistics.mean(data):.1f} {u}) sits in the thin middle: its density is "
              f"{mean_dens / max(y for _, y in modes):.0%} of the tallest peak, so it is a poor 'typical' value.")
    else:
        print(f"Answer: a single typical value near {modes[0][0]:.1f} {u}; the mean is a fair summary.")


if __name__ == "__main__":
    main()
