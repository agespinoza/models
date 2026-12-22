"""Daily model 2026-12-22 (#2): Kernel Density Estimation (pure Python, no dependencies).

Idea: estimate a smooth probability density from samples by placing a small Gaussian
"bump" on every observation and averaging them. The bandwidth controls smoothness.
Dataset: synthetic customer ages from two groups (young and mature), i.e. bimodal data.
Run: python3 models/2026-12-22-kde.py
"""

import math
import random
import statistics

random.seed(11)


def make_data(n=300):
    ages = [random.gauss(27, 4) for _ in range(n // 2)]
    ages += [random.gauss(52, 6) for _ in range(n // 2)]
    return ages


def gaussian_kernel(u):
    return math.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)


def kde(data, x, bandwidth):
    return sum(gaussian_kernel((x - xi) / bandwidth) for xi in data) / (len(data) * bandwidth)


def silverman_bandwidth(data):
    """Rule of thumb; uses the robust spread (IQR) so it handles two-group data reasonably."""
    n = len(data)
    q1, _, q3 = statistics.quantiles(data, n=4)
    spread = min(statistics.stdev(data), (q3 - q1) / 1.34)
    return 0.9 * spread * n ** (-1 / 5)


def local_maxima(xs, ys):
    return [xs[i] for i in range(1, len(ys) - 1) if ys[i - 1] < ys[i] > ys[i + 1]]


def ascii_plot(xs, ys, width=50):
    top = max(ys)
    for x, y in zip(xs, ys):
        if x % 5 == 0:
            print(f"{x:5.0f} | {'#' * round(width * y / top)}")


def main():
    data = make_data()
    xs = [x / 2 for x in range(2 * 10, 2 * 80)]
    h_rule = silverman_bandwidth(data)

    print(f"n={len(data)} mean={statistics.fmean(data):.1f} std={statistics.stdev(data):.1f}")
    print("bandwidth       peaks (age)")
    for name, h in (("too small 0.8", 0.8), (f"silverman {h_rule:.1f}", h_rule), ("too large 9.0", 9.0)):
        ys = [kde(data, x, h) for x in xs]
        peaks = ", ".join(f"{p:.0f}" for p in local_maxima(xs, ys))
        print(f"{name:<15} {peaks}")

    print("\nDensity with silverman bandwidth:")
    ascii_plot(xs, [kde(data, x, h_rule) for x in xs])


if __name__ == "__main__":
    main()
