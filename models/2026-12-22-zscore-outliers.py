"""Daily model 2026-12-22: Z-score outlier detection (pure Python, no dependencies).

Idea: a value is suspicious if it lies many standard deviations away from the mean.
A robust variant (modified z-score using median and MAD) is compared, because extreme
outliers inflate the mean/std and can hide themselves.
Dataset: synthetic daily website response times (ms) with a few injected spikes.
Run: python3 models/2026-12-22-zscore-outliers.py
"""

import random
import statistics

random.seed(7)


def make_data(n=200):
    """Normal traffic around 120 ms plus a handful of injected slow responses."""
    values = [random.gauss(120, 12) for _ in range(n)]
    spikes = {15: 400, 60: 650, 61: 700, 130: 35, 170: 900}
    for i, v in spikes.items():
        values[i] = v
    return values, set(spikes)


def zscores(values):
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) or 1.0
    return [(v - mean) / std for v in values]


def modified_zscores(values):
    """0.6745 makes MAD comparable to the standard deviation for normal data."""
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values) or 1.0
    return [0.6745 * (v - med) / mad for v in values]


def flag(scores, threshold):
    return {i for i, s in enumerate(scores) if abs(s) > threshold}


def report(name, found, truth):
    tp = len(found & truth)
    precision = tp / len(found) if found else 0.0
    recall = tp / len(truth)
    print(f"{name:<16} flagged={len(found):<3} precision={precision:.0%} recall={recall:.0%}")


def main():
    values, truth = make_data()
    print(f"n={len(values)} injected outliers={len(truth)}")
    report("z-score > 3", flag(zscores(values), 3.0), truth)
    report("z-score > 2", flag(zscores(values), 2.0), truth)
    report("modified z > 3.5", flag(modified_zscores(values), 3.5), truth)


if __name__ == "__main__":
    main()
