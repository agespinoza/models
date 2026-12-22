"""Daily model 2026-12-21: k-Nearest Neighbors classifier (pure Python, no dependencies).

Real question: can a field biologist identify a penguin's species (Adelie, Chinstrap,
Gentoo) from four quick body measurements, and how many neighbors (k) work best?
Data: Palmer Penguins (Gorman, Williams & Fraser 2014; CC0) via vega-datasets, saved in
data/2026-12-21-k-nearest-neighbors.csv.
Run: python3 models/2026-12-21-k-nearest-neighbors.py
Own data: python3 models/2026-12-21-k-nearest-neighbors.py --csv my.csv --label-col class
(every other column must be numeric; use --features a,b,c to pick columns).
"""

import argparse
import csv
import math
import os
import random
from collections import Counter

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                           "2026-12-21-k-nearest-neighbors.csv")


def load_csv(path, label_col, features=None):
    """Read a CSV into a list of (feature_tuple, label); rows with blanks are skipped."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        feats = features or [c for c in reader.fieldnames if c != label_col]
        data = []
        for row in reader:
            try:
                data.append((tuple(float(row[c]) for c in feats), row[label_col]))
            except (ValueError, TypeError, KeyError):
                continue
    return data, feats


def train_test_split(data, test_fraction=0.25, seed=42):
    """Shuffle deterministically and split into (train, test)."""
    items = list(data)
    random.Random(seed).shuffle(items)
    n_test = int(len(items) * test_fraction)
    return items[n_test:], items[:n_test]


def fit_scaler(points):
    """Return per-feature (mean, std) so features share one scale in the distance."""
    cols = list(zip(*points))
    means = [sum(c) / len(c) for c in cols]
    stds = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) or 1.0 for c, m in zip(cols, means)]
    return means, stds


def scale(x, scaler):
    """Standardize one point with a scaler from fit_scaler."""
    means, stds = scaler
    return tuple((v - m) / s for v, m, s in zip(x, means, stds))


def knn_predict(train, query, k):
    """Majority vote among the k nearest train points; ties go to the closest neighbor."""
    nearest = sorted(train, key=lambda p: math.dist(p[0], query))[:k]
    counts = Counter(label for _, label in nearest)
    top = max(counts.values())
    for _, label in nearest:
        if counts[label] == top:
            return label


def accuracy(train, test, k):
    """Fraction of test points classified correctly."""
    hits = sum(knn_predict(train, x, k) == y for x, y in test)
    return hits / len(test)


def loo_accuracy(points, k):
    """Leave-one-out accuracy: classify each point using all the others."""
    hits = 0
    for i, (x, y) in enumerate(points):
        rest = points[:i] + points[i + 1:]
        hits += knn_predict(rest, x, k) == y
    return hits / len(points)


def confusion(train, test, k):
    """Counter of (true, predicted) pairs on the test set."""
    return Counter((y, knn_predict(train, x, k)) for x, y in test)


def main():
    ap = argparse.ArgumentParser(description="k-NN classifier with k selection.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--label-col", default="species")
    ap.add_argument("--features", help="comma-separated numeric columns (default: all others)")
    ap.add_argument("--ks", default="1,3,5,7,9,15,25", help="candidate k values")
    args = ap.parse_args()

    feats = args.features.split(",") if args.features else None
    data, feats = load_csv(args.csv, args.label_col, feats)
    raw_train, raw_test = train_test_split(data)
    scaler = fit_scaler([x for x, _ in raw_train])
    train = [(scale(x, scaler), y) for x, y in raw_train]
    test = [(scale(x, scaler), y) for x, y in raw_test]

    print(f"Question: can we identify '{args.label_col}' from {', '.join(feats)}?")
    print(f"rows={len(data)} train={len(train)} test={len(test)} "
          f"classes={dict(sorted(Counter(y for _, y in data).items()))}\n")

    ks = [int(k) for k in args.ks.split(",")]
    print("k   test-acc  leave-one-out-acc (train only)")
    scores = {}
    for k in ks:
        scores[k] = loo_accuracy(train, k)
        print(f"{k:<3} {accuracy(train, test, k):7.1%}  {scores[k]:7.1%}")
    best = max(ks, key=lambda k: (scores[k], -k))
    print(f"\nBest k by leave-one-out on the training set: k={best}")

    base = accuracy(raw_train, raw_test, best)
    print(f"Without standardizing (k={best}): {base:.1%} test accuracy")

    print(f"\nConfusion on test set (k={best}), rows=true, columns=predicted:")
    labels = sorted({y for _, y in data})
    conf = confusion(train, test, best)
    print(" " * 12 + "".join(f"{l[:10]:>11}" for l in labels))
    for t in labels:
        print(f"{t[:11]:<12}" + "".join(f"{conf[(t, p)]:>11}" for p in labels))

    acc = accuracy(train, test, best)
    print(f"\nAnswer: with k={best}, {acc:.1%} of {len(test)} unseen animals are classified correctly.")
    wrong = [t for t in labels if any(conf[(t, p)] for p in labels if p != t)]
    if wrong:
        print("Classes with some mistakes: " + ", ".join(wrong))
    else:
        print("No test mistakes in any class.")


if __name__ == "__main__":
    main()
