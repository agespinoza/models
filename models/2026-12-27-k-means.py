#!/usr/bin/env python3
"""Daily model 2026-12-27: k-means clustering (pure Python, no dependencies).

Real question: which groups of countries share a similar level of development,
judged jointly by life expectancy, income per person, fertility and infant
mortality? k-means finds k groups by repeatedly assigning each row to the
nearest centroid and moving each centroid to the mean of its group.

Data: World Bank World Development Indicators for 2019 (188 countries), snapshot
in data/2026-12-27-k-means.csv.

Run:
    python3 models/2026-12-27-k-means.py
    python3 models/2026-12-27-k-means.py --csv my.csv --label name \\
        --columns income,age,visits --log income --k 3  (--k 0 picks k automatically)
"""

import argparse
import csv
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-27-k-means.csv")
DEFAULT_COLUMNS = "life_expectancy,gdp_per_capita_ppp,fertility_rate,infant_mortality"


def standardize(rows):
    """Z-score each column so every feature has mean 0 and sd 1. Returns (scaled, means, sds)."""
    n, d = len(rows), len(rows[0])
    means = [sum(r[j] for r in rows) / n for j in range(d)]
    sds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / n) or 1.0 for j in range(d)]
    return [[(r[j] - means[j]) / sds[j] for j in range(d)] for r in rows], means, sds


def sq_dist(a, b):
    """Squared Euclidean distance between two points."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


def init_plus_plus(points, k, rng):
    """k-means++ seeding: spread the first centroids apart, favoring far-away points."""
    centroids = [list(rng.choice(points))]
    while len(centroids) < k:
        d2 = [min(sq_dist(p, c) for c in centroids) for p in points]
        r, acc = rng.random() * sum(d2), 0.0
        for p, w in zip(points, d2):
            acc += w
            if acc >= r:
                centroids.append(list(p))
                break
    return centroids


def kmeans(points, k, seed=0, restarts=10, max_iter=100):
    """Lloyd's algorithm with k-means++ seeding; keeps the best of several restarts.

    Returns (labels, centroids, inertia) where inertia is the sum of squared
    distances of points to their centroid (lower is tighter).
    """
    rng = random.Random(seed)
    best = None
    for _ in range(restarts):
        cents = init_plus_plus(points, k, rng)
        labels = [-1] * len(points)
        for _ in range(max_iter):
            new = [min(range(k), key=lambda c: sq_dist(p, cents[c])) for p in points]
            if new == labels:
                break
            labels = new
            for c in range(k):
                members = [p for p, l in zip(points, labels) if l == c]
                if members:
                    cents[c] = [sum(m[j] for m in members) / len(members) for j in range(len(points[0]))]
        inertia = sum(sq_dist(p, cents[l]) for p, l in zip(points, labels))
        if best is None or inertia < best[2]:
            best = (labels, [list(c) for c in cents], inertia)
    return best


def silhouette(points, labels):
    """Mean silhouette score in [-1, 1]; near 1 means well separated clusters."""
    ks = sorted(set(labels))
    groups = {c: [p for p, l in zip(points, labels) if l == c] for c in ks}
    total = 0.0
    for p, l in zip(points, labels):
        own = groups[l]
        if len(own) < 2:
            continue
        a = sum(math.sqrt(sq_dist(p, q)) for q in own) / (len(own) - 1)
        b = min(sum(math.sqrt(sq_dist(p, q)) for q in groups[c]) / len(groups[c]) for c in ks if c != l)
        total += (b - a) / max(a, b)
    return total / len(points)


def load_csv(path, label, columns, log_columns=()):
    """Read labels and numeric columns; rows with missing values are skipped.

    Columns in `log_columns` are log10-transformed (good for skewed money data).
    """
    names, rows = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            try:
                vals = [float(rec[c]) for c in columns]
                vals = [math.log10(v) if c in log_columns else v for c, v in zip(columns, vals)]
            except (ValueError, KeyError):
                continue
            names.append(rec[label])
            rows.append(vals)
    return names, rows


def describe(raw, labels, k, columns, log_columns):
    """Per-cluster size and mean of each original (unscaled) column, ordered by first column."""
    out = []
    for c in range(k):
        members = [r for r, l in zip(raw, labels) if l == c]
        if not members:
            continue
        means = [sum(m[j] for m in members) / len(members) for j in range(len(columns))]
        means = [10 ** v if columns[j] in log_columns else v for j, v in enumerate(means)]
        out.append((c, len(members), means))
    out.sort(key=lambda t: t[2][0])
    return out


def main():
    ap = argparse.ArgumentParser(description="k-means clustering of rows described by numeric columns.")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="CSV file (default: World Bank 2019 snapshot)")
    ap.add_argument("--label", default="country", help="column naming each row")
    ap.add_argument("--columns", default=DEFAULT_COLUMNS, help="comma-separated numeric columns")
    ap.add_argument("--log", default="gdp_per_capita_ppp",
                    help="comma-separated columns to log10-transform ('' for none)")
    ap.add_argument("--k", type=int, default=4, help="number of clusters (0 = pick best silhouette in 2..7)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=6, help="example members listed per cluster")
    args = ap.parse_args()

    columns = [c.strip() for c in args.columns.split(",") if c.strip()]
    log_cols = {c.strip() for c in args.log.split(",") if c.strip()}
    names, raw = load_csv(args.csv, args.label, columns, log_cols)
    if len(raw) < 4:
        raise SystemExit("Not enough valid rows (need at least 4).")
    pts, _, _ = standardize(raw)

    print(f"Question: which groups of '{args.label}' rows look alike on {', '.join(columns)}?")
    print(f"n={len(raw)} rows; features standardized" + (f"; log10 applied to {', '.join(sorted(log_cols))}" if log_cols else ""))
    print("\nChoosing k (inertia = within-cluster squared distance, lower is tighter):")
    print("  k   inertia  silhouette")
    scores = {}
    for k in range(2, min(7, len(raw) - 1) + 1):
        labels, _, inertia = kmeans(pts, k, args.seed)
        scores[k] = silhouette(pts, labels)
        print(f"  {k}  {inertia:8.1f}  {scores[k]:9.3f}")
    k = args.k or max(scores, key=scores.get)
    labels, cents, inertia = kmeans(pts, k, args.seed)
    sil = silhouette(pts, labels)
    how = "chosen by best silhouette" if not args.k else "set by --k"
    print(f"\nUsing k={k} ({how}); silhouette={sil:.3f}")

    print("\nClusters (ordered by first column; means in original units):")
    for rank, (c, size, means) in enumerate(describe(raw, labels, k, columns, log_cols), 1):
        stats = ", ".join(f"{col}={m:,.1f}" for col, m in zip(columns, means))
        print(f"\n  Cluster {rank}: {size} rows ({100 * size / len(raw):.0f}%)\n    {stats}")
        members = sorted(n for n, l in zip(names, labels) if l == c)
        shown = members[: args.show]
        print("    e.g. " + ", ".join(shown) + (f", ... (+{len(members) - len(shown)})" if len(members) > len(shown) else ""))

    quality = "strong" if sil > 0.5 else "reasonable" if sil > 0.25 else "weak"
    print(f"\nAnswer: the rows fall into {k} groups with {quality} separation (silhouette {sil:.2f}).")
    print("  Groups are a convenient partition of a continuum, not sharp natural classes, unless the silhouette is high.")


if __name__ == "__main__":
    main()
