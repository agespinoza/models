"""Daily model 2026-12-24: Decision stump (pure Python, no dependencies).

Real question: if a lab could check only ONE measurement of a breast-mass cell sample,
which measurement and which cut-off best separate malignant from benign tumors?
Data: Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository (CC BY 4.0),
saved in data/2026-12-24-decision-stump.csv (10 "mean" features per cell nuclei image).
Run: python3 models/2026-12-24-decision-stump.py
Own data: python3 models/2026-12-24-decision-stump.py --csv my.csv --label-col outcome
--positive yes   (every other column must be numeric; use --features a,b to pick columns).
"""

import argparse
import csv
import os
import random

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                           "2026-12-24-decision-stump.csv")


def load_csv(path, label_col, features=None):
    """Read a CSV into (rows, labels, feature_names); rows with blanks are skipped."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        feats = features or [c for c in reader.fieldnames if c != label_col]
        rows, labels = [], []
        for row in reader:
            try:
                rows.append([float(row[c]) for c in feats])
                labels.append(row[label_col])
            except (ValueError, TypeError, KeyError):
                continue
    return rows, labels, feats


def train_test_split(rows, labels, test_fraction=0.25, seed=42):
    """Shuffle deterministically and split into (train_rows, train_y, test_rows, test_y)."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_test = int(len(idx) * test_fraction)
    te, tr = idx[:n_test], idx[n_test:]
    return ([rows[i] for i in tr], [labels[i] for i in tr],
            [rows[i] for i in te], [labels[i] for i in te])


def best_threshold(values, is_pos):
    """Best single cut on one feature.

    Returns (accuracy, threshold, direction) where direction '>' means "positive if
    value > threshold" and '<=' means "positive if value <= threshold". Scans every
    midpoint between consecutive distinct sorted values in one pass.
    """
    pairs = sorted(zip(values, is_pos))
    n = len(pairs)
    total_pos = sum(p for _, p in pairs)
    best = (-1.0, None, ">")
    pos_below = neg_below = 0
    for i in range(n - 1):
        pos_below += pairs[i][1]
        neg_below += 1 - pairs[i][1]
        if pairs[i][0] == pairs[i + 1][0]:
            continue
        thr = (pairs[i][0] + pairs[i + 1][0]) / 2
        acc_up = ((total_pos - pos_below) + neg_below) / n  # positive above the cut
        acc_down = (pos_below + (n - total_pos - neg_below)) / n  # positive below the cut
        for acc, d in ((acc_up, ">"), (acc_down, "<=")):
            if acc > best[0]:
                best = (acc, thr, d)
    return best


def fit_stump(rows, labels, positive, features):
    """Fit the best one-feature, one-threshold rule.

    Returns a dict with feature index/name, threshold, direction and training accuracy.
    """
    is_pos = [1 if y == positive else 0 for y in labels]
    ranking = []
    for j, name in enumerate(features):
        acc, thr, d = best_threshold([r[j] for r in rows], is_pos)
        ranking.append({"index": j, "feature": name, "threshold": thr, "direction": d,
                        "train_accuracy": acc})
    ranking.sort(key=lambda r: (-r["train_accuracy"], r["index"]))
    return {**ranking[0], "ranking": ranking}


def predict(stump, row, positive, negative):
    """Apply a fitted stump to one row."""
    v = row[stump["index"]]
    hit = v > stump["threshold"] if stump["direction"] == ">" else v <= stump["threshold"]
    return positive if hit else negative


def evaluate(stump, rows, labels, positive, negative):
    """Return (accuracy, tp, fp, fn, tn) for the stump on a dataset."""
    tp = fp = fn = tn = 0
    for r, y in zip(rows, labels):
        p = predict(stump, r, positive, negative) == positive
        if y == positive:
            tp += p
            fn += not p
        else:
            fp += p
            tn += not p
    return (tp + tn) / len(rows), tp, fp, fn, tn


def main():
    ap = argparse.ArgumentParser(description="Decision stump: best single-feature rule.")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="input CSV (default: bundled snapshot)")
    ap.add_argument("--label-col", default="diagnosis", help="binary label column")
    ap.add_argument("--positive", default="malignant", help="label value treated as positive")
    ap.add_argument("--features", default=None, help="comma-separated numeric columns")
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    feats = a.features.split(",") if a.features else None
    rows, labels, feats = load_csv(a.csv, a.label_col, feats)
    classes = sorted(set(labels))
    if len(classes) != 2 or a.positive not in classes:
        raise SystemExit(f"Need exactly 2 classes including --positive={a.positive!r}; "
                         f"found {classes}")
    pos = a.positive
    neg = [c for c in classes if c != pos][0]

    tr_x, tr_y, te_x, te_y = train_test_split(rows, labels, a.test_fraction, a.seed)
    stump = fit_stump(tr_x, tr_y, pos, feats)
    base = max(te_y.count(pos), te_y.count(neg)) / len(te_y)
    acc, tp, fp, fn, tn = evaluate(stump, te_x, te_y, pos, neg)

    print(f"Question: which single measurement best separates '{pos}' from '{neg}'?")
    print(f"rows={len(rows)} train={len(tr_x)} test={len(te_x)} "
          f"{pos}={labels.count(pos)} {neg}={labels.count(neg)}\n")
    print(f"{'feature':<28}{'cut-off':>10}  rule{'':<4}{'train-acc':>9}")
    for r in stump["ranking"]:
        print(f"{r['feature']:<28}{r['threshold']:>10.4g}  {pos} if {r['direction']:<2}"
              f"{r['train_accuracy'] * 100:>8.1f}%")
    print(f"\nBest stump: predict '{pos}' if {stump['feature']} {stump['direction']} "
          f"{stump['threshold']:.4g}, else '{neg}'")
    print(f"Majority-class baseline on test set: {base * 100:.1f}%")
    print(f"Stump accuracy on test set:          {acc * 100:.1f}%\n")
    print(f"Test confusion (rows=true, columns=predicted):")
    print(f"{'':<12}{pos:>12}{neg:>12}")
    print(f"{pos:<12}{tp:>12}{fn:>12}")
    print(f"{neg:<12}{fp:>12}{tn:>12}")
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    print(f"\nAnswer: one rule on '{stump['feature']}' classifies {acc * 100:.1f}% of "
          f"{len(te_x)} unseen cases correctly ({(acc - base) * 100:+.1f} points vs "
          f"always guessing '{neg if base == te_y.count(neg) / len(te_y) else pos}').")
    print(f"It catches {sens * 100:.1f}% of '{pos}' cases and clears {spec * 100:.1f}% "
          f"of '{neg}' cases.")


if __name__ == "__main__":
    main()
