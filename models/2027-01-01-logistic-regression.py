"""Daily model 2027-01-01: Logistic regression (pure Python, no dependencies).

Real question: which routine health measurements (glucose, BMI, age, ...) raise the
odds that a woman has type 2 diabetes, and how well can a simple screening score
separate diabetic from non-diabetic women it has never seen?

Data: Pima Indian women, National Institute of Diabetes and Digestive and Kidney
Diseases (via R package MASS / Rdatasets), snapshot in
data/2027-01-01-logistic-regression.csv (columns: split, npreg, glu, bp, skin, bmi,
ped, age, diabetes). The `split` column (train/test) is optional.

Run:
    python3 models/2027-01-01-logistic-regression.py
    python3 models/2027-01-01-logistic-regression.py --csv my.csv --target churn --features age,visits
"""

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2027-01-01-logistic-regression.csv")
DEFAULT_FEATURES = "glu,bmi,age,ped,npreg,bp,skin"


def sigmoid(z):
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def standardize(rows):
    """Return (scaled rows, means, standard deviations) column-wise."""
    k = len(rows[0])
    means = [sum(r[j] for r in rows) / len(rows) for j in range(k)]
    sds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / len(rows)) or 1.0 for j in range(k)]
    return [[(r[j] - means[j]) / sds[j] for j in range(k)] for r in rows], means, sds


def fit_logistic(rows, y, l2=1e-4, iters=50):
    """Fit P(y=1) = sigmoid(b0 + b.x) by Newton-Raphson (IRLS) with a tiny ridge.

    rows: list of feature lists (already scaled); y: list of 0/1.
    Returns (beta with intercept first, standard errors).
    """
    k = len(rows[0]) + 1
    x = [[1.0] + list(r) for r in rows]
    beta = [0.0] * k
    for _ in range(iters):
        p = [sigmoid(sum(b * v for b, v in zip(beta, r))) for r in x]
        grad = [sum((yi - pi) * r[j] for r, yi, pi in zip(x, y, p)) - (l2 * beta[j] if j else 0.0)
                for j in range(k)]
        hess = [[sum(pi * (1 - pi) * r[i] * r[j] for r, pi in zip(x, p)) + (l2 if i == j and i else 0.0)
                 for j in range(k)] for i in range(k)]
        step, _inv = solve(hess, grad)
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    p = [sigmoid(sum(b * v for b, v in zip(beta, r))) for r in x]
    hess = [[sum(pi * (1 - pi) * r[i] * r[j] for r, pi in zip(x, p)) for j in range(k)] for i in range(k)]
    _, inv = solve(hess, [0.0] * k)
    return beta, [math.sqrt(inv[i][i]) for i in range(k)]


def solve(a, b):
    """Solve a x = b by Gauss-Jordan elimination; also returns a^-1."""
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            raise ValueError("singular matrix: features are collinear or constant")
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        m[c] = [v / piv for v in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c])]
    return [m[i][-1] for i in range(n)], [row[n:2 * n] for row in m]


def predict(beta, means, sds, rows):
    """Predicted probabilities for raw (unscaled) feature rows."""
    out = []
    for r in rows:
        z = beta[0] + sum(b * (v - m) / s for b, v, m, s in zip(beta[1:], r, means, sds))
        out.append(sigmoid(z))
    return out


def auc(y, p):
    """Area under the ROC curve (probability a positive outranks a negative; ties count half)."""
    pos = [pi for yi, pi in zip(y, p) if yi == 1]
    neg = [pi for yi, pi in zip(y, p) if yi == 0]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def confusion(y, p, threshold=0.5):
    """Return (tp, fp, tn, fn) at a probability threshold."""
    tp = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi >= threshold)
    fp = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi >= threshold)
    fn = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi < threshold)
    tn = len(y) - tp - fp - fn
    return tp, fp, tn, fn


def load(path, target, features):
    """Read a CSV; returns (X, y, split) skipping rows with missing values."""
    X, y, split = [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                X.append([float(row[f]) for f in features])
                y.append(int(float(row[target])))
            except (ValueError, KeyError, TypeError):
                continue
            split.append(row.get("split", ""))
    if set(y) - {0, 1}:
        raise ValueError("target must be 0/1")
    return X, y, split


def main():
    ap = argparse.ArgumentParser(description="Logistic regression on a CSV with a 0/1 target.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--target", default="diabetes", help="0/1 outcome column")
    ap.add_argument("--features", default=DEFAULT_FEATURES, help="comma-separated numeric columns")
    ap.add_argument("--test-every", type=int, default=3,
                    help="if no 'split' column: every n-th row goes to the test set")
    args = ap.parse_args()
    feats = [f.strip() for f in args.features.split(",")]

    X, y, split = load(args.csv, args.target, feats)
    if any(split):
        tr = [i for i, s in enumerate(split) if s != "test"]
        te = [i for i, s in enumerate(split) if s == "test"]
    else:
        te = [i for i in range(len(y)) if i % args.test_every == 0]
        tr = [i for i in range(len(y)) if i % args.test_every != 0]
    xtr, ytr = [X[i] for i in tr], [y[i] for i in tr]
    xte, yte = [X[i] for i in te], [y[i] for i in te]

    scaled, means, sds = standardize(xtr)
    beta, se = fit_logistic(scaled, ytr)

    print(f"Logistic regression of '{args.target}' on {len(feats)} features")
    print(f"Train: {len(ytr)} rows ({sum(ytr)} positive) | Test: {len(yte)} rows ({sum(yte)} positive)\n")
    print(f"{'feature':<8} {'odds ratio per +1 SD':>21} {'95% interval':>17} {'z':>7}   (1 SD)")
    order = sorted(range(len(feats)), key=lambda j: -abs(beta[j + 1] / se[j + 1]))
    for j in order:
        b, s = beta[j + 1], se[j + 1]
        lo, hi = math.exp(b - 1.96 * s), math.exp(b + 1.96 * s)
        sig = "significant" if abs(b / s) > 1.96 else "not clear"
        print(f"{feats[j]:<8} {math.exp(b):>21.2f} {lo:>8.2f}-{hi:<8.2f} {b / s:>7.2f}   {sds[j]:.2f}  {sig}")

    base = sum(ytr) / len(ytr)
    ptr = predict(beta, means, sds, xtr)
    pte = predict(beta, means, sds, xte)
    tp, fp, tn, fn = confusion(yte, pte)
    print(f"\nTest accuracy : {(tp + tn) / len(yte):.1%} (always predicting the majority class: "
          f"{max(sum(yte), len(yte) - sum(yte)) / len(yte):.1%})")
    print(f"Test AUC      : {auc(yte, pte):.3f} (train {auc(ytr, ptr):.3f}; 0.5 = coin flip, 1 = perfect)")
    print(f"Sensitivity   : {tp / (tp + fn):.1%}  Specificity: {tn / (tn + fp):.1%}  "
          f"Precision: {tp / (tp + fp) if tp + fp else 0:.1%}")
    print(f"Confusion (test): TP={tp} FP={fp} TN={tn} FN={fn}")

    top = feats[order[0]]
    print(f"\nAnswer: '{top}' is the strongest signal; each +1 SD ({sds[order[0]]:.2f} units) "
          f"multiplies the odds of the outcome by {math.exp(beta[order[0] + 1]):.2f}. "
          f"On unseen rows the score ranks a random positive above a random negative "
          f"{auc(yte, pte):.0%} of the time (baseline rate {base:.0%}).")


if __name__ == "__main__":
    main()
