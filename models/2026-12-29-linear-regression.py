"""Daily model 2026-12-29: Linear regression (pure Python, no dependencies).

Real question: how much fuel economy (miles per gallon) does a car lose for every
extra 1,000 lb of weight, and does that hold after accounting for horsepower and
model year? Ordinary least squares is fitted with the normal equations.

Data: Auto MPG cars (UCI / StatLib, via vega-datasets), snapshot in
data/2026-12-29-linear-regression.csv (columns: mpg, weight_lbs, horsepower, model_year).

Run:
    python3 models/2026-12-29-linear-regression.py
    python3 models/2026-12-29-linear-regression.py --csv my.csv --target price --features size,age
    
"""

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-29-linear-regression.csv")


def solve(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting; also returns a^-1."""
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


def fit_ols(rows, y):
    """Fit y ~ intercept + features. rows: list of feature lists. Returns a result dict."""
    n, k = len(rows), len(rows[0]) + 1
    if n <= k:
        raise ValueError("need more rows than coefficients")
    x = [[1.0] + list(r) for r in rows]
    xtx = [[sum(r[i] * r[j] for r in x) for j in range(k)] for i in range(k)]
    xty = [sum(r[i] * yi for r, yi in zip(x, y)) for i in range(k)]
    beta, inv = solve(xtx, xty)
    pred = [sum(b * v for b, v in zip(beta, r)) for r in x]
    sse = sum((yi - p) ** 2 for yi, p in zip(y, pred))
    ybar = sum(y) / n
    sst = sum((yi - ybar) ** 2 for yi in y)
    sigma2 = sse / (n - k)
    se = [math.sqrt(sigma2 * inv[i][i]) for i in range(k)]
    r2 = 1 - sse / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    return {"beta": beta, "se": se, "t": [b / s for b, s in zip(beta, se)],
            "r2": r2, "adj_r2": adj, "rmse": math.sqrt(sse / n), "n": n}


def predict(beta, features):
    """Predict y for one feature list."""
    return beta[0] + sum(b * v for b, v in zip(beta[1:], features))


def read_csv(path, target, features):
    """Read numeric columns, skipping rows with missing or non-numeric values."""
    rows, y = [], []
    with open(path, newline="") as f:
        for rec in csv.DictReader(f):
            try:
                y.append(float(rec[target]))
                rows.append([float(rec[c]) for c in features])
            except (ValueError, TypeError, KeyError):
                if target not in rec or any(c not in rec for c in features):
                    raise SystemExit("column not found; available: " + ", ".join(rec))
    return rows, y


def main():
    ap = argparse.ArgumentParser(description="Ordinary least squares linear regression.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--target", default="mpg", help="column to explain")
    ap.add_argument("--features", default="weight_lbs,horsepower,model_year",
                    help="comma-separated predictor columns; the first is the main one")
    ap.add_argument("--scale", type=float, default=1000.0,
                    help="report the main feature's effect per this many units")
    args = ap.parse_args()
    feats = [c.strip() for c in args.features.split(",")]
    rows, y = read_csv(args.csv, args.target, feats)
    main_f = feats[0]

    simple = fit_ols([[r[0]] for r in rows], y)
    full = fit_ols(rows, y)

    print(f"Question: how much does '{args.target}' change per {args.scale:g} units of '{main_f}'?")
    print(f"n={full['n']} complete rows\n")
    print(f"Simple model: {args.target} = {simple['beta'][0]:.2f} + {simple['beta'][1]:.5f} * {main_f}")
    print(f"  R^2={simple['r2']:.3f}  RMSE={simple['rmse']:.2f}\n")
    print(f"Multiple model with {', '.join(feats)}:")
    print(f"  {'term':<14}{'coef':>10}{'std err':>10}{'t':>8}")
    for name, b, s, t in zip(["intercept"] + feats, full["beta"], full["se"], full["t"]):
        print(f"  {name:<14}{b:>10.4f}{s:>10.4f}{t:>8.1f}")
    print(f"  R^2={full['r2']:.3f}  adjusted R^2={full['adj_r2']:.3f}  RMSE={full['rmse']:.2f}\n")

    s_eff = simple["beta"][1] * args.scale
    f_eff = full["beta"][1] * args.scale
    lo = (full["beta"][1] - 1.96 * full["se"][1]) * args.scale
    hi = (full["beta"][1] + 1.96 * full["se"][1]) * args.scale
    mean_row = [sum(r[i] for r in rows) / len(rows) for i in range(len(feats))]
    print(f"Answer: each extra {args.scale:g} units of '{main_f}' changes '{args.target}' by "
          f"{s_eff:+.2f} on its own,")
    print(f"  and by {f_eff:+.2f} (approx. 95% CI {lo:+.2f} to {hi:+.2f}) holding the other "
          "features fixed.")
    print(f"  The model explains {full['r2'] * 100:.0f}% of the variation; "
          f"a row with average features is predicted at {predict(full['beta'], mean_row):.1f}.")
    print("  This describes association in this data, not proof of cause.")


if __name__ == "__main__":
    main()
