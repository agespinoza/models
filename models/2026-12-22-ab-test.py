"""Daily model 2026-12-22: A/B Test (pure Python, no dependencies).

Real question: did the National Supported Work (NSW) job-training programme, randomly
assigned to disadvantaged US workers, raise the share of people who had a job (any earnings)
in 1978? It is a classic randomized experiment, i.e. a real A/B test: "training" (B) versus
"control" (A), with a binary conversion (employed = yes/no).

Data: NSW Dehejia-Wahba sample (causaldata package via Rdatasets), snapshot in
data/2026-12-22-ab-test.csv. Method: two-proportion z-test, permutation test and a 95%
confidence interval for the difference, plus relative lift.

Run: python3 models/2026-12-22-ab-test.py
Own data: python3 models/2026-12-22-ab-test.py --csv my.csv --group-col variant \
    --outcome-col converted --control A --treatment B
"""

import argparse
import csv
import math
import os
import random

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "2026-12-22-ab-test.csv")


def normal_cdf(z):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def z_test(conv_a, n_a, conv_b, n_b):
    """Two-proportion z-test (pooled). Returns (z, two-sided p-value, 95% CI for p_b - p_a)."""
    p_a, p_b = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se if se > 0 else 0.0
    p_value = 2 * (1 - normal_cdf(abs(z)))
    se_diff = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_b - p_a
    return z, p_value, (diff - 1.96 * se_diff, diff + 1.96 * se_diff)


def permutation_test(a, b, rounds=5000, seed=42):
    """Two-sided permutation test on the difference in conversion rates (lists of 0/1)."""
    rng = random.Random(seed)
    observed = abs(sum(b) / len(b) - sum(a) / len(a))
    pool = list(a) + list(b)
    n_a = len(a)
    hits = 0
    for _ in range(rounds):
        rng.shuffle(pool)
        pa, pb = pool[:n_a], pool[n_a:]
        if abs(sum(pb) / len(pb) - sum(pa) / len(pa)) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (rounds + 1)


def required_sample_size(p_base, p_target, alpha_z=1.96, power_z=0.8416):
    """Approximate users needed per group to detect p_base -> p_target (5% level, 80% power)."""
    var = p_base * (1 - p_base) + p_target * (1 - p_target)
    return math.ceil(var * (alpha_z + power_z) ** 2 / (p_target - p_base) ** 2)


def load_groups(path, group_col, outcome_col, control=None, treatment=None, threshold=0.5):
    """Read a CSV and return (control_label, treatment_label, control_0_1, treatment_0_1).

    A row converts when its outcome value is greater than `threshold`.
    """
    groups = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                value = float(row[outcome_col])
            except (ValueError, TypeError):
                continue
            groups.setdefault(row[group_col], []).append(1 if value > threshold else 0)
    labels = sorted(groups)
    if control is None or treatment is None:
        if len(labels) != 2:
            raise SystemExit(f"Found groups {labels}; pass --control and --treatment.")
        control, treatment = labels
    for label in (control, treatment):
        if label not in groups:
            raise SystemExit(f"Group {label!r} not found; available: {labels}")
    return control, treatment, groups[control], groups[treatment]


def main():
    ap = argparse.ArgumentParser(description="A/B test on conversion rates.")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="CSV file (default: bundled NSW snapshot)")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--outcome-col", default="employed_1978")
    ap.add_argument("--control", default=None, help="label of group A (baseline)")
    ap.add_argument("--treatment", default=None, help="label of group B (variant)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="outcome > threshold counts as a conversion (default 0.5 for 0/1 data)")
    args = ap.parse_args()

    control, treatment = args.control, args.treatment
    if args.csv == DEFAULT_CSV and control is None and treatment is None:
        control, treatment = "control", "training"
    ctl, trt, a, b = load_groups(args.csv, args.group_col, args.outcome_col,
                                 control, treatment, args.threshold)
    conv_a, conv_b = sum(a), sum(b)
    p_a, p_b = conv_a / len(a), conv_b / len(b)
    z, p_value, ci = z_test(conv_a, len(a), conv_b, len(b))
    p_perm = permutation_test(a, b)

    print(f"A ({ctl}): {conv_a}/{len(a)} = {p_a:.1%}")
    print(f"B ({trt}): {conv_b}/{len(b)} = {p_b:.1%}")
    print(f"difference B - A: {(p_b - p_a) * 100:+.1f} percentage points")
    if p_a > 0:
        print(f"relative lift: {(p_b - p_a) / p_a:+.1%}")
    print(f"z = {z:.2f}, p-value (z-test) = {p_value:.4f}")
    print(f"p-value (permutation, 5000 shuffles) = {p_perm:.4f}")
    print(f"95% CI for B - A: [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}] percentage points")
    if p_value < 0.05:
        print(f"Answer: significant at 5%: {trt} differs from {ctl}.")
    else:
        print(f"Answer: NOT significant at 5%: no reliable difference between {trt} and {ctl}.")
        if p_b != p_a:
            need = required_sample_size(p_a, p_b)
            print(f"To confirm an effect this size you would need about {need} people per group "
                  f"(you have {len(a)} and {len(b)}).")


if __name__ == "__main__":
    main()
