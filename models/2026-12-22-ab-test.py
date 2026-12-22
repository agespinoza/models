"""Daily model 2026-12-22: A/B Test (pure Python, no dependencies).

Idea: compare conversion rates of two page variants with a two-proportion z-test and a
permutation test, then report the lift and a 95% confidence interval for the difference.
Dataset: synthetic visitors, variant A converts at 10% and variant B at 12% (1000 each).
Run: python3 models/2026-12-22-ab-test.py
"""

import math
import random

random.seed(42)


def simulate(n, rate):
    return [1 if random.random() < rate else 0 for _ in range(n)]


def normal_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def z_test(conv_a, n_a, conv_b, n_b):
    p_a, p_b = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se
    p_value = 2 * (1 - normal_cdf(abs(z)))
    se_diff = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_b - p_a
    return z, p_value, (diff - 1.96 * se_diff, diff + 1.96 * se_diff)


def permutation_test(a, b, rounds=2000):
    observed = abs(sum(b) / len(b) - sum(a) / len(a))
    pool = a + b
    hits = 0
    for _ in range(rounds):
        random.shuffle(pool)
        pa, pb = pool[: len(a)], pool[len(a):]
        if abs(sum(pb) / len(pb) - sum(pa) / len(pa)) >= observed:
            hits += 1
    return (hits + 1) / (rounds + 1)


def main():
    a = simulate(1000, 0.10)
    b = simulate(1000, 0.12)
    conv_a, conv_b = sum(a), sum(b)
    p_a, p_b = conv_a / len(a), conv_b / len(b)
    z, p_value, ci = z_test(conv_a, len(a), conv_b, len(b))
    p_perm = permutation_test(a, b)

    print(f"A: {conv_a}/{len(a)} = {p_a:.1%}")
    print(f"B: {conv_b}/{len(b)} = {p_b:.1%}")
    print(f"lift (relative): {(p_b - p_a) / p_a:+.1%}")
    print(f"z = {z:.2f}, p-value (z-test) = {p_value:.4f}")
    print(f"p-value (permutation) = {p_perm:.4f}")
    print(f"95% CI for B - A: [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print("significant at 5%" if p_value < 0.05 else "not significant at 5%")


if __name__ == "__main__":
    main()
