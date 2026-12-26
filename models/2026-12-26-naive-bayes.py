"""Daily model 2026-12-26: Naive Bayes classifier (pure Python, no dependencies).

Real question: can a forager tell poisonous from edible mushrooms using only simple
visible traits (odor, gill color, ring type...), and which traits are the strongest warnings?
Data: Mushroom data set, UCI Machine Learning Repository (CC BY 4.0), saved in
data/2026-12-26-naive-bayes.csv (8124 rows, 12 categorical traits + class).
Run: python3 models/2026-12-26-naive-bayes.py
Own data: python3 models/2026-12-26-naive-bayes.py --csv my.csv --label-col class --positive yes
(every other column is treated as categorical; use --features a,b to pick columns).
"""

import argparse
import csv
import math
import os
import random
from collections import Counter, defaultdict

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                           "2026-12-26-naive-bayes.csv")
CODES = {
    "odor": dict(a="almond", l="anise", c="creosote", y="fishy", f="foul", m="musty",
                 n="none", p="pungent", s="spicy"),
    "bruises": dict(t="bruises", f="no bruises"),
    "gill_size": dict(b="broad", n="narrow"),
    "ring_type": dict(c="cobwebby", e="evanescent", f="flaring", l="large", n="none",
                      p="pendant", s="sheathing", z="zone"),
    "class": dict(p="poisonous", e="edible"),
    "gill_color": dict(k="black", n="brown", b="buff", h="chocolate", g="gray", r="green",
                       o="orange", p="pink", u="purple", e="red", w="white", y="yellow"),
    "population": dict(a="abundant", c="clustered", n="numerous", s="scattered",
                       v="several", y="solitary"),
    "spore_print_color": dict(k="black", n="brown", b="buff", h="chocolate", r="green",
                              o="orange", u="purple", w="white", y="yellow"),
}


def load_csv(path, label_col, features=None):
    """Read a CSV into (rows, labels, feature_names); rows are tuples of strings."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        feats = features or [c for c in reader.fieldnames if c != label_col]
        rows, labels = [], []
        for r in reader:
            if r.get(label_col) in (None, ""):
                continue
            rows.append(tuple(r[c] for c in feats))
            labels.append(r[label_col])
    return rows, labels, feats


def split(rows, labels, test_fraction=0.25, seed=42):
    """Deterministic shuffle split -> (train_rows, train_labels, test_rows, test_labels)."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(len(idx) * (1 - test_fraction))
    tr, te = idx[:cut], idx[cut:]
    return ([rows[i] for i in tr], [labels[i] for i in tr],
            [rows[i] for i in te], [labels[i] for i in te])


def fit(rows, labels, alpha=1.0):
    """Train categorical Naive Bayes with Laplace smoothing alpha.

    Returns a model dict with log priors, log likelihoods per (class, feature, value)
    and the value vocabulary per feature.
    """
    classes = sorted(set(labels))
    n_feat = len(rows[0])
    counts = {c: [Counter() for _ in range(n_feat)] for c in classes}
    class_n = Counter(labels)
    vocab = [set() for _ in range(n_feat)]
    for row, y in zip(rows, labels):
        for j, v in enumerate(row):
            counts[y][j][v] += 1
            vocab[j].add(v)
    log_prior = {c: math.log(class_n[c] / len(labels)) for c in classes}
    loglik = {c: [] for c in classes}
    for c in classes:
        for j in range(n_feat):
            denom = class_n[c] + alpha * len(vocab[j])
            loglik[c].append({v: math.log((counts[c][j][v] + alpha) / denom)
                              for v in vocab[j]})
    return {"classes": classes, "log_prior": log_prior, "loglik": loglik,
            "vocab": vocab, "alpha": alpha, "class_n": dict(class_n)}


def predict_proba(model, row):
    """Posterior probability of each class for one row (unseen values are ignored)."""
    scores = {}
    for c in model["classes"]:
        s = model["log_prior"][c]
        for j, v in enumerate(row):
            s += model["loglik"][c][j].get(v, 0.0)
        scores[c] = s
    m = max(scores.values())
    exp = {c: math.exp(s - m) for c, s in scores.items()}
    z = sum(exp.values())
    return {c: e / z for c, e in exp.items()}


def predict(model, row):
    """Most probable class for one row."""
    p = predict_proba(model, row)
    return max(p, key=p.get)


def accuracy(model, rows, labels):
    """Fraction of rows classified correctly."""
    return sum(predict(model, r) == y for r, y in zip(rows, labels)) / len(rows)


def confusion(model, rows, labels):
    """Counter of (true, predicted) pairs."""
    return Counter((y, predict(model, r)) for r, y in zip(rows, labels))


def strongest_signals(model, feats, positive, top=8, min_count=30):
    """Feature values with the largest log-likelihood ratio for the positive class.

    Returns (feature, value, ratio) sorted by |log ratio|; ratio > 1 favors positive.
    Values rarer than min_count in training are skipped.
    """
    neg = [c for c in model["classes"] if c != positive][0]
    out = []
    for j, f in enumerate(feats):
        for v in model["vocab"][j]:
            lp = model["loglik"][positive][j][v]
            ln = model["loglik"][neg][j][v]
            n = (math.exp(lp) * model["class_n"][positive]
                 + math.exp(ln) * model["class_n"][neg])
            if n >= min_count:
                out.append((f, v, math.exp(lp - ln)))
    out.sort(key=lambda t: -abs(math.log(t[2])))
    return out[:top]


def label_of(feature, value):
    return CODES.get(feature, {}).get(value, value)


def main():
    ap = argparse.ArgumentParser(description="Categorical Naive Bayes classifier.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--label-col", default="class")
    ap.add_argument("--positive", default="p", help="class value treated as 'positive'")
    ap.add_argument("--features", default=None, help="comma-separated columns to use")
    ap.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing")
    ap.add_argument("--drop", default="odor",
                    help="column to remove for the robustness check ('' to skip)")
    a = ap.parse_args()

    feats_arg = a.features.split(",") if a.features else None
    rows, labels, feats = load_csv(a.csv, a.label_col, feats_arg)
    tr_x, tr_y, te_x, te_y = split(rows, labels)
    model = fit(tr_x, tr_y, a.alpha)
    pos = a.positive
    neg = [c for c in model["classes"] if c != pos][0]
    base_class, base_n = Counter(te_y).most_common(1)[0]
    base = base_n / len(te_y)

    print(f"Question: can {len(feats)} categorical traits predict class '{pos}' "
          f"({label_of('class', pos)}) vs '{neg}' ({label_of('class', neg)})?")
    print(f"rows={len(rows)} train={len(tr_x)} test={len(te_x)} "
          f"{pos}={labels.count(pos)} {neg}={labels.count(neg)}\n")

    print("Strongest single-trait warnings (likelihood ratio, '" + pos + "' vs '" + neg + "'):")
    for f, v, r in strongest_signals(model, feats, pos):
        txt = f"{r:.1f}x more likely" if r >= 1 else f"{1 / r:.1f}x less likely"
        print(f"  {f}={label_of(f, v):<10} -> {txt} in '{pos}'")

    acc = accuracy(model, te_x, te_y)
    cm = confusion(model, te_x, te_y)
    print(f"\nMajority-class baseline on test set: {base:.1%} (always '{base_class}')")
    print(f"Naive Bayes accuracy on test set:     {acc:.1%}")
    print("\nTest confusion (rows=true, columns=predicted):")
    print(f"{'':>12}{pos:>10}{neg:>10}")
    for t in (pos, neg):
        print(f"{t:>12}{cm[(t, pos)]:>10}{cm[(t, neg)]:>10}")

    missed = cm[(pos, neg)]
    n_pos = cm[(pos, pos)] + missed
    print(f"\nMissed '{pos}' cases: {missed} of {n_pos}")

    if a.drop and a.drop in feats:
        keep = [j for j, f in enumerate(feats) if f != a.drop]
        sub = lambda rs: [tuple(r[j] for j in keep) for r in rs]
        m2 = fit(sub(tr_x), tr_y, a.alpha)
        acc2 = accuracy(m2, sub(te_x), te_y)
        cm2 = confusion(m2, sub(te_x), te_y)
        print(f"Without '{a.drop}': accuracy {acc2:.1%}, missed '{pos}' "
              f"{cm2[(pos, neg)]} of {cm2[(pos, pos)] + cm2[(pos, neg)]}")

    print(f"\nAnswer: Naive Bayes classifies {acc:.1%} of {len(te_x)} unseen cases correctly "
          f"({(acc - base) * 100:+.1f} points vs always guessing '{base_class}').")
    ex = te_x[0]
    p = predict_proba(model, ex)
    print(f"Example: {dict(zip(feats, ex))}\n  -> P('{pos}') = {p[pos]:.3f}, true class '{te_y[0]}'")


if __name__ == "__main__":
    main()
