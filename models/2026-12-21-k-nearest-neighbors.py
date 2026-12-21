"""Daily model 2026-12-21: k-Nearest Neighbors classifier (pure Python, no dependencies).

Idea: to classify a new point, look at the k closest labeled points and let them vote.
Dataset: a tiny synthetic "fruit" set with two features (weight in g, diameter in cm).
Run: python3 models/2026-12-21-k-nearest-neighbors.py
"""

import math
import random
from collections import Counter

random.seed(42)


def make_data(n_per_class=40):
    """Three fruit classes drawn around different (weight, diameter) centers."""
    centers = {
        "cherry": (8, 2.5),
        "apple": (180, 7.5),
        "melon": (1200, 18),
    }
    spreads = {"cherry": (2, 0.4), "apple": (25, 0.8), "melon": (150, 2)}
    data = []
    for label, (w, d) in centers.items():
        sw, sd = spreads[label]
        for _ in range(n_per_class):
            data.append(((random.gauss(w, sw), random.gauss(d, sd)), label))
    random.shuffle(data)
    return data


def standardize(train, test):
    """Scale each feature with the training mean/std so no feature dominates the distance."""
    cols = list(zip(*[x for x, _ in train]))
    means = [sum(c) / len(c) for c in cols]
    stds = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) or 1.0 for c, m in zip(cols, means)]

    def scale(x):
        return tuple((v - m) / s for v, m, s in zip(x, means, stds))

    return [(scale(x), y) for x, y in train], [(scale(x), y) for x, y in test]


def predict(train, point, k=5):
    distances = sorted((math.dist(point, x), y) for x, y in train)
    votes = Counter(label for _, label in distances[:k])
    return votes.most_common(1)[0][0]


def accuracy(train, test, k):
    hits = sum(predict(train, x, k) == y for x, y in test)
    return hits / len(test)


def main():
    data = make_data()
    split = int(len(data) * 0.75)
    train, test = standardize(data[:split], data[split:])

    print(f"train={len(train)} test={len(test)}")
    print("k  accuracy")
    for k in (1, 3, 5, 7, 9):
        print(f"{k:<2} {accuracy(train, test, k):.2%}")


if __name__ == "__main__":
    main()
