"""Daily model 2026-12-31: Markov chain (pure Python, no dependencies).

Real question: in London, if today is dry, light-rain or heavy-rain, what is
the chance of each weather state tomorrow and in a week, how long do wet and
dry spells last, and what share of days is wet in the long run?

Data: Open-Meteo Historical Weather API (https://open-meteo.com, ERA5
reanalysis), daily precipitation sum for London, snapshot in
data/2026-12-31-markov-chain.csv (columns: date, precip_mm).

Run:
    python3 models/2026-12-31-markov-chain.py
    python3 models/2026-12-31-markov-chain.py --csv my.csv --value-col precip_mm --bins 1,5 --names dry,light,heavy
"""

import argparse
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "2026-12-31-markov-chain.csv")


def discretize(values, cutoffs, names):
    """Map numbers to state names: value < cutoffs[0] -> names[0], and so on."""
    out = []
    for v in values:
        i = 0
        while i < len(cutoffs) and v >= cutoffs[i]:
            i += 1
        out.append(names[i])
    return out


def transition_counts(states, names):
    """Count transitions between consecutive states."""
    idx = {s: i for i, s in enumerate(names)}
    counts = [[0] * len(names) for _ in names]
    for a, b in zip(states, states[1:]):
        counts[idx[a]][idx[b]] += 1
    return counts


def transition_matrix(counts, smoothing=0.0):
    """Row-normalise counts into probabilities (optional additive smoothing)."""
    k = len(counts)
    rows = []
    for r in counts:
        tot = sum(r) + smoothing * k
        rows.append([(c + smoothing) / tot if tot else 1.0 / k for c in r])
    return rows


def mat_vec(vec, P):
    """Row vector times matrix."""
    return [sum(vec[i] * P[i][j] for i in range(len(P))) for j in range(len(P))]


def n_step(P, start, n):
    """Distribution after n steps starting from state index `start`."""
    vec = [1.0 if i == start else 0.0 for i in range(len(P))]
    for _ in range(n):
        vec = mat_vec(vec, P)
    return vec


def stationary(P, iterations=10000, tol=1e-12):
    """Long-run distribution by power iteration."""
    k = len(P)
    vec = [1.0 / k] * k
    for _ in range(iterations):
        nxt = mat_vec(vec, P)
        if max(abs(a - b) for a, b in zip(vec, nxt)) < tol:
            return nxt
        vec = nxt
    return vec


def mean_spell_lengths(P):
    """Expected consecutive days in each state: 1 / (1 - P[i][i])."""
    return [1.0 / (1.0 - P[i][i]) if P[i][i] < 1 else float("inf") for i in range(len(P))]


def persistence_gain(P, pi):
    """Total variation distance between each row and the long-run distribution."""
    return [0.5 * sum(abs(P[i][j] - pi[j]) for j in range(len(P))) for i in range(len(P))]


def read_values(path, value_col):
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        return [float(r[value_col]) for r in rows if r[value_col] not in ("", None)]


def main():
    ap = argparse.ArgumentParser(description="Markov chain on a discretised daily series.")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="CSV path (rows must be in time order)")
    ap.add_argument("--value-col", default="precip_mm", help="numeric column")
    ap.add_argument("--bins", default="1,5", help="comma-separated cutoffs between states")
    ap.add_argument("--names", default="dry,light,heavy", help="comma-separated state names")
    ap.add_argument("--horizon", type=int, default=7, help="steps ahead for the n-step forecast")
    a = ap.parse_args()

    cutoffs = [float(x) for x in a.bins.split(",")]
    names = a.names.split(",")
    if len(names) != len(cutoffs) + 1:
        ap.error("need exactly one more name than cutoffs")

    values = read_values(a.csv, a.value_col)
    states = discretize(values, cutoffs, names)
    counts = transition_counts(states, names)
    P = transition_matrix(counts)
    pi = stationary(P)
    spells = mean_spell_lengths(P)
    gain = persistence_gain(P, pi)

    print(f"Question: given today's state of '{a.value_col}', what is tomorrow's state, and how sticky are the states?")
    print(f"n={len(values)} observations; states: "
          + ", ".join(f"{n} ({'<' + str(cutoffs[0]) if i == 0 else ('>=' + str(cutoffs[-1]) if i == len(names) - 1 else str(cutoffs[i - 1]) + '-' + str(cutoffs[i]))})"
                      for i, n in enumerate(names)))
    print("\nTransition counts (rows = today, columns = tomorrow):")
    w = max(len(n) for n in names) + 2
    print(" " * w + "".join(f"{n:>{w}}" for n in names))
    for n, r in zip(names, counts):
        print(f"{n:<{w}}" + "".join(f"{c:>{w}}" for c in r))
    print("\nTransition probabilities P(tomorrow | today):")
    print(" " * w + "".join(f"{n:>{w}}" for n in names))
    for n, r in zip(names, P):
        print(f"{n:<{w}}" + "".join(f"{p:>{w}.3f}" for p in r))

    print(f"\nForecast {a.horizon} steps ahead from each state:")
    print(" " * w + "".join(f"{n:>{w}}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:<{w}}" + "".join(f"{p:>{w}.3f}" for p in n_step(P, i, a.horizon)))

    print("\nLong-run share of time (stationary) vs observed share:")
    for i, n in enumerate(names):
        obs = states.count(n) / len(states)
        print(f"  {n:<{w}} stationary {pi[i]:.3f}   observed {obs:.3f}   mean spell {spells[i]:.2f} steps")

    print("\nAnswer:")
    for i, n in enumerate(names):
        best = max(range(len(names)), key=lambda j: P[i][j])
        print(f"  After '{n}': most likely next is '{names[best]}' ({P[i][best]:.0%}); "
              f"memory fades after about {a.horizon} steps (gap to long run {0.5 * sum(abs(x - y) for x, y in zip(n_step(P, i, a.horizon), pi)):.3f}, "
              f"1-step gap {gain[i]:.3f}).")
    print("  A large 1-step gap means today's state is informative; near 0 means tomorrow is independent of today.")


if __name__ == "__main__":
    main()
