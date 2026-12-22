# k-Nearest Neighbors (2026-12-21)

Script: [`models/2026-12-21-k-nearest-neighbors.py`](../models/2026-12-21-k-nearest-neighbors.py)

## Problem
Classify a fruit (cherry, apple or melon) from two measurements: weight (g) and diameter (cm).

## Idea
To classify a new point, find the `k` closest labeled points and take a majority vote.
No training step: the labeled data is the model.

## Data
Synthetic: 40 points per class drawn from Gaussians with different centers, shuffled and split 75% train / 25% test (seed 42).

## Method
1. Standardize each feature with the training mean and std, so weight (large scale) does not dominate diameter.
2. Compute the Euclidean distance (`math.dist`) from the query to every training point.
3. Sort, keep the first `k`, and return the most common label (`Counter.most_common`).
4. Evaluate test accuracy for `k` in 1, 3, 5, 7, 9.

## Output
```
train=90 test=30
k  accuracy
1  100.00%
3  100.00%
5  100.00%
7  100.00%
9  100.00%
```

## Takeaways
- The classes are well separated, so every `k` is perfect; with overlapping classes, small `k` overfits noise and large `k` blurs boundaries.
- Standardizing matters: without it the distance would be almost entirely weight.
- Prediction cost is O(n) per query, which is why KNN does not scale to large datasets without indexing.

## Limitations
Toy dataset, a single split, no cross-validation.
