# Z-score outlier detection (2026-12-22)

Script: [`models/2026-12-22-zscore-outliers.py`](../models/2026-12-22-zscore-outliers.py)

## Problem
Find abnormal response times (ms) in a series of 200 daily measurements.

## Idea
A value is suspicious when it lies many standard deviations from the mean. Extreme outliers inflate the mean and std, which can hide them, so a robust variant based on the median is compared.

## Data
Synthetic: Gaussian(120, 12) traffic with 5 injected anomalies (400, 650, 700, 35 and 900 ms) at known positions (seed 7).

## Method
- **Z-score:** `z = (x - mean) / std`, flag when `|z| > threshold` (tried 3 and 2).
- **Modified z-score:** `0.6745 * (x - median) / MAD`, flag when `|z| > 3.5`. MAD is the median absolute deviation; 0.6745 makes it comparable to std for normal data.
- Report precision and recall against the injected anomalies.

## Output
```
n=200 injected outliers=5
z-score > 3      flagged=4   precision=100% recall=80%
z-score > 2      flagged=4   precision=100% recall=80%
modified z > 3.5 flagged=5   precision=100% recall=100%
```

## Takeaways
- The classic z-score misses the mild low outlier (35 ms) because the large spikes inflate the std (masking).
- Median/MAD are not affected by extreme values, so the modified z-score finds all 5.

## Limitations
Assumes roughly unimodal, symmetric data. Seasonal or trending series need detrending first.
