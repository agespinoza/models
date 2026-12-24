# Decision stump (2026-12-24)

Script: [`models/2026-12-24-decision-stump.py`](../models/2026-12-24-decision-stump.py)

## Question
If only ONE measurement could be checked on a breast-mass cell sample, which measurement and which cut-off best separate malignant from benign tumors?

## Who can use it
- Clinicians/lab teams looking for the single most informative test or screening threshold.
- Business analysts finding the one rule that best flags churn, fraud or defects (e.g. "flag if days_since_login > 30").
- Data scientists needing an interpretable baseline and a feature ranking before building bigger models.
- Anyone with a CSV of numeric columns and a two-class label.

## Data
- Source: Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository (Wolberg, Street & Mangasarian).
- URL: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- License: CC BY 4.0.
- Retrieved: 2026-12-24.
- Columns used: diagnosis (malignant/benign) and the 10 "mean" features (radius, texture, perimeter, area, smoothness, compactness, concavity, concave_points, symmetry, fractal_dimension). The ID, standard-error and "worst" columns were dropped.
- Rows: 569 (212 malignant, 357 benign). Snapshot: `data/2026-12-24-decision-stump.csv` (about 44 KB).

## Method
1. Deterministic shuffle (seed 42) and 75% / 25% train/test split.
2. For every feature, sort the training values and scan every midpoint between distinct consecutive values as a candidate cut-off, in both directions (positive above or at/below the cut), in a single pass.
3. Keep the threshold with the highest training accuracy per feature, rank features, and pick the best as the stump.
4. Evaluate once on the held-out test set against the majority-class baseline, with a confusion matrix.

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-24-decision-stump.py
```

Your own CSV:

```
python3 models/2026-12-24-decision-stump.py --csv my.csv --label-col churned --positive yes --features age,visits
```

`best_threshold`, `fit_stump`, `predict` and `evaluate` take plain lists and can be imported.

## Output
```
Question: which single measurement best separates 'malignant' from 'benign'?
rows=569 train=427 test=142 malignant=212 benign=357

feature                        cut-off  rule    train-acc
concave_points_mean            0.05142  malignant if >     92.3%
concavity_mean                 0.08951  malignant if >     89.2%
perimeter_mean                   96.41  malignant if >     88.5%
area_mean                        694.5  malignant if >     88.3%
radius_mean                      15.05  malignant if >     87.8%
compactness_mean                0.1153  malignant if >     82.0%
texture_mean                     19.48  malignant if >     73.5%
symmetry_mean                   0.1946  malignant if >     68.4%
smoothness_mean                 0.1014  malignant if >     67.7%
fractal_dimension_mean         0.05424  malignant if <=    63.5%

Best stump: predict 'malignant' if concave_points_mean > 0.05142, else 'benign'
Majority-class baseline on test set: 65.5%
Stump accuracy on test set:          89.4%

Test confusion (rows=true, columns=predicted):
               malignant      benign
malignant             43           6
benign                 9          84

Answer: one rule on 'concave_points_mean' classifies 89.4% of 142 unseen cases correctly (+23.9 points vs always guessing 'benign').
It catches 87.8% of 'malignant' cases and clears 90.3% of 'benign' cases.
```

## How to read the result
- The number of concave portions of the cell contour (`concave_points_mean`) is the best single indicator: a value above 0.0514 gives 89.4% test accuracy, versus 65.5% for always guessing benign.
- Size features (perimeter, area, radius) are close behind; they are correlated, so they carry similar information.
- The rule misses 6 of 49 malignant test cases and falsely flags 9 of 93 benign ones. Where missing a case is costlier, lower the cut-off.

## Limitations
- One feature and one cut-off cannot capture interactions; deeper trees or multi-feature models do better.
- Accuracy comes from one 142-row split; a few cases shift it by about 1 point, and the feature choice among top candidates could change with another seed.
- The cut-off maximizes plain accuracy and treats both error types equally.
- Research data from one clinic; this is an illustration, not a diagnostic tool.
