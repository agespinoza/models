# k-Nearest Neighbors (2026-12-21)

Script: [`models/2026-12-21-k-nearest-neighbors.py`](../models/2026-12-21-k-nearest-neighbors.py)

## Question
Can a researcher identify a penguin's species (Adelie, Chinstrap, Gentoo) from four quick body measurements, and how many neighbors (`k`) should the classifier use?

## Who can use it
- Field biologists labeling animals from measurements when DNA or visual ID is unavailable.
- Quality control: assigning a product grade/type from sensor readings by comparison with labeled examples.
- Medicine/agronomy: classifying samples (tumor type, crop variety) from numeric lab measurements.
- Anyone with a CSV of numeric columns plus a label column who wants a simple baseline classifier.

## Data
- Source: Palmer Penguins (Gorman, Williams & Fraser, 2014; Palmer Station LTER) via vega-datasets.
- URL: https://cdn.jsdelivr.net/npm/vega-datasets@2/data/penguins.json
- License: CC0 (public domain).
- Retrieved: 2026-12-21.
- Columns used: species (label), bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g (the source calls bill "beak"; island and sex were dropped).
- Rows: 342 (2 of 344 rows with missing measurements removed). Snapshot: `data/2026-12-21-k-nearest-neighbors.csv` (about 9 KB).

## Method
1. Deterministic shuffle (seed 42) and 75% / 25% train/test split.
2. Standardize each feature with the training mean and std so body mass (thousands of grams) does not dominate bill depth (about 17 mm).
3. For each query, compute Euclidean distances (`math.dist`) to all training points, take the `k` nearest and return the majority label (ties go to the closest neighbor).
4. Choose `k` by leave-one-out accuracy on the training set only, then report test accuracy and a confusion matrix.
5. Re-run without standardizing as a baseline.

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-21-k-nearest-neighbors.py
```

Your own CSV (all non-label columns numeric by default):

```
python3 models/2026-12-21-k-nearest-neighbors.py --csv my.csv --label-col class --features height,weight --ks 1,3,5,11
```

Functions such as `knn_predict`, `fit_scaler` and `loo_accuracy` take plain lists and can be imported.

## Output
```
Question: can we identify 'species' from bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g?
rows=342 train=257 test=85 classes={'Adelie': 151, 'Chinstrap': 68, 'Gentoo': 123}

k   test-acc  leave-one-out-acc (train only)
1     96.5%    98.8%
3     97.6%    99.6%
5     97.6%    99.2%
7     97.6%    98.4%
9     97.6%    98.1%
15    96.5%    98.1%
25    96.5%    98.1%

Best k by leave-one-out on the training set: k=3
Without standardizing (k=3): 76.5% test accuracy

Confusion on test set (k=3), rows=true, columns=predicted:
                 Adelie  Chinstrap     Gentoo
Adelie               34          0          0
Chinstrap             2         23          0
Gentoo                0          0         26

Answer: with k=3, 97.6% of 85 unseen animals are classified correctly.
Classes with some mistakes: Chinstrap
```

## How to read the result
- With `k=3`, about 98 of 100 unseen penguins get the right species; all errors here are 2 Chinstraps labeled Adelie (the two species overlap most).
- Accuracy is flat across `k` from 3 to 9, so the result is not sensitive to the choice.
- Standardizing matters a lot: without it accuracy drops from 97.6% to 76.5%, since body mass dominates the distance.

## Limitations
- One 85-row test split: one error changes accuracy by about 1.2 points, so differences between `k` values are not significant.
- Prediction costs O(n) per query; there is no indexing, so it is slow for very large datasets.
- Penguins come from three islands in one study; the model may not transfer to other populations.
- Features are weighted equally after scaling; irrelevant columns hurt KNN, so pick `--features` carefully.
