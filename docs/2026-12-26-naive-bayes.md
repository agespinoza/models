# Naive Bayes (2026-12-26)

Script: [`models/2026-12-26-naive-bayes.py`](../models/2026-12-26-naive-bayes.py)

## Question
Can poisonous mushrooms be told from edible ones using only simple visible traits (odor, gill color, ring type...), and which trait values are the strongest warnings?

## Who can use it
- Anyone who needs a fast, explainable classifier for categorical data: spam vs not spam from word/flag features, support-ticket routing, defect type from inspection codes.
- Analysts building a quick baseline for survey or form data (yes/no and multiple-choice fields) before heavier models.
- Teachers demonstrating Bayes' rule with a dataset where every step can be inspected.
- Anyone with a CSV of categorical columns and a two-class label.

## Data
- Source: Mushroom Data Set, UCI Machine Learning Repository (Audubon Society Field Guide records, donated 1987).
- URL: https://archive.ics.uci.edu/dataset/73/mushroom
- License: CC BY 4.0.
- Retrieved: 2026-12-26.
- Columns used: class (p = poisonous, e = edible) and 12 traits: cap_shape, cap_surface, cap_color, bruises, odor, gill_size, gill_color, stalk_shape, ring_type, spore_print_color, population, habitat (single-letter codes as in the source). The other 10 traits were dropped to keep the file small.
- Rows: 8124 (3916 poisonous, 4208 edible). Snapshot: `data/2026-12-26-naive-bayes.csv` (about 214 KB).

## Method
1. Deterministic shuffle (seed 42) and 75% / 25% train/test split.
2. Categorical Naive Bayes: score(class) = log P(class) + sum over traits of log P(trait value | class), assuming traits are independent given the class. Laplace smoothing (alpha = 1) avoids zero probabilities.
3. Posteriors are obtained by normalizing the scores; the highest one is the prediction.
4. Trait values are ranked by how much more often they occur in one class than the other. Test accuracy is compared with the majority-class baseline, and the model is re-fitted without `odor` as a robustness check.

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-26-naive-bayes.py
```

Your own CSV:

```
python3 models/2026-12-26-naive-bayes.py --csv my.csv --label-col churned --positive yes --features plan,region,channel
```

`fit`, `predict_proba`, `predict`, `accuracy` and `strongest_signals` take plain lists and can be imported. Note: a column given by `--drop` (default `odor`) is used only for the robustness check; use `--drop ""` to skip it.

## Output
```
Question: can 12 categorical traits predict class 'p' (poisonous) vs 'e' (edible)?
rows=8124 train=6093 test=2031 p=3916 e=4208

Strongest single-trait warnings (likelihood ratio, 'p' vs 'e'):
  odor=foul       -> 1744.9x more likely in 'p'
  gill_color=buff       -> 1408.1x more likely in 'p'
  ring_type=large      -> 1042.5x more likely in 'p'
  odor=spicy      -> 471.2x more likely in 'p'
  odor=fishy      -> 469.0x more likely in 'p'
  odor=anise      -> 288.2x less likely in 'p'
  population=numerous   -> 288.2x less likely in 'p'
  odor=almond     -> 263.1x less likely in 'p'

Majority-class baseline on test set: 51.7% (always 'e')
Naive Bayes accuracy on test set:     97.8%

Test confusion (rows=true, columns=predicted):
                     p         e
           p       951        30
           e        14      1036

Missed 'p' cases: 30 of 981
Without 'odor': accuracy 91.0%, missed 'p' 150 of 981

Answer: Naive Bayes classifies 97.8% of 2031 unseen cases correctly (+46.1 points vs always guessing 'e').
Example: {'cap_shape': 'f', 'cap_surface': 'f', 'cap_color': 'g', 'bruises': 't', 'odor': 'n', 'gill_size': 'b', 'gill_color': 'w', 'stalk_shape': 't', 'ring_type': 'p', 'spore_print_color': 'n', 'population': 'v', 'habitat': 'd'}
  -> P('p') = 0.000, true class 'e'
```

## How to read the result
- 97.8% of unseen mushrooms are classified correctly, versus 51.7% for always guessing edible.
- The ratios compare how often a trait value appears among poisonous vs edible training mushrooms (smoothed). A foul odor is about 1745x more common among poisonous ones; an anise or almond odor is far more common among edible ones.
- Odor carries most of the signal: without it accuracy falls to 91.0% and missed poisonous cases rise from 30 to 150 of 981.
- 30 of 981 poisonous test mushrooms were labeled edible, the costly error. In such settings, classify as poisonous whenever the posterior from `predict_proba` exceeds a low threshold (e.g. 0.05) instead of 0.5.

## Limitations
- The independence assumption is false here (traits correlate), so predicted probabilities are over-confident even when the ranking is good.
- Accuracy comes from a single 2031-row split.
- The data are 23 species records from one field guide, not a random sample of mushrooms in the wild. Never use this to decide what to eat.
- Only categorical features are supported; numeric columns would need binning first.
- Values unseen in training are ignored at prediction time.
