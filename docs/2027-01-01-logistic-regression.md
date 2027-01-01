# Logistic regression (2027-01-01)

Script: [`models/2027-01-01-logistic-regression.py`](../models/2027-01-01-logistic-regression.py)

## Question
Which routine health measurements (glucose, BMI, age, family history...) raise the odds that a woman has type 2 diabetes, and how well does a simple score separate diabetic from non-diabetic women it has never seen?

## Who can use it
- Clinics and public-health teams building an explainable screening score.
- Marketing or product teams modelling yes/no outcomes such as churn, purchase or click.
- Credit and risk analysts estimating default odds from applicant features.
- Anyone with a CSV containing a 0/1 outcome and numeric predictors.

## Data
- Source: Pima Indians diabetes data (US National Institute of Diabetes and Digestive and Kidney Diseases), as `Pima.tr` and `Pima.te` in the R package MASS, served by Rdatasets.
- URL: https://vincentarelbundock.github.io/Rdatasets/csv/MASS/Pima.tr.csv (and `Pima.te.csv`)
- License: Rdatasets/MASS redistribute it under GPL-2/3; the underlying data is a widely redistributed public research dataset. Verify terms before commercial reuse.
- Retrieved: 2027-01-01.
- Columns used: `npreg` (pregnancies), `glu` (plasma glucose), `bp` (diastolic blood pressure), `skin` (skinfold thickness), `bmi`, `ped` (diabetes pedigree function), `age`, `diabetes` (1 = yes), plus `split` (train/test).
- Rows: 532 (200 train, 332 test), anonymous, no missing values. Snapshot: `data/2027-01-01-logistic-regression.csv` (about 18 KB).

## Method
1. Standardize features (mean 0, SD 1) using the training set.
2. Fit P(y=1) = sigmoid(b0 + b·x) by Newton-Raphson (iteratively reweighted least squares) with a tiny ridge for stability.
3. Standard errors come from the inverse Hessian (Wald 95% intervals); coefficients are exponentiated into odds ratios per +1 SD.
4. Evaluate on the held-out test rows: accuracy, AUC, sensitivity, specificity, precision.

## How to run it
Default:

```
python3 models/2027-01-01-logistic-regression.py
```

Own CSV (0/1 target, numeric features; optional `split` column with `train`/`test`, otherwise every 3rd row is test):

```
python3 models/2027-01-01-logistic-regression.py --csv my.csv --target churn --features age,visits,spend
```

## Output
```
Logistic regression of 'diabetes' on 7 features
Train: 200 rows (68 positive) | Test: 332 rows (109 positive)

feature   odds ratio per +1 SD      95% interval       z   (1 SD)
glu                       2.76     1.81-4.20        4.73   31.59  significant
ped                       1.75     1.17-2.61        2.74   0.31  significant
bmi                       1.67     1.00-2.79        1.95   6.11  not clear
age                       1.57     0.98-2.52        1.86   10.95  not clear
npreg                     1.41     0.92-2.16        1.59   3.36  not clear
bp                        0.95     0.62-1.44       -0.26   11.45  not clear
skin                      0.98     0.58-1.64       -0.09   11.70  not clear

Test accuracy : 80.1% (always predicting the majority class: 67.2%)
Test AUC      : 0.866 (train 0.850; 0.5 = coin flip, 1 = perfect)
Sensitivity   : 60.6%  Specificity: 89.7%  Precision: 74.2%
Confusion (test): TP=66 FP=23 TN=200 FN=43

Answer: 'glu' is the strongest signal; each +1 SD (31.59 units) multiplies the odds of the outcome by 2.76. On unseen rows the score ranks a random positive above a random negative 87% of the time (baseline rate 34%).
```

## How to read the result
An odds ratio above 1 means higher values raise the odds of the outcome, holding other features fixed; the 1 SD column gives the size of one step. Glucose (+31.6 mg/dL per SD) and pedigree function are clearly associated; an interval that includes 1.00 is not clearly distinguishable from no effect. AUC 0.87 on unseen women means good ranking. At the 0.5 threshold the model misses about 4 in 10 diabetics (sensitivity 60.6%); lower the threshold for screening use.

## Limitations
- Association, not causation; the sample is a specific population (Pima women aged 21+), so results may not transfer.
- Linear-in-log-odds assumption; no interactions or non-linear terms.
- Small training set (200 rows) gives wide intervals; features are collinear to some degree (age, pregnancies).
- Only rows with a numeric 0/1 target are used; the 0.5 threshold is not tuned.
