# Linear regression (2026-12-29)

Script: [`models/2026-12-29-linear-regression.py`](../models/2026-12-29-linear-regression.py)

## Question
How many miles per gallon does a car lose for every extra 1,000 lb of weight, and does that still hold after accounting for horsepower and model year?

## Who can use it
- Fleet managers and car buyers estimating the fuel cost of heavier vehicles.
- Real-estate or retail analysts relating price or sales to size, age or location features.
- Engineers and scientists quantifying how one measurement responds to others.
- Anyone with a CSV of one numeric outcome and a few numeric predictors who wants an explainable effect size.

## Data
- Source: Auto MPG dataset (UCI Machine Learning Repository / StatLib), served by vega-datasets.
- URL: https://raw.githubusercontent.com/vega/vega-datasets/main/data/cars.json
- License: public data from UCI/StatLib, redistributed in vega-datasets (BSD-3-Clause).
- Retrieved: 2026-12-29.
- Columns used: `mpg`, `weight_lbs`, `horsepower`, `model_year`.
- Rows: 392 cars (model years 1970-1982) after dropping 14 with missing values. Snapshot: `data/2026-12-29-linear-regression.csv` (about 7 KB).

## Method
1. Fit a simple least-squares line of mpg on weight.
2. Fit a multiple regression with weight, horsepower and model year by solving the normal equations (X'X)b = X'y with Gaussian elimination.
3. Compute standard errors from the inverse of X'X, t-statistics, R², adjusted R² and RMSE.
4. Report the weight effect per 1,000 lb with an approximate 95% interval (±1.96 standard errors).

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-29-linear-regression.py
```

Your own CSV (the first feature is the one reported in the answer):

```
python3 models/2026-12-29-linear-regression.py --csv my.csv --target price --features size,age --scale 100
```

`fit_ols`, `predict` and `solve` take plain lists and can be imported.

## Output
```
Question: how much does 'mpg' change per 1000 units of 'weight_lbs'?
n=392 complete rows

Simple model: mpg = 46.22 + -0.00765 * weight_lbs
  R^2=0.693  RMSE=4.32

Multiple model with weight_lbs, horsepower, model_year:
  term                coef   std err       t
  intercept     -1391.0035  100.4114   -13.9
  weight_lbs       -0.0064    0.0004   -15.7
  horsepower       -0.0055    0.0094    -0.6
  model_year        0.7258    0.0507    14.3
  R^2=0.808  adjusted R^2=0.806  RMSE=3.42

Answer: each extra 1000 units of 'weight_lbs' changes 'mpg' by -7.65 on its own,
  and by -6.43 (approx. 95% CI -7.23 to -5.63) holding the other features fixed.
  The model explains 81% of the variation; a row with average features is predicted at 23.4.
  This describes association in this data, not proof of cause.
```

## How to read the result
- Weight alone explains 69% of the variation in mpg: about 7.65 mpg lost per extra 1,000 lb.
- With horsepower and model year included, the weight effect is still large (−6.43 mpg per 1,000 lb, CI −7.23 to −5.63).
- Horsepower adds little once weight is known (t = −0.6, not distinguishable from zero), since heavy cars are also powerful.
- Each later model year adds about 0.73 mpg (t = 14.3), reflecting efficiency improvements over time.
- |t| above about 2 suggests a coefficient is distinguishable from zero. The intercept is large because model year is measured from year 0.

## Limitations
- Only 1970-1982 cars; modern vehicles (hybrids, EVs) are not represented.
- Assumes a linear relationship, constant error variance and independent rows; the weight-mpg curve is somewhat nonlinear.
- Correlated predictors (weight and horsepower) make individual coefficients unstable.
- Confidence intervals use a normal approximation; the results show association, not causation.
