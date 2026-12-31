# Markov chain (2026-12-31)

Script: [`models/2026-12-31-markov-chain.py`](../models/2026-12-31-markov-chain.py)

## Question
In London, if today is dry, light-rain or heavy-rain, how likely is each state tomorrow and a week from now, how long do spells in a state last, and what share of days falls in each state in the long run?

## Who can use it
- Event, construction and agriculture planners estimating the chance of a rainy day after a dry or wet one.
- Operations analysts modelling customer or machine states (active / idle / failed) from logged sequences.
- Web analysts modelling page-to-page or status-to-status navigation.
- Anyone with an ordered series that can be bucketed into a few states and wants to know how much "yesterday" tells about "tomorrow".

## Data
- Source: Open-Meteo Historical Weather API (ERA5 reanalysis), London (51.51 N, 0.13 W), daily precipitation sum.
- URL: https://archive-api.open-meteo.com/v1/archive?latitude=51.51&longitude=-0.13&start_date=2015-01-01&end_date=2026-11-30&daily=precipitation_sum&timezone=UTC
- License: CC BY 4.0 (attribution to Open-Meteo.com; no key needed).
- Retrieved: 2026-12-31.
- Columns used: `date`, `precip_mm` (only `precip_mm` is read, rows must be in time order).
- Rows: 4352 days, 2015-01-01 to 2026-11-30. Snapshot: `data/2026-12-31-markov-chain.csv` (about 68 KB).

## Method
1. Discretise daily precipitation into states: dry (< 1 mm), light (1–5 mm), heavy (>= 5 mm).
2. Count transitions between consecutive days and normalise each row into probabilities.
3. Multiply the starting distribution by the matrix n times for an n-day forecast.
4. Find the stationary (long-run) distribution by power iteration.
5. Mean spell length of a state is 1 / (1 − P(stay)).

## How to run it
Default (uses the snapshot):

```
python3 models/2026-12-31-markov-chain.py
```

Your own CSV (time-ordered rows, a numeric column):

```
python3 models/2026-12-31-markov-chain.py --csv my.csv --value-col sales --bins 100,500 --names low,mid,high --horizon 3
```

`discretize`, `transition_counts`, `transition_matrix`, `n_step`, `stationary` and `mean_spell_lengths` take plain lists and can be imported.

## Output
```
Question: given today's state of 'precip_mm', what is tomorrow's state, and how sticky are the states?
n=4352 observations; states: dry (<1.0), light (1.0-5.0), heavy (>=5.0)

Transition counts (rows = today, columns = tomorrow):
           dry  light  heavy
dry       2061    470    239
light      491    348    182
heavy      218    203    139

Transition probabilities P(tomorrow | today):
           dry  light  heavy
dry      0.744  0.170  0.086
light    0.481  0.341  0.178
heavy    0.389  0.362  0.248

Forecast 7 steps ahead from each state:
           dry  light  heavy
dry      0.637  0.235  0.129
light    0.637  0.235  0.129
heavy    0.636  0.235  0.129

Long-run share of time (stationary) vs observed share:
  dry     stationary 0.637   observed 0.636   mean spell 3.91 steps
  light   stationary 0.235   observed 0.235   mean spell 1.52 steps
  heavy   stationary 0.129   observed 0.129   mean spell 1.33 steps

Answer:
  After 'dry': most likely next is 'dry' (74%); memory fades after about 7 steps (gap to long run 0.000, 1-step gap 0.107).
  After 'light': most likely next is 'dry' (48%); memory fades after about 7 steps (gap to long run 0.000, 1-step gap 0.156).
  After 'heavy': most likely next is 'dry' (39%); memory fades after about 7 steps (gap to long run 0.000, 1-step gap 0.247).
  A large 1-step gap means today's state is informative; near 0 means tomorrow is independent of today.
```

## How to read the result
- Weather is sticky: after a dry day, 74% of next days are dry, versus 64% overall; after a heavy day, the chance of another wet day (light or heavy) is 61%, versus 36% overall.
- Dry spells last about 3.9 days on average; heavy-rain days rarely come in runs longer than 1–2 days.
- By 7 days ahead the three rows are identical (0.64 / 0.24 / 0.13), so today's weather says nothing about next week; the chain forgets quickly.
- The long-run distribution matches the observed shares, a sanity check on the fit.

## Limitations
- First-order assumption: tomorrow depends only on today, ignoring season, longer streaks and weather fronts.
- Pooling all seasons hides that winter and summer have different transition probabilities; filter your CSV by season for a sharper model.
- State cutoffs (1 mm and 5 mm) are a choice; results change with them.
- Heavy-rain row rests on only 560 transitions, so its probabilities are less precise.
- ERA5 reanalysis precipitation is modelled, not a station gauge reading.
- The script assumes rows are consecutive and in order; gaps are not detected.
