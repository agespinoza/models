# Monte Carlo Pi and Area Estimation (2026-12-23)

Script: [`models/2026-12-23-monte-carlo-pi.py`](../models/2026-12-23-monte-carlo-pi.py)

## Question
If all you can do is ask "is this point inside the region?", how accurately can you estimate the region's area by throwing random points at it? The script checks the idea on pi, then estimates the surface area of 15 real country outlines and compares it with the exact polygon area.

## Who can use it
- GIS analysts needing a quick area (or share-of-area) of an irregular zone, such as a flood extent, a catchment, or a sales territory, when only a point-in-polygon test exists.
- Teachers and students learning Monte Carlo integration and error bars that shrink as 1/sqrt(n).
- Engineers choosing how many random samples they need for a target accuracy.
- Anyone with a CSV of polygon vertices (name, part, lon, lat).

## Data
- Source: Natural Earth, 1:110m Admin-0 countries (via the `nvkelso/natural-earth-vector` GitHub repository).
- URL: https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson
- License: public domain.
- Retrieved: 2026-12-23.
- Snapshot: `data/2026-12-23-monte-carlo-pi.csv`, 1,205 vertex rows for 15 countries (outer rings only; lakes and holes are ignored).
- Columns: `country`, `part` (ring index for multi-part countries), `lon`, `lat` (degrees, rounded to 3 decimals).

## Method
- Pi: random points in the unit square; 4 x (fraction with x²+y² ≤ 1), with a binomial 95% half-width.
- Area: points drawn uniformly in (longitude, sin latitude), an equal-area map, inside the bounding box. Ray casting tests each point against the rings.
- Area = hit fraction x box area x Earth radius² (6371.0088 km); 95% half-width = 1.96 x box area x sqrt(p(1-p)/n).
- "Exact" area: the shoelace formula in the same projection. It is exact for the polygon as drawn in that projection (edges straight in lon/sin-lat), so it measures Monte Carlo error only, not map generalization.
- Seeded (42) for reproducibility.

## How to run it
```bash
python3 models/2026-12-23-monte-carlo-pi.py
python3 models/2026-12-23-monte-carlo-pi.py --csv my.csv --name-col zone --part-col part --lon-col lon --lat-col lat --points 20000
```
Use `--part-col ""` if your CSV has no part column (each name is then one ring).

## Output
```
Step 1 - sanity check: estimating pi with random darts
        100 darts: pi ~ 3.1200 +/- 0.3248   (true error 0.0216)
     10,000 darts: pi ~ 3.1252 +/- 0.0324   (true error 0.0164)
  1,000,000 darts: pi ~ 3.1408 +/- 0.0032   (true error 0.0008)

Step 2 - area of 15 regions with 5,000 random points each
  region            MC area km2   +/- 95%   exact km2   error  inside CI
  Argentina           2,767,704    86,724   2,784,584   -0.6%  yes
  Australia           7,716,384   198,924   7,702,039   +0.2%  yes
  Chile                 828,487    39,006     814,684   +1.7%  yes
  Colombia            1,150,623    34,431   1,156,914   -0.5%  yes
  Egypt               1,001,787    14,782     999,016   +0.3%  yes
  Germany               351,964     7,084     356,100   -1.2%  yes
  Italy                 315,809    14,072     314,589   +0.4%  yes
  Japan                 402,735    24,022     404,335   -0.4%  yes
  Kenya                 594,390    13,627     593,397   +0.2%  yes
  Madagascar            578,198    15,848     591,095   -2.2%  yes
  Poland                309,719     5,607     309,159   +0.2%  yes
  Spain                 505,954    12,685     501,662   +0.9%  yes
  Turkey                801,560    14,400     797,975   +0.4%  yes
  Ukraine               571,441    14,206     570,722   +0.1%  yes
  United Kingdom        250,114     7,946     248,878   +0.5%  yes

Answer: with 5,000 points the typical area error is 0.6% (worst 2.2%); the exact area fell inside the 95% interval for 15 of 15 regions.
Error shrinks like 1/sqrt(points): 4x more points halves it.
```

## How to read the result
- Pi: error falls from ±0.32 (100 darts) to ±0.003 (1,000,000): 100x more darts gives 10x less error.
- Areas: 5,000 points give areas within about 0.6% on average. Every exact value lies inside its 95% interval, so the error bars are trustworthy.
- Thin or ragged shapes (Chile, Madagascar, Japan) have a low hit fraction and wider relative intervals. Add points to tighten them.
- For a target relative error, quadruple the points to halve the error.

## Limitations
- Monte Carlo is slower and noisier than the shoelace formula whenever exact vertices are available; its value is for regions known only through a membership test.
- Rings are assumed not to overlap and holes (lakes, enclaves) are ignored; polygons are treated as straight edges in the projection.
- 110m outlines are coarse, so the "exact" areas differ from official statistics. They are areas of the simplified polygons.
- The 95% interval is a normal approximation; with very few hits it is unreliable.
