"""Daily model 2026-12-23: Monte Carlo Pi and Area Estimation (pure Python, no dependencies).

Real question: how large is a country (or any region drawn as a polygon), if all you can do is
ask "is this point inside?" Throwing random darts at a bounding box and counting the hits is
the same trick that estimates pi (darts in a square vs. its inscribed circle). Here the trick
is first checked on pi and then used to estimate the surface area of 15 real country outlines
in km2, with a 95% error bar, and compared with the exact polygon area.

Data: Natural Earth 1:110m country boundaries (public domain), snapshot in
data/2026-12-23-monte-carlo-pi.csv (columns country, part, lon, lat).
Method: points are drawn uniformly in (longitude, sin(latitude)), which is an equal-area map
(Lambert cylindrical), so hit fraction x bounding-box area = area on the sphere.

Run: python3 models/2026-12-23-monte-carlo-pi.py
Own data: python3 models/2026-12-23-monte-carlo-pi.py --csv my.csv --name-col country \
    --part-col part --lon-col lon --lat-col lat --points 20000
(--part-col is optional; rows of one name+part form one ring, in order.)
"""

import argparse
import csv
import math
import os
import random

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "2026-12-23-monte-carlo-pi.csv")
EARTH_RADIUS_KM = 6371.0088
Z95 = 1.96


def estimate_pi(n, rng):
    """Estimate pi from n random points in the unit square (quarter circle hits * 4 / n).

    Returns (estimate, 95% half-width)."""
    hits = sum(1 for _ in range(n) if rng.random() ** 2 + rng.random() ** 2 <= 1.0)
    p = hits / n
    return 4 * p, 4 * Z95 * math.sqrt(p * (1 - p) / n)


def point_in_ring(x, y, ring):
    """Ray-casting test: is (x, y) inside the polygon ring, a list of (x, y) vertices?"""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def project(lon, lat):
    """Equal-area coordinates (longitude in radians, sin latitude) of a lon/lat in degrees."""
    return math.radians(lon), math.sin(math.radians(lat))


def exact_area_km2(rings):
    """Exact area (km2) of non-overlapping rings of (lon, lat) degrees, by the shoelace formula
    in the equal-area projection."""
    total = 0.0
    for ring in rings:
        pts = [project(lon, lat) for lon, lat in ring]
        s = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                for i in range(len(pts)))
        total += abs(s) / 2
    return total * EARTH_RADIUS_KM ** 2


def monte_carlo_area_km2(rings, n, rng):
    """Estimate the area (km2) of a multi-ring region with n random points.

    Returns (area, 95% half-width, hit fraction)."""
    proj = [[project(lon, lat) for lon, lat in ring] for ring in rings]
    boxes = [(min(p[0] for p in r), max(p[0] for p in r), min(p[1] for p in r), max(p[1] for p in r))
             for r in proj]
    x0, x1 = min(b[0] for b in boxes), max(b[1] for b in boxes)
    y0, y1 = min(b[2] for b in boxes), max(b[3] for b in boxes)
    hits = 0
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        for ring, (a, b, c, d) in zip(proj, boxes):
            if a <= x <= b and c <= y <= d and point_in_ring(x, y, ring):
                hits += 1
                break
    p = hits / n
    box = (x1 - x0) * (y1 - y0) * EARTH_RADIUS_KM ** 2
    return p * box, Z95 * box * math.sqrt(p * (1 - p) / n), p


def load_regions(path, name_col, part_col, lon_col, lat_col):
    """Read a CSV into {name: [ring, ...]} where ring is a list of (lon, lat)."""
    regions = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            part = row[part_col] if part_col else "0"
            rings = regions.setdefault(row[name_col], {})
            rings.setdefault(part, []).append((float(row[lon_col]), float(row[lat_col])))
    return {name: list(parts.values()) for name, parts in regions.items()}


def main():
    ap = argparse.ArgumentParser(description="Monte Carlo estimation of pi and polygon areas.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--name-col", default="country")
    ap.add_argument("--part-col", default="part")
    ap.add_argument("--lon-col", default="lon")
    ap.add_argument("--lat-col", default="lat")
    ap.add_argument("--points", type=int, default=5000, help="random points per region")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print("Step 1 - sanity check: estimating pi with random darts")
    for n in (100, 10_000, 1_000_000):
        est, hw = estimate_pi(n, rng)
        print(f"  {n:>9,} darts: pi ~ {est:.4f} +/- {hw:.4f}   (true error {abs(est - math.pi):.4f})")

    regions = load_regions(args.csv, args.name_col, args.part_col or None, args.lon_col, args.lat_col)
    print(f"\nStep 2 - area of {len(regions)} regions with {args.points:,} random points each")
    print(f"  {'region':<16}{'MC area km2':>13}{'+/- 95%':>10}{'exact km2':>12}{'error':>8}  inside CI")
    covered = 0
    errors = []
    for name, rings in sorted(regions.items()):
        est, hw, _ = monte_carlo_area_km2(rings, args.points, rng)
        exact = exact_area_km2(rings)
        err = (est - exact) / exact * 100
        ok = abs(est - exact) <= hw
        covered += ok
        errors.append(abs(err))
        print(f"  {name:<16}{est:>13,.0f}{hw:>10,.0f}{exact:>12,.0f}{err:>+7.1f}%  {'yes' if ok else 'no'}")

    print(f"\nAnswer: with {args.points:,} points the typical area error is "
          f"{sum(errors) / len(errors):.1f}% (worst {max(errors):.1f}%); the exact area fell inside "
          f"the 95% interval for {covered} of {len(regions)} regions.")
    print("Error shrinks like 1/sqrt(points): 4x more points halves it.")


if __name__ == "__main__":
    main()
