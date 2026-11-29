"""
Synthetic territory generator.

Builds a fictional state ("Serra Clara") split into municipalities using a
Voronoi tessellation clipped by an irregular outline. Coordinates are expressed
as longitude/latitude placed over the open South Atlantic, so the output is a
valid GeoJSON that can be opened in QGIS, ArcGIS, geopandas or GitHub's map
preview without overlapping any real place.

Only numpy/scipy/matplotlib are required (no GDAL / shapely / geopandas).
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path
from scipy.spatial import Voronoi

# Centre of the fictional state (open ocean, South Atlantic)
CENTER_LON, CENTER_LAT = -24.0, -27.0
HALF_W, HALF_H = 3.6, 4.6  # degrees


def _outline(rng: np.random.Generator, n_vertices: int = 360) -> np.ndarray:
    """Irregular, elongated outline built from a randomised radial function."""
    theta = np.linspace(0, 2 * np.pi, n_vertices, endpoint=False)
    r = np.ones_like(theta)
    for k in range(2, 9):
        r += rng.normal(0, 0.14 / k ** 0.6) * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
    # a "bay" on the east coast (where the capital will sit)
    r -= 0.12 * np.exp(-((theta - 0.15) ** 2) / 0.01)
    x = CENTER_LON + HALF_W * r * np.cos(theta)
    y = CENTER_LAT + HALF_H * r * np.sin(theta)
    return np.column_stack([x, y])


def _sample_points(rng, outline_path, n_inside, capital_xy):
    """Points denser near the capital (smaller municipalities in the metro area)."""
    xmin, ymin = outline_path.vertices.min(0)
    xmax, ymax = outline_path.vertices.max(0)
    pts = []
    min_d = 0.16
    tries = 0
    while len(pts) < n_inside and tries < 200_000:
        tries += 1
        p = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
        if not outline_path.contains_point(p):
            continue
        d_cap = np.hypot(*(p - capital_xy))
        # acceptance higher close to the capital and along the east coast
        accept = 0.25 + 0.75 * np.exp(-d_cap / 1.6) + 0.2 * (p[0] > CENTER_LON + 1)
        if rng.uniform() > accept:
            continue
        local_min = min_d * (0.35 + 0.65 * (1 - np.exp(-d_cap / 1.2)))
        if pts and np.min(np.hypot(*(np.array(pts) - p).T)) < local_min:
            continue
        pts.append(p)
    return np.array(pts)


def build_territory(n_municipalities: int = 180, seed: int = 7):
    """
    Returns
    -------
    polygons : list[np.ndarray]   one (k, 2) array of lon/lat vertices per municipality
    centroids : np.ndarray        (n, 2)
    adjacency : set[tuple[int,int]] pairs of municipalities sharing a border
    outline : np.ndarray          state outline vertices
    capital_idx : int
    """
    rng = np.random.default_rng(seed)
    outline = _outline(rng)
    opath = Path(outline)
    capital_xy = np.array([CENTER_LON + HALF_W * 0.80, CENTER_LAT + HALF_H * 0.10])

    inside = _sample_points(rng, opath, n_municipalities, capital_xy)

    # "ghost" seeds outside the outline bound every inner Voronoi cell
    xmin, ymin = outline.min(0) - 1.5
    xmax, ymax = outline.max(0) + 1.5
    gx, gy = np.meshgrid(np.arange(xmin, xmax, 0.22), np.arange(ymin, ymax, 0.22))
    ghosts = np.column_stack([gx.ravel(), gy.ravel()])
    ghosts += rng.normal(0, 0.04, ghosts.shape)
    # keep only ghosts clearly outside the outline
    outside_mask = ~opath.contains_points(ghosts, radius=-0.12)
    ghosts = ghosts[outside_mask & ~opath.contains_points(ghosts)]

    seeds = np.vstack([inside, ghosts])
    vor = Voronoi(seeds)
    n = len(inside)

    polygons = []
    for i in range(n):
        region = vor.regions[vor.point_region[i]]
        if -1 in region or len(region) == 0:  # should not happen thanks to ghosts
            raise RuntimeError("Unbounded Voronoi cell; increase ghost density")
        poly = vor.vertices[region]
        # sort vertices counter-clockwise
        c = poly.mean(0)
        ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
        polygons.append(poly[np.argsort(ang)])

    adjacency = {tuple(sorted(map(int, p))) for p in vor.ridge_points if p[0] < n and p[1] < n}
    centroids = np.array([_polygon_centroid(p) for p in polygons])
    capital_idx = int(np.argmin(np.hypot(*(centroids - capital_xy).T)))

    # state outline = union of cells, approximated by the outer boundary edges
    return polygons, centroids, adjacency, outline, capital_idx


def _polygon_centroid(poly: np.ndarray) -> np.ndarray:
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2
    return np.array([((x + x1) * cross).sum() / (6 * a), ((y + y1) * cross).sum() / (6 * a)])


def polygon_area_km2(poly: np.ndarray) -> float:
    """Approximate area in km² (equirectangular projection at the polygon latitude)."""
    lat0 = np.deg2rad(poly[:, 1].mean())
    x = poly[:, 0] * 111.32 * np.cos(lat0)
    y = poly[:, 1] * 110.57
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def boundary_edges(polygons, adjacency_pairs=None):
    """Edges that belong to exactly one polygon = external state border."""
    from collections import Counter

    cnt = Counter()
    for poly in polygons:
        k = len(poly)
        for a in range(k):
            e = tuple(sorted([tuple(np.round(poly[a], 6)), tuple(np.round(poly[(a + 1) % k], 6))]))
            cnt[e] += 1
    return [e for e, c in cnt.items() if c == 1]
