"""
Lift our tile-fact vocabulary into a geopandas GeoDataFrame.

Same one-directional, read-only bridge idea as experiments/gtpyhop: it
consumes the exact ground-fact tuples agent.oracle.populate_dynamic emits
(terrainOf / hasExtra / cityAt / unitAt) and turns them into a
GeoDataFrame with one row per tile, each tile a unit square polygon.

Tiles are kept at their canonical (x, y) grid coordinates.  Map wrap is
NOT folded into the geometry here — a cylinder is still drawn as a flat
rectangle; the seam is marked at render time, and seam-crossing set
operations get ghost copies later.  Distance/adjacency stay in the
oracle's wrap-aware tile math, never in this flat geometry.
"""
from __future__ import annotations

from typing import Iterable

import geopandas as gpd
from shapely.geometry import box

Fact = tuple


def geodf_from_facts(facts: Iterable[Fact]) -> gpd.GeoDataFrame:
    """Build a per-tile GeoDataFrame from our ground-fact tuples.

    Columns: x, y, terrain, extras (comma-joined), is_city, unit (id or
    None), geometry (unit square box).  CRS is left null — this is a game
    grid, not a geographic projection.
    """
    terrain: dict[tuple[int, int], str] = {}
    extras: dict[tuple[int, int], set[str]] = {}
    cities: set[tuple[int, int]] = set()
    units: dict[tuple[int, int], object] = {}

    for f in facts:
        if not f:
            continue
        pred = f[0]
        if pred == "terrainOf":
            terrain[f[1]] = f[2]
        elif pred == "hasExtra":
            extras.setdefault(f[1], set()).add(f[2])
        elif pred == "cityAt":
            cities.add(f[1])
        elif pred == "unitAt":
            units[f[2]] = f[1]          # (unitAt unit_id tile) -> tile keyed

    rows = []
    for tile, terr in terrain.items():
        x, y = tile
        rows.append({
            "x": x,
            "y": y,
            "terrain": terr,
            "extras": ",".join(sorted(extras.get(tile, ()))),
            "is_city": tile in cities,
            "unit": units.get(tile),
            "geometry": box(x, y, x + 1, y + 1),
        })

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=None)
