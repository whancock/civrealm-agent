"""
Render a representative game state to a PNG.

    python experiments/spatial/demo.py

The synthetic world is a small cylinder (xsize=16, ysize=10) whose main
continent deliberately *crosses the wrap seam* — land occupies columns
14, 15, 0, 1 — so the picture shows exactly why adjacency has to fold
across the seam (the two land masses at the left and right edges are one
continent on the cylinder).

No live game needed; the same GeoDataFrame pipeline will accept facts
lifted from a real observation later.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from tiles import geodf_from_facts
from viz import render

XSIZE, YSIZE = 16, 10
OUT = os.path.join(os.path.dirname(__file__), "out")


def build_facts():
    """Hand-build a representative state in our ground-fact vocabulary."""
    facts = []

    # Land columns (seam-crossing continent on the right/left, plus a smaller
    # central island).  Everything else is ocean.
    land = {
        # right+left edge continent (crosses the x=15/0 seam)
        (14, 3): "Hills", (15, 3): "Grassland", (0, 3): "Grassland", (1, 3): "Plains",
        (14, 4): "Forest", (15, 4): "Grassland", (0, 4): "Grassland", (1, 4): "Grassland",
        (15, 5): "Plains", (0, 5): "Plains", (1, 5): "Desert",
        (15, 2): "Mountains", (0, 2): "Hills",
        # central island
        (7, 5): "Grassland", (8, 5): "Grassland", (9, 5): "Plains",
        (7, 6): "Grassland", (8, 6): "Hills", (9, 6): "Forest",
        (8, 4): "Grassland",
    }

    for x in range(XSIZE):
        for y in range(YSIZE):
            terr = land.get((x, y), "Ocean")
            facts.append(("terrainOf", (x, y), terr))

    # A couple of extras (river on the continent, irrigation near a city).
    facts.append(("hasExtra", (0, 4), "River"))
    facts.append(("hasExtra", (15, 4), "Irrigation"))
    facts.append(("hasExtra", (8, 5), "River"))

    # Cities (one on each landmass) and a few units.
    facts.append(("cityAt", (0, 4)))
    facts.append(("cityAt", (8, 5)))
    facts.append(("unitAt", 101, (15, 3)))   # settler on the seam-continent
    facts.append(("unitAt", 102, (1, 5)))
    facts.append(("unitAt", 103, (7, 6)))

    return facts


def main():
    os.makedirs(OUT, exist_ok=True)
    gdf = geodf_from_facts(build_facts())
    path = os.path.join(OUT, "game_map.png")
    render(gdf, path, XSIZE, YSIZE, wrapx=True, wrapy=False,
           title="Representative cylinder map (continent crosses the seam)")
    print(f"tiles: {len(gdf)}  cities: {int(gdf['is_city'].sum())}  "
          f"units: {int(gdf['unit'].notna().sum())}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
