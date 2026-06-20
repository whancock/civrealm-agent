"""
Compute and visualize spatial regions with shapely (no geopandas).

    python experiments/spatial/regions_demo.py

World (16x10 cylinder): a continent that crosses the wrap seam (cols
13-15 and 0-2) with an *enclosed lake*, a separate central island, the
surrounding ocean, and three cities.  Exercises every region kind and,
crucially, shows the seam-crossing continent computed as ONE landmass and
the two cities' footprints merging across the seam.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)    # for agent.oracle
sys.path.insert(0, HERE)    # for regions / viz

from regions import (
    world_from_facts, landmasses, water_bodies,
    city_workable_zones, civ_footprint,
)
from viz import render_regions

XSIZE, YSIZE = 16, 10
OUT = os.path.join(HERE, "out")

LAND = {
    # seam-crossing continent (cols 13,14,15 | 0,1,2), (0,4) left as an enclosed lake
    (13, 3): "Hills",     (14, 3): "Grassland", (15, 3): "Grassland",
    (0, 3): "Grassland",  (1, 3): "Plains",     (2, 3): "Hills",
    (13, 4): "Forest",    (14, 4): "Grassland", (15, 4): "Grassland",
    (1, 4): "Grassland",  (2, 4): "Plains",     # (0,4) is the lake
    (13, 5): "Mountains", (14, 5): "Plains",    (15, 5): "Plains",
    (0, 5): "Grassland",  (1, 5): "Desert",     (2, 5): "Hills",
    (14, 6): "Grassland", (15, 6): "Forest",    (0, 6): "Grassland", (1, 6): "Plains",
    # central island
    (7, 4): "Grassland",  (8, 4): "Hills",      (9, 4): "Forest",
    (7, 5): "Grassland",  (8, 5): "Grassland",  (9, 5): "Plains",
    (7, 6): "Plains",     (8, 6): "Grassland",
}
LAKE = {(0, 4)}                       # water fully enclosed by the continent
CITIES = [(1, 4), (14, 5), (8, 5)]
UNITS = {101: (15, 3), 102: (2, 4), 103: (8, 6)}

LAND_PALETTE = ["#6aa84f", "#a0764e", "#8a8a8a", "#2f6b3a"]  # per-landmass


def build_facts():
    facts = []
    for x in range(XSIZE):
        for y in range(YSIZE):
            terr = LAND.get((x, y), "Ocean")     # lake tiles are Ocean too
            facts.append(("terrainOf", (x, y), terr))
    for c in CITIES:
        facts.append(("cityAt", c))
    for uid, t in UNITS.items():
        facts.append(("unitAt", uid, t))
    return facts


def main():
    os.makedirs(OUT, exist_ok=True)
    world = world_from_facts(build_facts(), XSIZE, YSIZE, wrapx=True, wrapy=False)

    lands = landmasses(world)
    waters = water_bodies(world)
    zones = city_workable_zones(world)
    foot = civ_footprint(world)

    # ---- report ----
    print(f"Landmasses: {len(lands)}")
    for r in lands:
        print(f"  #{r.meta['id']}: {r.area:2d} tiles  "
              f"crosses_seam={r.crosses_seam(XSIZE)}  geom={r.geometry.geom_type}")
    print(f"Water bodies: {len(waters)}")
    for r in waters:
        print(f"  #{r.meta['id']}: {r.area:3d} tiles  class={r.meta['class']}  "
              f"crosses_seam={r.crosses_seam(XSIZE)}")
    print(f"City workable zones: {len(zones)} "
          f"(each {[z.area for z in zones]} tiles)")
    print(f"Civ footprint: {foot.area} tiles  "
          f"crosses_seam={foot.crosses_seam(XSIZE)}  geom={foot.geometry.geom_type}")

    # ---- visualize (geopandas only here, at the render boundary) ----
    fills = []          # (geometry, color, label) — water first, land on top
    legend = []
    for r in waters:
        col = "#2b6cb0" if r.meta["class"] == "Ocean" else "#67d3e6"
        fills.append((r.geometry, col, r.meta["class"]))
    for r in lands:
        col = LAND_PALETTE[r.meta["id"] % len(LAND_PALETTE)]
        fills.append((r.geometry, col, f"Landmass #{r.meta['id']}"))
        legend.append((f"Landmass #{r.meta['id']} ({r.area})", col))
    legend += [("Ocean", "#2b6cb0"), ("Lake", "#67d3e6")]

    outlines = [(z.geometry, dict(color="black", linewidth=1.3)) for z in zones]
    outlines.append((foot.geometry, dict(color="#ff7f0e", linewidth=2.4)))
    legend += [("city zone (BFC)", "black"), ("civ footprint", "#ff7f0e")]

    markers = [(x, y, "s", "white") for (x, y) in CITIES]
    markers += [(x, y, "^", "black") for (x, y) in UNITS.values()]

    path = os.path.join(OUT, "regions.png")
    render_regions(fills, XSIZE, YSIZE, path, wrapx=True, wrapy=False,
                   outlines=outlines, markers=markers, legend=legend,
                   title="Computed regions (seam-crossing continent = one landmass)")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
