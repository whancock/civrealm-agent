"""Dump per-tile region data for the exploration stages as JSON (for the UI prototype)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from agent.oracle import facts_from_obs
from regions import (world_from_facts, landmasses, water_bodies,
                     city_workable_zones, civ_footprint)
from viewer_demo import STAGES, build_obs, XSIZE, YSIZE


def stage_data(revealed):
    obs = build_obs(revealed)
    facts = facts_from_obs(obs, wrapx=True, wrapy=False, include_adjacency=False)
    world = world_from_facts(facts, XSIZE, YSIZE, True, False)

    land_of, water_of = {}, {}
    for r in landmasses(world):
        for t in r.tiles:
            land_of[t] = r.meta["id"]
    for r in water_bodies(world):
        for t in r.tiles:
            water_of[t] = r.meta["class"]
    zone_tiles = set()
    for z in city_workable_zones(world):
        zone_tiles |= set(z.tiles)
    foot = civ_footprint(world).tiles if world.cities else frozenset()

    # Compact encoding: terrain -> single char; per-tile flat array
    #   [x, y, terrainChar, landId(-1=water), waterChar('o'/'l'/''), zone, foot]
    tchar = {"Ocean": "O", "Grassland": "G", "Plains": "P", "Hills": "H",
             "Forest": "F", "Mountains": "M", "Desert": "D", "Jungle": "J",
             "Swamp": "S", "Tundra": "T", "Arctic": "A", "Lake": "O"}
    wchar = {"Ocean": "o", "Lake": "l", "": ""}
    tiles = []
    for t, terr in world.terrain.items():
        x, y = t
        tiles.append([x, y, tchar.get(terr, "?"), land_of.get(t, -1),
                      wchar.get(water_of.get(t, ""), ""),
                      1 if t in zone_tiles else 0, 1 if t in foot else 0])
    return {
        "t": tiles,
        "c": [[x, y] for (x, y) in sorted(world.cities)],
        "u": [[x, y] for (x, y) in sorted(world.units)],
        "nl": len(landmasses(world)),
    }


def main():
    out = {"xs": XSIZE, "ys": YSIZE, "st": []}
    for label, revealed in STAGES:
        d = stage_data(revealed)
        d["lb"] = label
        out["st"].append(d)
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
