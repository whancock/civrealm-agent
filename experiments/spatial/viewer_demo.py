"""
Drive the live MapViewer through progressive exploration via the real bus.

    python experiments/spatial/viewer_demo.py

Reuses the regions_demo world but reveals the continent in three stages,
exercising the actual pipeline: EventDetector -> EventBus -> MapViewer ->
wrap-aware region recompute -> PNG/HTML.  The reveal order is chosen to
demonstrate a SEAM-DRIVEN MERGE — the two edge blobs of the continent are
uncovered while the seam columns are still unknown (so they read as two
separate landmasses), then the seam columns are revealed and the blobs
merge into one continent across the wrap.  Landmass count goes 2 -> 3 -> 2.

To simplify the picture (so the landmass story is crisp), ocean is treated
as already-known; only land is revealed in stages.
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from agent.event_bus import EventBus
from agent.events import EventDetector
from agent.oracle import EXTRA_NAMES, TERRAIN_NAMES, facts_from_obs
from agent.perception import perceive
from regions import world_from_facts, landmasses
from regions_demo import CITIES, LAND, UNITS, XSIZE, YSIZE
from viewer import MapViewer

OUT = os.path.join(HERE, "out")
EXTRAS = {(0, 5): ["River"], (1, 4): ["Irrigation"]}

# Cumulative land-reveal stages (everything else is ocean, treated as known).
RIGHT = {t for t in LAND if t[0] in (13, 14)}
LEFT = {t for t in LAND if t[0] in (1, 2)}
SEAM = {t for t in LAND if t[0] in (15, 0)}
ISLAND = {t for t in LAND if t[0] in (7, 8, 9)}
STAGES = [
    ("s1: right edge + island", ISLAND | RIGHT),
    ("s2: + left edge (seam still hidden)", ISLAND | RIGHT | LEFT),
    ("s3: + seam columns -> MERGE", ISLAND | RIGHT | LEFT | SEAM),
]

_T_OCEAN = TERRAIN_NAMES.index("Ocean")


def build_obs(revealed_land: set) -> dict:
    """An obs where all ocean is known and *revealed_land* land tiles are known."""
    terrain = np.full((XSIZE, YSIZE), _T_OCEAN, dtype=np.uint16)
    for (x, y), name in LAND.items():
        terrain[x, y] = TERRAIN_NAMES.index(name)

    status = np.zeros((XSIZE, YSIZE), dtype=np.uint16)
    for x in range(XSIZE):
        for y in range(YSIZE):
            if (x, y) not in LAND or (x, y) in revealed_land:
                status[x, y] = 2          # ocean known; land known only if revealed

    extras = np.zeros((XSIZE, YSIZE, len(EXTRA_NAMES)), dtype=bool)
    for (x, y), names in EXTRAS.items():
        if status[x, y]:
            for n in names:
                extras[x, y, EXTRA_NAMES.index(n)] = True

    city = {i: {"x": x, "y": y} for i, (x, y) in enumerate(CITIES)
            if status[x, y]}
    unit = {uid: {"x": x, "y": y, "type_rule_name": "Settlers"}
            for uid, (x, y) in UNITS.items() if status[x, y]}
    return {"map": {"terrain": terrain, "status": status, "extras": extras},
            "city": city, "unit": unit}


def main():
    os.makedirs(OUT, exist_ok=True)
    bus = EventBus()
    detector = EventDetector()
    viewer = MapViewer(OUT, wrapx=True, wrapy=False)
    bus.subscribe(viewer.on_event)          # all events; viewer filters

    print(f"Live page: {viewer.html_path}")
    prev = None
    counts = []
    for turn, (label, revealed) in enumerate(STAGES, start=1):
        obs = build_obs(revealed)
        info = {"turn": turn, "available_actions": {}}
        curr = perceive(obs, info)

        events = detector.detect(prev, curr)          # -> TilesDiscovered etc.
        viewer.set_obs(obs)
        bus.publish_all(events)                        # -> viewer marks dirty
        viewer.render_if_dirty()                       # -> PNG + HTML
        prev = curr

        # Snapshot this stage's image and report the landmass count.
        snap = os.path.join(OUT, f"explore_{turn}.png")
        shutil.copyfile(os.path.join(OUT, "map.png"), snap)
        world = world_from_facts(
            facts_from_obs(obs, wrapx=True, wrapy=False, include_adjacency=False),
            XSIZE, YSIZE, True, False)
        n = len(landmasses(world))
        counts.append(n)
        n_disc = sum(len(getattr(e, "tiles", ())) for e in events
                     if type(e).__name__ == "TilesDiscovered")
        print(f"  turn {turn}: {label:38s} landmasses={n}  "
              f"tiles_discovered={n_disc}  -> {os.path.basename(snap)}")

    print(f"landmass counts across exploration: {counts}  "
          f"(expected 2 -> 3 -> 2, the last drop a seam merge)")


if __name__ == "__main__":
    main()
