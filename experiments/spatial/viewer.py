"""
Live map viewer — a pure event-bus subscriber.

Renders the AGENT'S INTERNAL representation (the map it has actually
uncovered, plus the regions it computes over that knowledge) to a PNG, and
serves it through an auto-refreshing HTML page.  This complements
freeciv-web: that shows the real game; this shows what the agent believes
and computes — known/fogged extent, landmasses (with seam-crossing merges),
oceans/lakes, city workable zones, and the civ footprint.

Decoupling: this module is a *subscriber*.  The agent core never imports
it; main.py (the composition root) wires it onto system.event_bus.  It
consumes the agent's own obs->facts lift (agent.oracle.facts_from_obs) and
the shapely region engine (regions.py), so it shows exactly what the agent
represents.  geopandas appears only at the render edge (viz.py).

Update policy: the bus says *when* to redraw (set dirty on map/city/turn
events); the harness supplies the current obs and pumps render_if_dirty().
So we redraw when the agent's spatial knowledge actually changes, not every
step.
"""
from __future__ import annotations

import os
import time
from typing import Any

from agent.oracle import facts_from_obs
from regions import (
    world_from_facts, landmasses, water_bodies,
    city_workable_zones, civ_footprint,
)
from viz import render_regions

LAND_PALETTE = ["#6aa84f", "#a0764e", "#8a8a8a", "#2f6b3a",
                "#b5651d", "#7a9e3f", "#9c7c3c", "#557a55"]

_HTML = """<!doctype html>
<html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{refresh}">
<title>Agent map — {title}</title>
<style>body{{background:#111;color:#ddd;font-family:sans-serif;text-align:center;margin:0;padding:8px}}
img{{max-width:98vw;height:auto;border:1px solid #333}}</style></head>
<body><div>{title} — updated {ts}</div>
<img src="map.png?t={ts}" alt="agent map"></body></html>
"""


class MapViewer:
    """Subscribe to a CognitiveSystem's event bus; render on change."""

    # Event class names that warrant a redraw (matched by name to avoid
    # importing the whole event taxonomy / coupling to it).
    REDRAW_ON = {"TilesDiscovered", "CityCreated", "CityDestroyed",
                 "CityOwnerChanged", "TurnStarted", "GameStarted"}

    def __init__(
        self,
        out_dir: str,
        *,
        wrapx: bool = True,
        wrapy: bool = False,
        refresh_secs: int = 2,
    ) -> None:
        self.out_dir = out_dir
        self.wrapx = wrapx
        self.wrapy = wrapy
        self.refresh_secs = refresh_secs
        self._obs: dict[str, Any] | None = None
        self._dirty = False
        self._turn = 0
        os.makedirs(out_dir, exist_ok=True)
        self._png = os.path.join(out_dir, "map.png")
        self._html = os.path.join(out_dir, "map.html")
        self._write_html()      # so the page exists before the first render

    # ---- bus subscriber -----------------------------------------------------

    def on_event(self, event) -> None:
        """Bus handler: mark dirty on redraw-worthy events."""
        if type(event).__name__ in self.REDRAW_ON:
            self._dirty = True
        self._turn = getattr(event, "turn", self._turn)

    # ---- harness feeds current world ---------------------------------------

    def set_obs(self, obs: dict[str, Any]) -> None:
        """Hand the viewer the current observation (called by the harness)."""
        self._obs = obs

    def render_if_dirty(self) -> bool:
        """Render iff a redraw-worthy event arrived since the last render."""
        if self._dirty and self._obs is not None:
            self.render()
            self._dirty = False
            return True
        return False

    # ---- rendering ----------------------------------------------------------

    def render(self) -> None:
        if self._obs is None:
            return
        terrain = self._obs.get("map", {}).get("terrain")
        if terrain is None:
            return
        xsize, ysize = terrain.shape[:2]

        # Agent's own obs->facts lift (known tiles only); adjacency not needed.
        facts = facts_from_obs(self._obs, wrapx=self.wrapx, wrapy=self.wrapy,
                               include_adjacency=False)
        world = world_from_facts(facts, xsize, ysize, self.wrapx, self.wrapy)

        lands = landmasses(world)
        waters = water_bodies(world)
        zones = city_workable_zones(world)
        foot = civ_footprint(world) if world.cities else None

        fills, legend = [], []
        for r in waters:
            col = "#2b6cb0" if r.meta["class"] == "Ocean" else "#67d3e6"
            fills.append((r.geometry, col, r.meta["class"]))
        for r in lands:
            col = LAND_PALETTE[r.meta["id"] % len(LAND_PALETTE)]
            fills.append((r.geometry, col, f"Landmass #{r.meta['id']}"))
        legend += [(f"{len(lands)} landmasses", "#6aa84f"),
                   ("Ocean", "#2b6cb0"), ("Lake", "#67d3e6")]

        outlines = [(z.geometry, dict(color="black", linewidth=1.2)) for z in zones]
        if foot is not None:
            outlines.append((foot.geometry, dict(color="#ff7f0e", linewidth=2.2)))
            legend += [("city zone", "black"), ("civ footprint", "#ff7f0e")]

        markers = [(x, y, "s", "white") for (x, y) in world.cities]
        markers += [(x, y, "^", "black") for (x, y) in world.units]

        known = len(world.terrain)
        render_regions(
            fills, xsize, ysize, self._png,
            wrapx=self.wrapx, wrapy=self.wrapy,
            outlines=outlines, markers=markers, legend=legend,
            title=f"Agent map — turn {self._turn} — {known}/{xsize * ysize} tiles known",
        )
        self._write_html()

    def _write_html(self) -> None:
        with open(self._html, "w", encoding="utf-8") as f:
            f.write(_HTML.format(refresh=self.refresh_secs,
                                 title=f"turn {self._turn}",
                                 ts=int(time.time())))

    @property
    def html_path(self) -> str:
        return self._html
