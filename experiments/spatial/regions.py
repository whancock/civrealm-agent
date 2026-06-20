"""
Shapely region engine — compute spatial.kif regions from our tile facts.

No geopandas.  A region is a plain shapely (Multi)Polygon built by unioning
unit-square tile boxes.  The subtle part — connectivity across the wrap
seam — is computed in *tile* space using the oracle's wrap-aware
``wrapped_neighbors`` (single source of truth for adjacency), then the
geometry is materialised from the resulting tile-set.

Design rule (see the map-wrapping notes): the **tile-set is the source of
truth** — membership and area are exact and seam-safe.  The shapely
geometry is a derived representation; a seam-crossing region is a
MultiPolygon split at the seam in flat coordinates, which is fine for
area, containment tests, and the outsourced predicates we'll layer on
later.  We deliberately do NOT decide caching vs on-the-fly here; these
are pure functions.

Regions produced (spatial.kif kinds in parentheses):
  - city_workable_zones  (CityWorkableZone)  FatCross, radius-2 minus corners
  - civ_footprint        (CivilizationTerritory)  union of a civ's zones
  - landmasses           (Landmass)   connected components of land
  - water_bodies         (WaterBody)  connected components of water,
                                       classified Ocean vs Lake
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from shapely.geometry import box
from shapely.ops import unary_union

from agent.oracle import wrapped_neighbors

# Normalised terrain names that count as water (Lake is normalised to Ocean
# upstream, but kept here so this is correct if normalisation changes).
WATER_TERRAINS = frozenset({"Ocean", "Lake"})

# FatCross / city workable radius (Chebyshev).  Mirrors spatial.kif
# (regionRadius CityWorkableZone 2).
CITY_RADIUS = 2

# Below this many tiles, an isolated (non-largest) water body is called a
# Lake rather than an Ocean.  Heuristic placeholder — see water_bodies().
LAKE_MAX_TILES = 6


@dataclass(frozen=True)
class Region:
    """A computed spatial region.

    tiles is canonical (x, y) membership (the source of truth); geometry is
    the derived shapely shape; meta carries kind-specific extras (center,
    owner, classification, component id, ...).
    """
    kind: str
    tiles: frozenset
    geometry: object
    meta: dict = field(default_factory=dict)

    @property
    def area(self) -> int:
        """Tile count — exact, seam-safe (unlike geometry.area near the seam)."""
        return len(self.tiles)

    def crosses_seam(self, xsize: int) -> bool:
        """True if the region touches both the first and last x columns."""
        xs = {x for x, _ in self.tiles}
        return 0 in xs and (xsize - 1) in xs


@dataclass
class World:
    """Tile-level facts needed to compute regions, plus map topology."""
    terrain: dict          # (x, y) -> normalised terrain name
    cities: set            # set of city-centre tiles
    units: dict            # (x, y) -> unit id
    xsize: int
    ysize: int
    wrapx: bool = True
    wrapy: bool = False


def world_from_facts(
    facts: Iterable[tuple],
    xsize: int,
    ysize: int,
    wrapx: bool = True,
    wrapy: bool = False,
) -> World:
    """Build a World from our ground-fact tuples (terrainOf/cityAt/unitAt)."""
    terrain: dict = {}
    cities: set = set()
    units: dict = {}
    for f in facts:
        if not f:
            continue
        if f[0] == "terrainOf":
            terrain[f[1]] = f[2]
        elif f[0] == "cityAt":
            cities.add(f[1])
        elif f[0] == "unitAt":
            units[f[2]] = f[1]
    return World(terrain, cities, units, xsize, ysize, wrapx, wrapy)


# ---------------------------------------------------------------------------
# Geometry materialisation
# ---------------------------------------------------------------------------

def materialize(tiles: Iterable[tuple[int, int]]):
    """Union the unit-square boxes of *tiles* into one shapely geometry."""
    return unary_union([box(x, y, x + 1, y + 1) for (x, y) in tiles])


# ---------------------------------------------------------------------------
# City-centred regions
# ---------------------------------------------------------------------------

def _fatcross_tiles(world: World, center: tuple[int, int]) -> frozenset:
    """The 21-tile FatCross around *center*, wrap-aware.

    All tiles within Chebyshev distance CITY_RADIUS except the four far
    corners (|dx| == |dy| == radius).  Coordinates are folded on wrapped
    axes and dropped off-map on non-wrapped axes (poles).
    """
    cx, cy = center
    tiles: set = set()
    for dx in range(-CITY_RADIUS, CITY_RADIUS + 1):
        for dy in range(-CITY_RADIUS, CITY_RADIUS + 1):
            if abs(dx) == CITY_RADIUS and abs(dy) == CITY_RADIUS:
                continue                      # exclude the 4 far corners
            x, y = cx + dx, cy + dy
            if world.wrapx:
                x %= world.xsize
            elif not (0 <= x < world.xsize):
                continue
            if world.wrapy:
                y %= world.ysize
            elif not (0 <= y < world.ysize):
                continue
            tiles.add((x, y))
    return frozenset(tiles)


def city_workable_zone(world: World, center: tuple[int, int]) -> Region:
    tiles = _fatcross_tiles(world, center)
    return Region("CityWorkableZone", tiles, materialize(tiles),
                  {"center": center})


def city_workable_zones(world: World) -> list[Region]:
    return [city_workable_zone(world, c) for c in sorted(world.cities)]


def civ_footprint(world: World, cities: Iterable[tuple[int, int]] | None = None) -> Region:
    """Union of a civilisation's city workable zones (CivilizationTerritory).

    Proxy for the political footprint until we read per-tile ownership
    (obs['map']['tile_owner']); *cities* defaults to every city in the world
    (single-player view).
    """
    centers = list(world.cities if cities is None else cities)
    tiles: set = set()
    for c in centers:
        tiles |= _fatcross_tiles(world, c)
    tiles = frozenset(tiles)
    return Region("CivilizationTerritory", tiles, materialize(tiles),
                  {"cities": sorted(centers)})


# ---------------------------------------------------------------------------
# Geographic regions (connectivity)
# ---------------------------------------------------------------------------

def connected_components(tile_set: frozenset, world: World) -> list[frozenset]:
    """Wrap-aware flood fill: partition *tile_set* into 8-connected components.

    Adjacency uses wrapped_neighbors, so a continent spanning the x-seam is
    a single component (the bug the flat version would split into two).
    """
    remaining = set(tile_set)
    comps: list[frozenset] = []
    while remaining:
        start = next(iter(remaining))
        stack = [start]
        comp: set = set()
        while stack:
            t = stack.pop()
            if t not in remaining:
                continue
            remaining.discard(t)
            comp.add(t)
            for nb in wrapped_neighbors(t, world.xsize, world.ysize,
                                        world.wrapx, world.wrapy):
                if nb in remaining:
                    stack.append(nb)
        comps.append(frozenset(comp))
    return comps


def landmasses(world: World) -> list[Region]:
    """One Region per connected landmass, largest first (meta['id'] = rank)."""
    land = frozenset(t for t, terr in world.terrain.items()
                     if terr not in WATER_TERRAINS)
    comps = sorted(connected_components(land, world), key=len, reverse=True)
    return [Region("Landmass", c, materialize(c), {"id": i, "area": len(c)})
            for i, c in enumerate(comps)]


def water_bodies(world: World) -> list[Region]:
    """One Region per connected water body, classified Ocean vs Lake.

    Classification heuristic (placeholder — meta['class']): the largest
    body is Ocean; any other body of <= LAKE_MAX_TILES is a Lake; larger
    secondary seas are also Ocean.  A more faithful test (enclosure by a
    single landmass, or un-normalising the ruleset's Lake terrain) can
    replace this without touching callers.
    """
    water = frozenset(t for t, terr in world.terrain.items()
                      if terr in WATER_TERRAINS)
    comps = sorted(connected_components(water, world), key=len, reverse=True)
    out: list[Region] = []
    for i, c in enumerate(comps):
        klass = "Ocean" if (i == 0 or len(c) > LAKE_MAX_TILES) else "Lake"
        out.append(Region("WaterBody", c, materialize(c),
                           {"id": i, "area": len(c), "class": klass}))
    return out
