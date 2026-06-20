"""
A tiny HTN domain mirroring two of our KB processes, expressed in GTPyhop.

The point is to see how our world-model concepts map onto GTPyhop's
primitives:

  our concept                     GTPyhop primitive
  ------------------------------  ---------------------------------
  process precondition            the `if` guard inside an action
  processInitiator (action name)  an action function + declare_actions
  terraformable(process, tile)    a precondition predicate (_can_irrigate)
  Plan.navigate_then_execute      a task method returning [move, <recurse>]
  Plan.execute_in_place           a task method returning [<primitive>]

Two tasks are modelled:
  ('achieve_irrigation', unit)  — mirrors TileIrrigation
  ('found_city',         unit)  — mirrors CityFounding

Selection of *which* tile is deterministic (nearest viable), mirroring our
single-best-tile scorer.  GTPyhop could instead backtrack over tiles if we
declared several methods or returned alternatives — noted but not used, to
keep the first look simple.
"""
from __future__ import annotations

import gtpyhop

from representation import neighbors

domain = gtpyhop.Domain(__name__)


# --- domain vocabulary (mirrors KB constants) -------------------------------

IRRIGATABLE_TERRAIN = {"Grassland", "Plains", "Desert"}
LAND_TERRAIN = {"Grassland", "Plains", "Desert", "Hills", "Forest", "Tundra"}
WATER_SOURCE_TERRAIN = {"Ocean", "Lake"}
WATER_SOURCE_EXTRA = {"River", "Irrigation"}
MIN_CITY_DISTANCE = 2   # mirrors processMinSiteDistance CityFounding 2


# --- precondition predicates (mirror rules.kif) -----------------------------

def _water_accessible(state, tile) -> bool:
    for adj in neighbors(tile):
        if state.terrain.get(adj) in WATER_SOURCE_TERRAIN:
            return True
        if state.extras.get(adj, set()) & WATER_SOURCE_EXTRA:
            return True
    return False


def _can_irrigate(state, tile) -> bool:
    """Mirror of (terraformable TileIrrigation ?tile)."""
    extras = state.extras.get(tile, set())
    return (
        state.terrain.get(tile) in IRRIGATABLE_TERRAIN
        and "Irrigation" not in extras
        and "Farmland" not in extras
        and tile not in state.city
        and _water_accessible(state, tile)
    )


def _can_found(state, tile) -> bool:
    """Mirror of valid-founding-site test in plan_for_settler."""
    if state.terrain.get(tile) not in LAND_TERRAIN:
        return False
    if tile in state.city:
        return False
    for c in state.city:
        if max(abs(tile[0] - c[0]), abs(tile[1] - c[1])) < MIN_CITY_DISTANCE:
            return False
    return True


def _chebyshev(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _nearest(origin, tiles):
    """Deterministic single-best-tile pick (mirrors score_candidate: nearest)."""
    return min(tiles, key=lambda t: _chebyshev(origin, t)) if tiles else None


# --- actions (primitives; mirror processInitiator) --------------------------

def move(state, unit, dest):
    """One-shot reposition (abstracts pathing — like our navigate step)."""
    if dest in state.terrain and state.terrain[dest] in LAND_TERRAIN:
        state.loc[unit] = dest
        return state


def irrigate(state, unit, tile):
    """Mirror of the 'irrigation' action / TileIrrigation result."""
    if state.loc.get(unit) == tile and _can_irrigate(state, tile):
        state.extras.setdefault(tile, set()).add("Irrigation")
        return state


def build_city(state, unit, tile):
    """Mirror of the 'build_city' action / CityFounding result."""
    if state.loc.get(unit) == tile and _can_found(state, tile):
        state.city[tile] = True
        return state


gtpyhop.declare_actions(move, irrigate, build_city)


# --- task methods (mirror Plan.execute_in_place / navigate_then_execute) ----

def irrigate_in_place(state, unit):
    """If the unit already stands on an irrigable tile, just irrigate."""
    here = state.loc.get(unit)
    if here is not None and _can_irrigate(state, here):
        return [("irrigate", unit, here)]


def navigate_then_irrigate(state, unit):
    """Else pick the nearest irrigable tile, move there, then irrigate."""
    here = state.loc.get(unit)
    candidates = [t for t in state.terrain if _can_irrigate(state, t)]
    target = _nearest(here, candidates)
    if target is not None:
        return [("move", unit, target), ("irrigate", unit, target)]


gtpyhop.declare_task_methods("achieve_irrigation",
                             irrigate_in_place, navigate_then_irrigate)


def found_in_place(state, unit):
    here = state.loc.get(unit)
    if here is not None and _can_found(state, here):
        return [("build_city", unit, here)]


def navigate_then_found(state, unit):
    here = state.loc.get(unit)
    candidates = [t for t in state.terrain if _can_found(state, t)]
    target = _nearest(here, candidates)
    if target is not None:
        return [("move", unit, target), ("build_city", unit, target)]


gtpyhop.declare_task_methods("found_city",
                             found_in_place, navigate_then_found)
