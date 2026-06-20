"""
Bridge: our dynamic-fact vocabulary  ->  a GTPyhop State.

This is deliberately one-directional and read-only.  It takes the exact
ground-fact tuples that agent.oracle.populate_dynamic() asserts into the
resolver Database each turn —

    ("terrainOf", (x, y), "Grassland")
    ("hasExtra",  (x, y), "Irrigation")
    ("unitAt",    unit_id, (x, y))
    ("cityAt",    (x, y))

— and folds them into the dict-of-dicts shape GTPyhop expects on a State.
Nothing here imports from agent/ decision code; it only speaks the shared
predicate vocabulary, so the experiment can't perturb the real agent.

GTPyhop State convention (see gtpyhop.State docstring): each state
variable is an attribute holding a dict keyed by an object.  So our
per-tile predicates become tile-keyed dicts, and unit positions become a
unit-keyed dict.
"""
from __future__ import annotations

from typing import Any, Iterable

import gtpyhop


# A "fact" is a tuple whose first element is the predicate name, matching
# the resolver's ground-fact format.
Fact = tuple


def state_from_facts(name: str, facts: Iterable[Fact]) -> gtpyhop.State:
    """Build a GTPyhop State from our ground-fact tuples.

    State variables created:
      terrain[tile] = terrain_name          (one per tile)
      extras[tile]  = set(extra_name, ...)  (zero or more per tile)
      loc[unit]     = tile                  (unit position)
      city[tile]    = True                  (tile occupied by a city)
    """
    s = gtpyhop.State(name)
    s.terrain = {}
    s.extras = {}
    s.loc = {}
    s.city = {}

    for fact in facts:
        if not fact:
            continue
        pred = fact[0]
        if pred == "terrainOf":
            _, tile, terrain = fact
            s.terrain[tile] = terrain
        elif pred == "hasExtra":
            _, tile, extra = fact
            s.extras.setdefault(tile, set()).add(extra)
        elif pred == "unitAt":
            _, unit_id, tile = fact
            s.loc[unit_id] = tile
        elif pred == "cityAt":
            _, tile = fact
            s.city[tile] = True
        # other predicates (adjacentTile, tileFood, …) intentionally ignored:
        # adjacency is recomputed geometrically below; numeric quantities are
        # outsourced in the real agent and not needed for this HTN demo.

    return s


def neighbors(tile: tuple[int, int]) -> list[tuple[int, int]]:
    """8-neighbourhood (Moore) of a tile — mirrors populate_dynamic adjacency."""
    x, y = tile
    return [
        (x + dx, y + dy)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        if not (dx == 0 and dy == 0)
    ]


def describe(state: gtpyhop.State) -> str:
    """Compact human-readable dump of the translated state (for demos)."""
    lines = [f"State '{state.__name__}':"]
    lines.append(f"  units:  {dict(state.loc)}")
    lines.append(f"  cities: {sorted(state.city)}")
    lines.append("  tiles:")
    for tile in sorted(state.terrain):
        extras = sorted(state.extras.get(tile, ()))
        extra_str = f"  +{extras}" if extras else ""
        lines.append(f"    {tile}: {state.terrain[tile]}{extra_str}")
    return "\n".join(lines)
