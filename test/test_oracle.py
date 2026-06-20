"""
Observation-oracle and external-predicate tests.

Verifies the "outsourced predicate" path:

  - Resolver.register_external() backs a functor with a Python handler;
    goals with that functor dispatch to the handler instead of stored
    clauses, and handler bindings unify like ordinary facts.
  - External predicates compose with rules and negation-as-failure.
  - ObservationOracle answers (valueOf Quantity Entity ?value) for
    Tile/City/Player quantities from a synthetic obs, including city
    enumeration when the entity is unbound and the CitySize deriver.
  - Planner.snapshot_chain produces the same shape of snapshot as before
    the oracle refactor (regression guard for the rerouted reads).
"""
from __future__ import annotations

import os
import sys

from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from kb import KB
from agent.game_state import GameState
from agent.oracle import ObservationOracle, PLAYER_ENTITY
from agent.planner import Planner
from agent.resolver import Database, Resolver, Var, reify


# ---------------------------------------------------------------------------
# Synthetic observation
# ---------------------------------------------------------------------------

def _make_obs() -> dict:
    output = np.zeros((10, 10, 6), dtype=np.uint16)
    output[4, 5, 0] = 3    # food at (4,5)
    output[4, 5, 1] = 2    # shield at (4,5)
    terrain = np.full((10, 10), 7, dtype=np.uint16)   # Grassland everywhere
    status  = np.full((10, 10), 2, dtype=np.uint16)   # all visible
    extras  = np.zeros((10, 10, 34), dtype=bool)
    return {
        "map": {"terrain": terrain, "extras": extras,
                 "output": output, "status": status},
        "city": {
            42: {"x": 4, "y": 4, "prod_food": 8, "surplus_food": 2,
                  "food_stock": 10, "ppl_happy": 1, "ppl_content": 1,
                  "ppl_unhappy": 0, "ppl_angry": 0},
            43: {"x": 9, "y": 9, "prod_food": 5, "surplus_food": 1,
                  "food_stock": 4, "ppl_happy": 0, "ppl_content": 1,
                  "ppl_unhappy": 0, "ppl_angry": 0},
        },
        "player": {"gold": 50, "cities": 2},
        "unit": {},
    }


# ---------------------------------------------------------------------------
# External predicate mechanism (domain-free)
# ---------------------------------------------------------------------------

def test_external_predicate_dispatch():
    """A registered handler answers goals; bindings unify like facts."""
    db = Database()
    r = Resolver(db)

    table = {"a": 1, "b": 2}

    def lookup(args):
        key, _val = args
        if isinstance(key, Var):
            for k, v in table.items():
                yield (k, v)
        elif key in table:
            yield (key, table[key])

    r.register_external("lookup", lookup)

    # Ground key
    results = [reify(Var("v"), s) for s in r.solve([("lookup", "a", Var("v"))])]
    assert results == [1]

    # Unbound key enumerates
    pairs = sorted(
        (reify(Var("k"), s), reify(Var("v"), s))
        for s in r.solve([("lookup", Var("k"), Var("v"))])
    )
    assert pairs == [("a", 1), ("b", 2)]

    # Missing key fails (no solutions)
    assert not list(r.solve([("lookup", "zzz", Var("v"))]))
    print("[PASS] external predicate dispatch: ground, enumerated, and failing modes")


def test_external_predicate_composes_with_rules():
    """External goals work inside rule bodies and under negation."""
    db = Database()
    db.add_fact(("item", "a"))
    db.add_fact(("item", "zzz"))
    # rich(?x) :- item(?x), lookup(?x, ?v)  — only items the handler knows
    db.add_rule(("rich", Var("x")), [("item", Var("x")), ("lookup", Var("x"), Var("v"))])
    r = Resolver(db)
    r.register_external("lookup", lambda args: [("a", 1)] if args[0] == "a" else [])

    assert [reify(Var("x"), s) for s in r.solve([("rich", Var("x"))])] == ["a"]
    # negation-as-failure over an external goal
    assert list(r.solve([("not", ("lookup", "zzz", Var("v")))]))
    print("[PASS] external predicate composes with rules and negation")


# ---------------------------------------------------------------------------
# ObservationOracle
# ---------------------------------------------------------------------------

def _make_oracle() -> ObservationOracle:
    kb = KB().load_dir("knowledge/")
    entity_types = {
        a[1]: a[2] for a in kb.query("isa") if len(a) == 3
    }
    oracle = ObservationOracle(entity_types)
    oracle.update(_make_obs())
    return oracle


def test_oracle_direct_values():
    oracle = _make_oracle()
    assert oracle.value("TileFood", (4, 5)) == 3.0
    assert oracle.value("TileShield", (4, 5)) == 2.0
    assert oracle.value("FoodProduction", 42) == 8.0
    assert oracle.value("CitySize", 42) == 2.0          # derived from citizen counts
    assert oracle.value("GoldTreasury", PLAYER_ENTITY) == 50.0
    assert oracle.value("CityCount", PLAYER_ENTITY) == 2.0
    assert oracle.value("FoodProduction", 999) is None   # unknown city
    assert oracle.value("NoSuchQuantity", (4, 5)) is None
    print("[PASS] oracle direct values: tile, city, derived, player")


def test_valueof_through_resolver():
    """(valueOf Quantity Entity ?v) resolves via the registered handler."""
    oracle = _make_oracle()
    db = Database()
    r = Resolver(db)
    r.register_external("valueOf", oracle.value_of)

    # Point lookup, tile
    v = [reify(Var("v"), s) for s in r.solve([("valueOf", "TileFood", (4, 5), Var("v"))])]
    assert v == [3.0]

    # Point lookup, player (entity unbound binds to PLAYER_ENTITY)
    sols = list(r.solve([("valueOf", "GoldTreasury", Var("e"), Var("v"))]))
    assert len(sols) == 1
    assert reify(Var("e"), sols[0]) == PLAYER_ENTITY
    assert reify(Var("v"), sols[0]) == 50.0

    # City enumeration when entity unbound
    sized = sorted(
        (reify(Var("c"), s), reify(Var("v"), s))
        for s in r.solve([("valueOf", "FoodProduction", Var("c"), Var("v"))])
    )
    assert sized == [(42, 8.0), (43, 5.0)]

    # Unbound quantity fails cleanly (no enumeration over all quantities)
    assert not list(r.solve([("valueOf", Var("q"), (4, 5), Var("v"))]))
    print("[PASS] valueOf through resolver: point, player, enumeration, unbound-quantity")


def test_snapshot_chain_still_works():
    """snapshot_chain produces the pre-refactor snapshot shape via the oracle."""
    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    obs = _make_obs()
    game_state.ingest(obs, info={"turn": 0, "available_actions": {}})

    chain = ("Irrigation", "TileFood", "FoodProduction", "FoodSurplus",
             "FoodStock", "CitySize")
    snap = planner.snapshot_chain(chain, (4, 5))

    assert snap["_location"] == (4, 5)
    assert snap["_city_id"] == 42           # city at (4,4) is within BFC radius
    assert snap["Irrigation"] is False      # no extras asserted
    assert snap["TileFood"] == 3.0
    assert snap["FoodProduction"] == 8.0
    assert snap["FoodSurplus"] == 2.0
    assert snap["FoodStock"] == 10.0
    assert snap["CitySize"] == 2.0
    print(f"[PASS] snapshot_chain via oracle: {snap}")


def test_snapshot_chain_no_city():
    """Tile outside any BFC: city quantities None, tile quantities still read."""
    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    obs = _make_obs()
    del obs["city"][43]                     # keep only the city at (4,4)
    game_state.ingest(obs, info={"turn": 0, "available_actions": {}})

    snap = planner.snapshot_chain(("TileFood", "FoodProduction"), (9, 9))
    assert snap["_city_id"] is None
    assert snap["FoodProduction"] is None
    assert snap["TileFood"] == 0.0
    print(f"[PASS] snapshot_chain outside BFC: {snap}")


# ---------------------------------------------------------------------------
# Tech prerequisites (admitted from the ruleset — knowledge/ruleset.kif)
# ---------------------------------------------------------------------------

def _farmland_obs(techs: dict) -> dict:
    """Grassland tile (4,5) that is irrigated and water-adjacent — so the
    only thing standing between it and TileFarmland is the tech gate."""
    terrain = np.full((8, 8), 7, dtype=np.uint16)   # Grassland
    terrain[4, 4] = 2                               # Ocean -> (4,5) water-accessible
    extras = np.zeros((8, 8, 34), dtype=bool)
    extras[4, 5, 0] = True                          # Irrigation present at (4,5)
    status = np.full((8, 8), 2, dtype=np.uint16)
    return {
        "map": {"terrain": terrain, "extras": extras, "status": status,
                 "output": np.zeros((8, 8, 6), dtype=np.uint16)},
        "city": {}, "unit": {}, "player": {}, "tech": techs,
    }


def test_has_tech_reads_known_techs():
    oracle = _make_oracle()
    oracle.update(_farmland_obs({
        5:  {"name": "Refrigeration", "inv_state": 2},   # known
        9:  {"name": "Bronze Working", "inv_state": 2},  # known, multi-word
        12: {"name": "Railroad", "inv_state": 1},        # researching, not known
    }))
    known = oracle.known_techs()
    assert "Refrigeration" in known
    assert "BronzeWorking" in known          # space normalised away
    assert "Railroad" not in known           # inv_state 1 != KNOWN
    print(f"[PASS] known_techs: {sorted(known)}")


def test_wrapped_adjacency_links_seam():
    """On a cylinder, the x=0 and x=xsize-1 columns are adjacent.

    Mirrors the populate_dynamic adjacency fix: a tile at (0, y) must be
    asserted adjacent to (xsize-1, y) (and its diagonal neighbours), so
    waterAccessible and any adjacency reasoning are correct at the seam.
    """
    from agent.oracle import populate_dynamic, wrapped_neighbors
    from agent.resolver import Database

    # 4x3 fully-visible grassland map.
    xs, ys = 4, 3
    terrain = np.full((xs, ys), 7, dtype=np.uint16)
    status = np.full((xs, ys), 2, dtype=np.uint16)
    obs = {"map": {"terrain": terrain,
                   "extras": np.zeros((xs, ys, 34), dtype=bool),
                   "status": status,
                   "output": np.zeros((xs, ys, 6), dtype=np.uint16)},
           "city": {}, "unit": {}}

    # Cylinder: (0,1) and (3,1) are neighbours.
    db = Database()
    populate_dynamic(db, obs, wrapx=True, wrapy=False)
    adj = {(c.head[1], c.head[2]) for c in db.clauses_for("adjacentTile")}
    assert ((0, 1), (3, 1)) in adj, "seam columns must link under wrapx"
    assert ((3, 1), (0, 1)) in adj
    # Y does not wrap: (0,0) is not adjacent to (0,2).
    assert ((0, 0), (0, 2)) not in adj

    # No wrap: the seam link must be absent (old flat behaviour).
    db2 = Database()
    populate_dynamic(db2, obs, wrapx=False, wrapy=False)
    adj2 = {(c.head[1], c.head[2]) for c in db2.clauses_for("adjacentTile")}
    assert ((0, 1), (3, 1)) not in adj2, "no seam link without wrapx"

    # Helper directly: (0,1) neighbours include the wrapped column.
    nbrs = set(wrapped_neighbors((0, 1), xs, ys, wrapx=True, wrapy=False))
    assert {(3, 0), (3, 1), (3, 2)} <= nbrs
    print(f"[PASS] wrapped adjacency links seam: (0,1)~(3,1) under cylinder")


def test_farmland_gated_by_refrigeration():
    """TileFarmland needs Refrigeration — but the gate now lives at the *plan*
    level, not at candidate generation.

    Since techSatisfied is a fluent (ResearchProject adds it), tiles_for surfaces
    the farmland tile regardless of tech.  What changes with the tech is the
    regressed plan: without Refrigeration the only way to satisfy techSatisfied
    is to research it, which belongs to the *tech* controller — so the plan
    carries a DELEGATE-to-tech step (and plan_for would discard it as not
    self-executable).  With the tech, the unit can do it itself, no delegation.
    """
    from agent.plan import StepKind

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    unit_id = 7

    # No tech: farmland still surfaces as a candidate (techSatisfied is a fluent,
    # dropped from candidate-gen), but regressing it must delegate research.
    game_state.ingest(_farmland_obs({}), info={"turn": 0, "available_actions": {}})
    assert (4, 5) in planner.tiles_for("TileFarmland"), "tile still a candidate (gate is at plan level)"
    steps = planner._plan_steps("TileFarmland", unit_id, (4, 5), "unit")
    assert steps is not None
    assert any(s.kind is StepKind.DELEGATE and s.ctrl_type == "tech" for s in steps), (
        "farmland without Refrigeration must delegate research to the tech controller, "
        f"got {[(s.kind.name, s.ctrl_type) for s in steps]}"
    )

    # With Refrigeration: techSatisfied holds, so no delegation — self-executable.
    game_state.ingest(_farmland_obs({5: {"name": "Refrigeration", "inv_state": 2}}), info={"turn": 0, "available_actions": {}})
    steps = planner._plan_steps("TileFarmland", unit_id, (4, 5), "unit")
    assert steps is not None
    assert not any(s.kind is StepKind.DELEGATE for s in steps), (
        "farmland with Refrigeration should be self-executable, "
        f"got {[(s.kind.name, s.ctrl_type) for s in steps]}"
    )
    print("[PASS] farmland gated by Refrigeration (delegate-to-tech without it, self-executable with it)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_external_predicate_dispatch,
        test_external_predicate_composes_with_rules,
        test_oracle_direct_values,
        test_valueof_through_resolver,
        test_snapshot_chain_still_works,
        test_snapshot_chain_no_city,
        test_has_tech_reads_known_techs,
        test_wrapped_adjacency_links_seam,
        test_farmland_gated_by_refrigeration,
    ]
    failed = 0
    for t in tests:
        print(f"\n{'='*60}")
        print(f"  {t.__name__}")
        print('='*60)
        try:
            t()
        except Exception as e:
            import traceback
            print(f"[FAIL] {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    if failed:
        print(f"{failed}/{len(tests)} tests FAILED")
        sys.exit(1)
    else:
        print(f"All {len(tests)} tests passed.")
