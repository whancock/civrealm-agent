"""
Integration test: GoalDirectedDecider opens an experience episode when a
worker plans irrigation under a CitySize goal.

The critical precondition: irrigation requires waterAccessible, which requires
an adjacent tile with a WaterSource terrain (Ocean) or WaterSource extra
(River, Irrigation).  The test map has a River extra on tile (4,5), making
tile (5,5) waterAccessible — so the worker at (5,5) has a valid target and
plan_for() returns a plan, which opens an episode.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from kb import KB
from agent.game_state import GameState
from agent.planner import Planner
from agent.goal_context import GoalContext
from agent.decision import GoalDirectedDecider

# _EXTRA_NAMES index 13 = "River"
_RIVER_IDX = 13


def make_obs_with_river(unit_id=42, unit_x=5, unit_y=5):
    """20×20 Grassland map with a River on tile (4,5) — adjacent to (5,5)."""
    terrain    = np.zeros((20, 20), dtype=np.uint16) + 7      # 7 = Grassland
    extras     = np.zeros((20, 20, 35), dtype=bool)
    extras[4, 5, _RIVER_IDX] = True                            # River adjacent to worker
    output     = np.ones((20, 20, 6), dtype=np.uint16) * 2    # TileFood=2 everywhere
    status     = np.ones((20, 20), dtype=np.uint16) * 2       # all visible
    city_owner = np.full((20, 20), 255, dtype=np.uint16)       # no cities

    return {
        "map": {
            "terrain":    terrain,
            "extras":     extras,
            "output":     output,
            "status":     status,
            "city_owner": city_owner,
        },
        "unit": {unit_id: {"x": unit_x, "y": unit_y}},
    }


def test_worker_opens_episode_under_citysize_goal():
    """
    Worker at (5,5) on map with River at (4,5):
      - plan_for() should find (5,5) as irrigatable (waterAccessible via River)
      - decide() should return ('unit', 42, 'irrigation')
      - an Experience episode should be opened with TileFood in state_at_open
    """
    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 42
    obs     = make_obs_with_river(unit_id=unit_id, unit_x=5, unit_y=5)
    game_state.ingest(obs, info={"turn": 0, "available_actions": {}})

    choices = {"irrigation": MagicMock(), "keep_activity": MagicMock()}
    wm = MagicMock()
    wm.current.obs  = obs
    wm.current.turn = 1
    wm.current.available_actions = {"unit": {unit_id: choices}}
    wm.events_of.return_value    = []   # no UnitDestroyed events

    action = decider.decide(wm, kb)

    assert action is not None, "decide() should return an action"
    ctrl, aid, aname = action
    assert ctrl == "unit",   f"ctrl_type should be 'unit', got {ctrl!r}"
    assert aid  == unit_id,  f"actor_id should be {unit_id}, got {aid}"
    assert aname == "irrigation", (
        f"Expected 'irrigation' action, got {aname!r}.  "
        "Check that tiles_for('TileIrrigation') finds waterAccessible tiles."
    )
    print(f"[PASS] action returned: {action}")

    # Episode should be open
    exp = decider._xp.get_open(unit_id)
    assert exp is not None, (
        "Experience episode should be open after decide().  "
        "plan_for() likely returned None — check waterAccessible precondition."
    )
    print(f"[PASS] episode opened: {exp}")

    # State snapshot should contain TileFood
    assert "TileFood" in exp.state_at_open, (
        f"TileFood missing from state_at_open keys: {list(exp.state_at_open)}"
    )
    assert exp.state_at_open["TileFood"] == 2.0, (
        f"TileFood at (5,5) should be 2.0, got {exp.state_at_open['TileFood']!r}"
    )
    print(f"[PASS] state_at_open has TileFood={exp.state_at_open['TileFood']}")

    # chain and location are first-class fields
    assert exp.causal_chain is not None and len(exp.causal_chain) > 0, (
        "causal_chain should be a non-empty tuple"
    )
    assert exp.location is not None, "location should be set"
    print(f"[PASS] causal_chain={exp.causal_chain}  location={exp.location}")

    # 'causal_chain' must NOT appear as a key in state_at_open (it's first-class)
    assert "causal_chain" not in exp.state_at_open, (
        "causal_chain should be a first-class field, not embedded in state_at_open"
    )
    print("[PASS] causal_chain is a first-class field (not in state_at_open)")

    # Irrigation not yet present (episode opened before action executed).
    # The chain element is the causal-graph quantity IrrigationLevel; the
    # snapshot records presence of the Extra (Irrigation) it brings about as
    # a bool — see processes.kif on the quantity/Extra split.
    assert exp.state_at_open.get("IrrigationLevel") == False, (
        f"IrrigationLevel should be False at open time, got {exp.state_at_open.get('IrrigationLevel')!r}"
    )
    print(f"[PASS] IrrigationLevel=False at open (not yet built)")

    print()
    print(f"  id={exp.id}  kind={exp.kind}  goal={exp.goal}")
    print(f"  actor_id={exp.actor_id}  turn_opened={exp.turn_opened}")
    print(f"  state_at_open={exp.state_at_open}")


def test_tiles_for_irrigation_requires_water():
    """
    Confirm that tiles_for('TileIrrigation') returns empty on a dry map
    and non-empty once a River extra is added.

    This is the root-cause isolation test for the episode-not-opened bug.
    """
    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)

    # Dry map — no River, no Ocean
    terrain    = np.zeros((10, 10), dtype=np.uint16) + 7   # Grassland
    extras_dry = np.zeros((10, 10, 35), dtype=bool)
    output     = np.ones((10, 10, 6), dtype=np.uint16) * 2
    status     = np.ones((10, 10), dtype=np.uint16) * 2
    obs_dry = {
        "map": {"terrain": terrain, "extras": extras_dry, "output": output, "status": status},
        "unit": {},
    }
    game_state.ingest(obs_dry, info={"turn": 0, "available_actions": {}})
    dry_tiles = planner.tiles_for("TileIrrigation")
    assert len(dry_tiles) == 0, (
        f"Expected 0 irrigatable tiles on dry map, got {len(dry_tiles)}: {dry_tiles[:5]}"
    )
    print(f"[PASS] dry map -> 0 irrigatable tiles")

    # Wet map — River at (4,5)
    extras_wet = np.zeros((10, 10, 35), dtype=bool)
    extras_wet[4, 5, _RIVER_IDX] = True
    obs_wet = {
        "map": {"terrain": terrain, "extras": extras_wet, "output": output, "status": status},
        "unit": {},
    }
    game_state.ingest(obs_wet, info={"turn": 0, "available_actions": {}})
    wet_tiles = planner.tiles_for("TileIrrigation")
    assert len(wet_tiles) > 0, (
        "Expected irrigatable tiles after adding River extra — "
        "check waterAccessible rule or River WaterSource classification"
    )
    # (4,5) itself has River but may not be Grassland if not set; neighbours should be waterAccessible
    # The worker is not needed for tiles_for (it's map-wide search)
    print(f"[PASS] wet map -> {len(wet_tiles)} irrigatable tiles: {wet_tiles[:5]}")


if __name__ == "__main__":
    tests = [
        test_tiles_for_irrigation_requires_water,
        test_worker_opens_episode_under_citysize_goal,
    ]
    failed = 0
    for t in tests:
        print(f"\n--- {t.__name__} ---")
        try:
            t()
        except Exception as e:
            import traceback
            print(f"[FAIL] {e}")
            traceback.print_exc()
            failed += 1
    print()
    if failed:
        print(f"{failed}/{len(tests)} tests FAILED")
        sys.exit(1)
    else:
        print(f"All {len(tests)} tests passed.")
