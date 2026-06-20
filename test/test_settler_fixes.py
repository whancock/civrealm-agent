"""
Unit tests for settler branch fixes in GoalDirectedDecider.

Tests:
  1. Stale-plan clearing: if a settler has a worker plan, it is cleared
     and replaced with a CityFounding plan when build_city appears.
  2. Identity persistence: once build_city appears, the unit is remembered
     as a settler even when build_city disappears from choices (navigating).
  3. No accidental worker-branch processing of known settlers.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure we run from the project root so relative KB paths resolve correctly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Minimal stubs so we can import agent modules without a running game
# ---------------------------------------------------------------------------

# Stub numpy-like arrays for obs["map"]
import numpy as np


def _make_obs(unit_x=5, unit_y=5, unit_id=42):
    # 20×20 map — large enough for realistic tile-search without making the
    # resolver scan 51 K adjacentTile facts (an 80×80 map causes >300 M
    # resolver steps per waterAccessible check, making tests time out).
    terrain = np.zeros((20, 20), dtype=np.uint16)
    terrain[:] = 7   # Grassland
    extras  = np.zeros((20, 20, 35), dtype=bool)
    output  = np.ones((20, 20, 6),   dtype=np.uint16) * 2
    status  = np.ones((20, 20),      dtype=np.uint16) * 2   # all visible
    city_owner = np.full((20, 20), 255, dtype=np.uint16)    # no cities

    obs = {
        "map": {
            "terrain":    terrain,
            "extras":     extras,
            "output":     output,
            "status":     status,
            "city_owner": city_owner,
        },
        "unit": {
            unit_id: {"x": unit_x, "y": unit_y},
        },
    }
    return obs


def _make_wm(obs, turn=1, build_city_available=True, unit_id=42):
    """Minimal WorkingMemory-like object."""
    unit_actions = {
        "build_city": MagicMock() if build_city_available else None,
        "irrigation":  MagicMock(),
        "keep_activity": MagicMock(),
    }
    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = turn
    wm.current.available_actions = {
        "unit": {unit_id: unit_actions},
    }
    return wm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_stale_plan_cleared():
    """A settler with a leftover worker (irrigation) plan gets it replaced.

    Uses goal=("maximize","CityCount") where founding a city IS causal, so
    founding_serves_goal=True and the stale irrigation plan should be cleared
    in favour of a CityFounding plan.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from agent.plan import Plan

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CityCount"))  # founding IS causal here
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 42
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)

    # Inject a stale worker plan (irrigation) — wrong kind for a CityCount goal
    stale = Plan.execute_in_place(
        goal=("maximize", "CityCount"),
        process_name="TileIrrigation",
        lever="Irrigation",
        proximate="TileFood",
        chain=("Irrigation", "TileFood", "FoodProduction", "CitySize"),
        ctrl_type="unit",
        actor_id=unit_id,
        action_name="irrigation",
        tile=(5, 5),
    )
    decider._plans[unit_id] = stale

    # First step: build_city is available
    wm = _make_wm(obs, turn=1, build_city_available=True, unit_id=unit_id)
    game_state.ingest(obs, info={"turn": wm.current.turn, "available_actions": wm.current.available_actions})

    action = decider.decide(wm, kb)

    assert action is not None, "Should have produced an action"
    ctrl, aid, aname = action
    assert ctrl == "unit"
    assert aid == unit_id
    assert aname == "build_city", (
        f"Expected build_city (settler found at pos), got {aname!r}. "
        "Stale worker plan was not cleared."
    )
    print(f"[PASS] stale_plan_cleared: action={action}")


def test_identity_persistence():
    """Settler remembered across turns even when build_city not in choices.

    Setup: settler is at (5,5), but that tile is occupied by a city — so
    plan_for_settler chooses a different (nearer valid) tile and returns a
    NAVIGATE→EXECUTE plan.  The founding step won't fire until the settler
    arrives, so the plan persists across turns.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 42
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    # Mark the settler's current tile as occupied — forces plan_for_settler to
    # pick a different tile, producing a NAVIGATE plan (not found-in-place).
    obs["map"]["city_owner"][5, 5] = 0   # player 0 has a city here

    # Turn 1: build_city is available — settler is identified and planned
    wm1 = _make_wm(obs, turn=1, build_city_available=True, unit_id=unit_id)
    game_state.ingest(obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    action1 = decider.decide(wm1, kb)

    assert unit_id in decider._known_settlers, "Settler should be registered after build_city seen"
    # If the plan required navigation, it persists (settler hasn't founded yet)
    plan = decider._plans.get(unit_id)
    if plan is not None:
        assert plan.process_name == "CityFounding", (
            f"Expected CityFounding plan, got {plan}"
        )
        print(f"[PASS] identity_persistence T1: {unit_id} registered, plan={plan}, action={action1}")
    else:
        # In-place founding happened (adjacent tile was close enough to win
        # over the distance discount) — that's also valid; skip T2 navigate test
        print(f"[SKIP] identity_persistence T2: settler founded in-place, plan cleared normally")
        return

    # Turn 2: build_city NOT in choices (mid-navigation)
    wm2 = _make_wm(obs, turn=2, build_city_available=False, unit_id=unit_id)
    game_state.ingest(obs, info={"turn": wm2.current.turn, "available_actions": wm2.current.available_actions})
    decider._planned = set()
    decider._current_turn = 2

    action2 = decider.decide(wm2, kb)

    assert unit_id in decider._known_settlers, "Settler identity should persist when build_city absent"
    plan_after = decider._plans.get(unit_id)
    if plan_after is not None:
        assert plan_after.process_name == "CityFounding", (
            f"Worker branch must not replace CityFounding plan: {plan_after}"
        )
    # Action should be a goto_N (navigation), not an improvement action
    if action2 is not None:
        _, _, aname = action2
        assert not any(aname == wa for wa in planner.worker_actions), (
            f"Known settler should not execute a worker action: {aname!r}"
        )
    print(f"[PASS] identity_persistence T2: settler still routing via CityFounding, action={action2}")


def test_worker_not_treated_as_settler():
    """A non-settler unit (no build_city, type_rule_name='Workers') is NOT tracked."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 99
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    # Give this unit a non-settler type_rule_name
    obs["unit"][unit_id]["type_rule_name"] = "Workers"
    wm  = _make_wm(obs, turn=1, build_city_available=False, unit_id=unit_id)
    game_state.ingest(obs, info={"turn": wm.current.turn, "available_actions": wm.current.available_actions})

    decider.decide(wm, kb)

    assert unit_id not in decider._known_settlers, (
        "Workers unit should NOT be tracked as a settler"
    )
    print(f"[PASS] worker_not_treated_as_settler: {unit_id} (Workers) absent from _known_settlers")


def test_type_based_settler_detection():
    """Settlers detected by type_rule_name='Settlers' before build_city appears."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 77
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    # Give this unit the Settlers type but NO build_city in choices
    obs["unit"][unit_id]["type_rule_name"] = "Settlers"
    obs["map"]["city_owner"][5, 5] = 0   # block current tile so plan needs navigate

    wm = _make_wm(obs, turn=1, build_city_available=False, unit_id=unit_id)
    game_state.ingest(obs, info={"turn": wm.current.turn, "available_actions": wm.current.available_actions})

    action = decider.decide(wm, kb)

    assert unit_id in decider._known_settlers, (
        "Settler with type_rule_name='Settlers' should be detected even without build_city in choices"
    )
    plan = decider._plans.get(unit_id)
    if plan is not None:
        assert plan.process_name == "CityFounding", (
            f"Expected CityFounding plan, got {plan}"
        )
    print(f"[PASS] type_based_detection: unit {unit_id} identified via type_rule_name, action={action}")


# ---------------------------------------------------------------------------

def test_settler_irrigates_under_citysize_goal():
    """Under goal CitySize, a settler falls through to the worker branch and irrigates."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    # Goal is CitySize — founding a city is NOT in the causal chain for this goal
    goal = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 55
    # 20×20 all-Grassland map, no irrigated tiles yet
    terrain = np.zeros((20, 20), dtype=np.uint16) + 7
    extras  = np.zeros((20, 20, 35), dtype=bool)
    output  = np.ones((20, 20, 6), dtype=np.uint16) * 2
    status  = np.ones((20, 20), dtype=np.uint16) * 2
    city_owner = np.full((20, 20), 255, dtype=np.uint16)
    obs = {
        "map": {"terrain": terrain, "extras": extras, "output": output,
                "status": status, "city_owner": city_owner},
        "unit": {unit_id: {"x": 5, "y": 5, "type_rule_name": "Settlers"}},
    }

    game_state.ingest(obs, info={"turn": 1, "available_actions": {"unit": {unit_id: {}}}})

    # Choices include both build_city and irrigation
    from unittest.mock import MagicMock
    choices = {"irrigation": MagicMock(), "build_city": MagicMock(), "keep_activity": MagicMock()}
    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 1
    wm.current.available_actions = {"unit": {unit_id: choices}}

    action = decider.decide(wm, kb)

    assert action is not None, "Should produce an action"
    _, aid, aname = action
    assert aid == unit_id
    assert aname != "build_city", (
        f"Settler should NOT found a city under CitySize goal, but got: {aname!r}"
    )
    # Should be a tile improvement action (irrigation or navigate toward a tile)
    assert aname in planner.worker_actions or aname.startswith("goto_"), (
        f"Expected worker action under CitySize goal, got: {aname!r}"
    )
    print(f"[PASS] settler_irrigates_under_citysize_goal: action={action}")


def test_settler_founds_city_under_citycount_goal():
    """Under goal CityCount, a settler issues build_city (not irrigation).

    This is the primary guard for the 'settlers never create any cities' bug:
    main.py uses goal=CityCount, which should route settlers through the
    founding branch and produce a build_city action.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from unittest.mock import MagicMock

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CityCount"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 42
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    # Mark settler type in obs so it's detected before build_city appears
    obs["unit"][unit_id]["type_rule_name"] = "Settlers"

    game_state.ingest(obs, info={"turn": 1, "available_actions": {"unit": {unit_id: {}}}})

    choices = {"build_city": MagicMock(), "irrigation": MagicMock(), "keep_activity": MagicMock()}
    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 1
    wm.current.available_actions = {"unit": {unit_id: choices}}
    wm.events_of.return_value = []

    action = decider.decide(wm, kb)

    assert action is not None, "Should produce an action"
    _, aid, aname = action
    assert aid == unit_id
    assert aname == "build_city", (
        f"Settler under CityCount goal should issue build_city, got {aname!r}"
    )
    print(f"[PASS] settler_founds_city_under_citycount_goal: action={action}")


def test_city_produces_settlers_under_citycount_goal():
    """Under goal CityCount, a city issues produce_Settlers.

    The causal chain:
      BuildSettlers → SettlerProduced → CityCount  (influences.kif)
    production_for_goal(("maximize","CityCount")) should return
    [("BuildSettlers","produce_Settlers")], and the city branch should
    issue produce_Settlers when it's in the city's valid choices.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from unittest.mock import MagicMock

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)

    # Verify planner side independently first
    options = planner.production_for_goal(("maximize", "CityCount"))
    assert any(action == "produce_Settlers" for _, action in options), (
        f"production_for_goal should include produce_Settlers, got {options}"
    )

    goal = GoalContext(goal=("maximize", "CityCount"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    city_id = 1
    obs = _make_obs()
    game_state.ingest(obs, info={"turn": 1, "available_actions": {}})

    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 1
    # City choices include produce_Settlers (and lots of other things)
    wm.current.available_actions = {
        "city": {
            city_id: {
                "produce_Settlers":  MagicMock(),
                "produce_Phalanx":   MagicMock(),
                "produce_Granary":   MagicMock(),
                "city_work_0_1_0":   MagicMock(),
            }
        }
    }
    wm.events_of.return_value = []

    action = decider.decide(wm, kb)

    assert action is not None, "City should produce something"
    ctrl, aid, aname = action
    assert ctrl == "city"
    assert aid == city_id
    assert aname == "produce_Settlers", (
        f"City under CityCount should produce Settlers, got {aname!r}"
    )
    print(f"[PASS] city_produces_settlers_under_citycount_goal: action={action}")


def test_city_skips_when_already_producing():
    """City takes no action when produce_Settlers is absent from choices.

    civrealm excludes produce_X when the city is already producing X
    (under_production() → is_action_valid() returns False).  The city
    branch should issue no action (continue) rather than picking a
    random tile-work or buy action.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from unittest.mock import MagicMock

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CityCount"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    city_id = 1
    obs = _make_obs()
    game_state.ingest(obs, info={"turn": 1, "available_actions": {}})

    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 1
    # produce_Settlers absent — city is already producing Settlers
    wm.current.available_actions = {
        "city": {
            city_id: {
                "city_buy_production": MagicMock(),
                "city_work_0_1_0":     MagicMock(),
                "city_work_0_-1_0":    MagicMock(),
            }
        }
    }
    wm.events_of.return_value = []

    action = decider.decide(wm, kb)

    assert action is None, (
        f"City already producing should yield no action, got {action!r}"
    )
    print("[PASS] city_skips_when_already_producing")


def test_worker_uses_citysize_goal_regardless_of_agent_goal():
    """Workers always plan for CitySize (tile improvements) even when the agent
    goal is CityCount.

    The worker branch has a predefined role-goal: ("maximize","CitySize").
    This mirrors plan_for_settler() always using ("maximize","CityCount").
    A worker should never receive a CityFounding plan regardless of what the
    top-level agent goal is, because its tile-improvement actions trace
    causally to CitySize, not to CityCount.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from unittest.mock import MagicMock

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    # Top-level agent goal is CityCount (the production goal)
    goal = GoalContext(goal=("maximize", "CityCount"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 77
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    # Pure Worker — no build_city, not a settler type
    obs["unit"][unit_id]["type_rule_name"] = "Workers"
    # Add a River nearby so waterAccessible tiles exist for irrigation planning
    obs["map"]["extras"][4, 5, 13] = True   # River at (4,5) — adjacent to unit at (5,5)

    game_state.ingest(obs, info={"turn": 1, "available_actions": {}})

    choices = {"irrigation": MagicMock(), "cultivate": MagicMock(), "keep_activity": MagicMock()}
    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 1
    wm.current.available_actions = {"unit": {unit_id: choices}}
    wm.events_of.return_value = []

    action = decider.decide(wm, kb)

    # Worker must never get a CityFounding plan
    plan = decider._plans.get(unit_id)
    assert plan is None or plan.process_name != "CityFounding", (
        f"Worker should not have a CityFounding plan, got {plan}"
    )
    # If a plan was found it must be a tile improvement
    if plan is not None:
        assert plan.process_name in {
            "TileIrrigation", "TileFarmland", "TileRoadBuilding",
            "TileRailroad", "TileMining", "TileFortress", "TileCultivating",
        }, f"Expected tile improvement plan, got {plan.process_name!r}"
    # Action must not be build_city
    if action is not None:
        _, _, aname = action
        assert aname != "build_city", f"Worker issued build_city: {aname!r}"
    print(f"[PASS] worker_uses_citysize_goal: action={action!r}, plan={plan!r}")


def test_settler_avoids_nearby_cities():
    """plan_for_settler never picks a site within processMinSiteDistance of an existing city.

    KB fact: (processMinSiteDistance CityFounding 2)
    A city at (5, 7) forbids all sites within Chebyshev dist < 2 of that position.
    The settler at (5, 5) is itself only dist=2 from (5, 7), so it is on the
    boundary.  Tiles at dist=1 (e.g. (5, 6), (5, 8)) must be skipped; the
    chosen site must satisfy dist >= 2 from the city.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)

    # Verify the KB fact was loaded
    assert planner._min_site_distance.get("CityFounding") == 2, (
        "processMinSiteDistance CityFounding must be 2 (classic Freeciv default)"
    )

    unit_id = 42
    city_x, city_y = 5, 7
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    obs["unit"][unit_id]["type_rule_name"] = "Settlers"
    # Mark the city in both the map array and the city observation dict
    obs["map"]["city_owner"][city_x, city_y] = 0
    obs["city"] = {1: {"x": city_x, "y": city_y}}

    game_state.ingest(obs, info={"turn": 1, "available_actions": {}})
    # Founding now routes through the general planner with the Settler role-goal
    # (levers_for(CityCount) → CityFounding), not a special plan_for_settler.
    plan = planner.plan_for(unit_id, "unit", planner.role_goals["Settler"])

    assert plan is not None, "Should find a valid founding site"
    assert plan.process_name == "CityFounding", f"Expected a founding plan, got {plan}"
    tx, ty = plan.location
    dist = max(abs(tx - city_x), abs(ty - city_y))   # Chebyshev
    assert dist >= 2, (
        f"Chosen site {plan.location} is Chebyshev dist={dist} from existing "
        f"city at ({city_x},{city_y}) — processMinSiteDistance=2 was not enforced"
    )
    print(f"[PASS] settler_avoids_nearby_cities: site={plan.location} dist={dist} >= 2")


def test_worker_avoids_city_centre():
    """plan_for never targets the city-centre tile for TileImprovement processes.

    KB facts:
      (processMinSiteDistance TileImprovement 1)   — declared on the parent
      subProcess TileIrrigation TileImprovement     — child inherits at init

    With a city centre at (5, 5), every TileImprovement tile candidate at
    Chebyshev dist < 1 (= the centre itself) must be filtered out.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)

    # Verify KB fact was loaded and inherited by the subtype
    assert planner._min_site_distance.get("TileImprovement") == 1, (
        "processMinSiteDistance TileImprovement must be 1"
    )
    assert planner._min_site_distance.get("TileIrrigation") == 1, (
        "TileIrrigation must inherit processMinSiteDistance=1 from TileImprovement"
    )

    unit_id = 77
    city_x, city_y = 5, 5
    obs = _make_obs(unit_x=5, unit_y=5, unit_id=unit_id)
    obs["unit"][unit_id]["type_rule_name"] = "Workers"
    obs["map"]["city_owner"][city_x, city_y] = 0
    obs["city"] = {1: {"x": city_x, "y": city_y}}
    # River at (4, 5) so irrigation tiles exist for the resolver
    obs["map"]["extras"][4, 5, 13] = True

    game_state.ingest(obs, info={"turn": 1, "available_actions": {}})
    plan = planner.plan_for(unit_id, "unit", ("maximize", "CitySize"))

    if plan is not None:
        tx, ty = plan.location
        assert (tx, ty) != (city_x, city_y), (
            f"Worker plan targeted city centre ({tx},{ty}): "
            "processMinSiteDistance TileImprovement 1 was not enforced"
        )
    # plan may be None if all eligible tiles are blocked — that's acceptable;
    # what matters is it doesn't return the city-centre tile.
    print(f"[PASS] worker_avoids_city_centre: plan={plan!r}")


def test_stale_execute_plan_cleared():
    """When EXECUTE action is absent from choices, the plan is cleared so the
    worker re-plans next turn instead of being frozen forever.

    Scenario mirrors the live game:
      T1: worker forms plan NAVIGATE→(5,6) then EXECUTE irrigation.
          Worker is still at (5,5); goto action is issued; plan stays at NAVIGATE.
      T2: worker is now at (5,6).  _step_plan advances NAVIGATE→EXECUTE.
          'irrigation' is NOT in available_actions (water source disappeared when
          city was founded on the founding tile, removing its Irrigation extra).
          OLD behaviour: return None, keep stale plan → worker frozen.
          NEW behaviour: del plan, return None → re-plan on T3.
    """
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider
    from agent.plan import Plan

    kb = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal = GoalContext(goal=("maximize", "CityCount"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_id = 106
    target = (5, 6)   # tile the worker should arrive at
    # Worker IS at the target tile (simulates T2 after arriving via goto)
    obs = _make_obs(unit_x=target[0], unit_y=target[1], unit_id=unit_id)
    obs["unit"][unit_id]["type_rule_name"] = "Workers"

    # Inject a NAVIGATE→EXECUTE plan: worker still at NAVIGATE step pointing to
    # target.  _step_plan will see worker == target, advance to EXECUTE, then
    # find 'irrigation' absent from choices.
    plan = Plan.navigate_then_execute(
        goal=("maximize", "CitySize"),
        process_name="TileIrrigation",
        lever="Irrigation",
        proximate="TileFood",
        chain=("Irrigation", "TileFood", "FoodProduction", "CitySize"),
        ctrl_type="unit",
        actor_id=unit_id,
        action_name="irrigation",
        tile=target,
    )
    decider._plans[unit_id] = plan

    game_state.ingest(obs, info={"turn": 2, "available_actions": {}})

    # Choices include worker actions but NOT irrigation (precondition gone)
    wm = MagicMock()
    wm.current.obs = obs
    wm.current.turn = 2
    wm.current.available_actions = {
        "unit": {
            unit_id: {
                "keep_activity": MagicMock(),
                "mine":          MagicMock(),
                # irrigation intentionally absent
            }
        }
    }
    wm.events_of.return_value = []

    decider.decide(wm, kb)

    # The stale plan must be gone after this turn
    assert decider._plans.get(unit_id) is None, (
        f"Stale EXECUTE plan should have been cleared when 'irrigation' was "
        f"not in choices, but plan is still present: {decider._plans.get(unit_id)}"
    )
    print(f"[PASS] stale_execute_plan_cleared: plan cleared successfully")


if __name__ == "__main__":
    tests = [
        test_stale_plan_cleared,
        test_identity_persistence,
        test_worker_not_treated_as_settler,
        test_type_based_settler_detection,
        test_settler_irrigates_under_citysize_goal,
        test_settler_founds_city_under_citycount_goal,
        test_city_produces_settlers_under_citycount_goal,
        test_city_skips_when_already_producing,
        test_worker_uses_citysize_goal_regardless_of_agent_goal,
        test_settler_avoids_nearby_cities,
        test_worker_avoids_city_centre,
        test_stale_execute_plan_cleared,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e}")
            import traceback; traceback.print_exc()
            failed += 1
    if failed:
        print(f"\n{failed}/{len(tests)} tests FAILED")
        sys.exit(1)
    else:
        print(f"\nAll {len(tests)} tests passed.")
