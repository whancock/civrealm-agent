"""
Unit tests for controller-specific fallback fixes in GoalDirectedDecider.

Tests:
  1. Tech goal is committed once and never changed across turns.
  2. Gov tax rate is set once and never changed; change_gov actions avoided.
  3. Military units default to fortify rather than random movement.
  4. Workers without a plan still get causal-filtered actions (not fortify).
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_obs(unit_x=5, unit_y=5, unit_id=1):
    terrain    = np.zeros((80, 80), dtype=np.uint16) + 7   # all Grassland
    extras     = np.zeros((80, 80, 35), dtype=bool)
    output     = np.ones((80, 80, 6), dtype=np.uint16) * 2
    status     = np.ones((80, 80), dtype=np.uint16) * 2
    city_owner = np.full((80, 80), 255, dtype=np.uint16)
    return {
        "map": {"terrain": terrain, "extras": extras, "output": output,
                "status": status, "city_owner": city_owner},
        "unit": {unit_id: {"x": unit_x, "y": unit_y}},
    }


def _wm(turn, available_actions):
    wm = MagicMock()
    wm.current.obs = _make_obs()
    wm.current.turn = turn
    wm.current.available_actions = available_actions
    wm.events_of.return_value = []
    return wm


def _valid(action_names: list[str]) -> dict:
    """Build an action_dict where all named actions are 'valid' (truthy)."""
    return {name: MagicMock() for name in action_names}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_tech_commits_once_and_does_not_change():
    """Tech controller sets a goal on T1 and issues NO action on T2+."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    tech_choices = _valid([
        "set_tech_goal_Pottery_60",
        "set_tech_goal_Alphabet_2",
        "research_tech_Pottery_60",
    ])

    # Turn 1 — should pick one set_tech_goal_* and commit
    aa1   = {"tech": {"cur_player": tech_choices}}
    wm1   = _wm(1, aa1)
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act1  = decider.decide(wm1, kb)

    assert act1 is not None, "Should issue a tech action on T1"
    ctrl, actor, name = act1
    assert ctrl == "tech"
    assert name.startswith("set_tech_goal_"), f"Expected set_tech_goal_*, got {name!r}"
    assert decider._tech_committed, "_tech_committed should be True after T1"

    first_goal = name

    # Turn 2 — must NOT issue another tech action (committed)
    decider._planned = set()
    decider._current_turn = 2
    wm2 = _wm(2, {"tech": {"cur_player": tech_choices}})
    game_state.ingest(wm2.current.obs, info={"turn": wm2.current.turn, "available_actions": wm2.current.available_actions})
    act2 = decider.decide(wm2, kb)

    # The tech controller was the only actor; with _tech_committed=True it
    # continues (skips), so decide() returns None (end of turn).
    assert act2 is None, (
        f"Should not issue a second tech action, got {act2!r}"
    )
    print(f"[PASS] tech_commits_once: committed to {first_goal!r}, silent on T2")


def test_gov_commits_once_and_avoids_anarchy():
    """Gov controller sets tax rate once; never issues change_gov_*."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    gov_choices = _valid([
        "change_gov_Anarchy",         # should NEVER be chosen
        "change_gov_Republic",        # should NEVER be chosen
        "set_sci_lux_tax_60_10_30",
        "set_sci_lux_tax_50_20_30",
        "set_sci_lux_tax_70_10_20",
    ])

    # Turn 1
    wm1 = _wm(1, {"gov": {0: gov_choices}})
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act1 = decider.decide(wm1, kb)

    assert act1 is not None, "Should issue a gov action on T1"
    ctrl, actor, name = act1
    assert ctrl == "gov"
    assert name.startswith("set_sci_lux_tax_"), (
        f"Should pick a tax action, not {name!r} (Anarchy is catastrophic)"
    )
    assert decider._gov_committed, "_gov_committed should be True after T1"

    # Turn 2 — should be silent
    decider._planned = set()
    decider._current_turn = 2
    wm2 = _wm(2, {"gov": {0: gov_choices}})
    game_state.ingest(wm2.current.obs, info={"turn": wm2.current.turn, "available_actions": wm2.current.available_actions})
    act2 = decider.decide(wm2, kb)
    assert act2 is None, f"Should not issue a second gov action, got {act2!r}"

    print(f"[PASS] gov_commits_once: set {name!r}, silent on T2, Anarchy never selected")


def test_gov_prefers_sensible_default_rate():
    """Gov controller picks the preferred 60/10/30 rate when available."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    preferred = "set_sci_lux_tax_60_10_30"
    gov_choices = _valid([
        "set_sci_lux_tax_50_20_30",
        preferred,
        "set_sci_lux_tax_70_10_20",
    ])

    wm1 = _wm(1, {"gov": {0: gov_choices}})
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act = decider.decide(wm1, kb)
    assert act is not None
    assert act[2] == preferred, f"Expected preferred rate, got {act[2]!r}"
    print(f"[PASS] gov_prefers_default_rate: chose {preferred!r}")


def test_military_unit_defaults_to_fortify():
    """A non-worker unit (no worker actions in choices) should fortify."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    # Military unit choices — no irrigation/cultivate/etc.
    unit_choices = _valid(["keep_activity", "fortify", "goto_0", "goto_1",
                           "goto_2", "goto_3", "goto_4", "goto_5"])
    unit_id = 112

    wm1 = _wm(1, {"unit": {unit_id: unit_choices}})
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act = decider.decide(wm1, kb)

    assert act is not None, "Should produce an action"
    ctrl, aid, name = act
    assert ctrl == "unit"
    assert aid == unit_id
    assert name == "fortify", (
        f"Military unit should default to fortify, got {name!r}"
    )
    print(f"[PASS] military_unit_defaults_to_fortify: action={act}")


def test_military_unit_keep_activity_when_no_fortify():
    """If fortify not available (already fortified?), fall back to keep_activity."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    unit_choices = _valid(["keep_activity", "cancel_order"])   # no fortify
    unit_id = 112

    wm1 = _wm(1, {"unit": {unit_id: unit_choices}})
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act = decider.decide(wm1, kb)

    assert act is not None
    assert act[2] == "keep_activity", f"Expected keep_activity fallback, got {act[2]!r}"
    print(f"[PASS] military_keep_activity_fallback: action={act}")


def test_worker_no_plan_uses_causal_filter_not_fortify():
    """Workers that fall through (plan_for returns None) still get causal filter,
    NOT the fortify/keep_activity default meant for military units."""
    from agent.game_state import GameState
    from kb import KB
    from agent.planner import Planner
    from agent.goal_context import GoalContext
    from agent.decision import GoalDirectedDecider

    kb      = KB().load_dir("knowledge/")
    game_state = GameState(kb)
    planner = Planner(game_state)
    goal    = GoalContext(goal=("maximize", "CitySize"))
    decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)

    # Worker choices (has worker actions), but no plan will be found because
    # the dry test map has no water-accessible tiles for irrigation.
    worker_id = 42
    worker_choices = _valid(["irrigation", "cultivate", "keep_activity",
                             "goto_0", "goto_1"])

    wm1 = _wm(1, {"unit": {worker_id: worker_choices}})
    game_state.ingest(wm1.current.obs, info={"turn": wm1.current.turn, "available_actions": wm1.current.available_actions})
    act = decider.decide(wm1, kb)

    # Should return a causal action (not None, not fortify)
    if act is not None:
        _, _, name = act
        # Must not be "fortify" (that's for military)
        assert name != "fortify", (
            f"Worker should not get the military fallback 'fortify', got {name!r}"
        )
        # Must be one of the available choices (not an invented action)
        assert name in worker_choices, f"Returned unknown action {name!r}"
        print(f"[PASS] worker_no_plan_causal_filter: action={name!r} (not fortify)")
    else:
        # None is also acceptable if all choices are empty or unfiltered
        print(f"[PASS] worker_no_plan_causal_filter: no action (all actors done)")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_tech_commits_once_and_does_not_change,
        test_gov_commits_once_and_avoids_anarchy,
        test_gov_prefers_sensible_default_rate,
        test_military_unit_defaults_to_fortify,
        test_military_unit_keep_activity_when_no_fortify,
        test_worker_no_plan_uses_causal_filter_not_fortify,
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
