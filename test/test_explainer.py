"""
Explanation engine tests.

Demonstrates current capabilities and explicit KB coverage gaps.

Cases:
  1. Successful tile improvement — L1 only, statistical notes
  2. unit_destroyed structural failure — L1 only, L2/L3 absent (KB has no causes)
  3. Successful episode with causal regression warnings — L1 + open question
  4. KB-extended failure — add (causes Combat UnitDestroyed) and
     (prevents MilitaryEscort Combat) as raw facts, show L2/L3 populate
  5. Unknown failure_reason — handled gracefully
"""
from __future__ import annotations

import os
import sys
import time

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from kb import KB
from agent.game_state import GameState
from agent.planner import build_static_db
from agent.experience import open_episode, close_episode, ExperienceBuffer
from agent.explainer import Explainer

# Canonical chain for tile irrigation -> city growth
CHAIN    = ("Irrigation", "TileFood", "FoodProduction", "FoodSurplus", "FoodStock", "CitySize")
LOCATION = (5, 5)

# Minimal snapshot — Irrigation=False at open (not yet built), TileFood=2.0
SNAP_OPEN  = {"_location": LOCATION, "_city_id": None,
               "Irrigation": False, "TileFood": 2.0,
               "FoodProduction": None, "FoodSurplus": None,
               "FoodStock": None, "CitySize": None}
SNAP_CLOSE = {"_location": LOCATION, "_city_id": None,
               "Irrigation": True,  "TileFood": 3.0,
               "FoodProduction": None, "FoodSurplus": None,
               "FoodStock": None, "CitySize": None}


def _open(kind, goal, actor_id, turn_opened):
    return open_episode(kind, goal, actor_id, turn_opened, CHAIN, LOCATION, SNAP_OPEN,
                        t=1000.0 + turn_opened)


def _close_success(xp, actor_id, turn_closed):
    xp.close(actor_id, turn_closed, SNAP_CLOSE, lever_realized=True,
             t=1000.0 + turn_closed)


def _close_destroyed(xp, actor_id, turn_closed, unit_type="Workers", at=(5, 5)):
    xp.close(actor_id, turn_closed, SNAP_OPEN,
             failure=True, failure_reason="unit_destroyed",
             event_context={"unit_type": unit_type, "destroyed_at": at},
             t=1000.0 + turn_closed)


# ---------------------------------------------------------------------------
# Case 1 — Success
# ---------------------------------------------------------------------------

def test_explain_success():
    """Successful episode: L1 populated, statistical notes, nothing to explain."""
    kb = KB().load_dir("knowledge/")
    xp = ExperienceBuffer()
    exp = _open("tile_improvement", ("maximize", "CitySize"), 42, 5)
    xp.add(exp)
    _close_success(xp, 42, 8)
    closed = xp.all_closed()[0]

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    expl = explainer.explain(closed)

    assert expl.success is True
    assert expl.failure_kind is None
    assert expl.is_explicable is False     # nothing to explain for a success
    assert expl.counterfactual_goal is None
    assert expl.statistical_notes["turns_active"] == 3
    assert "wall_seconds" in expl.statistical_notes
    assert expl.statistical_notes["trace_length"] == 2   # open + close entries
    print(expl.summary())
    print("[PASS] explain success")


# ---------------------------------------------------------------------------
# Case 2 — Structural failure, KB has no coverage
# ---------------------------------------------------------------------------

def test_explain_unit_destroyed_no_kb():
    """
    Worker destroyed mid-irrigation.
    L1: detailed effect description using event_context.
    L2: is_explicable=False — KB has no (causes ? UnitDestroyed) rules.
    L3: counterfactual_goal=None.
    open_questions tells us exactly what KB rules are needed.
    """
    kb = KB().load_dir("knowledge/")
    xp = ExperienceBuffer()
    exp = _open("tile_improvement", ("maximize", "CitySize"), 42, 3)
    xp.add(exp)
    _close_destroyed(xp, 42, turn_closed=5, unit_type="Workers", at=(5, 6))
    closed = xp.all_closed()[0]

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    expl = explainer.explain(closed)

    assert expl.success is False
    assert expl.failure_kind == "structural"
    assert expl.proximate_event == "unit_destroyed"
    assert expl.cause_chain == []
    assert expl.is_explicable is False
    assert expl.counterfactual_goal is None

    # Event context should appear in effect description
    assert "Workers" in expl.effect
    assert "(5, 6)" in expl.effect   # destroyed_at
    assert "5" in expl.effect        # turn_closed

    assert len(expl.open_questions) > 0
    assert "causes" in expl.open_questions[0].lower() or "cause" in expl.open_questions[0].lower()

    print(expl.summary())
    print("[PASS] unit_destroyed — is_explicable=False (expected: KB has no causes rules)")


# ---------------------------------------------------------------------------
# Case 3 — Success with causal regression warnings
# ---------------------------------------------------------------------------

def test_explain_success_with_warnings():
    """
    Episode succeeded but goal quantity regressed mid-wait.
    Explanation flags this as an open question for investigation.
    """
    kb = KB().load_dir("knowledge/")
    xp = ExperienceBuffer()
    exp = _open("tile_improvement", ("maximize", "CitySize"), 77, 10)
    xp.add(exp)
    # Inject synthetic causal regression warnings (normally set by _check_causal_health)
    open_exp = xp.get_open(77)
    open_exp.outcome["causal_warnings"] = [
        {"turn": 11, "quantity": "CitySize", "open_value": 3.0, "current_value": 2.0, "delta": -1.0},
        {"turn": 12, "quantity": "CitySize", "open_value": 3.0, "current_value": 2.0, "delta": -1.0},
    ]
    _close_success(xp, 77, 15)
    closed = xp.all_closed()[0]

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    expl = explainer.explain(closed)

    assert expl.success is True
    assert len(expl.open_questions) == 1
    assert "regressed" in expl.open_questions[0].lower()
    assert expl.statistical_notes["causal_regression_count"] == 2

    print(expl.summary())
    print("[PASS] success with causal regression warnings — open question raised")


# ---------------------------------------------------------------------------
# Case 4 — KB-extended: causes + prevents rules populated
# ---------------------------------------------------------------------------

def test_explain_unit_destroyed_with_kb_extension():
    """
    Demonstrates what the explanation engine produces once the KB has
    causes and prevents rules.

    We inject two raw facts into a fresh KB (bypassing the file):
        (causes Combat UnitDestroyed)
        (prevents MilitaryEscort Combat)

    Then explain a unit_destroyed failure — should produce:
        L2 cause_chain = ["Combat"]
        L3 counterfactual_goal = ("minimize", "MilitaryEscort")
    """
    kb = KB().load_dir("knowledge/")

    # Inject the future KB facts directly
    # (In production these would live in knowledge/threat.kif or similar)
    kb.assertions.append(("causes", "Combat", "UnitDestroyed"))
    kb.assertions.append(("prevents", "MilitaryEscort", "Combat"))

    xp = ExperienceBuffer()
    exp = _open("tile_improvement", ("maximize", "CitySize"), 55, 7)
    xp.add(exp)
    _close_destroyed(xp, 55, turn_closed=9, unit_type="Workers", at=(7, 8))
    closed = xp.all_closed()[0]

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    expl = explainer.explain(closed)

    assert expl.success is False
    assert expl.is_explicable is True
    assert "Combat" in expl.cause_chain
    assert expl.counterfactual_goal is not None
    direction, qty = expl.counterfactual_goal
    assert direction == "minimize"
    assert qty == "MilitaryEscort"

    print(expl.summary())
    print(f"[PASS] KB-extended: L2 cause_chain={expl.cause_chain}  L3 goal={expl.counterfactual_goal}")
    print("       (This is what the engine will produce once threat.kif is added)")


# ---------------------------------------------------------------------------
# Case 5 — Unknown failure_reason
# ---------------------------------------------------------------------------

def test_explain_unknown_failure():
    """Graceful handling of a failure reason not yet in the engine."""
    kb = KB().load_dir("knowledge/")
    xp = ExperienceBuffer()
    exp = _open("tile_improvement", ("maximize", "CitySize"), 99, 1)
    xp.add(exp)
    # Close with a reason the engine hasn't seen before
    xp.close(99, 2, SNAP_OPEN, failure=True, failure_reason="game_over",
             t=1002.0)
    closed = xp.all_closed()[0]

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    expl = explainer.explain(closed)

    assert expl.success is False
    assert expl.is_explicable is False
    assert expl.proximate_event == "game_over"
    assert len(expl.open_questions) > 0

    print(expl.summary())
    print("[PASS] unknown failure_reason handled gracefully")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_explain_success,
        test_explain_unit_destroyed_no_kb,
        test_explain_success_with_warnings,
        test_explain_unit_destroyed_with_kb_extension,
        test_explain_unknown_failure,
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
