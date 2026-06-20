"""
Process-binning tests.

Verifies the "generalize over an activity's dynamics" path:

  - Experience.process_name is recorded at open_episode() and survives
    to_dict() round-tripping.
  - ExperienceBuffer.by_process() pools episodes by process_name,
    independent of actor/location/time.
  - ExperienceBuffer.process_stats() reduces each pool to success rate,
    average turns-to-complete, and average proximate-quantity delta.
  - Explainer threads a process's stats into statistical_notes as a
    "*_vs_baseline" comparison (the comparative grounding the module
    docstrings describe).

Two pools are exercised:
  - "TileIrrigation": three episodes — two successes (2 and 4 turns,
    TileFood +1.0 each) and one precondition_invalidated failure
    (0 turns; closed against its own opening snapshot, so proximate_delta
    is 0.0 — nothing moved before the plan was abandoned).
  - "CityFounding": one success (1 turn).
"""
from __future__ import annotations

import os
import sys

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from kb import KB
from agent.game_state import GameState
from agent.experience import open_episode, ExperienceBuffer
from agent.explainer import Explainer

CHAIN    = ("Irrigation", "TileFood", "FoodProduction", "FoodSurplus", "FoodStock", "CitySize")
LOCATION = (5, 5)

SNAP_OPEN  = {"_location": LOCATION, "_city_id": None,
               "Irrigation": False, "TileFood": 2.0,
               "FoodProduction": None, "FoodSurplus": None,
               "FoodStock": None, "CitySize": None}
SNAP_CLOSE = {"_location": LOCATION, "_city_id": None,
               "Irrigation": True,  "TileFood": 3.0,
               "FoodProduction": None, "FoodSurplus": None,
               "FoodStock": None, "CitySize": None}

CITY_CHAIN    = ("CityCount",)
CITY_LOCATION = (8, 8)
CITY_SNAP     = {"_location": CITY_LOCATION, "_city_id": None, "CityCount": 0.0}


def test_process_name_recorded_and_serialized():
    """process_name is set at open and present in to_dict()."""
    xp = ExperienceBuffer()
    exp = open_episode(
        "tile_improvement", ("maximize", "CitySize"), 101, 1,
        CHAIN, LOCATION, SNAP_OPEN, t=1000.0,
        process_name="TileIrrigation",
    )
    xp.add(exp)
    assert exp.process_name == "TileIrrigation"
    assert exp.to_dict()["process_name"] == "TileIrrigation"
    assert "TileIrrigation" in repr(exp)
    print(f"[PASS] process_name recorded and serialized: {exp!r}")


def test_default_process_name_is_unknown():
    """Callers that don't pass process_name get 'unknown', not a crash."""
    exp = open_episode(
        "tile_improvement", ("maximize", "CitySize"), 102, 1,
        CHAIN, LOCATION, SNAP_OPEN, t=1000.0,
    )
    assert exp.process_name == "unknown"
    print("[PASS] default process_name is 'unknown'")


def _build_buffer() -> ExperienceBuffer:
    xp = ExperienceBuffer()

    # TileIrrigation #1 — success, 2 turns, TileFood +1.0
    e = open_episode("tile_improvement", ("maximize", "CitySize"), 110, 1,
                      CHAIN, LOCATION, SNAP_OPEN, t=1000.0,
                      process_name="TileIrrigation")
    xp.add(e)
    xp.close(110, 3, SNAP_CLOSE, lever_realized=True, t=1003.0)

    # TileIrrigation #2 — success, 4 turns, TileFood +1.0
    e = open_episode("tile_improvement", ("maximize", "CitySize"), 111, 5,
                      CHAIN, (6, 6), SNAP_OPEN, t=1010.0,
                      process_name="TileIrrigation")
    xp.add(e)
    xp.close(111, 9, SNAP_CLOSE, lever_realized=True, t=1018.0)

    # TileIrrigation #3 — failure, precondition invalidated, 0 turns
    e = open_episode("tile_improvement", ("maximize", "CitySize"), 112, 7,
                      CHAIN, (7, 7), SNAP_OPEN, t=1020.0,
                      process_name="TileIrrigation")
    xp.add(e)
    xp.close(112, 7, SNAP_OPEN, failure=True, failure_reason="precondition_invalidated",
             event_context={"process": "TileIrrigation", "action": "irrigation", "location": (7, 7)},
             t=1020.0)

    # CityFounding — success, 1 turn
    e = open_episode("city_founding", ("maximize", "CityCount"), 200, 1,
                      CITY_CHAIN, CITY_LOCATION, CITY_SNAP, t=1000.0,
                      process_name="CityFounding")
    xp.add(e)
    xp.close(200, 2, CITY_SNAP, city_founded=True, site=CITY_LOCATION, t=1001.0)

    return xp


def test_by_process_groups_independent_of_actor():
    xp = _build_buffer()
    bins = xp.by_process()

    assert set(bins.keys()) == {"TileIrrigation", "CityFounding"}
    assert len(bins["TileIrrigation"]) == 3
    assert len(bins["CityFounding"]) == 1
    assert {e.actor_id for e in bins["TileIrrigation"]} == {110, 111, 112}
    print(f"[PASS] by_process: TileIrrigation pool has {len(bins['TileIrrigation'])} episodes "
          f"from actors {sorted(e.actor_id for e in bins['TileIrrigation'])}")


def test_process_stats_aggregates_dynamics():
    xp = _build_buffer()
    stats = xp.process_stats()

    irr = stats["TileIrrigation"]
    assert irr["n"] == 3
    assert irr["succeeded"] == 2
    assert irr["failed"] == 1
    assert abs(irr["success_rate"] - (2 / 3)) < 1e-9
    # turns_taken recorded for all 3 (2, 4, 0) -> avg = 2.0
    assert abs(irr["avg_turns_taken"] - 2.0) < 1e-9
    # proximate_delta recorded for all 3:
    #   successes: TileFood 2.0 -> 3.0 = +1.0 each
    #   failure:   closed against its own open snapshot = 0.0
    # avg = (1.0 + 1.0 + 0.0) / 3
    assert abs(irr["avg_proximate_delta"] - (2.0 / 3)) < 1e-9
    assert irr["failure_reasons"] == {"precondition_invalidated": 1}

    cf = stats["CityFounding"]
    assert cf["n"] == 1
    assert cf["succeeded"] == 1
    assert cf["success_rate"] == 1.0
    assert abs(cf["avg_turns_taken"] - 1.0) < 1e-9

    print(f"[PASS] process_stats: TileIrrigation={irr}")
    print(f"[PASS] process_stats: CityFounding={cf}")


def test_summary_dict_includes_by_process():
    xp = _build_buffer()
    summary = xp.summary_dict()
    assert "by_process" in summary
    assert set(summary["by_process"].keys()) == {"TileIrrigation", "CityFounding"}
    assert summary["by_process"]["TileIrrigation"]["n"] == 3
    print(f"[PASS] summary_dict.by_process = {summary['by_process']}")


def test_explainer_uses_process_baseline():
    """Explainer.explain_all(..., process_stats=...) adds *_vs_baseline notes."""
    kb = KB().load_dir("knowledge/")
    xp = _build_buffer()
    stats = xp.process_stats()
    closed = xp.all_closed()

    game_state = GameState(kb)
    explainer = Explainer(game_state)
    explanations = {e.episode_id: e for e in explainer.explain_all(closed, process_stats=stats)}

    # Match each Experience to its Explanation by id.
    by_id = {e.id: e for e in closed}

    # baseline avg_proximate_delta == (1.0 + 1.0 + 0.0) / 3
    baseline_delta = 2.0 / 3

    # The fast irrigation success (2 turns, baseline avg 2.0 turns) -> turns_vs_baseline == 0
    fast = by_id[next(e.id for e in closed if e.actor_id == 110)]
    expl_fast = explanations[fast.id]
    assert expl_fast.statistical_notes["process_n"] == 3
    assert abs(expl_fast.statistical_notes["avg_turns_taken_for_process"] - 2.0) < 1e-9
    assert abs(expl_fast.statistical_notes["turns_vs_baseline"] - 0.0) < 1e-9
    # this episode's proximate_delta (1.0) vs the pool average (2/3)
    assert abs(expl_fast.statistical_notes["proximate_delta_vs_baseline"] - (1.0 - baseline_delta)) < 1e-9
    assert abs(expl_fast.statistical_notes["process_success_rate"] - (2 / 3)) < 1e-9

    # The slow irrigation success (4 turns, baseline avg 2.0) -> vs_baseline == +2
    slow = by_id[next(e.id for e in closed if e.actor_id == 111)]
    expl_slow = explanations[slow.id]
    assert abs(expl_slow.statistical_notes["turns_vs_baseline"] - 2.0) < 1e-9

    print(f"[PASS] explainer baseline (fast, 2t):  {expl_fast.statistical_notes}")
    print(f"[PASS] explainer baseline (slow, 4t):  {expl_slow.statistical_notes}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_process_name_recorded_and_serialized,
        test_default_process_name_is_unknown,
        test_by_process_groups_independent_of_actor,
        test_process_stats_aggregates_dynamics,
        test_summary_dict_includes_by_process,
        test_explainer_uses_process_baseline,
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
