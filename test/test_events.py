"""
Event-detection tests — focused on map exploration (TilesDiscovered).

Verifies the "announce newly-uncovered tiles" path:

  - The first observation reports its initially-known tiles as one
    TilesDiscovered batch (alongside GameStarted).
  - Subsequent reveals emit only the delta (tiles newly known this step).
  - A step that reveals nothing emits no TilesDiscovered.
  - Fogging (status 2 -> 1) does NOT re-announce already-known terrain.
  - The discovery diff is independent of prev (the map obs is a live
    reference), so it works even when the same obs object is reused.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from agent.event_bus import EventBus
from agent.events import (
    EventDetector, GameStarted, MapEvent, TilesDiscovered,
    TurnStarted, UnitCreated,
)
from agent.perception import perceive


def _percept(status: np.ndarray, turn: int):
    """Minimal percept carrying just a map status array."""
    obs = {"map": {"status": status}}
    info = {"turn": turn, "available_actions": {}}
    return perceive(obs, info)


def _status(xs: int, ys: int, visible: set[tuple[int, int]]) -> np.ndarray:
    arr = np.zeros((xs, ys), dtype=np.uint16)
    for (x, y) in visible:
        arr[x, y] = 2          # 2 = visible
    return arr


def _discovered(events) -> set[tuple[int, int]]:
    out: set = set()
    for e in events:
        if isinstance(e, TilesDiscovered):
            out |= set(e.tiles)
    return out


def test_initial_reveal_reported():
    det = EventDetector()
    start = {(1, 1), (1, 2), (2, 1)}
    events = det.detect(None, _percept(_status(5, 5, start), turn=1))
    assert any(isinstance(e, GameStarted) for e in events)
    assert _discovered(events) == start
    assert det.known_tile_count == 3
    print(f"[PASS] initial reveal reported: {sorted(start)}")


def test_incremental_reveal_delta_only():
    det = EventDetector()
    p1 = _percept(_status(5, 5, {(1, 1), (1, 2)}), turn=1)
    det.detect(None, p1)

    # Reveal two more tiles; only the delta should be announced.
    p2 = _percept(_status(5, 5, {(1, 1), (1, 2), (3, 3), (3, 4)}), turn=2)
    events = det.detect(p1, p2)
    assert _discovered(events) == {(3, 3), (3, 4)}
    assert det.known_tile_count == 4
    print("[PASS] incremental reveal announces delta only")


def test_no_reveal_no_event():
    det = EventDetector()
    p1 = _percept(_status(5, 5, {(0, 0), (0, 1)}), turn=1)
    det.detect(None, p1)
    p2 = _percept(_status(5, 5, {(0, 0), (0, 1)}), turn=2)
    events = det.detect(p1, p2)
    assert not any(isinstance(e, TilesDiscovered) for e in events)
    print("[PASS] no reveal -> no TilesDiscovered")


def test_fogging_does_not_reannounce():
    det = EventDetector()
    p1 = _percept(_status(5, 5, {(2, 2), (2, 3)}), turn=1)
    det.detect(None, p1)
    # (2,2) drops to fogged (1), (2,3) stays visible — terrain still known.
    fogged = np.zeros((5, 5), dtype=np.uint16)
    fogged[2, 2] = 1
    fogged[2, 3] = 2
    events = det.detect(p1, _percept(fogged, turn=2))
    assert not any(isinstance(e, TilesDiscovered) for e in events)
    assert det.known_tile_count == 2
    print("[PASS] fogging does not re-announce known terrain")


# ---------------------------------------------------------------------------
# Event bus (pub/sub)
# ---------------------------------------------------------------------------

def test_bus_type_filtering_and_hierarchy():
    """Subscribers receive only matching types; base-class subs get subclasses."""
    bus = EventBus()
    all_seen, map_seen, unit_seen = [], [], []
    bus.subscribe(all_seen.append)                       # everything
    bus.subscribe(map_seen.append, MapEvent)             # base class
    bus.subscribe(unit_seen.append, UnitCreated)

    e_tiles = TilesDiscovered(turn=1, tiles=((0, 0),), total_known=1)
    e_turn = TurnStarted(turn=2)
    e_unit = UnitCreated(turn=2, unit_id=5, unit_type="Settlers", owner=0, x=1, y=1)
    bus.publish_all([e_tiles, e_turn, e_unit])

    assert all_seen == [e_tiles, e_turn, e_unit]
    assert map_seen == [e_tiles]            # TilesDiscovered isa MapEvent; TurnStarted not
    assert unit_seen == [e_unit]
    print("[PASS] bus type filtering + base-class hierarchy")


def test_bus_isolates_handler_errors():
    """A throwing subscriber is logged and skipped; others still fire."""
    bus = EventBus()
    good = []

    def boom(_evt):
        raise RuntimeError("subscriber blew up")

    bus.subscribe(boom)
    bus.subscribe(good.append)
    bus.publish(TurnStarted(turn=1))        # must not raise
    assert len(good) == 1
    print("[PASS] bus isolates handler errors")


def test_bus_unsubscribe():
    bus = EventBus()
    seen = []
    h = bus.subscribe(seen.append)
    bus.publish(TurnStarted(turn=1))
    bus.unsubscribe(h)
    bus.publish(TurnStarted(turn=2))
    assert len(seen) == 1
    print("[PASS] bus unsubscribe")


def test_cognitive_system_publishes():
    """CognitiveSystem.step publishes detected events to its bus."""
    from agent.cognitive_system import CognitiveSystem
    from agent.decision import Decider

    class NullDecider(Decider):
        def decide(self, wm, kb):
            return None

    received = []
    system = CognitiveSystem(kb=None, decider=NullDecider())
    system.event_bus.subscribe(received.append, MapEvent)

    status = _status(4, 4, {(1, 1), (2, 2)})
    system.step({"map": {"status": status}}, {"turn": 1, "available_actions": {}})

    assert any(isinstance(e, TilesDiscovered) for e in received)
    assert set(received[0].tiles) == {(1, 1), (2, 2)}
    print("[PASS] CognitiveSystem publishes events to the bus")


if __name__ == "__main__":
    tests = [
        test_initial_reveal_reported,
        test_incremental_reveal_delta_only,
        test_no_reveal_no_event,
        test_fogging_does_not_reannounce,
        test_bus_type_filtering_and_hierarchy,
        test_bus_isolates_handler_errors,
        test_bus_unsubscribe,
        test_cognitive_system_publishes,
    ]
    failed = 0
    for t in tests:
        print(f"\n{'='*60}\n  {t.__name__}\n{'='*60}")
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
    print(f"All {len(tests)} tests passed.")
