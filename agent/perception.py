"""
Perception layer.

Converts the raw (obs, info) pair returned by civrealm into a Percept —
a structured snapshot of the world at a single point in time.

Right now this is intentionally thin: the raw obs and available_actions are
stored as-is. Later passes will parse them into typed domain objects that
match the quantities defined in knowledge/quantities.kif.

Snapshotting
------------
civrealm's FreecivBaseEnv returns the *same* mutable dict object from every
env.step() / env.reset() call (it is `TurnManager._turn_state`, which is
mutated in place on each step within a turn and recreated at each turn
boundary).  If we store a bare reference, `prev.obs` and `curr.obs` both
see the current live state, so `EventDetector.detect()` can never observe
any within-turn changes.

To fix this, `perceive()` deep-copies the sections consumed by
`EventDetector` ('city', 'unit', 'player', 'tech', 'dipl') while keeping
the large 'map' section as a live reference (it is not diffed by the event
detector and copying it would be expensive).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

# Sections that EventDetector diffs — these must be snapshotted.
_SNAPSHOT_SECTIONS = frozenset({"city", "unit", "player", "tech", "dipl"})


@dataclass
class Percept:
    """A structured snapshot of the world at one decision point.

    Attributes
    ----------
    turn:
        Current game turn number.
    obs:
        Snapshot of the observation dict from civrealm.  The event-relevant
        sections ('city', 'unit', 'player', 'tech', 'dipl') are deep-copied
        so that this Percept is immutable with respect to subsequent game
        state changes.  Other sections ('map', etc.) are kept as live
        references.
    available_actions:
        Raw available-actions structure from info dict.
        Shape: {ctrl_type: ActionList} where ActionList supports
        .get_actors() and .get_actions(actor_id, valid_only=True).
    info:
        Full info dict, kept for reference.
    """

    turn: int
    obs: dict[str, Any]
    available_actions: dict[str, Any]
    info: dict[str, Any] = field(repr=False)


def perceive(obs: dict[str, Any], info: dict[str, Any]) -> Percept:
    """Build a Percept from a raw (obs, info) pair.

    Deep-copies the event-relevant sections of *obs* so the returned Percept
    holds a true point-in-time snapshot rather than a reference to the live
    mutable state dict.
    """
    snapped: dict[str, Any] = {}
    for key, val in obs.items():
        if key in _SNAPSHOT_SECTIONS and isinstance(val, dict):
            snapped[key] = copy.deepcopy(val)
        else:
            snapped[key] = val

    return Percept(
        turn=info.get("turn", 0),
        obs=snapped,
        available_actions=info.get("available_actions", {}),
        info=info,
    )
