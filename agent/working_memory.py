"""
Working memory.

Holds the agent's current moment-to-moment context: what it perceived this
step, what it perceived last step, and any transient state it is tracking
across a single turn.

Deliberately kept minimal for now. Later this will grow to hold:
  - Active goals (derived from the KB influence graph)
  - Pending sub-goals / plan fragments
  - Recent events (city revolts, unit losses, tech completions, etc.)
  - A scratchpad for within-turn reasoning
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent.perception import Percept

if TYPE_CHECKING:
    from agent.events import Event


@dataclass(frozen=True)
class Intent:
    """Records an actor's commitment to a course of action."""
    actor_id: Any
    goal: tuple[str, str] | None       # High level goal (e.g. ("maximize", "CitySize"))
    process_name: str | None           # Task process name (e.g. "TileIrrigation")
    target_facts: frozenset[tuple[Any, ...]] = field(default_factory=frozenset)


@dataclass
class WorkingMemory:
    """Transient context for the current decision step.

    Attributes
    ----------
    current:
        The most recent Percept (this step).
    previous:
        The Percept from the immediately preceding step, or None on the
        first step.
    turn:
        Convenience copy of current.turn.
    events:
        Events detected by comparing previous and current percepts.
        Populated by CognitiveSystem after each update.
    notes:
        Free-form scratchpad dict for intermediate reasoning state.
        Keyed by arbitrary strings; values can be anything.
    """

    current: Percept | None = None
    previous: Percept | None = None
    turn: int = 0
    events: list[Event] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
    intents: dict[Any, Intent] = field(default_factory=dict)

    def update(self, percept: Percept) -> None:
        """Shift the window: previous ← current ← percept."""
        self.previous = self.current
        self.current = percept
        self.turn = percept.turn

    @property
    def is_new_turn(self) -> bool:
        """True if the turn number advanced since the last update."""
        if self.previous is None:
            return True
        return self.current is not None and self.current.turn != self.previous.turn

    def events_of(self, *event_types: type) -> list[Event]:
        """Return all current events that are instances of the given types."""
        return [e for e in self.events if isinstance(e, event_types)]
