"""
CognitiveSystem — the top-level agent loop.

Wires together the cognitive stages:

    Ingest (GameState)  →  Update Working Memory  →  Detect Events  →  Decide  →  (return action)

Each call to step() corresponds to one env.step() cycle — one action for
one actor. The environment calls step() repeatedly until the turn ends.

Architecture overview
---------------------

  ┌──────────────────────────────────────────────────────────────┐
  │                      CognitiveSystem                         │
  │                                                              │
  │  obs, info                                                   │
  │     │                                                        │
  │     ▼                                                        │
  │  GameState.ingest()  →  Percept                              │
  │     (rebuild DB, oracle)     │                               │
  │                              ▼                               │
  │               WorkingMemory.update()                         │
  │                              │                               │
  │                              ▼                               │
  │               EventDetector.detect()  →  events              │
  │                              │                               │
  │                              ▼                               │
  │               Decider.decide(wm, kb)  →  Action              │
  │                                                              │
  │  (KB is read-only here; writing to long-term memory          │
  │   will be added as a fifth stage later)                      │
  └──────────────────────────────────────────────────────────────┘

The GameState (shared blackboard) is injected at construction time and
owns the Database, Resolver, and Oracle.  The KB (raw .kif assertions)
is still passed to the decider for flat policy lookups.
"""

from __future__ import annotations

import logging
from typing import Any

from agent.decision import Action, Decider
from agent.event_bus import EventBus
from agent.events import EventDetector
from agent.game_state import GameState
from agent.goal_context import GoalContext
from kb import KB
from agent.working_memory import WorkingMemory

log = logging.getLogger(__name__)


class CognitiveSystem:
    """Top-level agent.

    Parameters
    ----------
    game_state:
        The shared blackboard (Database + Resolver + Oracle).
    kb:
        Pre-loaded knowledge base (from .kif files).
    decider:
        The decision strategy to use (e.g. GoalDirectedDecider).
    """

    def __init__(
        self,
        game_state: GameState,
        kb: KB,
        decider: Decider,
        goal_context: GoalContext | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.game_state = game_state
        self.kb = kb
        self.decider = decider
        self.goal_context = goal_context
        self.wm = WorkingMemory()
        self._detector = EventDetector()
        self._step_count = 0
        # Side-channel observers (viz, persistence, spatial-cache, ...) attach
        # here; the core never imports them.  Defaults to an empty bus so the
        # publish call is a cheap no-op when nobody is listening.
        self.event_bus = event_bus or EventBus()

    # ------------------------------------------------------------------
    # Main entry point — called once per env.step()
    # ------------------------------------------------------------------

    def step(self, obs: dict[str, Any], info: dict[str, Any]) -> Action:
        """Run one cognitive cycle and return the next action.

        Convenience method: calls ingest() then decide().

        Parameters
        ----------
        obs:
            Raw observation dict from civrealm.
        info:
            Info dict from civrealm (contains available_actions, turn, etc.).

        Returns
        -------
        Action
            A ``(ctrl_type, actor_id, action_name)`` tuple, or ``None``
            to pass / end the turn.
        """
        self.ingest(obs, info)
        return self.decide()

    def ingest(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        """Ingest a new observation — update all derived state.

        This is the single perception boundary: GameState rebuilds its
        Database dynamic layer and repoints the oracle, then WorkingMemory
        gets the new percept and events are detected.

        Parameters
        ----------
        obs:
            Raw observation dict from civrealm.
        info:
            Info dict from civrealm (contains available_actions, turn, etc.).
        """
        # 1. Update the shared blackboard (DB, oracle) and create the percept
        percept = self.game_state.ingest(obs, info)

        # 2. Update working memory
        self.wm.update(percept)

        # 3. Detect events (what changed since last step)
        self.wm.events = self._detector.detect(self.wm.previous, percept)
        for event in self.wm.events:
            log.debug("Event: %s", event)

        # 3b. Publish to side-channel observers (viz, persistence, ...).
        # Done before deciding so observers that update shared state (e.g.
        # spatial-cache invalidation on TilesDiscovered) are applied before
        # the decider may query it.
        self.event_bus.publish_all(self.wm.events)

        if self.wm.is_new_turn:
            log.info("Turn %d — beginning deliberation", self.wm.turn)

    def decide(self) -> Action:
        """Run the decision stage and return the next action.

        Assumes ingest() has already been called for the current observation.
        """
        action = self.decider.decide(self.wm, self.kb)
        self._step_count += 1
        log.debug("Step %d: action=%s", self._step_count, action)
        return action

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def turn(self) -> int:
        return self.wm.turn

    @property
    def step_count(self) -> int:
        return self._step_count

    def __repr__(self) -> str:
        goal = self.goal_context.goal if self.goal_context else "none"
        return (
            f"CognitiveSystem("
            f"decider={self.decider.__class__.__name__}, "
            f"goal={goal}, "
            f"turn={self.turn}, "
            f"steps={self._step_count})"
        )
