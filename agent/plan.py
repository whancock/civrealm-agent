"""
Plan — a committed sequence of steps for one actor.

A Plan is produced by the Planner for a specific (actor, goal) pair and
consumed step-by-step by the GoalDirectedDecider.  Each step is either a
Navigate (move toward a tile) or an Execute (issue the target action).

The plan persists across env.step() calls until it is complete or
invalidated by an event (tile already improved, unit destroyed, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class StepKind(Enum):
    NAVIGATE = auto()   # move the actor toward target_tile
    EXECUTE  = auto()   # issue action_name on target_tile
    DELEGATE = auto()   # wait for another subsystem/actor to achieve a fluent


@dataclass
class PlanStep:
    kind:        StepKind
    ctrl_type:   str
    actor_id:    Any              # int unit/city id
    action_name: str | None       # None for NAVIGATE (determined at execution time)
    target_tile: tuple[int, int]  # (x, y) destination
    # Operator preconditions / add-effects, grounded, captured from
    # operator_for at plan construction.  Used by execution monitoring to
    # know what the step relies on (requires) vs. guarantees (provides).
    # Empty for plans built via the execute_in_place / navigate_then_execute
    # classmethods — those are not monitored.
    requires:    frozenset = field(default_factory=frozenset)
    provides:    frozenset = field(default_factory=frozenset)


@dataclass
class Plan:
    """A committed sequence of steps for one actor toward one goal.

    Attributes
    ----------
    goal:
        The (direction, quantity) pair this plan is serving, e.g.
        ("maximize", "CitySize") — domain-general, no "system" vocabulary.
    process_name:
        The KIF process being instantiated (e.g. 'TileIrrigation').
    lever:
        The KB quantity this process brings about (e.g. 'Irrigation').
        Used as the intent completion signal: the plan is considered
        *satisfied* when hasExtra(location, lever) becomes true in the
        dynamic DB — i.e. when the thing we set out to cause is now
        observable at the target tile.  This falls directly out of the
        causal walk (LeverPath.lever) with no domain-specific logic.
    location:
        The target tile (x, y).  Duplicates the EXECUTE step's
        target_tile for convenient access by intent-checking code.
    steps:
        Ordered list of PlanStep objects.
    step_index:
        Index of the next step to execute.  Advances via advance().
    """

    goal:         tuple[str, str]
    process_name: str
    lever:        str
    location:     tuple[int, int]
    proximate:    str               # first downstream Tile* quantity (for state encoding)
    chain:        tuple[str, ...]   # full causal path from lever to goal quantity
    steps:        list[PlanStep] = field(default_factory=list)
    step_index:   int = 0

    # ------------------------------------------------------------------

    @property
    def current_step(self) -> PlanStep | None:
        if self.step_index < len(self.steps):
            return self.steps[self.step_index]
        return None

    @property
    def is_complete(self) -> bool:
        return self.step_index >= len(self.steps)

    def advance(self) -> None:
        """Mark the current step done and move to the next."""
        self.step_index += 1

    def protected_conditions(self) -> set:
        """World facts the remaining steps rely on (triangle-table externals).

        A remaining step's precondition is *protected* unless an earlier
        remaining step establishes it (then the plan itself guarantees it, so
        it is not a world assumption).  The result is the set whose violation
        should trigger reconsideration.  Flattened for introspection/logging;
        the executor's intact-check evaluates the same conditions per step so
        existential variables shared within a step bind consistently.
        """
        protected: set = set()
        established: set = set()
        for step in self.steps[self.step_index:]:
            for c in step.requires:
                if c not in established:
                    protected.add(c)
            established |= step.provides
        return protected

    # ------------------------------------------------------------------

    @classmethod
    def execute_in_place(
        cls,
        goal:         tuple[str, str],
        process_name: str,
        lever:        str,
        proximate:    str,
        chain:        tuple[str, ...],
        ctrl_type:    str,
        actor_id:     Any,
        action_name:  str,
        tile:         tuple[int, int],
    ) -> Plan:
        """Single-step plan: actor is already at the tile, just execute."""
        step = PlanStep(
            kind=StepKind.EXECUTE,
            ctrl_type=ctrl_type,
            actor_id=actor_id,
            action_name=action_name,
            target_tile=tile,
        )
        return cls(
            goal=goal,
            process_name=process_name,
            lever=lever,
            location=tile,
            proximate=proximate,
            chain=chain,
            steps=[step],
        )

    @classmethod
    def navigate_then_execute(
        cls,
        goal:         tuple[str, str],
        process_name: str,
        lever:        str,
        proximate:    str,
        chain:        tuple[str, ...],
        ctrl_type:    str,
        actor_id:     Any,
        action_name:  str,
        tile:         tuple[int, int],
    ) -> Plan:
        """Two-step plan: navigate to tile, then execute the action."""
        nav = PlanStep(
            kind=StepKind.NAVIGATE,
            ctrl_type=ctrl_type,
            actor_id=actor_id,
            action_name=None,
            target_tile=tile,
        )
        exe = PlanStep(
            kind=StepKind.EXECUTE,
            ctrl_type=ctrl_type,
            actor_id=actor_id,
            action_name=action_name,
            target_tile=tile,
        )
        return cls(
            goal=goal,
            process_name=process_name,
            lever=lever,
            location=tile,
            proximate=proximate,
            chain=chain,
            steps=[nav, exe],
        )

    def __repr__(self) -> str:
        return (
            f"Plan({self.process_name}, "
            f"lever={self.lever}@{self.location}, "
            f"step {self.step_index}/{len(self.steps)}, "
            f"goal={self.goal})"
        )
