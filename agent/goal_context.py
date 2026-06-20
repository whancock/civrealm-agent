"""
Goal context.

Holds the agent's current active goal — the high-level objective that
guides action filtering and planning at decision time.

The goal is expressed generically as a (direction, quantity) pair, e.g.
("maximize", "CitySize") — `quantity` names a KIF Quantity from the causal
model (entities.kif / influences.kif), and `direction` is "maximize" or
"minimize".  Deliberately *not* expressed as a named "system"
(GrowthSystem, MilitarySystem, ...): which processes/actions serve a goal
like this is something the reasoner derives by walking the causal model
(see agent.causal), not something this context — or any other
domain-general module — needs to know in advance.

Deliberately minimal for now.  A goal management system will update the
active goal in response to game events and strategic reasoning.  Working
memory will eventually provide temporally extended context (turn-level,
phase-level, game-arc) that the goal manager draws on.

If we ever need to interoperate with the heavier StrategyModel vocabulary
(MaximizeFn / QPQuantityFn / SystemCapacityFn …), this (direction, quantity)
shape is meant to be a deliberately-simplified stand-in we can grow toward
that without disrupting consumers — they only ever destructure a 2-tuple.
"""

from __future__ import annotations

from dataclasses import dataclass

Goal = tuple[str, str]   # (direction, quantity) — e.g. ("maximize", "CitySize")


@dataclass
class GoalContext:
    """The agent's current motivational context.

    Attributes
    ----------
    goal:
        (direction, quantity) pair naming the objective currently being
        pursued, e.g. ("maximize", "CitySize").  `direction` is "maximize"
        or "minimize"; `quantity` names a Quantity in the causal model.
    """

    goal: Goal = ("maximize", "CitySize")

    def __repr__(self) -> str:
        direction, quantity = self.goal
        return f"GoalContext(goal={direction} {quantity})"
