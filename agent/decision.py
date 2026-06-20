"""
Decision layer.

Defines the Decider interface and concrete implementations.

A Decider is called once per env.step() cycle. It returns one action tuple
to execute, or None to signal end-of-turn.

Action format (civrealm convention):
    (ctrl_type: str, actor_id: int, action_name: str)

    ctrl_type   one of: 'unit', 'city', 'gov', 'tech', 'dipl'
    actor_id    integer ID of the specific unit or city
    action_name string key of the action (e.g. 'goto_east', 'build')

Returning None ends the current turn.

available_actions structure (from info dict):
    {
        ctrl_type: {
            actor_id: {
                action_name: <Action object>  # non-None means valid
                action_name: None             # None means currently invalid
            }
        }
    }
"""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from typing import Any

from agent.events import UnitDestroyed
from agent.experience import ExperienceBuffer, Experience, open_episode
from agent.goal_context import GoalContext
from kb import KB
from agent.plan import Plan, StepKind
from agent.planner import Planner
from agent.working_memory import WorkingMemory, Intent

log = logging.getLogger(__name__)

# Type alias
Action = tuple[str, int, str] | None

# civrealm direction vectors indexed by DIR8 (NW=0 … SE=7)
# x1 = x + _DIR_DX[dir8],  y1 = y + _DIR_DY[dir8]
_DIR_DX = [-1, 0, 1, -1, 1, -1, 0, 1]
_DIR_DY = [-1, -1, -1,  0, 0,  1, 1, 1]


def valid_actions(action_dict: dict[str, Any]) -> list[str]:
    """Return action names that are currently valid.

    Mirrors civrealm's BaseAgent logic: an action is valid when its value
    is truthy (not None, not False, not 0).  Using ``is not None`` is
    insufficient — civrealm marks some invalid actions with False.
    """
    return [name for name, obj in action_dict.items() if obj]


class Decider(ABC):
    """Abstract base for all decision strategies.

    The cognitive system calls decide() once per env.step() cycle.
    Implementations must handle turn tracking themselves — each actor
    should act at most once per turn, and None should be returned when
    all actors for the turn have been handled.
    """

    @abstractmethod
    def decide(self, wm: WorkingMemory, kb: KB) -> Action:
        """Return the next action to execute, or None to end the turn."""
        ...


class RandomDecider(Decider):
    """Selects a random valid action for the next unplanned actor each step.

    Mirrors the logic of civrealm's BaseAgent.get_next_valid_actor():
    - Tracks which (ctrl_type, actor_id) pairs have acted this turn.
    - On each call, finds the first actor that hasn't acted yet and picks
      a random valid action for it.
    - Returns None (end turn) when all actors have been handled.

    Parameters
    ----------
    seed:
        Optional integer seed for reproducibility.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._current_turn: int | None = None
        self._planned: set[tuple[str, int]] = set()   # (ctrl_type, actor_id)

    def decide(self, wm: WorkingMemory, kb: KB) -> Action:
        if wm.current is None:
            return None

        # Reset planned set at the start of each new turn
        turn = wm.current.turn
        if turn != self._current_turn:
            self._planned = set()
            self._current_turn = turn

        available = wm.current.available_actions

        for ctrl_type, actors in available.items():
            for actor_id, action_dict in actors.items():
                if (ctrl_type, actor_id) in self._planned:
                    continue

                choices = valid_actions(action_dict)
                if not choices:
                    continue

                # Mark actor as handled for this turn
                self._planned.add((ctrl_type, actor_id))
                return (ctrl_type, actor_id, self._rng.choice(choices))

        # All actors handled — end the turn
        return None


class GoalDirectedDecider(Decider):
    """Picks actions that benefit the active goal system.

    For worker units (those with tile-improvement actions available), uses
    the Planner to select the best tile and build a multi-turn Plan:
      1. Goal system → relevant processes (KB: processBenefits)
      2. Process → candidate tiles (terraformable, map-wide search)
      3. Score tiles → best tile
      4. Plan: navigate there if needed, then execute

    For all other actors (military, cities, etc.), falls back to
    causally-filtered action selection — Planner.actions_for_goal walks the
    influence graph from the goal quantity to find actions that initiate a
    useful lever — with a random fallback if no goal-aligned action is found.

    Parameters
    ----------
    goal_context:
        Shared GoalContext; ``goal`` (a (direction, quantity) pair) is read
        each step so the goal can be updated externally between turns.
    planner:
        Planner instance to consult for worker tile selection.
    seed:
        Optional random seed for reproducibility.
    """

    def __init__(
        self,
        goal_context: GoalContext,
        planner: Planner,
        seed: int | None = None,
    ) -> None:
        self._goal = goal_context
        self._planner = planner
        self._rng = random.Random(seed)
        self._current_turn: int | None = None
        self._planned: set[tuple[str, Any]] = set()
        self._plans: dict[Any, Plan] = {}         # actor_id → active multi-turn Plan
        self._known_settlers: set[Any] = set()   # unit IDs confirmed as settlers (persistent)
        self._xp: ExperienceBuffer = ExperienceBuffer()   # experience memory

        # Controller commitment flags — prevent thrashing on sticky choices.
        # Reset these if you ever want to re-evaluate (e.g. on new era).
        self._tech_committed: bool = False   # True after first tech goal is set
        self._gov_committed:  bool = False   # True after first tax rate is set

    @property
    def experience_buffer(self) -> ExperienceBuffer:
        """Expose the experience buffer for end-of-game persistence."""
        return self._xp

    def _set_plan(self, wm: WorkingMemory, actor_id: Any, plan: Plan) -> None:
        self._plans[actor_id] = plan
        
        facts = self._planner.intent_facts_for(plan)
        
        wm.intents[actor_id] = Intent(
            actor_id=actor_id,
            goal=plan.goal,
            process_name=plan.process_name,
            target_facts=facts,
        )

    def _clear_plan(self, wm: WorkingMemory, actor_id: Any) -> None:
        self._plans.pop(actor_id, None)
        wm.intents.pop(actor_id, None)

    def decide(self, wm: WorkingMemory, kb: KB) -> Action:
        if wm.current is None:
            return None

        obs  = wm.current.obs
        turn = wm.current.turn

        if turn != self._current_turn:
            self._planned = set()
            self._current_turn = turn
            self._check_structural_failures(wm)

        available = wm.current.available_actions

        for ctrl_type, actors in available.items():
            for actor_id, action_dict in actors.items():
                if (ctrl_type, actor_id) in self._planned:
                    continue

                choices = valid_actions(action_dict)
                if not choices:
                    continue

                self._planned.add((ctrl_type, actor_id))

                # Settlers: units that can found cities get a dedicated
                # site-selection planner.  Checked before the worker branch
                # because a Settler unit can have both founding and improvement
                # actions; founding takes priority.
                #
                # Identity is detected two ways and remembered permanently:
                #   1. type_rule_name in obs — works on turn 1, even before
                #      build_city appears (e.g. adjacent to starting capital).
                #   2. build_city (or any settler_action) in choices — belt-
                #      and-suspenders; also catches edge cases where type info
                #      is missing from obs.
                # Once registered, the unit stays in _known_settlers so the
                # NAVIGATE step can fire even when build_city is unavailable.
                if ctrl_type == "unit":
                    if (
                        self._planner.is_settler(actor_id)
                        or any(a in self._planner.settler_actions for a in choices)
                    ):
                        self._known_settlers.add(actor_id)

                if ctrl_type == "unit" and actor_id in self._known_settlers:
                    plan = self._plans.get(actor_id)

                    # Ask the causal model whether founding a city is actually
                    # useful for the current goal.  This is the same KB-walk
                    # used for workers — no goal-name hard-coding.
                    #
                    # E.g. goal=("maximize","CityCount") → build_city is useful
                    #      goal=("maximize","CitySize")  → build_city is NOT in
                    #      the causal chain (no CityCount→CitySize edge in KB),
                    #      so the settler should irrigate like any other worker.
                    founding_serves_goal = bool(
                        self._planner.actions_for_goal(
                            list(self._planner.settler_actions), self._goal.goal
                        )
                    )

                    if founding_serves_goal:
                        # Clear any stale improvement plan carried over from a
                        # turn when the goal was different.
                        if plan is not None and plan.process_name != "CityFounding":
                            log.debug(
                                "Actor %s: clearing stale %s plan — founding now serves goal",
                                actor_id, plan.process_name,
                            )
                            self._clear_plan(wm, actor_id)
                            plan = None

                        if plan is None:
                            # Founding is a lever like any other: plan_for with
                            # the Settler role-goal walks levers_for(CityCount)
                            # → CityFounding and scores sites over their region.
                            plan = self._planner.plan_for(
                                actor_id, ctrl_type, self._planner.role_goals["Settler"]
                            )
                            if plan is not None:
                                self._set_plan(wm, actor_id, plan)
                                log.debug("New settler plan for actor %s: %s", actor_id, plan)
                                snapshot = self._planner.snapshot_chain(
                                    plan.chain, plan.location,
                                )
                                self._xp.add(open_episode(
                                    kind="city_founding",
                                    goal=self._planner.role_goals["Settler"],
                                    actor_id=actor_id,
                                    turn=turn,
                                    chain=plan.chain,
                                    location=plan.location,
                                    snapshot=snapshot,
                                    process_name=plan.process_name,
                                ))
                        if plan is not None:
                            action_name = self._step_plan(actor_id, ctrl_type, choices, obs, turn, wm)
                            if action_name:
                                if action_name in self._planner.settler_actions:
                                    exp = self._xp.get_open(actor_id)
                                    if exp is not None:
                                        snapshot = self._planner.snapshot_chain(
                                            exp.causal_chain, exp.location,
                                        )
                                        self._xp.close(
                                            actor_id, turn, snapshot,
                                            city_founded=True,
                                            site=plan.location,
                                        )
                                    self._clear_plan(wm, actor_id)
                                log.debug("(%s %s) settler step → %s", ctrl_type, actor_id, action_name)
                                return (ctrl_type, actor_id, action_name)
                            continue   # navigating or waiting — skip to next actor
                    else:
                        # Founding doesn't serve this goal; clear any stale
                        # founding plan so the worker branch can take over.
                        if plan is not None and plan.process_name == "CityFounding":
                            log.debug(
                                "Actor %s: clearing CityFounding plan — goal %s doesn't need founding",
                                actor_id, self._goal.goal,
                            )
                            self._clear_plan(wm, actor_id)
                        # Fall through to the worker branch below.

                # Workers use the planner for plan-based tile selection
                if ctrl_type == "unit" and any(a in self._planner.worker_actions for a in choices):
                    plan = self._plans.get(actor_id)

                    # Intent check: if the plan's execution steps are all
                    # issued, wait for the lever to become observable at the
                    # target tile before forming a new plan.
                    if plan is not None and plan.is_complete:
                        if self._planner.intent_satisfied(plan):
                            log.debug(
                                "Actor %s: intent satisfied — %s now present at %s",
                                actor_id, plan.lever, plan.location,
                            )
                            exp = self._xp.get_open(actor_id)
                            if exp is not None:
                                snapshot = self._planner.snapshot_chain(
                                    exp.causal_chain, exp.location,
                                )
                                self._xp.close(
                                    actor_id, turn, snapshot,
                                    lever_realized=True,
                                )
                            self._clear_plan(wm, actor_id)
                            plan = None
                        else:
                            log.debug(
                                "Actor %s: intent active — waiting for %s at %s",
                                actor_id, plan.lever, plan.location,
                            )
                            # Per-turn causal health check while waiting
                            self._check_causal_health(actor_id, plan, turn)
                            continue   # activity in progress; skip this actor

                    # Reconsideration: abandon an in-progress plan the moment a
                    # world fact it relies on is contradicted — a city founded on
                    # the target tile, a removed water source, the tile already
                    # improved.  This is the cause-level generalisation of the
                    # narrow "execute action vanished from choices" backstop in
                    # _step_plan, and it fires for NAVIGATE steps too, so a worker
                    # stops walking toward a tile that went invalid mid-route.
                    if plan is not None and not plan.is_complete:
                        violated = self._planner.plan_intact(plan)
                        if violated is not None:
                            self._record_reconsideration(
                                actor_id, plan, turn, violated, wm,
                            )
                            plan = None   # fall through to same-turn re-plan

                    # (Re)plan if no active plan
                    if plan is None:
                        # Workers pursue their KB-declared role-goal (roleGoal
                        # Worker maximize CitySize — knowledge/policy.kif):
                        # tile improvements (irrigation, mine, road, …) are
                        # causally connected to CitySize through the food/
                        # shield/trade chains in the KB.  The agent-level goal
                        # (e.g. CityCount) is irrelevant here — settlers have
                        # their own role-goal the same way (roleGoal Settler).
                        plan = self._planner.plan_for(
                            actor_id, ctrl_type, self._planner.role_goals["Worker"],
                        )
                        if plan is not None:
                            self._set_plan(wm, actor_id, plan)
                            log.debug("New plan for actor %s: %s", actor_id, plan)
                            snapshot = self._planner.snapshot_chain(
                                plan.chain, plan.location,
                            )
                            self._xp.add(open_episode(
                                kind="tile_improvement",
                                goal=self._goal.goal,
                                actor_id=actor_id,
                                turn=turn,
                                chain=plan.chain,
                                location=plan.location,
                                snapshot=snapshot,
                                process_name=plan.process_name,
                            ))

                    if plan is not None:
                        action_name = self._step_plan(actor_id, ctrl_type, choices, obs, turn, wm)
                        if action_name:
                            log.debug(
                                "(%s %s) plan step → %s", ctrl_type, actor_id, action_name
                            )
                            return (ctrl_type, actor_id, action_name)
                        # Can't advance this turn (execute action not yet
                        # available) — skip actor; don't fall through to KB filter
                        continue

                # ── Controller-specific fallbacks ─────────────────────────────
                #
                # Tech: commit to a single research goal and never change it.
                # Changing the goal every turn resets progress and prevents any
                # technology from ever being researched.
                if ctrl_type == "tech":
                    if self._tech_committed:
                        continue   # server pursues the committed goal automatically
                    filtered = self._planner.actions_for_goal(choices, self._goal.goal)
                    goal_actions = [
                        a for a in (filtered or choices)
                        if a.startswith("set_tech_goal_")
                    ]
                    if not goal_actions:
                        continue
                    chosen = self._rng.choice(goal_actions)
                    self._tech_committed = True
                    log.info("Tech: committing to %s (will not change)", chosen)
                    return (ctrl_type, actor_id, chosen)

                # Gov: set a sensible tax rate once and never touch it again.
                # Random tax rates are harmful, and accidentally selecting
                # change_gov_Anarchy is catastrophic (destroys production for
                # several turns).
                if ctrl_type == "gov":
                    if self._gov_committed:
                        continue   # rate already set; server maintains it
                    tax_actions = [
                        a for a in choices if a.startswith("set_sci_lux_tax_")
                    ]
                    if not tax_actions:
                        continue
                    # KB-declared preference (knowledge/policy.kif:
                    # preferredAction TaxPolicy ...), falling back to random
                    # if the preferred split isn't offered.
                    preferred_actions = [
                        a[2] for a in kb.query("preferredAction", "TaxPolicy", None)
                    ]
                    chosen = next(
                        (a for a in preferred_actions if a in tax_actions),
                        None,
                    ) or self._rng.choice(tax_actions)
                    self._gov_committed = True
                    log.info("Gov: setting tax rate %s (will not change)", chosen)
                    return (ctrl_type, actor_id, chosen)

                # City production: decide what to build based on the goal.
                # Uses the same KB-derived causal walk as workers and settlers:
                # production_for_goal() filters levers_for(goal) to processes
                # that are subtypes of CityProduction, then returns the
                # matching produce_* action.
                #
                # civrealm marks produce_X as invalid when the city is already
                # building X, so if the action is absent from choices the city
                # is already on task — we skip (continue) rather than picking
                # a random tile-management action.
                if ctrl_type == "city":
                    production_options = self._planner.production_for_goal(
                        self._goal.goal
                    )
                    for proc_name, prod_action in production_options:
                        if prod_action in choices:
                            log.info(
                                "City %s: set production %s"
                                " (process %s serves goal %s)",
                                actor_id, prod_action, proc_name, self._goal.goal,
                            )
                            return (ctrl_type, actor_id, prod_action)
                    # Already producing the right item, or no city-production
                    # process serves the current goal — take no action.
                    continue

                # Non-worker units (military, scouts, etc.): prefer the
                # KB-declared default (knowledge/policy.kif: defaultAction
                # Idle ...) over random movement.  Random movement wastes MP,
                # can pillage own improvements, and wanders units away from
                # where they're needed.
                #
                # IMPORTANT: only apply this to units that have NO worker actions
                # in their choices.  Workers that fell through here (plan_for()
                # returned None — no eligible tiles) should still get the causal
                # filter below so they can pick a worker action directly.
                if ctrl_type == "unit" and not any(
                    a in self._planner.worker_actions for a in choices
                ):
                    default_actions = [
                        a[2] for a in kb.query("defaultAction", "Idle", None)
                    ]
                    for default_action in default_actions:
                        if default_action in choices:
                            log.debug(
                                "(%s %s) non-worker default -> %s",
                                ctrl_type, actor_id, default_action,
                            )
                            return (ctrl_type, actor_id, default_action)
                    continue   # no sensible default; skip this actor

                # ── Generic causal-filter fallback for other controllers ────────
                # (city, dipl, player — not yet specifically handled)
                filtered = self._planner.actions_for_goal(choices, self._goal.goal)
                if filtered:
                    chosen = self._rng.choice(filtered)
                    log.debug(
                        "(%s %s) %d/%d actions match %s -> %s",
                        ctrl_type, actor_id, len(filtered), len(choices),
                        self._goal.goal, chosen,
                    )
                else:
                    chosen = self._rng.choice(choices)
                    log.debug(
                        "(%s %s) no actions match %s, falling back -> %s",
                        ctrl_type, actor_id, self._goal.goal, chosen,
                    )
                return (ctrl_type, actor_id, chosen)

        return None

    # ------------------------------------------------------------------
    # Plan execution helpers
    # ------------------------------------------------------------------

    def _step_plan(
        self,
        actor_id:  Any,
        ctrl_type: str,
        choices:   list[str],
        obs:       dict[str, Any],
        turn:      int,
        wm:        WorkingMemory,
    ) -> str | None:
        """Advance the actor's current Plan by one step.

        Assumes the caller has already ensured a plan exists in
        self._plans[actor_id] and that the intent has not yet been
        satisfied.  Returns the action name to issue, or None if no
        action can be taken this step (e.g. execute action temporarily
        unavailable while a multi-turn activity is in progress).
        The caller is responsible for deciding whether None means
        "skip actor" or "fall through to KB filter" — in the worker
        branch it always means "skip."
        """
        plan = self._plans.get(actor_id)
        if plan is None:
            return None

        step = plan.current_step
        if step is None:
            return None

        # NAVIGATE — move one step toward the target tile
        if step.kind == StepKind.NAVIGATE:
            unit_data = obs.get("unit", {}).get(actor_id, {})
            ux = int(unit_data.get("x", 0))
            uy = int(unit_data.get("y", 0))

            if (ux, uy) == step.target_tile:
                # Arrived — advance to the EXECUTE step
                plan.advance()
                step = plan.current_step
                if step is None:
                    return None
                # Fall through to EXECUTE handling below
            else:
                return self._navigate_action(ux, uy, step.target_tile, choices)

        # EXECUTE — issue the improvement action on the current tile
        assert step.kind == StepKind.EXECUTE
        if step.action_name and step.action_name in choices:
            plan.advance()   # plan.is_complete becomes True after last step
            return step.action_name

        # Action not in choices at the EXECUTE step.  Two cases:
        #
        # (a) Multi-turn activity already underway — civrealm removes the
        #     action once the unit has started.  But that can only happen if
        #     the action was issued on a prior step, which would have called
        #     plan.advance() and set plan.is_complete.  We therefore never
        #     reach here after a successful issue — the caller checks
        #     intent_satisfied instead.
        #
        # (b) Precondition changed since plan formation — e.g. a water source
        #     that justified irrigation was removed when a city was founded
        #     nearby (Freeciv clears extras on the founding tile).  The
        #     KB correctly evaluated the rule with T1 obs, but by T2 the
        #     world has changed.
        #
        # In either case the right response is to clear the plan so the
        # worker re-plans next turn with fresh observation data.  Record
        # this as a failed episode — the commitment was made but its
        # precondition evaporated before it could be carried out — so it
        # shows up in the persisted experience log for later analysis.
        log.info(
            "Actor %s: %r not in choices — precondition invalidated since plan "
            "formation; clearing stale plan, will re-plan next turn",
            actor_id, step.action_name,
        )
        exp = self._xp.get_open(actor_id)
        if exp is not None:
            snapshot = self._planner.snapshot_chain(exp.causal_chain, exp.location)
            self._xp.close(
                actor_id, turn, snapshot,
                failure=True,
                failure_reason="precondition_invalidated",
                event_context={
                    "process":  plan.process_name,
                    "action":   step.action_name,
                    "location": step.target_tile,
                },
            )
        self._clear_plan(wm, actor_id)
        return None

    def _record_reconsideration(
        self,
        actor_id: Any,
        plan:     Any,   # Plan
        turn:     int,
        reason:   tuple,
        wm:       WorkingMemory,
    ) -> None:
        """Close the open episode as failed and clear a plan whose protected
        conditions no longer hold, so the actor re-plans from fresh observation.

        ``reason`` is the (kind, literal) the monitor flagged.  It is logged
        into the experience record so reconsideration frequency — and whether
        it paid off — can be analysed later and used to tune how eagerly plans
        are abandoned (the bold/cautious threshold).
        """
        log.info(
            "Actor %s: plan %s reconsidered — protected condition %r violated",
            actor_id, plan.process_name, reason,
        )
        exp = self._xp.get_open(actor_id)
        if exp is not None:
            snapshot = self._planner.snapshot_chain(exp.causal_chain, exp.location)
            self._xp.close(
                actor_id, turn, snapshot,
                failure=True,
                failure_reason="protection_violated",
                event_context={
                    "process":  plan.process_name,
                    "location": plan.location,
                    "violated": repr(reason),
                },
            )
        self._clear_plan(wm, actor_id)

    def _navigate_action(
        self,
        ux:      int,
        uy:      int,
        target:  tuple[int, int],
        choices: list[str],
    ) -> str | None:
        """Return a goto_N action that moves one step toward target.

        Tries the ideal diagonal/cardinal direction first; if that action
        isn't available, tries the two cardinal components separately.
        Returns None if no movement action toward target is available.
        """
        tx, ty = target
        sx = 1 if tx > ux else (-1 if tx < ux else 0)
        sy = 1 if ty > uy else (-1 if ty < uy else 0)

        def _try(dx: int, dy: int) -> str | None:
            for dir8, (ddx, ddy) in enumerate(zip(_DIR_DX, _DIR_DY)):
                if ddx == dx and ddy == dy:
                    name = f"goto_{dir8}"
                    return name if name in choices else None
            return None

        # Ideal direction (diagonal or cardinal)
        action = _try(sx, sy)
        if action:
            return action

        # Diagonal blocked — try each cardinal component
        if sx != 0:
            action = _try(sx, 0)
            if action:
                return action
        if sy != 0:
            action = _try(0, sy)
            if action:
                return action

        log.debug(
            "No navigate action toward %s from (%d,%d); choices=%s",
            target, ux, uy, choices,
        )
        return None

    # ------------------------------------------------------------------
    # Failure detection helpers
    # ------------------------------------------------------------------

    def _check_structural_failures(self, wm: WorkingMemory) -> None:
        """Close open episodes whose actor was destroyed this turn.

        UnitDestroyed is a universal failure signal — any commitment made
        by a unit that no longer exists is over.  Called once per new turn
        before the decision loop so the episode is always closed before the
        next plan step could fire.
        """
        if wm.current is None:
            return
        obs  = wm.current.obs
        turn = wm.current.turn
        for event in wm.events_of(UnitDestroyed):
            exp = self._xp.get_open(event.unit_id)
            if exp is not None:
                log.info(
                    "Structural failure: unit %s (%s) destroyed — closing episode %s",
                    event.unit_id, event.unit_type, exp.id,
                )
                snapshot = self._planner.snapshot_chain(
                    exp.causal_chain, exp.location,
                )
                self._xp.close(
                    event.unit_id, turn, snapshot,
                    failure=True,
                    failure_reason="unit_destroyed",
                    # Save event context so the Explainer can describe what
                    # happened without needing access to WorkingMemory.
                    event_context={
                        "unit_type":    event.unit_type,
                        "destroyed_at": (event.x, event.y),
                    },
                )
                self._clear_plan(wm, event.unit_id)

    def _check_causal_health(
        self,
        actor_id: Any,
        plan:     Any,   # Plan
        turn:     int,
    ) -> None:
        """Flag wrong-sign movement in the goal quantity during intent wait.

        Called once per turn while a plan is complete but the lever is not
        yet observable (the multi-turn activity is in progress).  Reads the
        terminal goal quantity from the current snapshot and compares to the
        episode-open value.  Appends to outcome["causal_warnings"] if the
        quantity has regressed relative to the goal direction.

        This records the *trajectory* of the goal quantity during the wait
        period — useful later for asking "was the city already struggling
        before we even finished the improvement?"
        """
        exp = self._xp.get_open(actor_id)
        if exp is None:
            return

        direction, goal_qty = plan.goal
        snapshot    = self._planner.snapshot_chain(plan.chain, plan.location)
        # Per-turn sample — trace the causal chain state while waiting for intent.
        self._xp.sample(actor_id, turn, snapshot)
        current_val = snapshot.get(goal_qty)
        open_val    = exp.state_at_open.get(goal_qty)

        if current_val is None or open_val is None:
            return                # quantity not observable (e.g. city not yet in BFC)
        try:
            delta = float(current_val) - float(open_val)
        except (TypeError, ValueError):
            return

        wrong_sign = (
            (direction == "maximize" and delta < 0) or
            (direction == "minimize" and delta > 0)
        )
        if wrong_sign:
            warnings = exp.outcome.setdefault("causal_warnings", [])
            warnings.append({
                "turn":          turn,
                "quantity":      goal_qty,
                "open_value":    open_val,
                "current_value": current_val,
                "delta":         delta,
            })
            log.debug(
                "Actor %s: causal regression — %s %.1f → %.1f (Δ%.1f) vs goal %s",
                actor_id, goal_qty, open_val, current_val, delta, plan.goal,
            )
