"""
Explanation engine — post-hoc diagnosis of closed episodes.

An explanation has three levels:

  L1 — WHAT  (always populated)
       The observable outcome: what failed or succeeded, with context from
       the Experience record.

  L2 — WHY   (KB-dependent)
       A cause chain traced backward through the KB via (causes ?C ?E) rules.
       Currently empty for all failure modes — the KB has no causes rules.
       Add rules to KB to enable:
           (causes Combat UnitDestroyed)
           (causes Starvation UnitDestroyed)

  L3 — FUTURE (populated only when L2 is explicable)
       A counterfactual goal: what the agent should pursue to prevent the
       identified cause.  Derived from (prevents ?A ?C) rules in the KB.
       E.g.:  (prevents MilitaryEscort Combat)  ->  ("minimize", "Combat")

Statistical observations (turns_active, proximate_delta, causal_warnings)
are always surfaced in Explanation.statistical_notes.  They are NOT failures
in themselves — they become explanatory when a terminal failure can be
attributed to them (e.g. "city didn't grow because irrigation took 12 turns").
That attribution is the comparative failure mode and requires episode history
to establish a reference baseline.  It is deferred until enough closed
episodes are available to compare against.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agent.experience import Experience, Goal
from agent.game_state import GameState
from agent.resolver import Var, reify

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Explanation record
# ---------------------------------------------------------------------------

@dataclass
class Explanation:
    """Structured diagnosis of one closed episode.

    Levels
    ------
    L1 (always):   success/failure, the observable effect.
    L2 (KB-dep):   proximate_event + cause_chain — what caused the failure.
                   is_explicable=False means the KB has no coverage yet.
    L3 (L2-dep):   counterfactual_goal — what goal would prevent the cause.
    """

    # Identity
    episode_id:   str
    episode_kind: str
    goal:         Goal

    # L1 — outcome (always set)
    success:      bool
    failure_kind: str | None   # None | "structural" | "causal" | "statistical"
    effect:       str          # human-readable description of what happened

    # L2 — cause (populated when KB covers the failure mode)
    proximate_event:  str | None   # observable event, e.g. "unit_destroyed"
    cause_chain:      list[str]    # KB-traced path: cause -> ... -> effect
    is_explicable:    bool         # True iff cause_chain is non-empty

    # L3 — future goal (populated only when is_explicable is True)
    counterfactual_goal: Goal | None   # (direction, quantity) or None

    # Meta
    statistical_notes: dict[str, Any] = field(default_factory=dict)
    open_questions:    list[str]      = field(default_factory=list)

    def summary(self) -> str:
        """Multi-line human-readable summary."""
        status = "SUCCESS" if self.success else f"FAILURE({self.failure_kind})"
        lines = [
            f"Explanation[{self.episode_id}]  {self.episode_kind}  {status}",
            f"  goal:      {self.goal}",
            f"  L1 effect: {self.effect}",
        ]
        if self.proximate_event:
            lines.append(f"  L2 event:  {self.proximate_event}")
            if self.cause_chain:
                chain_str = " <- ".join(self.cause_chain)
                lines.append(f"     chain:  {chain_str} -> {self.proximate_event}")
            else:
                lines.append(f"     chain:  (unknown — KB has no causes rules)")
        if self.counterfactual_goal:
            lines.append(f"  L3 future: {self.counterfactual_goal}")
        if self.statistical_notes:
            lines.append(f"  stats:     {self.statistical_notes}")
        for q in self.open_questions:
            lines.append(f"  open:      {q}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Explainer
# ---------------------------------------------------------------------------

class Explainer:
    """
    Diagnoses closed Experience records using the KB causal model.

    KB query predicates (both currently return [] — no rules exist yet):

        (causes ?cause ?effect)    — what can cause a given outcome?
        (prevents ?action ?cause)  — what prevents a given cause?

    To add explanation depth, extend knowledge/rules.kif:

        ; Combat causes unit loss
        (causes Combat UnitDestroyed)

        ; Starvation also kills units
        (causes Starvation UnitDestroyed)

        ; An escort prevents combat loss
        (prevents MilitaryEscort Combat)

    Once those rules exist, explain() will automatically:
      - Set is_explicable=True for unit_destroyed failures
      - Set cause_chain=["Combat"] (or "Starvation")
      - Set counterfactual_goal=("minimize", "Combat") when MilitaryEscort prevents it

    The Explainer is stateless per call — safe to reuse across episodes.
    """

    def __init__(self, game_state: GameState) -> None:
        self._resolver = game_state.resolver

    def explain(
        self,
        exp: Experience,
        process_stats: dict[str, Any] | None = None,
    ) -> Explanation:
        """Diagnose a single closed episode.

        process_stats, if given, is one process's entry from
        ExperienceBuffer.process_stats() (i.e. process_stats(exp.process_name)
        already keyed/indexed by the caller — see explain_all()). When
        present, statistical_notes gains "*_vs_baseline" fields comparing
        this episode to the pool of episodes for the same process — the
        comparative grounding the module docstring describes.
        """
        if exp.is_open:
            raise ValueError(f"Cannot explain open episode {exp.id}")
        if exp.failure:
            return self._explain_failure(exp, process_stats)
        return self._explain_success(exp, process_stats)

    def explain_all(
        self,
        experiences:   list[Experience],
        process_stats: dict[str, dict[str, Any]] | None = None,
    ) -> list[Explanation]:
        """Diagnose a list of closed episodes.

        process_stats, if given, is the dict returned by
        ExperienceBuffer.process_stats() — i.e. {process_name: {...}}. Each
        episode is compared against the entry for its own process_name (if
        present), giving every explanation a same-activity baseline.
        """
        out = []
        for e in experiences:
            if e.is_open:
                continue
            stats = process_stats.get(e.process_name) if process_stats else None
            out.append(self.explain(e, stats))
        return out

    # ------------------------------------------------------------------
    # Outcome handlers
    # ------------------------------------------------------------------

    def _explain_success(
        self, exp: Experience, process_stats: dict[str, Any] | None = None,
    ) -> Explanation:
        lever    = exp.causal_chain[0] if exp.causal_chain else "?"
        warnings = exp.outcome.get("causal_warnings", [])
        notes    = self._statistical_notes(exp, process_stats)
        open_qs: list[str] = []

        if warnings:
            open_qs.append(
                f"Goal quantity regressed {len(warnings)}x during the wait "
                f"(see statistical_notes.causal_warnings) — episode still succeeded. "
                f"Investigate competing factors."
            )

        return Explanation(
            episode_id=exp.id,
            episode_kind=exp.kind,
            goal=exp.goal,
            success=True,
            failure_kind=None,
            effect=f"{lever} realized at {exp.location} in {exp.turns_active} turns",
            proximate_event=None,
            cause_chain=[],
            is_explicable=False,   # nothing to explain for a success
            counterfactual_goal=None,
            statistical_notes=notes,
            open_questions=open_qs,
        )

    def _explain_failure(
        self, exp: Experience, process_stats: dict[str, Any] | None = None,
    ) -> Explanation:
        if exp.failure_reason == "unit_destroyed":
            return self._explain_unit_destroyed(exp, process_stats)
        else:
            return self._explain_unknown_failure(exp, process_stats)

    def _explain_unit_destroyed(
        self, exp: Experience, process_stats: dict[str, Any] | None = None,
    ) -> Explanation:
        """
        The acting unit was destroyed mid-episode.

        L1 — always: what was being attempted and where.
        L2 — KB query: (causes ?C UnitDestroyed).  Currently returns [].
             When rules exist, traces: cause -> UnitDestroyed -> lever_not_realized.
        L3 — KB query: (prevents ?A cause).  Generates counterfactual goal.
        """
        lever     = exp.causal_chain[0] if exp.causal_chain else "?"
        ctx       = exp.outcome.get("event_context", {})
        unit_type = ctx.get("unit_type", "unit")
        at        = ctx.get("destroyed_at", exp.location)

        effect = (
            f"{unit_type} {exp.actor_id} destroyed at {at} (turn {exp.turn_closed}) — "
            f"{lever} at {exp.location} was never realized"
        )

        causes = self._causes_of("UnitDestroyed")

        if causes:
            cause_name, intermediate = causes[0]   # most specific cause first
            prevention  = self._prevented_by(cause_name)
            cf_goal     = prevention[0] if prevention else None
            return Explanation(
                episode_id=exp.id,
                episode_kind=exp.kind,
                goal=exp.goal,
                success=False,
                failure_kind="structural",
                effect=effect,
                proximate_event="unit_destroyed",
                cause_chain=intermediate + [cause_name],
                is_explicable=True,
                counterfactual_goal=cf_goal,
                statistical_notes=self._statistical_notes(exp, process_stats),
                open_questions=[],
            )
        else:
            return Explanation(
                episode_id=exp.id,
                episode_kind=exp.kind,
                goal=exp.goal,
                success=False,
                failure_kind="structural",
                effect=effect,
                proximate_event="unit_destroyed",
                cause_chain=[],
                is_explicable=False,
                counterfactual_goal=None,
                statistical_notes=self._statistical_notes(exp, process_stats),
                open_questions=[
                    "Cause of unit loss is unknown.  "
                    "To enable explanation, add KB rules such as:  "
                    "(causes Combat UnitDestroyed)  "
                    "(causes Starvation UnitDestroyed)"
                ],
            )

    def _explain_unknown_failure(
        self, exp: Experience, process_stats: dict[str, Any] | None = None,
    ) -> Explanation:
        """Failure reason not handled by any specific case."""
        return Explanation(
            episode_id=exp.id,
            episode_kind=exp.kind,
            goal=exp.goal,
            success=False,
            failure_kind="structural",
            effect=f"{exp.kind} failed: reason={exp.failure_reason!r}",
            proximate_event=exp.failure_reason,
            cause_chain=[],
            is_explicable=False,
            counterfactual_goal=None,
            statistical_notes=self._statistical_notes(exp, process_stats),
            open_questions=[
                f"No handler for failure_reason={exp.failure_reason!r}. "
                f"Add a case to Explainer._explain_failure()."
            ],
        )

    # ------------------------------------------------------------------
    # KB query layer
    # These methods return [] with the current KB.  As causes/prevents
    # rules are added they will populate automatically.
    # ------------------------------------------------------------------

    def _causes_of(self, effect: str) -> list[tuple[str, list[str]]]:
        """
        Query KB: (causes ?cause effect).
        Returns list of (cause_name, intermediate_path) pairs.

        Empty list = KB has no rules for this outcome.
        """
        results = []
        for subst in self._resolver.solve([("causes", Var("c"), effect)]):
            c = reify(Var("c"), subst)
            if not isinstance(c, Var):
                results.append((str(c), []))
        return results

    def _prevented_by(self, cause: str) -> list[Goal]:
        """
        Query KB: (prevents ?action cause).
        Returns (direction, quantity) goal pairs.

        The convention: preventing an event X maps to goal ("minimize", X).
        When more specific quantity mapping is needed, add prevents rules that
        name KB quantities directly.

        Empty list = KB has no prevention rules for this cause.
        """
        results: list[Goal] = []
        for subst in self._resolver.solve([("prevents", Var("a"), cause)]):
            a = reify(Var("a"), subst)
            if not isinstance(a, Var):
                results.append(("minimize", str(a)))
        return results

    # ------------------------------------------------------------------
    # Statistical notes
    # ------------------------------------------------------------------

    def _statistical_notes(
        self, exp: Experience, process_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Extract timing and magnitude observations from the episode.

        Statistical observations are not diagnostic by themselves.  They
        become explanatory when:
          (a) a terminal failure can be attributed to them (comparative mode)
          (b) they exceed a learnable threshold (e.g. "irrigation took > N turns")

        process_stats, if given, is one process's entry from
        ExperienceBuffer.process_stats() — the pooled dynamics for every
        episode of exp.process_name. When present, this episode's timing and
        proximate-quantity figures are compared against that pool's averages
        ("*_vs_baseline" fields), giving (a) a concrete reference instead of
        an open question. (b) is still deferred — it needs a learned/declared
        threshold, not just a baseline.
        """
        notes: dict[str, Any] = {}

        if exp.turns_active is not None:
            notes["turns_active"] = exp.turns_active

        wall = exp.outcome.get("wall_seconds")
        if wall is not None:
            notes["wall_seconds"] = round(wall, 3)

        p_qty   = exp.outcome.get("proximate_qty")
        p_delta = exp.outcome.get("proximate_delta")
        if p_qty is not None:
            notes["proximate_qty"]   = p_qty
            notes["proximate_delta"] = p_delta

        warnings = exp.outcome.get("causal_warnings", [])
        if warnings:
            notes["causal_regression_count"] = len(warnings)
            notes["causal_warnings"]          = warnings

        notes["trace_length"] = len(exp.trace)

        if process_stats:
            notes["process_n"] = process_stats.get("n")

            avg_turns = process_stats.get("avg_turns_taken")
            if avg_turns is not None and exp.turns_active is not None:
                notes["avg_turns_taken_for_process"] = avg_turns
                notes["turns_vs_baseline"] = exp.turns_active - avg_turns

            avg_delta = process_stats.get("avg_proximate_delta")
            if avg_delta is not None and p_delta is not None:
                notes["avg_proximate_delta_for_process"] = avg_delta
                notes["proximate_delta_vs_baseline"] = p_delta - avg_delta

            success_rate = process_stats.get("success_rate")
            if success_rate is not None:
                notes["process_success_rate"] = success_rate

        return notes
