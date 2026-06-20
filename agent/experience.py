"""
Experience recording — memory encoding for decision episodes.

An "experience" is a bounded unit of agency: a commitment made at a specific
moment (episode opened), executed over some turns, and completed when an
observable outcome occurs (episode closed).

State is represented in *causal vocabulary* — KB quantity names from the
influence graph.  This means credit assignment can ask "did TileFood increase
as predicted?" and trace the answer through the same causal structure that
motivated the decision.

                    ┌──────────────────────────────────────┐
                    │        Planner.snapshot_chain()       │
                    │                                      │
                    │  ← THE variational point →           │
                    │                                      │
                    │  Swap this method to experiment       │
                    │  with different representations:      │
                    │    - causal quantities only (current) │
                    │    - raw tile output vectors          │
                    │    - BFC spatial summaries            │
                    │    - learned embeddings               │
                    └──────────────────────────────────────┘

Episode kinds:

    tile_improvement  — worker/settler commits to a lever (e.g. Irrigation)
                        at a tile; closes when hasExtra(tile, lever) is True.

    city_founding     — settler commits to a founding site; closes when
                        build_city is issued (settler unit disappears).

    city_growth       — city opens after founding; sampled periodically or
                        closed when CitySize reaches a threshold.
                        STUB: wired in when city monitoring is built.

Failure taxonomy:

    structural    — unit destroyed (UnitDestroyed event); universal signal,
                    wired in GoalDirectedDecider._check_structural_failures().

    causal        — a quantity in the causal chain moves wrong-sign vs the
                    goal direction; checked per-turn during intent wait and
                    recorded in outcome["causal_warnings"].

    comparative   — current trajectory worse than historical baseline;
                    requires enough closed episodes to compare against.
                    STUB: deferred until experience history is available.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent.process_model import (
    ExemplarStore,
    NullModel,
    Prediction,
    ProcessModel,
    StoragePolicy,
)

log = logging.getLogger(__name__)

Goal = tuple[str, str]   # ("maximize", "CitySize") etc.


def _json_default(obj: Any) -> Any:
    """Fallback encoder for json.dumps — numpy scalars and other odds-and-ends.

    snapshot dicts and outcome fields can contain numpy scalar types
    (e.g. numpy.int64) read straight from civrealm's observation arrays.
    json.dumps doesn't know how to serialise these natively.
    """
    if hasattr(obj, "item"):           # numpy scalar
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

@dataclass
class Experience:
    """One decision episode, from commitment to observed outcome.

    Opened at commitment time (state_at_open is a snapshot from
    Planner.snapshot_chain at the moment the plan is formed).
    Closed when the outcome is observable (state_at_close + outcome filled).

    causal_chain and location are first-class fields so the closer can
    call snapshot_chain(exp.causal_chain, exp.location, obs) without
    needing to recover them from state_at_open.

    Everything needed for credit assignment later should be in here.
    """

    id:             str
    kind:           str                  # "tile_improvement"|"city_founding"|"city_growth"
    goal:           Goal
    actor_id:       Any
    turn_opened:    int
    time_opened:    float                # wall-clock (time.time()) at commitment
    causal_chain:   tuple[str, ...]      # structural — what quantities we track
    location:       tuple[int, int]      # spatial bound — the target tile
    state_at_open:  dict[str, Any]       # chain quantity values at commitment

    # The KIF process being instantiated — e.g. "TileIrrigation", "TileMining",
    # "CityFounding".  This is the natural *bin* for learning: group episodes
    # by process_name to generalize over one activity's dynamics (success
    # rate, turns-to-complete, typical effect on the proximate quantity)
    # independent of *which* unit/city/tile it happened on or *when* — the
    # same way "Combat" episodes get pooled to learn combat dynamics rather
    # than tracked per-unit. See ExperienceBuffer.by_process()/process_stats().
    # Defaults to "unknown" for callers that don't specify it (older tests).
    process_name:   str                  = "unknown"

    # Filled in at close — None means still open
    turn_closed:    int | None           = None
    time_closed:    float | None         = None  # wall-clock at outcome
    state_at_close: dict[str, Any]       = field(default_factory=dict)
    outcome:        dict[str, Any]       = field(default_factory=dict)

    # Per-turn trace — one entry per sample, from open to close.
    # Each entry is a snapshot dict (from Planner.snapshot_chain) augmented
    # with "_turn" (game turn) and "_time" (wall-clock), making it
    # self-describing and ready for offline ML use.
    #
    # Sampling granularity is per-turn now; finer-grain event-based
    # sampling can be added later by calling ExperienceBuffer.sample()
    # from any part of the decision loop (e.g. on UnitMoved events).
    trace:          list[dict[str, Any]] = field(default_factory=list)

    # Failure fields — set when the episode ends abnormally
    failure:        bool                 = False
    failure_reason: str | None           = None

    # --- history / model fields ------------------------------------------
    # plan_id + ordinal link the per-action histories that compose one plan:
    # the larger plan-level episode is reconstructed by group_by(plan_id).
    # (Per-step segmentation populates these; plan-level episodes default to
    # their own id / 0 so the grouping is still well-defined.)
    plan_id:        str | None           = None
    ordinal:        int                  = 0
    # The spacetime region this history describes change within.  A tile for a
    # tile-local action, or a coarser region term (e.g. ("regionOf", center))
    # for aggregate/continuous goals — space localises the effect.  Defaults to
    # `location` for point-grained histories.
    spatial_extent: Any                  = None
    # The model's expectation at commitment, stamped by ExperienceBuffer.add()
    # — lets close() measure prediction error against the prediction actually
    # made, and records "what we expected" alongside "what happened".
    prediction:     Prediction | None    = None

    @property
    def is_open(self) -> bool:
        return self.turn_closed is None

    @property
    def turns_active(self) -> int | None:
        if self.turn_closed is None:
            return None
        return self.turn_closed - self.turn_opened

    def __repr__(self) -> str:
        status = "open" if self.is_open else f"closed(t={self.turns_active})"
        fail   = f" FAILED({self.failure_reason})" if self.failure else ""
        return (
            f"Experience({self.id} {self.kind}/{self.process_name} goal={self.goal} "
            f"actor={self.actor_id} {status}{fail})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Flat JSON-serialisable representation for offline analysis.

        Tuples (goal, causal_chain, location) are left as-is — json.dumps
        encodes tuples as arrays natively.  Use _json_default for any
        leftover numpy scalars in state_at_open/close or outcome.
        """
        return {
            "id":             self.id,
            "kind":           self.kind,
            "process_name":   self.process_name,
            "goal":           list(self.goal),
            "actor_id":       self.actor_id,
            "turn_opened":    self.turn_opened,
            "time_opened":    self.time_opened,
            "causal_chain":   list(self.causal_chain),
            "location":       list(self.location),
            "state_at_open":  self.state_at_open,
            "turn_closed":    self.turn_closed,
            "time_closed":    self.time_closed,
            "state_at_close": self.state_at_close,
            "outcome":        self.outcome,
            "trace":          self.trace,
            "failure":        self.failure,
            "failure_reason": self.failure_reason,
            "is_open":        self.is_open,
            "plan_id":        self.plan_id,
            "ordinal":        self.ordinal,
            "spatial_extent": self.spatial_extent,
            "prediction":     self.prediction.to_dict() if self.prediction else None,
        }


# ---------------------------------------------------------------------------
# Episode lifecycle
# ---------------------------------------------------------------------------

def open_episode(
    kind:         str,
    goal:         Goal,
    actor_id:     Any,
    turn:         int,
    chain:        tuple[str, ...],
    location:     tuple[int, int],
    snapshot:     dict[str, Any],
    t:            float | None = None,
    process_name: str = "unknown",
) -> Experience:
    """Create and return an open Experience at the moment of commitment.

    Parameters
    ----------
    kind:
        Episode kind string: "tile_improvement", "city_founding", etc.
    goal:
        The (direction, quantity) pair motivating this commitment.
    actor_id:
        The unit or city id responsible.
    turn:
        Current game turn.
    chain:
        The causal chain tuple from Planner (lever … goal quantity).
        Stored as first-class field so the closer can re-snapshot.
    location:
        The target tile (x, y).  First-class field for the same reason.
    snapshot:
        Pre-computed state dict from Planner.snapshot_chain().
        The variational point — swap snapshot_chain to change representation.
    t:
        Wall-clock time of commitment (defaults to time.time()).  Pass an
        explicit value in tests or replay to control the timestamp.
    process_name:
        The KIF process this episode instantiates (e.g. "TileIrrigation",
        "CityFounding") — typically Plan.process_name. This is the bin key
        used by ExperienceBuffer.by_process()/process_stats() to generalize
        over an activity's dynamics across actors/locations/time. Defaults
        to "unknown" for callers that don't track it.
    """
    now = t if t is not None else time.time()
    exp = Experience(
        id=uuid.uuid4().hex[:8],
        kind=kind,
        goal=goal,
        actor_id=actor_id,
        turn_opened=turn,
        time_opened=now,
        causal_chain=tuple(chain),
        location=location,
        state_at_open=snapshot,
        process_name=process_name,
    )
    # First trace entry — baseline state at commitment.
    exp.trace.append({"_turn": turn, "_time": now, **snapshot})
    log.debug("Experience opened  %s", exp)
    return exp


def close_episode(
    exp:            Experience,
    turn:           int,
    snapshot:       dict[str, Any],
    failure:        bool       = False,
    failure_reason: str | None = None,
    t:              float | None = None,
    **outcome_fields: Any,
) -> None:
    """Close an open Experience with the observed outcome.

    Parameters
    ----------
    exp:
        The open episode to close.
    turn:
        Current game turn.
    snapshot:
        Pre-computed state dict from Planner.snapshot_chain() at close time.
    failure:
        True if the episode ended due to a failure (unit destroyed, etc.).
    failure_reason:
        Short string identifying the failure cause, e.g. "unit_destroyed".
    t:
        Wall-clock time of outcome (defaults to time.time()).
    **outcome_fields:
        Episode-kind-specific outcome fields, e.g.
          tile_improvement: lever_realized=True/False
          city_founding:    city_founded=True, site=(x,y)
          city_growth:      city_size=N
    """
    now = t if t is not None else time.time()

    # Proximate delta: find the first numeric (non-bool) quantity whose value
    # was recorded at both open and close.  This is typically the first
    # TileQuantity in the chain (e.g. TileFood) — independent of whether a
    # relevant city exists.
    proximate_qty   = None
    proximate_delta = None
    for qty in exp.causal_chain:
        v_open  = exp.state_at_open.get(qty)
        v_close = snapshot.get(qty)
        if isinstance(v_open, float) and isinstance(v_close, float):
            proximate_qty   = qty
            proximate_delta = v_close - v_open
            break

    exp.turn_closed    = turn
    exp.time_closed    = now
    exp.state_at_close = snapshot
    exp.failure        = failure
    exp.failure_reason = failure_reason
    # Merge with any fields already in outcome (e.g. causal_warnings accumulated
    # by _check_causal_health during the wait).  Close-time fields take precedence
    # over anything pre-accumulated except for causal_warnings, which are appended.
    existing_warnings = exp.outcome.get("causal_warnings", [])
    exp.outcome = {
        **exp.outcome,           # preserve accumulated fields (causal_warnings, etc.)
        "turns_taken":      turn - exp.turn_opened,
        "wall_seconds":     now - exp.time_opened,
        "proximate_qty":    proximate_qty,
        "proximate_delta":  proximate_delta,
        **outcome_fields,        # caller-provided outcome fields take precedence
    }
    # Ensure causal_warnings are never lost by the **outcome_fields override
    if existing_warnings and "causal_warnings" not in outcome_fields:
        exp.outcome["causal_warnings"] = existing_warnings
    # Final trace entry — state at outcome.
    exp.trace.append({"_turn": turn, "_time": now, **snapshot})
    log.debug("Experience closed  %s  outcome=%s", exp, exp.outcome)


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------

class ExperienceBuffer:
    """Accumulates open and closed episodes for one game.

    Currently lives on GoalDirectedDecider; can move to CognitiveSystem or
    WorkingMemory when multi-component access is needed.

    Open episodes are keyed by actor_id for fast intent-close lookup.

    Two memory systems, kept deliberately separate (the gist/episodic split):

      * The per-process **models** are the unbiased "gist" — updated on EVERY
        closed history, regardless of whether the record is retained.  This is
        what predictions come from.  Updating always is what stops the model
        being skewed by selective storage.

      * ``_closed`` is the **episodic** store — retained *selectively* by the
        StoragePolicy (surprise / uncertainty / exemplar coverage).  Empty of a
        real model, the NullModel reports maximal uncertainty so everything is
        kept (cold start), preserving today's behaviour.

    A learning algorithm is injected via ``model_factory`` (and exemplar
    selection via ``exemplar_factory``); nothing here implements one.
    """

    def __init__(
        self,
        model_factory:    Callable[[], ProcessModel]  = NullModel,
        exemplar_factory: Callable[[], ExemplarStore] = ExemplarStore,
        policy:           StoragePolicy | None        = None,
    ) -> None:
        self._open:   dict[Any, Experience] = {}
        self._closed: list[Experience]       = []
        # Per-process predictive models (the gist) and exemplar sets, created
        # lazily on first sighting of a process_name.
        self._model_factory    = model_factory
        self._exemplar_factory = exemplar_factory
        self._policy           = policy or StoragePolicy()
        self._models:    dict[str, ProcessModel] = {}
        self._exemplars: dict[str, ExemplarStore] = {}

    def model_for(self, process_name: str) -> ProcessModel:
        """The (lazily-created) predictive model for a process — the gist."""
        m = self._models.get(process_name)
        if m is None:
            m = self._models[process_name] = self._model_factory()
        return m

    def exemplars_for(self, process_name: str) -> ExemplarStore:
        """The (lazily-created) exemplar set for a process."""
        e = self._exemplars.get(process_name)
        if e is None:
            e = self._exemplars[process_name] = self._exemplar_factory()
        return e

    def add(self, exp: Experience) -> None:
        """Register a newly-opened episode, stamping the model's prediction.

        The prediction is the expectation at commitment time; close() measures
        the eventual outcome against it.
        """
        exp.prediction = self.model_for(exp.process_name).predict(exp)
        self._open[exp.actor_id] = exp

    def get_open(self, actor_id: Any) -> Experience | None:
        return self._open.get(actor_id)

    def sample(
        self,
        actor_id: Any,
        turn:     int,
        snapshot: dict[str, Any],
        t:        float | None = None,
    ) -> None:
        """Append a per-turn sample to the open episode's trace.

        Called from the decision loop each turn while an episode is active.
        For finer-grain sampling (e.g. per-event), call this from any point
        that has a fresh snapshot — the _turn and _time fields distinguish
        entries regardless of call site.

        No-op if there is no open episode for actor_id.
        """
        exp = self._open.get(actor_id)
        if exp is None:
            return
        now = t if t is not None else time.time()
        exp.trace.append({"_turn": turn, "_time": now, **snapshot})
        log.debug(
            "Sampled %s at turn %d  (trace len=%d)", exp.id, turn, len(exp.trace)
        )

    def close(
        self,
        actor_id:       Any,
        turn:           int,
        snapshot:       dict[str, Any],
        failure:        bool       = False,
        failure_reason: str | None = None,
        t:              float | None = None,
        **outcome_fields: Any,
    ) -> Experience | None:
        """Close the open episode for actor_id, if one exists.

        Always folds the completed history into the process model (the gist),
        then retains the record episodically only when the StoragePolicy says
        it teaches something (surprise / uncertainty / exemplar coverage).
        """
        exp = self._open.pop(actor_id, None)
        if exp is None:
            return None
        close_episode(exp, turn, snapshot,
                      failure=failure, failure_reason=failure_reason,
                      t=t, **outcome_fields)

        # Gist: update the unbiased model on every closed history.
        model = self.model_for(exp.process_name)
        model.update(exp)

        # Exemplars: a separate, bounded coverage store, considered regardless
        # of surprise — they record where the model *applies*, not where it
        # fails.  (Stub admission accepts until full.)
        self.exemplars_for(exp.process_name).consider(exp)

        # Episodic retention: keep the full record when the outcome violated the
        # prediction or the model was uncertain.  With the NullModel uncertainty
        # is infinite, so everything is retained — today's behaviour, until a
        # real model makes this selective.
        surprise    = model.surprise(exp.prediction, exp) if exp.prediction else 0.0
        uncertainty = model.uncertainty(exp)
        if self._policy.decide(surprise, uncertainty):
            self._closed.append(exp)
        else:
            log.debug("Experience %s not retained (unsurprising, confident)", exp.id)
        return exp

    def all_closed(self) -> list[Experience]:
        return list(self._closed)

    def all_open(self) -> list[Experience]:
        return list(self._open.values())

    def by_process(self, include_open: bool = True) -> dict[str, list[Experience]]:
        """Group episodes by process_name — the bin to learn within.

        Returns e.g. {"TileIrrigation": [...], "CityFounding": [...], ...}.
        Use this to pull every episode of one activity, regardless of which
        unit/city/tile it happened on or when, for credit assignment or for
        training a per-process dynamics model. See process_stats() for a
        ready-made aggregate summary of each bin.

        Parameters
        ----------
        include_open:
            If True (default), episodes still open at call time are included
            in their process's bin too (their outcome fields will be empty).
        """
        bins: dict[str, list[Experience]] = {}
        records = list(self._closed)
        if include_open:
            records += list(self._open.values())
        for exp in records:
            bins.setdefault(exp.process_name, []).append(exp)
        return bins

    def process_stats(self) -> dict[str, dict[str, Any]]:
        """Aggregate outcome statistics per process_name, over closed episodes.

        This is the "generalize over an activity's dynamics" view: pool every
        episode by the KIF process it instantiated (TileIrrigation,
        CityFounding, TileMining, ...) — independent of *which* unit, city,
        or tile it ran on — and summarize how that process tends to play out:
        how often it succeeds, how long it takes, how much it moves the
        proximate quantity, and how it tends to fail.

        This is the seed for learned process models, e.g. "TileIrrigation
        succeeds 80% of the time, takes ~2 turns, and raises TileFood by ~1.0
        when it does" — the same generalization-over-instances used to learn
        combat dynamics from a pool of "Combat" episodes rather than tracking
        outcomes per unit. It also gives the Explainer a baseline to compare
        a single episode against (the "comparative" failure mode).
        """
        raw: dict[str, dict[str, Any]] = {}
        for exp in self._closed:
            s = raw.setdefault(exp.process_name, {
                "n": 0, "succeeded": 0, "failed": 0,
                "turns_taken": [], "proximate_deltas": [],
                "failure_reasons": {},
            })
            s["n"] += 1
            if exp.failure:
                s["failed"] += 1
                reason = exp.failure_reason or "unknown"
                s["failure_reasons"][reason] = s["failure_reasons"].get(reason, 0) + 1
            else:
                s["succeeded"] += 1
            turns_taken = exp.outcome.get("turns_taken")
            if turns_taken is not None:
                s["turns_taken"].append(turns_taken)
            delta = exp.outcome.get("proximate_delta")
            if delta is not None:
                s["proximate_deltas"].append(delta)

        def _avg(xs: list[float]) -> float | None:
            return sum(xs) / len(xs) if xs else None

        return {
            process: {
                "n":                   s["n"],
                "succeeded":           s["succeeded"],
                "failed":              s["failed"],
                "success_rate":        s["succeeded"] / s["n"] if s["n"] else None,
                "avg_turns_taken":     _avg(s["turns_taken"]),
                "avg_proximate_delta": _avg(s["proximate_deltas"]),
                "failure_reasons":     s["failure_reasons"],
            }
            for process, s in raw.items()
        }

    def summary_dict(self) -> dict[str, Any]:
        """Structured summary — counts by kind, by process, and failure reason.

        Used both for the human-readable summary() string and for
        machine-readable summary.json written at end-of-game.
        """
        kinds: dict[str, int] = {}
        failed = 0
        failure_reasons: dict[str, int] = {}
        for exp in self._closed:
            kinds[exp.kind] = kinds.get(exp.kind, 0) + 1
            if exp.failure:
                failed += 1
                reason = exp.failure_reason or "unknown"
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        return {
            "open":            len(self._open),
            "closed":          len(self._closed),
            "failed":          failed,
            "by_kind":         kinds,
            "failure_reasons": failure_reasons,
            "by_process":      self.process_stats(),
        }

    def summary(self) -> str:
        s = self.summary_dict()
        return (
            f"ExperienceBuffer(open={s['open']}, "
            f"closed={s['closed']}, "
            f"failed={s['failed']}, "
            f"by_kind={s['by_kind']})"
        )

    def to_jsonl(self, path: str | Path, include_open: bool = True) -> int:
        """Write all episodes to a JSONL file, one record per line.

        Parameters
        ----------
        path:
            Output file path. Parent directories are created if needed.
        include_open:
            If True (default), episodes still open at call time are
            included too — these represent commitments whose outcome was
            never observed before the game ended (e.g. truncated by the
            turn limit). They are written as-is (turn_closed=None,
            is_open=True) so they're distinguishable from resolved episodes.

        Returns
        -------
        int
            Number of records written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        records = list(self._closed)
        if include_open:
            records += list(self._open.values())
        with open(path, "w", encoding="utf-8") as f:
            for exp in records:
                f.write(json.dumps(exp.to_dict(), default=_json_default) + "\n")
        log.info("Wrote %d experience record(s) to %s", len(records), path)
        return len(records)

    def __repr__(self) -> str:
        return f"ExperienceBuffer(open={len(self._open)}, closed={len(self._closed)})"
