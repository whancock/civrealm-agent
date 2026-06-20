"""
Process models — the *predictive* side of experience, with no learning yet.

A process model answers, for one KIF process (TileIrrigation, Navigation,
CityFounding, Combat, …): "given the situation, what do I expect to happen,
and how sure am I?"  It is fed *histories* — sampled trajectories of the
causally-relevant quantities within a spacetime region (see agent.experience)
— and it is asked, at the moment an action's outcome is observed, whether that
outcome was *surprising* or whether the model was *uncertain*.  Those two
judgements gate episodic storage (event-cognition style: remember at
prediction error / uncertainty), while the model itself is updated on *every*
history so its running "gist" stays unbiased.

This module is deliberately algorithm-free.  It defines the seam — abstract
ProcessModel, a Prediction record, an episodic StoragePolicy, and a bounded
ExemplarStore — plus a NullModel that learns nothing and is maximally
uncertain, so the whole pipeline runs end-to-end before any learner exists.
A parametric (Welford), exemplar/k-NN, or neural model is just another
ProcessModel subclass injected via ExperienceBuffer's model_factory; nothing
downstream changes.

Design intent (not implemented here, recorded so the seam fits it):
  - the *features* a model conditions on are derived from the causal graph
    (the other influences on the outcome quantity), not hand-picked;
  - the *spatial grain* of a history (tile, city workable region, …) is part
    of the history, so a model can learn at whatever grain localises the
    effect — including aggregate quantities for continuous "phase" goals
    (e.g. maximise a city's food production) rather than discrete completions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from agent.running_stats import RunningStats


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

@dataclass
class Prediction:
    """A model's expectation for an action's outcome, formed before it happens.

    Stamped onto the open history at commitment time, then handed back to the
    model's ``surprise`` at close so prediction error is measured against the
    expectation actually made ("predicted 3 turns, took 6").  The buffer treats
    it opaquely; each model decides what to put in it.

    Attributes
    ----------
    values:
        Named expected outcomes — e.g. {"turns_taken": 3.0, "TileFood": 1.0}.
        Free-form so any model can populate whatever it predicts.
    uncertainty:
        The model's epistemic confidence about this prediction (higher = knows
        less).  Drives the uncertainty arm of the storage gate.
    model:
        Name of the producing model, for provenance in the stored record.
    meta:
        Anything else the model wants to carry (neighbour ids, variances, …).
    """

    values:      dict[str, float] = field(default_factory=dict)
    uncertainty: float | None     = None
    model:       str              = "null"
    meta:        dict[str, Any]   = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "values":      self.values,
            "uncertainty": self.uncertainty,
            "model":       self.model,
            "meta":        self.meta,
        }


# ---------------------------------------------------------------------------
# Model interface
# ---------------------------------------------------------------------------

class ProcessModel(ABC):
    """Predictive model of one process's dynamics, learned from histories.

    Algorithm-agnostic: parametric running stats, exemplar/k-NN, or a neural
    net all satisfy this interface.  The contract:

      predict(context)             → Prediction, before the action runs.
      update(history)              → fold a completed history into the model
                                     (called on EVERY close — the unbiased gist).
      surprise(prediction, history)→ how far the observed history fell from the
                                     prediction (>= 0, ideally standardised).
      uncertainty(context)         → epistemic uncertainty about this context
                                     (e.g. few samples nearby).

    `context` and `history` are both the episode/History object
    (agent.experience.Experience): at predict-time only its opening state is
    populated; at update/surprise-time it carries the full trace and outcome.
    A model reads whatever fields it needs.
    """

    @abstractmethod
    def predict(self, context: Any) -> Prediction:
        ...

    @abstractmethod
    def update(self, history: Any) -> None:
        ...

    @abstractmethod
    def surprise(self, prediction: Prediction, history: Any) -> float:
        ...

    @abstractmethod
    def uncertainty(self, context: Any) -> float:
        ...


class NullModel(ProcessModel):
    """A model that knows nothing — the bootstrap default.

    Predicts nothing, learns nothing, and reports *maximal* uncertainty.  With
    the default StoragePolicy that means every history is retained, which is
    the correct cold-start behaviour: "remember everything until you can
    predict."  Swapping in a real model is the only change needed to make
    storage selective.
    """

    def predict(self, context: Any) -> Prediction:
        return Prediction(model="null", uncertainty=float("inf"))

    def update(self, history: Any) -> None:
        pass

    def surprise(self, prediction: Prediction, history: Any) -> float:
        return 0.0

    def uncertainty(self, context: Any) -> float:
        return float("inf")


# ---------------------------------------------------------------------------
# Parametric model — per-process running marginals (the Welford "gist")
# ---------------------------------------------------------------------------

def outcome_dimensions(history: Any) -> dict[str, float]:
    """Extract the scalar outcome dimensions of a closed history.

    The quantities we model, derived from the history itself (not hardcoded):

      "turns_taken"   — duration (cost), from outcome.
      "success"       — 1.0 unless the episode failed (Bernoulli).
      "d_<Quantity>"  — the change in each *numeric* tracked quantity between
                        open and close (effect/benefit), e.g. "d_TileFood".
                        The tracked set comes from the causal chain via
                        snapshot_chain, so new quantities (e.g. RegionFood for
                        dual-scope) appear automatically.

    Booleans (e.g. the lever-presence quantity) and "_"-prefixed metadata keys
    are skipped — presence is captured by "success", not by a delta.
    """
    out: dict[str, float] = {}

    turns = (getattr(history, "outcome", {}) or {}).get("turns_taken")
    if isinstance(turns, (int, float)) and not isinstance(turns, bool):
        out["turns_taken"] = float(turns)

    out["success"] = 0.0 if getattr(history, "failure", False) else 1.0

    open_s  = getattr(history, "state_at_open", {}) or {}
    close_s = getattr(history, "state_at_close", {}) or {}
    for qty, v_open in open_s.items():
        if isinstance(qty, str) and qty.startswith("_"):
            continue   # metadata (_location, _city_id)
        v_close = close_s.get(qty)
        if (
            isinstance(v_open, (int, float)) and not isinstance(v_open, bool)
            and isinstance(v_close, (int, float)) and not isinstance(v_close, bool)
        ):
            out[f"d_{qty}"] = float(v_close) - float(v_open)
    return out


class ParametricModel(ProcessModel):
    """Per-process running marginals over the outcome dimensions (Welford gist).

    Keeps one RunningStats per dimension returned by :func:`outcome_dimensions`
    — duration, each tracked-quantity delta, and success — updated on every
    closed history.  Predictions are the running means with an n-based
    uncertainty; surprise is the maximum standardised (z) error across
    dimensions, measured against the prediction *stamped at commitment* so it
    reflects the expectation actually made.

    Marginals only (no cross-dimension covariance) and no context conditioning
    yet — this is the unbiased coarse gist and the prior a context-sensitive
    learner (exemplar k-NN) shrinks toward.
    """

    def __init__(self, warmup: int = 5) -> None:
        # warmup: while the least-sampled dimension has fewer than this many
        # observations the model reports uncertainty ≥ 1 (storage retains
        # everything), then it tapers off — the cold-start curriculum.
        self._warmup = warmup
        self._dims: dict[str, RunningStats] = {}

    def _stat(self, dim: str) -> RunningStats:
        s = self._dims.get(dim)
        if s is None:
            s = self._dims[dim] = RunningStats()
        return s

    def _min_n(self) -> int:
        return min((s.n for s in self._dims.values()), default=0)

    def update(self, history: Any) -> None:
        for dim, value in outcome_dimensions(history).items():
            self._stat(dim).update(value)

    def predict(self, context: Any) -> Prediction:
        stats = {d: (s.mean, s.std, s.n) for d, s in self._dims.items()}
        return Prediction(
            values={d: s.mean for d, s in self._dims.items()},
            uncertainty=self._warmup / (self._min_n() + 1),
            model="parametric",
            meta={"stats": stats},
        )

    def uncertainty(self, context: Any) -> float:
        return self._warmup / (self._min_n() + 1)

    def surprise(self, prediction: Prediction, history: Any) -> float:
        actual = outcome_dimensions(history)
        stats  = prediction.meta.get("stats", {})
        z_max  = 0.0
        for dim, (mu, sd, n) in stats.items():
            if dim not in actual or n < 2:
                continue                      # not enough history to judge
            if sd <= 0.0:
                z = 0.0 if actual[dim] == mu else float("inf")
            else:
                z = abs(actual[dim] - mu) / sd
            z_max = max(z_max, z)
        return z_max


# ---------------------------------------------------------------------------
# Episodic storage gate
# ---------------------------------------------------------------------------

@dataclass
class StoragePolicy:
    """Decides whether a closed history is worth keeping episodically.

    Event-cognition gating: retain a history when the outcome *violated* the
    prediction (surprise) or the model was *uncertain* about it, plus anything
    selected for exemplar coverage.  The model owns *how* surprise and
    uncertainty are computed; the thresholds for *acting* on them live here.

    Separating this from the model keeps the running gist unbiased: the model
    is updated on every close regardless of this decision (see ExperienceBuffer),
    so gating storage never starves or skews what the model learns.

    Exemplar coverage is a *separate* store (ExemplarStore), considered
    independently — exemplars record where the model *applies*, not where it
    *fails*, so they are not gated by surprise.
    """

    surprise_threshold:    float = 2.0   # standardised error to count as a violation
    uncertainty_threshold: float = 1.0   # at/above this, keep it to reduce uncertainty

    def decide(self, surprise: float, uncertainty: float) -> bool:
        return (
            surprise      >= self.surprise_threshold
            or uncertainty >= self.uncertainty_threshold
        )


# ---------------------------------------------------------------------------
# Exemplars
# ---------------------------------------------------------------------------

class ExemplarStore:
    """A bounded set of representative histories for one process.

    Exemplars do a different job from surprises: surprises mark where the
    aggregate model *fails*; exemplars span where it *applies*, so a future
    case-based reasoner (k-NN over causal features) always has a nearby
    concrete instance, and explanations have something to point at.

    Admission is the pluggable seam — a diversity-preserving / reservoir policy
    goes here later.  This stub simply accepts until full, then declines; no
    selection learning yet.
    """

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = capacity
        self._items: list[Any] = []

    def consider(self, history: Any) -> bool:
        """Admit *history* if there is room; return whether it was admitted."""
        if len(self._items) < self.capacity:
            self._items.append(history)
            return True
        return False   # diversity / reservoir admission goes here later

    def all(self) -> list[Any]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"ExemplarStore({len(self._items)}/{self.capacity})"
