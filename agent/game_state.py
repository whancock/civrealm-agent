"""
GameState — the shared blackboard for all cognitive subsystems.

Owns the three pieces of derived state that were previously fragmented
across Planner, Explainer, and the CognitiveSystem loop:

  1. Database (static KB + per-turn dynamic facts)
  2. Resolver (backward-chaining, with external predicates registered once)
  3. ObservationOracle (numeric/identity lookups from the current obs)

All subsystems (Planner, Explainer, Decider) receive a reference to the
shared GameState at construction time and treat it as read-only during
queries.  The single mutation point is ``ingest(obs, info)``, called once
per new observation — it rebuilds the dynamic fact layer, repoints the
oracle, and returns the new Percept for the cognitive cycle to use.

This is the blackboard pattern: a shared working memory of facts that
all subsystems operate on, updated once at the perception boundary.

Architecture
------------
  GameState
   ├─ db          Database — static KB compiled once + dynamic facts
   ├─ resolver    Resolver — over db, externals registered once
   ├─ oracle      ObservationOracle — numeric/identity reads from obs
   └─ ingest()    single entry point: new obs → rebuild all derived state
"""

from __future__ import annotations

import logging
from typing import Any

from kb import KB
from agent.oracle import ObservationOracle, populate_dynamic
from agent.perception import Percept, perceive
from agent.resolver import Database, Resolver, Var

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Static database builder — moved here from planner.py
# ---------------------------------------------------------------------------

def _to_resolver_term(expr: Any) -> Any:
    """Convert a parsed KIF expression to a resolver term.

    Atoms starting with '?' become Var objects; all other atoms and ground
    constants are returned unchanged.  Compound expressions (tuples) are
    recursed into element by element.

    Examples::

        "Grassland"          → "Grassland"
        "?tile"              → Var("tile")
        ("isa", "?t", "C")   → ("isa", Var("t"), "C")
    """
    if isinstance(expr, str):
        return Var(expr[1:]) if expr.startswith("?") else expr
    if isinstance(expr, tuple):
        return tuple(_to_resolver_term(e) for e in expr)
    return expr


def build_static_db(kb: KB) -> Database:
    """Convert KB assertions to a static resolver Database.

    Ground facts (plain S-expressions) are added as facts.
    Horn clause rules, written in the KIF backward-chaining form::

        (<= consequent body1 body2 ...)

    are recognised by the leading '<=' and added as rules.  The
    ?variable convention is used for logical variables; they are
    converted to Var objects by _to_resolver_term().
    """
    db = Database()

    for assertion in kb.assertions:
        if not isinstance(assertion, tuple) or not assertion:
            continue
        if assertion[0] == "<=":
            # Horn clause: (<= head body1 body2 ...)
            head = _to_resolver_term(assertion[1])
            body = [_to_resolver_term(b) for b in assertion[2:]]
            db.add_rule(head, body)
        else:
            # Facts get the same ?var → Var conversion as rules.  Every
            # ground fact in the KB is variable-free, so this is an identity
            # op for them; it matters only for fact-valued *schemas* whose
            # arguments are quoted literals containing variables — e.g.
            #   (processAdds TileIrrigation ?unit ?tile (hasExtra ?tile Irrigation))
            # whose effect literal must hold real Var objects so the planner
            # can ground it by unification/reify.
            db.add_fact(_to_resolver_term(assertion))

    log.debug("Built static DB: %s", db)
    return db


# ---------------------------------------------------------------------------
# GameState
# ---------------------------------------------------------------------------

class GameState:
    """Single authoritative owner of the agent's derived world state.

    Parameters
    ----------
    kb:
        Pre-loaded knowledge base (from .kif files).  The KB's raw
        assertions are compiled into a resolver Database once at
        construction time; the KB itself is not retained.
    """

    def __init__(self, kb: KB) -> None:
        # ---- Static layer (built once) ------------------------------------
        self.db: Database = build_static_db(kb)

        # Entity type index: KB quantity name → entity type string.
        # Used by the oracle constructor and by Planner.snapshot_chain to
        # dispatch obs reads to the right array.
        # Built from (isa X TileQuantity/CityQuantity/PlayerQuantity) facts.
        self.entity_types: dict[str, str] = {
            clause.head[1]: clause.head[2]
            for clause in self.db.clauses_for("isa")
            if not clause.body and len(clause.head) == 3
        }

        # Oracle — answers numeric/identity lookups from the latest obs.
        self.oracle: ObservationOracle = ObservationOracle(self.entity_types)

        # Resolver — backward-chaining over the shared Database, with
        # external predicates registered exactly once.
        self.resolver: Resolver = Resolver(self.db)
        self.resolver.register_external("valueOf", self.oracle.value_of)
        self.resolver.register_external("hasTech", self.oracle.has_tech)

        log.debug("GameState initialised: %s", self.db)

    # ------------------------------------------------------------------
    # Single ingest point — called once per new observation
    # ------------------------------------------------------------------

    def ingest(self, obs: dict[str, Any], info: dict[str, Any]) -> Percept:
        """Update all derived state from a new observation.

        This is the single mutation point for the blackboard:
          1. Perceive: build an immutable Percept snapshot.
          2. Retract last turn's dynamic facts, assert this turn's.
          3. Repoint the oracle at the new observation.

        Returns the new Percept so the caller (CognitiveSystem) can hand
        it to WorkingMemory for the event-detection / decision window.

        Parameters
        ----------
        obs:
            Raw observation dict from civrealm.
        info:
            Info dict from civrealm (contains available_actions, turn, etc.).
        """
        percept = perceive(obs, info)

        # Rebuild the dynamic fact layer (terrainOf, hasExtra, adjacentTile,
        # unitAt, cityAt) from the fresh observation.
        self.db.retract_dynamic()
        populate_dynamic(
            self.db, obs,
            wrapx=self.oracle.wrapx,
            wrapy=self.oracle.wrapy,
        )

        # Repoint the oracle at the new obs for numeric/identity lookups.
        self.oracle.update(obs)

        return percept

    def __repr__(self) -> str:
        return f"GameState({self.db})"
