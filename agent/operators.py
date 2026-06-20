"""
Operator bridge: KB process schemas -> grounded STRIPS operators.

This is the single place that translates the declarative knowledge base
into the precondition / add / delete vocabulary a planner reasons over.
Everything downstream (intent extraction, and the recursive regression
planner to come) works against the `Operator` dataclass and never touches
the KB's representation directly.

Two KB sources are joined, both keyed by process name:

  preconditions  ← the body of the (canApply <Process> ?unit ?tile) Horn
                   clause in rules.kif, with ?unit/?tile ground to the
                   plan's unit and tile.  Static terrain checks, the
                   spatial (unitAt ...) fluent, and negated conditions all
                   come through verbatim; classifying them is the planner's
                   job, not this module's.

  adds / deletes ← the (processAdds <Process> ?unit ?tile <literal>) /
                   (processDeletes ...) facts in processes.kif, each a
                   world-state literal in the same vocabulary as the
                   preconditions, ground the same way.

Nothing here decides *which* predicates are fluent vs. static, nor does it
test whether a precondition currently holds — it only grounds the schema.
That keeps the bridge domain-general: add a new process with a canApply
rule and a processAdds fact and it becomes plannable with no code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.resolver import Database, Term, reify, unify

__all__ = ["Operator", "operator_for"]


@dataclass(frozen=True)
class Operator:
    """A process grounded to a concrete (unit, tile) as a STRIPS operator.

    Attributes
    ----------
    process:
        The KIF process name (e.g. 'TileIrrigation').
    preconditions:
        Ground (or partially ground) literals from the canApply body.
        May contain unbound Vars for existentially-quantified locals such
        as ?terrain, and ('not', literal) entries for negated conditions —
        the planner evaluates/partitions these, this module does not.
    adds, deletes:
        Fully ground world-state literals the operator brings about /
        removes, from processAdds / processDeletes.
    """

    process:       str
    preconditions: tuple[Term, ...]
    adds:          tuple[Term, ...]
    deletes:       tuple[Term, ...]


def _effect_literals(
    db:       Database,
    functor:  str,
    process:  str,
    unit_id:  Any,
    tile:     tuple[int, int],
) -> tuple[Term, ...]:
    """Ground every (functor <process> ?unit ?tile <literal>) effect schema.

    The ?unit/?tile slots are bound positionally by unifying the schema's
    first four head positions against the concrete call, so the effect
    literal is grounded regardless of what the schema names its variables.
    """
    out: list[Term] = []
    target = (functor, process, unit_id, tile)
    for clause in db.clauses_for(functor):
        head = clause.head
        if len(head) != 5 or head[1] != process:
            continue
        subst = unify(head[:4], target, {})
        if subst is not None:
            out.append(reify(head[4], subst))
    return tuple(out)


def operator_for(
    db:      Database,
    process: str,
    unit_id: Any,
    tile:    tuple[int, int],
) -> Operator:
    """Build the grounded Operator for *process* at (unit_id, tile).

    Reads the canApply body for preconditions and processAdds/processDeletes
    for effects, grounding ?unit/?tile by unification.  A process with no
    canApply rule yields empty preconditions; one with no processAdds yields
    an empty add list — both are valid (e.g. a pure-movement or effect-free
    operator).
    """
    preconditions: tuple[Term, ...] = ()
    target = ("canApply", process, unit_id, tile)
    for clause in db.clauses_for("canApply"):
        head = clause.head
        if len(head) != 4 or head[1] != process:
            continue
        subst = unify(head, target, {})
        if subst is None:
            continue
        preconditions = tuple(reify(lit, subst) for lit in clause.body)
        break

    return Operator(
        process=process,
        preconditions=preconditions,
        adds=_effect_literals(db, "processAdds", process, unit_id, tile),
        deletes=_effect_literals(db, "processDeletes", process, unit_id, tile),
    )
