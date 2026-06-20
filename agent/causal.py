"""
Causal reasoning over the influence graph.

Domain-general utilities for walking the qualitative causal model declared
in influences.kif — (positiveInfluence X Y [Context]) / (negativeInfluence
X Y [Context]) edges between Quantity entities.  These let the agent answer
questions like:

    "Which controllable quantities (ones some process can bring about) have
     a causal chain reaching quantity Q, and does increasing them tend to
     increase or decrease Q?"

...by searching the graph itself, rather than consulting a hand-asserted
classification fact (e.g. processBenefits) that names the answer in advance.
This is what lets a worker reason its way from a goal like "maximize
CitySize" to a concrete lever like "irrigate a tile" without the KB (or the
planner) needing to know that irrigation "belongs to" a GrowthSystem —
indeed, without "systems" being a vocabulary item anywhere in this module.

Nothing here is Freeciv-specific: it operates purely on Quantity names,
signed influence edges, and processResult facts — the same machinery would
walk the causal model of any other domain expressed the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.resolver import Database

__all__ = ["CausalLink", "LeverPath", "levers_for"]


@dataclass(frozen=True)
class CausalLink:
    """One signed edge in the influence graph: source --sign--> target."""

    source:  str
    target:  str
    sign:    int                  # +1 for positiveInfluence, -1 for negativeInfluence
    context: str | None = None    # e.g. 'Tile', 'City' — from the 3-argument form


@dataclass(frozen=True)
class LeverPath:
    """A controllable quantity with a signed causal chain reaching a target.

    `lever` is a quantity that some process can bring about — it appears as
    the result of a (processResult process lever) fact, making it something
    the agent can actually act to produce; `process` names that process.
    `path` runs from the lever to the target (inclusive of both endpoints);
    `net_sign` is the composed sign of the whole chain per the standard
    qualitative composition rules (I+ . I+ = I+,  I+ . I- = I-,
    I- . I- = I+):  +1 means "increasing the lever tends to increase the
    target", -1 the reverse.
    """

    lever:    str
    process:  str
    target:   str
    net_sign: int
    path:     tuple[str, ...]

    @property
    def proximate_quantity(self) -> str:
        """The quantity the lever directly influences (path[1]).

        For tile-improvement levers this reliably names a Tile* quantity
        (TileFood, TileShield, TileTradeOutput, ...) — the observable
        property whose value should drive scoring of candidate locations,
        generalising what score_candidate used to special-case by name.
        """
        return self.path[1]

    def __repr__(self) -> str:
        sign = "+" if self.net_sign > 0 else "-"
        return f"LeverPath({sign} {' -> '.join(self.path)})"


# ---------------------------------------------------------------------------
# Graph primitives
# ---------------------------------------------------------------------------

def _quantities_with_results(db: Database) -> dict[str, str]:
    """Map each quantity some process brings about to the process that does so.

    Reads (processResult ?process ?quantity) facts directly.  These
    quantities are the "controllable levers": the things an agent can
    actually cause to come into being via an action.
    """
    return {
        clause.head[2]: clause.head[1]
        for clause in db.clauses_for("processResult")
        if len(clause.head) == 3 and not clause.body
    }


def _influences_on(db: Database, quantity: str) -> list[CausalLink]:
    """All (positive|negative)Influence edges whose target is `quantity`."""
    links: list[CausalLink] = []
    for predicate, sign in (("positiveInfluence", +1), ("negativeInfluence", -1)):
        for clause in db.clauses_for(predicate):
            if clause.body:
                continue
            head = clause.head
            if len(head) == 3 and head[2] == quantity:
                links.append(CausalLink(head[1], head[2], sign))
            elif len(head) == 4 and head[2] == quantity:
                links.append(CausalLink(head[1], head[2], sign, context=head[3]))
    return links


# ---------------------------------------------------------------------------
# Backward search
# ---------------------------------------------------------------------------

def levers_for(db: Database, target: str, *, max_depth: int = 8) -> list[LeverPath]:
    """Backward-walk the influence graph from `target`.

    Returns every controllable quantity (one some process can bring about)
    with a signed causal chain reaching `target`, together with the
    composed sign and the full chain.  Pure graph search over
    positiveInfluence/negativeInfluence plus processResult — no
    domain-specific "goal system" vocabulary involved, so it generalises
    to any quantity declared in the causal model.

    A simple per-path cycle guard (don't revisit a quantity already on the
    current chain) handles self-reinforcing loops such as
    (positiveInfluence CityPollution CityPollution).
    """
    levers = _quantities_with_results(db)
    found: list[LeverPath] = []

    def _walk(current: str, sign: int, path: list[str], depth: int) -> None:
        if depth >= max_depth:
            return
        for link in _influences_on(db, current):
            if link.source in path:
                continue   # cycle guard
            composed = sign * link.sign
            new_path = [link.source, *path]
            if link.source in levers:
                found.append(LeverPath(
                    lever=link.source,
                    process=levers[link.source],
                    target=target,
                    net_sign=composed,
                    path=tuple(new_path),
                ))
            _walk(link.source, composed, new_path, depth + 1)

    _walk(target, +1, [target], 0)
    return found
