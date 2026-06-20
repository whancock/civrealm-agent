"""
Backward chaining search through the qualitative influence graph.

The influence graph is stored in the KB as:
    (positiveInfluence X Y)   — X positively influences Y  (I+)
    (negativeInfluence X Y)   — X negatively influences Y  (I-)

Both 2-arg forms  (positiveInfluence Irrigation TileFood)
and 3-arg forms   (positiveInfluence Irrigation TileFood Tile)
are handled identically — the context argument is ignored during search.

Sign composition:  I+(X,Y) ∧ I+(Y,Z)  ⟹  I+(X,Z)
                   I+(X,Y) ∧ I-(Y,Z)  ⟹  I-(X,Z)
                   I-(X,Y) ∧ I+(Y,Z)  ⟹  I-(X,Z)
                   I-(X,Y) ∧ I-(Y,Z)  ⟹  I+(X,Z)

Typical use
-----------
Close the loop from a functional subsystem back to primitive quantities:

    from agent.search import backward_chain, sources_for

    # Everything that influences GrowthSystem, with net sign
    sources = sources_for(kb, "GrowthSystem")
    # → {"CitySize": "+", "FoodSurplus": "+", "FoodStock": "+",
    #    "TileFood": "+", "Irrigation": "+", ...}

    # Full paths (for explanation / debugging)
    paths = backward_chain(kb, "GrowthSystem", max_depth=6)
    for p in paths:
        print(p.source, p.sign, "→", " → ".join(n for _, n in p.path))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from kb import KB

Sign = Literal["+", "-"]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class InfluencePath:
    """One path through the influence graph from *source* toward *target*.

    Attributes
    ----------
    source:
        The upstream quantity at the start of this path.
    target:
        The downstream quantity this search started from.
    sign:
        Net qualitative sign of the whole path (composed along edges).
    path:
        Sequence of ``(edge_sign, node)`` pairs *between* source and target.
        ``path[0]`` is the edge leaving *source*; the last element arrives at
        *target*.  Length == number of edges traversed.
    """

    source: str
    target: str
    sign: Sign
    path: list[tuple[Sign, str]] = field(default_factory=list)

    @property
    def depth(self) -> int:
        """Number of edges from source to target."""
        return len(self.path)

    def explain(self) -> str:
        """Human-readable description of the influence chain (source -> target).

        path is built backward during search (target-side first); we reverse
        it here so the display reads left-to-right: source -> ... -> target.
        Each (edge_sign, node) means: edge FROM the previous display node TO node.
        """
        forward = list(reversed(self.path))
        chain = self.source
        for edge_sign, node in forward:
            arrow = " ->(+) " if edge_sign == "+" else " ->(-) "
            chain += arrow + node
        return f"[{self.sign}] {chain}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compose(s1: Sign, s2: Sign) -> Sign:
    """Qualitative sign composition."""
    return "+" if s1 == s2 else "-"


def _direct_predecessors(kb: KB, node: str) -> list[tuple[str, Sign]]:
    """Return all (predecessor, edge_sign) pairs for *node*.

    Matches both 2-arg  (positiveInfluence X node)
    and  3-arg          (positiveInfluence X node Context).
    The KB.query positional match handles both forms correctly since
    arg positions 1 and 2 are checked regardless of arity.
    """
    results: list[tuple[str, Sign]] = []
    for a in kb.query("positiveInfluence", None, node):
        results.append((a[1], "+"))
    for a in kb.query("negativeInfluence", None, node):
        results.append((a[1], "-"))
    return results


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------


def backward_chain(
    kb: KB,
    target: str,
    max_depth: int = 6,
) -> list[InfluencePath]:
    """Backward-chain from *target* through the influence graph.

    Returns every reachable upstream quantity as an :class:`InfluencePath`,
    with the net qualitative sign of the full chain composed along the way.
    Cycles are avoided by tracking the nodes already on the current path.

    Parameters
    ----------
    kb:
        The loaded knowledge base.
    target:
        Quantity to reason backward from (e.g. ``"GrowthSystem"``).
    max_depth:
        Maximum number of edges to follow.  Default 6 covers most
        meaningful chains in the Freeciv domain without blowing up.

    Returns
    -------
    List of :class:`InfluencePath` objects, one per reachable source node.
    Multiple paths to the same source may appear (different routes through
    the graph); use :func:`sources_for` to collapse them.
    """
    results: list[InfluencePath] = []

    def _recurse(
        node: str,
        path: list[tuple[Sign, str]],
        net_sign: Sign,
        depth: int,
        on_path: frozenset[str],
    ) -> None:
        if depth == 0:
            return

        for pred, edge_sign in _direct_predecessors(kb, node):
            if pred in on_path:
                continue  # cycle guard

            composed = _compose(net_sign, edge_sign)
            new_path = path + [(edge_sign, node)]

            results.append(InfluencePath(
                source=pred,
                target=target,
                sign=composed,
                path=new_path,
            ))

            _recurse(
                node=pred,
                path=new_path,
                net_sign=composed,
                depth=depth - 1,
                on_path=on_path | {pred},
            )

    _recurse(target, [], "+", max_depth, frozenset({target}))
    return results


def sources_for(
    kb: KB,
    target: str,
    max_depth: int = 6,
) -> dict[str, Sign]:
    """Collapse backward_chain results to a single sign per source node.

    When the same source is reachable via multiple paths, the sign of the
    *shortest* path (fewest edges) takes precedence — shortest paths
    represent the most direct causal connections.

    Returns
    -------
    ``{quantity: net_sign}`` for every quantity that influences *target*.
    """
    paths = backward_chain(kb, target, max_depth)
    result: dict[str, Sign] = {}
    for p in sorted(paths, key=lambda x: x.depth):
        if p.source not in result:
            result[p.source] = p.sign
    return result


def positive_sources(kb: KB, target: str, max_depth: int = 6) -> list[str]:
    """Return the names of all quantities that net-positively influence *target*."""
    return [q for q, sign in sources_for(kb, target, max_depth).items() if sign == "+"]


def negative_sources(kb: KB, target: str, max_depth: int = 6) -> list[str]:
    """Return the names of all quantities that net-negatively influence *target*."""
    return [q for q, sign in sources_for(kb, target, max_depth).items() if sign == "-"]
