"""
Knowledge Base (KB).

Loads KIF assertions from files and provides basic Python-native lookup.
No inference engine yet — queries are plain Python iteration and filtering.
The interface is intentionally kept minimal so it can be replaced or layered
with a Datalog / unification engine later without changing call sites.

Usage
-----
    from kb import KB

    kb = KB().load_dir("knowledge/")

    # All assertions with a given predicate
    kb.query("positiveInfluence")

    # Assertions matching predicate + specific args (None = wildcard)
    kb.query("positiveInfluence", "FoodProduction", None)

    # Check membership
    kb.holds("isa", "FoodProduction", "CityQuantity")
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

from kb.kif_parser import Expr, load_kif, load_kif_dir


class KB:
    """A flat, indexed store of KIF assertions."""

    def __init__(self) -> None:
        self.assertions: list[Expr] = []
        # Primary index: predicate name -> list of matching assertions.
        # Only indexes top-level compound expressions; bare atoms are stored
        # in assertions but not indexed (they shouldn't appear at top level
        # in well-formed KIF knowledge files).
        self._index: dict[str, list[tuple]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_file(self, path: Union[str, Path]) -> "KB":
        """Load assertions from a single .kif file. Returns self for chaining."""
        for expr in load_kif(path):
            self._add(expr)
        return self

    def load_dir(self, directory: Union[str, Path]) -> "KB":
        """Load all .kif files from *directory*. Returns self for chaining."""
        for expr in load_kif_dir(directory):
            self._add(expr)
        return self

    def _add(self, expr: Expr) -> None:
        self.assertions.append(expr)
        if isinstance(expr, tuple) and expr:
            predicate = expr[0]
            if isinstance(predicate, str):
                self._index[predicate].append(expr)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, predicate: str) -> list[tuple]:
        """Return all assertions whose predicate matches *predicate*."""
        return list(self._index.get(predicate, []))

    def query(  # type: ignore[override]
        self,
        predicate: str,
        *args: Optional[str],
    ) -> list[tuple]:
        """Return assertions matching *predicate* and positional *args*.

        Pass ``None`` for any argument position to act as a wildcard.

        Example::

            kb.query("positiveInfluence", "FoodProduction", None)
            # returns all (positiveInfluence FoodProduction <anything> ...)
        """
        candidates = self._index.get(predicate, [])
        if not args:
            return list(candidates)

        results = []
        for assertion in candidates:
            # assertion[0] is the predicate; args map to assertion[1], [2], ...
            if len(assertion) - 1 < len(args):
                continue
            if all(
                a is None or assertion[i + 1] == a
                for i, a in enumerate(args)
            ):
                results.append(assertion)
        return results

    def holds(self, predicate: str, *args: str) -> bool:
        """Return True if at least one assertion matches predicate + args exactly."""
        for assertion in self._index.get(predicate, []):
            if assertion[1:] == args:
                return True
        return False

    def predicates(self) -> list[str]:
        """Return the sorted list of all predicate names in the KB."""
        return sorted(self._index.keys())

    def subjects(self, predicate: str) -> list[Expr]:
        """Return the first argument of every assertion with *predicate*."""
        return [a[1] for a in self._index.get(predicate, []) if len(a) > 1]

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.assertions)

    def __repr__(self) -> str:
        pred_count = len(self._index)
        return f"KB({len(self.assertions)} assertions, {pred_count} predicates)"
