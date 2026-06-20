"""
Backward-chaining resolver.

Implements SLD resolution — the inference engine behind Prolog and
Datalog — over a two-layer database of Horn clauses.  The design is
intentionally transparent so the mechanics of unification and backward
chaining are easy to follow.

Concepts
--------
Term
    An atom (str, int, or any hashable scalar), a Var, or a compound
    tuple (functor, arg, arg, ...).

Var
    A named logical variable.  Two Var("x") within the *same clause*
    are the same variable.  Clause.freshen() renames all variables to
    globally unique names before a clause is used in a resolution step,
    ensuring different uses of the same clause never share variables.

Substitution  (Subst)
    A dict mapping Var → Term.  Represents the bindings accumulated
    during resolution.  Substitutions are never mutated; each extension
    creates a new dict.

walk(x, subst)
    Chase the substitution chain for x until reaching a non-Var or an
    unbound Var.

unify(x, y, subst)
    Standard Robinson unification.  Returns an extended substitution if
    x and y can be made equal, or None on failure.

reify(x, subst)
    Fully walk every Var in x, returning the most-substituted term.
    Unbound variables are left as Var objects.

Clause
    A Horn clause: head (a compound term) and body (a list of goals).
    A fact has an empty body.

    Example — fact:   human(socrates)
        Clause(("human", "socrates"))

    Example — rule:   mortal(X) :- human(X)
        Clause(("mortal", Var("x")), [("human", Var("x"))])

Database
    Two-layer indexed clause store.
      static  — loaded once from KIF files; never cleared.
      dynamic — asserted from the current observation; cleared each turn.

Resolver.solve(goals)
    Backward-chaining generator.  Yields each Subst that simultaneously
    proves all goals.

Special goal functors (handled before general SLD step)
    ("not", goal)      negation as failure: succeeds iff goal is unprovable.
                       Variables inside should be bound before this goal is
                       reached; goal order matters, exactly as in Prolog.
    ("and", g, ...)    explicit conjunction (a goal list is also a conjunction)
    ("or",  g, ...)    disjunction: each branch tried independently
    ("eq",  t1, t2)    unification as a goal  (Prolog's  =)

External (outsourced) predicates
    A functor can be backed by a Python handler instead of stored clauses
    (procedural attachment — what Cyc calls a removal module).  Register
    with Resolver.register_external(); see _solve() for the contract.
    Used for predicates whose extension is too large or too volatile to
    assert eagerly — e.g. (valueOf Quantity Entity ?v) answered from the
    latest game observation rather than from facts.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator


# ---------------------------------------------------------------------------
# Terms and variables
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    """A logical variable."""

    name: str

    def __repr__(self) -> str:
        return f"?{self.name}"


# Term is intentionally broad; the resolver handles atoms, Vars, and tuples.
Term = Any

# Handler for an external predicate: takes the goal's reified argument
# tuple, yields ground argument tuples of the same arity.
ExternalHandler = Callable[[tuple], Iterable[tuple]]


# ---------------------------------------------------------------------------
# Substitutions
# ---------------------------------------------------------------------------

Subst = dict[Var, Term]   # treat as immutable; extend with {**subst, var: val}


def walk(x: Term, subst: Subst) -> Term:
    """Chase variable bindings until reaching an atom or an unbound Var."""
    while isinstance(x, Var) and x in subst:
        x = subst[x]
    return x


def unify(x: Term, y: Term, subst: Subst) -> Subst | None:
    """Robinson unification.

    Returns an extended substitution making x and y equal, or None if
    they cannot be unified.  Does not mutate subst.

    Cases:
      - After walking, x == y            → no new binding needed
      - One side is an unbound Var       → bind it to the other side
      - Both are tuples of the same arity → unify element-wise
      - Otherwise                        → failure
    """
    x = walk(x, subst)
    y = walk(y, subst)

    if x == y:
        return subst
    if isinstance(x, Var):
        return {**subst, x: y}
    if isinstance(y, Var):
        return {**subst, y: x}
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for xi, yi in zip(x, y):
            subst = unify(xi, yi, subst)
            if subst is None:
                return None
        return subst
    return None


def reify(x: Term, subst: Subst) -> Term:
    """Fully substitute all variables in x using subst.

    Unbound variables remain as Var objects in the result.
    """
    x = walk(x, subst)
    if isinstance(x, tuple):
        return tuple(reify(xi, subst) for xi in x)
    return x


# ---------------------------------------------------------------------------
# Clauses and variable freshening
# ---------------------------------------------------------------------------

_clause_counter = itertools.count()


@dataclass
class Clause:
    """A Horn clause: head :- body.

    A fact is a clause with an empty body.
    """

    head: Term
    body: list[Term] = field(default_factory=list)

    def freshen(self) -> Clause:
        """Return a copy with every Var renamed to a globally unique name.

        Must be called each time a clause enters a resolution step so
        that variables from different uses of the same rule never
        accidentally unify with each other.

        Example: Var("x") in the original becomes Var("x$42") in the
        copy, where 42 is a globally incrementing counter.
        """
        tag = next(_clause_counter)
        seen: dict[str, Var] = {}

        def _rename(t: Term) -> Term:
            if isinstance(t, Var):
                if t.name not in seen:
                    seen[t.name] = Var(f"{t.name}${tag}")
                return seen[t.name]
            if isinstance(t, tuple):
                return tuple(_rename(ti) for ti in t)
            return t

        return Clause(
            head=_rename(self.head),
            body=[_rename(g) for g in self.body],
        )

    def __repr__(self) -> str:
        if not self.body:
            return f"fact({self.head!r})"
        body_str = ", ".join(repr(g) for g in self.body)
        return f"rule({self.head!r} :- {body_str})"


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

class Database:
    """Two-layer indexed store of Horn clauses.

    static  — loaded from KIF files or domain rules; persists for the
              full game lifetime.
    dynamic — asserted from the current observation; cleared at the
              start of each turn before repopulation.

    Primary index: by head functor.  Secondary (arg1) index: for
    dynamic ground facts (no body) whose first argument is hashable,
    clauses_for_arg1() returns only the clauses whose head[1] matches a
    specific value.  This eliminates the O(n) linear scan over predicates
    like adjacentTile / terrainOf (n ≈ 50K facts for an 80×80 map), which
    was causing the waterAccessible resolver query to take several seconds
    per tile.

    The arg1 index is maintained only for dynamic facts, which are the
    high-cardinality per-tile predicates (terrainOf, adjacentTile, etc.).
    Static facts are small (< 1K) and never need the optimisation.
    """

    def __init__(self) -> None:
        self._static:  dict[str, list[Clause]] = defaultdict(list)
        self._dynamic: dict[str, list[Clause]] = defaultdict(list)
        # Secondary index: functor -> arg1 -> list[Clause] (dynamic facts only)
        self._dyn_idx: dict[str, dict[Any, list[Clause]]] = defaultdict(lambda: defaultdict(list))

    # ---- Population -------------------------------------------------------

    def add_fact(self, fact: tuple, *, dynamic: bool = False) -> None:
        """Assert a fact (clause with no body)."""
        clause = Clause(head=fact)
        if dynamic:
            self._dynamic[fact[0]].append(clause)
            # Build arg1 index for hashable first argument
            if len(fact) >= 2:
                try:
                    self._dyn_idx[fact[0]][fact[1]].append(clause)
                except TypeError:
                    pass   # unhashable arg1 — skip the secondary index
        else:
            self._static[fact[0]].append(clause)

    def add_rule(
        self,
        head: tuple,
        body: list[Term],
        *,
        dynamic: bool = False,
    ) -> None:
        """Assert a rule (clause with a non-empty body)."""
        clause = Clause(head=head, body=list(body))
        (self._dynamic if dynamic else self._static)[head[0]].append(clause)

    # ---- Dynamic layer management ----------------------------------------

    def retract_dynamic(self, functor: str | None = None) -> None:
        """Clear dynamic clauses.  Pass functor to clear only that predicate."""
        if functor is None:
            self._dynamic.clear()
            self._dyn_idx.clear()
        else:
            self._dynamic.pop(functor, None)
            self._dyn_idx.pop(functor, None)

    # ---- Lookup -----------------------------------------------------------

    def clauses_for(self, functor: str) -> list[Clause]:
        """All clauses (static first, then dynamic) with the given head functor."""
        return self._static.get(functor, []) + self._dynamic.get(functor, [])

    def clauses_for_arg1(self, functor: str, arg1: Any) -> list[Clause]:
        """Static clauses for functor + dynamic clauses whose head[1] == arg1.

        Used by the resolver when the first argument of a dynamic predicate
        (e.g. adjacentTile, terrainOf) is already ground, avoiding the
        O(n) scan over all n dynamic facts for that functor.

        Falls back to clauses_for() when arg1 is a Var (not yet bound).
        """
        static  = self._static.get(functor, [])
        try:
            dynamic = self._dyn_idx.get(functor, {}).get(arg1, [])
        except TypeError:
            dynamic = self._dynamic.get(functor, [])
        return static + dynamic

    def __repr__(self) -> str:
        ns = sum(len(v) for v in self._static.values())
        nd = sum(len(v) for v in self._dynamic.values())
        return f"Database({ns} static, {nd} dynamic clauses)"


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

class Resolver:
    """Backward-chaining SLD resolver.

    Calling solve() yields every substitution that makes the given goals
    simultaneously provable.  The database can be updated between calls
    (add new dynamic facts, clear and repopulate for a new turn, etc.).

    Quick example::

        db = Database()
        db.add_fact(("human", "socrates"))
        db.add_rule(
            ("mortal", Var("x")),
            [("human", Var("x"))],
        )

        r = Resolver(db)
        for subst in r.solve([("mortal", Var("who"))]):
            print(reify(Var("who"), subst))
        # → socrates
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        # functor -> handler for external (outsourced) predicates.
        self._external: dict[str, ExternalHandler] = {}

    def register_external(self, functor: str, handler: ExternalHandler) -> None:
        """Back *functor* with a Python handler instead of stored clauses.

        The handler receives the goal's argument tuple, already reified
        against the current substitution — so each element is either a
        ground term or an unbound Var, and the handler can choose its
        access path accordingly (point lookup vs. enumeration).  It must
        yield ground argument tuples of the same arity; each is unified
        against the goal's arguments, and every successful unification
        continues the proof.

        A registered functor shadows any stored clauses with that head.
        """
        self._external[functor] = handler

    def solve(self, goals: list[Term]) -> Iterator[Subst]:
        """Yield each substitution that proves all goals simultaneously."""
        yield from self._solve(list(goals), {})

    # ------------------------------------------------------------------

    def _solve(self, goals: list[Term], subst: Subst) -> Iterator[Subst]:
        # ---- Base case: all goals proved ---------------------------------
        if not goals:
            yield subst
            return

        # Substitute already-known bindings into the current goal before
        # dispatching.  This ensures that e.g. a Var that was bound by an
        # earlier goal appears as its ground value in the current goal.
        goal = reify(goals[0], subst)
        rest = goals[1:]

        # ---- not: negation as failure ------------------------------------
        # Succeeds iff the inner goal cannot be proved under subst.
        # IMPORTANT: any Var referenced inside the inner goal should
        # already be bound by the time this goal is reached.  Unbound
        # variables will cause the inner proof to enumerate all possible
        # bindings, which is usually not what is intended.
        if isinstance(goal, tuple) and goal[0] == "not":
            inner = goal[1]
            if not any(True for _ in self._solve([inner], subst)):
                yield from self._solve(rest, subst)
            return

        # ---- and: explicit conjunction -----------------------------------
        # Prepend all sub-goals onto the remaining goal list.
        if isinstance(goal, tuple) and goal[0] == "and":
            yield from self._solve(list(goal[1:]) + list(rest), subst)
            return

        # ---- or: disjunction ---------------------------------------------
        # Try each branch independently; yield results from all that succeed.
        if isinstance(goal, tuple) and goal[0] == "or":
            for branch in goal[1:]:
                yield from self._solve([branch] + list(rest), subst)
            return

        # ---- eq: unification as a goal -----------------------------------
        if isinstance(goal, tuple) and goal[0] == "eq":
            new_subst = unify(goal[1], goal[2], subst)
            if new_subst is not None:
                yield from self._solve(rest, new_subst)
            return

        # ---- External (outsourced) predicate -----------------------------
        # The functor's extension is computed by a registered handler
        # rather than enumerated from stored clauses.  See
        # register_external() for the handler contract.
        if isinstance(goal, tuple) and goal and goal[0] in self._external:
            args = tuple(goal[1:])
            for binding in self._external[goal[0]](args):
                new_subst = unify(args, tuple(binding), subst)
                if new_subst is not None:
                    yield from self._solve(rest, new_subst)
            return

        # ---- Regular predicate: SLD resolution step ----------------------
        # For each clause whose head unifies with the current goal:
        #   1. Freshen the clause (rename its variables to unique names).
        #   2. Unify the goal with the fresh head.
        #   3. Prepend the fresh body onto the remaining goals.
        #   4. Recurse.
        if not isinstance(goal, tuple) or not goal:
            return  # malformed goal — silently fail

        functor = goal[0]

        # Use the arg1 secondary index when the goal's first argument is
        # already ground (not a Var after reification).  This turns the
        # O(n) linear scan over dynamic facts (e.g. 50K adjacentTile
        # entries on an 80×80 map) into an O(1) dict lookup — critical
        # for the waterAccessible resolver chain.
        if len(goal) >= 2 and not isinstance(goal[1], Var):
            clauses = self.db.clauses_for_arg1(functor, goal[1])
        else:
            clauses = self.db.clauses_for(functor)

        for clause in clauses:
            fresh = clause.freshen()
            new_subst = unify(goal, fresh.head, subst)
            if new_subst is not None:
                new_goals = list(fresh.body) + list(rest)
                yield from self._solve(new_goals, new_subst)
