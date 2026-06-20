"""
Planner.

Queries the shared GameState (Database + Resolver + Oracle) for applicable
processes, scores the candidates, and returns a Plan for the best one.

Architecture
------------

  GameState (shared blackboard, updated once per observation)
   ├─ Database (static KB + dynamic facts)
   ├─ Resolver (backward-chaining, externals registered)
   └─ ObservationOracle (numeric/identity lookups)
             │
             ▼
         Planner  (pure reader — no DB ownership, no refresh)
             │
     tiles_for(?process)   ← tile-selection (map-wide): canApply body
                              minus positive-fluent preconditions
     query: canApply(?process, ?unit, ?tile) ← in-place confirmation
             │
             ▼
      candidates  ──► score_candidates()  ──► best tile
                                                   │
                                                   ▼
                                                Plan

This module contains no civrealm observation encoding: all obs field
names, index tables, and sentinels live in agent.oracle.

Domain rules (Horn clauses)
----------------------------
Rules live in knowledge/rules.kif using the backward-chaining form::

    (<= consequent body1 body2 ...)

build_static_db() (in agent.game_state) recognises the '<=' head and
converts each such assertion into a resolver Clause.  Variables are
written ?lowerCamelCase in KIF and converted to Var objects on load.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from agent.causal import LeverPath, levers_for
from agent.game_state import GameState, build_static_db  # re-export for compat
from agent.oracle import PLAYER_ENTITY
from agent.operators import operator_for
from agent.plan import Plan, PlanStep, StepKind
from agent.resolver import Var, reify, unify

log = logging.getLogger(__name__)


# build_static_db and _to_resolver_term now live in agent.game_state;
# build_static_db is re-exported above for backward compatibility.


# ---------------------------------------------------------------------------
# Scoring constants and spatial helpers
# ---------------------------------------------------------------------------

def _chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


# Distance-discount weight: score = quality / (1 + α · dist).  Encodes the
# ceteris paribus principle "nearer is better, all else equal."  A learnable
# parameter (slated for the experience work).  α = 1 for a tile-scoped
# improvement; the region-scoped (founding) case starts lower so a markedly
# better distant city site can still win over a nearby adequate one.
DISTANCE_WEIGHT_TILE:   float = 1.0
DISTANCE_WEIGHT_REGION: float = 0.3


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def score_candidate(
    oracle: ObservationOracle,
    unit_id: Any,
    tile: tuple[int, int],
    quantity: str | None,
    entity: Any = None,
    distance_weight: float = DISTANCE_WEIGHT_TILE,
) -> float:
    """Higher is better — the value of a quantity on a spatial entity, distance-discounted.

    `quantity` names the proximate Tile* quantity the reasoner identified as
    relevant to the active goal (e.g. 'TileFood').  `entity` is the spatial
    thing that quantity is read off — by default the candidate `tile` itself,
    but it may be a region term ``("regionOf", tile)`` so the same scorer
    values a city site by total food over its workable zone.  A tile and a
    region are both spatial entities with properties; only the entity (and
    its distance weight) differ.  When the quantity carries no signal
    (unreadable, or zero), candidates fall back to pure proximity so the
    nearest valid one wins — e.g. a settler founds in place rather than
    wandering to an equally-barren distant tile.
    """
    unit_pos = oracle.unit_position(unit_id) or (0, 0)
    dist = _manhattan(unit_pos, tile)

    value = oracle.value(quantity, entity if entity is not None else tile) if quantity else None
    if value:                       # non-zero quality discriminates
        return value / (1 + distance_weight * dist)

    return 1.0 / (1 + dist)         # no signal → nearest valid candidate


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class Planner:
    """Finds the best applicable process for each worker and returns a Plan.

    Reads from the shared GameState (Database + Resolver + Oracle) — does
    not own or rebuild any of these.  The GameState's ``ingest()`` method
    handles all per-turn state updates before the planner is queried.

    Usage::

        plan = planner.plan_for(unit_id, "unit", goal)
        if plan:
            ...
    """

    def __init__(self, game_state: GameState) -> None:
        # Store direct references to the shared infrastructure so internal
        # code (self._db, self._resolver, self.oracle, self._entity_types)
        # reads identically to before — only the source changes from "I
        # built these" to "I got them from game_state".
        self._gs = game_state
        self._db = game_state.db
        self._resolver = game_state.resolver
        self.oracle = game_state.oracle
        self._entity_types = game_state.entity_types

        # (process_name -> action_name), derived once from the KB's static
        # processInitiator facts — e.g. (processInitiator TileIrrigation irrigation).
        # Computed eagerly since these facts never change after load.
        self._process_action: dict[str, str] = {
            a.head[1]: a.head[2]
            for a in self._db.clauses_for("processInitiator")
            if len(a.head) == 3 and not a.body
        }
        # (process_name -> ctrl_type), used to detect when a planned step must
        # be delegated to another subsystem (e.g. a worker delegating to the tech controller).
        self._process_controller: dict[str, str] = {
            a.head[1]: a.head[2]
            for a in self._db.clauses_for("processController")
            if len(a.head) == 3 and not a.body
        }
        # Inherit controllers down the subProcess hierarchy: a child with no
        # explicit controller takes its parent's (e.g. TileIrrigation → unit
        # from TileImprovement).  Run to a fixpoint so multi-level chains
        # resolve too — TerritoryDefense → CityDefense → Fortification → unit —
        # rather than relying on the .get(proc, ctrl_type) fallback coinciding
        # with the planning actor.  Mirrors _min_site_distance inheritance.
        _sub_edges = [
            (c.head[1], c.head[2])
            for c in self._db.clauses_for("subProcess")
            if not c.body and len(c.head) == 3
        ]
        _changed = True
        while _changed:
            _changed = False
            for _child, _parent in _sub_edges:
                if _parent in self._process_controller and _child not in self._process_controller:
                    self._process_controller[_child] = self._process_controller[_parent]
                    _changed = True
        # Civrealm action strings for processes that are tile improvements,
        # derived by joining processInitiator(process, action) with
        # subProcess(process, TileImprovement) — mirrors the KB instead of
        # duplicating its contents as a hardcoded list.
        improvement_processes = {
            a.head[1]
            for a in self._db.clauses_for("subProcess")
            if len(a.head) == 3 and not a.body and a.head[2] == "TileImprovement"
        }
        self.worker_actions: frozenset[str] = frozenset(
            action for process, action in self._process_action.items()
            if process in improvement_processes
        )
        # Role goals — declarative (direction, quantity) pairs naming the
        # default objective for each actor role, read from KB roleGoal
        # facts (knowledge/policy.kif) rather than hardcoded in the
        # decision layer.
        self.role_goals: dict[str, tuple[str, str]] = {
            a.head[1]: (a.head[2], a.head[3])
            for a in self._db.clauses_for("roleGoal")
            if not a.body and len(a.head) == 4
        }

        # Action(s) that found a city — derived by walking the causal model
        # backward from the Settler role-goal quantity (CityCount) to find
        # which processes produce a useful lever for it.  Settlers are
        # detected when any of these appear in their available_actions
        # choices.
        self._settler_goal: tuple[str, str] | None = self.role_goals.get("Settler")
        founding_lever_paths: list[LeverPath] = (
            levers_for(self._db, self._settler_goal[1]) if self._settler_goal else []
        )
        founding_processes = {lp.process for lp in founding_lever_paths}
        self.settler_actions: frozenset[str] = frozenset(
            action for process, action in self._process_action.items()
            if process in founding_processes
        )
        # Unit type names (KB vocabulary, normalised to lowercase-singular)
        # that are bound to founding processes.  Used for settler detection
        # before build_city has ever appeared in their available_actions —
        # i.e. on the very first turn, when the unit may be adjacent to the
        # starting city and can't found yet.
        #
        # KB: (processBoundTo CityFounding Settler Tile)  →  "settler"
        # civrealm obs: type_rule_name = "Settlers"       →  normalised "settler"
        # Match by normalising both: .lower().rstrip("s")
        self._settler_unit_types: frozenset[str] = frozenset(
            a.head[2].lower().rstrip("s")
            for a in self._db.clauses_for("processBoundTo")
            if not a.body and len(a.head) >= 3 and a.head[1] in founding_processes
        )
        # City-production process set — processes that subProcess CityProduction.
        # Derived once from the static KB.  Used by production_for_goal() to
        # filter causal paths to the things a city can actually build.
        self.city_production_processes: frozenset[str] = frozenset(
            a.head[1]
            for a in self._db.clauses_for("subProcess")
            if not a.body and len(a.head) == 3 and a.head[2] == "CityProduction"
        )

        # Minimum Chebyshev distance from any existing city required before a
        # process may be applied to a tile.  Read from KB facts:
        #   (processMinSiteDistance ProcessName N)
        # then propagated downward through subProcess inheritance so that e.g.
        # TileIrrigation automatically inherits TileImprovement's constraint.
        self._min_site_distance: dict[str, int] = {}
        for clause in self._db.clauses_for("processMinSiteDistance"):
            if not clause.body and len(clause.head) == 3:
                try:
                    self._min_site_distance[clause.head[1]] = int(clause.head[2])
                except (TypeError, ValueError):
                    pass
        # One-pass propagation: child inherits parent's minimum distance if the
        # child has no explicit constraint.  One pass suffices because our
        # subProcess hierarchy is currently single-level; extend to a fixpoint
        # loop if deeper hierarchies are added.
        for clause in self._db.clauses_for("subProcess"):
            if not clause.body and len(clause.head) == 3:
                child, parent = clause.head[1], clause.head[2]
                if parent in self._min_site_distance and child not in self._min_site_distance:
                    self._min_site_distance[child] = self._min_site_distance[parent]

        # Lever-quantity → Extra symbol.  A tile-improvement process names its
        # causal-graph node in processResult (e.g. IrrigationLevel) but the
        # world it changes in processAdds as a (hasExtra ?tile Extra) literal
        # (e.g. Irrigation).  Those two symbols are deliberately distinct (see
        # processes.kif).  This map joins them through the process so code that
        # has a chain *quantity* in hand (snapshot_chain) can find the Extra
        # whose presence realises it — without assuming the names coincide.
        _result_of: dict[str, str] = {
            c.head[1]: c.head[2]
            for c in self._db.clauses_for("processResult")
            if not c.body and len(c.head) == 3
        }
        self._extra_of_quantity: dict[str, str] = {}
        for clause in self._db.clauses_for("processAdds"):
            head = clause.head
            if len(head) == 5 and isinstance(head[4], tuple) and head[4][0] == "hasExtra":
                quantity = _result_of.get(head[1])
                if quantity is not None:
                    self._extra_of_quantity[quantity] = head[4][2]

        # Fluent predicates: those that appear as an operator add-effect
        # (the predicate of some processAdds literal).  A precondition whose
        # predicate is a fluent can be *brought about* by an operator, so the
        # regression planner subgoals on it; every other precondition predicate
        # is static background it can only test, never achieve.
        self._fluents: frozenset[str] = frozenset(
            clause.head[4][0]
            for clause in self._db.clauses_for("processAdds")
            if len(clause.head) == 5 and isinstance(clause.head[4], tuple) and clause.head[4]
        )
        # Processes that decompose into unit movement — their plan step is a
        # NAVIGATE (concrete path resolved at execution time) rather than an
        # EXECUTE of a single initiator action.  Derived from
        # (processDecomposesInto P UnitMovement) so the NAVIGATE/EXECUTE split
        # is read from the KB, not hardcoded.
        self._movement_processes: frozenset[str] = frozenset(
            clause.head[1]
            for clause in self._db.clauses_for("processDecomposesInto")
            if len(clause.head) == 3 and clause.head[2] == "UnitMovement"
        )

        # Region-scoped value target, per process that *creates* an entity.
        # A founding site is worth what the city it creates will do, so its
        # value is an aggregate (over a region) rather than a single tile.
        # Derived by the create→host walk, fully from the KB:
        #   (processCreates P E)                         — what it brings into being
        #   (processBoundTo G E) + G a BackgroundProcess — the growth cycle E hosts
        #   (processSpatialRegion G R)                   — where that cycle plays out
        #   tile-proximate of levers_for(G's driving qty) — the tile quantity to sum
        # For CityFounding this yields (TileFood, CityWorkableZone): "value a
        # site by total food over the new city's workable zone."  Scoring then
        # reads it as oracle.value(TileFood, ("regionOf", center)).
        background = {
            c.head[1] for c in self._db.clauses_for("isa")
            if not c.body and len(c.head) == 3 and c.head[2] == "BackgroundProcess"
        }
        driving_of = {
            c.head[1]: c.head[2] for c in self._db.clauses_for("processDrivingQuantity")
            if not c.body and len(c.head) == 3
        }
        region_of = {
            c.head[1]: c.head[2] for c in self._db.clauses_for("processSpatialRegion")
            if not c.body and len(c.head) == 3
        }
        self._value_target: dict[str, tuple[str, str]] = {}
        for clause in self._db.clauses_for("processCreates"):
            if clause.body or len(clause.head) != 3:
                continue
            process, entity = clause.head[1], clause.head[2]
            target = self._growth_value_target(
                entity, background, driving_of, region_of
            )
            if target is not None:
                self._value_target[process] = target

    def _growth_value_target(
        self,
        entity:     str,
        background: set[str],
        driving_of: dict[str, str],
        region_of:  dict[str, str],
    ) -> tuple[str, str] | None:
        """(value_quantity, region) for the growth cycle a created *entity* hosts.

        Picks the first BackgroundProcess bound to *entity* that has both a
        spatial region and a driving quantity reaching a TileQuantity proximate
        (for City that is CityGrowth → FoodSurplus → TileFood / CityWorkableZone).
        Returns None if the entity hosts no such cycle.
        """
        for clause in self._db.clauses_for("processBoundTo"):
            if clause.body or len(clause.head) < 3:
                continue
            g = clause.head[1]
            if g not in background or entity not in clause.head[2:]:
                continue
            region  = region_of.get(g)
            driving = driving_of.get(g)
            if region is None or driving is None:
                continue
            tile_qty = next(
                (lp.proximate_quantity for lp in levers_for(self._db, driving)
                 if self._entity_types.get(lp.proximate_quantity) == "TileQuantity"),
                None,
            )
            if tile_qty is not None:
                return (tile_qty, region)
        return None

    def is_settler(self, unit_id: Any) -> bool:
        """Return True if unit_id is a settler-class unit (can found cities).

        Two signals are combined:
          1. ``type_rule_name`` in the unit observation — checked against
             founding-process bound types derived from the KB.  Works on the
             very first turn, before build_city has appeared in choices.
          2. Fallback: ``build_city`` (or any settler_action) is in the unit's
             available actions in the current observation.  This is the signal
             we had before; kept as a belt-and-suspenders check.

        Parameters
        ----------
        unit_id:
            The unit's integer ID.
        """
        type_name = self.oracle.unit_type_name(unit_id).lower().rstrip("s")
        return type_name in self._settler_unit_types

    def actions_for_goal(self, action_names: list[str], goal: tuple[str, str]) -> list[str]:
        """Return the subset of action_names that are useful levers for `goal`.

        Generalises the old KB.actions_for_system two-hop lookup
        (processInitiator -> processBenefits): rather than consulting a
        hand-asserted "this process benefits this system" fact, derive
        relevance the same way plan_for does — walk the causal model
        backward from the goal quantity (agent.causal.levers_for), find
        which processes produce a useful lever, and keep the actions that
        initiate them.  No "system" vocabulary anywhere in the chain.

        Parameters
        ----------
        action_names:
            Candidate action strings from ``available_actions``.
        goal:
            (direction, quantity) pair, e.g. ("maximize", "CitySize").

        Returns
        -------
        list[str]
            Filtered subset preserving input order.  Empty when no action
            initiates a process that's a useful lever for `goal`.
        """
        direction, quantity = goal
        desired_sign = +1 if direction == "maximize" else -1
        useful_processes = {
            lp.process for lp in levers_for(self._db, quantity) if lp.net_sign == desired_sign
        }
        if not useful_processes:
            return []

        initiators = self._db.clauses_for("processInitiator")
        result = []
        for action in action_names:
            for clause in initiators:
                if len(clause.head) == 3 and not clause.body and clause.head[2] == action:
                    if clause.head[1] in useful_processes:
                        result.append(action)
                        break
        return result

    def production_for_goal(
        self,
        goal: tuple[str, str],
    ) -> list[tuple[str, str]]:
        """Return (process_name, action_name) pairs for city production that serves goal.

        City production sits one level of indirection away from the causal
        graph: building Settlers does not *cause* CityCount to increase (the
        agent still has to decide to found a city), so there is no
        positiveInfluence edge from SettlerProduced to CityCount.  Instead
        the KB already records that CityFounding is *bound to* a Settler:

            (processBoundTo CityFounding Settler Tile)

        This method reasons backwards in three hops:

          1. Causal walk: levers_for(goal_quantity) → processes that directly
             serve the goal through the influence graph
             (e.g. CityFounding → CityCreated → CityCount).

          2. Binding walk: for each such process, read processBoundTo to find
             what entity types it needs (e.g. Settler and Tile for CityFounding).

          3. Supply match: find city-production processes whose processResult
             matches a bound entity (e.g. BuildSettlers produces Settler).

        Spatial entity types like Tile appear in processBoundTo but no
        city-production process results in "Tile", so the intersection in
        step 3 naturally discards them.

        Returns an empty list when no city-production process can supply an
        entity type required by any goal-serving process.
        """
        direction, quantity = goal
        desired_sign = +1 if direction == "maximize" else -1

        # Step 1 — which processes directly serve the goal via causal influence?
        goal_serving: set[str] = {
            lp.process
            for lp in levers_for(self._db, quantity)
            if lp.net_sign == desired_sign
        }
        if not goal_serving:
            return []

        # Step 2 — what entity types are goal-serving processes bound to?
        # processBoundTo already encodes this: (processBoundTo P E1 E2 ...)
        # means P requires entity types E1, E2, … to run.
        # E.g. (processBoundTo CityFounding Settler Tile) → needs a Settler.
        # Tile is a location constraint, not a producible resource, but that
        # is harmless: no city-production process results in "Tile", so the
        # intersection in step 3 simply discards it.
        bound_entities: set[str] = set()
        for clause in self._db.clauses_for("processBoundTo"):
            if clause.body or len(clause.head) < 3:
                continue
            if clause.head[1] in goal_serving:
                for entity in clause.head[2:]:
                    bound_entities.add(entity)
        if not bound_entities:
            return []

        # Step 3 — which city-production processes supply one of those entities?
        result: list[tuple[str, str]] = []
        for clause in self._db.clauses_for("processResult"):
            if clause.body or len(clause.head) != 3:
                continue
            proc, produced = clause.head[1], clause.head[2]
            if proc not in self.city_production_processes:
                continue
            if produced not in bound_entities:
                continue
            action = self._process_action.get(proc)
            if action:
                result.append((proc, action))
                log.debug(
                    "production_for_goal %s: %s produces %s"
                    " (bound to goal-serving process) → action %s",
                    goal, proc, produced, action,
                )
        return result

    def candidates_for(self, process_name: str) -> list[tuple[Any, tuple[int, int]]]:
        """Return all (unit_id, tile) pairs where process_name can be applied right now.

        Queries canApply, which requires unitAt — so this only returns tiles
        the unit is already standing on.  Used for in-place confirmation;
        for map-wide tile search use tiles_for() instead.
        """
        results = []
        query = [("canApply", process_name, Var("unit"), Var("tile"))]
        for subst in self._resolver.solve(query):
            unit = reify(Var("unit"), subst)
            tile = reify(Var("tile"), subst)
            if not isinstance(unit, Var) and not isinstance(tile, Var):
                results.append((unit, tile))
        return results

    def tiles_for(self, process_name: str) -> list[tuple[int, int]]:
        """Return all tiles where process_name is *reachable*, ignoring unit position.

        Derived from the canApply rule body with the positive-fluent
        preconditions dropped: static terrain feasibility (terrainOf, isa,
        waterAccessible, techSatisfied) and the negated "not-already-done"
        guards are kept, but achievable fluents — the spatial unitAt, and
        positive extra prerequisites such as (hasExtra ?tile Irrigation) for
        Farmland — are removed.  Those are things the regression planner can
        bring about, not feasibility filters, so a downstream improvement now
        surfaces as a candidate on a tile that does not yet satisfy its
        prerequisite (e.g. Farmland on an un-irrigated but irrigatable tile).
        The cost of the prerequisite chain is left to scoring rather than
        hidden by candidate generation.

        Replaces the former hand-authored ``terraformable`` rules: candidate
        feasibility is now derived from the single source of truth (the
        canApply body) via the same fluent partition the regression planner
        and execution monitor use.
        """
        results: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for clause in self._db.clauses_for("canApply"):
            head = clause.head
            if len(head) != 4 or head[1] != process_name:
                continue
            tile_var = head[3]
            # Drop positive-fluent preconditions (achievable subgoals); keep
            # static positives and ('not', ...) guards.  Negated literals have
            # functor "not" (not in _fluents) so they survive.
            goals = [
                lit for lit in clause.body
                if not (isinstance(lit, tuple) and lit and lit[0] in self._fluents)
            ]
            for subst in self._resolver.solve(goals):
                tile = reify(tile_var, subst)
                # waterAccessible can be proved via several adjacent sources,
                # yielding duplicate solutions for one tile — dedup.
                if not isinstance(tile, Var) and tile not in seen:
                    seen.add(tile)
                    results.append(tile)
            break   # exactly one canApply clause per process
        return results

    def plan_for(
        self,
        unit_id:   Any,
        ctrl_type: str,
        goal:      tuple[str, str],
    ) -> Plan | None:
        """Find the best plan for unit_id given the active goal.

        `goal` is a (direction, quantity) pair, e.g. ("maximize", "CitySize").
        Note what's absent: no "system" name anywhere.  Relevance is
        *derived* — by walking the causal model (agent.causal.levers_for)
        backward from the goal quantity to controllable levers (quantities
        some process can bring about) — rather than looked up in a
        hand-asserted classification fact like processBenefits.  This is
        what lets a worker reason its way from "maximize CitySize" to
        "irrigate that tile" on its own.

        Pipeline:
          1. Walk the influence graph backward from the goal quantity;
             keep levers whose net causal sign matches the goal direction
             (e.g. "increasing Irrigation increases CitySize" for maximize).
          2. For each lever's producing process, find candidate tiles via
             tiles_for (map-wide; canApply body minus positive fluents).
          3. Score tiles by the lever's proximate Tile* quantity — e.g. a
             chain that runs Irrigation -> TileFood -> ... -> CitySize
             scores candidates by tile food output, discovered rather than
             special-cased (see LeverPath.proximate_quantity).
          4. Return a Plan: execute_in_place if already there, else
             navigate_then_execute.

        Returns None if no applicable tile is found.
        """
        direction, quantity = goal
        desired_sign = +1 if direction == "maximize" else -1

        # Step 1 — which controllable levers move the goal quantity the right way?
        useful = [lp for lp in levers_for(self._db, quantity) if lp.net_sign == desired_sign]
        if not useful:
            log.debug("No causal levers found for goal %s", goal)
            return None

        # Step 2+3 — find and score candidate tiles across the map
        candidates: list[tuple[float, LeverPath, tuple[int, int], str, Any]] = []

        # Pre-compute city positions once; only needed when any process in
        # `useful` has a minimum-site-distance precondition.
        city_positions: list[tuple[int, int]] | None = None

        for lp in useful:
            min_dist = self._min_site_distance.get(lp.process, 0)
            if min_dist > 0 and city_positions is None:
                city_positions = self.oracle.city_positions()

            # Value scope
            region_target = self._value_target.get(lp.process)
            if region_target is not None:
                value_quantity, _region = region_target
                distance_weight = DISTANCE_WEIGHT_REGION
            else:
                value_quantity = lp.proximate_quantity
                distance_weight = DISTANCE_WEIGHT_TILE

            for tile in self.tiles_for(lp.process):
                if min_dist > 0 and city_positions:
                    if any(_chebyshev(tile, cp) < min_dist for cp in city_positions):
                        continue

                entity = ("regionOf", tile) if region_target is not None else tile
                s = score_candidate(
                    self.oracle, unit_id, tile, value_quantity, entity, distance_weight,
                )
                candidates.append((s, lp, tile, value_quantity, entity))

        candidates.sort(key=lambda x: x[0], reverse=True)

        # Step 4 — regress the chosen grounded goal into a step sequence.
        # Try candidates in descending score order until we find a valid plan
        # that the actor can execute without delegating to another controller.
        for score, lever_path, tile, value_quantity, entity in candidates:
            process_name = lever_path.process
            steps = self._plan_steps(process_name, unit_id, tile, ctrl_type)
            
            if not steps:
                continue
                
            if any(step.kind == StepKind.DELEGATE for step in steps):
                log.debug("plan_for %s: discarding %s at %s (requires delegation)", unit_id, process_name, tile)
                continue

            log.debug(
                "plan_for %s: goal %s -> lever %s via %s (proximate=%s, %s)",
                unit_id, goal, lever_path.lever, process_name,
                lever_path.proximate_quantity, lever_path,
            )

            return Plan(
                goal=goal,
                process_name=process_name,
                lever=lever_path.lever,
                location=tile,
                proximate=lever_path.proximate_quantity,
                chain=lever_path.path,
                steps=steps,
            )

        return None

    def _has_extra_at(self, location: tuple[int, int], extra: str) -> bool:
        """Return True if *extra* is present at *location* in the dynamic DB."""
        for clause in self._db.clauses_for("hasExtra"):
            if not clause.body and clause.head[1] == location and clause.head[2] == extra:
                return True
        return False

    def _holds(self, literal: tuple[Any, ...]) -> bool:
        """Return True if the ground *literal* is currently provable."""
        return any(True for _ in self._resolver.solve([literal]))

    def intent_satisfied(self, plan: Plan) -> bool:
        """Return True when the plan's terminal add-effects are observable at its tile.

        The completion signal is derived from the operator's add list
        (processAdds), not from assuming the lever quantity is itself an Extra
        symbol: the lever quantity (e.g. IrrigationLevel) is deliberately
        distinct from the Extra it brings about (Irrigation), and only the
        operator effect literal — (hasExtra ?tile Irrigation), (cityAt ?tile) —
        names the world fact to check.  Navigation's intermediate unitAt effect
        is not the completion signal, so only the plan's own process is read.
        """
        actor = next(
            (s.actor_id for s in plan.steps if s.kind is StepKind.EXECUTE), None
        )
        op = operator_for(self._db, plan.process_name, actor, plan.location)
        return bool(op.adds) and all(self._holds(f) for f in op.adds)

    # ------------------------------------------------------------------
    # Recursive regression planner
    # ------------------------------------------------------------------

    _MAX_REGRESS_DEPTH = 16

    def _provable(self, conjunction: list[tuple[Any, ...]]) -> bool:
        """True if all literals are provable *together* (shared variables co-bind)."""
        return any(True for _ in self._resolver.solve(conjunction))

    def _conditions_hold(
        self, conditions: list[tuple[Any, ...]]
    ) -> tuple[Any, ...] | None:
        """Return a failure marker if the conditions don't all hold, else None.

        Proves the whole conjunction *together* through the resolver, with the
        positive literals ordered ahead of the negated ('not', L) ones.  This
        matters when a negation shares an existential variable with a positive
        — e.g. (terrainOf ?tile ?terrain) … (not (processExcludedTerrain P
        ?terrain)): the positive must bind ?terrain before negation-as-failure
        evaluates, or the `not` runs unbound and matches the wrong fact.  Tests
        on a frozenset of conditions (plan_intact) also rely on this reordering,
        since set iteration order is arbitrary.  Shared by the regression
        planner's precondition check and the execution monitor's
        protected-condition check so the two cannot drift apart.
        """
        positives = [
            c for c in conditions
            if not (isinstance(c, tuple) and c and c[0] == "not")
        ]
        negatives = [
            c for c in conditions
            if isinstance(c, tuple) and c and c[0] == "not"
        ]
        ordered = positives + negatives
        if ordered and not self._provable(ordered):
            return ("unprovable", tuple(ordered))
        return None

    def plan_intact(self, plan: Plan) -> tuple[Any, ...] | None:
        """Return the first violated world assumption of *plan*, or None if intact.

        Walks the remaining steps in order, testing each step's *external*
        preconditions (those not established by an earlier remaining step)
        against the current world.  A non-None result is the reconsideration
        trigger: a fact the committed plan relies on has been contradicted —
        a city founded on the target tile, a removed water source, the tile
        already improved by another worker — so the plan should be abandoned
        and re-derived.  Testing per step (rather than over a flattened set)
        keeps existential variables shared *within* a step bound consistently
        without capturing across steps.  Plans built via the legacy classmethods
        carry no preconditions and are always reported intact.
        """
        established: set = set()
        for step in plan.steps[plan.step_index:]:
            external = [c for c in step.requires if c not in established]
            reason = self._conditions_hold(external)
            if reason is not None:
                return reason
            established |= step.provides
        return None

    def _achiever(
        self,
        fluent: tuple[Any, ...],
        unit:   Any,
        tile:   tuple[int, int],
    ) -> tuple[str, Any, tuple[int, int]] | None:
        """Find an operator whose add-effect produces *fluent*, grounded.

        Unifies *fluent* with each processAdds effect literal; the first match
        gives the achieving process.  Operator parameters the effect literal
        binds (e.g. ?tile in (hasExtra ?tile Irrigation)) are taken from that
        unification; any it leaves free (e.g. the worker ?unit, absent from the
        literal) default to the planning unit/tile.  Returns None if no
        operator adds the fluent.
        """
        for clause in self._db.clauses_for("processAdds"):
            head = clause.head
            if len(head) != 5 or not isinstance(head[4], tuple):
                continue
            subst = unify(head[4], fluent, {})
            if subst is None:
                continue
            u = reify(head[2], subst)
            t = reify(head[3], subst)
            return (
                head[1],
                unit if isinstance(u, Var) else u,
                tile if isinstance(t, Var) else t,
            )
        return None

    def _regress(
        self,
        process:  str,
        unit:     Any,
        tile:     tuple[int, int],
        achieved: set[tuple[Any, ...]],
        out:      list[tuple[str, Any, tuple[int, int]]],
        depth:    int = 0,
    ) -> bool:
        """Append operator instances achieving *process* at (unit, tile) to *out*.

        Goal-regression over :func:`operator_for`.  Each grounded precondition
        is classified and handled:

          * already provable (or already planned) — accepted;
          * static and unmet, or a negated literal that currently holds —
            prunes this grounding (returns False): there are no delete
            operators to repair such conditions;
          * an unmet *fluent* — achieved by recursing on the operator whose
            add-effect produces it (:meth:`_achiever`).

        Preconditions are satisfied before the operator's own step is appended,
        so *out* comes back in execution order.  *achieved* is shared across
        the recursion so a fluent needed by several operators (e.g. unitAt for
        both an irrigation and a downstream farmland step) is planned once.
        """
        if depth > self._MAX_REGRESS_DEPTH:
            return False

        op = operator_for(self._db, process, unit, tile)

        fluent_pos:   list[tuple[Any, ...]] = []
        ground_conds: list[tuple[Any, ...]] = []
        for pre in op.preconditions:
            if isinstance(pre, tuple) and pre and pre[0] in self._fluents:
                fluent_pos.append(pre)
            else:
                # Static positives and ('not', L) negated literals — the part
                # the planner can only test, never achieve.  A negated *fluent*
                # lands here too: we evaluate it, never recurse to delete it.
                ground_conds.append(pre)

        # The non-achievable conditions must hold now (positives proved as one
        # conjunction so shared existentials bind; negated literals must fail).
        # No delete operators exist to repair them, so any failure prunes this
        # grounding.
        if self._conditions_hold(ground_conds) is not None:
            return False
        # Fluent preconditions: accept if already true or already planned this
        # pass, otherwise achieve via the operator that adds them.
        for f in fluent_pos:
            if f in achieved or self._holds(f):
                continue
            ach = self._achiever(f, unit, tile)
            if ach is None:
                return False
            ap, au, at = ach
            if not self._regress(ap, au, at, achieved, out, depth + 1):
                return False
            achieved.add(f)

        out.append((process, unit, tile))
        return True

    def _plan_steps(
        self,
        process:   str,
        unit:      Any,
        tile:      tuple[int, int],
        ctrl_type: str,
    ) -> list[PlanStep] | None:
        """Regress *process* at (unit, tile) into an ordered list of PlanSteps.

        Movement processes (processDecomposesInto UnitMovement) map to NAVIGATE
        steps whose concrete action is resolved at execution time; every other
        process maps to an EXECUTE of its processInitiator action.  Returns None
        when the goal is unreachable from the current state, or when a needed
        process has no initiator action.
        """
        instances: list[tuple[str, Any, tuple[int, int]]] = []
        if not self._regress(process, unit, tile, set(), instances):
            return None

        steps: list[PlanStep] = []
        for proc, u, t in instances:
            # Re-read the grounded operator to capture what this step relies on
            # (preconditions) and guarantees (adds) for execution monitoring.
            op = operator_for(self._db, proc, u, t)
            requires = frozenset(op.preconditions)
            provides = frozenset(op.adds)
            
            req_ctrl = self._process_controller.get(proc, ctrl_type)
            if req_ctrl != ctrl_type:
                # E.g. a worker (unit) needing a technology (tech)
                action = self._process_action.get(proc)
                steps.append(PlanStep(
                    StepKind.DELEGATE, req_ctrl, u, action, t, requires, provides,
                ))
            elif proc in self._movement_processes:
                steps.append(PlanStep(
                    StepKind.NAVIGATE, ctrl_type, u, None, t, requires, provides,
                ))
            else:
                action = self._process_action.get(proc)
                if action is None:
                    return None
                steps.append(PlanStep(
                    StepKind.EXECUTE, ctrl_type, u, action, t, requires, provides,
                ))
        return steps

    def intent_facts_for(self, plan: Plan) -> frozenset[tuple[Any, ...]]:
        """Return the grounded set of world-state facts the plan intends to bring about.

        The intent is the union of the add-effects of every operator in the
        plan, each grounded to the actor and the step's tile and read from
        the KB via :func:`agent.operators.operator_for`.  A NAVIGATE step is
        the Navigation operator (whose add-effect is ``unitAt``); an EXECUTE
        step is the plan's own process (whose add-effect is the ``hasExtra``
        / ``cityAt`` literal).  Both fall out of the processAdds schemas —
        no predicate name (``unitAt``, ``cityAt``, ``hasExtra``) is mentioned
        here, and there is no per-process special case.
        """
        facts: set[tuple[Any, ...]] = set()
        for step in plan.steps:
            process = (
                "Navigation" if step.kind is StepKind.NAVIGATE else plan.process_name
            )
            op = operator_for(self._db, process, step.actor_id, step.target_tile)
            facts.update(op.adds)
        return frozenset(facts)

    def snapshot_chain(
        self,
        chain:    tuple[str, ...],
        location: tuple[int, int],
    ) -> dict[str, Any]:
        """Read current values for every quantity in *chain* from the observation.

        This is the variational point for state representation — swap this
        method to experiment with richer or sparser encodings.

        Dispatch by KB entity type (precomputed in entity_types), routed
        through the ObservationOracle:
          TileQuantity   → oracle.value(qty, location)
          CityQuantity   → oracle.value(qty, city_id) at the BFC-owning city
          PlayerQuantity → oracle.value(qty, PLAYER_ENTITY)
          Extra/lever    → hasExtra presence in the dynamic DB (bool)

        City-level quantities are None when no city's BFC contains the tile.
        The tile-improvement episode is still valid and learnable without a
        city — the tile is the unit of account for tile-improvement credit.

        Always-present metadata keys:
          _location   the tile this snapshot is centred on
          _city_id    the relevant city id, or None
        """
        city_id = self.oracle.city_for_tile(location)

        result: dict[str, Any] = {"_location": location, "_city_id": city_id}

        for qty in chain:
            etype = self._entity_types.get(qty)

            if etype == "TileQuantity":
                result[qty] = self.oracle.value(qty, location)
            elif etype == "CityQuantity":
                result[qty] = (
                    self.oracle.value(qty, city_id) if city_id is not None else None
                )
            elif etype == "PlayerQuantity":
                result[qty] = self.oracle.value(qty, PLAYER_ENTITY)
            else:
                # Not a numeric quantity the observation exposes per-entity.
                # If it is a lever quantity whose process adds an Extra
                # (e.g. IrrigationLevel ← (hasExtra ?t Irrigation)), record
                # presence of that Extra; otherwise treat the symbol itself as
                # an Extra name.  Value is True/False rather than a float.
                extra = self._extra_of_quantity.get(qty, qty)
                result[qty] = self._has_extra_at(location, extra)

        return result

    # Settler / city-founding planning is no longer special-cased: founding is
    # just another lever reached through plan_for (levers_for(CityCount) →
    # CityFounding), scored over its future city's workable region via
    # _value_target, and executed through the regression planner.  The former
    # plan_for_settler / _bfc_food_sum / _WATER_TERRAINS machinery is gone.
