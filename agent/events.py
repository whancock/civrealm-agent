"""
Event detection system.

Compares consecutive Percept objects and produces a list of typed,
instantaneous Event objects representing everything that changed.

Design
------
- Events are frozen dataclasses — immutable, hashable, safe to store.
- All events carry the current turn number.
- EventDetector is stateless; call detect(prev, curr) each step.
- Values extracted from obs may be plain Python scalars OR numpy
  shape-(1,) arrays; _scalar() normalises both to plain Python.

Event taxonomy
--------------
  Event
    GameStarted
    TurnStarted
    MapEvent
      TilesDiscovered
    UnitEvent
      UnitCreated / UnitDestroyed
      UnitMoved
      UnitDamaged / UnitHealed
      UnitPromoted
    CityEvent
      CityCreated / CityDestroyed
      CityOwnerChanged
      CityGrew / CityShrunk
      CityProductionChanged
      CityBuildingAdded / CityBuildingLost
      CityStateChanged
    ResearchEvent
      TechDiscovered
      ResearchChanged
      TechGoalChanged
    PlayerEvent
      GovernmentChanged
      RevolutionStarted / RevolutionEnded
      PlayerEliminated
      TaxRatesChanged
    DiplomacyEvent
      DiplomacyStateChanged
        WarDeclared
        CeasefireAgreed
        ArmisticeSigned
        PeaceSigned
        AllianceFormed

Diplomatic-state constants (DS_*)
----------------------------------
These mirror civrealm.freeciv.players.player_const.DS_* and are
exposed here so consumers don't need to import from civrealm directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agent.perception import Percept

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Diplomatic-state constants (mirrors player_const.DS_*)
# ---------------------------------------------------------------------------

DS_ARMISTICE  = 0
DS_WAR        = 1
DS_CEASEFIRE  = 2
DS_PEACE      = 3
DS_ALLIANCE   = 4
DS_NO_CONTACT = 5
DS_TEAM       = 6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scalar(v: Any) -> Any:
    """Normalise numpy scalars / shape-(1,) arrays to plain Python values."""
    if v is None:
        return None
    if hasattr(v, "item"):          # numpy scalar
        return v.item()
    if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
        if len(v) == 1:
            return _scalar(v[0])   # shape-(1,) array
    return v


def _city_size(city: dict) -> int:
    """Derive city population size from citizen counts (not directly in obs)."""
    return sum(
        _scalar(city.get(k, 0))
        for k in ("ppl_angry", "ppl_unhappy", "ppl_content", "ppl_happy")
    )


def _improvements_set(city: dict) -> frozenset[int]:
    """Return the set of improvement indices currently built in a city."""
    impr = city.get("improvements")
    if impr is None:
        return frozenset()
    # numpy array of 0/1 integers
    try:
        return frozenset(int(i) for i, v in enumerate(impr) if _scalar(v) == 1)
    except TypeError:
        return frozenset()


# ---------------------------------------------------------------------------
# Base event
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """Base class for all game events."""
    turn: int


# ---------------------------------------------------------------------------
# Game lifecycle
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GameStarted(Event):
    """Fired once on the very first observation."""


@dataclass(frozen=True)
class TurnStarted(Event):
    """Fired at the beginning of each new game turn."""


# ---------------------------------------------------------------------------
# Map / exploration events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MapEvent(Event):
    """Base class for map/exploration events."""


@dataclass(frozen=True)
class TilesDiscovered(MapEvent):
    """One or more tiles transitioned from unknown to known (first reveal).

    Fired whenever the agent uncovers map it had never seen — the
    cache-invalidation signal for spatial knowledge (a reveal can extend a
    landmass, expose a coastline, or *merge* two previously-separate
    regions).  Because terrain is monotonic once seen (fogging does not
    lose terrain knowledge), this is a one-way ratchet.

    Attributes
    ----------
    tiles:
        The newly-revealed (x, y) coordinates detected this step.
    total_known:
        Running count of all tiles known so far (after this batch).
    """
    tiles: tuple
    total_known: int


# ---------------------------------------------------------------------------
# Unit events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitEvent(Event):
    unit_id: int


@dataclass(frozen=True)
class UnitCreated(UnitEvent):
    """A unit appeared that was not present in the previous observation."""
    unit_type: str
    owner: int
    x: int
    y: int


@dataclass(frozen=True)
class UnitDestroyed(UnitEvent):
    """A unit present in the previous observation is gone."""
    unit_type: str
    owner: int
    x: int
    y: int


@dataclass(frozen=True)
class UnitMoved(UnitEvent):
    from_x: int
    from_y: int
    to_x: int
    to_y: int


@dataclass(frozen=True)
class UnitDamaged(UnitEvent):
    old_hp: int
    new_hp: int


@dataclass(frozen=True)
class UnitHealed(UnitEvent):
    old_hp: int
    new_hp: int


@dataclass(frozen=True)
class UnitPromoted(UnitEvent):
    """Unit gained one or more veteran levels."""
    old_veteran: int
    new_veteran: int


# ---------------------------------------------------------------------------
# City events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CityEvent(Event):
    city_id: int


@dataclass(frozen=True)
class CityCreated(CityEvent):
    """A new city appeared (settler founded one, or city became visible)."""
    owner: int
    x: int
    y: int
    name: str


@dataclass(frozen=True)
class CityDestroyed(CityEvent):
    """A city vanished (razed, or went out of visibility range)."""
    owner: int
    x: int
    y: int
    name: str


@dataclass(frozen=True)
class CityOwnerChanged(CityEvent):
    """A city changed hands (captured).

    Both old_owner and new_owner are player IDs.  Fires instead of
    CityCreated/CityDestroyed because the city_id is preserved on capture.
    """
    old_owner: int
    new_owner: int
    x: int
    y: int
    name: str


@dataclass(frozen=True)
class CityGrew(CityEvent):
    old_size: int
    new_size: int


@dataclass(frozen=True)
class CityShrunk(CityEvent):
    old_size: int
    new_size: int


@dataclass(frozen=True)
class CityProductionChanged(CityEvent):
    """Production target switched (either by us or by game mechanics)."""
    old_kind: int   # VUT_UTYPE=0 or VUT_IMPROVEMENT=1
    old_value: int  # index of the unit/improvement
    new_kind: int
    new_value: int


@dataclass(frozen=True)
class CityBuildingAdded(CityEvent):
    """An improvement was completed and added to the city."""
    improvement_idx: int


@dataclass(frozen=True)
class CityBuildingLost(CityEvent):
    """An improvement was removed from the city (sold or pillaged)."""
    improvement_idx: int


@dataclass(frozen=True)
class CityStateChanged(CityEvent):
    """City happiness state changed (1=Disorder, 2=Peace, 3=Celebrating)."""
    old_state: int
    new_state: int


# ---------------------------------------------------------------------------
# Research / tech events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResearchEvent(Event):
    pass


@dataclass(frozen=True)
class TechDiscovered(ResearchEvent):
    """A technology moved to KNOWN state (inv_state == 2)."""
    tech_id: int
    tech_name: str


@dataclass(frozen=True)
class ResearchChanged(ResearchEvent):
    """The currently-researched technology changed."""
    old_tech_id: int
    new_tech_id: int


@dataclass(frozen=True)
class TechGoalChanged(ResearchEvent):
    """The long-term research goal changed."""
    old_goal: int
    new_goal: int


# ---------------------------------------------------------------------------
# Player events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlayerEvent(Event):
    player_id: int


@dataclass(frozen=True)
class GovernmentChanged(PlayerEvent):
    old_gov: int
    new_gov: int


@dataclass(frozen=True)
class RevolutionStarted(PlayerEvent):
    """Player entered anarchy / started a revolution.

    finishes_on_turn is the game turn when the revolution ends.
    """
    finishes_on_turn: int


@dataclass(frozen=True)
class RevolutionEnded(PlayerEvent):
    """The anarchy period ended; government will change on the same step."""


@dataclass(frozen=True)
class PlayerEliminated(PlayerEvent):
    """A player's is_alive flag changed from True to False."""


@dataclass(frozen=True)
class TaxRatesChanged(PlayerEvent):
    """Tax/science/luxury slider settings changed (they always sum to 100)."""
    old_tax: int
    old_science: int
    old_luxury: int
    new_tax: int
    new_science: int
    new_luxury: int


# ---------------------------------------------------------------------------
# Diplomacy events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiplomacyEvent(Event):
    """Base for all bilateral diplomacy events.

    other_player_id is the counterpart player (not our own player ID).
    """
    other_player_id: int


@dataclass(frozen=True)
class DiplomacyStateChanged(DiplomacyEvent):
    """The diplomatic relation between us and another player changed.

    old_state / new_state use the DS_* constants defined in this module.
    Subtypes (WarDeclared, PeaceSigned, …) cover the most common transitions;
    this base class fires for any other transition (e.g. team changes).
    """
    old_state: int
    new_state: int


@dataclass(frozen=True)
class WarDeclared(DiplomacyStateChanged):
    """Diplomatic state moved to DS_WAR (1)."""


@dataclass(frozen=True)
class CeasefireAgreed(DiplomacyStateChanged):
    """Diplomatic state moved to DS_CEASEFIRE (2)."""


@dataclass(frozen=True)
class ArmisticeSigned(DiplomacyStateChanged):
    """Diplomatic state moved to DS_ARMISTICE (0) — a temporary ceasefire."""


@dataclass(frozen=True)
class PeaceSigned(DiplomacyStateChanged):
    """Diplomatic state moved to DS_PEACE (3)."""


@dataclass(frozen=True)
class AllianceFormed(DiplomacyStateChanged):
    """Diplomatic state moved to DS_ALLIANCE (4)."""


# ---------------------------------------------------------------------------
# Event detector
# ---------------------------------------------------------------------------

class EventDetector:
    """Comparator: given two consecutive Percepts, return events.

    Mostly stateless — most events come from diffing *prev* against *curr*.
    The exception is map exploration: ``obs["map"]`` is a *live mutable
    reference* (perceive() does not deep-copy it), so prev and curr share
    the same array and cannot be diffed.  Instead the detector accumulates
    a "known tiles" mask across the whole game and reports tiles that newly
    became known.  This state must persist for the game's lifetime, so a
    single EventDetector instance is created once and reused.

    Usage::

        detector = EventDetector()
        events = detector.detect(wm.previous, wm.current)
    """

    def __init__(self) -> None:
        # Boolean mask of tiles ever observed (status != 0).  Lazily sized
        # to the map on the first observation that carries a status array.
        self._known_mask: np.ndarray | None = None

    @property
    def known_tile_count(self) -> int:
        """Number of tiles observed so far this game."""
        return 0 if self._known_mask is None else int(self._known_mask.sum())

    def detect(
        self,
        prev: Percept | None,
        curr: Percept,
    ) -> list[Event]:
        """Compare *prev* and *curr* and return all detected events."""
        turn = curr.turn
        events: list[Event] = []

        # ---- Lifecycle ------------------------------------------------------
        if prev is None:
            events.append(GameStarted(turn=turn))
        elif curr.turn != prev.turn:
            events.append(TurnStarted(turn=turn))

        # ---- Map exploration ------------------------------------------------
        # Independent of prev (the map obs is a live reference): diffs the
        # current status array against the accumulated known-tiles mask.
        # Runs on the first observation too, so the initial reveal is
        # reported as a TilesDiscovered batch.
        events.extend(self._map_events(curr, turn))

        if prev is None:
            return events

        prev_obs = prev.obs
        curr_obs = curr.obs

        # ---- Units ----------------------------------------------------------
        events.extend(self._unit_events(
            prev_obs.get("unit", {}),
            curr_obs.get("unit", {}),
            turn,
        ))

        # ---- Cities ---------------------------------------------------------
        events.extend(self._city_events(
            prev_obs.get("city", {}),
            curr_obs.get("city", {}),
            turn,
        ))

        # ---- Research / tech ------------------------------------------------
        events.extend(self._tech_events(
            prev_obs.get("tech", {}),
            curr_obs.get("tech", {}),
            prev_obs.get("player", {}),
            curr_obs.get("player", {}),
            turn,
        ))

        # ---- Player ---------------------------------------------------------
        events.extend(self._player_events(
            prev_obs.get("player", {}),
            curr_obs.get("player", {}),
            turn,
        ))

        # ---- Diplomacy ------------------------------------------------------
        events.extend(self._dipl_events(
            prev_obs.get("dipl", {}),
            curr_obs.get("dipl", {}),
            turn,
        ))

        return events

    # ------------------------------------------------------------------
    # Map exploration
    # ------------------------------------------------------------------

    def _map_events(self, curr: Percept, turn: int) -> list[Event]:
        """Report tiles that became known since the last observation.

        Compares the current ``status`` array (0 = unknown) against the
        accumulated known mask, folds in any newly-known tiles, and emits a
        single TilesDiscovered carrying them.  Fogging (visible -> fogged)
        does not un-set the mask, so no event re-fires for already-seen
        terrain.
        """
        status = curr.obs.get("map", {}).get("status")
        if status is None:
            return []

        known_now = np.asarray(status) != 0
        if self._known_mask is None or self._known_mask.shape != known_now.shape:
            self._known_mask = np.zeros(known_now.shape, dtype=bool)

        newly_mask = known_now & ~self._known_mask
        if not newly_mask.any():
            return []

        self._known_mask |= newly_mask
        tiles = tuple((int(x), int(y)) for x, y in np.argwhere(newly_mask))
        return [TilesDiscovered(
            turn=turn,
            tiles=tiles,
            total_known=int(self._known_mask.sum()),
        )]

    # ------------------------------------------------------------------
    # Unit comparison
    # ------------------------------------------------------------------

    def _unit_events(
        self,
        prev: dict,
        curr: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []
        prev_ids = set(prev)
        curr_ids = set(curr)

        # Created
        for uid in curr_ids - prev_ids:
            u = curr[uid]
            events.append(UnitCreated(
                turn=turn,
                unit_id=uid,
                unit_type=str(u.get("type_rule_name", "?")),
                owner=int(_scalar(u.get("owner", -1))),
                x=int(_scalar(u.get("x", -1))),
                y=int(_scalar(u.get("y", -1))),
            ))

        # Destroyed
        for uid in prev_ids - curr_ids:
            u = prev[uid]
            events.append(UnitDestroyed(
                turn=turn,
                unit_id=uid,
                unit_type=str(u.get("type_rule_name", "?")),
                owner=int(_scalar(u.get("owner", -1))),
                x=int(_scalar(u.get("x", -1))),
                y=int(_scalar(u.get("y", -1))),
            ))

        # Changed
        for uid in prev_ids & curr_ids:
            p, c = prev[uid], curr[uid]
            events.extend(self._unit_changes(uid, p, c, turn))

        return events

    def _unit_changes(
        self,
        uid: int,
        p: dict,
        c: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []
        px, py = int(_scalar(p.get("x", 0))), int(_scalar(p.get("y", 0)))
        cx, cy = int(_scalar(c.get("x", 0))), int(_scalar(c.get("y", 0)))
        if (px, py) != (cx, cy):
            events.append(UnitMoved(turn=turn, unit_id=uid,
                                    from_x=px, from_y=py, to_x=cx, to_y=cy))

        php = int(_scalar(p.get("health", p.get("hp", 0))))
        chp = int(_scalar(c.get("health", c.get("hp", 0))))
        if chp < php:
            events.append(UnitDamaged(turn=turn, unit_id=uid,
                                      old_hp=php, new_hp=chp))
        elif chp > php:
            events.append(UnitHealed(turn=turn, unit_id=uid,
                                     old_hp=php, new_hp=chp))

        pvet = int(_scalar(p.get("veteran", 0)))
        cvet = int(_scalar(c.get("veteran", 0)))
        if cvet > pvet:
            events.append(UnitPromoted(turn=turn, unit_id=uid,
                                       old_veteran=pvet, new_veteran=cvet))

        return events

    # ------------------------------------------------------------------
    # City comparison
    # ------------------------------------------------------------------

    def _city_events(
        self,
        prev: dict,
        curr: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []
        prev_ids = set(prev)
        curr_ids = set(curr)

        for cid in curr_ids - prev_ids:
            c = curr[cid]
            events.append(CityCreated(
                turn=turn,
                city_id=cid,
                owner=int(_scalar(c.get("owner", -1))),
                x=int(_scalar(c.get("x", -1))),
                y=int(_scalar(c.get("y", -1))),
                name=str(c.get("name", "?")),
            ))

        for cid in prev_ids - curr_ids:
            p = prev[cid]
            events.append(CityDestroyed(
                turn=turn,
                city_id=cid,
                owner=int(_scalar(p.get("owner", -1))),
                x=int(_scalar(p.get("x", -1))),
                y=int(_scalar(p.get("y", -1))),
                name=str(p.get("name", "?")),
            ))

        for cid in prev_ids & curr_ids:
            events.extend(self._city_changes(cid, prev[cid], curr[cid], turn))

        return events

    def _city_changes(
        self,
        cid: int,
        p: dict,
        c: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []

        # Ownership change (capture)
        p_owner = int(_scalar(p.get("owner", -1)))
        c_owner = int(_scalar(c.get("owner", -1)))
        if p_owner != c_owner and c_owner >= 0:
            events.append(CityOwnerChanged(
                turn=turn, city_id=cid,
                old_owner=p_owner, new_owner=c_owner,
                x=int(_scalar(c.get("x", -1))),
                y=int(_scalar(c.get("y", -1))),
                name=str(c.get("name", "?")),
            ))

        # Population size (derived from citizen counts)
        psize = _city_size(p)
        csize = _city_size(c)
        if csize > psize:
            events.append(CityGrew(turn=turn, city_id=cid,
                                   old_size=psize, new_size=csize))
        elif csize < psize:
            events.append(CityShrunk(turn=turn, city_id=cid,
                                     old_size=psize, new_size=csize))

        # Production target
        pk_p = int(_scalar(p.get("production_kind", -1)))
        pv_p = int(_scalar(p.get("production_value", -1)))
        pk_c = int(_scalar(c.get("production_kind", -1)))
        pv_c = int(_scalar(c.get("production_value", -1)))
        if (pk_p, pv_p) != (pk_c, pv_c) and pk_c >= 0:
            events.append(CityProductionChanged(
                turn=turn, city_id=cid,
                old_kind=pk_p, old_value=pv_p,
                new_kind=pk_c, new_value=pv_c,
            ))

        # Improvements completed and lost
        prev_impr = _improvements_set(p)
        curr_impr = _improvements_set(c)
        for idx in curr_impr - prev_impr:
            events.append(CityBuildingAdded(
                turn=turn, city_id=cid, improvement_idx=idx))
        for idx in prev_impr - curr_impr:
            events.append(CityBuildingLost(
                turn=turn, city_id=cid, improvement_idx=idx))

        # City happiness state
        ps = int(_scalar(p.get("state", -1)))
        cs = int(_scalar(c.get("state", -1)))
        if ps != cs and cs >= 0:
            events.append(CityStateChanged(
                turn=turn, city_id=cid,
                old_state=ps, new_state=cs,
            ))

        return events

    # ------------------------------------------------------------------
    # Research / tech comparison
    # ------------------------------------------------------------------

    def _tech_events(
        self,
        prev_tech: dict,
        curr_tech: dict,
        prev_player: dict,
        curr_player: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []

        # Newly discovered techs (inv_state changed to 2 = KNOWN)
        for tech_id, ct in curr_tech.items():
            pt = prev_tech.get(tech_id, {})
            p_state = int(_scalar(pt.get("inv_state", 0)))
            c_state = int(_scalar(ct.get("inv_state", 0)))
            if p_state != 2 and c_state == 2:
                events.append(TechDiscovered(
                    turn=turn,
                    tech_id=int(tech_id),
                    tech_name=str(ct.get("name", "?")),
                ))

        # Currently-researched tech changed (use player 0 as our player)
        p0_prev = prev_player.get(0, {})
        p0_curr = curr_player.get(0, {})
        if p0_prev and p0_curr:
            old_r = int(_scalar(p0_prev.get("researching", -1)))
            new_r = int(_scalar(p0_curr.get("researching", -1)))
            if old_r != new_r and new_r >= 0:
                events.append(ResearchChanged(
                    turn=turn, old_tech_id=old_r, new_tech_id=new_r))

            # Research goal changed
            old_goal = int(_scalar(p0_prev.get("tech_goal", -1)))
            new_goal = int(_scalar(p0_curr.get("tech_goal", -1)))
            if old_goal != new_goal and new_goal >= 0:
                events.append(TechGoalChanged(
                    turn=turn, old_goal=old_goal, new_goal=new_goal))

        return events

    # ------------------------------------------------------------------
    # Player comparison
    # ------------------------------------------------------------------

    def _player_events(
        self,
        prev_player: dict,
        curr_player: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []

        for pid in set(prev_player) & set(curr_player):
            pp = prev_player[pid]
            cp = curr_player[pid]

            # Government change
            pg = int(_scalar(pp.get("government", -1)))
            cg = int(_scalar(cp.get("government", -1)))
            if pg != cg and cg >= 0:
                events.append(GovernmentChanged(
                    turn=turn, player_id=int(pid),
                    old_gov=pg, new_gov=cg,
                ))

            # Revolution lifecycle
            prev_rf = int(_scalar(pp.get("revolution_finishes", -1)))
            curr_rf = int(_scalar(cp.get("revolution_finishes", -1)))
            if prev_rf <= 0 and curr_rf > 0:
                events.append(RevolutionStarted(
                    turn=turn, player_id=int(pid),
                    finishes_on_turn=curr_rf,
                ))
            elif prev_rf > 0 and curr_rf <= 0:
                events.append(RevolutionEnded(turn=turn, player_id=int(pid)))

            # Player eliminated
            p_alive = _scalar(pp.get("is_alive", True))
            c_alive = _scalar(cp.get("is_alive", True))
            if p_alive and not c_alive:
                events.append(PlayerEliminated(turn=turn, player_id=int(pid)))

            # Tax / science / luxury slider changes
            p_tax = int(_scalar(pp.get("tax", -1)))
            c_tax = int(_scalar(cp.get("tax", -1)))
            p_sci = int(_scalar(pp.get("science", -1)))
            c_sci = int(_scalar(cp.get("science", -1)))
            p_lux = int(_scalar(pp.get("luxury", -1)))
            c_lux = int(_scalar(cp.get("luxury", -1)))
            if (p_tax, p_sci, p_lux) != (c_tax, c_sci, c_lux) and c_tax >= 0:
                events.append(TaxRatesChanged(
                    turn=turn, player_id=int(pid),
                    old_tax=p_tax, old_science=p_sci, old_luxury=p_lux,
                    new_tax=c_tax, new_science=c_sci, new_luxury=c_lux,
                ))

        return events

    # ------------------------------------------------------------------
    # Diplomacy comparison
    # ------------------------------------------------------------------

    def _dipl_events(
        self,
        prev_dipl: dict,
        curr_dipl: dict,
        turn: int,
    ) -> list[Event]:
        events: list[Event] = []

        for pid in set(prev_dipl) & set(curr_dipl):
            old_s = int(_scalar(prev_dipl[pid].get("diplomatic_state", -1)))
            new_s = int(_scalar(curr_dipl[pid].get("diplomatic_state", -1)))
            if old_s == new_s or old_s < 0 or new_s < 0:
                continue

            kwargs = dict(
                turn=turn,
                other_player_id=int(pid),
                old_state=old_s,
                new_state=new_s,
            )
            if new_s == DS_WAR:
                events.append(WarDeclared(**kwargs))
            elif new_s == DS_CEASEFIRE:
                events.append(CeasefireAgreed(**kwargs))
            elif new_s == DS_ARMISTICE:
                events.append(ArmisticeSigned(**kwargs))
            elif new_s == DS_PEACE:
                events.append(PeaceSigned(**kwargs))
            elif new_s == DS_ALLIANCE:
                events.append(AllianceFormed(**kwargs))
            else:
                events.append(DiplomacyStateChanged(**kwargs))

        return events
