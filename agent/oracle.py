"""
Observation oracle — the civrealm → knowledge translation layer.

Two halves, matching the two access patterns of the knowledge layer:

Eager grounding (populate_dynamic)
    The *qualitative* tile vocabulary (terrainOf, hasExtra, adjacentTile,
    unitAt, cityAt) is asserted as dynamic facts each turn, because the
    Horn rules enumerate over it: terraformable(?process ?tile) has to
    scan tiles, so the facts must exist.

Lazy lookup (ObservationOracle)
    Numeric quantities have the opposite access pattern — point lookups,
    rarely enumerated, and far too many to assert every turn (every
    quantity x every tile/city).  So they are outsourced: the resolver's
    external-predicate hook routes

        (valueOf ?quantity ?entity ?value)

    goals to the oracle, which reads the requested value straight out of
    the latest observation.  Python-side consumers (snapshot_chain,
    scoring) call value() and the identity/position accessors directly;
    KIF rules go through the resolver hook.  Same translation layer, two
    entry points.

Entity conventions:
    TileQuantity    entity = (x, y) tile tuple        (must be ground)
    CityQuantity    entity = city id                  (enumerable if unbound)
    PlayerQuantity  entity = the atom "Player"

This module is the single home for the civrealm observation encoding —
which obs field, array channel, or index table measures which KB
quantity or constant.  Nothing here decides what *matters* (the causal
model does that); the oracle only knows where civrealm stores the
numbers and names for vocabulary the KB already defines.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator

from agent.resolver import Database, Var


# ---------------------------------------------------------------------------
# civrealm observation encoding
# (index tables mirror civrealm/freeciv/map/map_const.py — kept local to
#  avoid depending on civrealm internals)
# ---------------------------------------------------------------------------

# Terrain index → name, as returned by obs["map"]["terrain"][x, y]
TERRAIN_NAMES: list[str] = [
    "Inaccessible", "Lake",       "Ocean",   "Deep Ocean", "Glacier",
    "Desert",       "Forest",     "Grassland", "Hills",    "Jungle",
    "Mountains",    "Plains",     "Swamp",   "Tundra",
]

# Extra index → name, as returned by obs["map"]["extras"][x, y, i]
EXTRA_NAMES: list[str] = [
    "Irrigation", "Mine",     "Oil Well",            "Pollution",
    "Minor Tribe Village",    "Farmland",  "Fallout", "Fortress",
    "Airbase",    "Buoy",     "Ruins",     "Road",    "Railroad",
    "River",      "Gold",     "Iron",      "Game",    "Furs",
    "Coal",       "Fish",     "Fruit",     "Gems",    "Buffalo",
    "Wheat",      "Oasis",    "Peat",      "Pheasant","Resources",
    "Ivory",      "Silk",     "Spice",     "Whales",  "Wine", "Oil",
]

# Normalise civrealm terrain names that don't match KB constants
TERRAIN_NAME_MAP: dict[str, str] = {
    "Deep Ocean": "Ocean",    # treat same as Ocean for WaterSource purposes
    "Lake":       "Ocean",    # inland water — also a WaterSource
    "Glacier":    "Arctic",   # our KB name for polar terrain
    # "Inaccessible" intentionally absent — tiles are skipped entirely
}

# Normalise civrealm extra names that differ from KB constants
EXTRA_NAME_MAP: dict[str, str] = {
    "Oil Well":            "OilMine",
    "Minor Tribe Village": "Hut",
}

# Chebyshev radius for a city's workable area (standard Freeciv city radius = 2)
CITY_RADIUS: int = 2

# obs["map"]["city_owner"] sentinel for "no city on this tile"
_NO_CITY_OWNER = 255

# Output array channel indices  (obs["map"]["output"][x, y, i])
O_FOOD   = 0
O_SHIELD = 1
O_TRADE  = 2

# KB TileQuantity name -> channel in obs["map"]["output"] that measures it.
QUANTITY_OUTPUT_INDEX: dict[str, int] = {
    "TileFood":        O_FOOD,
    "TileShield":      O_SHIELD,
    "TileTradeOutput": O_TRADE,
}

# KB CityQuantity name -> key in obs["city"][city_id].
# CitySize is absent: it is derived from citizen counts (see read_city_size).
CITY_OBS_FIELDS: dict[str, str] = {
    "FoodProduction":    "prod_food",
    "FoodSurplus":       "surplus_food",
    "FoodStock":         "food_stock",
    "GranarySize":       "granary_size",
    "TurnsToGrowth":     "granary_turns",
    "ShieldProduction":  "prod_shield",
    "ShieldSurplus":     "surplus_shield",
    "ShieldStock":       "shield_stock",
    "CityWaste":         "city_waste",
    "TurnsToComplete":   "turns_to_prod_complete",
    "TradeProduction":   "prod_trade",
    "TradeSurplus":      "surplus_trade",
    "Corruption":        "city_corruption",
    "HappyCount":        "ppl_happy",
    "ContentCount":      "ppl_content",
    "UnhappyCount":      "ppl_unhappy",
    "AngryCount":        "ppl_angry",
    "CityState":         "state",
    "CityPollution":     "city_pollution",
    "CityUnitFoodUpkeep":   "prod_food",  # approximation; refine later
}

# KB PlayerQuantity name -> key in obs["player"].
PLAYER_OBS_FIELDS: dict[str, str] = {
    "GoldTreasury":    "gold",
    "TaxRate":         "tax",
    "ScienceRate":     "science",
    "LuxuryRate":      "luxury",
    "BulbsResearched": "bulbs_researched",
    "ResearchCost":    "researching_cost",
    "TechUpkeep":      "tech_upkeep",
    "Culture":         "culture",
    "CityCount":       "cities",       # number of cities owned
}


def scalar(v: Any) -> Any:
    """Normalise numpy scalar or shape-(1,) array to a plain Python value."""
    if v is None:
        return None
    if hasattr(v, "item"):               # numpy scalar
        return v.item()
    if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
        if len(v) == 1:
            return scalar(v[0])
    return v


def read_city_size(city_data: dict) -> float | None:
    """Derive city size from citizen counts (mirrors EventDetector._city_size)."""
    try:
        return float(sum(
            int(scalar(city_data.get(k, 0)) or 0)
            for k in ("ppl_angry", "ppl_unhappy", "ppl_content", "ppl_happy")
        ))
    except (TypeError, ValueError):
        return None


# CityQuantity entities that need computing from several obs fields rather
# than a single CITY_OBS_FIELDS lookup.
CITY_QUANTITY_DERIVERS: dict[str, Callable[[dict], float | None]] = {
    "CitySize": read_city_size,
}

# Entity atom used for PlayerQuantity lookups (single-player perspective).
PLAYER_ENTITY = "Player"

# inv_state value civrealm uses for a fully-researched ("known") technology.
_TECH_KNOWN = 2


def normalize_tech(name: str) -> str:
    """civrealm tech name -> KB constant.

    The KB writes multi-word techs in camelCase with no spaces
    ('BronzeWorking'), while civrealm reports the ruleset's display name
    ('Bronze Working').  Single-word techs ('Refrigeration', 'Railroad')
    are unaffected.  Same spirit as the terrain/extra name maps.
    """
    return name.replace(" ", "")


def known_city_positions(obs: dict) -> list[tuple[int, int]]:
    """Return (x, y) for every city in the current observation."""
    positions: list[tuple[int, int]] = []
    for city_data in obs.get("city", {}).values():
        try:
            cx = int(scalar(city_data.get("x", -999)))
            cy = int(scalar(city_data.get("y", -999)))
        except (TypeError, ValueError):
            continue
        if cx != -999 and cy != -999:
            positions.append((cx, cy))
    return positions


# ---------------------------------------------------------------------------
# Map topology (wrap)
# ---------------------------------------------------------------------------
#
# Freeciv maps wrap.  The wrap flags live in map_ctrl.map_info['wrap_id']
# (TF_WRAPX=1, TF_WRAPY=2) — NOT in the observation — so they are threaded
# in from main.py; the default here is the standard cylinder (wrap east-west,
# hard poles north-south), which is also the user's game setup.

# Default topology: cylinder.
DEFAULT_WRAPX = True
DEFAULT_WRAPY = False


def wrapped_neighbors(
    tile: tuple[int, int],
    xsize: int,
    ysize: int,
    wrapx: bool = DEFAULT_WRAPX,
    wrapy: bool = DEFAULT_WRAPY,
) -> list[tuple[int, int]]:
    """8-neighbourhood of *tile*, folded across wrapped axes.

    On a wrapped axis the neighbour coordinate is taken modulo the map
    size, so column x=xsize-1 is adjacent to x=0.  On a non-wrapped axis
    an out-of-range neighbour is dropped (hard edge / pole).  Returned
    coordinates are canonical (0 <= x < xsize, 0 <= y < ysize on wrapped
    axes), matching how tiles are keyed in the observation and the DB.
    """
    x, y = tile
    out: list[tuple[int, int]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx = x + dx
            ny = y + dy
            if wrapx:
                nx %= xsize
            elif not (0 <= nx < xsize):
                continue
            if wrapy:
                ny %= ysize
            elif not (0 <= ny < ysize):
                continue
            out.append((nx, ny))
    return out


def wrapped_delta(a: int, b: int, size: int, wrap: bool) -> int:
    """Signed shortest displacement from a to b along one axis.

    On a wrapped axis this is the minimal-magnitude of the forward and
    backward offsets (mirrors civrealm map_ctrl.map_distance_vector).
    """
    d = b - a
    if wrap:
        d %= size
        if d > size - d:
            d -= size
    return d


# ---------------------------------------------------------------------------
# Eager grounding: observation → dynamic facts
# ---------------------------------------------------------------------------

def facts_from_obs(
    obs: dict[str, Any],
    *,
    wrapx: bool = DEFAULT_WRAPX,
    wrapy: bool = DEFAULT_WRAPY,
    include_adjacency: bool = True,
) -> list[tuple]:
    """Decode an observation into ground-fact tuples.

    Single source of truth for the obs -> facts lift: populate_dynamic
    asserts these into the resolver Database, and viz/region consumers reuse
    the exact same facts (so a visualization shows what the agent actually
    represents).  Produces terrainOf, hasExtra, unitAt, cityAt, and —
    unless *include_adjacency* is False — wrap-aware adjacentTile.

    Numeric quantity values are intentionally absent; they are outsourced
    to the ObservationOracle via the (valueOf ...) external predicate.

    Map observation format (civrealm):
      obs["map"]["terrain"]  — (x_size, y_size)            uint16 terrain index
      obs["map"]["extras"]   — (x_size, y_size, n_extras)  bool  extra presence
      obs["map"]["status"]   — (x_size, y_size)            uint16 0=unknown 1=fogged 2=visible
    """
    facts: list[tuple] = []
    map_obs = obs.get("map", {})
    terrain_arr = map_obs.get("terrain")
    if terrain_arr is None:
        return facts

    extras_arr = map_obs.get("extras")
    status_arr = map_obs.get("status")
    x_size, y_size = terrain_arr.shape[:2]
    known: set[tuple[int, int]] = set()

    for x in range(x_size):
        for y in range(y_size):
            # Skip tiles the agent has never observed
            if status_arr is not None and int(status_arr[x, y]) == 0:
                continue

            known.add((x, y))

            t_idx = int(terrain_arr[x, y])
            if 0 <= t_idx < len(TERRAIN_NAMES):
                raw = TERRAIN_NAMES[t_idx]
                if raw == "Inaccessible":
                    continue
                facts.append(("terrainOf", (x, y), TERRAIN_NAME_MAP.get(raw, raw)))

            if extras_arr is not None:
                tile_extras = extras_arr[x, y]
                for e_idx in range(min(len(tile_extras), len(EXTRA_NAMES))):
                    if tile_extras[e_idx]:
                        raw = EXTRA_NAMES[e_idx]
                        facts.append(("hasExtra", (x, y), EXTRA_NAME_MAP.get(raw, raw)))

    # Adjacency — Moore neighbourhood, wrap-aware, only between known tiles.
    # On a cylinder the x=0 and x=xsize-1 columns are genuine neighbours;
    # without the wrap fold they were never linked, silently breaking
    # waterAccessible (and any adjacency reasoning) along the seam.
    if include_adjacency:
        for (x, y) in known:
            for nb in wrapped_neighbors((x, y), x_size, y_size, wrapx, wrapy):
                if nb in known:
                    facts.append(("adjacentTile", (x, y), nb))

    # Unit positions (unit x,y may be numpy scalars — int() normalises)
    for unit_id, unit_data in obs.get("unit", {}).items():
        ux = unit_data.get("x")
        uy = unit_data.get("y")
        if ux is not None and uy is not None:
            facts.append(("unitAt", unit_id, (int(ux), int(uy))))

    # City positions — a tile occupied by a city (any owner) cannot be
    # terraformed (Freeciv rejects irrigate/mine/road/etc. orders on a
    # unit's own city tile).
    for tile in known_city_positions(obs):
        facts.append(("cityAt", tile))

    return facts


def populate_dynamic(
    db: Database,
    obs: dict[str, Any],
    *,
    wrapx: bool = DEFAULT_WRAPX,
    wrapy: bool = DEFAULT_WRAPY,
) -> None:
    """Assert observation-derived ground facts into the dynamic DB layer.

    Called once per turn (after retract_dynamic) before any queries.  Thin
    wrapper over facts_from_obs() — see it for the fact vocabulary and the
    *wrapx*/*wrapy* topology handling.
    """
    for fact in facts_from_obs(obs, wrapx=wrapx, wrapy=wrapy, include_adjacency=True):
        db.add_fact(fact, dynamic=True)


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------

class ObservationOracle:
    """Answers quantity-value queries from the most recent observation.

    Holds a *reference* to the latest obs dict (update() is a pointer
    swap, not a copy) and translates KB quantity names into the right
    obs read on demand.  Dispatch is by the quantity's KB entity type,
    passed in at construction (built from the (isa X ...Quantity) facts).
    """

    def __init__(
        self,
        entity_types: dict[str, str],
        wrapx: bool = DEFAULT_WRAPX,
        wrapy: bool = DEFAULT_WRAPY,
    ) -> None:
        self._entity_types = entity_types
        self._obs: dict[str, Any] = {}
        # Map topology (wrap) — default cylinder; set_topology() overrides
        # once the real flags are read from map_ctrl.map_info.
        self.wrapx = wrapx
        self.wrapy = wrapy
        self._xsize = 0
        self._ysize = 0

    def update(self, obs: dict[str, Any]) -> None:
        """Point the oracle at the latest observation."""
        self._obs = obs
        terrain = obs.get("map", {}).get("terrain")
        if terrain is not None:
            self._xsize, self._ysize = terrain.shape[:2]

    def set_topology(self, wrapx: bool, wrapy: bool) -> None:
        """Set the map wrap flags (from map_ctrl.map_info['wrap_id'])."""
        self.wrapx = wrapx
        self.wrapy = wrapy

    @property
    def map_dimensions(self) -> tuple[int, int]:
        """(xsize, ysize) of the current map, or (0, 0) before first update."""
        return (self._xsize, self._ysize)

    def neighbors(self, tile: tuple[int, int]) -> list[tuple[int, int]]:
        """Wrap-aware 8-neighbourhood of *tile* under the current topology."""
        return wrapped_neighbors(tile, self._xsize, self._ysize,
                                 self.wrapx, self.wrapy)

    def tile_distance(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        """Wrap-aware Chebyshev distance between two tiles (game metric)."""
        dx = abs(wrapped_delta(a[0], b[0], self._xsize, self.wrapx))
        dy = abs(wrapped_delta(a[1], b[1], self._ysize, self.wrapy))
        return max(dx, dy)

    # ---- direct lookups (Python-side consumers) ---------------------------

    def value(self, quantity: str, entity: Any) -> float | None:
        """Current value of *quantity* for *entity*, or None if unreadable.

        *entity* is normally a tile (x, y), a city id, or the player sentinel.
        It may also be the function term ``("regionOf", center)`` — a spatial
        region denoting the workable zone around *center* — in which case the
        (tile) quantity is aggregated over the region's known tiles.  This is
        the procedural interpretation of a logical function term: the resolver
        carries it as opaque data, this handler gives it meaning.
        """
        if isinstance(entity, tuple) and len(entity) == 2 and entity[0] == "regionOf":
            return self._region_value(quantity, entity[1])

        etype = self._entity_types.get(quantity)
        if etype == "TileQuantity":
            return self._tile_value(quantity, entity)
        if etype == "CityQuantity":
            city_data = self._obs.get("city", {}).get(entity)
            return self._city_value(quantity, city_data) if city_data else None
        if etype == "PlayerQuantity":
            return self._player_value(quantity)
        return None

    def _region_value(self, quantity: str, center: tuple[int, int]) -> float:
        """Aggregate a tile quantity over the wrap-aware workable zone of *center*.

        The zone is the Chebyshev-radius-CITY_RADIUS neighbourhood (the
        standard Freeciv city work radius), with x/y wrapped per the map
        topology — fixing the seam bug the old flat box-sum had.  Tiles off
        the map (non-wrapping edge) or unobserved contribute nothing.
        """
        cx, cy = center
        total = 0.0
        for dx in range(-CITY_RADIUS, CITY_RADIUS + 1):
            for dy in range(-CITY_RADIUS, CITY_RADIUS + 1):
                tx = self._wrap_coord(cx + dx, self._xsize, self.wrapx)
                ty = self._wrap_coord(cy + dy, self._ysize, self.wrapy)
                if tx is None or ty is None:
                    continue
                tile = (tx, ty)
                if not self.tile_known(tile):
                    continue
                v = self.value(quantity, tile)
                if v is not None:
                    total += v
        return total

    @staticmethod
    def _wrap_coord(v: int, size: int, wrap: bool) -> int | None:
        """Wrap *v* into [0, size) on a cylinder axis, or None if off a flat edge."""
        if size <= 0:
            return v
        if wrap:
            return v % size
        return v if 0 <= v < size else None

    # ---- identity / position accessors --------------------------------------
    #
    # Spatial and identity reads that planning needs but that would be
    # noise as resolver predicates.  Each one hides a piece of civrealm
    # obs encoding (field names, sentinels) behind KB-ish vocabulary.

    def unit_position(self, unit_id: Any) -> tuple[int, int] | None:
        """The unit's (x, y) tile, or None if the unit is not in the obs."""
        unit_data = self._obs.get("unit", {}).get(unit_id)
        if not unit_data:
            return None
        ux, uy = unit_data.get("x"), unit_data.get("y")
        if ux is None or uy is None:
            return None
        return (int(ux), int(uy))

    def unit_type_name(self, unit_id: Any) -> str:
        """The unit's rule-name string ('' if unknown), e.g. 'Settlers'."""
        unit_data = self._obs.get("unit", {}).get(unit_id, {})
        return str(unit_data.get("type_rule_name", ""))

    def city_positions(self) -> list[tuple[int, int]]:
        """(x, y) of every city in the current observation."""
        return known_city_positions(self._obs)

    def known_techs(self) -> set[str]:
        """KB-normalised names of techs the player has fully researched.

        Reads obs["tech"], keeping entries whose inv_state == KNOWN.  Used
        to answer (hasTech ?tech) so the planner won't propose tech-gated
        processes (e.g. TileFarmland needs Refrigeration) before the
        prerequisite is researched.
        """
        out: set[str] = set()
        for tech in self._obs.get("tech", {}).values():
            try:
                state = int(scalar(tech.get("inv_state", 0)) or 0)
            except (TypeError, ValueError):
                continue
            name = tech.get("name")
            if state == _TECH_KNOWN and name:
                out.add(normalize_tech(str(name)))
        return out

    def city_for_tile(self, location: tuple[int, int]) -> int | None:
        """The city_id whose BFC (Chebyshev ≤ CITY_RADIUS) contains *location*.

        A tile with no city within range returns None — a tile-improvement
        episode is still valid and learnable; city-level quantities will
        simply be None in the snapshot.
        """
        lx, ly = location
        best_id:   int | None = None
        best_dist: float      = float("inf")
        for city_id, city_data in self._obs.get("city", {}).items():
            try:
                cx = int(scalar(city_data.get("x", -999)))
                cy = int(scalar(city_data.get("y", -999)))
            except (TypeError, ValueError):
                continue
            dist = max(abs(cx - lx), abs(cy - ly))   # Chebyshev
            if dist <= CITY_RADIUS and dist < best_dist:
                best_dist = dist
                best_id   = city_id
        return best_id

    def has_city_at(self, tile: tuple[int, int]) -> bool:
        """True when any player's city occupies *tile* (per the owner map)."""
        arr = self._obs.get("map", {}).get("city_owner")
        if arr is None:
            return False
        x, y = tile
        if x < 0 or y < 0:
            return False
        try:
            return int(arr[x, y]) != _NO_CITY_OWNER
        except (IndexError, TypeError):
            return False

    def tile_known(self, tile: tuple[int, int]) -> bool:
        """True when *tile* is on the map and has been observed at least once."""
        status_arr = self._obs.get("map", {}).get("status")
        if status_arr is None:
            return True   # no fog-of-war info — assume observed
        x, y = tile
        if x < 0 or y < 0:
            return False
        try:
            return int(status_arr[x, y]) != 0
        except (IndexError, TypeError):
            return False

    # ---- resolver hook -----------------------------------------------------

    def has_tech(self, args: tuple) -> Iterator[tuple]:
        """External-predicate handler for (hasTech Tech).

        Tech ground  -> membership test against the researched set.
        Tech unbound -> enumerate every researched tech.
        """
        if len(args) != 1:
            return
        (tech,) = args
        known = self.known_techs()
        if isinstance(tech, Var):
            for t in known:
                yield (t,)
        elif tech in known:
            yield (tech,)

    def value_of(self, args: tuple) -> Iterator[tuple]:
        """External-predicate handler for (valueOf Quantity Entity ?value).

        Quantity must be ground.  Entity may be unbound for CityQuantity
        (enumerates all cities in the observation) and PlayerQuantity
        (binds to PLAYER_ENTITY); TileQuantity requires a ground tile —
        enumerating every map tile through the resolver would defeat the
        point of outsourcing.
        """
        if len(args) != 3:
            return
        quantity, entity, _value = args
        if isinstance(quantity, Var):
            return
        etype = self._entity_types.get(quantity)

        if etype == "TileQuantity":
            if isinstance(entity, Var):
                return
            v = self._tile_value(quantity, entity)
            if v is not None:
                yield (quantity, entity, v)

        elif etype == "CityQuantity":
            cities = self._obs.get("city", {})
            if isinstance(entity, Var):
                targets = list(cities.items())
            else:
                targets = [(entity, cities.get(entity))]
            for city_id, city_data in targets:
                if not city_data:
                    continue
                v = self._city_value(quantity, city_data)
                if v is not None:
                    yield (quantity, city_id, v)

        elif etype == "PlayerQuantity":
            if not isinstance(entity, Var) and entity != PLAYER_ENTITY:
                return
            v = self._player_value(quantity)
            if v is not None:
                yield (quantity, PLAYER_ENTITY, v)

    # ---- per-entity-type readers -------------------------------------------

    def _tile_value(self, quantity: str, tile: Any) -> float | None:
        idx = QUANTITY_OUTPUT_INDEX.get(quantity)
        output_arr = self._obs.get("map", {}).get("output")
        if idx is None or output_arr is None:
            return None
        try:
            x, y = tile
            if x < 0 or y < 0:   # negative numpy indices wrap — not valid tiles
                return None
            return float(output_arr[x, y, idx])
        except (IndexError, TypeError, ValueError):
            return None

    def _city_value(self, quantity: str, city_data: dict) -> float | None:
        deriver = CITY_QUANTITY_DERIVERS.get(quantity)
        if deriver is not None:
            return deriver(city_data)
        field = CITY_OBS_FIELDS.get(quantity)
        if field is None:
            return None
        val = city_data.get(field)
        try:
            return float(scalar(val)) if val is not None else None
        except (TypeError, ValueError):
            return None

    def _player_value(self, quantity: str) -> float | None:
        field = PLAYER_OBS_FIELDS.get(quantity)
        if field is None:
            return None
        val = self._obs.get("player", {}).get(field)
        try:
            return float(scalar(val)) if val is not None else None
        except (TypeError, ValueError):
            return None
