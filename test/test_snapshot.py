"""Quick smoke test for snapshot_chain and the experience lifecycle."""
import os, sys, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kb import KB
from agent.game_state import GameState
from agent.planner import Planner
from agent.experience import open_episode, close_episode, ExperienceBuffer

kb = KB().load_dir("knowledge/")
game_state = GameState(kb)
p  = Planner(game_state)

# ---- entity type index sanity ----
print("Entity type sample:")
for qty in ("TileFood", "FoodSurplus", "CitySize", "GoldTreasury", "Irrigation"):
    print(f"  {qty!r} -> {p._entity_types.get(qty)!r}")

# ---- build minimal obs ----
terrain = np.zeros((20, 20), dtype=np.uint16) + 7
extras  = np.zeros((20, 20, 35), dtype=bool)
extras[4, 5, 0] = True          # Irrigation Extra at tile (4,5)
output  = np.zeros((20, 20, 6), dtype=np.uint16)
output[4, 5, 0] = 3             # TileFood = 3 at (4,5)
status  = np.ones((20, 20), dtype=np.uint16) * 2

obs_open = {
    "map": {"terrain": terrain, "extras": extras, "output": output, "status": status},
    "city": {
        42: {"x": 5, "y": 5,
             "prod_food": 8, "surplus_food": 2, "food_stock": 10,
             "granary_size": 20,
             "ppl_happy": 1, "ppl_content": 1, "ppl_unhappy": 0, "ppl_angry": 0,
             "state": 2}
    },
    "player": {"gold": 50, "tax": 50, "science": 30, "luxury": 20},
    "unit": {99: {"x": 4, "y": 5}},
}
game_state.ingest(obs_open, info={"turn": 0, "available_actions": {}})

chain    = ("Irrigation", "TileFood", "FoodProduction", "FoodSurplus", "FoodStock", "CitySize")
location = (4, 5)

snap_open = p.snapshot_chain(chain, location)
print("\nSnapshot (open):")
for k, v in snap_open.items():
    print(f"  {k}: {v}")

assert snap_open["Irrigation"] == True,  f"Irrigation: {snap_open['Irrigation']}"
assert snap_open["TileFood"]   == 3.0,   f"TileFood: {snap_open['TileFood']}"
assert snap_open["FoodSurplus"] == 2.0,  f"FoodSurplus: {snap_open['FoodSurplus']}"
assert snap_open["CitySize"]   == 2.0,   f"CitySize: {snap_open['CitySize']}"
assert snap_open["_city_id"]   == 42,    f"_city_id: {snap_open['_city_id']}"
print("[PASS] snapshot_chain entity dispatch")

# ---- test with no city in BFC ----
snap_nocity = p.snapshot_chain(chain, (15, 15))
assert snap_nocity["_city_id"] is None
assert snap_nocity["FoodSurplus"] is None   # CityQuantity, no relevant city
assert snap_nocity["TileFood"] is not None  # TileQuantity, always readable
print("[PASS] snapshot_chain with no city in BFC — city quantities are None")

# ---- full episode lifecycle ----
xp  = ExperienceBuffer()
exp = open_episode(
    kind="tile_improvement",
    goal=("maximize", "CitySize"),
    actor_id=99,
    turn=5,
    chain=chain,
    location=location,
    snapshot=snap_open,
)
xp.add(exp)
assert xp.get_open(99) is exp

# Simulate city growing at close
obs_close = dict(obs_open)
obs_close["city"] = {
    42: {"x": 5, "y": 5,
         "prod_food": 9, "surplus_food": 3, "food_stock": 18,
         "granary_size": 20,
         "ppl_happy": 2, "ppl_content": 1, "ppl_unhappy": 0, "ppl_angry": 0,
         "state": 2}
}
game_state.ingest(obs_close, info={"turn": 0, "available_actions": {}})
snap_close = p.snapshot_chain(chain, location)

xp.close(99, turn=8, snapshot=snap_close, lever_realized=True)
closed = xp.all_closed()
assert len(closed) == 1
e = closed[0]
assert e.turns_active == 3
assert e.outcome["lever_realized"] == True
assert e.outcome["proximate_delta"] == 0.0   # TileFood unchanged (Extra was already there)
assert e.failure == False

# Timestamps
assert isinstance(e.time_opened, float), f"time_opened should be float, got {type(e.time_opened)}"
assert isinstance(e.time_closed, float), f"time_closed should be float, got {type(e.time_closed)}"
assert e.time_closed >= e.time_opened
assert "wall_seconds" in e.outcome
assert e.outcome["wall_seconds"] >= 0.0

# Trace: open entry + close entry = 2 entries (no per-turn samples in this test)
assert len(e.trace) == 2, f"Expected 2 trace entries (open+close), got {len(e.trace)}"
assert e.trace[0]["_turn"] == 5,  f"First entry should be turn 5, got {e.trace[0]['_turn']}"
assert e.trace[-1]["_turn"] == 8, f"Last entry should be turn 8, got {e.trace[-1]['_turn']}"
assert "TileFood" in e.trace[0]
assert "TileFood" in e.trace[-1]

print(f"[PASS] episode lifecycle: {e}")
print(f"       outcome={e.outcome}")
print(f"       trace turns={[s['_turn'] for s in e.trace]}")

# ---- per-turn sampling ----
xp3 = ExperienceBuffer()
exp3 = open_episode("tile_improvement", ("maximize","CitySize"), 88, 10,
                    chain, location, snap_open)
xp3.add(exp3)
xp3.sample(88, turn=11, snapshot=snap_open)   # mid-episode sample turn 11
xp3.sample(88, turn=12, snapshot=snap_close)  # mid-episode sample turn 12
xp3.close(88, turn=13, snapshot=snap_close, lever_realized=True)
e3 = xp3.all_closed()[0]
turns = [s["_turn"] for s in e3.trace]
assert turns == [10, 11, 12, 13], f"Expected trace turns [10,11,12,13], got {turns}"
assert all("_time" in s for s in e3.trace), "All trace entries should have _time"
assert all("TileFood" in s for s in e3.trace), "All trace entries should have TileFood"
print(f"[PASS] per-turn sampling: trace turns={turns}")

# ---- structural failure ----
xp2 = ExperienceBuffer()
exp2 = open_episode("tile_improvement", ("maximize","CitySize"), 77, 3,
                    chain, location, snap_open)
xp2.add(exp2)
xp2.close(77, turn=4, snapshot=snap_open, failure=True, failure_reason="unit_destroyed")
assert xp2.all_closed()[0].failure == True
assert xp2.all_closed()[0].failure_reason == "unit_destroyed"
assert len(xp2.all_closed()[0].trace) == 2  # open + close entries
print("[PASS] structural failure recorded")

print()
print(xp.summary())
print(xp2.summary())
print("\nAll snapshot tests passed.")
