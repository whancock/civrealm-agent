"""
Interactive driver for inspecting a live game.

Usage:
    python -i repl.py
    >>> start()          # connects; in observe mode this BLOCKS until you
                         #   join the game in freeciv-web (it prints the cue)
    >>> play(3)          # advance ~3 turns (browser + our viewer update)
    >>> step()           # advance one actor-action
    >>> actions(114)     # what civrealm offers worker 114 right now
    >>> pos(114)         # worker 114's (x, y)
    >>> tiles('TileIrrigation')      # candidate tiles the planner sees
    >>> owner(38, 32)    # tile owner id (255 = unowned) — foreign territory?
    >>> R = regions()    # computed landmasses / water / zones / footprint

Why observe mode works here: the game only advances when you call step()/
play(), so the freeciv-web browser view updates in lockstep with your
# stepping — you watch it play out AND inspect between steps.  Live objects
# (env, system, planner, oracle, game_state, obs, info) are all module globals,
# so the prompt sees every update. Try `state()` to inspect the blackboard.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(name)s %(message)s")
log = logging.getLogger("repl")

# ---- build the cognitive system (no env yet) ------------------------------
from kb import KB
from agent.game_state import GameState
from agent.decision import GoalDirectedDecider, valid_actions
from agent.goal_context import GoalContext
from agent.planner import Planner
from agent.explainer import Explainer
from agent.cognitive_system import CognitiveSystem
from agent.oracle import facts_from_obs

# region engine (experiments/spatial) — for regions() helper
_SPATIAL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "experiments", "spatial")
if _SPATIAL not in sys.path:
    sys.path.insert(0, _SPATIAL)

kb = KB().load_dir("knowledge/")
game_state = GameState(kb)
goal = GoalContext(goal=("maximize", "CityCount"))
planner = Planner(game_state)
decider = GoalDirectedDecider(goal_context=goal, planner=planner, seed=0)
system = CognitiveSystem(game_state=game_state, kb=kb, decider=decider, goal_context=goal)
oracle = game_state.oracle
explainer = Explainer(game_state)

# populated by start()
env = None
obs = None
info = None
viewer = None
_reward = None
print("Built KB + GameState + planner + system. Call start() to connect to a game.")


# ---------------------------------------------------------------------------
# Connect / step
# ---------------------------------------------------------------------------

def start(observe: bool = True, web_viewer: bool = True, port: int | None = None):
    """Connect to the freeciv server and reset.

    observe=True makes reset() block until you join the game in freeciv-web
    (http://localhost:8080).  Returns when the game is ready to step.
    """
    global env, obs, info, viewer
    # civrealm parses sys.argv at import — strip our CLI flags first.
    sys.argv = sys.argv[:1]
    import yaml
    from civrealm.envs import FreecivBaseEnv
    from civrealm.configs import fc_args

    cfg = "config.yaml"
    if os.path.exists(cfg):
        for k, v in (yaml.safe_load(open(cfg)) or {}).items():
            if isinstance(v, dict) and isinstance(fc_args.get(k), dict):
                fc_args[k].update(v)
            else:
                fc_args[k] = v
    if observe:
        fc_args["wait_for_observer"] = True
        print("observe mode: now JOIN the game in freeciv-web "
              "(http://localhost:8080) — reset() will block until you do.")

    env = FreecivBaseEnv(username=fc_args.get("username", "cogagent"),
                         client_port=fc_args.get("client_port"))
    obs, info = env.reset()

    # topology + optional viewer
    try:
        from civrealm.freeciv.map import map_const
        w = int(env.civ_controller.map_ctrl.map_info.get("wrap_id", map_const.TF_WRAPX))
        oracle.set_topology(bool(w & map_const.TF_WRAPX), bool(w & map_const.TF_WRAPY))
        print(f"topology: wrapx={oracle.wrapx} wrapy={oracle.wrapy}")
    except Exception as e:
        print(f"(topology read failed: {e}; using default cylinder)")
    if web_viewer:
        try:
            from webviewer import WebMapViewer, DEFAULT_PORT
            viewer = WebMapViewer(".repl_view", wrapx=oracle.wrapx, wrapy=oracle.wrapy,
                                  port=port or DEFAULT_PORT)
            system.event_bus.subscribe(viewer.on_event)
            print(f"our viewer: {viewer.url}")
        except Exception as e:
            print(f"(web viewer unavailable: {e})")
            
    if viewer is not None:
        viewer.set_obs(obs)
        viewer.render()
        
    print("ready — try play(2) or step()")
    return obs


def step(n: int = 1):
    """Advance n actor-actions (agent decides, env steps).  Returns last action."""
    global obs, info, _reward
    last = None
    for _ in range(n):
        last = system.step(obs, info)
        obs, _reward, term, trunc, info = env.step(last)
        if viewer is not None:
            viewer.set_obs(obs)
            viewer.render_if_dirty()
        if term or trunc:
            print(f"game ended (terminated={term} truncated={trunc})")
            break
    return last


def play(n_turns: int = 1):
    """Advance until n_turns new-turn boundaries have passed."""
    target = system.turn + n_turns
    while system.turn < target:
        if step() is None and system.turn >= target:
            break
    print(f"now turn {system.turn}")


def endgame():
    """Send the /endgame message to kill the current game on the server."""
    if env is not None:
        print("Ending current game...")
        try:
            env.civ_controller.ws_client.send_message("/endgame")
        except Exception:
            pass


def quit():
    """Exit the REPL immediately without waiting."""
    import os
    os._exit(0)


def save(filename: str | None = None):
    """Save the current game state to the freeciv server."""
    if env is not None:
        if filename is None:
            import datetime
            turn = system.turn if system and hasattr(system, 'turn') else 'unknown'
            filename = f"civrealm_turn_{turn}_{datetime.datetime.now().strftime('%H%M%S')}.sav"
        print(f"Saving to {filename}...")
        try:
            env.civ_controller.ws_client.send_message(f"/save {filename}")
        except Exception as e:
            print(f"Failed to send save command: {e}")
    else:
        print("Not connected to a game.")


def load(filename: str | None = None):
    """Load a previously saved game by ending the current game and restarting."""
    import glob
    import os
    if filename is None:
        saves = glob.glob("*.sav")
        if not saves:
            print("No .sav files found in the current directory.")
            return
        filename = max(saves, key=os.path.getmtime)
        print(f"Auto-selected newest save: {filename}")
        
    from civrealm.configs import fc_args
    print(f"Restarting from {filename}...")
    endgame()
    fc_args["savefile"] = filename
    start()


# ---------------------------------------------------------------------------
# Inspection helpers (all read from the shared GameState — always current)
# ---------------------------------------------------------------------------

def state():
    """Return the current GameState (blackboard) object for inspection."""
    print("=== GameState Blackboard ===")
    print(f"\n[Oracle]")
    print(f"Topology: wrapx={game_state.oracle.wrapx}, wrapy={game_state.oracle.wrapy}")
    if game_state.entity_types:
        print(f"Entity Types: {len(game_state.entity_types)} known (e.g. {', '.join(list(game_state.entity_types.keys())[:3])}...)")
    
    print(f"\n[Resolver]")
    print(f"External Predicates: {list(game_state.resolver._external.keys())}")
    
    db = game_state.db
    ns = sum(len(v) for v in db._static.values())
    nd = sum(len(v) for v in db._dynamic.values())
    print(f"\n[Database]")
    print(f"Static:  {ns} clauses across {len(db._static)} predicates")
    if db._static:
        top_s = sorted([(k, len(v)) for k, v in db._static.items()], key=lambda x: x[1], reverse=True)[:5]
        print(f"         Top static: {', '.join(f'{k}({c})' for k,c in top_s)}")
    print(f"Dynamic: {nd} clauses across {len(db._dynamic)} predicates")
    if db._dynamic:
        top_d = sorted([(k, len(v)) for k, v in db._dynamic.items()], key=lambda x: x[1], reverse=True)[:5]
        print(f"         Top dynamic: {', '.join(f'{k}({c})' for k,c in top_d)}")
        
    return game_state

def actions(actor_id, ctrl: str = "unit"):
    """Valid actions civrealm currently offers an actor."""
    av = (system.wm.current.available_actions or {}).get(ctrl, {})
    d = av.get(actor_id, av.get(str(actor_id), {}))
    return valid_actions(d)

def pos(actor_id):
    """A unit's (x, y), or None."""
    return oracle.unit_position(actor_id)

def tiles(process: str = "TileIrrigation"):
    """Candidate tiles the planner's terraformable search yields for a process."""
    return planner.tiles_for(process)

def owner(x: int, y: int):
    """tile_owner id at (x, y) (255 = unowned).  Foreign-territory check."""
    arr = obs.get("map", {}).get("tile_owner")
    return None if arr is None else int(arr[x, y])

def terrain(x: int, y: int):
    """Decoded terrain name at (x, y) from the agent's facts."""
    for f in facts_from_obs(obs, wrapx=oracle.wrapx, wrapy=oracle.wrapy,
                            include_adjacency=False):
        if f[0] == "terrainOf" and f[1] == (x, y):
            return f[2]
    return None

def regions():
    """Compute landmasses / water / city zones / footprint from current obs."""
    from regions import (world_from_facts, landmasses, water_bodies,
                         city_workable_zones, civ_footprint)
    xs, ys = oracle.map_dimensions
    facts = facts_from_obs(obs, wrapx=oracle.wrapx, wrapy=oracle.wrapy,
                           include_adjacency=False)
    w = world_from_facts(facts, xs, ys, oracle.wrapx, oracle.wrapy)
    return {"landmasses": landmasses(w), "water": water_bodies(w),
            "zones": city_workable_zones(w),
            "footprint": civ_footprint(w) if w.cities else None}

def plans():
    """Active plans per actor (from the decider)."""
    return dict(decider._plans)

def intents():
    """Active intents in working memory."""
    return system.wm.intents

def units():
    """{unit_id: (x, y, type)} for all visible units."""
    out = {}
    for uid, u in obs.get("unit", {}).items():
        out[uid] = (int(u.get("x", -1)), int(u.get("y", -1)),
                    str(u.get("type_rule_name", "?")))
    return out


# ---------------------------------------------------------------------------
# CLI: `python -i repl.py [flags]` parses these and auto-calls start().
# (Plain `import repl` does NOT auto-start — this block is __main__ only.)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _p = argparse.ArgumentParser(description="Interactive live-game driver")
    _p.add_argument("--observe", action=argparse.BooleanOptionalAction, default=True,
                    help="wait for a freeciv-web browser to join (default: on)")
    _p.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True,
                    help="start the Leaflet web viewer (default: on)")
    _p.add_argument("--port", type=int, default=None,
                    help="web viewer port (default 8131)")
    _p.add_argument("--no-start", action="store_true",
                    help="just load objects; don't connect (call start() yourself)")
    _a = _p.parse_args()
    if _a.no_start:
        print("loaded; call start() when ready.")
    else:
        start(observe=_a.observe, web_viewer=_a.viewer, port=_a.port)
