"""
Entry point — runs the cognitive agent against a civrealm environment.

Usage
-----
    python main.py [--turns N] [--seed S] [--port P] [--games-dir DIR] [--trace PATH]

    --games-dir DIR  Top-level directory for per-game subdirectories
                      (default: games/). Each run creates a fresh
                      timestamped subdirectory containing:
                        game.jsonl         — step-by-step trace
                        experiences.jsonl  — decision episodes incl. failures
                        summary.json       — end-of-game summary
    --trace PATH     Override the trace output path directly (legacy/ad-hoc
                      use). When given, no per-game subdirectory is created
                      and experiences/summary are written next to PATH.

Settings are read from config.yaml in the project root, which overrides
civrealm's package defaults. Edit that file to change game behaviour
(wait_for_observer, aifill, ruleset, etc.).

The agent uses a RandomDecider by default. Swap in a different Decider
subclass here as the reasoning layer is developed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# civrealm's configs/__init__.py calls argparse.parse_args() at module level.
# We must strip our own flags from sys.argv before importing anything from
# civrealm, otherwise its parser chokes on unrecognised arguments.
# _consume_args() is called inside main() right after we've parsed our flags.
def _consume_args() -> None:
    sys.argv = sys.argv[:1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
log = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CivRealm cognitive agent")
    p.add_argument("--turns",     type=int, default=None,  help="Max turns to play")
    p.add_argument("--seed",      type=int, default=None,  help="Random seed")
    p.add_argument("--port",      type=int, default=None,  help="Freeciv server port")
    p.add_argument("--games-dir", type=str, default="games", help="Top-level directory for per-game subdirectories")
    p.add_argument("--trace",     type=str, default=None,  help="Override JSONL trace output path (default: <games-dir>/<timestamp>/game.jsonl)")
    p.add_argument("--observe",   action="store_true",     help="Wait for a browser observer before the game starts")
    p.add_argument("--debug",     action="store_true",     help="Set log level to DEBUG")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    _consume_args()   # must happen before any civrealm import

    # ---- Knowledge base -------------------------------------------------
    from kb import KB
    kb = KB().load_dir("knowledge/")
    log.info("Loaded %s", kb)

    # ---- Cognitive system -----------------------------------------------
    from agent.decision import GoalDirectedDecider
    from agent.game_state import GameState
    from agent.goal_context import GoalContext
    from agent.planner import Planner
    from agent.cognitive_system import CognitiveSystem

    game_state = GameState(kb)
    goal       = GoalContext(goal=("maximize", "CityCount"))
    planner    = Planner(game_state)
    system     = CognitiveSystem(
        game_state=game_state,
        kb=kb,
        decider=GoalDirectedDecider(goal_context=goal, planner=planner, seed=args.seed),
        goal_context=goal,
    )
    log.info("Created %s", system)

    # ---- Environment ----------------------------------------------------
    try:
        from civrealm.envs import FreecivBaseEnv
        from civrealm.configs import fc_args
    except ImportError:
        log.error("civrealm is not installed — run: pip install civrealm")
        sys.exit(1)

    # civrealm's import above runs logging.config.dictConfig(), which silently
    # replaces the root logger's handlers with its own FileHandlers (writing to
    # <conda-env>/Lib/logs/<date>_root.log and <date>_<username>.log instead of
    # our stdout/stderr). Re-assert our config so "Turn N", planner/decision
    # logs, etc. actually land in run.log/run.err where we expect them.
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        force=True,
    )

    # Apply our local config.yaml on top of civrealm's package defaults.
    import yaml
    local_config_path = Path("config.yaml")
    if local_config_path.exists():
        with open(local_config_path) as f:
            local_cfg = yaml.safe_load(f)
        for key, value in local_cfg.items():
            if isinstance(value, dict) and isinstance(fc_args.get(key), dict):
                fc_args[key].update(value)
            else:
                fc_args[key] = value
        log.info("Loaded config.yaml (%d top-level keys)", len(local_cfg))
    else:
        log.warning("config.yaml not found — using civrealm package defaults")

    if args.observe:
        fc_args["wait_for_observer"] = True
        log.info("Observer mode enabled — game will wait for a browser to join")

    username = fc_args.get("username", "cogagent")
    port = args.port or fc_args.get("client_port")
    env = FreecivBaseEnv(username=username, client_port=port)

    # ---- Per-game persistence -------------------------------------------
    # Default: a fresh timestamped subdirectory under --games-dir, holding
    # game.jsonl, experiences.jsonl, and summary.json for this run.
    # If --trace is given explicitly, write everything alongside it instead
    # (legacy/ad-hoc usage — no per-game subdirectory is created).
    from agent.tracer import GameTracer
    from agent.persistence import new_game_dir

    if args.trace:
        trace_path = Path(args.trace)
        game_dir = trace_path.parent
        game_dir.mkdir(parents=True, exist_ok=True)
    else:
        game_dir = new_game_dir(args.games_dir)
        trace_path = game_dir / "game.jsonl"

    log.info("Game directory: %s", game_dir)
    log.info("Writing trace to %s", trace_path)

    terminated = truncated = False
    turn_count = 0

    with GameTracer(trace_path) as tracer:
        try:
            obs, info = env.reset()
            reward = None

            # Read the real map wrap flags from the controller (not in obs)
            # and hand them to the planner's oracle, so adjacency/distance
            # fold across the seam correctly.  Best-effort: fall back to the
            # cylinder default if the controller doesn't expose them.
            try:
                from civrealm.freeciv.map import map_const
                map_info = env.civ_controller.map_ctrl.map_info
                wrap_id = int(map_info.get("wrap_id", map_const.TF_WRAPX))
                wrapx = bool(wrap_id & map_const.TF_WRAPX)
                wrapy = bool(wrap_id & map_const.TF_WRAPY)
                game_state.oracle.set_topology(wrapx, wrapy)
                log.info("Map topology: wrapx=%s wrapy=%s (wrap_id=%d)",
                         wrapx, wrapy, wrap_id)
            except Exception as e:
                log.warning("Could not read map wrap flags (%s); "
                            "using cylinder default", e)

            # Optional live map viewer — a pure event-bus subscriber that
            # renders the agent's internal map/regions to an auto-refreshing
            # HTML page.  Error-isolated: if anything about it fails, the
            # game runs unaffected (the agent core never depends on it).
            viewer = None
            try:
                _spatial = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "experiments", "spatial")
                if _spatial not in sys.path:
                    sys.path.insert(0, _spatial)
                from webviewer import WebMapViewer
                viewer = WebMapViewer(str(game_dir),
                                      wrapx=game_state.oracle.wrapx,
                                      wrapy=game_state.oracle.wrapy)
                system.event_bus.subscribe(viewer.on_event)   # viewer self-filters
                log.info("Live map viewer: open %s", viewer.url)
            except Exception as e:
                log.warning("Map viewer unavailable (%s)", e)

            while not (terminated or truncated):
                if viewer is not None:
                    viewer.set_obs(obs)
                action = system.step(obs, info)
                if viewer is not None:
                    viewer.render_if_dirty()

                if system.wm.is_new_turn:
                    turn_count += 1
                    log.info("Turn %d", turn_count)
                    if args.turns is not None and turn_count >= args.turns:
                        log.info("Reached turn limit (%d), stopping.", args.turns)
                        break

                # Log before stepping so we capture what was available and chosen
                tracer.log_step(
                    turn=system.turn,
                    action=action,
                    available_actions=info.get("available_actions", {}),
                    events=system.wm.events,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )

                obs, reward, terminated, truncated, info = env.step(action)

            log.info(
                "Game over — %d turns, %d steps. terminated=%s truncated=%s",
                turn_count, system.step_count, terminated, truncated,
            )

        finally:
            env.close()

    # ---- Persist experience log + summary --------------------------------
    import json as _json

    xp = getattr(system.decider, "experience_buffer", None)
    summary: dict = {
        "goal":       list(goal.goal),
        "turns":      turn_count,
        "steps":      system.step_count,
        "terminated": terminated,
        "truncated":  truncated,
    }
    if xp is not None:
        n = xp.to_jsonl(game_dir / "experiences.jsonl")
        summary["experiences"] = xp.summary_dict()
        log.info("Experience summary: %s", xp.summary())
        log.info("Wrote %d experience record(s) to %s", n, game_dir / "experiences.jsonl")

    with open(game_dir / "summary.json", "w", encoding="utf-8") as f:
        _json.dump(summary, f, indent=2)
    log.info("Wrote summary to %s", game_dir / "summary.json")


if __name__ == "__main__":
    main()
