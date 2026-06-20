"""
Event smoke-test: connect to Freeciv, play a few turns, print every event.

Usage:
    python check_events.py [--turns N] [--port P]

N defaults to 5 turns; P defaults to config.yaml client_port (6001).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.WARNING,          # suppress civrealm's own noise
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--turns", type=int, default=50)
    p.add_argument("--port",  type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    # -- apply config.yaml --------------------------------------------------
    try:
        from civrealm.envs import FreecivBaseEnv
        from civrealm.configs import fc_args
    except ImportError:
        sys.exit("civrealm not installed — run: pip install civrealm")

    import yaml
    local_cfg_path = Path(__file__).parent / "config.yaml"
    if local_cfg_path.exists():
        with open(local_cfg_path) as f:
            local_cfg = yaml.safe_load(f)
        for key, value in local_cfg.items():
            if isinstance(value, dict) and isinstance(fc_args.get(key), dict):
                fc_args[key].update(value)
            else:
                fc_args[key] = value

    from agent.perception import perceive
    from agent.events import EventDetector
    from agent.decision import valid_actions
    import random

    rng = random.Random(42)
    detector = EventDetector()
    port = args.port or fc_args.get("client_port", 6001)
    username = fc_args.get("username", "cogagent")

    print(f"Connecting to freeciv-web at localhost:{port} as '{username}' …")
    env = FreecivBaseEnv(username=username, client_port=port)

    # Tallies keyed by event class name
    counts: dict[str, int] = {}

    try:
        obs, info = env.reset()
        prev = None
        turn_count = 0
        step_count = 0
        planned: set[tuple[str, int]] = set()
        cur_turn: int | None = None
        known_city_ids: set = set()   # track city IDs we've seen

        while True:
            curr = perceive(obs, info)
            events = detector.detect(prev, curr)

            # Explicit city-set tracker — catches CityCreated gaps independently
            curr_city_ids = set(curr.obs.get("city", {}).keys())
            appeared = curr_city_ids - known_city_ids
            disappeared = known_city_ids - curr_city_ids
            if appeared:
                print(f"  [city-tracker] cities appeared: {appeared}  step={step_count}")
            if disappeared:
                print(f"  [city-tracker] cities disappeared: {disappeared}  step={step_count}")
            known_city_ids = curr_city_ids

            # ---- print events -----------------------------------------------
            for e in events:
                label = type(e).__name__
                counts[label] = counts.get(label, 0) + 1
                print(f"  [T{curr.turn:>3}] {e}")

            # ---- turn boundary ----------------------------------------------
            if curr.turn != (prev.turn if prev else -1):
                turn_count += 1
                print(f"\n{'='*60}")
                print(f"  TURN {curr.turn}  (game turn #{turn_count})")
                print(f"{'='*60}")
                if turn_count == 1:
                    obs_keys = list(curr.obs.keys())
                    print(f"  [obs keys: {obs_keys}]")
                    for section in ("unit", "city", "tech", "player", "dipl"):
                        n = len(curr.obs.get(section, {}))
                        print(f"  [{section}: {n} entries]")
                planned = set()
                cur_turn = curr.turn
                if turn_count > args.turns:
                    print(f"Reached {args.turns} full turns — stopping.\n")
                    break

            prev = curr

            # ---- pick an action --------------------------------------------
            available = curr.available_actions
            action = None
            for ctrl_type, actors in available.items():
                for actor_id, action_dict in actors.items():
                    if (ctrl_type, actor_id) in planned:
                        continue
                    choices = valid_actions(action_dict)
                    if choices:
                        planned.add((ctrl_type, actor_id))
                        action = (ctrl_type, actor_id, rng.choice(choices))
                        break
                if action:
                    break

            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1

            if terminated or truncated:
                print("Game ended early.")
                break

    finally:
        env.close()

    # ---- summary ------------------------------------------------------------
    total = sum(counts.values())
    print(f"\n{'-'*60}")
    print(f"  SUMMARY -- {total} events over {turn_count} turns, {step_count} steps")
    print(f"{'-'*60}")
    for label, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {n:>5}  {label}")
    print()


if __name__ == "__main__":
    main()
