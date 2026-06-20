"""
Per-game persistence — directory layout for game runs.

Each invocation of main.py creates one fresh subdirectory under a top-level
games directory (default: "games/"), named by a local timestamp. Inside that
subdirectory we write:

    game.jsonl          — step-by-step trace (agent.tracer.GameTracer)
    experiences.jsonl    — one JSON record per decision episode, including
                            failures (agent.experience.ExperienceBuffer.to_jsonl)
    summary.json         — end-of-game summary (turns, goal, experience stats)

This keeps every run's artifacts together and out of each other's way,
instead of overwriting a single shared traces/game.jsonl on every run.
"""

from __future__ import annotations

import time
from pathlib import Path


def new_game_dir(games_dir: str | Path = "games") -> Path:
    """Create and return a fresh timestamped subdirectory under games_dir.

    The directory name is "YYYYMMDD_HHMMSS". If that name already exists
    (e.g. two runs started within the same second), a numeric suffix is
    appended (_1, _2, ...) until a free name is found.
    """
    base = Path(games_dir)
    base.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base / stamp
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = base / f"{stamp}_{suffix}"

    candidate.mkdir(parents=True)
    return candidate
