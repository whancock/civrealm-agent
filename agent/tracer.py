"""
Game tracer — persists a structured log of every step to a JSONL file.

Each line is a self-contained JSON record for one env.step() call:
  {
    "ts":         Unix timestamp,
    "turn":       game turn number,
    "step":       global step counter,
    "action":     [ctrl_type, actor_id, action_name] or null (end-of-turn),
    "available":  {ctrl_type: {actor_id: [valid_action_names]}},
    "reward":     float or null,
    "terminated": bool,
    "truncated":  bool
  }

JSONL is chosen so the file is readable line-by-line even if the process
dies mid-game, and trivially loadable with:

    import json
    records = [json.loads(l) for l in open("traces/game.jsonl")]
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def _summarise_available(available_actions: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Convert available_actions to a plain JSON-serialisable summary.

    Only keeps valid (non-None) action names per actor.
    """
    summary: dict[str, dict[str, list[str]]] = {}
    for ctrl_type, actors in (available_actions or {}).items():
        summary[ctrl_type] = {}
        for actor_id, action_dict in actors.items():
            valid = [name for name, obj in action_dict.items() if obj]
            summary[ctrl_type][str(actor_id)] = valid
    return summary


class GameTracer:
    """Appends one JSONL record per step to *path*.

    Parameters
    ----------
    path:
        File path for the trace. Parent directories are created if needed.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", encoding="utf-8")
        self._step = 0

    # ------------------------------------------------------------------

    def log_step(
        self,
        *,
        turn: int,
        action: tuple | None,
        available_actions: dict[str, Any],
        events: list | None = None,
        reward: float | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        self._step += 1
        record = {
            "ts":         time.time(),
            "turn":       turn,
            "step":       self._step,
            "action":     list(action) if action is not None else None,
            "available":  _summarise_available(available_actions),
            "events":     [type(e).__name__ for e in (events or [])],
            "reward":     float(reward) if reward is not None else None,
            "terminated": bool(terminated),
            "truncated":  bool(truncated),
        }
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "GameTracer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
