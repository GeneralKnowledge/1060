"""Hall of Fame and the promotion rule.

The Hall of Fame only grows: every champion and every starting style is kept so later
generations can be tested against them. A challenger is promoted only when the lower 95%
bound of its paired generalisation difference against the current champion is above zero,
and it is not significantly worse than the champion on any single held-out table.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "results" / "hall_of_fame.json"


def load(path: Path = PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"champion": "mathematical", "entries": [
        {"agent": "mathematical", "generation": 0, "role": "champion", "note": "E1-A, frozen M1 baseline"}]}


def add(hof: dict, agent: str, generation: int, role: str, note: str = "") -> dict:
    if not any(e["agent"] == agent for e in hof["entries"]):
        hof["entries"].append({"agent": agent, "generation": generation, "role": role, "note": note,
                               "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return hof


def should_promote(gen_row: dict) -> bool:
    """gen_row: a generalisation-board row whose diffs are against the current champion."""
    if gen_row["diff_ci95"][0] <= 0:
        return False
    return all(t["diff_ci95"][1] >= 0 for t in gen_row["tables"].values())


def save(hof: dict, path: Path = PATH) -> None:
    path.write_text(json.dumps(hof, indent=2))
