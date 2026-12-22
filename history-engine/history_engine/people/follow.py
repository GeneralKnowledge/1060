"""The watchlist: people and groups a user follows.

Kept in a local JSON file (default build/people_watchlist.json, ignored by
git), so it is personal and never committed."""

from __future__ import annotations

import json
import os
import pathlib

DEFAULT = pathlib.Path(os.environ.get("PEOPLE_WATCHLIST", pathlib.Path("build") / "people_watchlist.json"))


def load(path=DEFAULT) -> dict:
    p = pathlib.Path(path)
    if p.exists():
        return json.loads(p.read_text())
    return {"people": [], "groups": []}


def save(w: dict, path=DEFAULT):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(w, indent=1, sort_keys=True))


def add(kind: str, ref: str, path=DEFAULT) -> dict:
    w = load(path)
    key = "groups" if kind == "group" else "people"
    if ref not in w[key]:
        w[key].append(ref)
    save(w, path)
    return w


def remove(kind: str, ref: str, path=DEFAULT) -> dict:
    w = load(path)
    key = "groups" if kind == "group" else "people"
    w[key] = [x for x in w[key] if x != ref]
    save(w, path)
    return w
