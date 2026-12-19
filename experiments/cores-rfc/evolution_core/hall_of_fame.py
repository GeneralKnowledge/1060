"""Grow-only Hall of Fame. Entries are never edited or removed; a lab's roles are its
own strings (champion, challenger, generalist, training_best, baseline, ...)."""

from __future__ import annotations

import json
import os
import time


class HallOfFame:
    def __init__(self, path: str):
        self.path = path
        self.entries = json.load(open(path))["entries"] if os.path.exists(path) else []

    def add(self, agent: str, role: str, evidence: dict | None = None, lineage: dict | None = None, note: str = "") -> dict:
        for e in self.entries:
            if e["agent"] == agent and e["role"] == role:
                return e
        e = {"agent": agent, "role": role, "evidence": evidence or {}, "lineage": lineage or {}, "note": note,
             "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seq": len(self.entries)}
        self.entries.append(e)
        tmp = self.path + ".tmp"
        json.dump({"entries": self.entries}, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)
        return e

    def current(self, role: str) -> dict | None:
        """Latest entry with `role` (e.g. the current champion)."""
        xs = [e for e in self.entries if e["role"] == role]
        return xs[-1] if xs else None

    def all(self) -> list[dict]:
        return list(self.entries)
