"""Programme source: what is planned next, from a JSON file a person (or later the scheduler) writes.

  {"items": [{"title": "Bonsai vs Stockfish personalities", "when": "20:00", "note": "chess"}, ...]}

These are plans, not activity: the studio shows them under "COMING UP" and labels them as planned. They never put the
studio on air and never count as progress.
"""
from __future__ import annotations

import json
import os

import events as E
from sources import Source


class ProgrammeSource(Source):
    name = "programme"
    interval = 5.0

    def __init__(self, hub, path):
        super().__init__(hub)
        self.path, self.mtime = path, None

    def poll(self):
        if not os.path.exists(self.path):
            return
        m = os.path.getmtime(self.path)
        if m == self.mtime:
            return
        self.mtime = m
        doc = json.load(open(self.path))
        items = [{"title": E.clip(E.redact(str(i.get("title", ""))), 70), "when": E.clip(str(i.get("when", "")), 20),
                  "note": E.clip(E.redact(str(i.get("note", ""))), 60)} for i in doc.get("items", []) if i.get("title")]
        self.hub.try_publish(E.make("programme", "schedule", f"Programme updated: {len(items)} planned items",
                                    f"programme:{os.path.basename(self.path)}@{int(m)}", "info", {"items": items}))
