"""Replay a recorded broadcast (the hub's --record JSONL) with its original spacing, marked as REPLAY on screen.

Each event keeps its original ref and time of origin; the hub gives it a new seq. Gaps longer than `max_gap` seconds
are shortened (said in the README; a replay is a recording, not a live claim).
"""
from __future__ import annotations

import json

from sources import Source


class ReplaySource(Source):
    name = "replay"
    interval = 0.0

    def __init__(self, hub, path, speed=1.0, max_gap=8.0, loop=False):
        super().__init__(hub)
        self.path, self.speed, self.max_gap, self.loop = path, speed, max_gap, loop
        self.done = False
        # never replay the channel's own scaffolding or old sensor readings, only what happened
        self.skip = {"system", "programme", "director", "commentary", "operator"}

    def poll(self):
        if self.done:
            self.stop.wait(3600)
            return
        prev = None
        for line in open(self.path):
            if self.stop.is_set():
                return
            ev = json.loads(line)
            if ev["source"] in self.skip:
                continue
            if prev is not None:
                gap = min(self.max_gap, max(0.0, ev["ts"] - prev)) / self.speed
                self.stop.wait(gap)
            prev = ev["ts"]
            out = {k: ev[k] for k in ("source", "kind", "text", "ref", "level", "data", "at")}
            out["replay"] = True
            self.hub.try_publish(out)
        self.done = not self.loop
