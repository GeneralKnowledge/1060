"""Results and discoveries: cards from results/catalogue.json, each a measured result (or a negative one) quoted
from a results file in the repository at a fixed rev.

The catalogue is checked (tools/check_results.py) when the source starts: a card whose quote is not in its file, or
whose numbers are not in its quotes, is dropped and reported. Cards are archive material: on screen they say
FROM THE ARCHIVE with the result's date and the file they come from. The director shows them one by one.
"""
from __future__ import annotations

import json
import os
import sys
import time

import events as E
from sources import Source

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import check_results  # noqa: E402


class ResultsSource(Source):
    name = "results"
    interval = 1.0

    def __init__(self, hub, catalogue, repo, card_s=20.0):
        super().__init__(hub)
        cat = json.load(open(catalogue))
        bad = {int(e.split()[1].rstrip(":")) for e in check_results.check(cat, repo)}
        self.cards = [c for i, c in enumerate(cat["cards"]) if i not in bad]
        self.dropped = sorted(bad)
        self.rev = cat["rev"]
        self.card_s = card_s
        self.showing_until = 0.0
        self.i = -1
        self.remaining = 0

    def present(self, n=None):
        """Director: show the next n cards (all by default), one every card_s seconds."""
        if not self.cards:
            return False
        self.remaining = n or len(self.cards)
        self.showing_until = 0.0
        return True

    @property
    def busy(self):
        return self.remaining > 0 or time.time() < self.showing_until

    def poll(self):
        if self.remaining <= 0 or time.time() < self.showing_until:
            return
        self.i = (self.i + 1) % len(self.cards)
        self.remaining -= 1
        self.showing_until = time.time() + self.card_s
        c = self.cards[self.i]
        ref = f"results:{c['file']}@{self.rev}"
        panel = {"kind": "results", "card": {k: c.get(k) for k in ("title", "value", "unit", "compare", "detail",
                                                                     "outcome", "date", "file", "quote")},
                 "index": self.i, "count": len(self.cards), "rev": self.rev,
                 "others": [{"title": x["title"], "value": x["value"], "unit": x["unit"], "outcome": x.get("outcome")}
                            for x in self.cards]}
        self.hub.try_publish(E.make(
            "results", "card", f"From the archive ({c['date']}): {c['title']}, {c['value']} {c['unit']}", ref,
            "result" if c.get("outcome") == "win" else "failed" if c.get("outcome") == "negative" else "info",
            {"panel": panel, "headline": {"kicker": f"RESULTS & DISCOVERIES · FROM THE ARCHIVE · {c['date']}",
                                          "title": c["title"], "subtitle": c["detail"]}},
            archive=True))
