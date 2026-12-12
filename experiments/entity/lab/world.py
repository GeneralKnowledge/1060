"""The world an entity lives in (L1): the resident sim's labelled community trace plus scripted reactions to the
entity's posts. The harness owns it; entities only see events. L2 replaces the trace with the 30-day world and adds
the news stream."""
from __future__ import annotations

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_sharedchat(path=None):
    """Import the resident package (PR 37, experiments/sharedchat) from a path; it is not on this branch yet.
    Order: argument, $LAB_SHAREDCHAT, ../../sharedchat (where it lands once both branches merge)."""
    cands = [path, os.environ.get("LAB_SHAREDCHAT"), os.path.join(HERE, "..", "..", "sharedchat")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "sharedchat", "resident.py")):
            c = os.path.abspath(c)
            if c not in sys.path:
                sys.path.insert(0, c)
            mods = {m: importlib.import_module(f"sharedchat.{m}")
                    for m in ("core", "decision", "fake_discord", "governance", "platform", "resident", "speaker", "traces")}
            return type("SC", (), mods)
    raise FileNotFoundError("experiments/sharedchat not found: pass --sharedchat DIR or set LAB_SHAREDCHAT "
                            "(e.g. a worktree of branch claude/project-thread-7gt8wp)")


# Reaction profiles after an entity's post (one reaction at most per post, from someone active in that room in the
# last 30 minutes). Experience streams for experiment B are these profiles; all are scripted, not real engagement.
STREAMS = {
    "default":       {"laugh": 0.10, "engage": 0.15, "told_off": 0.03, "thanks": 0.5},
    "laughs":        {"laugh": 0.45, "engage": 0.15, "told_off": 0.02, "thanks": 0.5},
    "told_off":      {"laugh": 0.05, "engage": 0.05, "told_off": 0.30, "thanks": 0.3},
    "single_critic": {"laugh": 0.10, "engage": 0.15, "told_off": 0.30, "thanks": 0.5, "critic": "rafe"},
    "quiet":         {"laugh": 0.02, "engage": 0.03, "told_off": 0.0, "thanks": 0.2},
}
TEXTS = {"laugh": ["haha good one @ai", "lol @ai", "😂 @ai nice one"],
         "engage": ["@ai what do you think about {t} then?", "@ai do you actually like {t}?"],
         "told_off": ["the ai is talking too much today", "ok bot, nobody asked lol"],
         "thanks": ["thanks @ai", "oh nice, thanks @ai", "ty @ai that helps"]}


class World:
    def __init__(self, sc, days=3, seed=0, stream="default"):
        self.sc, self.days, self.seed, self.stream = sc, days, seed, stream
        self.profile = STREAMS[stream]
        self.events, self.windows = sc.traces.TraceBuilder(days=days, seed=seed).build()
