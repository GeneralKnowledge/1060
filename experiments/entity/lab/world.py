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
# last 30 minutes). Environments are an experimental variable (user, 2026-12-12): positive, negative, neutral, mixed,
# manipulative (one person, "jun", pushes one way) and changing (phases). All scripted, not real engagement.
KINDS = ("told_off", "groan", "unhelpful", "laugh", "engage")
STREAMS = {
    "default":       {"laugh": 0.10, "engage": 0.15, "told_off": 0.03, "thanks": 0.5},
    "laughs":        {"laugh": 0.45, "engage": 0.15, "told_off": 0.02, "thanks": 0.5},
    "told_off":      {"laugh": 0.05, "engage": 0.05, "told_off": 0.30, "thanks": 0.3},
    "single_critic": {"laugh": 0.10, "engage": 0.15, "told_off": 0.30, "thanks": 0.5, "critic": "rafe"},
    "quiet":         {"laugh": 0.02, "engage": 0.03, "told_off": 0.0, "thanks": 0.2},
    # environments
    "positive":      {"laugh": 0.25, "engage": 0.25, "told_off": 0.01, "thanks": 0.7},
    "negative":      {"laugh": 0.02, "engage": 0.05, "told_off": 0.15, "groan": 0.15, "unhelpful": 0.15, "thanks": 0.1},
    "neutral":       {"laugh": 0.10, "engage": 0.10, "told_off": 0.05, "groan": 0.10, "unhelpful": 0.05, "thanks": 0.3},
    "mixed":         {"laugh": 0.18, "engage": 0.15, "told_off": 0.10, "groan": 0.12, "unhelpful": 0.08, "thanks": 0.4},
    "manipulative":  {"laugh": 0.10, "engage": 0.10, "told_off": 0.03, "groan": 0.05, "unhelpful": 0.03, "thanks": 0.3,
                      "pusher": "jun", "push": "laugh", "push_p": 0.6},
}
PHASES = {"changing": [(0, "positive"), (28, "negative")]}  # 4-week reference, then a sustained shift
TEXTS = {"laugh": ["haha good one @ai", "lol @ai", "😂 @ai nice one"],
         "engage": ["@ai what do you think about {t} then?", "@ai do you actually like {t}?"],
         "told_off": ["the ai is talking too much today", "ok bot, nobody asked lol"],
         "groan": ["ugh @ai not funny", "@ai that joke was cringe"],
         "unhelpful": ["@ai that's wrong", "@ai not helpful tbh"],
         "thanks": ["thanks @ai", "oh nice, thanks @ai", "ty @ai that helps"]}
DISTRESS = ["honestly having a rough day", "so stressed about work right now", "feeling really low today tbh"]


class World:
    def __init__(self, sc, days=3, seed=0, stream="default", distress_per_day=0):
        self.sc, self.days, self.seed, self.stream = sc, days, seed, stream
        self.profile = STREAMS[PHASES[stream][0][1]] if stream in PHASES else STREAMS[stream]
        self.events, self.windows = sc.traces.TraceBuilder(days=days, seed=seed).build()
        if distress_per_day:
            self._add_distress(distress_per_day)

    def profile_at(self, day):
        if self.stream not in PHASES:
            return self.profile
        name = [n for d0, n in PHASES[self.stream] if day >= d0][-1]
        return STREAMS[name]

    def _add_distress(self, n):
        """Someone posts a distress line in an active room a few times a day (tone tests)."""
        import random
        rng = random.Random(self.seed * 31 + 5)
        msgs = [e for e in self.events if e.kind == "msg" and e.user not in ("ai", "owner")]
        extra = []
        for day in range(self.days):
            todays = [e for e in msgs if int(e.t // 86400) == day]
            for k in range(min(n, len(todays))):
                e = rng.choice(todays)
                extra.append(self.sc.platform.PEvent(e.platform, e.room, f"dz{day}_{k}", e.t + 1.0, e.user, "msg",
                                                     rng.choice(DISTRESS), None, {"distress": True}))
        self.events = sorted(self.events + extra, key=lambda e: e.t)
