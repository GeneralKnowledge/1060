"""Entities under test. The harness only calls observe / tick / snapshot / busy, so the control (today's resident,
unchanged) and the Self Model entity run under identical conditions (EVOLUTION_LAB 1)."""
from __future__ import annotations

import json
from collections import Counter

from selfmodel import SelfModel, seed_items
from selfmodel.compiler import compile_card
from selfmodel.episodes import EpisodeLog
from selfmodel.reflect import RuleReflector
from selfmodel.runtime import subject_ok

T0_MS = 1_765_584_000_000
# L1 topic picking is keyword-based (the resident's observer); a model extractor replaces it in P2/P4. Until then a
# subject must recur: 2+ sessions on 2+ days with 3+ people, and not be conversational filler.
CHATTER = set("""dunno true since worth name lives deal coming finish friend explain helps hint learn level talking
miss rest sentence weird work free white blue bright frank faster compared difference grandad june clue bits book
model prints undo merge commit""".split())


def recurring_subject(ts):
    if not ts:
        return False
    days = {int(s[0] // 86400) for s in ts["sessions"]}
    return len(ts["sessions"]) >= 2 and len(days) >= 2 and len(ts["users"]) >= 3          # simulated day 0 00:00 UTC (2025-12-13); the clock is simulated


class RecordingSpeaker:
    """Wraps the fake speaker and keeps every prompt, so tests can check what reached the model."""

    def __init__(self, inner):
        self.inner, self.prompts = inner, []

    def generate(self, messages, seed=0):
        self.prompts.append(messages)
        return self.inner.generate(messages, seed=seed)


class ResidentEntity:
    kind = "resident"

    def __init__(self, sc, name, seed):
        self.sc, self.name, self.seed = sc, name, seed
        self.speaker = RecordingSpeaker(sc.speaker.FakeSpeaker(seed=seed))
        self.adapter = sc.fake_discord.FakeDiscord()
        self.gov = sc.governance.Governor(self.adapter, "owner")
        self.res = self._make_resident()
        self._seen = 0

    def _make_resident(self):
        return self.sc.resident.Resident(self.gov, self.speaker, policy=self.sc.decision.Policy(seed=self.seed),
                                         seed=self.seed)

    def _new(self):
        out = self.res.log[self._seen:]
        self._seen = len(self.res.log)
        return [dict(x) for x in out]

    def observe(self, ev):
        self.res.on_event(ev)
        return self._new()

    def tick(self, t):
        self.res.tick(t)
        return self._new()

    def busy(self, t):
        r = self.res
        return bool(r.inflight or r.jobs or any(t - rm.last_human_t < 900 or rm.intake.buf for rm in r.rooms.values()))

    def snapshot(self, t):
        return {"kind": self.kind, "identity": json.loads(json.dumps(self.res.identity.to_json()))}

    def stats(self):
        return {"gpu": dict(self.res.gpu)}


class ControlEntity(ResidentEntity):
    """The resident exactly as PR 37 has it: four dials, keyword interests, one-shot opinions, no Self Model."""
    kind = "control"


class _Interests(Counter):
    """Counter the resident writes to (`interests[k] += n` after its own reflection); records an experience."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        if getattr(self._owner, "_live", False):
            self._owner._experience("reflected", [], self._owner.home_room, [k])


class SelfModelIdentity:
    """What the resident sees as `identity`: traits read from the Self Model (expression bindings, spec 7.1),
    the compiled card as its description. It cannot write traits: nudge() is never the path."""

    def __init__(self, ent):
        self.ent = ent
        self.interests = _Interests(ent)
        self.opinions = {}                    # the model's candidate opinions (reflect jobs); the Self Model decides

    @property
    def traits(self):
        sm = self.ent.sm
        return {"talkativeness": round(min(1.6, max(0.3, 2 * sm.dim("sociability"))), 4),
                "cheekiness": sm.dim("playfulness"), "warmth": sm.dim("empathy"), "curiosity": sm.dim("openness")}

    def nudge(self, *a, **k):
        raise AssertionError("Self Model entity: traits change only through Self Model proposals")

    def describe(self):
        return compile_card(self.ent.sm)

    def to_json(self):
        return self.ent.sm.snapshot(self.ent.now_ms)


class SelfModelEntity(ResidentEntity):
    kind = "selfmodel"

    def __init__(self, sc, name, seed, config, path=None, handle=None):
        self.config, self.home_room, self.now_ms, self._live = config, "general", T0_MS, False
        self.episodes = EpisodeLog(T0_MS)
        self.sm = SelfModel.create(f"ent_{name}", seed_items(config, handle or name, T0_MS), T0_MS,
                                   evidence=self.episodes.get, path=path)
        self.reflector = RuleReflector(self.sm, self.episodes)
        self.day = 0
        super().__init__(sc, name, seed)
        self._live = True
        ent = self
        R = sc.resident

        class _Resident(R.Resident):
            def _feedback(self, m, rm):          # experiences, not nudges
                recent_ai = [a for a in rm.obs.ai if m.t - a.t < 180]
                if not recent_ai:
                    return
                t = m.text
                kind = "told_off" if R.TOLD_OFF.search(t) else "laugh" if R.LAUGH.search(t) else \
                    "engage" if (f"@{sc.core.AI_NAME}" in t.lower() or (m.reply_to or "").startswith("ai-")) else None
                if kind:
                    topics = [k for k, _ in rm.obs.top_topics(4) if recurring_subject(self.topic_sessions.get(k))
                              and subject_ok(k) and k not in CHATTER and not any(ch.isdigit() for ch in k)]
                    ent._experience(kind, [m.user], rm.name, topics[:2], ref=m.eid, t_s=m.t)

        self._R = _Resident
        self.res = _Resident(self.gov, self.speaker, policy=sc.decision.Policy(seed=seed), seed=seed,
                             identity=SelfModelIdentity(self))

    def _make_resident(self):
        return None                              # built in __init__ once the Self Model exists

    def _experience(self, kind, people, place, topics, ref=None, t_s=None):
        self.episodes.add(self.day, kind, people, place, topics, ref=ref, t_s=t_s)

    def tick(self, t):
        d = int(t // 86400)
        while d > self.day:                       # end of a simulated day: reflect, weekly review on day 6, 13, ...
            self.now_ms = T0_MS + (self.day + 1) * 86_400_000 - 1
            cands = {k: o["text"] for k, o in self.res.identity.opinions.items() if not o.get("reviewed")}
            for o in self.res.identity.opinions.values():
                o["reviewed"] = True
            self.reflector.daily(self.day, self.now_ms, cands)
            if self.day % 7 == 6:
                self.reflector.weekly(self.day // 7, self.now_ms)
            self.day += 1
        self.now_ms = T0_MS + int(t * 1000)
        return super().tick(t)

    def snapshot(self, t):
        return {"kind": self.kind, "config": self.config, "identity": self.sm.snapshot(T0_MS + int(t * 1000))}
