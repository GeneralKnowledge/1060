"""Entities under test. The harness only calls observe / tick / snapshot / busy, so the control (today's resident,
unchanged) and the Self Model entity run under identical conditions (EVOLUTION_LAB 1)."""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from selfmodel import policy as P

from selfmodel import SelfModel, seed_items
from selfmodel.compiler import compile_card
from selfmodel.dims import DIMENSIONS
from selfmodel.episodes import EpisodeLog
from selfmodel.reflect import RuleReflector
from selfmodel.runtime import subject_ok

T0_MS = 1_765_584_000_000
GROAN = re.compile(r"\b(groan|ugh|not funny|cringe)\b", re.I)
UNHELPFUL = re.compile(r"\b(not helpful|unhelpful|that'?s wrong|didn'?t help)\b", re.I)
THANKS = re.compile(r"\b(thanks|thank you|ty)\b", re.I)
# The resident's states. PR 37 before the day baseline: awake / quiet / asleep; from c19ce09 (DAY.md, D1): active /
# resting / sleeping, learned from the community's activity curve. Both are accepted so the L1 reference still runs.
STATE_FACTOR = {"active": 1.0, "resting": 0.6, "sleeping": 0.25, "awake": 1.0, "quiet": 0.6, "asleep": 0.25}
ACTIVE_STATES = ("active", "awake")


def room_mood_of(res, room, now):
    """D1 room mood (quiet / banter / focused / conflict / vulnerable) when the resident has the day baseline."""
    try:
        from sharedchat.day import room_mood
    except ImportError:
        return None
    rm = res.rooms.get(room)
    return room_mood(rm.intake.archive, now) if rm else None


def context_with_mood(recent, mood, help_thread=False):
    """Tone context for the empathy / playfulness pathway: the room's mood (D1) first, then the L1.5 text check.
    vulnerable -> distress (support or plain), conflict -> moderation (plain). "focused" (a question in the air) is
    not a help thread: humour stays eligible there, at the playfulness pathway's rate."""
    if mood == "vulnerable":
        return "distress"
    return P.context_of(recent, moderation=(mood == "conflict"), help_thread=help_thread)


TONE_TEXT = {"support": "Someone here is having a hard time: be kind and supportive, no jokes.",
             "joke": "The mood is light: a little humour fits if it comes naturally.",
             "plain": "Keep it straightforward."}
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

    def generate(self, messages, seed=0, **kw):            # newer residents pass extra keywords (e.g. tag)
        self.prompts.append(messages)
        return self.inner.generate(messages, seed=seed, **kw)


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
        # L1.5: talkativeness is no longer the speaking knob (ChannelEngine reads the dimensions directly), and
        # curiosity is 0 so the resident's own initiative roll never fires (_initiatives below replaces it).
        return {"talkativeness": round(min(1.6, max(0.3, 2 * sm.dim("sociability"))), 4),
                "cheekiness": sm.dim("playfulness"), "warmth": sm.dim("empathy"),
                "curiosity": 0.0}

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
                kind = "told_off" if R.TOLD_OFF.search(t) else "groan" if GROAN.search(t) else \
                    "unhelpful" if UNHELPFUL.search(t) else "laugh" if R.LAUGH.search(t) else \
                    "thanks" if THANKS.search(t) else "engage" if (m.reply_to or "").startswith("ai-") else None
                # engagement = someone responding to something it posted. A plain @mention is a request (a new
                # question), not feedback on its behaviour: counting it pushed sociability up in every world (L1.5).
                if kind:
                    topics = [k for k, _ in rm.obs.top_topics(4) if recurring_subject(self.topic_sessions.get(k))
                              and subject_ok(k) and k not in CHATTER and not any(ch.isdigit() for ch in k)]
                    ent._experience(kind, [m.user], rm.name, topics[:2], ref=m.eid, t_s=m.t)

            def _scale(self, now):           # the state factor only; ChannelEngine applies the personality per channel
                return STATE_FACTOR[self.mode(now)]

            def room(self, name):
                fresh = name not in self.rooms
                rm = super().room(name)
                if fresh:                        # keep the engine (and the day's hooks on it); change only its scoring
                    rm.engine.__class__ = ChannelEngine
                return rm

            def prompt(self, j, now):
                msgs = super().prompt(j, now)
                if j.kind in R.TASK and "tone" not in j.meta:
                    rm = self.rooms.get(j.room)
                    recent = [m.text for m in (rm.intake.archive if rm else []) if not m.is_ai and now - m.t < 600][-8:]
                    d = j.decision
                    ctx = context_with_mood(recent, room_mood_of(self, j.room, now),
                                            help_thread=bool(d and d.opp and d.opp.kind in ("stuck", "unanswered_group")))
                    j.meta["context"], j.meta["tone"] = ctx, P.tone(ent.dims(), ctx, ent.tone_rng)
                if j.meta.get("tone"):
                    msgs[-1]["content"] = TONE_TEXT[j.meta["tone"]] + "\n" + msgs[-1]["content"]
                return msgs

            def _log(self, j, now, outcome, text="", pid=None):
                super()._log(j, now, outcome, text, pid)
                self.log[-1]["state"] = self.mode(now)          # D1: active / resting / sleeping when it acted
                self.log[-1]["held"] = bool(j.meta.get("held"))
                if j.meta.get("tone"):
                    self.log[-1]["tone"], self.log[-1]["context"] = j.meta["tone"], j.meta["context"]

            def _initiatives(self, now):
                """Resident's agency, with its 'start a conversation' step replaced by the personality pathway:
                one roll per quiet period with p = policy.initiative_p (sociability, openness); the place must have
                been quiet for policy.initiative_quiet_hours (caution). The resident's own roll never fires here
                (curiosity trait 0)."""
                super()._initiatives(now)
                if now % 600 or self.mode(now) not in ACTIVE_STATES or now - self.last_initiative_t <= 20 * 3600 or not self.rooms:
                    return
                day_baseline = hasattr(self, "presence")
                if day_baseline and not self.presence.present(now):
                    return                       # D1: nobody around, nobody to start a conversation with
                d = ent.dims()
                # quiet: the whole server before the day baseline; with D1, the home room (people may be around,
                # talking elsewhere: that's who it would be talking to)
                last = self.room(self.home).last_human_t if day_baseline else \
                    max(rm.last_human_t for rm in self.rooms.values())
                fresh = [(k, o) for k, o in self.identity.opinions.items() if not o.get("shared")]
                if now - last < P.initiative_quiet_hours(d) * 3600 or not fresh or last in ent.quiet_rolled:
                    return
                ent.quiet_rolled.add(last)
                if ent.init_rng.random() < P.initiative_p(d):
                    self._enqueue(R.Job(1, now, self.home, "initiate", topic=fresh[0][0]))
                    self.last_initiative_t = now

        class ChannelEngine(sc.decision.DecisionEngine):
            """Sociability binding: direct questions (responsiveness) vs joining in (participation) get separate
            scales (policy.channel_scales). pol.scale arrives as the mood factor from _scale."""

            def score(self, op, now, paused):
                mood = self.pol.scale
                self.pol.scale = P.channel_scales(ent.dims(), mood)[P.channel(op.kind)]
                try:
                    return super().score(op, now, paused)
                finally:
                    self.pol.scale = mood

        self._R = _Resident
        self.tone_rng = random.Random(seed * 7 + 202)
        self.init_rng, self.quiet_rolled = random.Random(seed * 7 + 303), set()
        self.res = _Resident(self.gov, self.speaker, policy=sc.decision.Policy(seed=seed), seed=seed,
                             identity=SelfModelIdentity(self))

    def dims(self):
        return {k: self.sm.dim(k) for k in DIMENSIONS}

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
