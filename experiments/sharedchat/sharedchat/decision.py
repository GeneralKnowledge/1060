"""3. Social decision engine: two stages, both cheap (no model).

Stage A finds *reasons to consider speaking* (opportunities) from the observer's state.
Stage B scores each opportunity, applies the room's social rules (flow, timing, cooldown, conversational budget,
novelty, confidence) and then rolls a seeded die: even a strong opportunity can be skipped.

Every event gets an explicit decision. Silence is an output, with a reason:
  listen     nothing meaningful arrived (noise, reactions, spam) - state untouched beyond counters
  follow     state updated, no reason to speak (or the die said "stay quiet": reason 'chose_silence')
  defer      a reason exists but the room isn't ready (people are talking, cooldown, burst); kept for later
  answer / contribute / summarise / clarify   the speaker runs
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .core import Event
from .observer import Observer

# Illustrative base chances from the design (not measured settings); `scale` multiplies them for sweeps.
BASE_P = {
    "direct_question": 0.80,
    "summary_request": 0.80,
    "stuck": 0.50,
    "unanswered_group": 0.25,
    "interesting": 0.15,
    "summary_point": 0.10,
    "ordinary": 0.03,
}
DIRECT = {"direct_question", "summary_request"}
BASE_P.update({"commitment": 0.85, "callback": 0.35, "relevance": 0.25, "person": 0.15, "lull": 0.05})   # the day's opportunities (DAY.md)
UNPROMPTED_QUIET = ("ordinary", "interesting", "summary_point", "person", "lull")
ACTION = {"commitment": "commitment", "callback": "callback", "relevance": "share", "person": "share", "lull": "share",
          "direct_question": "answer", "summary_request": "summarise", "stuck": "answer", "unanswered_group": "answer",
          "interesting": "contribute", "summary_point": "summarise", "ordinary": "contribute", "confusion": "clarify",
          "challenge": "challenge"}
BASE_P["confusion"] = 0.30
BASE_P["challenge"] = 0.6      # the challenge pathway already decided it wants to disagree; this is timing


@dataclass
class Opportunity:
    kind: str
    key: str                     # one roll per key: a question id, a topic, a summary point
    target: str | None = None    # message id the contribution is about
    topic: list = field(default_factory=list)
    note: str = ""
    ref: object = None           # the thread / intention behind a day opportunity


@dataclass
class Decision:
    t: float
    action: str
    reason: str
    opp: Opportunity | None = None
    p: float = 0.0
    roll: float | None = None
    factors: dict = field(default_factory=dict)

    @property
    def speaks(self):
        return self.action in ("answer", "contribute", "summarise", "clarify", "callback", "share", "commitment")


@dataclass
class Policy:
    scale: float = 1.0            # multiplies every base chance (the "speaking probability" knob)
    cooldown_s: float = 60.0      # after speaking, no unprompted contribution for this long
    direct_cooldown_s: float = 8.0
    direct_headroom: float = 1.3     # multiplies BASE_P for direct asks; independent of talkativeness
    budget_share: float = 0.12    # soft limit: AI share of the last 40 messages
    pause_s: float = 6.0          # a natural pause: unprompted contributions only after this much quiet
    burst_rate: float = 0.6       # messages/s that counts as rapid-fire
    group_wait_s: float = 40.0
    answer_grace_s: float = 12.0  # let people answer a question first when others are around    # a group question must stay unanswered this long before the AI considers it
    max_calls_per_min: int = 4    # compute guard
    interesting_users: int = 3
    interesting_weight: float = 2.5
    summary_every: int = 80       # human messages since the last summary before a summary point
    seed: int = 0


class DecisionEngine:
    def __init__(self, obs: Observer, policy: Policy | None = None):
        self.obs = obs
        self.pol = policy or Policy()
        self.rng = random.Random(self.pol.seed)
        self.rolled: set[str] = set()         # opportunity keys already decided by the die (no re-rolling)
        self.calls: list[float] = []
        self.busy_until = -1.0                # speaker in flight
        self.stats = {"stage_a": 0, "stage_b": 0, "rolls": 0}
        self.extra = None      # callable(now, paused) -> [Opportunity]: the resident's day (callbacks, intentions)
        self.mood = None       # callable(now) -> quiet|banter|focused|conflict|vulnerable
        self.present = None    # callable(now) -> set of people around (anyone at all, server-wide)
        self.factor = None     # callable(op, now) -> (multiplier, blocking reason or None): sleep, availability, receptivity

    # ------------------------------------------------------------ Stage A
    def opportunities(self, now: float, paused: bool) -> list[Opportunity]:
        o, pol, out = self.obs, self.pol, []
        for q in o.questions:
            if not q.open():
                continue
            if q.summary:
                if q.to_ai or True:   # "what did I miss" is addressed to the room; the AI is the one who keeps notes
                    out.append(Opportunity("summary_request", f"q:{q.eid}", q.eid, q.kw, q.text))
                continue
            if q.to_ai:
                out.append(Opportunity("direct_question", f"q:{q.eid}", q.eid, q.kw, q.text))
            elif len(q.unsure) >= 2 or (q.unsure and q.repeats):
                out.append(Opportunity("stuck", f"q:{q.eid}", q.eid, q.kw, q.text))
            elif paused and now - q.t >= pol.group_wait_s and not q.conversational:
                out.append(Opportunity("unanswered_group", f"q:{q.eid}", q.eid, q.kw, q.text))
        if self.extra:
            out += self.extra(now, paused)
        if not paused:
            return out
        # topic momentum: several people building on the same thing the AI hasn't touched
        for k, w in o.top_topics(4):
            users = [u for u, t in o.topic_users.get(k, {}).items() if now - t < 240]
            if w >= pol.interesting_weight and len(users) >= pol.interesting_users:
                out.append(Opportunity("interesting", f"topic:{k}:{int(now // 600)}", None, [k], k))
                break
        if o.msgs_since_summary >= pol.summary_every and len(o.active_people(now)) >= 3:
            out.append(Opportunity("summary_point", f"sum:{o.human_msgs // pol.summary_every}", None, [], ""))
        if o.top_topics(1) and now - o.last_msg_t < 120:
            k = o.top_topics(1)[0][0]
            out.append(Opportunity("ordinary", f"ord:{k}:{int(now // 300)}", None, [k], k))
        return out

    # ------------------------------------------------------------ Stage B
    def score(self, op: Opportunity, now: float, paused: bool) -> tuple[float, dict, str | None]:
        """(probability, factors, blocking reason). A blocking reason means 'defer', not 'skip'."""
        o, pol = self.obs, self.pol
        direct = op.kind in DIRECT
        f = {"base": BASE_P[op.kind]}
        since_ai = now - o.ai[-1].t if o.ai else 1e9
        if now < self.busy_until:
            return 0.0, f, "speaker_busy"
        self.calls = [t for t in self.calls if now - t < 60]
        if len(self.calls) >= pol.max_calls_per_min:
            return 0.0, f, "compute_guard"
        if since_ai < (pol.direct_cooldown_s if direct else pol.cooldown_s):
            return 0.0, f, "cooldown"
        if not direct and not paused:
            return 0.0, f, "no_pause"
        if op.kind in UNPROMPTED_QUIET and now - o.last_msg_t < 30:
            return 0.0, f, "no_pause"
        if not direct and self.present is not None and not self.present(now):
            return 0.0, f, "nobody_here"
        if self.factor:
            mult, why = self.factor(op, now)
            if why:
                return 0.0, f, why
            f["social"] = mult
        mood = self.mood(now) if self.mood else None
        if not direct and mood == "conflict":
            return 0.0, f, "conflict"
        if not direct and mood == "vulnerable" and op.kind not in ("stuck", "unanswered_group"):
            return 0.0, f, "someone_is_down"
        if op.kind == "direct_question":
            q = next((q for q in o.questions if q.eid == op.target), None)
            others = [u for u in o.active_people(now, 120) if q and u != q.user]
            if q and others and now - q.t < pol.answer_grace_s:
                return 0.0, f, "letting_people_answer"
        if not direct and o.dyad(now):
            return 0.0, f, "people_talking"
        burst = o.rate >= pol.burst_rate
        f["burst"] = (0.5 if direct else 0.03) if burst else 1.0
        share = o.ai_share()
        f["budget"] = max(0.9 if direct else 0.0, 1.0 - share / pol.budget_share) if share else 1.0
        f["novelty"] = 1.0 - (0.0 if op.kind in ("summary_request", "summary_point")
                              else o.ai_said_recently(op.topic, now=now)) if op.topic else 1.0
        f["confidence"] = min(1.0, o.human_msgs / 8.0) if not direct else 1.0
        if op.kind == "stuck":
            q = next((q for q in o.questions if q.eid == op.target), None)
            f["pressure"] = 1.0 + 0.25 * min(2, (len(q.unsure) - 2) + q.repeats) if q else 1.0
        # talkativeness (scale) shapes unprompted speech only. A direct ask gets a fixed headroom instead, the same
        # for every personality and for an ignored resident, so room factors don't push it below the 0.8 floor
        p = f["base"] * (pol.direct_headroom if direct else pol.scale)
        for k, v in f.items():
            if k != "base":
                p *= v
        return min(0.98, p), f, None

    def decide_ops(self, ops, now) -> Decision | None:
        """Stage B for opportunities found outside the room's own event flow (server-level initiative checks)."""
        for op in ops:
            if op.key in self.rolled:
                continue
            p, f, block = self.score(op, now, paused=True)
            if block:
                continue
            self.rolled.add(op.key)
            roll = self.rng.random()
            self.stats["rolls"] += 1
            if roll < p:
                self.calls.append(now)
                return Decision(now, ACTION[op.kind], op.kind, op, p, roll, f)
            return Decision(now, "follow", "chose_silence", op, p, roll, f)
        return None

    def decide(self, ev: Event) -> Decision:
        now, o = ev.t, self.obs
        # a natural pause is relative to the room's own rhythm: 2.5x its usual gap, at least pause_s
        paused = now - o.last_msg_t >= max(self.pol.pause_s, 2.5 * o.gap_ewma)
        meaningful = [m for m in ev.messages if m.labels.get("_intake") == "ok"]
        ops = self.opportunities(now, paused)
        self.stats["stage_a"] += 1
        fresh = [op for op in ops if op.key not in self.rolled]
        if not fresh:
            if not ev.tick and not meaningful:
                return Decision(now, "listen", "noise" if ev.messages else "dropped_only")
            return Decision(now, "follow", "no_reason")
        # strongest first: direct asks, then stuck groups, then the rest
        fresh.sort(key=lambda op: -BASE_P[op.kind])
        deferred = None
        for op in fresh:
            self.stats["stage_b"] += 1
            p, f, block = self.score(op, now, paused)
            if block:
                deferred = deferred or Decision(now, "defer", block, op, 0.0, None, f)
                continue
            self.rolled.add(op.key)
            roll = self.rng.random()
            self.stats["rolls"] += 1
            if roll < p:
                self.calls.append(now)
                return Decision(now, ACTION[op.kind], op.kind, op, p, roll, f)
            # the die said no: that's a decision, not a failure; this opportunity is closed
            last = Decision(now, "follow", "chose_silence", op, p, roll, f)
            if op.kind in DIRECT:
                return last
        return deferred or Decision(now, "follow", "chose_silence")
