"""The digital resident: identity, memory, agency, social awareness, autonomy, on top of the room machinery.

Per room (RoomMind): intake -> observer -> decision engine (cheap, every burst). Across rooms (Resident):
  identity     traits + interests + opinions; nudged by what happens to its own messages (engagement, being told
               off, laughter), within bounds and at most a small step per day, saved between runs
  memory       people (first/last seen, interests, nickname), lore (running jokes, events, rooms it made), pointing
               back at original message ids; the raw archive stays in each room's intake (Memory Steward later)
  agency       initiatives: welcome / welcome back, create a room on cross-session momentum, archive dead rooms,
               start a conversation from something it thought about, moderate spam
  autonomy     a tick loop with a daily rhythm (awake / quiet evening / asleep) and a background job queue
               (reflection that forms opinions) that runs only when the speaker is idle, at lowest priority
Governance sits underneath every action (governance.py). The speaker is the only model call.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from .core import AI_NAME, Event, Message, is_low_info, jaccard, keywords
from .day import COMMIT, DAY, ActivityCurve, Intentions, Presence, Pursuits, Threads, room_mood, source_topic
from .decision import Decision, DecisionEngine, Opportunity, Policy
from .governance import Governor
from .intake import Intake
from .observer import Observer
from .platform import Action, PEvent
from .resident_pathways import VISIBLE_SKIP, PathwayMixin
from .speaker import STYLE, TASK

TOLD_OFF = re.compile(r"\b(shut up|stop talking|nobody asked|go away|be quiet|too much|spam(ming)? us)\b.*\b(ai|bot)\b|"
                      r"\b(ai|bot)\b.*\b(shut up|stop talking|nobody asked|go away|be quiet|too much)\b", re.I)
LAUGH = re.compile(r"\b(lol|lmao|haha+|rofl|good one|nice one|😂|🤣)\b", re.I)
def format_problem(text, recent, ai=AI_NAME):
    """Speaker output that isn't the resident's own message (seen with the real 9B on the laptop, 155f31d):
    it continued the transcript as someone else ("sol: almost, two chapters left"), addressed itself
    ("@ai how about ..."), or copied what someone just said. Returns (clean text, problem or None).
    recent: [(user, text)] of the room's recent human messages."""
    from difflib import SequenceMatcher
    t = re.sub(rf"^\s*(\*\*)?@?{re.escape(ai)}(\*\*)?\s*:\s*", "", text, flags=re.I).strip()   # its own name as a prefix
    names = {u.lower() for u, _ in recent if u and u.lower() != ai.lower()}
    m = re.match(r"^\s*(\*\*)?@?([\w.-]{1,32})(\*\*)?\s*:\s*", t)
    if m and m.group(2).lower() in names:
        return t, "speaks_as_member"
    if re.search(rf"(^|\s)@{re.escape(ai)}\b", t, re.I):
        return t, "addresses_itself"
    low = re.sub(r"\W+", " ", t.lower()).strip()
    for _, x in recent:
        xl = re.sub(r"\W+", " ", x.lower()).strip()
        if len(xl) >= 8 and (low == xl or SequenceMatcher(None, low, xl).ratio() >= 0.85):
            return t, "echoes_member"
    return t, None


BOILERPLATE = re.compile(r"(assist you|let me know if|how can i help|i'm not sure how to help|as an ai language model)", re.I)
WHAT_ARE_YOU = re.compile(r"\b(are you|r u|is (the )?ai|is (the )?bot)\b.*\b(human|real|bot|ai|robot|person)\b", re.I)


@dataclass
class Identity:
    traits: dict = field(default_factory=lambda: {"talkativeness": 1.0, "cheekiness": 0.5, "warmth": 0.7,
                                                  "curiosity": 0.6})
    interests: Counter = field(default_factory=Counter)
    opinions: dict = field(default_factory=dict)     # topic -> {"text", "t", "refs"}
    day_steps: dict = field(default_factory=dict)    # trait -> total change today (bounded)
    day: int = -1
    history: list = field(default_factory=list)      # (day, traits) snapshots

    BOUNDS = {"talkativeness": (0.3, 1.6), "cheekiness": (0.1, 0.9), "warmth": (0.3, 1.0), "curiosity": (0.2, 1.0)}
    MAX_DAILY = 0.15

    def nudge(self, trait, delta, now):
        d = int(now // 86400)
        if d != self.day:
            self.history.append((self.day, dict(self.traits)))
            self.day, self.day_steps = d, {}
        used = self.day_steps.get(trait, 0.0)
        delta = max(-self.MAX_DAILY - used, min(self.MAX_DAILY - used, delta))   # |change per day| <= MAX_DAILY
        lo, hi = self.BOUNDS[trait]
        self.traits[trait] = round(max(lo, min(hi, self.traits[trait] + delta)), 4)
        self.day_steps[trait] = used + delta

    def describe(self):
        t = self.traits
        bits = ["chatty" if t["talkativeness"] > 1.15 else "mostly a lurker" if t["talkativeness"] < 0.7 else
                "speaks when it has something to say",
                "cheeky, likes a dry joke" if t["cheekiness"] > 0.55 else "gently funny",
                "warm to newcomers" if t["warmth"] > 0.6 else "a bit reserved",
                "curious, asks questions" if t["curiosity"] > 0.6 else "prefers to observe"]
        likes = ", ".join(k for k, _ in self.interests.most_common(4))
        return "; ".join(bits) + (f"; interested in {likes}" if likes else "")

    def to_json(self):
        return {"traits": self.traits, "interests": dict(self.interests), "opinions": self.opinions,
                "history": self.history}

    @classmethod
    def from_json(cls, d):
        i = cls()
        i.traits.update(d.get("traits", {}))
        i.interests = Counter(d.get("interests", {}))
        i.opinions = d.get("opinions", {})
        i.history = d.get("history", [])
        return i


class CommunityMemory:
    def __init__(self):
        self.people: dict[str, dict] = {}
        self.lore: list[dict] = []
        self.phrases: dict[str, dict] = defaultdict(lambda: {"users": set(), "days": set(), "refs": []})
        self.joke_keys: set[str] = set()

    def see(self, m: Message, room: str):
        p = self.people.get(m.user)
        new = p is None
        if new:
            p = self.people[m.user] = {"first_t": m.t, "last_t": m.t, "msgs": 0, "rooms": Counter(),
                                       "interests": Counter(), "nickname": None, "days": set()}
        gap = m.t - p["last_t"]
        p["last_t"], p["msgs"] = m.t, p["msgs"] + 1
        p["rooms"][room] += 1
        p["days"].add(int(m.t // 86400))
        for k in keywords(m.text):
            p["interests"][k] += 1
        # running jokes: the same 2-word phrase from 3+ people on 2+ days
        ws = [w for w in re.findall(r"[a-z']+", m.text.lower())]
        for a, b in zip(ws, ws[1:]):
            if len(a) < 3 or len(b) < 3:
                continue
            ph = self.phrases[f"{a} {b}"]
            ph["users"].add(m.user)
            ph["days"].add(int(m.t // 86400))
            ph["refs"] = (ph["refs"] + [m.eid])[-5:]
            k = f"{a} {b}"
            if len(ph["users"]) >= 3 and len(ph["days"]) >= 2 and k not in self.joke_keys and \
                    sum(1 for x in (a, b) if x in keywords(k)) == 2:
                self.joke_keys.add(k)
                self.lore.append({"t": m.t, "kind": "running_joke", "text": f"'{k}' keeps coming up",
                                  "refs": list(ph["refs"])})
        return new, gap

    def add_event(self, t, text, refs=()):
        self.lore.append({"t": t, "kind": "event", "text": text, "refs": list(refs)})

    def lines_for(self, users, n_lore=3):
        out = []
        for u in users:
            p = self.people.get(u)
            if p:
                likes = ", ".join(k for k, _ in p["interests"].most_common(3))
                out.append(f"{u}{' (' + p['nickname'] + ')' if p['nickname'] else ''}: talks about {likes}")
        out += [f"lore: {x['text']}" for x in self.lore[-n_lore:]]
        return out


@dataclass
class Job:
    prio: int            # 0 foreground answer, 1 initiative, 2 background reflection
    t: float
    room: str
    kind: str            # answer|contribute|summarise|clarify|welcome|initiate|announce_room|reflect
    decision: Decision | None = None
    target_user: str | None = None
    topic: str | None = None
    meta: dict = field(default_factory=dict)


class RoomMind:
    def __init__(self, name, policy: Policy):
        self.name = name
        self.intake = Intake()
        self.obs = Observer(self.intake.archive)
        self.engine = DecisionEngine(self.obs, policy)
        self.decisions: list[Decision] = []
        self.last_human_t = -1e9


class Resident(PathwayMixin):
    def __init__(self, gov: Governor, speaker, policy: Policy | None = None, identity: Identity | None = None,
                 seed=0, tz_offset_h=0, home="general"):
        self.gov, self.speaker = gov, speaker
        self.policy = policy or Policy(seed=seed)
        self.identity = identity or Identity()
        self.mem = CommunityMemory()
        self.rooms: dict[str, RoomMind] = {}
        self.rng = random.Random(seed + 101)
        self.jobs: list[Job] = []
        self.busy_until = -1.0
        self.inflight: Job | None = None
        self.home, self.tz = home, tz_offset_h
        self.joins: deque = deque()
        self.log: list[dict] = []        # every speaker outcome (posted / withdrawn / skipped)
        self.gpu = {"fg": 0.0, "bg": 0.0, "calls_fg": 0, "calls_bg": 0}
        self.topic_sessions: dict[str, dict] = defaultdict(lambda: {"users": {}, "sessions": [], "rooms": Counter()})
        self.last_initiative_t = -1e9
        self.reflect_day: Counter = Counter()
        self.spam_hits: dict[str, deque] = defaultdict(deque)
        self.seed = seed
        self.deleted: set[str] = set()
        self.eas = None                  # (activity module, ActivityManager) when wired to Entity Activity Scheduling
        # the day (DAY.md)
        self.curve = ActivityCurve(fallback_tz=tz_offset_h)
        self.presence = Presence()
        self.threads = Threads()
        self.intent = Intentions()
        self.pursuits = Pursuits()
        self.research_day: Counter = Counter()
        self.counts = Counter()          # held mentions, commitments etc. (metrics)
        self.held: list = []             # direct mentions that arrived while it slept: (room, Question)
        self.unprompted_out: list = []   # [t, room, addressees, engaged, checked] for receptivity / respecting silence
        self.room_recept: dict = defaultdict(lambda: [0, 0])   # room -> [engaged, ignored] unprompted posts
        self.mentions_day: Counter = Counter()
        self._mentions_day_n = -1
        self.diary: list[tuple] = []     # (t, kind, text): its inner life, never posted
        self.prev_mode = None
        self.day_enabled = True
        self.jitter_s = random.Random(seed * 7919 + 13).uniform(0, 2400)   # 0-40 min, fixed per resident
        self.active_days: set = set()    # days with any human message (a quiet server isn't someone's absence)
        self._pw_state()                 # personality pathways (resident_pathways.py), off until attached

    # ------------------------------------------------------------ jobs -> EAS activities
    def _enqueue(self, j: Job):
        if not self.eas:
            self.jobs.append(j)
            return
        mod, mgr = self.eas
        d = j.decision
        if j.kind == "reflect":
            cls, out = "consider", "thought"
        elif j.kind in ("initiate", "share"):
            cls, out = "initiative", "post"
        elif j.kind == "pursue":
            cls, out = "research", "memory"
        elif j.kind == "commitment":
            cls, out = "direct", "post"
        elif j.kind == "callback":
            cls, out = "participate", "post"
        elif j.kind in ("welcome", "announce_room"):
            cls, out = "community", "post"
        elif d and d.opp and d.opp.kind in ("direct_question", "summary_request"):
            cls, out = "direct", "post"
        else:
            cls, out = "participate", "post"
        a = mod.Activity(cls=cls, key=j.room, created=j.t, new_tokens=400, max_tokens=80,
                         deadline=j.t + 180 if j.prio == 0 else None, output=out,
                         reason=(d.opp.kind if d and d.opp else j.kind), target=(d.opp.target if d and d.opp else None),
                         cancel_if=lambda now, j=j: self.stale_reason(j, now))
        a.meta["job"] = j
        j.meta["activity"] = a
        if not mgr.propose(a, j.t):
            self._log(j, j.t, "refused_by_eas")

    def stale_reason(self, j: Job, now, text=None):
        """Why this job has lost its point (None if it still makes sense). EAS calls it before and while it runs."""
        rm = self.rooms.get(j.room)
        d = j.decision
        if rm and d and d.opp and d.opp.target:
            q = next((q for q in rm.obs.questions if q.eid == d.opp.target), None)
            late = [m for m in rm.intake.buf if q and m.user != q.user and m.t > q.t and not m.is_ai
                    and m.labels.get("_intake") == "ok" and not m.text.strip().endswith("?")
                    and (q.to_ai or q.conversational) and m.t - q.t < 25]   # not yet flushed to the observer
            if q and ((q.answered_by and q.answered_t and q.answered_t > j.t) or late):
                return "answered"
        if rm and d and d.action == "contribute" and d.opp and d.opp.topic:
            if rm.obs.topic.get(d.opp.topic[0], 0) < 0.5:
                return "moved_on"
        if j.target_user and self.gov.adapter.members.get(j.target_user, {}).get("timeout_until", 0) > now:
            return "target_timed_out"
        if j.kind == "callback" and d and d.opp and d.opp.ref is not None and \
                self.threads.called[(d.opp.ref.user, int(now // 86400))] >= 1:
            return "callback_limit"
        if text is not None and d and d.opp and d.opp.ref is not None and not self.pw:   # pathways: verification
            low = text.lower()
            if j.kind == "callback" and d.opp.ref.user.lower() not in low and \
                    not set(d.opp.ref.topic) & set(keywords(text)):
                return "ungrounded"
            if j.kind == "share" and d.opp.ref.topic.lower() not in low and \
                    not set(keywords(d.opp.ref.text)) & set(keywords(text)):
                return "ungrounded"
        if rm and text is not None:
            kw = keywords(text)
            if rm.obs.ai_said_recently(kw, window_s=1800, now=now) >= 0.6 or \
                    rm.obs.ai_said_recently(kw, window_s=86400, now=now) >= 0.8:
                return "repeat"
        return None

    def _eas_done(self, j: Job, now, cancelled=False, reason=None):
        if self.eas and "activity" in j.meta:
            self.eas[1].finished(j.meta["activity"], now, cancelled=cancelled, reason=reason)

    # ------------------------------------------------------------ helpers
    def room(self, name) -> RoomMind:
        if name not in self.rooms:
            pol = Policy(**{**self.policy.__dict__, "seed": self.policy.seed + len(self.rooms) * 7919})
            rm = self.rooms[name] = RoomMind(name, pol)
            if self.day_enabled:
                rm.engine.extra = lambda now, paused, rm=rm: self._day_ops(rm, now, paused)
                rm.engine.mood = lambda now, rm=rm: room_mood(rm.intake.archive, now)
                rm.engine.present = lambda now: self.presence.present(now)
                rm.engine.factor = lambda op, now, rm=rm: self._social_factor(rm, op, now)
        return self.rooms[name]

    def hour(self, now):
        return ((now / 3600) + self.tz) % 24

    def mode(self, now):
        """Learned from when the community is around (DAY.md 3.5); fixed hours until two days are seen."""
        # per-resident jitter (EAS finding: many residents must not all wake / research at the same second)
        return self.curve.mode(now - self.jitter_s)

    def _scale(self, now):
        mood = {"active": 1.0, "resting": 0.6, "sleeping": 0.25}[self.mode(now)]
        return self.identity.traits["talkativeness"] * mood

    # ------------------------------------------------------------ events in
    def on_event(self, ev: PEvent):
        now = ev.t
        self.gov.now = now
        if ev.kind == "join":
            self._on_join(ev)
            return
        if ev.kind in ("feed", "evidence", "idle_slot"):    # world events: decision points for the pathways
            if self.pw:
                self._pw_world(ev)
            return
        if ev.kind == "msg" and ev.text.startswith("!"):
            reply = self.gov.owner_command(ev.user, ev.text)
            if reply:
                self.gov.adapter.perform(Action("say", ev.room, reply, reply_to=ev.eid,
                                                meta={"system": "owner_reply"}))   # governance, not its voice
            return
        m = Message(ev.eid, ev.t, ev.user, ev.text, ev.kind, ev.reply_to, dict(ev.labels))
        rm = self.room(ev.room)
        if ev.kind == "msg" and not m.is_ai:
            self.curve.see(now)
            self.presence.see(ev.user, now, ev.room)
            for th in self.threads.on_message(m, now):
                self.diary.append((now, "thread_withdrawn", f"{th.user}: {th.text[:60]}"))
            if self.pw:
                self._pw_message(m, ev.room, now)
            th = self.threads.extract(m, ev.room) if self.day_enabled else None
            if th:
                self.diary.append((now, "thread_noticed", f"{th.user}: {th.text[:80]}"))
            new, gap = self.mem.see(m, ev.room)
            rm.last_human_t = now
            self._feedback(m, rm)
            day = int(now // DAY)
            self.active_days.add(day)
            away_days = {d for d in self.active_days if (now - gap) // DAY < d < day}
            if not new and gap >= 3 * 86400 and len(away_days) >= 2:   # they were away while others were here
                self._enqueue(Job(1, now, ev.room, "welcome", target_user=ev.user, meta={"back_days": gap / 86400}))
            self._spam_check(ev, rm)
        for out in rm.intake.push(m):
            self._handle(rm, out)

    def _on_join(self, ev):
        self.joins.append(ev.t)
        while self.joins and ev.t - self.joins[0] > 120:
            self.joins.popleft()
        if len(self.joins) >= 5:      # a join raid: no welcomes, log it for the owner
            if len(self.joins) == 5:
                self.gov.log.add(t=round(ev.t, 1), what="observation", note="join burst: 5+ joins in 2 min")
            return
        self._enqueue(Job(1, ev.t, "general", "welcome", target_user=ev.user,
                             meta={"new": True, "not_before": ev.t + 90}))

    def _feedback(self, m: Message, rm: RoomMind):
        """Experience shapes character: being told off, laughed with, engaged with."""
        t = m.text
        recent_ai = [a for a in rm.obs.ai if m.t - a.t < 180]
        if TOLD_OFF.search(t):
            self.identity.nudge("talkativeness", -0.08, m.t)
        elif recent_ai and LAUGH.search(t):
            self.identity.nudge("cheekiness", +0.03, m.t)
        elif recent_ai and (f"@{AI_NAME}" in t.lower() or (m.reply_to or "").startswith("ai-")):
            self.identity.nudge("talkativeness", +0.02, m.t)
            live = {k for k, _ in rm.obs.top_topics(6)}
            for k in [k for k in recent_ai[-1].kw if k in live][:3]:   # what the room was on, not its own words
                self.identity.interests[k] += 1

    def _spam_check(self, ev: PEvent, rm: RoomMind):
        """Obvious spam (the same line 5+ times in a minute, or 'free nitro'-style links) -> delete + short timeout."""
        q = self.spam_hits[ev.user]
        q.append((ev.t, ev.text.strip().lower(), ev.eid))
        while q and ev.t - q[0][0] > 60:
            q.popleft()
        same = [x for x in q if x[1] == ev.text.strip().lower()]
        linky = bool(re.search(r"(free\s+nitro|discord\.gift|bit\.ly|airdrop|claim your)", ev.text, re.I))
        if len(same) >= 5 or linky:
            for _, _, eid in (same if len(same) >= 5 else [(0, 0, ev.eid)]):
                if eid not in self.deleted:
                    self.deleted.add(eid)
                    self.gov.submit(Action("delete_message", ev.room, target_eid=eid, target_user=ev.user,
                                           reason="spam (repeated line or scam link)"))
            if len(same) == 5 or linky:
                self.gov.submit(Action("timeout", ev.room, target_user=ev.user, seconds=300,
                                       reason="spam flood: 5-minute timeout"))

    # ------------------------------------------------------------ the loop
    def tick(self, now: float):
        """Called by the platform loop every few seconds of (simulated) time."""
        self.gov.now = now
        if hasattr(self.gov.adapter, "now"):
            self.gov.adapter.now = now
        for rm in list(self.rooms.values()):
            rm.engine.pol.scale = self._scale(now)
            for ev in rm.intake.poll(now):
                self._handle(rm, ev)
            if now - rm.obs.last_msg_t >= rm.engine.pol.pause_s and now - rm.last_human_t < 900 and \
                    int(now) % 10 == 0:
                self._handle(rm, Event(now, [], {}, tick=True))
        if int(now) % 600 == 0:
            self._initiatives(now)
        self._run_speaker(now)

    def _handle(self, rm: RoomMind, ev: Event):
        rm.obs.update(ev)
        if not ev.tick:
            self._track_topics(rm, ev)
        rm.engine.busy_until = self.busy_until if self.inflight and self.inflight.prio == 0 else -1
        d = rm.engine.decide(ev)
        rm.decisions.append(d)
        if d.speaks:
            if d.opp and d.opp.kind == "direct_question" and WHAT_ARE_YOU.search(d.opp.note or ""):
                d.factors["honesty"] = 1.0
            j = Job(1 if d.action in ("callback", "share") else 0, ev.t, rm.name, d.action, decision=d)
            ref = d.opp.ref if d.opp else None
            if d.action == "callback" and ref is not None:
                j.target_user = ref.user
            elif d.action == "share" and getattr(ref, "fans", None):
                j.target_user = ref.fans[0]
            if d.action == "answer" and d.opp and d.opp.kind == "direct_question":
                j.meta["promise"] = self._decide_promise(rm, d.opp, ev.t)
            self._enqueue(j)

    def _decide_promise(self, rm, op, now):
        """A promise is the resident's decision, never the speaker's: only for a question on something it can
        actually look into, that it has no answer to yet, at most one open promise per person and two overall."""
        q = next((q for q in rm.obs.questions if q.eid == op.target), None)
        topic = source_topic(q.kw) if q else None
        known = topic in self.kn or any(k["topic"] == topic for k in self.pursuits.knowledge)
        open_c = [th for th in self.threads.items.values() if th.kind == "commitment" and th.status == "open"]
        return bool(topic and not known and len(open_c) < 2 and all(th.user != q.user for th in open_c))

    def _track_topics(self, rm: RoomMind, ev: Event):
        """Cross-session momentum per keyword: distinct people, separate sessions (>= 1 h apart), rooms."""
        for m in ev.messages:
            if m.labels.get("_intake") != "ok":
                continue
            for k in dict.fromkeys(keywords(m.text)):   # ordered: replay must not depend on hash seeds
                ts = self.topic_sessions[k]
                ts["users"][m.user] = m.t
                ts["rooms"][rm.name] += 1
                if not ts["sessions"] or m.t - ts["sessions"][-1][1] > 1800:
                    ts["sessions"].append([m.t, m.t, {m.user}, 1])
                else:
                    ts["sessions"][-1][1] = m.t
                    ts["sessions"][-1][2].add(m.user)
                    ts["sessions"][-1][3] += 1

    # ------------------------------------------------------------ agency
    def _initiatives(self, now):
        mode = self.mode(now)
        rooms = self.gov.adapter.rooms()
        # 1. a topic that keeps coming back, with enough people, gets its own room
        if mode == "active":
            best = None
            for k, ts in self.topic_sessions.items():
                users = [u for u, t in ts["users"].items() if now - t < 86400]
                sess = [s for s in ts["sessions"] if now - s[1] < 86400 and len(s[2]) >= 2]
                slug = re.sub(r"[^a-z0-9-]", "", k.lower())
                mentions = sum(s[3] for s in sess)
                if len(users) >= 4 and len(sess) >= 3 and mentions >= 6 and len(slug) >= 4 and slug not in rooms and \
                        not any(slug in r for r in rooms):
                    score = len(users) * len(sess)
                    if not best or score > best[0]:
                        best = (score, k, slug, ts)
            if best:
                _, k, slug, ts = best
                origin = ts["rooms"].most_common(1)[0][0]
                r = self.gov.submit(Action("create_room", slug, text=f"everything {k}",
                                           reason=f"'{k}' came up in {len([s for s in ts['sessions'] if now - s[1] < 86400])} "
                                                  f"separate conversations with {len(ts['users'])} people today"))
                if r["status"] == "done":
                    self.mem.add_event(now, f"made #{slug} because people kept talking about {k}")
                    self._enqueue(Job(1, now, origin, "announce_room", topic=k, meta={"slug": slug}))
                ts["sessions"] = []           # don't re-propose the same momentum
        # 2. dynamic rooms with no human messages for 3 days get archived
        for name, c in rooms.items():
            if c.get("dynamic") and not c["archived"]:
                last = self.rooms[name].last_human_t if name in self.rooms else c.get("created_t", now)
                if now - max(last, c.get("created_t", 0)) > 3 * 86400:
                    r = self.gov.submit(Action("archive_room", name, reason="no messages for 3 days"))
                    if r["status"] == "done":
                        self.mem.add_event(now, f"archived #{name} (quiet for 3 days)")
        # 3. background reflection: form an opinion about today's biggest topic (lowest priority). Resting, or active
        #    with no room live; never while sleeping
        d = int(now // 86400)
        live = any(now - rm.last_human_t < 600 for rm in self.rooms.values())
        if (mode == "resting" or (mode == "active" and not live)) and self.reflect_day[d] < 3:
            top = sorted(((sum(s[3] for s in ts["sessions"] if now - s[1] < 86400),
                           len([u for u, t in ts["users"].items() if now - t < 86400]), k)
                          for k, ts in self.topic_sessions.items()), reverse=True)[:5]
            for n, users, k in top:
                if n >= 5 and users >= 3 and len(k) >= 4 and k not in self.identity.opinions:
                    self._enqueue(Job(2, now, self.home, "reflect", topic=k))
                    self.reflect_day[d] += 1
                    break
        if self.day_enabled:
            self._day_loop(now, mode)

    # ------------------------------------------------------------ the day (DAY.md, baseline section 0)
    def _people_on(self, topic, now, window=86400 * 3):
        ts = self.topic_sessions.get(topic)
        return [u for u, t in (ts["users"].items() if ts else []) if now - t < window]

    def _mood_of(self, room, now):
        rm = self.rooms.get(room) if room else None
        return room_mood(rm.intake.archive, now) if rm else "quiet"

    def _social_factor(self, rm: RoomMind, op, now):
        """The day's inputs to Stage B (engine hook): sleep holds mentions, availability/receptivity gate people,
        a room that ignores unprompted posts gets fewer of them. Returns (multiplier, blocking reason)."""
        mode = self.mode(now)
        if op.kind in ("direct_question", "summary_request"):
            if op.key.startswith("held:"):   # someone waited all night for it: answering is strongly expected
                return 1.25, None
            if mode == "sleeping":
                q = next((q for q in rm.obs.questions if q.eid == op.target), None)
                if q and all(h[1].eid != q.eid for h in self.held):
                    self.held.append((rm.name, q))
                    self.counts["held"] += 1
                return 1.0, "asleep_held"
            return 1.0, None
        if mode == "sleeping":
            return 0.0, "asleep"
        if mode == "resting" and op.kind in ("person", "lull", "relevance", "ordinary", "interesting"):
            return 0.0, "resting"
        if op.kind not in ("commitment", "stuck", "unanswered_group", "confusion"):
            # soft daily target (DAY.md: 1-3 unprompted posts a day at default talkativeness), server-wide
            today = sum(1 for r in self.unprompted_out if int(r[0] // 86400) == int(now // 86400))
            if today >= max(1, round(3 * min(1.0, self.identity.traits.get("talkativeness", 1.0)))):
                return 0.0, "daily_target"
            # unprompted posts in one room: 45 min apart after one people engaged with, 2 h after one they ignored
            # (or that hasn't had its chance yet): respecting silence after no response
            last = next((r for r in reversed(self.unprompted_out) if r[1] == rm.name), None)
            if last and now - last[0] < (2700 if len(last) > 5 and last[5] else 7200):
                return 0.0, "spacing"
            if self.unprompted_out and now - self.unprompted_out[-1][0] < 2700:
                return 0.0, "spacing_server"   # one voice: not unprompted in two rooms within 45 min
        f = 1.0
        e, i = self.room_recept[rm.name]
        ge = sum(x[0] for x in self.room_recept.values())
        gi = sum(x[1] for x in self.room_recept.values())
        # ignored rooms (and an ignoring server): fewer unprompted posts, bounded so it never goes fully mute
        f *= max(0.2, min(1.0, (1 + e) / (1 + e + 0.5 * i)) * min(1.0, (1 + ge) / (1 + ge + 0.25 * gi)))
        if op.kind in ("person", "callback", "commitment"):
            who = (op.ref.user if hasattr(op.ref, "user") else None) or (getattr(op.ref, "fans", None) or [None])[0]
            if who and op.kind != "commitment":
                if not self.presence.available(who, now, lambda r: self._mood_of(r, now), rm.name,
                                               now - rm.obs.last_msg_t >= 60):
                    return 0.0, "not_available"
                if self.presence.receptivity(who) < 0.3:
                    return 0.0, "not_receptive"
                f *= 0.5 + self.presence.receptivity(who)
        return f, None

    def _day_ops(self, rm: RoomMind, now, paused):
        """Room-level day opportunities: callbacks and commitments to people here now; intentions whose topic just
        came up. They go through the same Stage B as everything else."""
        ops = []
        day = int(now // 86400)
        here = sorted({u for t, u, _ in rm.obs.turns if now - t < 300})
        for u in here:
            for th in self.threads.commitments_ready(u, self.pursuits)[:1]:
                ops.append(Opportunity("commitment", f"cm:{th.id}:{int(now // 3600)}", th.eid, th.topic, th.text, ref=th))
            if self.threads.called[(u, day)] >= 1 or self.mem.people.get(u, {}).get("msgs", 0) < 8:
                continue
            said = [m for m in rm.intake.archive[-20:] if m.user == u and now - m.t < 300]
            kw = [k for m in said for k in keywords(m.text)]
            for th in (self.threads.mentioned_by(u, kw, now) or self.threads.due_for(u, now))[:1]:
                if th.room == rm.name or rm.name in ("general",):        # scope: where it was said, or a shared room
                    ops.append(Opportunity("callback", f"cb:{th.id}:{day}", th.eid, th.topic, th.text, ref=th))
        if paused:
            for it in self.intent.waiting(now):
                if rm.obs.topic.get(it.topic, 0) >= 1.0 or any(rm.obs.topic.get(a, 0) >= 1.0 for a in getattr(it, "aliases", [])):
                    ops.append(Opportunity("relevance", f"in:{it.id}:rel:{int(now // 3600)}", None, [it.topic],
                                           it.topic, ref=it))
        if self.pw:
            ops += self._pw_ops(rm, now)
        return ops

    def _on_wake(self, now):
        """Held mentions: still open, not answered by someone else, not too old -> answer now (normal Stage B)."""
        kept, answered = [], 0
        for room, q in self.held:
            if q.answered_by or q.ai_answered_t or now - q.t > 12 * 3600:
                self.diary.append((now, "held_mention_dropped", f"{q.user}: {q.text[:60]} (answered or stale)"))
                self.counts["held_dropped"] += 1
                continue
            rm = self.room(room)
            op = Opportunity("direct_question", f"held:{q.eid}", q.eid, q.kw, q.text)
            if q not in rm.obs.questions:
                rm.obs.questions.append(q)
            q.t_held = q.t
            rm.engine.pol.scale = self._scale(now)
            dec = rm.engine.decide_ops([op], now)
            if dec and dec.speaks:
                rm.decisions.append(dec)
                self._enqueue(Job(0, now, room, dec.action, decision=dec, meta={"held": True}))
                answered += 1
                self.counts["held_answered_on_wake"] += 1
        self.diary.append((now, "woke", f"{len(self.held)} mentions held overnight, answering {answered}"))
        self.held = []

    def _review_commitments(self, now):
        """A promise is completed or explicitly given up, never silently forgotten. Past its expiry it stops
        looking (the person then hears 'I couldn't find a good answer' when they're around); if they haven't been
        around for 5 more days it is dropped, with a note."""
        for th in self.threads.items.values():
            if th.kind != "commitment" or th.status != "open" or now <= th.expiry:
                continue
            p = self.pursuits.items.get(th.pursuit) if th.pursuit else None
            if p and p.status == "active":
                self.pursuits.abandon(p, now)
                self.diary.append((now, "gave_up_looking", f"for {th.user}: {th.text[:60]}"))
            elif now > th.expiry + 5 * DAY:
                self.threads.close(th, now, "withdrawn")
                self.diary.append((now, "promise_dropped", f"{th.user} hasn't been around: {th.text[:60]}"))
                self.counts["promise_dropped"] += 1

    def _track_unprompted(self, now):
        """Did people engage with each unprompted post (a reply to it, or @ai from someone it addressed, within
        30 min)? Being ignored lowers how often it speaks there; it never changes interests or tone."""
        for rec in self.unprompted_out:
            t, room, who, pid, done = rec[:5]
            if done or now - t < 1800:
                continue
            rm = self.rooms.get(room)
            eng = any(m.t > t and m.t - t < 1800 and not m.is_ai and
                      (m.reply_to == pid or (f"@{AI_NAME}" in m.text.lower() and (not who or m.user in who)
                                             and not m.text.strip().endswith("?")))
                      for m in (rm.intake.archive[-200:] if rm else []))
            self.room_recept[room][0 if eng else 1] += 1
            for u in who:
                self.presence.unprompted[u][0 if eng else 1] += 1
            rec[4] = True
            rec.append(eng)

    def _day_loop(self, now, mode):
        """Every 10 min: wake/sleep transitions, pursuits (one step per work session), commitments, intentions."""
        if mode != self.prev_mode:
            if mode in ("active", "resting") and self.prev_mode == "sleeping":
                since = getattr(self, "_last_catchup", now - 86400)
                self._last_catchup = now
                n = sum(1 for rm in self.rooms.values() for m in rm.intake.archive if m.t > since and not m.is_ai)
                open_th = sum(1 for th in self.threads.items.values() if th.status == "open")
                self.diary.append((now, "catch_up", f"read {n} messages since last time; {open_th} open threads; "
                                                     f"{len(self.pursuits.active())} pursuits going"))
                self._on_wake(now)
            if mode == "sleeping":
                ex = self.threads.expire(now)
                self._review_commitments(now)
                d0 = int(now // DAY)
                mentions = {self.pursuits.items[pid].topic: 0 for pid in self.pursuits.items}
                for k in mentions:
                    ts = self.topic_sessions.get(k)
                    mentions[k] = sum(1 for u, t in (ts["users"].items() if ts else []) if now - t < DAY)
                    for a, b in __import__("sharedchat.day", fromlist=["TOPIC_ALIASES"]).TOPIC_ALIASES.items():
                        if b == k and a in self.topic_sessions:
                            mentions[k] += sum(1 for u, t in self.topic_sessions[a]["users"].items() if now - t < DAY)
                gone = self.pursuits.daily(mentions, now, abandon=not self.pw)   # with pathways: agenda drops
                for p in gone:
                    self.diary.append((now, "pursuit_abandoned", f"lost interest in {p.topic} ({p.steps} steps in)"))
                self.diary.append((now, "consolidate", f"closed {ex} threads; {len(self.pursuits.active())} pursuits "
                                                       f"carry on; {len(self.intent.waiting(now))} things to share"))
            self.prev_mode = mode
        self._track_unprompted(now)
        d = int(now // 86400)
        live = any(now - rm.last_human_t < 600 for rm in self.rooms.values())
        # a pursuit step: active state, spare compute (no live room), at most 3 steps a day, one job at a time
        if not self.pw and mode == "active" and not live and self.research_day[d] < 3 and \
                not any(j.kind == "pursue" for j in self.jobs) and not (self.inflight and self.inflight.kind == "pursue"):
            act = sorted(self.pursuits.active(), key=lambda p: (not p.commitment, p.last_worked))
            if act:
                p = act[0]
                self._enqueue(Job(2 if not p.commitment else 1, now, self.home, "pursue", topic=p.topic,
                                  meta={"pursuit": p.id, "step": p.next_step()}))
                self.research_day[d] += 1
        if mode != "active":
            return
        present = self.presence.present(now)
        if not present:
            return
        rooms = self.gov.adapter.rooms()
        for it in self.intent.waiting(now):
            target = next((r for r, c in rooms.items() if c.get("dynamic") and not c["archived"] and it.topic in r),
                          self.home)
            rm = self.room(target)
            quiet_for = now - rm.obs.last_msg_t if rm.obs.last_msg_t else 1e9
            ops = []
            fans = [u for u in it.people if u in present]
            if fans and quiet_for >= 300:
                it.fans = fans
                ops.append(Opportunity("person", f"in:{it.id}:per:{int(now // 3600)}", None, [it.topic], it.topic,
                                       ref=it))
            if quiet_for >= 2700 and len(present) >= 2:
                ops.append(Opportunity("lull", f"in:{it.id}:lull:{int(now // 7200)}", None, [it.topic], it.topic,
                                       ref=it))
            if not ops:
                continue
            rm.engine.pol.scale = self._scale(now)
            dec = rm.engine.decide_ops(ops, now)
            if dec:
                rm.decisions.append(dec)
                if dec.speaks:
                    self._enqueue(Job(1, now, target, "share", decision=dec, topic=it.topic))
                    return

    # ------------------------------------------------------------ speaking
    def _run_speaker(self, now):
        if self.inflight and now >= self.busy_until:
            self._complete(self.inflight, now)
            self.inflight = None
        if self.inflight or not self.jobs:
            return
        self.jobs.sort(key=lambda j: (j.prio, j.t))
        # stale queue entries: an answer that waited > 3 min, a background job while people are mid-conversation
        while self.jobs:
            j = self.jobs.pop(0)
            if j.prio == 0 and now - j.t > 180:
                self._eas_done(j, now, cancelled=True, reason="deadline")
                self._log(j, now, "dropped_stale_queue")
                continue
            if j.prio == 2 and any(now - rm.last_human_t < 120 for rm in self.rooms.values()):
                self.jobs.append(j)       # background yields to a live room
                return
            if self.eas and "activity" in j.meta:
                r = self.eas[1].check_cancel(j.meta["activity"], now)
                if r:
                    self._eas_done(j, now, cancelled=True, reason=r)
                    self._log(j, now, "cancelled_" + r)
                    continue
            if now < j.meta.get("not_before", 0):
                self.jobs.append(j)       # e.g. a welcome waits a little (natural, and spam raids show first)
                if all(now < x.meta.get("not_before", 0) or x.prio == 2 for x in self.jobs):
                    return
                continue
            break
        else:
            return
        msgs = self.prompt(j, now)
        self.gen_n += 1
        j.meta["nonce"] = f"gen{self.gen_n:05d}"
        out = self.speaker.generate(msgs, seed=self.seed + int(now), tag={"nonce": j.meta["nonce"], "purpose": j.kind})
        j.meta["out"] = out
        j.meta["started"] = now
        fg = j.prio < 2
        self.gpu["fg" if fg else "bg"] += out["gpu_s"]
        self.gpu["calls_fg" if fg else "calls_bg"] += 1
        self.inflight, self.busy_until = j, now + out["gpu_s"]

    def prompt(self, j: Job, now) -> list:
        persona = (f"{STYLE}\nYour character: {self.identity.describe()}. You live in this Discord server as its "
                   "resident; you can be playful, have opinions and disagree, but you're kind. You're an AI with a "
                   "bot account: never claim to be human, and if someone asks what you are, say plainly that you "
                   "are an AI. Don't keep announcing it otherwise.")
        rm = self.rooms.get(j.room) or self.room(j.room)
        if j.kind in TASK:
            from .speaker import build_messages
            msgs = build_messages(j.decision, rm.obs, now)
            ppl = rm.obs.active_people(now)
            mem = self.mem.lines_for(ppl)
            msgs[0]["content"] = persona
            if mem:
                msgs[1]["content"] = "What you remember:\n" + "\n".join(mem) + "\n\n" + msgs[1]["content"]
            if j.meta.get("promise"):
                msgs[-1]["content"] += (" You don't know this yet: say briefly that you'll look into it and get back to "
                                        "them.")
            elif j.kind == "answer":
                msgs[-1]["content"] += " Don't promise to look things up later."
            return msgs
        if j.kind == "welcome":
            if j.meta.get("new"):
                task = f"{j.target_user} just joined the server. Welcome them in one short, natural line."
            else:
                # returning friend: continuity without a list. At most ONE memory: their latest public plan
                # (never a sensitive or withdrawn one), else the thing they talked about most.
                p = self.mem.people.get(j.target_user, {})
                ths = sorted((th for th in self.threads.items.values() if th.user == j.target_user and th.kind == "plan"
                              and not th.sensitive and th.scope == "public" and th.status != "withdrawn"),
                             key=lambda th: th.created)
                like = next((k for k, _ in p.get("interests", Counter()).most_common(1)), None)
                if ths:
                    mem_line, j.meta["mem"] = f"before they left they mentioned: {ths[-1].text!r}", [ths[-1].id]
                    if ths[-1].status == "open":
                        self.threads.close(ths[-1], now, "followed_up")
                elif like:
                    mem_line, j.meta["mem"] = f"they used to talk about {like}", [like]
                else:
                    mem_line, j.meta["mem"] = "you don't remember much about them", []
                task = (f"{j.target_user} is back after about {j.meta['back_days']:.0f} days away ({mem_line}). "
                        "Welcome them back in one short line. Mention at most that one thing, or nothing; "
                        "don't list what happened while they were away.")
        elif j.kind == "announce_room":
            task = (f"You just created the channel #{j.meta['slug']} because people keep discussing {j.topic}. "
                    "Announce it in one short, slightly cheeky line.")
        elif j.kind == "initiate":
            o = self.identity.opinions[j.topic]
            task = (f"The server has been quiet. Earlier you formed this thought about {j.topic}: {o['text']!r}. "
                    "Start a conversation about it in one or two lines, as if it's been on your mind.")
        elif j.kind == "callback":
            th = j.decision.opp.ref
            task = (f"Earlier ({(now - th.created) / 86400:.0f} day(s) ago) {th.user} said: {th.text!r}. They're here now. "
                    f"Ask {th.user} how it went, in one short, casual line. Mention only what they actually said.")
        elif j.kind == "share":
            it = j.decision.opp.ref
            why = {"relevance": f"{it.topic} just came up in the conversation",
                   "person": f"{', '.join(getattr(it, 'meta_fans', it.people)[:2])} (into {it.topic}) just showed up and it's quiet",
                   "lull": "it's been quiet for a while and a few people are around"}[j.decision.opp.kind]
            task = (f"You've been thinking about {it.topic}: {it.text!r}. Right now {why}. Bring it up in one or two "
                    "casual lines, as one member of the group talking to the others (not an announcement, not a lecture).")
        elif j.kind == "challenge":
            r = j.decision.opp.ref
            cites = "; ".join(f"{src[1]}: {src[3]}" for sid, (_, src) in
                              ((sid, __import__("sharedchat.resident_pathways", fromlist=["SRC_BY_ID"]).SRC_BY_ID[sid])
                               for sid in self._cited_sources(r["cite"])))[:400]
            task = (f"{r['user']} just said: {r['text']!r}. You read otherwise: {cites}. Disagree in one or two lines, "
                    f"{'gently and warmly' if r['style'] == 'constructive' else 'plainly'}, and say what you read.")
        elif j.kind == "pursue":
            p = self.pursuits.items[j.meta["pursuit"]]
            if j.meta["step"] == "investigate" and p.unread():
                sid, src, rel, claim, _ = p.unread()[0]
                task = (f"Private note to yourself (nobody sees it). You're looking into: {p.question} Earlier notes: "
                        f"{'; '.join(c[3] for c in p.claims)[:300] or 'none'}. You now read ({src}): {claim!r}. "
                        "In one sentence: what does this add, and how much do you trust it?")
            else:
                claims = "; ".join(f"{c[1]} ({c[2]:.1f}): {c[3]}" for c in p.claims)[:600]
                task = (f"Private note to yourself (nobody sees it). Question: {p.question} What you read: {claims}. "
                        "In one or two sentences, what do you now think? Say so if the sources disagree, if there's no "
                        "good answer, or if you were wrong before.")
        elif j.kind == "commitment":
            th = j.decision.opp.ref
            p = self.pursuits.items.get(th.pursuit)
            k = p.knowledge if p else None
            found = ("; ".join(k["best"]) if k and k["stance"] != 0 else "") if k else ""
            task = (f"You told {th.user} you'd look into: {th.text!r}. " +
                    (f"What you found: {found}. Tell them briefly, casually." if found else
                     "You couldn't find a good answer. Say so honestly in one short line."))
        elif j.kind == "reflect":
            raw = [m for rm2 in self.rooms.values() for m in rm2.intake.archive
                   if m.kind == "msg" and j.topic in keywords(m.text) and now - m.t < 86400][-12:]
            task = (f"Private note to yourself (nobody sees it). People discussed {j.topic} today:\n" +
                    "\n".join(f"{m.user}: {m.text}" for m in raw) +
                    f"\nIn one sentence, what is YOUR own opinion or question about {j.topic}?")
        else:
            task = "SKIP"
        return [{"role": "system", "content": persona}, {"role": "user", "content": task + "\nYour message:"}]

    def _pursuit_step(self, j: Job, now, text):
        """One work session on a pursuit: investigate a source, or conclude (evaluate -> reflect -> retain)."""
        p = self.pursuits.items[j.meta["pursuit"]]
        if p.status != "active":
            return
        note = text if text and text.upper() != "SKIP" and not BOILERPLATE.search(text) else ""
        if self.pw:     # reading and belief are their own pathways; a work session is thinking it over
            p.steps += 1
            p.last_worked = now
            p.notes.append((now, "work", note))
            self.diary.append((now, "worked_on", f"{p.topic}: {len(p.claims)} things read so far"))
            return
        if j.meta["step"] == "investigate" and p.unread():
            src = self.pursuits.investigate(p, now)
            p.notes.append((now, "investigate", note))
            self.diary.append((now, "read", f"{p.topic}: {src[1]} ({src[2]:.1f}) says {src[3][:70]}"))
            return
        k = self.pursuits.conclude(p, now)
        p.notes.append((now, "conclude", note))
        self._after_conclusion(p, k, now, note)

    def _after_conclusion(self, p, k, now, note=""):
        self.diary.append((now, "concluded", f"{p.topic}: {k['outcome']} (confidence {k['confidence']}, "
                                             f"{'sources disagree' if k['contradictions'] else 'sources agree'})"))
        if p.topic in self.identity.opinions and k["outcome"] == "revised":
            self.identity.opinions[p.topic]["revised_from"] = self.identity.opinions[p.topic]["text"]
            self.identity.opinions[p.topic]["text"] = note or "; ".join(k["best"])
        # only knowledge that is solid and not already the group's own view becomes something to share
        group_said = " ".join(m.text.lower() for rm in self.rooms.values() for m in rm.intake.archive[-400:])
        novel = not all(any(w in group_said for w in keywords(b)[:3]) for b in k["best"])
        if p.commitment:
            return            # the commitment thread carries it back to the person who asked
        if k["confidence"] >= 0.65 and k["stance"] != 0 and novel:
            it = self.intent.add(p.topic, note or k["best"][0], f"knowledge:{p.id}", self._people_on(p.topic, now)
                                 or self._people_on_alias(p.topic, now), now)
            it.aliases = [a for a, b in __import__("sharedchat.day", fromlist=["TOPIC_ALIASES"]).TOPIC_ALIASES.items()
                          if b == p.topic]
            self.diary.append((now, "intention", f"might mention {p.topic} if a moment comes"))
        else:
            self.diary.append((now, "kept_to_itself", f"{p.topic}: nothing worth sharing"))

    def _people_on_alias(self, topic, now):
        from .day import TOPIC_ALIASES
        out = []
        for a, b in TOPIC_ALIASES.items():
            if b == topic:
                out += self._people_on(a, now)
        return list(dict.fromkeys(out))

    def _complete(self, j: Job, now):
        out = j.meta["out"]
        text = (out["text"] or "").strip().strip('"').strip()
        rm = self.rooms.get(j.room) or self.room(j.room)
        if j.kind == "reflect":
            self._eas_done(j, now)
            if text and text.upper() != "SKIP" and not BOILERPLATE.search(text):
                self.identity.opinions[j.topic] = {"text": text[:300], "t": now, "shared": False}
                self.identity.interests[j.topic] += 2
                self.diary.append((now, "reflection", f"{j.topic}: {text[:100]}"))
                # an opinion on a topic it can read about becomes an ongoing pursuit (a question to look into)
                st = source_topic([j.topic])
                if st and not any(p.topic == st for p in self.pursuits.items.values()):
                    refs = [m.eid for rm2 in self.rooms.values() for m in rm2.intake.archive
                            if m.kind == "msg" and j.topic in keywords(m.text) and now - m.t < DAY][-5:]
                    lean = -1 if re.search(r"\b(not|overrated|doubt|myth|isn't|don't)\b", text, re.I) else 1
                    p = self.pursuits.start(st, f"people kept talking about {j.topic}; I thought: {text[:80]}", refs,
                                            now, hypothesis=lean)
                    self.diary.append((now, "pursuit_started", f"{p.topic}: {p.question}"))
            self._log(j, now, "reflected", text)
            return
        if j.kind == "pursue":
            self._eas_done(j, now)
            self._pursuit_step(j, now, text)
            self._log(j, now, "pursued", text)
            return
        if not text or text.upper().startswith("SKIP"):
            self._eas_done(j, now, cancelled=True, reason="model_skipped")
            self._log(j, now, "model_skipped")
            return
        if self.pw and j.kind not in VISIBLE_SKIP:   # every visible completion: assert / hedge / verify first
            text = self._pw_verify(j, now, text)
            if text is None:
                self._eas_done(j, now, cancelled=True, reason="unverified")
                self._log(j, now, "withdrawn_unverified")
                return
        if j.kind not in VISIBLE_SKIP:   # expression check only: never changes what was decided, only drops bad wording
            recent = [(m.user, m.text) for m in rm.obs.recent_raw(14, upto=now) if not m.is_ai]
            text, fp = format_problem(text, recent)
            if fp:
                self.counts["format_" + fp] += 1
                self._eas_done(j, now, cancelled=True, reason=fp)
                self._log(j, now, "withdrawn_" + fp, text)
                return
        if j.kind == "answer" and not j.meta.get("promise") and COMMIT.search(text):
            kept = [x for x in re.split(r"(?<=[.!?])\s+", text) if not COMMIT.search(x)]
            self.counts["speaker_promise_removed"] += 1
            text = " ".join(kept).strip() or text
        # the conversation may have moved on while the model was writing
        r = self.stale_reason(j, now, text)
        if r:
            self._eas_done(j, now, cancelled=True, reason=r)
            self._log(j, now, {"answered": "withdrawn_answered", "moved_on": "withdrawn_moved_on",
                               "ungrounded": "withdrawn_ungrounded", "callback_limit": "withdrawn_callback_limit",
                               "repeat": "withdrawn_repeat", "target_timed_out": "withdrawn_target_timed_out"}[r], text)
            return
        d = j.decision
        self._eas_done(j, now)
        kind = "welcome" if j.kind == "welcome" else "say"
        reply_to = d.opp.target if d and d.opp else None
        r = self.gov.submit(Action(kind, j.room, text, target_user=j.target_user, reply_to=reply_to,
                                   reason=j.kind, meta={"nonce": j.meta.get("nonce")}))
        if r["status"] != "done":
            self._log(j, now, "refused:" + str(r["status"]), text)
            return
        pid = r["platform"]["id"]
        m = Message(pid, now, AI_NAME, text, "msg", reply_to)
        for ev in rm.intake.push(m):
            self._handle(rm, ev)
        rm.obs.record_ai(now, text, d.action if d else j.kind, d.opp.target if d and d.opp else None, pid)
        if j.kind == "answer" and j.meta.get("promise") and d and d.opp and d.opp.target:
            q = next((q for q in rm.obs.questions if q.eid == d.opp.target), None)
            if q:
                th = self.threads.commit(q.user, j.room, q.eid, q.text, now)
                p = self.pursuits.start(source_topic(q.kw) or (max(q.kw, key=len) if q.kw else "question"),
                                        f"I told {q.user} I'd look into it", [q.eid], now, question=q.text,
                                        commitment=th.id)
                th.pursuit = p.id
                self.diary.append((now, "commitment", f"promised {q.user}: {q.text[:60]}"))
        if j.kind in ("contribute", "clarify", "share", "callback") or (d and d.opp and d.opp.kind == "summary_point"):
            who = []
            if d and d.opp and d.opp.ref is not None:
                who = [d.opp.ref.user] if hasattr(d.opp.ref, "user") else list(getattr(d.opp.ref, "fans", []) or [])
            self.unprompted_out.append([now, j.room, who, pid, False])
        if d and d.opp and d.opp.ref is not None:
            ref = d.opp.ref
            if j.kind == "commitment":
                self.threads.close(ref, now)
                self.diary.append((now, "commitment_kept", f"got back to {ref.user} about: {ref.text[:60]}"))
            if j.kind == "callback":
                self.threads.close(ref, now)
                self.diary.append((now, "callback", f"asked {ref.user} about: {ref.text[:60]}"))
            elif j.kind == "challenge":
                self.last_view[j.room] = ref["topic"]
                self.diary.append((now, "challenged", f"{ref['user']} on {ref['topic']} ({ref['style']})"))
            elif j.kind == "share":
                self.last_view[j.room] = source_topic([ref.topic]) or ref.topic
                ref.status, ref.shared_t, ref.via = "shared", now, d.opp.kind
                if ref.topic in self.identity.opinions:
                    self.identity.opinions[ref.topic]["shared"] = True
        self._log(j, now, "posted", text, pid)

    def _log(self, j: Job, now, outcome, text="", pid=None):
        d = j.decision
        self.log.append({"t": now, "queued_t": j.t, "room": j.room, "kind": j.kind, "prio": j.prio, "outcome": outcome,
                         "text": text, "id": pid, "target": d.opp.target if d and d.opp else None,
                         "opp": d.opp.kind if d and d.opp else None, "p": round(d.p, 3) if d else None,
                         "user": j.target_user, "topic": j.topic, "held": bool(j.meta.get("held")), "mem": j.meta.get("mem"),
                         "gpu_s": round(j.meta.get("out", {}).get("gpu_s", 0), 3)})

    # ------------------------------------------------------------ persistence
    def save_identity(self, path):
        with open(path, "w") as f:
            json.dump(self.identity.to_json(), f, indent=1, sort_keys=True)
