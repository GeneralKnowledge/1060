"""The resident's day (DAY.md): presence, a learned activity curve, room mood, open threads, intentions, research.

All of it is cheap state built from what happens in the server. The model is only used by the speaker (posts,
callbacks, shares) and by background reflection / research, which the resident queues at lowest priority.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from .core import jaccard, keywords

DAY = 86400.0


# ------------------------------------------------------------------ 3.5 a day learned from the community
class ActivityCurve:
    """Messages per hour of day, decayed (half-life ~14 days). Awake when the community usually is."""

    def __init__(self, half_life_days=14.0, min_days=14.0, fallback_tz=0):
        self.rate = [0.0] * 24
        self.half_life = half_life_days * DAY
        self.first_t = None
        self.last_t = 0.0
        self.min_days = min_days
        self.tz = fallback_tz

    def see(self, t):
        if self.first_t is None:
            self.first_t = t
        if t > self.last_t:
            f = 0.5 ** ((t - self.last_t) / self.half_life)
            self.rate = [r * f for r in self.rate]
            self.last_t = t
        self.rate[int((t % DAY) // 3600)] += 1.0

    def learned(self, now=None):
        """One definition (mode and describe): at least min_days between the first and the latest activity it saw,
        not just time elapsed since the first."""
        return self.first_t is not None and self.last_t - self.first_t >= self.min_days * DAY

    def _sleep_start(self):
        """Start of the quietest 6-hour stretch; ties go to the stretch farthest from the community's busiest hour."""
        peak = max(range(24), key=lambda i: self.rate[i])
        def cost(s):
            tot = sum(self.rate[(s + k) % 24] for k in range(6))
            centre = (s + 2.5) % 24
            dist = min(abs(centre - peak), 24 - abs(centre - peak))
            return (round(tot, 6), -dist)
        return min(range(24), key=cost)

    def mode(self, now):
        h = int((now % DAY) // 3600)
        if not self.learned(now):
            hh = ((now / 3600) + self.tz) % 24      # cold start: fixed hours
            return "sleeping" if 2 <= hh < 8 else "resting" if hh >= 23 or hh < 2 else "active"
        s = self._sleep_start()
        off = (h - s) % 24
        if off < 6:
            return "sleeping"        # the community's quietest six hours
        if off < 8 or off >= 22:
            return "resting"         # two hours either side
        return "active"

    def describe(self):
        s = self._sleep_start()
        return {"learned": self.learned(),
                "sleeping_hours": sorted((s + k) % 24 for k in range(6)),
                "resting_hours": sorted([(s + 6) % 24, (s + 7) % 24, (s - 1) % 24, (s - 2) % 24])}


# ------------------------------------------------------------------ 3.3 presence and mood
CONFLICT = re.compile(r"\b(that's (just )?wrong|you're wrong|no you|ridiculous|nonsense|stupid|shut up|are you serious|"
                      r"get a grip|whatever man|unbelievable|you always|you never)\b|!!", re.I)
VULNERABLE = re.compile(r"\b(rough day|bad day|feeling (down|low|awful)|i'm (sad|anxious|stressed|struggling)|"
                        r"lost my|bad news|not doing (great|well)|really down|kinda down|miss (him|her|them))\b", re.I)


class Presence:
    """Present / engaged / available / receptive (DAY.md 0.1). Cheap; feeds the social decision engine."""

    def __init__(self, window_s=1800):
        self.last = {}
        self.last_room = {}
        self.room_last: dict[str, dict] = defaultdict(dict)     # room -> user -> last t
        self.window = window_s
        self.unprompted: dict[str, list] = defaultdict(lambda: [0, 0])   # user -> [engaged, ignored]

    def see(self, user, t, room=None):
        self.last[user] = t
        if room:
            self.last_room[user] = room
            self.room_last[room][user] = t

    def present(self, now, window=None):
        w = self.window if window is None else window
        return {u for u, t in self.last.items() if now - t < w}

    def engaged(self, user, now, window=180):
        """In a live conversation: posted in the last 3 min in a room where someone else did too."""
        room = self.last_room.get(user)
        if room is None or now - self.last.get(user, -1e9) > window:
            return False
        return any(u != user and now - t < window for u, t in self.room_last[room].items())

    def receptivity(self, user):
        e, i = self.unprompted[user]
        return (1 + e) / (2 + e + i)          # 0.5 when unknown

    def available(self, user, now, mood_of_room, target_room, room_quiet):
        """DAY.md 0.1: present (30 min), not engaged in another room, neither their room nor the target room in
        conflict or with someone down, and the target room quiet (the caller says whether it is)."""
        last_room = self.last_room.get(user)
        return (user in self.present(now)
                and not (self.engaged(user, now) and last_room != target_room)
                and mood_of_room(last_room) not in ("conflict", "vulnerable")
                and mood_of_room(target_room) not in ("conflict", "vulnerable")
                and bool(room_quiet))


def room_mood(archive, now, window_s=180, linger_s=600):
    """Conflict and someone being down linger (10 min): the room doesn't reset the moment the topic changes."""
    longer = [m for m in archive[-60:] if now - m.t < linger_s and not m.is_ai and m.kind == "msg"]
    recent = [m for m in longer if now - m.t < window_s]
    if any(VULNERABLE.search(m.text) for m in longer):
        return "vulnerable"
    hot = [m for m in longer if CONFLICT.search(m.text)]
    if len(hot) >= 2 and len({m.user for m in hot}) >= 2:
        return "conflict"
    if not recent:
        return "quiet"
    if any(m.text.strip().endswith("?") for m in recent[-4:]):
        return "focused"
    return "banter"


# ------------------------------------------------------------------ 3.1 continuity: open threads
PLAN = re.compile(r"\b(i|i'm|im|i am|i've|ive|my|got|gonna|going to|will|i'll|finally)\b.{0,50}?\b(tomorrow|tonight|this weekend|"
                  r"on (monday|tuesday|wednesday|thursday|friday|saturday|sunday)|later today|next week)\b|"
                  r"^\w+ing\b.{0,50}\b(tomorrow|tonight|this weekend)\b|\bwish me luck\b", re.I)
SENSITIVE = re.compile(r"\b(doctor|hospital|surgery|therapy|therapist|diagnos\w*|funeral|died|breakup|broke up|divorce|"
                       r"debt|rent|salary|fired|laid off|pregnan\w*|medication|sick|ill|cancer)\b", re.I)
WHEN = {"tonight": 0.3, "later today": 0.2, "tomorrow": 1.0, "this weekend": 2.0, "next week": 5.0}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


@dataclass
class Thread:
    id: str
    user: str                 # originating person
    room: str                 # channel it was said in (scope: followed up there or in a shared room, never a DM)
    eid: str                  # evidence episode / original message (grounding)
    text: str
    topic: list
    created: float
    due: float                # expected follow-up
    kind: str = "plan"        # plan (their own plan) | commitment (something the resident promised)
    expiry: float = 0.0
    sensitive: bool = False
    scope: str = "public"
    last_interaction: float = 0.0
    status: str = "open"      # open | followed_up | resolved | expired | withdrawn
    closed_t: float | None = None
    pursuit: str | None = None   # commitment -> the research pursuit that will answer it


WITHDRAW = re.compile(r"\b(never ?mind|nvm|not happening|cancell?ed|called it off|forget (it|that))\b", re.I)
COMMIT = re.compile(r"\b(i'll|i will|let me) (look (that |it )?up|look into|check|find out|dig into|get back to you)", re.I)


class Threads:
    def __init__(self, ttl_days=4.0):
        self.items: dict[str, Thread] = {}
        self.ttl = ttl_days * DAY
        self.refused_sensitive = 0
        self.called: dict[tuple, int] = defaultdict(int)     # (user, day) -> callbacks

    def extract(self, m, room):
        """Cheap cue-word extraction of a plan said in a public room. Sensitive subjects are never stored."""
        if not PLAN.search(m.text):
            return None
        if SENSITIVE.search(m.text):
            self.refused_sensitive += 1
            return None
        t = m.text.lower()
        delay = next((v for k, v in WHEN.items() if k in t), None)
        if delay is None:
            delay = 1.0 if any(d in t for d in WEEKDAYS) else 0.5
        th = Thread(f"th-{m.eid}", m.user, room, m.eid, m.text, keywords(m.text)[:5], m.t, m.t + delay * DAY + 3 * 3600,
                    expiry=m.t + delay * DAY + self.ttl, last_interaction=m.t)
        self.items[th.id] = th
        return th

    def commit(self, user, room, eid, question, now):
        """The resident promised something: an obligation, followed up when it has the answer."""
        th = Thread(f"cm-{eid}", user, room, eid, question, keywords(question)[:5], now, now + 3600, kind="commitment",
                    expiry=now + 5 * DAY, last_interaction=now)
        self.items[th.id] = th
        return th

    def on_message(self, m, now):
        """Lifecycle from what people say: they report back themselves (resolved) or call it off (withdrawn)."""
        changed = []
        kw = set(keywords(m.text))
        for th in self.items.values():
            if th.status != "open" or th.user != m.user or th.kind != "plan" or m.eid == th.eid:
                continue
            if not set(th.topic) & kw and not WITHDRAW.search(m.text):
                continue
            th.last_interaction = now
            if WITHDRAW.search(m.text) or SENSITIVE.search(m.text):
                th.status, th.closed_t = "withdrawn", now
                changed.append(th)
            elif now >= th.created + 3 * 3600:
                th.reported = True           # they told us how it went; a follow-up is optional now
        return changed

    def due_for(self, user, now):
        return [th for th in self.items.values() if th.status == "open" and th.user == user and th.kind == "plan"
                and th.due <= now <= th.expiry]

    def mentioned_by(self, user, kw, now):
        """The person brings it up themselves later: the most natural moment for a callback."""
        return [th for th in self.items.values() if th.status == "open" and th.user == user and th.kind == "plan"
                and th.created + 3 * 3600 <= now <= th.expiry and set(th.topic) & set(kw)]

    def commitments_ready(self, user, pursuits):
        return [th for th in self.items.values() if th.status == "open" and th.kind == "commitment"
                and th.user == user and th.pursuit and pursuits.items[th.pursuit].status in ("concluded", "abandoned")]

    def close(self, th, now, status="followed_up"):
        th.status, th.closed_t, th.last_interaction = status, now, now
        if th.kind == "plan":
            self.called[(th.user, int(now // DAY))] += 1

    def expire(self, now):
        n = 0
        for th in self.items.values():
            if th.status == "open" and now > th.expiry and th.kind != "commitment":   # promises: _review_commitments
                # a plan they reported on themselves counts as resolved, not forgotten
                th.status = "resolved" if getattr(th, "reported", False) else "expired"
                th.closed_t = now
                n += 1
        return n


# ------------------------------------------------------------------ 3.2 / 3.4 intentions
@dataclass
class Intention:
    id: str
    topic: str
    text: str                 # the thought or finding (never posted as is)
    source: str               # "knowledge:<pursuit id>" | "commitment:<thread id>"
    people: list              # people associated with the topic
    created: float
    ttl: float = 4 * DAY
    status: str = "waiting"   # waiting | shared | expired
    shared_t: float | None = None
    via: str | None = None


class Intentions:
    def __init__(self):
        self.items: dict[str, Intention] = {}
        self.n = 0

    def add(self, topic, text, source, people, now):
        for it in self.items.values():
            if it.status == "waiting" and it.topic == topic:
                it.text, it.source, it.created = text, source, now    # a newer thought on the same thing replaces it
                return it
        self.n += 1
        it = Intention(f"int{self.n}", topic, text, source, list(people), now)
        self.items[it.id] = it
        return it

    def waiting(self, now):
        out = []
        for it in self.items.values():
            if it.status == "waiting" and now - it.created > it.ttl:
                it.status = "expired"
            if it.status == "waiting":
                out.append(it)
        return out


# ------------------------------------------------------------------ 3.2 / D5 pursuits and knowledge (offline sources)
# A small fixed reading set for the cloud (Commonplace later). Each topic has a question it might wonder about and
# sources with a reliability and a stance on the question (+1 yes / -1 no / 0 no answer either way). Some disagree.
SOURCES = {
    "keyboard": {"question": "are hall-effect switches actually faster than mechanical ones for gaming?", "sources": [
        ("kb1", "vendor blog", 0.4, "Hall-effect switches with rapid trigger cut input latency by several milliseconds.", +1),
        ("kb2", "independent latency test", 0.8, "Measured end-to-end, most of the latency is the keyboard's scan "
                                               "and USB polling; the switch type changes it by under 1 ms.", -1),
        ("kb3", "forum survey", 0.3, "Players say rapid trigger feels faster in rhythm games.", +1),
        ("kb4", "firmware write-up", 0.7, "Rapid trigger helps repeated presses, not the first press.", 0)]},
    "sourdough": {"question": "why do first sourdough loaves come out flat?", "sources": [
        ("sd1", "baking guide", 0.7, "Flat first loaves are usually underproofed dough or a starter that isn't at peak.", +1),
        ("sd2", "baker's forum", 0.4, "Too much water is the main culprit for flat loaves.", 0),
        ("sd3", "food science article", 0.8, "Weak gluten from short mixing and an inactive starter both cause spreading.", +1),
        ("sd4", "bread lab write-up", 0.75, "Most flat first loaves rise once the starter is used at peak and bulk "
                                           "fermentation runs longer.", +1)]},
    "galaxy": {"question": "do JWST's bright early galaxies break galaxy formation models?", "sources": [
        ("jw1", "news article", 0.5, "Webb's early galaxies 'shouldn't exist', astronomers say.", +1),
        ("jw2", "review paper", 0.9, "Bursty star formation and dust-poor early galaxies explain most of the excess "
                                     "brightness without new physics.", -1),
        ("jw3", "follow-up spectroscopy", 0.8, "Several candidates were at lower redshift than first estimated.", -1),
        ("jw4", "simulation study", 0.8, "Simulations with bursty star formation reproduce the bright early galaxy "
                                        "counts.", -1)]},
    "hardware": {"question": "can an old 6 GB GPU still run a useful local model?", "sources": [
        ("hw1", "quantisation benchmark", 0.8, "2-bit ternary 9B models fit in under 3 GB of VRAM with usable quality.", +1),
        ("hw2", "forum post", 0.3, "Anything under 12 GB is useless for local AI.", -1),
        ("hw3", "engine write-up", 0.7, "On a GTX 1060 a 9B ternary model decodes at 60-90 tokens/s.", +1),
        ("hw4", "user benchmarks", 0.6, "People report usable coding help from 7-9B models on 6 GB cards.", +1)]},
    "climbing": {"question": "are bouldering grades comparable between gyms?", "sources": [
        ("cl1", "setter interview", 0.7, "Grades are calibrated per gym; a V4 in one gym can be a V6 in another.", -1),
        ("cl2", "grading study", 0.8, "Across 40 gyms the same problem got grades spanning three V-grades.", -1),
        ("cl3", "climbing association note", 0.6, "There is no shared grading standard across gyms.", -1)]},
    "synth": {"question": "is 'analog warmth' real or just drift and saturation?", "sources": [
        ("sy1", "audio engineering article", 0.8, "Most perceived warmth is pitch drift and filter saturation, which "
                                                  "software now models.", -1),
        ("sy2", "synth forum", 0.3, "Analog has a magic you can't emulate.", +1),
        ("sy3", "blind listening test", 0.9, "Listeners couldn't reliably tell modelled filters from analog ones.", -1),
        ("sy4", "plugin developer talk", 0.7, "Circuit modelling now captures the nonlinearities people call warmth.", -1)]},
}
# evidence that appears later in the world (progression run): (id, source, reliability, claim, stance, from_day).
# Strong enough together to move a belief formed from the earlier sources.
LATE_SOURCES = {"climbing": [
    ("cl4", "national climbing federation", 0.85, "Since 2026 most gyms use a shared, audited grading scale.", +1, 21),
    ("cl5", "multi-gym comparison", 0.8, "On the shared scale the same problems graded within one grade across 30 "
                                         "gyms.", +1, 21),
    ("cl6", "setters' guild report", 0.8, "Setters now calibrate against a common benchmark wall.", +1, 22),
    ("cl7", "climbing magazine survey", 0.75, "Climbers who travel report grades finally match between gyms.", +1, 22)]}
TOPIC_ALIASES = {"telescope": "galaxy", "webb": "galaxy", "vram": "hardware", "local": "hardware", "models": "hardware",
                 "switches": "keyboard", "loaf": "sourdough", "bouldering": "climbing", "synths": "synth"}


def source_topic(topic_or_kw):
    """The reading set that covers a topic (or any of a list of keywords)."""
    ks = [topic_or_kw] if isinstance(topic_or_kw, str) else list(topic_or_kw)
    for k in ks:
        k = TOPIC_ALIASES.get(k, k)
        if k in SOURCES:
            return k
    return None


@dataclass
class Pursuit:
    """An ongoing pursuit (DAY.md 0.4): carried across days, one step per work session, may end with nothing."""
    id: str
    topic: str
    reason: str               # why it began (episode-backed)
    refs: list                # episode / message ids
    question: str
    started: float
    hypothesis: int = 0       # its initial lean on the question (+1 / -1 / 0), from its own opinion
    claims: list = field(default_factory=list)       # (source id, source, reliability, claim, stance, t)
    notes: list = field(default_factory=list)        # (t, step, text): its private notes, model-written
    status: str = "active"    # active | concluded | abandoned
    outcome: str = ""         # answered | no_answer | revised | abandoned
    interest: float = 1.0     # decays daily; reinforced when the community talks about it
    steps: int = 0
    max_steps: int = 6
    last_worked: float = 0.0
    commitment: str | None = None   # a thread id when someone is waiting for the answer
    knowledge: dict | None = None

    def unread(self):
        read = {c[0] for c in self.claims}
        return [x for x in SOURCES.get(self.topic, {}).get("sources", []) if x[0] not in read]

    def next_step(self):
        if self.status != "active":
            return None
        if self.unread() and self.steps < self.max_steps - 1:
            return "investigate"
        return "conclude"

    def weigh(self):
        w = sum(c[2] for c in self.claims)
        return sum(c[2] * c[4] for c in self.claims) / w if w else 0.0

    def contradictions(self):
        st = {c[4] for c in self.claims if c[4]}
        return st == {1, -1}


class Pursuits:
    def __init__(self):
        self.items: dict[str, Pursuit] = {}
        self.n = 0
        self.knowledge: list[dict] = []

    def start(self, topic, reason, refs, now, hypothesis=0, question=None, commitment=None):
        st = source_topic(topic)
        for p in self.items.values():
            if p.status == "active" and p.topic == (st or topic):
                if commitment:
                    p.commitment = commitment
                return p
        self.n += 1
        q = question or (SOURCES[st]["question"] if st else f"what's interesting about {topic}?")
        p = Pursuit(f"pu{self.n}", st or topic, reason, list(refs)[:5], q, now, hypothesis, commitment=commitment,
                    last_worked=now)
        self.items[p.id] = p
        return p

    def active(self):
        return [p for p in self.items.values() if p.status == "active"]

    def investigate(self, p, now):
        src = p.unread()[0]
        p.claims.append(src + (now,))
        p.steps += 1
        p.last_worked = now
        return src

    def conclude(self, p, now):
        """Evaluate -> reflect -> retain. May conclude there is no satisfactory answer, or that it was wrong."""
        w = p.weigh()
        p.steps += 1
        p.status = "concluded"
        if not p.claims:
            p.outcome = "no_answer"
            conf, stance = 0.0, 0
        else:
            conf = round(0.5 + 0.5 * abs(w), 2)
            stance = 1 if w > 0.2 else -1 if w < -0.2 else 0
            p.outcome = "no_answer" if stance == 0 else ("revised" if p.hypothesis and stance != p.hypothesis
                                                          else "answered")
        best = sorted(p.claims, key=lambda c: -c[2] * (1 if c[4] == stance else 0.2))[:2]
        k = {"id": f"kn-{p.id}", "topic": p.topic, "question": p.question, "stance": stance, "confidence": conf,
             "contradictions": p.contradictions(), "outcome": p.outcome, "sources": [c[0] for c in p.claims],
             "best": [c[3] for c in best], "t": now, "pursuit": p.id}
        p.knowledge = k
        self.knowledge.append(k)
        return k

    def abandon(self, p, now):
        p.status, p.outcome = "abandoned", "abandoned"
        p.last_worked = now

    def daily(self, mentions_today, now, abandon=True):
        """Interest decays unless the community keeps the topic alive; a faded pursuit is abandoned (not kept forever)."""
        gone = []
        for p in self.active():
            p.interest = p.interest * 0.75 + (0.5 if mentions_today.get(p.topic, 0) else 0.0)
            if abandon and p.interest < 0.3 and not p.commitment:
                self.abandon(p, now)
                gone.append(p)
        return gone
