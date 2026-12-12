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

    def __init__(self, half_life_days=14.0, min_days=2.0, fallback_tz=0):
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

    def learned(self, now):
        return self.first_t is not None and now - self.first_t >= self.min_days * DAY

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
            hh = ((now / 3600) + self.tz) % 24
            return "asleep" if 2 <= hh < 8 else "quiet" if hh >= 23 or hh < 2 else "awake"
        s = self._sleep_start()
        off = (h - s) % 24
        if off < 6:
            return "asleep"          # the community's quietest six hours
        if off < 8 or off >= 22:
            return "quiet"           # two hours either side
        return "awake"

    def describe(self):
        s = self._sleep_start()
        return {"asleep_hours": sorted((s + k) % 24 for k in range(6)),
                "quiet_hours": sorted([(s + 6) % 24, (s + 7) % 24, (s - 1) % 24, (s - 2) % 24])}


# ------------------------------------------------------------------ 3.3 presence and mood
CONFLICT = re.compile(r"\b(that's (just )?wrong|you're wrong|no you|ridiculous|nonsense|stupid|shut up|are you serious|"
                      r"get a grip|whatever man|unbelievable|you always|you never)\b|!!", re.I)
VULNERABLE = re.compile(r"\b(rough day|bad day|feeling (down|low|awful)|i'm (sad|anxious|stressed|struggling)|"
                        r"lost my|bad news|not doing (great|well)|really down|kinda down|miss (him|her|them))\b", re.I)


class Presence:
    def __init__(self, window_s=1800):
        self.last = {}
        self.window = window_s

    def see(self, user, t):
        self.last[user] = t

    def present(self, now, window=None):
        w = self.window if window is None else window
        return {u for u, t in self.last.items() if now - t < w}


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
    user: str
    room: str
    eid: str                  # the episode / original message it comes from (grounding)
    text: str
    topic: list
    created: float
    due: float
    status: str = "open"      # open | called_back | expired
    closed_t: float | None = None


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
        th = Thread(f"th-{m.eid}", m.user, room, m.eid, m.text, keywords(m.text)[:5], m.t, m.t + delay * DAY + 3 * 3600)
        self.items[th.id] = th
        return th

    def due_for(self, user, now):
        return [th for th in self.items.values() if th.status == "open" and th.user == user and now >= th.due]

    def mentioned_by(self, user, kw, now):
        """The person brings it up themselves later: the most natural moment for a callback."""
        return [th for th in self.items.values() if th.status == "open" and th.user == user
                and now >= th.created + 3 * 3600 and set(th.topic) & set(kw)]

    def close(self, th, now, status="called_back"):
        th.status, th.closed_t = status, now
        self.called[(th.user, int(now // DAY))] += 1

    def expire(self, now):
        n = 0
        for th in self.items.values():
            if th.status == "open" and now - th.created > self.ttl:
                th.status, th.closed_t = "expired", now
                n += 1
        return n


# ------------------------------------------------------------------ 3.2 / 3.4 intentions
@dataclass
class Intention:
    id: str
    topic: str
    text: str                 # the thought or finding (never posted as is)
    source: str               # "reflection" | "research:<snippet id>"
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


# ------------------------------------------------------------------ 3.2 research: offline snippet set (Commonplace later)
SNIPPETS = {
    "keyboard": [("kb1", "Hall-effect keyboard switches use magnets and a sensor instead of a metal contact, so the "
                         "actuation point can be adjusted per key and there is no contact bounce."),
                 ("kb2", "Most mechanical switches are rated for 50-100 million keystrokes; lubing mainly changes sound "
                         "and smoothness, not lifespan.")],
    "sourdough": [("sd1", "A rye-heavy starter ferments faster because rye flour carries more enzymes and wild yeast; "
                          "a first loaf often spreads flat when the dough is underproofed or over-hydrated.")],
    "telescope": [("jw1", "Several very early, very bright galaxies seen by JWST may be explained by bursty star "
                          "formation rather than by too much mass, which would ease the tension with models.")],
    "galaxy": [("jw1", "Several very early, very bright galaxies seen by JWST may be explained by bursty star formation "
                       "rather than by too much mass.")],
    "vram": [("hw1", "Quantised to about 2 bits, a 9B model fits in under 3 GB of VRAM, which is why old 6 GB cards "
                     "can still run it.")],
    "hardware": [("hw1", "Quantised to about 2 bits, a 9B model fits in under 3 GB of VRAM, which is why old 6 GB "
                         "cards can still run it.")],
    "climbing": [("cl1", "Bouldering grades (V-scale) are not comparable across gyms; route setters calibrate them "
                         "locally, so a V4 in one gym can feel like a V6 in another.")],
    "synth": [("sy1", "Most 'analog warmth' in hardware synths comes from small pitch drift and filter saturation, "
                      "which software now models directly.")],
    "chess": [("ch1", "The Englund Gambit is almost never seen at master level but wins a surprising number of quick "
                      "games online because the main trap is natural for White to fall into.")],
}


def research_snippet(topic, seen):
    for sid, text in SNIPPETS.get(topic, []):
        if sid not in seen:
            return sid, text
    return None
