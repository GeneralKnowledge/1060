"""2. Conversation observer: a compact, incrementally updated picture of the room (no model).

Updated once per burst event, never per message of a flood. Holds: topics (decaying keyword weights with who
raised them), participants, open questions (to the AI or to the group, answered or not, stuck or not), momentum
(message rate, a two-person exchange in progress), and the AI's own participation history. The raw archive stays
in the intake and is only *referenced* (message ids), never replaced by a summary. Long-term consolidation of
older segments belongs to the Memory Steward thread; this is the short-horizon working state it would feed.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from .core import (AI_NAME, SUMMARY_CUES, UNSURE, Event, Message, is_low_info, is_question, jaccard, keywords,
                   mentions_ai)

ANSWER_START = ("it's", "its", "it is", "you can", "you need", "just ", "use ", "try ", "yes", "no ", "nope",
                "because", "probably", "i think", "pretty sure", "it was", "they are", "that's", "thats", "run ",
                "type ", "the answer")


@dataclass
class Question:
    eid: str
    t: float
    user: str
    text: str
    kw: list
    to_ai: bool
    summary: bool = False                 # a request for a recap
    answered_by: str | None = None        # first human the observer believes answered it
    answered_t: float | None = None
    ai_answered_t: float | None = None
    unsure: set = field(default_factory=set)
    conversational: bool = False
    repeats: int = 0                      # the asker asked again

    def open(self):
        return self.answered_by is None and self.ai_answered_t is None


@dataclass
class AITurn:
    t: float
    text: str
    action: str
    kw: list
    target: str | None
    engaged: bool = False


class Observer:
    def __init__(self, archive: list, half_life_s=180.0, q_ttl_s=600.0):
        self.archive = archive
        self.half_life_s, self.q_ttl_s = half_life_s, q_ttl_s
        self.t = 0.0
        self.topic: dict[str, float] = {}                      # keyword -> decayed weight
        self.topic_users: dict[str, dict] = defaultdict(dict)  # keyword -> user -> last t
        self.people: dict[str, dict] = {}
        self.questions: list[Question] = []
        self.turns: deque = deque(maxlen=12)                   # (t, user) of recent human utterances
        self.rate = 0.0                                        # messages / s, EWMA over ~30 s
        self.ai: list[AITurn] = []
        self.human_msgs = 0
        self.msgs_since_summary = 0
        self.last_msg_t = 0.0
        self.gap_ewma = 10.0                                   # typical seconds between bursts in this room
        self.updates = 0

    # ---------------------------------------------------------------- time
    def _decay(self, now):
        dt = now - self.t
        if dt > 0:
            f = 0.5 ** (dt / self.half_life_s)
            for k in list(self.topic):
                self.topic[k] *= f
                if self.topic[k] < 0.05:
                    del self.topic[k]
                    self.topic_users.pop(k, None)
            self.rate *= math.exp(-dt / 30.0)
            self.t = now

    # ---------------------------------------------------------------- update
    def update(self, ev: Event):
        self._decay(ev.t)
        if ev.tick or not ev.messages:
            self._expire(ev.t)
            return
        self.updates += 1
        humans = [m for m in ev.messages if not m.is_ai]
        self.rate += len(humans) / 30.0
        self.human_msgs += len(humans)
        self.msgs_since_summary += len(humans)
        if humans:
            first = min(m.t for m in humans)
            if self.last_msg_t:
                g = min(120.0, first - self.last_msg_t)
                self.gap_ewma = 0.7 * self.gap_ewma + 0.3 * g
            self.last_msg_t = max(m.t for m in humans)
        # one utterance per user per burst: 15 short lines from one person are one thought
        by_user: dict[str, list[Message]] = {}
        for m in humans:
            by_user.setdefault(m.user, []).append(m)
        for user, ms in by_user.items():
            p = self.people.setdefault(user, {"msgs": 0, "utts": 0, "first_t": ms[0].t, "last_t": 0.0,
                                              "kw": Counter()})
            p["msgs"] += len(ms)
            p["utts"] += 1
            p["last_t"] = ms[-1].t
            self.turns.append((ms[-1].t, user, any(mentions_ai(m.text) for m in ms)))
            text = " ".join(m.text for m in ms if not is_low_info(m.text))
            kw = keywords(text)
            w = 1.0 / max(1, len(set(kw))) ** 0.5     # a long flood of words doesn't outweigh a short real point
            for k in dict.fromkeys(kw):
                self.topic[k] = self.topic.get(k, 0.0) + w * (2.0 if kw.count(k) > 1 else 1.0)
                self.topic_users[k][user] = ms[-1].t
                p["kw"][k] += 1
            for m in ms:
                self._answers(m)
                self._engagement(m)
                if not is_low_info(m.text) and (is_question(m.text) or self._summary_cue(m.text)) and \
                        not any(u in m.text.lower() for u in UNSURE):
                    self._ask(m)
        self._expire(ev.t)

    def _summary_cue(self, text):
        t = text.lower()
        return any(c in t for c in SUMMARY_CUES)

    def _ask(self, m: Message):
        to_ai = mentions_ai(m.text) or self._reply_to_ai(m)
        kw = keywords(m.text)
        for q in self.questions:   # the same person asking the same thing again = still open, and more pressing
            if q.user == m.user and q.open() and jaccard(q.kw, kw) >= 0.5:
                q.repeats += 1
                q.to_ai = q.to_ai or to_ai
                return
        q = Question(m.eid, m.t, m.user, m.text, kw, to_ai, summary=self._summary_cue(m.text))
        # a question inside an ongoing exchange is usually for the other person, not the room
        t = m.text.lower()
        to_room = any(c in t for c in ("anyone", "does anybody", "who knows", "how do you", "is there", "you guys",
                                       "y'all", "everyone"))
        recent = [u for tt, u, _ in self.turns if m.t - tt < 90 and u != m.user]
        q.conversational = not to_ai and not to_room and bool(recent)
        self.questions.append(q)

    def _reply_to_ai(self, m):
        if not m.reply_to:
            return False
        return any(a.target == m.reply_to or getattr(a, "eid", None) == m.reply_to for a in self.ai) or \
            m.reply_to.startswith("ai-")

    def _answers(self, m: Message):
        t = m.text.lower()
        kw = set(keywords(m.text))
        unsure = any(u in t for u in UNSURE)
        for q in self.questions:
            if q.user == m.user or not q.open() or m.t - q.t > 180 or q.summary:
                continue
            if unsure:
                q.unsure.add(m.user)
                continue
            if is_question(m.text) and m.reply_to != q.eid:
                continue
            hit = m.reply_to == q.eid or f"@{q.user}" in t
            hit = hit or (len(kw & set(q.kw)) >= 1 and len(kw) >= 1)
            hit = hit or (t.startswith(ANSWER_START) and m.t - q.t < 60)
            # a quick non-question reply from someone else, e.g. a person answering for the AI or the other half
            # of a two-person exchange ("yeah that one")
            hit = hit or (m.t - q.t < 25 and not is_low_info(m.text) and len(m.text.split()) <= 10
                          and (q.to_ai or q.conversational))
            if hit:
                q.answered_by, q.answered_t = m.user, m.t

    def _engagement(self, m: Message):
        if not self.ai:
            return
        a = self.ai[-1]
        if a.engaged or m.t - a.t > 90:
            return
        if mentions_ai(m.text) or (m.reply_to or "").startswith("ai-") or \
                (a.target and any(q.eid == a.target and q.user == m.user for q in self.questions)):
            a.engaged = True

    def _expire(self, now):
        self.questions = [q for q in self.questions if now - q.t < self.q_ttl_s]

    # ---------------------------------------------------------------- AI's own turns
    def record_ai(self, t, text, action, target, eid):
        a = AITurn(t, text, action, keywords(text), target)
        a.eid = eid
        self.ai.append(a)
        for q in self.questions:
            if q.eid == target:
                q.ai_answered_t = t
        if action == "summarise":
            self.msgs_since_summary = 0
            for q in self.questions:
                if q.summary and q.open():
                    q.ai_answered_t = t

    # ---------------------------------------------------------------- queries (all cheap)
    def top_topics(self, n=6):
        return sorted(self.topic.items(), key=lambda kv: -kv[1])[:n]

    def active_people(self, now, window=300):
        return [u for u, p in self.people.items() if now - p["last_t"] < window]

    def dyad(self, now, window=60):
        """Two people trading turns right now (the AI shouldn't barge in)."""
        recent = [(t, u, at_ai) for t, u, at_ai in self.turns if now - t < window]
        if any(at_ai for _, _, at_ai in recent[-4:]):
            return False
        if 2 <= len(recent) < 4:   # an exchange just starting: two people, back and forth, quickly
            return len({u for _, u, _ in recent}) == 2 and recent[-1][1] != recent[-2][1] and now - recent[-2][0] < 45
        if len(recent) < 4:
            return False
        users = [u for _, u, _ in recent[-6:]]
        alternations = sum(1 for a, b in zip(users, users[1:]) if a != b)
        return len(set(users)) == 2 and alternations >= len(users) - 2

    def ai_share(self, window_msgs=40):
        """AI's share of the last N messages in the room."""
        recent = self.archive[-window_msgs:]
        return sum(1 for m in recent if m.is_ai) / max(1, len(recent))

    def ai_said_recently(self, kw, window_s=1200, now=None):
        now = self.t if now is None else now
        return max((jaccard(kw, a.kw) for a in self.ai if now - a.t < window_s), default=0.0)

    def recent_raw(self, n=14, about=None, upto=None):
        """Original messages for the speaker: the last n, plus older ones matching `about` keywords."""
        msgs = [m for m in self.archive if m.kind == "msg" and m.labels.get("_intake") != "low_info"
                and (upto is None or m.t <= upto)]
        tail = msgs[-n:]
        if about:
            about = set(about)
            extra = [m for m in msgs[:-n] if about & set(keywords(m.text))][-6:]
            tail = extra + tail
        return tail

    def digest(self, now):
        people = self.active_people(now)
        return {
            "topics": [k for k, _ in self.top_topics(8)],
            "people": people,
            "open_questions": [(q.user, q.text) for q in self.questions if q.open() and not q.summary][-4:],
            "ai_last": self.ai[-1].text if self.ai else None,
        }
