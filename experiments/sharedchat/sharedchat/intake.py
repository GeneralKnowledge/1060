"""1. Intake and filtering: dedup, repeat spam, low-information traffic, burst grouping, per-user limits.

Everything here is O(1) per message. Nothing is thrown away silently: every message that is not a transport
duplicate goes to the archive; the filters only decide what the observer and the decision engine get to see.
"""
from __future__ import annotations

from collections import defaultdict, deque

from .core import Event, Message, is_low_info, words


class Intake:
    def __init__(self, gap_s=2.0, max_wait_s=8.0, max_batch=64, repeat_window_s=60.0, repeat_allow=1,
                 user_rate=0.5, user_burst=8):
        self.gap_s, self.max_wait_s, self.max_batch = gap_s, max_wait_s, max_batch
        self.repeat_window_s, self.repeat_allow = repeat_window_s, repeat_allow
        self.user_rate, self.user_burst = user_rate, user_burst   # token bucket of messages the observer reads in full
        self.seen_eids: set[str] = set()
        self.recent: dict[tuple, deque] = defaultdict(deque)      # (user, normalised text) -> times
        self.bucket: dict[str, list] = {}                         # user -> [tokens, last t]
        self.buf: list[Message] = []
        self.buf_dropped: dict[str, int] = defaultdict(int)
        self.archive: list[Message] = []                          # the original record, never rewritten
        self.stats = defaultdict(int)
        self._first_t = self._last_t = None
        self._pending_flush = False

    def _norm(self, text):
        return " ".join(words(text))[:200]

    def _take_token(self, user, t):
        tok, last = self.bucket.get(user, [self.user_burst, t])
        tok = min(self.user_burst, tok + (t - last) * self.user_rate)
        ok = tok >= 1
        self.bucket[user] = [tok - 1 if ok else tok, t]
        return ok

    def push(self, m: Message) -> list[Event]:
        """Add one message; returns the events that are complete *before* it (a gap or the age limit flushes)."""
        out = self.poll(m.t)
        self.stats["in"] += 1
        if m.eid in self.seen_eids:                      # transport spam: redelivered event
            self.stats["transport_dup"] += 1
            self.buf_dropped["transport_dup"] += 1
            self._buffer(m, keep=False)
            return out
        self.seen_eids.add(m.eid)
        self.archive.append(m)
        if m.is_ai:
            return out
        key = (m.user, self._norm(m.text))
        q = self.recent[key]
        while q and m.t - q[0] > self.repeat_window_s:
            q.popleft()
        q.append(m.t)
        if m.kind == "reaction":
            self.stats["reaction"] += 1
            self.buf_dropped["reaction"] += 1
            m.labels.setdefault("_intake", "reaction")
            self._buffer(m, keep=False)
            return out
        if len(q) > self.repeat_allow and key[1]:    # the same line again inside the window: repetition spam
            self.stats["repeat"] += 1
            self.buf_dropped["repeat"] += 1
            self._buffer(m, keep=False)
            return out
        m.labels.setdefault("_intake", "low_info" if is_low_info(m.text) else "ok")
        if not self._take_token(m.user, m.t):           # a prolific user: grouped, but can't drive the room alone
            self.stats["over_rate"] += 1
            m.labels["_over_rate"] = True
        self._buffer(m, keep=True)
        return out

    def _buffer(self, m, keep):
        if keep:
            self.buf.append(m)
        if self._first_t is None:
            self._first_t = m.t
        self._last_t = m.t
        if len(self.buf) >= self.max_batch:
            self._pending_flush = True

    def poll(self, now: float) -> list[Event]:
        """Flush the buffer if the room went quiet for gap_s or the oldest buffered message waited max_wait_s."""
        if not self.buf and not self.buf_dropped:
            return []
        last = self._last_t if self._last_t is not None else now
        first = self._first_t if self._first_t is not None else last
        if self._pending_flush or now - last >= self.gap_s or now - first >= self.max_wait_s:
            return [self.flush(now)]
        return []

    def flush(self, now: float) -> Event:
        ev = Event(t=now, messages=self.buf, dropped=dict(self.buf_dropped))
        self.buf, self.buf_dropped, self._pending_flush = [], defaultdict(int), False
        self._first_t = self._last_t = None
        self.stats["events"] += 1
        return ev
