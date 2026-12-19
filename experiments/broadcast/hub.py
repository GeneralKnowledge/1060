"""The broadcast hub: accepts validated events from source adapters, keeps the on-air state, fans it out to studios.

State is derived only from accepted events (plus the clock), so what the studio shows can always be traced back to
an event with a ref. Rules the hub enforces:

  * no event, no claim: metrics, headlines and panels exist only because an event carried them, and every metric
    keeps the ref and time of the reading; a metric older than its max age is dropped, never shown as current
  * on air only while something is really happening: the scene goes to standby after `idle_s` seconds without an
    activity event (telemetry and programme entries don't count as activity)
  * the focus panel follows the source that is actually active (unless an operator pinned one), and holds for
    `hold_s` seconds so two busy sources don't make the screen flicker
  * replayed events put the studio in REPLAY mode
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

import events as E

FOCUS_OF = {"workbench": "ai", "chess": "chess", "dreamforge": "dreamforge", "git": "engineering",
            "results": "engineering"}
FOCI = ("ai", "chess", "dreamforge", "engineering")
SCENES = ("lab", "standby")
NOT_ACTIVITY = ("system", "programme", "operator")
TICKER_LEVELS = ("verified", "reviewed", "failed", "finding", "result", "milestone")
FOCUS_PRIORITY = {"ai": 3, "dreamforge": 2, "chess": 1, "engineering": 0}


class Hub:
    def __init__(self, idle_s=120.0, hold_s=20.0, metric_max_age_s=90.0, feed_len=9, ticker_len=14,
                 record_path=None, clock=time.time, title="BONSAI LABORATORY"):
        self.idle_s, self.hold_s, self.metric_max_age_s = idle_s, hold_s, metric_max_age_s
        self.clock = clock
        self.lock = threading.RLock()
        self.seq = 0
        self.title = title
        self.feed = deque(maxlen=feed_len)
        self.ticker = deque(maxlen=ticker_len)
        self.metrics = {}             # key -> {label, value, unit, source, ref, at, max_age}
        self.panels = {}              # focus -> panel payload (last one a source sent)
        self.headlines = {}           # focus -> headline card
        self.programme = []           # planned items, written by a person (labelled "planned" on screen)
        self.programme_ref = None
        self.last_activity = {}       # focus -> (ts, replay)
        self.focus_pin = None         # operator override
        self.scene_pin = None
        self.focus, self.focus_since = None, 0.0
        self.scene = "standby"
        self.subs = set()
        self.record = open(record_path, "a", buffering=1) if record_path else None
        self.rejected = 0

    # ---- input -------------------------------------------------------------------------------------------------
    def publish(self, ev: dict) -> dict:
        ev = E.validate(ev)
        with self.lock:
            self.seq += 1
            ev["seq"], ev["ts"] = self.seq, self.clock()
            self._apply(ev)
            if self.record:
                self.record.write(json.dumps(ev, ensure_ascii=False) + "\n")
            st = self._state()
        self._fan({"event": ev, "state": st})
        return ev

    def try_publish(self, ev):
        try:
            return self.publish(ev)
        except E.EventError:
            with self.lock:
                self.rejected += 1
            return None

    def control(self, scene=None, focus=None):
        """Operator pins (a person at the studio, or the scheduler later). 'auto' clears a pin."""
        with self.lock:
            if scene is not None:
                if scene not in SCENES + ("auto",):
                    raise ValueError(f"scene must be one of {SCENES + ('auto',)}")
                self.scene_pin = None if scene == "auto" else scene
            if focus is not None:
                if focus not in FOCI + ("auto",):
                    raise ValueError(f"focus must be one of {FOCI + ('auto',)}")
                self.focus_pin = None if focus == "auto" else focus
            self._update_scene()
            st = self._state()
        self._fan({"event": None, "state": st})
        return st

    def tick(self):
        """Called about once a second: idle -> standby, stale metrics expire."""
        with self.lock:
            before = (self.scene, self.focus, tuple(sorted(self.metrics)))
            self._expire()
            self._update_scene()
            changed = before != (self.scene, self.focus, tuple(sorted(self.metrics)))
            st = self._state()
        if changed:
            self._fan({"event": None, "state": st})
        return changed

    # ---- reducer -----------------------------------------------------------------------------------------------
    def _apply(self, ev):
        src, d, now = ev["source"], ev["data"], ev["ts"]
        focus = FOCUS_OF.get(src)
        for key, m in (d.get("metrics") or {}).items():
            if not isinstance(m, dict) or "value" not in m or m["value"] is None:
                self.metrics.pop(f"{src}.{key}", None)
                continue
            self.metrics[f"{src}.{key}"] = {"label": m.get("label", key), "value": m["value"], "unit": m.get("unit", ""),
                                           "source": src, "ref": ev["ref"], "at": now,
                                           "max_age": float(m.get("max_age", self.metric_max_age_s)),
                                           "note": m.get("note")}
        if focus and "panel" in d:
            self.panels[focus] = {**d["panel"], "ref": ev["ref"], "at": now}
        if focus and "headline" in d:
            self.headlines[focus] = {**d["headline"], "source": src, "ref": ev["ref"], "at": now}
        if src == "programme":
            self.programme = list(d.get("items") or [])[:6]
            self.programme_ref = ev["ref"]
        if src == "operator" and ev["kind"] == "message":
            self.headlines["operator"] = {"title": ev["text"], "ref": ev["ref"], "at": now}
        if src not in NOT_ACTIVITY and ev["kind"] != "status":
            self.last_activity[focus] = (now, ev["replay"])
            item = {k: ev[k] for k in ("seq", "source", "kind", "text", "level", "ref", "at", "replay")}
            if not d.get("quiet"):
                self.feed.appendleft(item)
            if ev["level"] in TICKER_LEVELS:
                self.ticker.appendleft(item)
        self._update_scene()

    def _expire(self):
        now = self.clock()
        for k in [k for k, m in self.metrics.items() if now - m["at"] > m["max_age"]]:
            del self.metrics[k]

    def _active(self, now):
        return {f: t for f, (t, _) in self.last_activity.items() if f and now - t <= self.idle_s}

    def _update_scene(self):
        now = self.clock()
        active = self._active(now)
        if self.focus_pin:
            self.focus = self.focus_pin
        elif active:
            newest = max(active, key=lambda f: (active[f], FOCUS_PRIORITY[f]))
            if self.focus not in active or (newest != self.focus and now - self.focus_since >= self.hold_s
                                            and active[newest] - active.get(self.focus, 0) > 2.0):
                if newest != self.focus:
                    self.focus, self.focus_since = newest, now
        scene = self.scene_pin or ("lab" if active or self.focus_pin else "standby")
        self.scene = scene

    # ---- output ------------------------------------------------------------------------------------------------
    def _state(self):
        now = self.clock()
        active = self._active(now)
        replay = bool(active) and all(self.last_activity[f][1] for f in active)
        last = max((t for t, _ in self.last_activity.values()), default=None)
        return {"schema": "broadcast-state/0.1", "now": now, "title": self.title, "seq": self.seq,
                "scene": self.scene, "scene_pinned": self.scene_pin is not None,
                "focus": self.focus, "focus_pinned": self.focus_pin is not None,
                "on_air": bool(active), "mode": "replay" if replay else "live", "active": sorted(active),
                "last_activity_at": last, "idle_s": self.idle_s,
                "headline": self.headlines.get(self.focus) if self.focus else None,
                "headlines": self.headlines,
                "metrics": {k: {kk: vv for kk, vv in m.items() if kk != "max_age"} for k, m in self.metrics.items()},
                "panels": self.panels, "feed": list(self.feed), "ticker": list(self.ticker),
                "programme": self.programme, "programme_ref": self.programme_ref}

    def state(self):
        with self.lock:
            return self._state()

    def subscribe(self):
        q = queue.Queue(maxsize=256)
        with self.lock:
            self.subs.add(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.subs.discard(q)

    def _fan(self, msg):
        with self.lock:
            subs = list(self.subs)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:          # a stuck studio: drop its oldest message, it gets the full state next time
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except (queue.Empty, queue.Full):
                    pass
