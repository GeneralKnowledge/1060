"""Programme director: keeps the channel on air around the clock with segments built only from real material.

Segments (a rotation, `--programme-file` can replace it):
  chess        live games between ChessBot personalities (real, played now)            -> LIVE
  results      cards from results/catalogue.json (checked quotes from the repo)         -> ARCHIVE, dated
  dreamforge   an earlier DreamForge painting replayed from its own operation list      -> ARCHIVE, dated
  engineering  the latest commits                                                       -> ARCHIVE, dated
  replay       a recorded broadcast (e.g. an earlier Workbench run)                     -> REPLAY

Between segments a short intermission shows the standby screen with the coming schedule (labelled planned; it is
this director's own plan). Live work always wins: when the Workbench runs, a new painting arrives or a commit lands,
the director stops pinning and the studio follows the live source until it has been quiet for `--idle` seconds.
Nothing here creates activity: every segment asks a source to show something that exists.
"""
from __future__ import annotations

import threading
import time

import events as E

DEFAULT = [{"kind": "chess", "minutes": 12}, {"kind": "results", "minutes": 3},
           {"kind": "dreamforge", "minutes": 5}, {"kind": "engineering", "minutes": 1.5},
           {"kind": "replay", "minutes": 10}]
TITLES = {"chess": "Chess: ChessBot personalities, live", "results": "Results & discoveries",
          "dreamforge": "DreamForge: a painting, stroke by stroke", "engineering": "Engineering: latest commits",
          "replay": "Replay: an earlier broadcast"}
FOCUS = {"chess": "chess", "results": "results", "dreamforge": "dreamforge", "engineering": "engineering",
         "replay": "auto"}
HOW = {"chess": "live", "results": "archive", "dreamforge": "archive", "engineering": "archive", "replay": "replay"}


class Director(threading.Thread):
    def __init__(self, hub, sources, programme=None, intermission_s=12.0, chess_overrun_s=600, replay_factory=None):
        super().__init__(daemon=True, name="director")
        self.hub, self.src = hub, {s.name: s for s in sources}
        self.programme = programme or DEFAULT
        self.intermission_s, self.chess_overrun_s = intermission_s, chess_overrun_s
        self.replay_factory = replay_factory       # () -> a started ReplaySource, or None
        self.stop = threading.Event()
        self.i = -1
        self.seg = None
        self.replay = None
        self.live_hold = False

    # which segments can run with the sources we have
    def available(self, kind):
        return {"chess": "chess" in self.src and self.src["chess"].error is None, "results": "results" in self.src and bool(self.src["results"].cards),
                "dreamforge": "dreamforge" in self.src, "engineering": "git" in self.src,
                "replay": self.replay_factory is not None}[kind]

    def schedule(self, now):
        """The next few segments with their planned start times (published as the programme, labelled planned)."""
        out, t, j = [], now, self.i
        if self.seg:
            t = self.seg["ends"]
        for _ in range(4):
            j = (j + 1) % len(self.programme)
            p = self.programme[j]
            if not self.available(p["kind"]):
                continue
            t += self.intermission_s
            out.append({"title": TITLES[p["kind"]], "when": time.strftime("%H:%M", time.localtime(t)),
                        "note": HOW[p["kind"]]})
            t += p["minutes"] * 60
        return out

    def announce(self, seg):
        now = time.time()
        self.hub.try_publish(E.make("director", "segment", f"Segment: {seg['title'] if seg else 'none'}",
                                    f"director:{int(now)}", "info", {"segment": seg}))
        self.hub.try_publish(E.make("programme", "schedule", "Programme updated", f"programme:director@{int(now)}",
                                    "info", {"items": self.schedule(now)}))

    def start_segment(self):
        n = len(self.programme)
        for _ in range(n):
            self.i = (self.i + 1) % n
            p = self.programme[self.i]
            if self.available(p["kind"]):
                break
        else:
            self.seg = None
            self.hub.control(scene="auto", focus="auto")
            return
        kind, now = p["kind"], time.time()
        self.seg = {"kind": kind, "title": TITLES[kind], "how": HOW[kind], "started": now,
                    "ends": now + p["minutes"] * 60}
        if "chess" in self.src:
            (self.src["chess"].allowed.set if kind == "chess" else self.src["chess"].allowed.clear)()
        ok = True
        if kind == "results":
            ok = self.src["results"].present()
        elif kind == "dreamforge":
            ok = self.src["dreamforge"].play_archive()
        elif kind == "engineering":
            ok = self.src["git"].present_archive()
        elif kind == "replay":
            self.replay = self.replay_factory()
            ok = self.replay is not None
        if not ok:
            self.seg = None
            return
        self.hub.control(scene="lab", focus=FOCUS[kind])
        self.announce(self.seg)

    def end_segment(self):
        if self.replay:
            self.replay.stop.set()
            self.replay = None
        self.seg = None
        self.hub.control(scene="standby", focus="auto")
        self.announce(None)
        self.stop.wait(self.intermission_s)

    def segment_done(self, now):
        k = self.seg["kind"]
        if k == "chess":
            # let the game in progress finish (up to the overrun), then stop
            if now >= self.seg["ends"]:
                self.src["chess"].allowed.clear()
                return getattr(self.src["chess"], "in_game", False) is False or now >= self.seg["ends"] + self.chess_overrun_s
            return False
        if k == "dreamforge":
            return now >= self.seg["started"] + 3 and not self.src["dreamforge"].busy or now >= self.seg["ends"] + 300
        if k == "results":
            return not self.src["results"].busy or now >= self.seg["ends"] + 120
        if k == "replay":
            return self.replay is None or self.replay.done or now >= self.seg["ends"]
        return now >= self.seg["ends"]

    def live_elsewhere(self, st):
        """Live work the director did not ask for (Workbench, a new painting, a new commit)."""
        return [f for f in st.get("live_sources", []) if f != "chess"]   # chess only plays when the director allows

    def run(self):
        while not self.stop.is_set():
            now, st = time.time(), self.hub.state()
            live = self.live_elsewhere(st)
            if live:
                if not self.live_hold:                 # step aside for live work
                    self.live_hold = True
                    if self.replay:
                        self.replay.stop.set()
                        self.replay = None
                    if "chess" in self.src:
                        self.src["chess"].allowed.clear()
                    self.seg = {"kind": "live", "title": f"Live: {live[0]}", "how": "live", "started": now,
                                "ends": now}
                    self.hub.control(scene="auto", focus="auto")
                    self.announce(self.seg)
            elif self.live_hold:
                self.live_hold = False
                self.seg = None
                self.start_segment()
            elif self.seg is None:
                self.start_segment()
            elif self.segment_done(now):
                self.end_segment()
                if not self.stop.is_set():
                    self.start_segment()
            self.stop.wait(1.0)
