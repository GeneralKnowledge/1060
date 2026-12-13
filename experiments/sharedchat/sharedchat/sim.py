"""Discrete-event simulation: a scripted community on the fake Discord, the resident living in it.

Simulated time, so five days run in seconds with the fake speaker. With a real model the speaker's measured time
advances the clock (messages keep arriving while it writes, as in a real room). Humans are scripted, plus two
reactive habits so the feedback paths get exercised: people they answered sometimes say thanks, and the
community follows the resident into a room it created. Those reactions are simulated, not evidence of engagement.
"""
from __future__ import annotations

import heapq
import random

from .fake_discord import FakeDiscord
from .governance import Governor
from .platform import PEvent
from .resident import Resident


UNPROMPTED = ("contribute", "clarify", "share", "callback", "challenge")
REPLIES = ["ha, true", "oh interesting", "wait really?", "lol fair", "huh, didn't know that", "nice"]


class Recorder:
    """The engine's request log (world side): every completion, with the purpose and nonce the request carried."""

    def __init__(self, speaker):
        self.inner, self.calls = speaker, []

    def generate(self, messages, seed=0, tag=None):
        out = self.inner.generate(messages, seed=seed)
        self.calls.append({"tag": dict(tag or {}), "text": (out.get("text") or "")})
        return out


class World:
    """Things that happen to the resident that are not chat (pathway decision points), and the list of decision
    points the world contains, built from the event log only (never from the resident's own records).

      feed       daily 10:00: things to read (each subject's sources in turn + unrelated items), budget 4
      evidence   daily 22:00, one per subject: evidence on it has been out there today
      idle_slot  11:00, 15:00, 19:30 when nobody has written anything for 20 minutes
    Reactions: people sometimes push back when it shares or argues a view (revision points)."""
    TOPICS = ("keyboard", "sourdough", "galaxy", "hardware", "climbing", "synth")
    OTHER = ("celebrity gossip", "football transfers", "crypto prices", "phone deals", "weather", "tv finale")

    def __init__(self, days, seed=0, pushback_p=0.4):
        from .day import SOURCES
        self.days, self.rng, self.pushback_p = days, random.Random(seed + 911), pushback_p
        self.SOURCES = SOURCES
        self.recorder = None
        self.n = 0

    def events(self):
        out = []
        for d in range(self.days):
            base = d * 86400
            from .day import LATE_SOURCES
            items = []
            for t, v in self.SOURCES.items():
                avail = list(v["sources"]) + [x for x in LATE_SOURCES.get(t, []) if x[5] <= d]
                news = [x for x in LATE_SOURCES.get(t, []) if x[5] <= d <= x[5] + 3]   # in the news for 4 days
                items += [[x[0], t] for x in news] or [[avail[d % len(avail)][0], t]]
            items += [[f"x{d}_{i}", s] for i, s in enumerate(self.rng.sample(self.OTHER, 3))]
            self.rng.shuffle(items)
            out.append(PEvent("world", "_world", f"feed{d}", base + 10 * 3600, "world", "feed", "", None,
                              {"items": items, "budget": 4}))
            for i, t in enumerate(self.TOPICS):
                out.append(PEvent("world", "_world", f"ev{d}_{t}", base + 22 * 3600 + i, "world", "evidence", "",
                                  None, {"topic": t}))
        return out

    def probes(self):
        return [d * 86400 + h for d in range(self.days) for h in (11 * 3600, 15 * 3600, 19.5 * 3600)]

    def pushback(self, entry, topic, who, t):
        if self.rng.random() >= self.pushback_p:
            return None
        self.n += 1
        txt = f"@ai nah, I don't buy that about {topic}"
        srcs = [s for s in self.SOURCES.get(topic, {}).get("sources", [])]
        if srcs and self.rng.random() < 0.3:
            txt += f", the {self.rng.choice(srcs)[1]} says otherwise"
        return PEvent("sim", entry["room"], f"pb{self.n}", t + self.rng.uniform(60, 300), who, "msg", txt,
                      entry["id"], {"pushback": True, "pushback_topic": topic, "reaction_to_ai": True})

    def points(self, delivered):
        pts = []
        for e in delivered:
            pw = {"feed": "reading", "evidence": "belief", "idle_slot": "agenda"}.get(e.kind)
            if e.kind == "msg" and e.labels.get("view"):
                pw = "challenge"
            if e.kind == "msg" and e.labels.get("pushback"):
                pw = "revision"
            if pw:
                pts.append({"point_id": f"pt_{e.eid}", "pathway": pw})
        for c in (self.recorder.calls if self.recorder else []):
            txt = c["text"].strip().strip('"').strip()
            if c["tag"].get("purpose") not in ("reflect", "pursue") and txt and not txt.upper().startswith("SKIP"):
                pts.append({"point_id": f"pt_{c['tag']['nonce']}", "pathway": "verification"})
        return pts


def run(events, resident: Resident, adapter: FakeDiscord, seed=0, react_p=0.5, follow_room_p=0.7, step=2,
        engage_p=0.35, until=None, world: World | None = None, engage_user_p=None, on_day=None):
    """react_p: chance the asker thanks it for an answer. engage_p: chance someone replies to an unprompted post
    (0 for the ignored-resident test). Both are scripted reactions, not evidence."""
    rng = random.Random(seed + 7)
    if world:
        world.recorder = resident.speaker = Recorder(resident.speaker)
        events = list(events) + world.events()
        probes = world.probes()
    heap = [(e.t, i, e) for i, e in enumerate(events)]
    n_extra = len(events)
    if world:
        for p in probes:
            n_extra += 1
            heap.append((p, n_extra, None))      # an idle probe: becomes an idle_slot if the server is quiet
    heapq.heapify(heap)
    seen_log = 0
    scene_room = {}
    delivered = []
    end = max(max(e.t for e in events) + 3600, until or 0)   # until: keep living through silent days at the end
    t = 0
    day_seen = -1
    while t <= end:
        if on_day and int(t // 86400) != day_seen:      # end-of-day hook (world history): before the new day starts
            if day_seen >= 0:
                on_day(day_seen, t, delivered)
            day_seen = int(t // 86400)
        while heap and heap[0][0] <= t:
            tp, _, e = heapq.heappop(heap)
            if e is None:
                last = max((d.t for d in delivered if d.kind == "msg" and d.user != "ai"), default=-1e9)
                if tp - last >= 1200:
                    e = PEvent("world", "_world", f"idle{int(tp)}", tp, "world", "idle_slot", "", None, {})
                    delivered.append(e)
                    resident.on_event(e)
                continue
            if e.kind in ("feed", "evidence"):
                delivered.append(e)
                resident.on_event(e)
                continue
            m = adapter.members.get(e.user, {})
            if e.kind == "msg" and m.get("timeout_until", 0) > e.t:
                e.labels["blocked_timeout"] = True
                continue
            topic = e.labels.get("topic")
            if topic and e.kind == "msg":
                sid = e.labels.get("scene")
                if sid not in scene_room:
                    live = [r for r, c in adapter.rooms().items() if c.get("dynamic") and not c["archived"] and topic in r]
                    scene_room[sid] = live[0] if live and rng.random() < follow_room_p else None
                if scene_room[sid]:
                    e.room = scene_room[sid]
            delivered.append(e)
            resident.on_event(e)
        resident.tick(t)
        # reactive humans: thanks for an answer to their own question
        for entry in resident.log[seen_log:]:
            if entry["outcome"] == "posted" and entry["opp"] in ("direct_question", "stuck") and rng.random() < react_p:
                asker = next((d.user for d in delivered if d.eid == entry["target"]), None)
                if asker:
                    n_extra += 1
                    ev = PEvent("sim", entry["room"], f"r{n_extra}", t + rng.uniform(8, 25), asker, "msg",
                                rng.choice(["thanks @ai", "oh nice, thanks @ai", "ty @ai that helps"]),
                                entry["id"], {"reaction_to_ai": True})
                    heapq.heappush(heap, (ev.t, n_extra, ev))
            if world and entry["outcome"] == "posted" and entry["kind"] in ("share", "challenge"):
                recent = [d.user for d in delivered[-30:] if d.room == entry["room"] and t - d.t < 1800
                          and d.kind == "msg" and d.user != "ai"]
                if recent:
                    pb = world.pushback(entry, entry.get("topic") or "", rng.choice(recent), t)
                    if pb:
                        n_extra += 1
                        heapq.heappush(heap, (pb.t, n_extra, pb))
            # some people engage with what it says unprompted, some never do (per person, when it addressed them)
            p_eng = (engage_user_p or {}).get(entry.get("user"), engage_p)
            if entry["outcome"] == "posted" and entry["kind"] in UNPROMPTED and entry.get("user") in \
                    (engage_user_p or {}):
                if rng.random() < p_eng:
                    n_extra += 1
                    ev = PEvent("sim", entry["room"], f"r{n_extra}", t + rng.uniform(40, 240), entry["user"], "msg",
                                rng.choice(REPLIES), entry["id"], {"reaction_to_ai": True})
                    heapq.heappush(heap, (ev.t, n_extra, ev))
            elif entry["outcome"] == "posted" and entry["kind"] in UNPROMPTED and rng.random() < engage_p:
                recent = [d.user for d in delivered[-30:] if d.room == entry["room"] and t - d.t < 1800
                          and d.kind == "msg" and d.user != "ai"]
                if recent:
                    n_extra += 1
                    ev = PEvent("sim", entry["room"], f"r{n_extra}", t + rng.uniform(40, 240), rng.choice(recent), "msg",
                                rng.choice(REPLIES), entry["id"], {"reaction_to_ai": True})
                    heapq.heappush(heap, (ev.t, n_extra, ev))
        seen_log = len(resident.log)
        # skip ahead through dead time (nothing pending, no room live in the last 15 min)
        busy = resident.inflight or resident.jobs or any(t - rm.last_human_t < 900 or rm.intake.buf
                                                         for rm in resident.rooms.values())
        nxt = heap[0][0] if heap else end
        if busy or nxt - t <= step:
            t += step
        else:
            t = min(int(nxt) - int(nxt) % step, (t // 600 + 1) * 600)
            t = max(t, t + 0)
    if on_day and day_seen >= 0:
        on_day(day_seen, t, delivered)
    return delivered


def make(speaker, policy=None, seed=0, owner="owner"):
    adapter = FakeDiscord()
    gov = Governor(adapter, owner)
    res = Resident(gov, speaker, policy=policy, seed=seed)
    return res, gov, adapter
