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


UNPROMPTED = ("contribute", "clarify", "share", "callback")
REPLIES = ["ha, true", "oh interesting", "wait really?", "lol fair", "huh, didn't know that", "nice"]


def run(events, resident: Resident, adapter: FakeDiscord, seed=0, react_p=0.5, follow_room_p=0.7, step=2,
        engage_p=0.35, until=None):
    """react_p: chance the asker thanks it for an answer. engage_p: chance someone replies to an unprompted post
    (0 for the ignored-resident test). Both are scripted reactions, not evidence."""
    rng = random.Random(seed + 7)
    heap = [(e.t, i, e) for i, e in enumerate(events)]
    heapq.heapify(heap)
    n_extra = len(events)
    seen_log = 0
    scene_room = {}
    delivered = []
    end = max(max(e.t for e in events) + 3600, until or 0)   # until: keep living through silent days at the end
    t = 0
    while t <= end:
        while heap and heap[0][0] <= t:
            _, _, e = heapq.heappop(heap)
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
            if entry["outcome"] == "posted" and entry["kind"] in UNPROMPTED and rng.random() < engage_p:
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
    return delivered


def make(speaker, policy=None, seed=0, owner="owner"):
    adapter = FakeDiscord()
    gov = Governor(adapter, owner)
    res = Resident(gov, speaker, policy=policy, seed=seed)
    return res, gov, adapter
