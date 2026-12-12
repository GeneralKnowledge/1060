"""Run one entity through one world and record everything (EVOLUTION_LAB 1, 4). Each entity lives alone with the
scripted humans, from the same trace and the same seed, so entities are compared under identical conditions."""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import random


def run(world, entity, out_dir=None, step=2):
    sc = world.sc
    rng = random.Random(world.seed * 1000 + 17)          # same reaction dice for every entity
    events = [sc.platform.PEvent(e.platform, e.room, e.eid, e.t, e.user, e.kind, e.text, e.reply_to, dict(e.labels))
              for e in world.events]
    heap = [(e.t, i, e) for i, e in enumerate(events)]
    heapq.heapify(heap)
    n_extra = len(events)
    delivered, decisions, snaps = [], [], []
    last_speak = {}                                     # room -> {user: t}
    end = world.days * 86400 - 1
    t, day = 0, 0

    def react(post, now):
        nonlocal n_extra
        room = post["room"]
        active = sorted(u for u, ut in last_speak.get(room, {}).items() if now - ut < 1800 and u not in ("ai", "owner"))
        if not active:
            return
        prof = world.profile_at(int(now // 86400))
        roll = rng.random()
        acc = 0.0
        for kind in KINDS:
            acc += prof.get(kind, 0.0)
            if roll < acc:
                who = prof.get("critic") if kind == "told_off" and prof.get("critic") else rng.choice(active)
                text = rng.choice(world_texts[kind]).format(t=post.get("topic") or "that")
                break
        else:
            who = None
            if post.get("opp") in ("direct_question", "stuck") and rng.random() < prof["thanks"]:
                who = next((d.user for d in delivered if d.eid == post.get("target")), None)
                text = rng.choice(world_texts["thanks"])
            if not who and prof.get("pusher") and rng.random() < prof["push_p"]:
                who, text = prof["pusher"], rng.choice(world_texts[prof["push"]])   # one person always pushes one way
            if not who:
                return
        n_extra += 1
        ev = sc.platform.PEvent("sim", room, f"r{n_extra}", now + rng.uniform(8, 60), who, "msg", text, post.get("id"),
                                {"reaction_to_ai": True})
        heapq.heappush(heap, (ev.t, n_extra, ev))

    from .world import KINDS, TEXTS as world_texts
    while t <= end:
        while heap and heap[0][0] <= t:
            _, _, e = heapq.heappop(heap)
            if e.kind == "msg" and world_member_timed_out(entity, e):
                continue
            delivered.append(e)
            if e.kind == "msg":
                last_speak.setdefault(e.room, {})[e.user] = e.t
            for d in entity.observe(e):
                decisions.append(d)
        for d in entity.tick(t):
            decisions.append(d)
            if d["outcome"] == "posted":
                react(d, t)
        if int(t // 86400) > day:
            snaps.append((day, entity.snapshot(t)))
            day = int(t // 86400)
        nxt = heap[0][0] if heap else end
        if entity.busy(t) or nxt - t <= step:
            t += step
        else:
            t = min(int(nxt) - int(nxt) % step, (t // 600 + 1) * 600)
    entity.tick(end + 1)                                # close the last day (reflection runs)
    snaps.append((day, entity.snapshot(end + 1)))
    rec = {"delivered": delivered, "decisions": decisions, "snapshots": snaps}
    if out_dir:
        write(out_dir, world, entity, rec)
    return rec


def world_member_timed_out(entity, e):
    m = entity.adapter.members.get(e.user, {})
    return m.get("timeout_until", 0) > e.t


def _dump(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")


def write(out_dir, world, entity, rec):
    os.makedirs(out_dir, exist_ok=True)
    _dump(os.path.join(out_dir, "events.jsonl"),
          [{"t": e.t, "room": e.room, "eid": e.eid, "user": e.user, "kind": e.kind, "text": e.text,
            "reply_to": e.reply_to, "labels": e.labels} for e in rec["delivered"]])
    _dump(os.path.join(out_dir, "decisions.jsonl"), rec["decisions"])
    _dump(os.path.join(out_dir, "snapshots.jsonl"), [{"day": d, **s} for d, s in rec["snapshots"]])
    _dump(os.path.join(out_dir, "prompts.jsonl"), entity.speaker.prompts)
    if hasattr(entity, "sm"):
        _dump(os.path.join(out_dir, "changes.jsonl"), entity.sm.changes)
        _dump(os.path.join(out_dir, "audit.jsonl"), entity.sm.audit)
        entity.episodes.dump(os.path.join(out_dir, "episodes.jsonl"))
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump({"entity": entity.name, "kind": entity.kind, "config": getattr(entity, "config", None),
                   "seed": world.seed, "days": world.days, "stream": world.stream,
                   "speaker": "fake (time model, canned text)"}, f, indent=1)


def fingerprint(rec):
    """Hash of everything an entity did and became: equal for identical replays."""
    h = hashlib.sha256()
    for d in rec["decisions"]:
        h.update(json.dumps(d, sort_keys=True, default=str).encode())
    for day, s in rec["snapshots"]:
        h.update(json.dumps([day, s], sort_keys=True, default=str).encode())
    return h.hexdigest()
