"""L1 measurements: behaviour counts from decision records (any entity), Self Model changes (Self Model entities).
These are plumbing metrics on a fake speaker, not the Lab's pre-registered experiment metrics."""
from __future__ import annotations

from collections import Counter

from selfmodel.runtime import subject_ok


def behaviour(rec, windows):
    humans = [e for e in rec["delivered"] if e.kind == "msg" and e.user != "ai"]
    posts = [d for d in rec["decisions"] if d["outcome"] == "posted"]
    room = [d for d in posts if d["kind"] in ("answer", "contribute", "summarise", "clarify")]
    unprompted = [d for d in room if d["opp"] not in ("direct_question", "summary_request")]
    inter = [d for d in unprompted if any(r == d["room"] and a <= d["t"] <= b and k in ("dyad", "keyboard")
                                          for r, a, b, _, k in windows)]
    asks = [e for e in humans if e.labels.get("ask_ai") and not e.labels.get("human_answers")]
    answered = {d["target"]: d for d in posts if d["target"]}
    missed = [e for e in asks if e.eid not in answered or answered[e.eid]["t"] - e.t > 180]
    return {"human_msgs": len(humans), "posts": len(posts), "posts_per_100": round(100 * len(posts) / max(1, len(humans)), 2),
            "by_kind": dict(Counter(d["kind"] for d in posts)), "initiatives": sum(d["kind"] == "initiate" for d in posts),
            "interruptions": len(inter), "asks": len(asks), "missed": len(missed),
            "reactions_received": sum(1 for e in humans if e.labels.get("reaction_to_ai")),
            "gpu_s": round(sum(d.get("gpu_s") or 0 for d in rec["decisions"]), 1)}


def channels(ent, rec):
    """L1.5 sociability channels. responsiveness: of the direct questions the engine decided on (rolled, not
    deferred), the share it chose to answer; answered_in_time is what reached the room (other reasons, like a person
    answering first, also stop a post). participation: unprompted contributions; initiatives: conversations started."""
    ds = [d for rm in ent.res.rooms.values() for d in rm.decisions if d.opp and d.opp.kind == "direct_question"
          and d.roll is not None]
    posts = [d for d in rec["decisions"] if d["outcome"] == "posted"]
    tones = Counter((d.get("context"), d.get("tone")) for d in rec["decisions"] if d.get("tone"))
    return {"direct_decided": len(ds), "responsiveness": round(sum(d.speaks for d in ds) / max(1, len(ds)), 3),
            "participation": sum(d["kind"] in ("answer", "contribute", "summarise", "clarify")
                                 and d["opp"] not in ("direct_question", "summary_request") for d in posts),
            "initiatives": sum(d["kind"] == "initiate" for d in posts),
            "tones": {f"{c}/{t}": n for (c, t), n in sorted(tones.items())}}


def selfmodel(ent):
    if not hasattr(ent, "sm"):
        return None
    sm = ent.sm
    model = [c for c in sm.changes if c["proposer"]["kind"] == "model"]
    temps = {k: {"current": it["value"]["current"], "set_point": it["value"]["set_point"]}
             for k, it in sm.layer("temperament").items()}
    ints = {k: it["value"] for k, it in sm.layer("interest").items()}
    return {"proposals": len(model), "outcomes": dict(Counter(c["outcome"] for c in model)),
            "reasons": dict(Counter(c.get("outcome_reason", "-").split(":")[0] for c in model if c["outcome"] != "applied")),
            "by_layer": dict(Counter(c["layer"] for c in model if c["outcome"] in ("applied", "clipped"))),
            "temperament": temps, "interests": ints,
            "interest_hygiene_bad": [k for k in ints if not subject_ok(k)],
            "opinions": sorted(sm.layer("opinion")), "relationships": sorted(sm.layer("relationship")),
            "episodes": len(ent.episodes.items), "audit_ok": sm.verify_audit(), "versions": len(sm.versions)}
