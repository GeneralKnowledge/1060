"""L1 stand-in for autobiographical episodes (IDENTITY_SPEC 4). P2 replaces it with the Memory Steward store and an
`episode` kind agreed there; until then this keeps the fields the Self Model's rules read: day, people, place,
topics, status. Exported records use memory/1.0's shape with kind "episodic" (memory/1.0 has no "episode" yet)."""
from __future__ import annotations

import json

SALIENCE = {"told_off": 0.9, "laugh": 0.8, "engage": 0.7, "thanks": 0.6, "first_meeting": 0.8, "reflected": 0.5,
            "return": 0.7}


class EpisodeLog:
    def __init__(self, t0_ms=0, app="lab", device="cloud"):
        self.items: dict[str, dict] = {}
        self.n = 0
        self.t0_ms, self.app, self.device = t0_ms, app, device

    def add(self, day, kind, people, place, topics=(), ref=None, t_s=None, text="", source=None, has_evidence=None):
        self.n += 1
        mid = f"mem_ep_{self.n:05d}"
        self.items[mid] = {"item_id": mid, "day": int(day), "kind": kind, "people": sorted(set(people)),
                           "place": place, "topics": sorted(set(topics)), "ref": ref, "t_s": t_s,
                           "salience": SALIENCE.get(kind, 0.5), "status": "active", "text": text}
        if source is not None:              # a claim read or heard (spec 4A): who said it, and did it show evidence
            self.items[mid]["source"] = source
            self.items[mid]["has_evidence"] = bool(has_evidence)
        return mid

    def get(self, mid):
        return self.items.get(mid)

    def retract(self, mids):
        for m in mids:
            if m in self.items:
                self.items[m]["status"] = "retracted"

    def on_day(self, day):
        return [e for e in self.items.values() if e["day"] == day and e["status"] == "active"]

    def between(self, d0, d1):
        return [e for e in self.items.values() if d0 <= e["day"] <= d1 and e["status"] == "active"]

    def memory_record(self, mid):
        """memory/1.0 item for one episode (no message text: ids and a short label only)."""
        e = self.items[mid]
        src = [{"type": "event", "ref": e["ref"]}] if e["ref"] else [{"type": "event", "ref": f"day{e['day']}:{e['kind']}"}]
        return {"contract": "memory/1.0", "item_id": mid, "kind": "episodic", "version": 1,
                "status": "retracted" if e["status"] == "retracted" else "active",
                "text": e["text"] or f"{e['kind']} in {e['place']} with {', '.join(e['people']) or 'nobody'}",
                "subject": ", ".join(e["topics"])[:200] or e["kind"],
                "provenance": {"sources": src, "created_at_ms": self.t0_ms + int((e["t_s"] or e["day"] * 86400) * 1000),
                               "app": self.app, "device": self.device, "method": "inferred",
                               "extractor": "lab/salience-rules-v1", "confidence": e["salience"]}}

    def dump(self, path):
        with open(path, "w") as f:
            for e in self.items.values():
                f.write(json.dumps(e, sort_keys=True) + "\n")
