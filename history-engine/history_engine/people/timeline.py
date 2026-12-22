"""Run a people dataset through the History Engine and read lives out of it.

Life events become engine anchors (an overlay, built with
`anchors.apply_overlay`) and are replayed by `engine.run` unchanged. The
engine's clock is unit-agnostic, so this module runs it in **months** (unit =
astronomical year * 12 + month - 1): a death in May 334 BCE then falls after
an April crossing and before a September siege. An event dated only to a year
is placed in July of that year.

Untouched, every life event fires and every life is the recorded one. An
intervention (kill a person, let a person survive, block an event, turn a
battle into a defeat) releases what depended on it; the people it reaches
become agents of the simulation (`agents.py`) from the moment they are
affected or hear about it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..anchors import apply_overlay
from ..engine import Intervention, run
from .data import PRESENT, Dataset, Date, _days

ROUTE_FACTOR = 1.3          # roads are longer than great circles


# ------------------------------------------------------------------- units
def unit(d: Date) -> int:
    ay = d.year + 1 if d.year < 0 else d.year
    return ay * 12 + ((d.month or 7) - 1)


def unit_day(u: int) -> float:
    return math.floor(u / 12) * 365.2425 + (u % 12) * 30.44 + 15


def unit_date(u: int) -> Date:
    ay = math.floor(u / 12)
    return Date(ay - 1 if ay <= 0 else ay, u % 12 + 1)


def km(a: dict, b: dict) -> float:
    la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
    dl = math.radians(b["lon"] - a["lon"])
    c = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(min(1, math.sqrt(c)))


# ------------------------------------------------------------------- anchors
def death_anchor(ds: Dataset, pid: str) -> str | None:
    d = ds.people[pid].get("died")
    if not d or d.get("unknown"):
        return None
    ev = d.get("event")
    if ev and ds.events[ev]["kind"] == "death" and ds.events[ev].get("subject") == pid:
        return "pj:" + ev
    return "pj:death:" + pid


def overlay(ds: Dataset) -> dict:
    """The dataset's events, deaths and conditional births as an engine overlay."""
    anchors = []
    cond_birth = {p for p, rec in ds.people.items() if rec.get("born", {}).get("requires")}

    def links(reqs):
        return [{"anchor": "pj:" + r.split(":")[0], "type": r.split(":")[1], "basis": "inferred",
                 "note": "curator's causal reading"} for r in reqs]

    for e in ds.events.values():
        kind = e["kind"] if e["kind"] in ("battle", "death") else "event"
        persons = list(e["needs"])
        req = links(e["requires"])
        for p in persons:
            if p in cond_birth:
                req.append({"anchor": "pj:birth:" + p, "type": "necessary", "basis": "inferred",
                            "note": "the person must have been born"})
        subject = e["subject"] if kind == "death" else "pj:" + e["id"]
        if kind == "death" and subject not in persons:
            persons.append(subject)
        anchors.append({"id": "pj:" + e["id"], "year": unit(e["start"]), "kind": kind, "subject": subject,
                        "text": e.get("text", e["name"]), "name": e["name"], "requires": req,
                        "persons": persons, "tier": "conditional" if e["requires"] else "hard",
                        "evidence": {"source": "people:" + ds.id, "status": e["status"],
                                     "attested": e.get("attested", []), "resolution": e["start"].resolution}})
    for pid, p in ds.people.items():
        b = p.get("born", {})
        if b.get("requires"):
            anchors.append({"id": "pj:birth:" + pid, "year": unit(b["date"]), "kind": "event",
                            "subject": pid, "text": f"{p['name']} is born.", "requires": links(b["requires"]),
                            "persons": [], "evidence": {"source": "people:" + ds.id, "status": b["status"]}})
        aid = death_anchor(ds, pid)
        if aid and aid.startswith("pj:death:"):
            d = p["died"]
            req = links([f"{d['event']}:necessary"]) if d.get("event") else []
            if pid in cond_birth:
                req.append({"anchor": "pj:birth:" + pid, "type": "necessary", "basis": "inferred",
                            "note": "the person must have been born"})
            anchors.append({"id": aid, "year": unit(d["date"]), "kind": "death", "subject": pid,
                            "text": f"{p['name']} dies.", "requires": req, "persons": [pid],
                            "tier": "conditional" if req else "hard",
                            "evidence": {"source": "people:" + ds.id, "status": d["status"],
                                         "attested": d.get("attested", [])}})
    return {"id": "people:" + ds.id, "title": ds.title, "anchors": anchors}


# ------------------------------------------------------------------- interventions
@dataclass(frozen=True)
class Change:
    """A change to one life.

    kind: `kill` (target person dies at `date`), `survive` (target person's
    recorded death does not happen), `block` (target event does not happen),
    `defeat` (target battle is lost by the side of the event's first commander).
    """

    id: str
    kind: str
    target: str
    date: str = ""
    note: str = ""


def to_engine(ds: Dataset, changes) -> list[Intervention]:
    out = []
    for c in changes:
        if c.kind == "kill":
            out.append(Intervention(c.id, unit(Date.parse(c.date)), "kill_person", c.target, c.note))
        elif c.kind == "survive":
            out.append(Intervention(c.id, 0, "block", death_anchor(ds, c.target), c.note))
        elif c.kind in ("block", "defeat"):
            out.append(Intervention(c.id, 0, "block", "pj:" + c.target, c.note))
        else:
            raise ValueError(c.kind)
    return out


# ------------------------------------------------------------------- recorded positions
class Recorded:
    """Where the record puts each person, from stays, events and `with` spans."""

    def __init__(self, ds: Dataset):
        self.ds = ds
        self.legs: dict[str, list] = {}
        for i, s in enumerate(ds.stays):
            s["index"] = i
            self.legs.setdefault(s["person"], []).append(s)
        self.ev: dict[str, list] = {}
        for e in ds.events.values():
            for p, r in e["roles"].items():
                if r in PRESENT and e.get("place"):
                    self.ev.setdefault(p, []).append(e)
        self.withs: dict[str, list] = {}
        for w in ds.withs:
            self.withs.setdefault(w["person"], []).append(w)

    def where(self, pid: str, day: float, fired=None, depth=0) -> tuple | None:
        """(place id, how) or None when the record is silent."""
        for e in self.ev.get(pid, []):
            if fired is not None and e["id"] not in fired:
                continue
            a, b = Date(e["start"].year, e["start"].month, e["start"].day), \
                Date(e["end_date"].year, e["end_date"].month, e["end_date"].day)   # without the ± span
            if a.first() - 10 <= day <= b.last() + 10:
                return e.get("role_places", {}).get(pid, e["place"]), "event:" + e["id"]
        best = None
        for s in self.legs.get(pid, []):
            if s["from"].first() <= day <= s["to"].last():
                if best is None or s["from"].first() >= best["from"].first():
                    best = s
        if best:
            return best["place"], f"stay:{best['index']}"
        # between two recorded stops less than a year apart: on the road
        legs = self.legs.get(pid, [])
        before = max((s for s in legs if s["to"].last() < day), key=lambda s: s["to"].last(), default=None)
        after = min((s for s in legs if s["from"].first() > day), key=lambda s: s["from"].first(), default=None)
        if before and after and after["from"].first() - before["to"].last() < 150:
            return None, f"between:{before['place']}:{after['place']}"
        if depth < 3:
            for w in self.withs.get(pid, []):
                if w["from"].first() <= day <= w["to"].last():
                    r = self.where(w["leader"], day, fired, depth + 1)
                    if r:
                        return r[0], "with:" + w["leader"] if r[0] else r[1]
        return None

    def leader(self, pid: str, day: float) -> str | None:
        for w in self.withs.get(pid, []):
            if w["from"].first() <= day <= w["to"].last():
                return w["leader"]
        return None


# ------------------------------------------------------------------- timeline
@dataclass
class Timeline:
    name: str
    ds: Dataset
    changes: tuple
    res: object                       # engine Result
    agents: object                    # agents.Agents
    fired: set = field(default_factory=set)       # dataset event ids that happened
    released: dict = field(default_factory=dict)  # dataset event id -> (reason, ref)

    @property
    def recorded(self) -> bool:
        return not self.changes

    def death(self, pid: str) -> tuple | None:
        """(unit, how, event id, status) or None if alive at the end of the run."""
        ref = self.res.dead.get(pid)
        if ref is None:
            return None
        if ref.startswith("gen:") or ref.startswith("alt:") or ref.startswith("iv:"):
            g = self.agents.events_by_id.get(ref) or self._alt(ref)
            return (g["unit"], g["text"], ref, "generated" if ref.startswith("gen:") else "alternative")
        d = self.ds.people[pid]["died"]
        return (unit(d["date"]), d.get("event"), ref, d["status"])

    def _alt(self, ref):
        for e in self.res.chronicle:
            if e["id"] == ref or (ref.startswith("iv:") and e.get("cause") == ref and e["kind"] == "death"):
                return {"unit": e["year"], "text": e["text"]}
        return {"unit": None, "text": "?"}

    def born(self, pid: str) -> bool:
        b = self.ds.people[pid].get("born", {})
        return not b.get("requires") or ("pj:birth:" + pid) in self.res.fired

    def where(self, pid: str, day: float) -> tuple | None:
        return self.agents.where(pid, day)


def simulate(ds: Dataset, changes=(), name="recorded", seed=0, params=None) -> Timeline:
    from .agents import Agents
    anchors = apply_overlay([], overlay(ds))
    world = {"polities": {}, "people": {p: r["name"] for p, r in ds.people.items()}}
    agents = Agents(ds, changes, seed=seed, params=params)
    res = run(anchors, world, to_engine(ds, changes), sim=agents)
    agents.finish()
    fired = {a[3:] for a in res.fired if a.startswith("pj:") and a[3:] in ds.events}
    released = {a[3:]: why for a, why in res.released.items() if a[3:] in ds.events}
    return Timeline(name, ds, tuple(changes), res, agents, fired, released)


def travel_days(a: dict, b: dict, km_per_day: float) -> float:
    return km(a, b) * ROUTE_FACTOR / km_per_day
