"""The shared activity and consequence contract (the Working Village, milestone 1).

Every activity, whether ploughing, milling, a smith's repair, a summons to the fyrd or (later) a
marriage, an apprenticeship or a journey, runs through the same lifecycle and changes the world
only through the same small set of consequences. Activities differ in their content (the pack's
`[[activity]]` entries and the code that knows one domain, such as `village.battle_outcome`), not in
how their effects reach people.

Lifecycle (`STAGES`), each stage a moment that can leave a record:

    opportunity   something becomes possible or necessary (a field needs ploughing, a summons comes)
    decision      a person chooses whether and how to take part (`mind.decide`, or the weekly choice)
    participation they do it; while they do, they are not available for anything else
    outcome       success, failure, interruption, conflict, reward or loss
    recovery      people react: help, blame, heal, pay, exploit, remember
    persistence   what stays: conditions, memories, obligations, skills, standing

Consequences (`KINDS`). Every one is applied by `Consequences.apply`, which writes it to the
consequence ledger with the record that caused it, so any change to a person, a household or a
relationship can be traced back:

    resource      a household's food, goods (silver), land or animals, through the shared economy
    condition     a persistent circumstance opened or closed: wounded, maimed, tools_worn, mill_broken...
    person        health, a skill, a personality dimension (direction x the person's own amount), standing,
                  stress, fatigue, a flag
    memory        something remembered, with a weight, about someone or something
    relationship  a change in how two people stand (affection, trust, rivalry; directed in milestone 3)
    obligation    a debt, duty or promise created, fulfilled or broken
    news          a person comes to know (or believe) something
    availability  a person is away or unable to work until some month, and why

Conditions are first-class: `{id, kind, subject, since, record, until, closed, closed_by}`. Activities
read them through `cond:<kind>` paths (person or household) and situations can require them. A
condition stays open until something closes it (recovery, repair, payment), so a single event can
shape decisions years later.

The rule (from the design review): the simulation does not generate stories by creating events; it lets
people pursue their lives in a world where anything they do can change what happens next. Propagation must
be causal: every meaningful change names its reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

STAGES = ("opportunity", "decision", "participation", "outcome", "recovery", "persistence")
KINDS = ("resource", "condition", "person", "memory", "relationship", "obligation", "news", "availability")


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class Condition:
    id: str
    kind: str                 # wounded, maimed, tools_worn, mill_broken, house_failing, ...
    subject: str              # a person id, a household id or a place id
    since: int
    record: str               # the record that opened it
    note: str = ""
    until: int | None = None  # expected end, if any (a wound heals; a debt falls due)
    closed: int | None = None
    closed_by: str = ""       # the record that closed it


@dataclass
class Instance:
    """One running activity: who, where, which stage, and the record of each stage reached."""
    id: str
    activity: str
    people: list
    place: str
    start: int
    end: int | None = None
    stage: str = "opportunity"
    records: dict = field(default_factory=dict)      # stage -> record id
    outcome: str = ""


class Consequences:
    """The one door through which activities change the world. `v` is the Village."""

    def __init__(self, v):
        self.v = v
        self.ledger: list[dict] = []
        self.conditions: dict[str, Condition] = {}
        self.instances: dict[str, Instance] = {}
        self._n = 0

    # ---- the ledger

    def _log(self, kind: str, record: str, **kw) -> dict:
        e = {"kind": kind, "record": record, "unit": self.v.now, **kw}
        self.ledger.append(e)
        return e

    # ---- conditions

    def open(self, kind: str, subject: str, record: str, note: str = "", until: int | None = None) -> Condition:
        cur = self.current(kind, subject)
        if cur:
            return cur
        self._n += 1
        c = Condition(f"cond:{kind}:{subject}:{self.v.now}:{self._n}", kind, subject, self.v.now, record, note, until)
        self.conditions[c.id] = c
        self._log("condition", record, action="open", condition=c.id, what=kind, subject=subject)
        return c

    def close(self, kind: str, subject: str, record: str) -> Condition | None:
        c = self.current(kind, subject)
        if c:
            c.closed, c.closed_by = self.v.now, record
            self._log("condition", record, action="close", condition=c.id, what=kind, subject=subject)
        return c

    def current(self, kind: str, subject: str) -> Condition | None:
        for c in self.conditions.values():
            if c.kind == kind and c.subject == subject and c.closed is None:
                return c
        return None

    def has(self, kind: str, subject: str) -> int:
        return int(self.current(kind, subject) is not None)

    def open_conditions(self, kind: str | None = None) -> list[Condition]:
        return [c for c in self.conditions.values() if c.closed is None and (kind is None or c.kind == kind)]

    # ---- people

    def person(self, p, what: str, delta: float, record: str, lo: float = 0.0, hi: float = 1.0) -> float:
        """health, standing, stress, fatigue (flags), or a skill. Returns the new value."""
        if what in p.skills:
            old = p.skills[what]
            p.skills[what] = round(clamp(old + delta, 0.02, 0.98), 2)
            new = p.skills[what]
        elif what == "fatigue":
            old = p.counters.get("fatigue", 0.0)
            new = p.counters["fatigue"] = round(clamp(old + delta, lo, hi), 2)
        else:
            old = getattr(p, what)
            new = round(clamp(old + delta, lo, hi), 2)
            setattr(p, what, new)
        if new != old:
            self._log("person", record, person=p.id, what=what, old=old, new=new)
        return new

    def drift(self, p, table: dict, key: tuple, record: str) -> list[str]:
        """Experience moves personality. The table gives a direction for a kind of experience; how far it
        moves this person is their own (a roll between half and one and a half)."""
        out = []
        for k, d in sorted(table.items()):
            x = d * (0.5 + self.v.roll("drift", p.id, k, *key)) * self.v.p.get("drift", 1.0)
            old = p.persona[k]
            p.persona[k] = round(clamp(old + x, 0.02, 0.98), 2)
            if p.persona[k] != old:
                out.append(f"{k} {old:.2f}->{p.persona[k]:.2f}")
                self._log("person", record, person=p.id, what="persona:" + k, old=old, new=p.persona[k])
        return out

    def flag(self, p, name: str, value, record: str):
        p.flags[name] = value
        p.flags[name + "#rec"] = record
        self._log("person", record, person=p.id, what="flag:" + name, new=value)

    # ---- memory, relationships, news, availability

    def memory(self, p, kind: str, about: str | None, record: str, weight: float, text: str, true: bool = True):
        """Remember something. A strong enough memory of some kinds (`[life.memory]` in the pack: cheated,
        grievance, gratitude, fear) is also an experience that moves personality."""
        from . import mind
        mind.remember(p, kind, about, record, self.v.now, weight, text, true)
        self._log("memory", record, person=p.id, what=kind, about=about, weight=round(weight, 3))
        m = self.v.pack.get("life", {}).get("memory", {}).get(kind)
        if m and weight >= m.get("min_weight", 0.3):
            self.life(p, m["event"], record, (kind, about or "", record))

    def life(self, p, event: str, record: str, key: tuple = ()) -> list[str]:
        """A major life event moves personality by the pack's `[life.<event>]` direction, times the person's
        own amount. Returns the changes, e.g. for a record's outcome."""
        table = self.v.pack.get("life", {}).get(event)
        if not table or not p.alive(self.v.now):
            return []
        self._log("person", record, person=p.id, what="life:" + event)
        n = p.counters.get("life:" + event, 0)
        p.counters["life:" + event] = n + 1
        fade = 1.0 / (1.0 + n / 2.0)            # the third hunger moves a person less than the first
        return self.drift(p, {k: x * fade for k, x in table.items() if isinstance(x, (int, float))},
                          (event,) + key, record)

    def relationship(self, a: str, b: str, what: str, delta: float, record: str, lo: float = -1.0, hi: float = 1.0):
        r = self.v.rel(a, b)
        old = r.get(what, 0.0)
        r[what] = round(clamp(old + delta, lo, hi), 2)
        r["last"] = record
        if r[what] != old:
            self._log("relationship", record, a=a, b=b, what=what, old=old, new=r[what])

    def news(self, p, w: dict, source: str, record: str, teller: str | None = None):
        self.v.learn(p, w, self.v.now, source, teller)
        self._log("news", record, person=p.id, what=w["id"], source=source)

    def availability(self, p, away: str | None, record: str, until: int | None = None):
        old = p.away
        p.away = away
        if away is not None and old != away:
            p.away_since = self.v.now
        if until is not None:
            p.flags["away_until"] = until
        self._log("availability", record, person=p.id, old=old, new=away, until=until)

    # ---- resources and obligations go through the shared economy

    def resource(self, hid: str, what: str, kg: float, record: str):
        """food or goods, in kg, for outcomes the economy has no action for. Logged twice: in the economy's
        own log (for the grain audit) and here (for the causal ledger)."""
        self.v.adjust(hid, kg, "goods" if what == "goods" else "food", record)
        self._log("resource", record, household=hid, what=what, kg=round(kg, 1))

    def act(self, action: dict, record: str) -> dict:
        r = self.v.act(action, record)
        self._log("resource", record, action=action["kind"], effect=r.get("effect", {}))
        return r

    def obligation(self, debtor_hid: str, creditor_hid: str, kind: str, kg: float, record: str, due_year: int,
                   note: str = "") -> str:
        from .. import settlements as S
        hh = self.v.econ.household(debtor_hid)
        self._n += 1
        oid = f"{debtor_hid}:{kind}:{self.v.now}:{self._n}"
        hh.obligations.append(S.Obligation(creditor_hid, kind, round(kg, 1), due_year, 9, id=oid, note=note))
        self.v.ob_rec[oid] = record
        self._log("obligation", record, action="create", obligation=oid, debtor=debtor_hid, creditor=creditor_hid,
                  what=kind, kg=round(kg, 1))
        return oid

    # ---- instances (the lifecycle of one activity)

    def begin(self, activity: str, people: list, place: str, record: str, stage: str = "opportunity") -> Instance:
        self._n += 1
        i = Instance(f"act:{activity}:{self.v.now}:{self._n}", activity, list(people), place, self.v.now, stage=stage,
                     records={stage: record})
        self.instances[i.id] = i
        return i

    def stage(self, inst: Instance, stage: str, record: str, outcome: str = ""):
        assert stage in STAGES, stage
        inst.stage = stage
        inst.records[stage] = record
        if outcome:
            inst.outcome = outcome
        if stage == "persistence":
            inst.end = self.v.now

    # ---- measures

    def summary(self) -> dict:
        from collections import Counter
        by = Counter(e["kind"] for e in self.ledger)
        rel_records = {e["record"] for e in self.ledger if e["kind"] == "relationship"}
        return {"consequences": dict(sorted(by.items())),
                "relationship_changes": by.get("relationship", 0),
                "records_changing_relationships": len(rel_records),
                "conditions_opened": sum(1 for _ in self.conditions.values()),
                "conditions_open_at_end": dict(Counter(c.kind for c in self.open_conditions())),
                "conditions_by_kind": dict(Counter(c.kind for c in self.conditions.values())),
                "unrecorded": sum(1 for e in self.ledger if not e["record"])}
