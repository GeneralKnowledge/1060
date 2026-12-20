"""Replay anchors year by year, with optional interventions.

Untouched, every anchor fires on its date and the chronicle is recorded
history. An intervention changes one thing; from then on an anchor fires only
if the anchors it requires fired and the polities it needs still exist.
Anything else is released, and the reason is kept so every release can be
traced back to the intervention that caused it.

Released parts of the world are not simulated yet: a polity whose end was
released simply persists, and a realm left without a ruler stays without one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .anchors import Anchor, person_key


@dataclass(frozen=True)
class Intervention:
    """kind: `block` (target = anchor id: that recorded event does not happen),
    `end_polity` (target = polity id: it ceases to exist at the start of `year`),
    `end_reign` (target = reign start anchor id: that reign ends at the start of `year`),
    `kill_person` (target = person id: they die at the start of `year`)."""

    id: str
    year: int
    kind: str
    target: str
    note: str = ""


@dataclass
class Result:
    chronicle: list = field(default_factory=list)
    fired: set = field(default_factory=set)
    released: dict = field(default_factory=dict)   # anchor id -> (reason, ref)
    alive: dict = field(default_factory=dict)      # polity -> area
    rulers: dict = field(default_factory=dict)     # polity -> {reign id: name}
    relations: dict = field(default_factory=dict)  # relation id -> name
    never_applied: list = field(default_factory=list)
    weakened: dict = field(default_factory=dict)   # fired anchor id -> contributing anchors that were lost
    dead: dict = field(default_factory=dict)       # person -> id of what killed them
    vacated: dict = field(default_factory=dict)    # fired anchor id -> roles whose recorded holder was dead
    pressures: list = field(default_factory=list)  # carried through unchanged
    causes: dict = field(default_factory=dict)     # alternative or generated event id -> first cause

    def trace(self, anchor_id: str) -> list | None:
        """Chain of ids from a released anchor back to an intervention, or None
        if the chain does not end at one."""
        chain, cur = [anchor_id], anchor_id
        for _ in range(100000):
            if cur in self.released:
                ref = self.released[cur][1]
            elif cur in self.causes:
                ref = self.causes[cur]
            else:
                return None
            chain.append(ref)
            if ref.startswith("iv:"):
                return chain
            cur = ref
        return None


def _text(a: Anchor, polities: dict) -> str:
    name = polities.get(a.subject, {}).get("name", a.subject)
    d = a.data
    if "text" in d:
        return d["text"]
    if a.kind == "polity_start":
        if d.get("initial"):
            return f"{name} exists at the start of the record."
        src = polities.get(d.get("from", ""), {}).get("name")
        return f"{name} appears" + (f", out of {src}." if src else ".")
    if a.kind == "polity_end":
        return f"{name} ceases to exist."
    if a.kind == "border":
        return f"{name}'s borders change (now {d['area']:,} km2)."
    if a.kind == "reign_start":
        return f"{d['name']} begins to rule {name}."
    if a.kind == "reign_end":
        return f"{d['name']}'s rule of {name} ends."
    if a.kind == "relation_start":
        return f"{d['name']} begins."
    return f"{d['name']} ends."


def run(anchors: list[Anchor], world: dict, interventions: list[Intervention] = (), sim=None,
        until: int | None = None) -> Result:
    """`sim` is an optional Simulation Core (see sim.py). It is told what fires
    and what is released, may take over polities whose rulership has left the
    record, and is stepped once a year. `until` stops the run early."""
    res = Result()
    res.pressures = list(world.get("pressures", []))
    polities = world["polities"]
    by_id = {a.id: a for a in anchors}
    blocked = {iv.target: "iv:" + iv.id for iv in interventions if iv.kind == "block"}
    for iv in interventions:
        if iv.kind == "block" and iv.target not in by_id:
            res.never_applied.append(iv.id)
    timed: dict[int, list] = {}
    for iv in interventions:
        if iv.kind != "block":
            timed.setdefault(iv.year, []).append(iv)
    gone: dict[str, str] = {}        # polity -> id of what removed it
    cut_short: dict[str, str] = {}   # end anchor id -> id of what ended it early
    rel_parts: dict[str, tuple] = {}

    def alt(year, kind, subject, text, cause, entities):
        eid = f"alt:{kind}:{subject}:{year}"
        res.causes[eid] = cause
        res.chronicle.append({"id": eid, "year": year, "kind": kind,
                              "subject": subject, "text": text, "status": "alternative",
                              "cause": cause, "entities": entities})
        return eid

    def end_reign(pid, rid, year, cause):
        name = res.rulers[pid].pop(rid)
        cut_short[rid + ":end"] = cause
        pname = polities.get(pid, {}).get("name", pid)
        eid = alt(year, "reign_end", rid, f"{name}'s rule of {pname} ends early.", cause, [pid])
        if sim:
            sim.vacancy(pid, eid, year)

    def end_person_reigns(person, year, cause):
        for pid in sorted(res.rulers):
            for rid in sorted(res.rulers[pid]):
                if f":reign:{person}:" in rid and not rid.endswith(":gen"):
                    end_reign(pid, rid, year, cause)

    def end_relation(rid, year, cause):
        name = res.relations.pop(rid)
        cut_short[rid + ":end"] = cause
        alt(year, "relation_end", rid, f"{name} ends early.", cause, list(rel_parts.get(rid, ())))

    def remove_polity(pid, year, cause, recorded):
        res.alive.pop(pid, None)
        gone[pid] = cause
        for rid in sorted(res.rulers.get(pid, {})):
            end_reign(pid, rid, year, cause)
        if not recorded:
            for rid in sorted(r for r, parts in rel_parts.items()
                              if pid in parts and r in res.relations):
                end_relation(rid, year, cause)

    def apply(iv: Intervention):
        cause = "iv:" + iv.id
        if iv.kind == "end_polity" and iv.target in res.alive:
            name = polities.get(iv.target, {}).get("name", iv.target)
            alt(iv.year, "polity_end", iv.target, f"{name} ceases to exist.", cause, [iv.target])
            remove_polity(iv.target, iv.year, cause, recorded=False)
        elif iv.kind == "kill_person" and iv.target not in res.dead:
            res.dead[iv.target] = cause
            name = world.get("people", {}).get(iv.target, iv.target)
            alt(iv.year, "death", iv.target, f"{name} dies.", cause, [])
            for pid in sorted(res.rulers):
                for rid in sorted(res.rulers[pid]):
                    if f":reign:{iv.target}:" in rid:
                        end_reign(pid, rid, iv.year, cause)
        elif iv.kind == "end_reign":
            a = by_id.get(iv.target)
            rid = iv.target.rsplit(":", 1)[0]
            if a and rid in res.rulers.get(a.subject, {}):
                end_reign(a.subject, rid, iv.year, cause)
            else:
                res.never_applied.append(iv.id)
        else:
            res.never_applied.append(iv.id)

    def why_released(a: Anchor) -> tuple | None:
        if a.id in blocked:
            return ("blocked", blocked[a.id])
        if sim:
            ref = sim.supersedes(a)
            if ref:
                return ("superseded", ref)
        for r in a.requires:
            if r not in res.fired:
                return ("requires", r)
        for person in a.persons:
            if person in res.dead and not (a.kind == "death" and res.dead[person] == a.id):
                return ("person_dead", res.dead[person])
        if a.kind == "death" and a.subject in res.dead:
            return ("already_dead", res.dead[a.subject])
        for p in a.alive:
            if p not in res.alive:
                if p in gone:
                    return ("not_alive", gone[p])
                return ("not_alive", next((r for r in a.requires if r in res.released), a.id))
        if a.id in cut_short:
            return ("ended_early", cut_short[a.id])
        if a.kind == "polity_start" and a.subject in res.alive:
            return ("already_exists", next((r for r in a.requires if r in res.released), a.id))
        return None

    years = sorted({a.year for a in anchors} | set(timed))
    if sim:
        years = list(range(years[0], years[-1] + 1))
        sim.attach(res, world, end_person_reigns)
    i = 0
    for year in years:
        if until is not None and year > until:
            break
        for iv in sorted(timed.get(year, []), key=lambda v: v.id):
            apply(iv)
        todo = []
        while i < len(anchors) and anchors[i].year == year:
            todo.append(anchors[i])
            i += 1
        # Within a year an anchor waits for anything it requires that is also
        # due this year, whatever the usual order of kinds says.
        queue = []
        while todo:
            undecided = {a.id for a in todo}
            ready = [a for a in todo if not any(r in undecided for r in a.requires + a.soft)]
            # a death waits for everything else that year which needs the person alive
            needed = {p for a in todo if a.kind != "death" for p in a.persons}
            ready = [a for a in ready if not (a.kind == "death" and a.subject in needed)] or ready
            if not ready:          # a cycle in the record: keep the usual order
                ready = todo[:1]
            queue.append(ready[0])
            todo.remove(ready[0])
        for a in queue:
            why = why_released(a)
            if why:
                res.released[a.id] = why
                if sim:
                    sim.released(a, year)
                continue
            res.fired.add(a.id)
            if a.kind in ("polity_start", "border"):
                res.alive[a.subject] = a.data["area"]
                gone.pop(a.subject, None)
            elif a.kind == "polity_end":
                remove_polity(a.subject, year, a.id, recorded=True)
            elif a.kind == "reign_start":
                res.rulers.setdefault(a.subject, {})[a.id.rsplit(":", 1)[0]] = a.data["name"]
            elif a.kind == "reign_end":
                res.rulers.get(a.subject, {}).pop(a.id.rsplit(":", 1)[0], None)
            elif a.kind == "relation_start":
                res.relations[a.subject] = a.data["name"]
                rel_parts[a.subject] = tuple(a.data["components"])
            elif a.kind == "relation_end":
                res.relations.pop(a.subject, None)
            elif a.kind == "death":
                res.dead[a.subject] = a.id
            lost = [r for r in a.soft if r in res.released]
            if lost:
                res.weakened[a.id] = lost
            # A role holder who is dead does not stop the event: someone else fills the role.
            open_roles = [{"person": r["person"], "role": r["role"], "cause": res.dead[person_key(r["person"])]}
                          for r in a.data.get("roles", ()) if not r["needed"] and person_key(r["person"]) in res.dead
                          and not (a.kind == "death" and person_key(r["person"]) == a.subject)]
            entry = {"id": a.id, "year": year, "kind": a.kind, "subject": a.subject,
                     "text": _text(a, polities), "status": "recorded",
                     "cause": list(a.requires), "tier": a.tier, "evidence": a.evidence,
                     "entities": sorted({a.subject, *a.alive} & set(polities))}
            if a.data.get("roles"):
                entry["roles"] = list(a.data["roles"])
            if open_roles:
                res.vacated[a.id] = open_roles
                entry["vacated_roles"] = open_roles
                entry["text"] += " (" + "; ".join(f"{r['role']} filled by someone other than {r['person']}" for r in open_roles) + ")"
            res.chronicle.append(entry)
        if sim:
            sim.step(year)
    res.rulers = {p: r for p, r in res.rulers.items() if r}
    return res


def compare(base: Result, alt: Result) -> dict:
    """What an alternative run changed relative to the untouched run."""
    alt_ids = {e["id"] for e in alt.chronicle}
    lost = [e for e in base.chronicle if e["id"] not in alt_ids]
    new = [e for e in alt.chronicle if e["status"] == "alternative"]
    years = [e["year"] for e in lost + new]
    untraced = [a for a in alt.released if alt.trace(a) is None]
    return {
        "first_divergence": min(years) if years else None,
        "recorded_events_that_did_not_happen": len(lost),
        "alternative_events": len(new),
        "lost_by_kind": _count(e["kind"] for e in lost),
        "polities_only_in_alternative": sorted(set(alt.alive) - set(base.alive)),
        "polities_only_in_recorded": sorted(set(base.alive) - set(alt.alive)),
        "polities_touched": sorted({p for e in lost for p in e["entities"]}),
        "weakened_events": dict(alt.weakened),
        "roles_vacated": dict(alt.vacated),
        "untraced_releases": untraced,
    }


def _count(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))
