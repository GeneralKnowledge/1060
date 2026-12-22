"""The world feed contract: validation for the files the simulation side writes and the atlas client reads.

Spec: docs/living-atlas-architecture.md, "The world feed". This module is the executable form of that spec. It
needs nothing beyond the standard library, so the simulation side, the tests and CI can all run it.

    python -m history_engine.atlas.feed atlas_client/data      # prints problems, exit 1 if any

Covers `atlas-village/1` (what is written today) and the `atlas-feed/2` additions when present (`appearance` on
people, `day_plans`). Rules checked:

- required fields and their types, per file and per object kind; optional fields typed when present;
- ids unique within their kind; every reference resolves (household, building, possessor, activity place,
  person) except record causes, which may name a record outside the feed's window or a non-record cause;
- time: `unit` = year * 12 + month index (0 = January); weeks ordered and indexed from 0; within a month,
  records in id order; a person's day-plan entries ordered, non-overlapping and inside the day;
- every world object carries one provenance and one coverage label from the feed's label lists;
- state (what is true at a time: `months[].state`, `weeks`) is kept apart from events (`records`): a state entry
  never carries a record's fields, and records never carry state.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SCHEMAS = {"atlas-village/1", "atlas-feed/2"}
NUM = (int, float)
ID = re.compile(r"^[A-Za-z0-9_.:\-]+$")
CAUSE = re.compile(r"^(v|r|roll|fact|start|news|cmd)(:[A-Za-z0-9_.:\-]+)?$")
VERBS = {"working", "visiting", "travelling", "resting", "attending", "sleeping", "away", "eating", "meeting"}
DAYS_PER_WEEK = 7

# kind -> required fields (beyond id, kind, provenance, coverage, coverage_note, placed_by)
OBJECT_FIELDS = {
    "place": {"name": str, "pos": list},
    "road": {"points": list},
    "river": {"points": list, "width": NUM},
    "green": {"polygon": list},
    "common": {"polygon": list},
    "spot": {"pos": list},
    "house": {"household": str, "pos": list, "size": list},
    "hall": {"household": str, "pos": list, "size": list},
    "mill": {"pos": list},
    "church": {"pos": list},
    "parcel": {"polygon": list, "acres": NUM, "possessor": str},
}
PERSON_FIELDS = {"id": str, "name": str, "sex": str, "born": int, "household": str}
HOUSEHOLD_FIELDS = {"id": str, "kind": str, "class": str, "building": (str, type(None))}   # null: no house
RECORD_FIELDS = {"id": str, "kind": str, "text": str, "causes": list, "category": str}
STATE_KEYS = {"people", "buildings", "parcels", "beliefs", "watches", "objects"}
APPEARANCE = {"identity_seed": str, "age_band": str, "sex": str, "wealth_band": str, "occupation": (str, type(None))}


def _need(obj: dict, fields: dict, where: str, out: list) -> None:
    for k, t in fields.items():
        if k not in obj:
            out.append(f"{where}: missing {k}")
        elif not isinstance(obj[k], t) or (t is int and isinstance(obj[k], bool)):
            out.append(f"{where}: {k} should be {getattr(t, '__name__', t)}, is {type(obj[k]).__name__}")


def validate(world: dict, months: dict, weeks: dict, days: dict | None = None) -> list[str]:
    """days: the day plans when they come in their own file (days.json's `day_plans`), else weeks['day_plans']."""
    out: list[str] = []
    for name, doc in (("world", world), ("months", months), ("weeks", weeks)):
        if doc.get("schema") not in SCHEMAS:
            out.append(f"{name}: unknown schema {doc.get('schema')!r}")
    if len({d.get("schema") for d in (world, months, weeks)}) != 1:
        out.append("files carry different schemas")
    labels = world.get("labels", {})
    prov, cov = set(labels.get("provenance", [])), set(labels.get("coverage", []))
    if not prov or not cov:
        out.append("world: labels.provenance and labels.coverage are required")

    objects: dict = {}
    for o in world.get("objects", []):
        oid, kind = o.get("id"), o.get("kind")
        where = f"object {oid}"
        if not isinstance(oid, str) or not ID.match(oid):
            out.append(f"{where}: bad id")
            continue
        if oid in objects:
            out.append(f"{where}: duplicate id")
        objects[oid] = o
        _need(o, {"kind": str, "coverage_note": str, "placed_by": str}, where, out)
        if o.get("provenance") not in prov:
            out.append(f"{where}: provenance {o.get('provenance')!r} not in labels")
        if o.get("coverage") not in cov:
            out.append(f"{where}: coverage {o.get('coverage')!r} not in labels")
        if kind in OBJECT_FIELDS:
            _need(o, OBJECT_FIELDS[kind], where, out)
        if "state" in o and not isinstance(o["state"], dict):
            out.append(f"{where}: state should be an object")

    households: dict = {}
    for h in world.get("households", []):
        _need(h, HOUSEHOLD_FIELDS, f"household {h.get('id')}", out)
        if h.get("id") in households:
            out.append(f"household {h.get('id')}: duplicate id")
        households[h.get("id")] = h
        if h.get("building") is not None and h.get("building") not in objects:
            out.append(f"household {h.get('id')}: building {h.get('building')} is not a world object")
    for o in objects.values():
        for ref in ("household", "possessor"):
            if ref in o and o[ref] not in households:
                out.append(f"object {o['id']}: {ref} {o[ref]} is not a household")

    people: dict = {}
    for p in world.get("people", []):
        where = f"person {p.get('id')}"
        _need(p, PERSON_FIELDS, where, out)
        if p.get("id") in people:
            out.append(f"{where}: duplicate id")
        people[p.get("id")] = p
        if p.get("household") not in households:
            out.append(f"{where}: household {p.get('household')} is not in the feed")
        if "appearance" in p:                                    # atlas-feed/2
            a = p["appearance"]
            _need(a, APPEARANCE, f"{where} appearance", out)
            if a.get("identity_seed") != p.get("id"):
                out.append(f"{where}: appearance.identity_seed must be the person id (identity never follows the household)")

    units = sorted(int(u) for u in months.get("months", {}))
    for u in units:
        mo = months["months"][str(u)]
        where = f"month {u}"
        if set(mo.get("state", {})) - STATE_KEYS:
            out.append(f"{where}: unknown state keys {sorted(set(mo['state']) - STATE_KEYS)}")
        for pid in mo.get("state", {}).get("people", {}):
            if pid not in people:
                out.append(f"{where}: state for unknown person {pid}")
        for bid in mo.get("state", {}).get("buildings", {}):
            if bid not in objects:
                out.append(f"{where}: state for unknown building {bid}")
        for oid, ch in mo.get("state", {}).get("objects", {}).items():   # world-object changes, each with its cause
            if oid not in objects:
                out.append(f"{where}: change to unknown object {oid}")
            for what, c in ch.items():
                if not isinstance(c, dict) or not {"from", "to", "record"} <= set(c):
                    out.append(f"{where}: change {oid}.{what} needs from, to and record")
        for pid, s in mo.get("state", {}).get("people", {}).items():
            if "appearance" in s:
                _need(s["appearance"], APPEARANCE, f"{where} {pid} appearance", out)
                if s["appearance"].get("identity_seed") != pid:
                    out.append(f"{where} {pid}: appearance.identity_seed must be the person id")
            if "causes" in s or "text" in s:
                out.append(f"{where}: a state entry carries event fields")
        last = -1
        for r in mo.get("records", []):
            _need(r, RECORD_FIELDS, f"record {r.get('id')}", out)
            n = int(str(r.get("id", "x:-1")).rsplit(":", 1)[-1]) if str(r.get("id", "")).rsplit(":", 1)[-1].isdigit() else -1
            if n < last:
                out.append(f"{where}: records out of order at {r.get('id')}")
            last = max(last, n)
            for c in r.get("causes", []):
                if not isinstance(c, str) or not CAUSE.match(c):
                    out.append(f"record {r.get('id')}: cause {c!r} is not a reference")
            for ref in ("actor", "target"):
                v = r.get(ref)
                if isinstance(v, str) and v.startswith("gen:") and v not in people:
                    out.append(f"record {r.get('id')}: {ref} {v} is not in the feed")

    wk = weeks.get("weeks", [])
    for i, w in enumerate(wk):
        if w.get("index") != i:
            out.append(f"week {i}: index {w.get('index')}")
        if i and (w["unit"], w["week"]) <= (wk[i - 1]["unit"], wk[i - 1]["week"]):
            out.append(f"week {i}: not after the week before")
        if units and w.get("unit") not in units:
            out.append(f"week {i}: unit {w.get('unit')} has no month")
    for k, acts in weeks.get("activity", {}).items():
        if not k.isdigit() or int(k) >= len(wk):
            out.append(f"activity for unknown week {k}")
        for a in acts:
            if a[0] not in people:
                out.append(f"week {k}: activity for unknown person {a[0]}")
            if a[3] not in objects:
                out.append(f"week {k}: activity place {a[3]} is not a world object")
    for pid in list(weeks.get("gone", {})) + list(weeks.get("residence", {})):
        if pid not in people:
            out.append(f"weeks: unknown person {pid}")

    for key, plans in (days if days is not None else weeks.get("day_plans", {})).items():   # "<week>:<day 0-6>"
        wk_s, _, d_s = key.partition(":")
        if not (wk_s.isdigit() and d_s.isdigit() and int(wk_s) < len(wk) and int(d_s) < DAYS_PER_WEEK):
            out.append(f"day plan {key}: key must be <week index>:<day 0-6> of a week in the feed")
        for pid, entries in plans.items():
            where = f"day plan {key} {pid}"
            if pid not in people:
                out.append(f"{where}: unknown person")
            end = 0.0
            for e in entries:
                _need(e, {"start": NUM, "end": NUM, "verb": str, "place": str}, where, out)
                if not (0 <= e.get("start", -1) < e.get("end", -1) <= 24):
                    out.append(f"{where}: times must satisfy 0 <= start < end <= 24 (hours)")
                if abs(e.get("start", 0) - end) > 1e-6:
                    out.append(f"{where}: entries must follow on without gaps or overlaps ({end} then {e.get('start')})")
                end = e.get("end", end)
                if e.get("verb") not in VERBS:
                    out.append(f"{where}: unknown verb {e.get('verb')!r}")
                if e.get("place") not in objects and e.get("verb") != "away":
                    out.append(f"{where}: place {e.get('place')} is not a world object")
                if "target" in e and e["target"] not in people and e["target"] not in objects and e.get("verb") != "away":
                    out.append(f"{where}: target {e['target']} is neither a person nor an object")
                for ref in [e.get("from"), e.get("to")] + list(e.get("route") or []):
                    if ref is not None and ref not in objects:
                        out.append(f"{where}: walk names {ref}, not a world object")
            if entries and abs(end - 24) > 1e-6:
                out.append(f"{where}: the day must run to 24 h")
    return out


def load(folder: str | Path) -> tuple:
    d = Path(folder)
    docs = [json.loads((d / f"{n}.json").read_text()) for n in ("world", "months", "weeks")]
    days = json.loads((d / "days.json").read_text())["day_plans"] if (d / "days.json").exists() else None
    return (*docs, days)


def main(argv: list[str]) -> int:
    problems = validate(*load(argv[0] if argv else "atlas_client/data"))
    for p in problems[:200]:
        print(p)
    print(f"{len(problems)} feed problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
