"""The chronicle as the story that emerges: follow a resident, a family, or the village.

Every line comes from a simulation record; nothing here invents an outcome.
Generated lives are always labelled as generated, and world events keep their
engine status (recorded / alternative / generated), so a reader can never
mistake a villager for a historical figure or a village event for history.
"""

from __future__ import annotations

from . import mind
from . import personality as P
from .village import fmt, ym

STATUS = {"recorded": "RECORD", "alternative": "ALT", "generated": "GEN"}


def short(text: str, n: int = 90) -> str:
    t = text.split(". ")[0].rstrip(".")
    return t if len(t) <= n else t[: n - 1] + "…"


def records_of(v, pid: str) -> list:
    p = v.people[pid]
    out = []
    for r in v.records:
        if pid in r.involved or r.actor == pid or r.target == pid:
            out.append(r)
        elif r.kind == "economy" and r.involved and p.household and pid in r.involved:
            out.append(r)
    return out


def chain(v, rid: str, depth: int = 8) -> list:
    """The causal chain behind a record, oldest first, following the first named cause."""
    by = {r.id: r for r in v.records}
    out, x = [], rid
    while x in by and len(out) < depth:
        r = by[x]
        out.append(r)
        nxt = [c for c in r.cause if c in by]
        x = nxt[0] if nxt else None
    return out[::-1]


def path_to(v, rid: str, targets: set, depth: int = 12) -> list:
    """The causal path from a record back to the nearest record caused by one of `targets` (engine ids), oldest first."""
    by = {r.id: r for r in v.records}
    prev, frontier, seen = {rid: None}, [rid], {rid}
    for _ in range(depth):
        nxt = []
        for x in frontier:
            r = by[x]
            if any(c in targets for c in r.cause):
                path = []
                while x is not None:
                    path.append(by[x])
                    x = prev[x]
                return path
            for c in r.cause:
                if c in by and c not in seen:
                    seen.add(c)
                    prev[c] = x
                    nxt.append(c)
        frontier = nxt
    return []


def card(v, pid: str) -> list[str]:
    p = v.people[pid]
    u = p.died if p.died else v.end
    words = ", ".join(P.words(v.pack, p.persona)) or "unremarkable"
    changed = [f"{k} {p.persona0[k]:.2f}->{p.persona[k]:.2f}" for k in p.persona if abs(p.persona[k] - p.persona0[k]) >= 0.05]
    fate = (f"died {fmt(p.died)} {p.death_cause}, aged {int(p.age(p.died))}" if p.died else
            f"alive in {ym(v.end)[0]}" + (f", away ({p.away})" if p.away else ""))
    lines = [f"{p.name} ({pid})  GENERATED PERSON: not a historical figure",
             f"  born {fmt(p.born)}{' (before the story starts)' if p.born < v.start else ''}; {fate}",
             f"  {v.occupations[p.occupation].get('noun', p.occupation)}, {p.culture}; wants: {p.goal}; standing {p.standing:.2f}",
             f"  nature: {words}" + (f"; changed by life: {', '.join(changed)}" if changed else "")]
    return lines


def family(v, pid: str) -> list[str]:
    p = v.people[pid]
    n = lambda q: f"{v.people[q].name}{' (d. ' + str(ym(v.people[q].died)[0]) + ')' if v.people[q].died else ''}" if q in v.people else q
    out = []
    if p.parents:
        out.append("  parents: " + ", ".join(n(q) for q in p.parents if q in v.people))
    sib = [q.id for q in v.people.values() if q.id != pid and set(q.parents) & set(p.parents)]
    if sib:
        out.append("  siblings: " + ", ".join(n(q) for q in sib))
    if p.spouse:
        out.append("  spouse: " + n(p.spouse))
    if p.children:
        out.append("  children: " + ", ".join(n(q) for q in p.children))
    return out


def descendants(v, pid: str) -> list[str]:
    out, todo = [], list(v.people[pid].children)
    while todo:
        q = todo.pop()
        out.append(q)
        todo.extend(v.people[q].children)
    return out


def connections(v, pid: str, n: int = 6) -> list[str]:
    p = v.people[pid]
    rows = []
    for (a, b), r in v.rels.items():
        if pid in (a, b):
            q = b if a == pid else a
            score = abs(r["affection"]) + r["rivalry"]
            rows.append((score, q, r))
    rows.sort(key=lambda x: -x[0])
    out = []
    for _, q, r in rows[:n]:
        bits = [f"affection {r['affection']:+.2f}", f"trust {r['trust']:.2f}"] + ([f"rivalry {r['rivalry']:.2f}"] if r["rivalry"] >= 0.1 else [])
        mem = [f"{m.kind} {m.weight:.2f}" for m in p.memories if m.about == q and m.kind in ("grievance", "gratitude", "cheated", "suspects", "love")]
        out.append(f"  {v.people[q].name}: " + ", ".join(bits) + (f"; remembers {', '.join(mem)}" if mem else ""))
    for (d, c), x in v.debts.items():
        if d == p.household or c == p.household:
            other = c if d == p.household else d
            who = v.head_of(other)
            out.append(f"  debt: {'owes' if d == p.household else 'is owed'} {x['amount']:.0f} ({x['kind']}) "
                       f"{'to' if d == p.household else 'by'} {who.name if who else other}")
    return out


def legacy(v, pid: str) -> list[str]:
    p = v.people[pid]
    ds = descendants(v, pid)
    alive = [q for q in ds if v.people[q].alive(v.end)]
    strong = sorted(p.memories, key=lambda m: -m.weight)[:4]
    out = [f"  descendants: {len(ds)} born, {len(alive)} alive in {ym(v.end)[0]}"]
    if strong:
        out.append("  carried to the end: " + "; ".join(f"{m.kind}: {short(m.text, 60)}" + ("" if m.true else " (believed, untrue)")
                                                  for m in strong))
    return out


def follow(v, pid: str, until: int | None = None, why: bool = True) -> list[str]:
    """A resident's life as lines: what happened, what they chose and why, what they heard, and what caused it."""
    p = v.people[pid]
    by = {r.id: r for r in v.records}
    lines = card(v, pid) + family(v, pid)
    items = []
    for r in records_of(v, pid):
        if until and r.unit > until:
            continue
        items.append((r.unit, 1, r))
    for wid, b in p.beliefs.items():
        if until and b["unit"] > until:
            continue
        items.append((b["unit"], 0, b))
    items.sort(key=lambda x: (x[0], x[1]))
    lines.append("  story:")
    for u, kind, x in items:
        if kind == 0:
            src = x["source"] + (f" from {v.people[x['from']].name}" if x.get("from") else "")
            tag = "heard" if x["accepted"] else "heard, did not believe"
            wrong = "" if x["true"] else f"  [the record: {short(by[x['record']].text)}]"
            lines.append(f"    {fmt(u):9} {tag} ({src}): {x['text']}{wrong}")
            continue
        r = x
        lab = STATUS.get(r.status, "GEN") if r.kind == "world" else "GEN"
        lines.append(f"    {fmt(u):9} {lab:6} {r.text}")
        if why and r.kind == "decision":
            if r.actor == pid and r.why:
                lines.append(f"              why: {r.why}")
                if r.not_taken:
                    lines.append(f"              {r.not_taken}")
                if r.could_not:
                    lines.append(f"              could not: {'; '.join(r.could_not)}")
            if r.target == pid and r.response_why:
                lines.append(f"              why: {r.response_why}")
            if r.outcome:
                lines.append(f"              rolled: {r.outcome}")
            if r.acting_on:
                lines.append(f"              {r.acting_on}")
            causes = [by[c] for c in r.cause if c in by]
            if causes:
                lines.append("              because: " + " / ".join(short(c.text, 70) for c in causes))
    lines.append("  connections:")
    lines += connections(v, pid)
    lines.append("  legacy:")
    lines += legacy(v, pid)
    return lines


def threads(v, pid: str, n: int = 3) -> list[str]:
    """The longest causal threads running through a person's life, as arrows."""
    mine = [r for r in records_of(v, pid) if r.kind == "decision"]
    chains = sorted((chain(v, r.id) for r in mine), key=lambda c: -len(c))
    out, seen = [], set()
    for c in chains:
        key = tuple(r.id for r in c[-2:])
        if key in seen or len(c) < 3:
            continue
        seen.add(key)
        out.append(f"  {fmt(c[0].unit)} - {fmt(c[-1].unit)}: " + " -> ".join(short(r.text, 48) for r in c))
        if len(out) >= n:
            break
    return out


def life_summary(v, pid: str) -> dict:
    p = v.people[pid]
    acts = [r for r in v.records if r.actor == pid and r.kind == "decision"]
    return {"alive_at_end": p.alive(v.end), "died": ym(p.died)[0] if p.died else None, "cause": p.death_cause,
            "spouse": v.people[p.spouse].name if p.spouse else None, "children": len(p.children),
            "away": p.away, "goal": p.goal, "decisions": len(acts),
            "notable": sorted({r.action for r in acts if r.action not in ("endure", "wait", "keep_to_self", "keep_apart")})[:8]}


def village_summary(v) -> dict:
    from collections import Counter
    dec = [r for r in v.records if r.kind == "decision"]
    return {"people_ever": len(v.people), "alive_at_end": len(v.living(v.end)),
            "births": sum(1 for p in v.people.values() if p.born >= v.start),
            "deaths": Counter(p.death_cause.split(" (")[0] for p in v.people.values() if p.died).most_common(8),
            "marriages": sum(1 for r in dec if r.response == "accept") + sum(1 for r in dec if r.action in ("marry_from_outside", "remarry")),
            "left": Counter(p.away for p in v.people.values() if p.away and p.away != "levy"),
            "decisions": len(dec), "by_category": Counter(r.category for r in dec).most_common(),
            "lords": [v.people[x].name for x in [v.state.get("lord")] if x in v.people]}


# ---------------------------------------------------------------- a household across the century

def holding_changes(v, hid: str) -> list[dict]:
    """Every logged change to a household's land and oxen, from the shared economy's log, with its record."""
    out = []
    for e in v.econ.log:
        k, eff = e.get("kind"), e.get("effect", {})
        if k == "seize_land":
            if e["household"] == hid:
                out.append({"what": "land", "delta": -eff["acres"], "record": e.get("record"), "how": "taken"})
            if e.get("to") == hid:
                out.append({"what": "land", "delta": eff["acres"], "record": e.get("record"), "how": "received"})
        elif k in ("seize_livestock", "sell_livestock"):
            head = eff["head"] if "head" in eff else eff.get("grain_kg", 0) / __import__(
                "history_engine.settlements", fromlist=["param"]).param("ox_price_kg_grain", v.pick)
            if e["household"] == hid:
                out.append({"what": "oxen", "delta": -head, "record": e.get("record"),
                            "how": "sold" if k == "sell_livestock" else "taken"})
            if e.get("to") == hid:
                out.append({"what": "oxen", "delta": head, "record": e.get("record"), "how": "received"})
        elif k == "village" and e.get("household") == hid and e.get("what") in ("land", "oxen"):
            out.append({"what": e["what"], "delta": e.get("acres", e.get("head")), "record": e.get("record"),
                        "how": e.get("from", "village")})
    return out


def household_check(v, hid: str) -> dict:
    """Does the household's year-by-year land and oxen agree with the economy's log? (from founding state)"""
    ch = holding_changes(v, hid)
    found = v.founding.get(hid, {"land": 0.0, "oxen": 0.0})      # a household made later starts with nothing
    land0, oxen0 = found["land"], found["oxen"]
    land_end = v.houses[hid]["land"]
    oxen_end = v.houses[hid]["animals"]
    dl = sum(c["delta"] for c in ch if c["what"] == "land")
    do = sum(c["delta"] for c in ch if c["what"] == "oxen")
    return {"land_start": land0, "land_end": round(land_end, 1), "land_logged_change": round(dl, 1),
            "land_consistent": abs(land0 + dl - land_end) < 0.05,
            "oxen_start": oxen0, "oxen_end": oxen_end, "oxen_logged_change": do,
            "oxen_consistent": abs(oxen0 + do - oxen_end) < 0.05}


def household(v, hid: str, until: int | None = None) -> list[str]:
    """One household across the century: who lived in it, its land, oxen, grain and debts after each
    harvest, and what happened to it and why."""
    h = v.houses[hid]
    hist = [x for x in v.house_history.get(hid, []) if until is None or x["year"] * 12 <= until]
    ever = {p for x in hist for p in x["people"]} | {p.id for p in v.people.values() if p.household == hid}
    st = v.settlement
    out = [f"Household {hid}  GENERATED HOUSEHOLD in {st.name} ({st.status}: {st.note})",
           f"  class {h.hh.cls}, founded as {h['occupation']}; people who ever lived here: {len(ever)}"]
    out.append("  after each harvest:  year  people  land(acres)  oxen  food(months)  goods  owes  owed   head")
    last = None
    for x in hist:
        key = (len(x["people"]), x["land"], x["oxen"], x["owes"], x["owed"])
        if key == last and x["year"] % 10:
            continue
        last = key
        grown = sorted((v.people[p] for p in x["people"] if v.people[p].age(x["year"] * 12 + 8) >= 14),
                       key=lambda q: (q.sex != "m", q.born))
        head = grown[0].name if grown else "-"
        out.append(f"    {x['year']}  {len(x['people']):>6}  {x['land']:>11}  {x['oxen']:>4}  "
                   f"{'' if x['food_months'] is None else x['food_months']:>12}  {x['goods_pm']:>5}  {x['owes']:>4}  {x['owed']:>4}   {head}")
    out.append("  what happened:")
    hh_recs = {e.get("record") for e in v.econ.log if e.get("household") == hid or e.get("to") == hid or e.get("from") == hid}
    lived = {x["year"]: set(x["people"]) for x in v.house_history.get(hid, [])}
    def here(r):                                # people who lived here around the time of the record
        y = ym(r.unit)[0]
        return lived.get(y, set()) | lived.get(y - 1, set()) | lived.get(y + 1, set())
    for r in v.records:
        if until is not None and r.unit > until:
            break
        if r.kind == "world":
            continue
        ppl = here(r)
        mine = r.id in hh_recs or (r.ref and f":{hid}:" in r.ref + ":") or \
            (r.kind == "life" and set(r.involved) & ppl) or \
            (r.kind == "decision" and r.action in INTERESTING and (r.actor in ppl or r.target in ppl))
        if mine:
            out.append(f"    {fmt(r.unit):9} {short(r.text, 140)}")
    chk = household_check(v, hid)
    out.append(f"  check: land {chk['land_start']} -> {chk['land_end']} acres, logged change {chk['land_logged_change']:+} "
               f"({'consistent' if chk['land_consistent'] else 'INCONSISTENT'}); oxen {chk['oxen_start']} -> {chk['oxen_end']}, "
               f"logged {chk['oxen_logged_change']:+} ({'consistent' if chk['oxen_consistent'] else 'INCONSISTENT'})")
    branches = sorted({p.household for p in v.people.values() if p.id in ever and p.household != hid})
    if branches:
        out.append("  members later lived in: " + ", ".join(branches))
    return out


INTERESTING = {"borrow", "lend", "repay_debt", "seize_goods", "forgive_debt", "demand_payment", "sell_animal", "sell_to_pay",
               "work_off", "ask_delay", "migrate", "court", "remarry", "share_land", "take_it_all", "ask_lord_to_judge",
               "ask_lord_for_land", "clear_waste", "go_to_town", "join_retinue", "go", "steal", "ask_help", "withhold_dues"}
