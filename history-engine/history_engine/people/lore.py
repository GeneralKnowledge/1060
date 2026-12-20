"""Traditions, sacred places and stories: what people make of what happened, and how it passes between them.

Religion here is not a list of faiths with doctrines. It is what people inherit, tell, believe and do. The world
keeps its records of what happened (a child lost and found by a shepherd); people keep stories about it, and a
story changes as it is retold, bent toward what the teller already believes. The original record is never
rewritten: every version of a story points to the version it was told from, and the first version points to the
record of the happening, so a myth can be traced back through its tellings to what the world recorded.

R0, the starting world (`found`): a few sacred places (a spring, a stone, an old tree, a barrow), each with one or
two happenings in the generations before the story starts (records dated before the start, marked generated).
Each founding household holds its own family version of each place's story, retold down the generations in the
reading its upbringing leans to (pack [lore] leaning: saint, spirit, ancestor, natural); families that hold to a
place's spirit claim to keep it, and the priest has lately preached the Church's reading against the old one.
Each person holds what they believe of each story they know: the version, the reading they take from it, how
sure they are, and where they had it. Belief and practice are kept apart: someone may leave an offering because
their family does, without believing.

R1, telling (`month`): people who meet at work, and elders at the hearth in winter, tell stories they know. A
retelling may drop a detail, add one, or be bent to the teller's own reading if they are sure of it; that makes a
new version, with its teller, listener and what changed. The listener takes it or doubts it by their trust in
the teller, kinship, what they already believe and how sharp they are: never by whether it is true. What they
come to believe is read by decisions through `lore.<reading>` (the strongest story they hold in that reading), and
a decision so moved cites the record of how they came to believe it.

The simulation never decides whether a supernatural reading is right. It records who believes what, and why.
"""
from __future__ import annotations

from .personality import stable_rng


def cfg(v) -> dict:
    return v.pack.get("lore", {})


def _rng(v, *key):
    return stable_rng(v.pack["pack"]["id"], "lore", v.world_seed, *key)


# ---------------------------------------------------------------- versions

def text_of(v, ver: dict) -> str:
    """A version as it would be told: the happening, then what the teller says did it, then the details."""
    L = v.lore
    pl = L["places"][ver["place"]]["name"]
    ev = cfg(v)["event"][ver["event"]]
    fill = lambda s: s.format(place=pl, who=ver["who"])
    out = fill(ev["what"]) + "; " + fill(ev[ver["reading"]])
    if ver["details"]:
        out += " (" + "; ".join(ver["details"]) + ")"
    return out[0].upper() + out[1:] + "."


def _new_version(v, story: str, parent: dict | None, *, reading, details, teller=None, listener=None, unit=0,
                 record=None, household=None) -> dict:
    L = v.lore
    st = L["stories"][story]
    n = len(st["versions"])
    base = parent or {}
    ver = {"id": f"{story}:v{n}", "story": story, "parent": base.get("id"), "place": st["place"], "event": st["event"],
           "who": st["who"], "reading": reading, "details": list(details), "teller": teller, "listener": listener,
           "unit": unit, "record": record, "household": household,
           "changed": [k for k, x in (("reading", reading != base.get("reading", reading)),) if x]
           + [f"added: {d}" for d in details if d not in base.get("details", [])]
           + [f"dropped: {d}" for d in base.get("details", []) if d not in details]}
    st["versions"].append(ver["id"])
    L["versions"][ver["id"]] = ver
    return ver


def retell(v, story: str, ver: dict, reading: str, conf: float, social: float, key: tuple) -> tuple[str, list]:
    """How a teller passes a version on: details forgotten or added, and bent to their own reading if they are
    sure of it. Returns the reading and details told (unchanged if nothing changed)."""
    c = cfg(v)
    r = _rng(v, "retell", story, *key)
    details = [d for d in ver["details"] if r.random() >= c.get("drop_detail", 0.25)]
    if r.random() < c.get("add_detail", 0.12) * (0.5 + social):
        pool = [d for d in c.get("details", []) if d not in details]
        if pool:
            details.append(pool[int(r.random() * len(pool))])
    told = ver["reading"]
    if reading != told and r.random() < c.get("bend_to_belief", 0.5) * conf:
        told = reading
    return told, details


def version_for(v, story, parent, reading, details, **kw) -> dict:
    """Reuse the parent version if nothing changed, otherwise make a new one."""
    if parent and reading == parent["reading"] and details == parent["details"]:
        return parent
    return _new_version(v, story, parent, reading=reading, details=details, **kw)


def lineage(v, ver_id: str) -> list[dict]:
    """A version back to the first telling: newest first, ending at the version that cites the world's record."""
    out = []
    while ver_id:
        ver = v.lore["versions"][ver_id]
        out.append(ver)
        ver_id = ver["parent"]
    return out


# ---------------------------------------------------------------- R0: the starting world

def found(v):
    """Sacred places, their happenings before the story starts, each family's version, and what each founder
    believes of it."""
    from .village import Record
    c = cfg(v)
    v.lore = {"places": {}, "stories": {}, "versions": {}}
    if not c:
        return
    r = _rng(v, "found")
    kinds = list(c["places"])
    n = c["n_places"][0] + int(r.random() * (c["n_places"][1] - c["n_places"][0] + 1))
    order = sorted(range(len(kinds)), key=lambda i: _rng(v, "kind", i).random())[:n]
    heads = sorted((p for p in v.people.values() if p.role == "head"), key=lambda p: p.id)
    houses = sorted({p.household for p in heads})
    lean = _leanings(v, houses)
    start = v.start
    for k, i in enumerate(sorted(order)):
        spec = kinds[i]
        name = spec["names"][int(_rng(v, "name", i).random() * len(spec["names"]))]
        pid = f"sp:{k}"
        v.lore["places"][pid] = {"id": pid, "kind": spec["kind"], "name": name, "stories": [], "keepers": []}
        events = sorted(e for e, es in c["event"].items() if spec["kind"] in es["places"])
        m = c["origins_per_place"][0] + int(_rng(v, "n_origins", pid).random() * (c["origins_per_place"][1] - c["origins_per_place"][0] + 1))
        for j in range(min(m, len(events))):
            ev = events[int(_rng(v, "event", pid, j).random() * len(events))]
            years = c["origin_years_before"]
            unit = start - 12 * int(years[0] + _rng(v, "when", pid, j).random() * (years[1] - years[0]))
            fam = heads[int(_rng(v, "fam", pid, j).random() * len(heads))] if heads else None
            who = f"a child of {fam.name}'s forebears" if fam and ev == "lost_child" else \
                f"one of {fam.name}'s forebears" if fam else "someone of the village"
            sid = f"st:{pid}:{ev}"
            if sid in v.lore["stories"]:
                continue
            v.lore["stories"][sid] = {"id": sid, "place": pid, "event": ev, "who": who, "versions": [],
                                      "origin": None}
            # the world's record of what happened: the natural account (the world keeps what happened)
            truth = {"place": pid, "event": ev, "who": who, "reading": "natural", "details": []}
            rec = v.add_record(Record("", unit, "local", "lore", text_of(v, truth) + " (before the village's story begins)",
                                      None, None, ["start"]))
            rec.cause_types["start"] = "environmental"
            v.lore["stories"][sid]["origin"] = rec.id
            v0 = _new_version(v, sid, None, reading="natural", details=[], unit=unit, record=rec.id)
            v.lore["places"][pid]["stories"].append(sid)
            _family_versions(v, sid, v0, houses, lean, unit)
        _keepers_and_dispute(v, pid, houses, lean)
    _beliefs(v, lean)


def _leanings(v, houses) -> dict:
    """Each founding household's upbringing: the reading it leans to (pack shares)."""
    c = cfg(v)
    shares = sorted(c["leaning"].items())
    tot = sum(x for _, x in shares)
    out = {}
    for hid in houses:
        x = _rng(v, "leaning", hid).random() * tot
        for rd, s in shares:
            x -= s
            if x <= 0:
                out[hid] = rd
                break
        else:
            out[hid] = shares[-1][0]
    return out


def _family_versions(v, sid, v0, houses, lean, unit):
    """The story told down each family line, a generation at a time, before the village's story begins."""
    c = cfg(v)
    step = 12 * c.get("generation_years", 25)
    for hid in houses:
        ver, u, g = v0, unit + step, 0
        while u < v.start:
            rd, det = retell(v, sid, ver, lean[hid], 0.8, 0.5, (hid, g))
            ver = version_for(v, sid, ver, rd, det, unit=u, household=hid)
            u += step
            g += 1
        v.lore.setdefault("family", {})[f"{sid}|{hid}"] = ver["id"]


def _keepers_and_dispute(v, pid, houses, lean):
    """Families whose version gives the place its own spirit claim to keep it; the priest has lately preached the
    Church's reading of its stories against theirs (a record each, dated a little before the start)."""
    from .village import Record
    pl = v.lore["places"][pid]
    fam = v.lore.get("family", {})
    holders = [hid for hid in houses if any(v.lore["versions"][fam[f"{s}|{hid}"]]["reading"] == "spirit"
                                            for s in pl["stories"] if f"{s}|{hid}" in fam)]
    origins = [v.lore["stories"][s]["origin"] for s in pl["stories"]]
    for hid in sorted(holders, key=lambda h: _rng(v, "keeper", pid, h).random())[:2]:
        head = v.head_of(hid)
        rec = v.add_record(Record("", v.start - 1, "local", "lore", f"{head.name if head else hid}'s family says it has "
                                  f"always kept {pl['name']}, as their forebears did.", head.id if head else None,
                                  None, origins, involved=[head.id] if head else []))
        pl["keepers"].append({"household": hid, "record": rec.id})
    priest = next((p for p in v.people.values() if p.occupation == "priest"), None)
    if holders and priest is not None:
        rec = v.add_record(Record("", v.start - 3, "local", "lore", f"{priest.name} preaches that what is told of "
                                  f"{pl['name']} is the work of God and His saints, and that offerings to the place "
                                  "itself are an old error.", priest.id, None,
                                  [k["record"] for k in pl["keepers"]] or origins, involved=[priest.id]))
        pl["preached"] = rec.id


def _beliefs(v, lean):
    """What each founder holds of each story: their family's version, in the family's reading or (for a sharp
    one) their own natural reading, and how sure they are."""
    c = cfg(v)
    fam = v.lore.get("family", {})
    for p in sorted(v.people.values(), key=lambda q: q.id):
        age = p.age(v.start)
        if age < 6 or p.household not in lean:
            continue
        for sid in sorted(v.lore["stories"]):
            if f"{sid}|{p.household}" not in fam:
                continue
            r = _rng(v, "know", p.id, sid)
            if r.random() >= (c["know_adult"] if age >= 16 else c["know_child"]):
                continue
            ver = v.lore["versions"][fam[f"{sid}|{p.household}"]]
            reading = ver["reading"]
            sure = 0.3 + 0.4 * r.random() + 0.2 * (age >= 40)
            if p.persona["intellect"] >= c["skeptic_intellect"] and r.random() < c["skeptic_chance"]:
                reading, sure = "natural", 0.3 + 0.3 * r.random()
            hold(p, sid, ver["id"], reading, round(sure, 2), v.lore["stories"][sid]["origin"], None, v.start, True)
        p.flags["upbringing"] = lean[p.household]


def incomer(v, p, u, rec):
    """A newcomer brings a story from where they came from, in the reading of their own upbringing. The village has
    no record of what happened there: the story's earliest record here is their arrival."""
    c = cfg(v)
    if not c or not getattr(v, "lore", None) or p.age(u) < 12:
        return
    r = _rng(v, "incomer", p.id)
    if r.random() >= c.get("incomer_story", 0.5):
        return
    spec = c["places"][int(r.random() * len(c["places"]))]
    events = sorted(e for e, es in c["event"].items() if spec["kind"] in es["places"])
    ev = events[int(r.random() * len(events))]
    shares = sorted(c.get("incomer_leaning", c["leaning"]).items())
    x = r.random() * sum(s for _, s in shares)
    reading = shares[-1][0]
    for rd, sh in shares:
        x -= sh
        if x <= 0:
            reading = rd
            break
    pid = f"sp:x{len(v.lore['places'])}"
    v.lore["places"][pid] = {"id": pid, "kind": spec["kind"], "name": f"a {spec['kind']} where {p.name} comes from",
                             "stories": [], "keepers": [], "elsewhere": True}
    sid = f"st:{pid}:{ev}"
    v.lore["stories"][sid] = {"id": sid, "place": pid, "event": ev, "who": "someone there", "versions": [],
                              "origin": rec.id, "elsewhere": True}
    v.lore["places"][pid]["stories"].append(sid)
    ver = _new_version(v, sid, None, reading=reading, details=[], teller=p.id, unit=u, record=rec.id)
    hold(p, sid, ver["id"], reading, round(0.5 + 0.4 * r.random(), 2), rec.id, None, u, True)
    p.flags["upbringing"] = reading


def hold(p, sid, ver_id, reading, confidence, record, teller, unit, accepted):
    p.lore[sid] = {"version": ver_id, "reading": reading, "confidence": confidence,
                                               "record": record, "from": teller, "since": unit, "accepted": accepted}


def held(p) -> dict:
    return p.lore


def strength(p, reading: str) -> tuple[float, str | None]:
    """How strongly a person holds to a reading: their surest story read that way, and the record of how they
    came by it (what a decision moved by it cites)."""
    best, rec = 0.0, None
    for sid, h in sorted(held(p).items()):
        if h["reading"] == reading and h["confidence"] > best:
            best, rec = h["confidence"], h["record"]
    return best, rec


def place_of(v, p, reading: str):
    """The sacred place a person's surest story in this reading is about."""
    best = None
    for sid, h in sorted(held(p).items()):
        if h["reading"] == reading and (best is None or h["confidence"] > best[0]):
            best = (h["confidence"], v.lore["stories"][sid]["place"])
    return v.lore["places"][best[1]] if best else None


# ---------------------------------------------------------------- R1: telling

def month(v, u: int):
    """Stories passing between people who met this month, and at the hearth in winter."""
    from .village import ym
    c = cfg(v)
    if not c or not v.lore.get("stories"):
        return
    met = getattr(v.work, "met", {}) if getattr(v, "work", None) is not None else {}
    told = set()
    for pid in sorted(met):
        p = v.people.get(pid)
        if p is None or not p.present(u) or p.age(u) < 12 or not held(p):
            continue
        for qid in sorted(met[pid]):
            q = v.people.get(qid)
            if q is None or q.id in told or not q.present(u) or q.age(u) < 6:
                continue
            if v.roll("lore_tell", p.id, q.id, u) < c["tell_chance"] * (0.5 + p.persona["social"]):
                if _tell(v, u, p, q):
                    told.add(p.id)
                    break
    if ym(u)[1] in (11, 12, 1, 2):
        for hid in sorted(v.houses):
            ms = [m for m in v.members(hid) if m.present(u)]
            elders = sorted((m for m in ms if m.age(u) >= 30 and held(m) and m.id not in told), key=lambda m: m.born)
            young = sorted((m for m in ms if 5 <= m.age(u) < 16), key=lambda m: m.id)
            if not elders or not young:
                continue
            e, y = elders[0], young[int(v.roll("lore_hearth_who", hid, u) * len(young))]
            if v.roll("lore_hearth", hid, u) < c["hearth_chance"]:
                _tell(v, u, e, y)
    if ym(u)[1] == c.get("offering_month", 5):
        _offerings(v, u)


def _pick_story(v, p, q):
    """What the teller tells: the story they are surest of that the listener has not had from them."""
    opts = [(h["confidence"], sid) for sid, h in held(p).items()
            if held(q).get(sid, {}).get("from") != p.id]
    return max(opts)[1] if opts else None


def _tell(v, u, p, q) -> bool:
    """One telling: the version passed on, and what the listener makes of it."""
    from .village import Record
    c = cfg(v)
    sid = _pick_story(v, p, q)
    if sid is None:
        return False
    mine = held(p)[sid]
    ver = v.lore["versions"][mine["version"]]
    rd, det = retell(v, sid, ver, mine["reading"], mine["confidence"], p.persona["social"], (p.id, q.id, u))
    new = version_for(v, sid, ver, rd, det, teller=p.id, listener=q.id, unit=u)
    prior = held(q).get(sid)
    rel = v.rel(q.id, p.id)
    kin = q.id in p.children or p.id in q.parents or p.household == q.household
    acc = c["accept_base"] + c["accept_trust"] * rel.get("trust", 0.0) + c["accept_kin"] * kin
    if prior and prior["accepted"]:
        acc += c["accept_same_reading"] if prior["reading"] == new["reading"] else -c["accept_against"] * prior["confidence"]
    elif q.flags.get("upbringing"):                  # no view of this story yet: the reading they were raised in
        acc += c["accept_same_reading"] * (0.5 if q.flags["upbringing"] == new["reading"] else -0.5)
    if new["reading"] != "natural":
        acc -= c["accept_doubt_intellect"] * max(0.0, q.persona["intellect"] - 0.5) * 2
    takes = v.roll("lore_accept", q.id, sid, u) < acc
    pl = v.lore["places"][new["place"]]["name"]
    first = prior is None
    text = (f"{p.name} tells {q.name} what happened at {pl}: {text_of(v, new)} "
            + (f"{q.name} believes it." if takes else f"{q.name} is not sure of it."))
    cite = [mine["record"]] if mine["record"] else ["start"]
    rec = None
    if first or (takes and prior and (prior["reading"] != new["reading"] or prior["version"] != new["id"])):
        rec = v.add_record(Record("", u, "life", "lore", text, p.id, q.id, cite, involved=[p.id, q.id]))
        rec.cause_types[cite[0]] = "informational"
        if new is not ver and new["record"] is None:
            new["record"] = rec.id
    rid = rec.id if rec else (prior["record"] if prior else mine["record"])
    if takes:
        conf = min(1.0, 0.5 * (prior["confidence"] if prior and prior["reading"] == new["reading"] else 0.0)
                   + 0.3 + 0.5 * mine["confidence"] * max(0.2, acc))
        same = rec is None and prior is not None           # the same holding, only more firmly held
        hold(q, sid, new["id"], new["reading"], round(conf, 2), rid, prior["from"] if same else p.id,
             prior["since"] if same else u, True)
    elif first:
        hold(q, sid, new["id"], "natural" if q.persona["intellect"] >= 0.6 else new["reading"], 0.15, rid, p.id, u, False)
    return True


def _offerings(v, u):
    """In May, those who hold to a place's spirit (or whose family keeps it) leave offerings there. Belief and
    practice apart: a keeper's household goes along whether or not each of them believes."""
    from .village import Record
    c = cfg(v)
    for pid, pl in sorted(v.lore["places"].items()):
        if pl.get("elsewhere"):                      # a place they only know of: nothing to visit here
            continue
        keep = {k["household"] for k in pl["keepers"]}
        who, why, conform = [], [], []
        for p in sorted(v.living(u), key=lambda q: q.id):
            if not p.present(u) or p.age(u) < 10 or p.household not in v.houses:
                continue
            hs = [h for s, h in held(p).items() if v.lore["stories"][s]["place"] == pid and h["reading"] == "spirit"
                  and h["accepted"]]
            sure = max((h["confidence"] for h in hs), default=0.0)
            if sure >= c["offer_from"]:
                who.append(p)
                why.append(max(hs, key=lambda h: h["confidence"])["record"])
            elif p.household in keep and p.age(u) >= 14:
                who.append(p)
                conform.append(p.id)
                p.flags["conforms"] = 1                      # goes along with the family, not holding with it
                p.flags["conforms_at"] = [u, round(sure, 2)]
        if not who:
            continue
        names = [p.name for p in who]
        why = sorted({x for x in why if x}) or [k["record"] for k in pl["keepers"]] or ["start"]
        rec = v.add_record(Record("", u, "local", "lore", f"At {pl['name']}, {', '.join(names[:5])}"
                                  + (" and others" if len(names) > 5 else "") + (" leave offerings" if len(names) > 1 else " leaves an offering")
                                  + (", some only because their family always has." if conform else "."),
                                  None, None, why[:6], involved=[p.id for p in who]))
        for x in why[:6]:
            rec.cause_types[x] = "psychological"
        for p in who:
            p.flags["offered"] = 1                     # a habit: one who has offered before offers more readily
            p.flags["offered#rec"] = rec.id
        for hid in sorted({p.household for p in who}):
            v.adjust(hid, -c.get("offering_kg", 0.5) * sum(1 for p in who if p.household == hid), "food", rec.id)
        pl["last_offering"] = rec.id


def offer(v, p, rec):
    """The verb: p leaves an offering at the place their surest spirit story is about (`offer a`)."""
    pl = place_of(v, p, "spirit")
    if pl is None:
        return
    rec.text = rec.text.replace("an offering", f"an offering at {pl['name']}", 1) if "an offering" in rec.text \
        else rec.text.rstrip(".") + f" at {pl['name']}."
    p.flags["offered"] = 1
    p.flags["offered#rec"] = rec.id
    v.adjust(p.household, -cfg(v).get("offering_kg", 0.5), "food", rec.id)
