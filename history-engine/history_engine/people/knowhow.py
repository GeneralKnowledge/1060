"""Carried know-how: techniques live in people, and the village can do only what its people can.

The world remembers only what its people, objects and institutions manage to preserve. A technique (milling,
smithing: pack `[technique.<name>]`) is held by persons, `Person.techniques[name] = {proficiency, learned_from,
since, record}`. Three things are kept apart:

    knowledge     knows how it works (any proficiency above zero; a watcher at the mill gets a little)
    proficiency   can do it: at or above the technique's `level`, a person can take up the trade
    access        the place and tools (the mill, the smithy): the work loop needs a holder AND the place

A technique spreads only through a modelled transmission, never because the simulation knows another place has
it: an apprenticeship (a master's choice, which can be refused, and the youth's; the record says who taught whom),
watching someone at work, practice at a working example (the mill itself, slower), or a newcomer who carries it in.
Death does not erase it from the village by rule: it goes when its last holder dies or leaves, unless an
apprentice carries it on, half-trained or not. Every use of a technique is a record with `technique` set.
"""
from __future__ import annotations

from .personality import stable_rng


def specs(v) -> dict:
    return v.pack.get("technique", {})


def tech_of_job(v, job: str) -> str | None:
    return next((t for t, s in specs(v).items() if s.get("job") == job), None)


def prof(p, tech: str) -> float:
    return float(((getattr(p, "techniques", None) or {}).get(tech) or {}).get("proficiency", 0.0))


def holders(v, tech: str, u: int, level: float | None = None) -> list:
    lv = specs(v)[tech].get("level", 0.5) if level is None else level
    return sorted((p for p in v.living(u) if p.present(u) and prof(p, tech) >= lv), key=lambda p: (-prof(p, tech), p.born))


def give(p, tech: str, proficiency: float, learned_from: str, u: int, record: str):
    t = p.techniques.setdefault(tech, {"proficiency": 0.0, "learned_from": learned_from, "since": u, "record": record})
    t["proficiency"] = round(max(t["proficiency"], proficiency), 3)
    return t


def found(v):
    """Founders who follow a trade hold its technique (learned before the story starts). A place exists where the
    pack says the settlement has it (`[population] has_mill`, inferred where Domesday is silent) or where a founder
    works one. A settlement with a mill but no miller among the founders gets one: the first villein head."""
    for tech, s in specs(v).items():
        if s.get("place") and v.pack["population"].get("has_" + s["place"]) and not any(p.occupation == s["job"] for p in v.people.values()):
            heads = sorted((p for p in v.people.values() if p.role == "head" and p.occupation in ("ceorl", "cottar")),
                           key=lambda p: int(p.id.split(":")[-1]))
            if heads:
                heads[0].occupation = s["job"]
                v.houses[heads[0].household].extra["occupation"] = s["job"]
    for p in v.people.values():
        tech = tech_of_job(v, p.occupation)
        if tech:
            r = stable_rng(v.pack["pack"]["id"], "found_tech", p.id).random()
            give(p, tech, 0.7 + 0.2 * r, "start", v.start, "start")
            if specs(v)[tech].get("place"):
                v.state["has_" + specs(v)[tech]["place"]] = 1
    for tech, s in specs(v).items():
        if s.get("place") and v.pack["population"].get("has_" + s["place"]):
            v.state["has_" + s["place"]] = 1
        for p in v.people.values():                 # everyday skills: what grown founders have learned by now
            if p.occupation in s.get("founders", ()) and p.age(v.start) >= 12:
                r = stable_rng(v.pack["pack"]["id"], "found_tech", tech, p.id).random()
                give(p, tech, min(0.9, 0.3 + 0.025 * (p.age(v.start) - 12) + 0.1 * r), "start", v.start, "start")


def grown_skills(v, p, u: int, source: str, record: str):
    """Someone who grew up elsewhere (a newcomer, a bride from another village) brings the everyday skills of
    their occupation, learned where they came from."""
    for tech, s in specs(v).items():
        occ = "housewife" if p.occupation in ("housewife", "maid") else p.occupation
        if occ in s.get("founders", ()) and p.age(u) >= 12 and tech not in p.techniques:
            r = stable_rng(v.pack["pack"]["id"], "grown_tech", tech, p.id).random()
            give(p, tech, min(0.9, 0.3 + 0.025 * (p.age(u) - 12) + 0.1 * r), source, u, record)


def can_follow(v, p, job: str, u: int) -> bool:
    """A son follows his father's trade only if he has learned it."""
    tech = tech_of_job(v, job)
    return tech is None or prof(p, tech) >= specs(v)[tech].get("level", 0.5)


def month(v, u: int):
    """Learning, the trade passing to whoever can do it, and newcomers who bring a technique."""
    from .village import ym
    for tech, s in sorted(specs(v).items()):
        if ym(u)[1] == 12:
            _rust(v, tech, s, u)
        if ym(u)[1] == s.get("hiring_month", 11) and s.get("job"):
            _trade_failing(v, tech, s, u)
        if not s.get("place") or not v.state.get("has_" + s["place"]):
            continue
        note_loss(v, tech, s, u)
        _learn(v, tech, s, u)
        _take_up(v, tech, s, u)
        if ym(u)[1] == s.get("hiring_month", 11):
            _journeyman(v, tech, s, u)
            _apprentice(v, tech, s, u)
        if ym(u)[1] == s.get("newcomer_month", 4):
            _newcomer(v, tech, s, u)
            _moves_on(v, tech, s, u)
            _work_it_out(v, tech, s, u)


def _learn(v, tech, s, u):
    """An apprentice learns from a master at work beside him; without one, slowly by practice at a working place;
    anyone who meets the holder at the place may pick up a little of how it is done."""
    from .village import Record
    lv = s.get("level", 0.5)
    rate = 1.0 / s.get("learn_months", 36)
    place_ok = not (s["place"] == "mill" and v.cons.has("mill_broken", "mill"))
    for p in sorted(v.living(u), key=lambda q: q.id):
        t = p.techniques.get(tech)
        if not t or not p.present(u) or t["proficiency"] >= s.get("max", 0.9):
            continue
        master = v.people.get(p.flags.get(f"apprentice_of:{tech}", ""))
        before = t["proficiency"]
        if master is not None and master.present(u) and prof(master, tech) >= lv:
            gain = rate * (0.6 + 0.8 * p.skills.get("craft", 0.4))
            cap = max(prof(master, tech), lv)
        elif (p.flags.get(f"apprentice_of:{tech}") or p.flags.get(f"self_taught:{tech}")) and place_ok:
            gain = rate * s.get("practice", 0.25)          # no master: the mill itself is the teacher
            cap = s.get("max", 0.9)
        else:
            continue
        t["proficiency"] = round(min(cap, before + gain), 3)
        if before < lv <= t["proficiency"]:
            rec = v.add_record(Record("", u, "life", "work", f"{p.name} grows skilled at {s.get('word', tech)} with practice, "
                                      f"enough to work {s.get('place_word', 'the ' + s['place'])} alone.", p.id,
                                      master.id if master else None, [t["record"]],
                                      involved=[p.id] + ([master.id] if master else [])))
            rec.technique = tech
            rec.cause_types[t["record"]] = "social"
            t["record"] = rec.id                       # what he can do now rests on this (and it on his learning)
    # watching: those who met a holder at the place this month learn a little of how it works (knowledge only)
    met = getattr(v.work, "met", {}) if getattr(v, "work", None) is not None else {}
    at = (getattr(v.work, "at", {}) or {}) if getattr(v, "work", None) is not None else {}
    used = v.state.get(f"tech_used:{tech}")
    if not used or used[0] != u:
        return
    for h in holders(v, tech, u):
        for q in sorted(met.get(h.id, ())):
            o = v.people.get(q)
            if o is None or o.age(u) < 10 or prof(o, tech) >= s.get("watch_max", 0.2):
                continue
            if v.roll("watch", tech, q, u) < s.get("watch_chance", 0.02):
                give(o, tech, min(s.get("watch_max", 0.2), prof(o, tech) + 0.05), f"watching:{h.id}", u, used[1])


def _take_up(v, tech, s, u):
    """When no one present follows the trade, the best holder who can do it takes it up."""
    from .village import Record
    job = s["job"]
    if any(p.occupation == job and p.present(u) and prof(p, tech) >= s.get("level", 0.5) for p in v.living(u)):
        return
    for p in holders(v, tech, u):
        if p.age(u) < 14 or p.role == "lord" or p.occupation in ("thegn", "knight", "priest", "slave"):
            continue
        p.occupation = job
        p.flags[f"took_up:{tech}"] = u
        t = p.techniques[tech]
        before = [q for q in v.people.values() if q.occupation == job and q.id != p.id and not q.present(u)]
        what = (f"{p.name} sets up as the {job}; the {s['place']} passes to {p.name}." if before
                else f"{p.name} sets up as the {job}, taking up the work of {s.get('place_word', s['place'])}.")
        rec = v.add_record(Record("", u, "life", "work", what,
                                  p.id, None, [t["record"]] if t["record"] != "start" else ["start"], involved=[p.id]))
        rec.technique = tech
        p.flags[f"took_up:{tech}#rec"] = rec.id          # the work done at the place rests on this
        if t["record"] != "start":
            rec.cause_types[t["record"]] = "social"
        return


def _apprentice(v, tech, s, u):
    """At Martinmas a master without an apprentice may take one: his own son first, then kin, then a youth he
    likes. It is his choice (he may keep the trade to himself), and the youth's (pack situation)."""
    from . import resolver
    lv = s.get("level", 0.5)
    # one place needs one master and one successor: a master who works the trade takes an apprentice only while
    # the village has no one else who can do it and no one already learning it
    learning = [q for q in v.living(u) if q.present(u) and q.flags.get(f"apprentice_of:{tech}") and prof(q, tech) < lv]
    if learning or len(holders(v, tech, u)) > 1:
        return
    for m in holders(v, tech, u, s.get("teach_level", 0.6)):
        if m.age(u) < 25 or m.occupation != s["job"]:
            continue
        youths = [y for y in v.living(u) if y.present(u) and 12 <= y.age(u) <= 20 and y.occupation != "slave"
                  and prof(y, tech) < lv and not y.flags.get(f"apprentice_of:{tech}") and y.id != m.id]
        if not youths:
            continue
        def w(y):
            return 3.0 * (m.id in y.parents) + 1.5 * v.kin(m, y) + max(0.0, v.rel(m.id, y.id)["affection"]) + 0.1
        r = stable_rng(v.seed, "apprentice", tech, m.id, u)
        y = r.choices(youths, [w(x) for x in youths])[0]
        sit = v.work._situation(s.get("situation", "take_apprentice"), m, y, [m.techniques[tech]["record"]
                                                                              if m.techniques[tech]["record"] != "start" else None])
        if sit is None:
            continue
        v.state["tech_teaching"] = tech
        resolver.resolve(v, sit, u)
        v.state.pop("tech_teaching", None)
        return


def _journeyman(v, tech, s, u):
    """At Martinmas, a master whose apprentice can now work alone decides whether to keep him on as a paid hand
    (a share of each fee: pack hand_share) or let him go to find his own living (pack situation journeyman)."""
    from . import resolver
    if not s.get("hand_share"):
        return
    lv = s.get("level", 0.5)
    for p in sorted(v.living(u), key=lambda q: q.id):
        m = v.people.get(p.flags.get(f"apprentice_of:{tech}", ""))
        if m is None or not p.present(u) or prof(p, tech) < lv or p.flags.get(f"hand_of:{tech}") \
                or p.flags.get("let_go") or p.occupation == s["job"]:
            continue
        if not m.alive(u) or not m.present(u) or m.occupation != s["job"]:
            continue
        t = p.techniques[tech]
        sit = v.work._situation("journeyman", m, p, [t["record"] if t["record"] != "start" else None])
        if sit is None:
            continue
        v.state["tech_teaching"] = tech
        resolver.resolve(v, sit, u)
        v.state.pop("tech_teaching", None)


def take_on_hand(v, master, hand, rec):
    """The verb `hand a t`: the master keeps the skilled youth on at the work, for a share of the fees."""
    tech = v.state.get("tech_teaching") or next((t for t in specs(v) if prof(master, t) > 0), None)
    if tech is None:
        return
    s = specs(v)[tech]
    hand.flags[f"hand_of:{tech}"], hand.flags[f"hand_of:{tech}#rec"] = master.id, rec.id
    rec.technique = tech
    rec.text += f" {hand.name} is taken on as a hand at {s.get('place_word', s['place'])}, for a share of the fees."


def hand_of(v, master, tech: str, u: int):
    """The hand working beside this master now, if any."""
    for p in sorted(v.living(u), key=lambda q: q.id):
        if p.flags.get(f"hand_of:{tech}") == master.id and p.present(u) and not p.away:
            return p
    return None


def apprentice(v, master, youth, rec):
    """The verb: youth becomes master's apprentice in the technique being taught (`apprentice a t`)."""
    tech = v.state.get("tech_teaching") or next((t for t in specs(v) if prof(master, t) > 0), None)
    if tech is None:
        return
    give(youth, tech, 0.05, master.id, v.now, rec.id)
    youth.techniques[tech].update(learned_from=master.id, since=v.now, record=rec.id)
    youth.flags[f"apprentice_of:{tech}"] = master.id
    rec.technique = tech
    s = specs(v)[tech]
    rec.text += f" {youth.name} learns {s.get('word', tech)} from {master.name}."


def _newcomer(v, tech, s, u):
    """When the village has the place but no one who can do the work, word goes round the markets and a craftsman
    from elsewhere may come: a chance each spring (pack). He brings the technique with him."""
    from . import resolver
    from .village import Record
    if holders(v, tech, u) or not s.get("newcomer"):
        return
    idle = v.state.setdefault(f"idle_since:{tech}", u)
    if v.roll("newcomer", tech, u) >= s.get("newcomer_chance", 0.15):
        return
    rec = v.add_record(Record("", u, "local", "work", f"With no one to work {s.get('place_word', s['place'])}, the {s['place']} stands empty, and "
                              f"{s.get('newcomer_text', 'a craftsman from elsewhere hears of it')}.",
                              cause=[v.state.get(f"lost:{tech}", "start")]))
    n0 = len(v.people)
    resolver.incomer(v, s["newcomer"], u, rec, None)
    new = [p for p in list(v.people.values())[n0:]]
    for p in new:
        give(p, tech, s.get("newcomer_proficiency", 0.75), "elsewhere", u, rec.id)
        p.flags["itinerant"] = u
        rec.text = rec.text.replace(f" ({p.name} arrives.)", "") + f" {p.name}, a {s['job']}, comes to the village and settles."
    rec.technique = tech
    v.state.pop(f"idle_since:{tech}", None)
    del idle


def _work_it_out(v, tech, s, u):
    """When the place has stood idle a year with no one who knows the work and no one learning it, a handy villager
    may try to work it out from the place itself (the working example: the mill's gear, what they saw the old
    miller do). It is their choice (pack situation trade_lost); learning that way is slow (the `practice` rate)."""
    from . import resolver
    lost = v.state.get(f"lost:{tech}")
    if not lost or holders(v, tech, u):
        return
    rec_lost = next((r for r in reversed(v.records) if r.id == lost), None)
    if rec_lost is None or u - rec_lost.unit < 12 or u - v.state.get(f"self_try:{tech}", -10 ** 6) < s.get("self_try_months", 36):
        return
    if any(p.flags.get(f"self_taught:{tech}") or p.flags.get(f"apprentice_of:{tech}") for p in v.living(u) if p.present(u)):
        return
    pool = [p for p in v.living(u) if p.present(u) and 16 <= p.age(u) <= 45 and p.role != "lord"
            and p.occupation not in ("thegn", "knight", "priest", "slave", s["job"])]
    if not pool:
        return
    p = max(pool, key=lambda q: (prof(q, tech), q.skills.get("craft", 0.0), q.id))
    v.state[f"self_try:{tech}"] = u
    v.state["tech_teaching"] = tech
    sit = v.work._situation("trade_lost", p, None, [lost]) if getattr(v, "work", None) is not None else None
    if sit is not None:
        resolver.resolve(v, sit, u)
    v.state.pop("tech_teaching", None)


def self_teach(v, p, rec):
    """The verb: p sets out to work out a lost technique alone (`self_teach a`)."""
    tech = v.state.get("tech_teaching")
    if tech is None:
        return
    s = specs(v)[tech]
    learned = p.techniques.get(tech, {}).get("learned_from", "")
    give(p, tech, max(prof(p, tech), s.get("self_start", 0.1)), "working it out", v.now, rec.id)
    if learned.startswith("watching:"):                 # what they saw the old holder do is where they start
        p.techniques[tech]["learned_from"] = learned
    p.techniques[tech].update(since=v.now, record=rec.id)
    p.flags[f"self_taught:{tech}"] = v.now
    rec.technique = tech


def _moves_on(v, tech, s, u):
    """A craftsman who came from elsewhere may move on after a few years."""
    from . import resolver
    from .village import Record
    for p in sorted(v.living(u), key=lambda q: q.id):
        if not p.flags.get("itinerant") or not p.present(u) or u - p.flags["itinerant"] < 24 or prof(p, tech) <= 0:
            continue
        if v.roll("moves_on", p.id, u) >= s.get("moves_on", 0.1):
            continue
        rec = v.add_record(Record("", u, "life", "travel", f"{p.name} the {s['job']} moves on to another village.",
                                  p.id, None, [p.techniques[tech]["record"]], involved=[p.id]))
        resolver.leave(v, p, "town", u, rec)


def note_loss(v, tech, s, u: int):
    """When the village no longer has anyone who can do a technique: the death or departure of its last holder is
    noted, as the record that a newcomer's arrival (or the mill standing idle) goes back to."""
    from .village import Record
    if holders(v, tech, u):
        v.state.pop(f"lost:{tech}", None)
        return
    if v.state.get(f"lost:{tech}"):
        return
    lv = s.get("level", 0.5)
    gone = [p for p in v.people.values() if prof(p, tech) >= lv and not p.present(u)]
    last = max(gone, key=lambda p: p.died if p.died is not None and p.died <= u else (p.away_since or 0), default=None)
    why = (last.flags.get("died#rec") or last.flags.get("left_record")) if last else None
    rec = v.add_record(Record("", u, "local", "work", f"No one left in the village knows {s.get('word', tech)}"
                              + (f" since {last.name} {'died' if last.died is not None else 'went away'}" if last else "")
                              + f"; {s.get('place_word', 'the ' + s['place'])} stands idle.",
                              last.id if last else None, None, [why] if why else ["start"],
                              involved=[last.id] if last else []))
    rec.technique = tech
    if why:
        rec.cause_types[why] = "physical" if last.died is not None else "social"
    v.state[f"lost:{tech}"] = rec.id


# ---------------------------------------------------------------- everyday skills: practice, working alongside, rust

def practise(v, p, tech: str, here_ids: list, u: int):
    """A week at work: practice improves a skill a little (less the better one already is), and working beside
    someone better at it teaches more. Someone who had none of it learns it first from whoever they worked beside;
    the record comes when they can do it on their own."""
    from .village import Record
    s = specs(v).get(tech)
    if s is None:
        return
    p.counters[f"practised:{tech}"] = u
    t = p.techniques.get(tech)
    mine = t["proficiency"] if t else 0.0
    best = max((v.people[q] for q in here_ids if q != p.id and q in v.people), key=lambda q: (prof(q, tech), q.id),
               default=None)
    gain = s.get("practice_week", 0.002) * (1 - mine) if t else 0.0
    if best is not None and prof(best, tech) > mine + 0.1:
        gain += s.get("alongside_week", 0.006) * (prof(best, tech) - mine)
    if gain <= 0:
        return
    if t is None:
        t = give(p, tech, 0.0, best.id if best is not None else "practice", u, "")
    before = t["proficiency"]
    t["proficiency"] = round(min(s.get("max", 0.95), before + gain), 4)
    lv = s.get("level", 0.5)
    if before < lv <= t["proficiency"] and (not t.get("record") or t["record"] == "start"):
        teacher = v.people.get(t.get("learned_from") or "")
        rec = v.add_record(Record("", u, "life", "work", f"{p.name} grows skilled at {s.get('word', tech)} with practice and can now "
                                  f"{s.get('can', 'do the work')} without help"
                                  + (f", having learned beside {teacher.name}." if teacher else ", learned by doing it."),
                                  p.id, teacher.id if teacher else None, ["start"],
                                  involved=[p.id] + ([teacher.id] if teacher else [])))
        rec.technique = tech
        t["record"] = rec.id


def _rust(v, tech, s, u):
    """A skill not used for a year fades, down to half of what it was at its best."""
    d = s.get("rust_per_year", 0.0)
    if not d:
        return
    for p in v.living(u):
        t = p.techniques.get(tech)
        if not t or u - p.counters.get(f"practised:{tech}", t.get("since", u)) < 12:
            continue
        t["peak"] = max(t.get("peak", 0.0), t["proficiency"])
        t["proficiency"] = round(max(0.5 * t["peak"], t["proficiency"] - d), 4)


def _trade_failing(v, tech, s, u):
    """A craftsman whose trade has brought no work for a year may give it up (pack situation trade_failing)."""
    from . import resolver
    used = v.state.get(f"tech_used:{tech}")
    for p in sorted(v.living(u), key=lambda q: q.id):
        if p.occupation != s["job"] or not p.present(u) or p.age(u) < 18:
            continue
        since = max(used[0] if used else -10 ** 6, p.flags.get(f"took_up:{tech}", v.start))
        if u - since < 12:
            continue
        sit = v.work._situation("trade_failing", p, None, [v.state.get(f"lost:{tech}")])
        if sit is not None:
            resolver.resolve(v, sit, u)
