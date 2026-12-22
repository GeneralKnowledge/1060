"""What travels beyond the village, and what comes back: renown, and being recognised.

Renown. A name the village holds of someone (Village.names) is only said in the village until someone takes it
out. Whoever goes to market (the carter, or someone walking the errand) may speak of it there, and then word of it
spreads beyond those who ever met the person (a record citing the name and the trip). What follows depends on
the name: a smith or miller known as a good hand gets work brought from beyond the village; a newcomer who comes
later has heard it already, and more firmly than the village's ordinary talk (pack [abroad] renown_hears).

Recognised. People come and go. Those who come (a tenant for a vacant holding, a settler, a miller) come from
somewhere (pack [abroad] places, invented names), and some come with a past there: a charge of theft, cheating or
poaching, which may have been true or false (the truth is kept, for the record; no one's choice ever reads it).
That past stays behind until someone who knows it meets them: a later incomer from the same place, or a man from
there met at market. Then the past is told (heard_<kind>, the knower's own memory, which village talk spreads
and every later choice reads through rep.<kind>). Those who left the village for the towns may be met at market
by someone from home, and word of home reaches them: such a one is likelier to come home (Village.returns).

Every telling is a record citing what made it possible (the trip, the arrival), so a refused loan years later
traces back to a meeting at market and a charge made in another place.
"""
from __future__ import annotations

from . import mind


def cfg(v) -> dict:
    return v.pack.get("abroad", {})


def _phrase(v, kind: str) -> str:
    return v.pack["reputation"][kind].get("abroad", "name as " + v.pack["reputation"][kind]["word"])


def past(v, p, kind: str, u: int, rec):
    """An incomer's origin and, sometimes, a past there (the truth of it kept apart from what anyone believes)."""
    k = cfg(v)
    if not k or kind not in k.get("past_for", ()):
        return
    places = v.pack["names"].get("places") or k["places"]
    p.flags["arrived#rec"] = rec.id
    _, _, named = p.name.partition(" from ")        # a newcomer called after home comes from there
    v.state.setdefault("origin", {})[p.id] = named if named in places else \
        places[int(v.roll("origin", p.id) * len(places)) % len(places)]
    if v.roll("past", p.id) < k.get("past_chance", 0.15):
        kinds = k["past_kinds"]
        p.flags["past"] = kinds[int(v.roll("past_kind", p.id) * len(kinds)) % len(kinds)]
        v.state.setdefault("past_did", {})[p.id] = int(v.roll("past_did", p.id) < k.get("past_true", 0.6))  # truth only
    # someone already here may know the newcomer from there, or the newcomer may know them
    for q in sorted(v.living(u), key=lambda x: x.id):
        if q.id == p.id or not q.present(u) or q.away or origin(v, q) != origin(v, p):
            continue
        if v.roll("knows", p.id, q.id) < k.get("know_chance", 0.5):
            # the one who lives here places the newcomer; the newcomer, if the other has a past there, says so too
            for knower, known in ((q, p), (p, q)):
                if knower is q or known.flags.get("past"):
                    recognise(v, knower, known, u, rec, f"{knower.name} recognises {known.name}: "
                              f"{pron(knower)} knows {pron(known, 'him')} from {origin(v, p)}")


def origin(v, p):
    return v.state.get("origin", {}).get(p.id)


def pron(p, w: str = "she") -> str:
    from .resolver import pron as _p
    return _p(p, w)


def recognise(v, knower, known, u: int, cause, text: str):
    """The knower places the known one, and what was said of them there comes with it."""
    from .village import Record
    kind = known.flags.get("past")
    if kind:
        text += f", where {pron(known)} was charged as {v.pack['reputation'][kind]['word']}"
    rec = v.add_record(Record("", u, "life", "relationships", text + ".", knower.id, known.id,
                              [cause.id, known.flags.get("arrived#rec", known.flags.get("left_record", "start"))],
                              involved=[knower.id, known.id]))
    rec.cause_types[cause.id] = "social"
    known.flags["recognised"], known.flags["recognised#rec"] = u, rec.id
    if kind:
        v.cons.memory(knower, "heard_" + kind, known.id, rec.id, cfg(v).get("past_weight", 0.8),
                      f"knew {known.name} at {origin(v, known) or 'another place'}")
        # the one who knows says so to the neighbours they live among
        heads = [h for h in (v.head_of(hid) for hid in sorted(v.houses)) if h is not None and h.id not in
                 (knower.id, known.id) and h.present(u) and not h.away]
        heads.sort(key=lambda h: v.roll("tell_past", rec.id, h.id))
        for h in heads[: cfg(v).get("tells", 3)]:
            v.cons.memory(h, "heard_" + kind, known.id, rec.id, cfg(v).get("told_weight", 0.5),
                          f"{knower.name} says {known.name} was charged at {origin(v, known) or 'home'}")
    return rec


def news_of_home(v, q, teller, u: int):
    """The leaver weighs the news: home again (next month, citing the choice) or stay away (the news then does
    not draw him back)."""
    from . import resolver
    sit = v.work._situation("news_of_home", q, teller, [])
    if sit is None:
        return None
    dec = resolver.resolve(v, sit, u)
    if dec is not None:
        if q.flags.get("recognised#rec") and q.flags["recognised#rec"] not in dec.cause:
            dec.cause.append(q.flags["recognised#rec"])          # the news is why there is a choice at all
            dec.cause_types[q.flags["recognised#rec"]] = "informational"
        q.flags["news_choice"], q.flags["news_choice#rec"] = dec.action, dec.id
    return dec


def at_market(v, traveller, u: int, trip):
    """Someone from the village is at market (trip: the buying record). Once a month each: what they say of the
    village's people there, and whom they meet."""
    from .village import Record
    k = cfg(v)
    if not k or traveller is None or v.state.setdefault("at_market", {}).get(traveller.id) == u:
        return
    v.state["at_market"][traveller.id] = u
    R = v.pack["reputation"]
    # renown: a name of the village, spoken of at market by one who holds it
    for q in sorted(v.living(u), key=lambda x: x.id):
        for kind in k.get("renown_kinds", ()):
            if q.id == traveller.id or not q.flags.get(f"name:{kind}") or q.flags.get(f"renown:{kind}"):
                continue
            if mind.reputation(v.pack, traveller, q.id, kind)[0] < v.pack["names"].get("held", 0.3):
                continue                                            # they say only what they think themselves
            if v.roll("renown", traveller.id, q.id, kind, u) >= k.get("tell_chance", 0.2) * (0.5 + traveller.persona["social"]):
                continue
            rec = v.add_record(Record("", u, "local", "relationships", f"Word of {q.name}'s {_phrase(v, kind)} spreads "
                                      f"at the market, from {traveller.name}'s telling.", traveller.id, q.id,
                                      [q.flags.get(f"name:{kind}#rec", "start"), trip.id], involved=[traveller.id, q.id]))
            rec.cause_types[q.flags.get(f"name:{kind}#rec", "start")] = "informational"
            q.flags[f"renown:{kind}"], q.flags[f"renown:{kind}#rec"] = u, rec.id
    # those who left for the towns, met at market
    gone = [q for q in sorted(v.people.values(), key=lambda x: x.id) if q.alive(u) and q.away == "town"
            and q.flags.get("left_record") and u - (q.away_since or u) >= 12
            and u - q.flags.get("recognised", -10 ** 6) >= k.get("again_after", 60)]
    if gone and v.roll("met_at_market", traveller.id, u) < k.get("meet_leaver", 0.03):   # one, now and then
        gone = [gone[int(v.roll("met_whom", traveller.id, u) * len(gone)) % len(gone)]]
    else:
        gone = []
    for q in gone:
        yrs = (u - (q.away_since or u)) // 12
        rec = recognise(v, traveller, q, u, trip, f"At market, {traveller.name} recognises {q.name}, who left the "
                        f"village {yrs} year{'s' if yrs != 1 else ''} ago, and gives {pron(q, 'him')} the news of home")
        news_of_home(v, q, traveller, u)
    # someone from a marked incomer's old place, met at market
    for q in sorted(v.living(u), key=lambda x: x.id):
        if q.id == traveller.id or not q.flags.get("past") or not q.present(u) or q.away \
                or u - q.flags.get("recognised", -10 ** 6) < k.get("again_after", 60):
            continue
        if v.roll("met_from", traveller.id, q.id, u) < k.get("meet_from_place", 0.03):
            recognise(v, traveller, q, u, trip, f"At market, {traveller.name} meets a man from {origin(v, q)} who "
                      f"knows {pron(q, 'him')} from there: {q.name}")


def month(v, u: int):
    """Work brought from beyond the village to a craftsman whose skill is spoken of at market."""
    from .village import Record
    k = cfg(v)
    if not k:
        return
    for q in sorted(v.living(u), key=lambda x: x.id):
        rr = q.flags.get("renown:skilled#rec")
        if not rr or not q.flags.get("name:skilled") or q.occupation not in k.get("custom_for", ()) \
                or not q.present(u) or q.away or q.household not in v.houses:
            continue
        if v.roll("custom", q.id, u) >= k.get("custom_chance", 0.15):
            continue
        rec = v.add_record(Record("", u, "economy", "work", f"A man from beyond the village brings work to {q.name}, "
                                  f"having heard of {pron(q, 'him')} at market.", None, q.id, [rr], involved=[q.id]))
        rec.cause_types[rr] = "informational"
        v.adjust(q.household, k.get("custom_kg", 8.0), "food", rec.id)
