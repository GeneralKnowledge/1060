"""Days: each person's day as timed spans in the world (Living Atlas Phase 1 step 4).

The village simulation decides each adult's work a week at a time (work.py), and its records say who fell ill,
went to market, stood before the hundred court, left, came home, was born or died in a month. A day plan turns that
into a coherent day for everyone: when they wake, where they walk and how long the walk takes, where they work,
when they eat, where they spend the evening, and what overturned the usual day (a record, cited). The six slots of
the atlas feed (dawn, morning, midday, afternoon, evening, night) are read off these spans; they are not the
resolution.

What a day is made of:
- daylight by month at the latitude of southern England sets when work starts and ends (pack-free: astronomy);
- the week's work place (Work.located) on working days; an errand to the mill or forge on one of them;
- Sunday: mass for those the simulation had at church that month, and sometimes a visit to kin in another house;
- interruptions from the month's records and conditions: a market trip (a day on the road), a hearing at the
  hundred court, sickness or a wound (at home), absence (away the whole day, at the road they left by), birth,
  arrival and death (the plan starts or stops that day);
- getting about: every change of place is a walk along the village's roads (Places.route) at walking pace, so it
  takes time, and starts where the person last was, the day before included.

Invariant (checked by `check`): one place at a time, the day covered from midnight to midnight, and every change of
place is a walk with a route whose ends are the places left and reached and whose time is at least the distance at
walking pace, or a recorded absence. Plans are drawn from their own seeded source and read only what the
simulation has already settled, so they change nothing in it.
"""
from __future__ import annotations

import math

from .personality import stable_rng

WALK = 66.7                    # metres a minute (4 km an hour)
DAY = 1440
WEEK_DAYS = 7                  # day 7 of each week is Sunday
MONTH_DAYS = 28                # the work loop's four weeks
# sunrise and sunset, minutes after midnight (local solar time, about 51 degrees north)
SUN = {1: (480, 990), 2: (435, 1035), 3: (375, 1095), 4: (320, 1150), 5: (275, 1195), 6: (250, 1225),
       7: (265, 1215), 8: (305, 1170), 9: (355, 1110), 10: (405, 1050), 11: (455, 995), 12: (485, 970)}
SLOTS = (("night", 0), ("dawn", 1), ("morning", 2), ("midday", 3), ("afternoon", 4), ("evening", 5))
VERBS = ("sleeping", "resting", "working", "travelling", "attending", "visiting", "away")


class Days:
    def __init__(self, v):
        self.v = v
        self.last: dict[str, str] = {}           # person -> where they were at the end of the last day planned
        self.plans: dict[str, list] = {}         # this month: person -> [day 0..27] -> spans
        self.conflicts: list = []                # (unit, person, day, problem)
        self.days_checked = 0
        self.kept: dict = {}                     # params days_keep=(from unit, to unit): feed entries kept per day

    def rng(self, *key):
        return stable_rng(self.v.pack["pack"]["id"], self.v.seed, "days", *key)

    # ---- building a day

    def _day(self, p, stays: list) -> list:
        """stays: [(verb, place, until_minute, target, cause)] in order. Walks are put in between, from wherever
        the person was; a stay squeezed out by a long walk is dropped, never overlapped."""
        pl = self.v.places
        spans, t, cur = [], 0, self.last.get(p.id, stays[0][1])
        for verb, place, until, target, cause in stays:
            if place != cur:
                route, metres = pl.route(cur, place)
                m = max(1, math.ceil(metres / WALK))
                if t + m > DAY:
                    break
                spans.append([t, t + m, "travelling", place, None, None, route])
                t += m
                cur = place
            end = DAY if until >= DAY else max(t, until)
            if end > t:
                if spans and spans[-1][2:6] == [verb, place, target, cause]:
                    spans[-1][1] = end
                else:
                    spans.append([t, end, verb, place, target, cause, None])
                t = end
        if t < DAY:                                      # the rest of the day where they are
            if spans and spans[-1][2] != "travelling":
                spans[-1][1] = DAY
            else:
                spans.append([t, DAY, "resting", cur, None, None, None])
        self.last[p.id] = cur
        return spans

    def month(self, u: int):
        """Plan every day of the month for everyone in the village, and check each against the invariant."""
        v = self.v
        if v.places is None or v.work is None:
            return
        from .village import ym
        mo = ym(u)[1]
        rise, set_ = SUN[mo]
        noon = (rise + set_) // 2
        recs = [r for r in v.records if r.unit == u]
        week_place: dict = {}
        errands: dict = {}
        for wk, pid, act, oid in v.work.located:
            if act == "errand":
                errands.setdefault((pid, wk), []).append(oid)
            else:
                week_place[(pid, wk)] = (act, oid)
        # the month's interruptions, each on a day of its own (drawn from the record's id)
        events: dict = {}                                  # (person, day) -> (kind, place, record)

        def on(pid, kind, place, rid, weekday=True):
            r = self.rng("event", rid, pid)
            d = r.randrange(MONTH_DAYS)
            if weekday and d % WEEK_DAYS == WEEK_DAYS - 1:
                d -= 1
            events.setdefault((pid, d), (kind, place, rid))

        for r in recs:
            if "A day's walk there and back" in r.text and r.actor:
                on(r.actor, "market", "market", r.id)
            elif "hundred court hears" in r.text:
                for pid in dict.fromkeys([r.actor, r.target] + list(r.involved)):
                    if pid:
                        on(pid, "court", "moot", r.id)
        c = v.people.get(v.state.get("carrier") or "")
        if c is not None and v.state.get("carried_month") == u:
            on(c.id, "market", "market", c.flags.get("carrier#rec", "carter"))
        church = {pid for (pid, wk), (a, oid) in week_place.items() if oid == "bld:church"} | \
            {p.id for p in v.people.values() if p.flags.get("at_church") == u}
        self.plans = {}
        for p in sorted(v.people.values(), key=lambda q: q.id):
            if p.born > u or (p.died is not None and p.died < u):
                continue
            home = v.places.house_of.get(p.household)
            if home is None:
                continue
            first = 0                                    # born or arrived this month: from that day
            if p.born == u or p.flags.get("arrived") == u:
                first = self.rng("start", p.id).randrange(MONTH_DAYS)
            last = MONTH_DAYS if p.died is None or p.died > u else self.rng("death", p.id).randrange(MONTH_DAYS) + 1
            unable = v.work.unable.get(p.id)
            away = p.away
            days = []
            for d in range(MONTH_DAYS):
                if d < first or d >= last:
                    days.append(None)
                    continue
                wk, sunday = d // WEEK_DAYS, d % WEEK_DAYS == WEEK_DAYS - 1
                stays = self._stays(p, u, d, wk, sunday, home, rise, set_, noon, week_place, errands, events,
                                    church, unable, away)
                days.append(self._day(p, stays))
                for prob in check(days[-1], v.places):
                    self.conflicts.append((u, p.id, d, prob))
                self.days_checked += 1
            self.plans[p.id] = days
        keep = v.p.get("days_keep")
        if keep and keep[0] <= u <= keep[1]:
            self.kept.update(self.feed(u))

    def _stays(self, p, u, d, wk, sunday, home, rise, set_, noon, week_place, errands, events, church, unable, away):
        v = self.v
        age = p.age(u)
        wake, bed = rise - 30, min(set_ + 180, DAY - 60)
        if away == "retinue":                            # in the lord's household: at the hall
            hall = v.places.house_of.get(v.state.get("lord_house"), home)
            return [("sleeping", hall, wake, None, None), ("working", hall, set_ - 20, "the lord's service", None),
                    ("resting", hall, bed, None, None), ("sleeping", hall, DAY, None, None)]
        if away:                                         # a recorded absence: away all day, at the road they took
            road = {"town": "road:east", "greenwood": "wood", "retinue": "road:west"}.get(away, "road:west")
            rid = p.flags.get("left_record") or p.flags.get("away#rec") or p.flags.get("levy#rec")
            return [("away", road, DAY, None, rid)]
        if p.died is not None and p.died == u and d == self.rng("death", p.id).randrange(MONTH_DAYS):   # the last day
            return [("resting", home, DAY, None, p.flags.get("died#rec"))]
        ev = events.get((p.id, d))
        if unable is not None:                           # sick or wounded: kept at home
            return [("resting", home, DAY, None, unable[1])]
        out = [("sleeping", home, wake, None, None), ("resting", home, wake + 20, None, None)]
        if ev is not None:                               # the day overturned by something that happened
            kind, place, rid = ev
            verb = {"market": "visiting", "court": "attending"}[kind]
            back = set_ - 30
            out += [(verb, place, back - 120, None, rid), ("resting", home, bed, None, None)]
            return out + [("sleeping", home, DAY, None, None)]
        if sunday:
            if p.id in church:
                out.append(("attending", "bld:church", wake + 20 + 150, "mass", None))
            kin = self._kin_house(p, u)
            if kin and self.rng("visit", p.id, u, d).random() < 0.4:
                out += [("resting", home, noon, None, None), ("visiting", kin, noon + 150, None, None)]
            return out + [("resting", home, bed, None, None), ("sleeping", home, DAY, None, None)]
        main = week_place.get((p.id, wk))
        errs = errands.get((p.id, wk), [])
        if errs and self.rng("errand", p.id, u, wk).randrange(6) == d % WEEK_DAYS:
            for e in errs:
                out.append(("visiting", e, wake + 20 + 90, None, None))
        if main is not None:
            act, oid = main
            out += [("working", oid, noon, act, None), ("resting", oid, noon + 30, None, None),
                    ("working", oid, set_ - 20, act, None)]
        elif age >= 7:                                   # children and those with no week's work: about the house
            out.append(("working", v.places.objects[home].get("toft", home), set_ - 20, "chores", None))
        return out + [("resting", home, bed, None, None), ("sleeping", home, DAY, None, None)]

    def _kin_house(self, p, u):
        v = self.v
        hs = sorted({q.household for q in v.living(u) if q.household != p.household and q.present(u) and not q.away
                     and (q.id in p.parents or p.id in q.parents or (set(q.parents) & set(p.parents)))})
        hs = [v.places.house_of[h] for h in hs if h in v.places.house_of]
        return hs[self.rng("kin", p.id, u).randrange(len(hs))] if hs else None

    # ---- what the feed reads

    def meetings(self, d: int, min_minutes: int = 10) -> list:
        """Who was at the same place at the same time on day d (outside their own household's house), and for how
        long: [place, person, person, minutes], from the plans alone."""
        by_place: dict = {}
        for pid, days in self.plans.items():
            spans = days[d] if d < len(days) else None
            for s in spans or ():
                if s[2] in ("working", "visiting", "attending", "resting") and s[1] - s[0] >= min_minutes:
                    by_place.setdefault(s[3], []).append((s[0], s[1], pid))
        out = []
        for place, xs in sorted(by_place.items()):
            xs.sort()
            for i, (a0, a1, p) in enumerate(xs):
                for b0, b1, q in xs[i + 1:]:
                    if b0 >= a1:
                        break
                    both = min(a1, b1) - max(a0, b0)
                    if both >= min_minutes and p != q and not (place.startswith("bld:") and
                                                               self.v.people[p].household == self.v.people[q].household):
                        out.append([place, min(p, q), max(p, q), both])
        return out

    def feed(self, u: int) -> dict:
        """This month's plans in the atlas feed's shape: {"<week>:<day>": {person: [entry, ...]}}, weeks counted
        from the run's first month (four a month), times in hours. An entry has start, end, verb, place, and where
        known target, record (the record behind it), from/to/route for a walk."""
        v, ids, out = self.v, None, {}
        for pid, days in sorted(self.plans.items()):
            for d, spans in enumerate(days):
                if not spans:
                    continue
                es = []
                for s0, s1, verb, place, target, cause, route in spans:
                    e = {"start": round(s0 / 60, 3), "end": round(s1 / 60, 3), "verb": verb, "place": place}
                    if target:                    # a person or object; an activity name goes in its own field
                        e["target" if (target in v.people or target in v.places.objects) else "activity"] = target
                    if cause:
                        if ids is None:
                            ids = {r.id for r in v.records}
                        e["record" if cause in ids else "note"] = cause
                    if verb == "travelling" and route:
                        e["from"], e["to"], e["route"] = route[0], route[-1], list(route)
                    es.append(e)
                out.setdefault(f"{(u - v.start) * 4 + d // WEEK_DAYS}:{d % WEEK_DAYS}", {})[pid] = es
        return out

    def slots(self, pid: str, d: int) -> list:
        """The six presentation slots of a day: the activity state at the slot's middle."""
        spans = (self.plans.get(pid) or [None] * MONTH_DAYS)[d]
        if spans is None:
            return []
        from .village import ym
        rise, set_ = SUN[ym(self.v.now)[1]]
        mids = {"night": 120, "dawn": rise, "morning": (rise + (rise + set_) // 2) // 2, "midday": (rise + set_) // 2,
                "afternoon": ((rise + set_) // 2 + set_) // 2, "evening": min(set_ + 90, DAY - 1)}
        out = []
        for name, _ in SLOTS:
            s = next(x for x in spans if x[0] <= mids[name] < x[1])
            out.append({"slot": name, "verb": s[2], "place": s[3], "target": s[4], "cause": s[5]})
        return out


def check(spans: list, places) -> list:
    """Problems with one day's spans: gaps or overlaps, a change of place without a walk, a walk whose route does
    not join the places either side or is quicker than walking pace."""
    out = []
    if not spans:
        return out
    if spans[0][0] != 0 or spans[-1][1] != DAY:
        out.append("day not covered")
    for a, b in zip(spans, spans[1:]):
        if a[1] != b[0]:
            out.append(f"gap or overlap at {a[1]}")
    for i, s in enumerate(spans):
        if s[2] not in VERBS:
            out.append(f"unknown verb {s[2]}")
        if s[3] not in places.objects:
            out.append(f"unknown place {s[3]}")
        if s[2] == "travelling":
            route = s[6] or []
            prev = spans[i - 1][3] if i else None
            if not route or route[-1] != s[3] or (prev is not None and route[0] != prev):
                out.append(f"walk at {s[0]} does not join its places")
            elif len(route) > 1:
                _, metres = places.route(route[0], route[-1])
                if s[1] - s[0] < math.ceil(metres / WALK) - 1:
                    out.append(f"walk at {s[0]} faster than walking")
        elif i and spans[i - 1][2] != "travelling" and spans[i - 1][3] != s[3]:
            out.append(f"moved from {spans[i - 1][3]} to {s[3]} without a walk at {s[0]}")
    return out
