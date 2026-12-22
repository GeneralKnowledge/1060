"""The Working Village: weekly work and activities on the shared contract (`activity.py`).

Every month has four weeks. In each week every person who is at home and able chooses one activity from
the pack's `[[activity]]` list. They choose by a utility that adds what the work is needed for (their
household's demand left this month), duty (owed labour), their job, their personality (the activity's
`appeal`), the people already going there, their hunger, and their tiredness, plus a little chance.
Demands come from the world: acres to plough, sow and reap in that month's share of the farming year,
week-work owed to the lord, oxen to tend, grain to grind, tools to mend, a wheel to repair. Work done
changes the world: the harvest depends on the labour that went into the fields, owed labour not done
becomes arrears, the mill takes its multure, the smith his fee, tools wear and break.

Places gather people. Who was at the same place in the same week has met; social situations draw their
other person from the people actually met (`meet = true` in the pack). The mill, the smithy and the fields
also make their own situations: the miller deciding who waits, the smith deciding whether to work on
credit, a neighbour's ox in the crops.

What is here is generic machinery plus small domain rules (the fields, the mill, the smith); the content
(activities, appeal, efforts, seasons, fees) is in the pack.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .. import settlements as S
from .personality import stable_rng
from . import personality as P
from . import craft, knowhow, land


def mind_need(v, hid):
    from .mind import hh_need
    return hh_need(v, hid)

WEEKS = 4
DAYS = 6                     # working days in a week


def season(month: int) -> str:
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
            6: "summer", 7: "summer", 8: "summer"}.get(month, "autumn")


class Work:
    def __init__(self, v):
        self.v = v
        self.cfg = v.pack.get("work", {})
        self.acts = {a["id"]: a for a in v.pack.get("activity", [])}
        self.year_done: dict = defaultdict(float)       # (hid, demand) -> days this farming year
        self.year_need: dict = defaultdict(float)
        self.met: dict = defaultdict(set)               # person -> people met at a shared place this month
        self.at: dict = defaultdict(set)                # person -> places attended this month
        self.stats = Counter()                          # (occupation, season, activity) -> days
        self.month_stats: list = []                     # per month: adults, working adults, encounters
        self.encounters = Counter()                     # place kind -> pairs met
        self.absent: dict = defaultdict(set)            # hid -> records that kept members from work this year
        self.helped: dict = defaultdict(set)            # hid -> records of neighbours' hands lent this year
        self.countryside = land.Month()                 # this month's work in the wood, on the common, at the river
        self.labour_records: list = []
        self._employer: dict = {}                       # worker household -> household hiring this week
        self.hired: dict = defaultdict(lambda: defaultdict(float))   # (worker hh, employer hh) -> person -> days
        self.hire_rec: dict = {}                        # (worker hh, employer hh, year) -> record of the hiring
        self._chose: dict = {}                          # (week, person) -> (activity, place key) this month
        self.unable: dict = {}                          # person -> (why, record) this month
        self.located: list = []                         # this month: [week, person, activity, world object id]

    # ---- demands

    def demands(self, u: int, month: int) -> dict:
        """What each household (and each shared place) needs doing this month, in days."""
        v, c = self.v, self.cfg
        share = c["field_season"][month - 1] / sum(c["field_season"])
        d: dict = defaultdict(float)
        for hid, h in v.houses.items():
            if not v.members(hid) or h.hh.cls == "lord":
                continue
            if h.hh.cls != "slave" and h["land"] > 0:
                need = h["land"] * c["field_days_per_acre"] * share
                d[(hid, "fields")] += need
                self.year_need[(hid, "fields")] += need
            reeve = v.reeve() if hasattr(v, "reeve") else None
            remit = reeve is not None and reeve.household == hid and v.pack.get("reeve", {}).get("remit_labour")
            for ob in h.hh.obligations:
                if ob.kind == "labour" and ob.amount > 0 and not remit:   # a reeve's service is remitted
                    need = ob.amount * share
                    d[(hid, "demesne")] += need
                    self.year_need[(hid, "demesne")] += need
            if h.hh.cls in ("bordar", "cottar"):
                need = S.param("hired_days", v.pick) * share
                d[(hid, "demesne")] += need
                self.year_need[(hid, "hired")] += need
            if h.hh.cls == "slave":
                d[(hid, "demesne")] += DAYS * WEEKS * 0.75 * len([m for m in v.members(hid) if m.age(u) >= 12])
            if h["animals"] > 0:
                d[(hid, "animals")] += h["animals"] * c["animal_days_per_head"]
            if v.cons.has("house_failing", hid):
                d[(hid, "repair")] += c["house_repair_days"]
            for rid, need in land.demand(v, hid, month).items():     # wood for the hearth in the cold months
                d[(hid, "fuel")] += need
            if h.get("quern", -9) >= u - 1:                # no miller: the household grinds its grain by hand
                d[(hid, "housework")] += c.get("quern_days", 8)
        for key, need in craft.demand(v, u).items():        # charcoal for the forge, burned from the wood
            d[key] += need
        if v.cons.has("mill_broken", "mill"):
            d[("mill", "repair")] += c["mill_repair_days"] - self.v.state.get("mill_repair_done", 0.0)
        return d

    # ---- the month

    def month(self, u: int):
        from .village import Ctx, Record
        v, c = self.v, self.cfg
        month = self._month(u)
        self.met.clear()
        self.at.clear()
        dem = self.demands(u, month)
        done: dict = defaultdict(float)
        live = [p for p in v.living(u) if p.age(u) >= c.get("work_age", 10)]
        able, why_not = [], {}
        self.unable = why_not                          # who could not work this month, and why (read by days.py)
        for p in live:
            r = self._unable(p, u)
            if r:
                why_not[p.id] = r
                p.counters[f"away:{u // 12}:{month}"] = 1
                if r[1]:
                    self.absent[p.household].add(r[1])
            else:
                able.append(p)
        for p in v.people.values():           # those away (levy, town) are missing from their household's work
            if p.alive(u) and p.away not in (None, "retinue") and p.age(u) >= 12 and p.household in v.houses:
                rid = p.flags.get("levy#rec") or p.flags.get("away#rec")
                if rid:
                    self.absent[p.household].add(rid)
        allowed = {p.id: [a for a in self.acts.values() if Ctx(v, u, p).all(a.get("who"))
                          and (not a.get("resource") or f"stock:{a['resource']}" in v.state)] for p in able}
        places_week = []
        wage = S.param("wage_kg_per_day", v.pick)
        for wk in range(WEEKS):
            # who is hiring this week: households whose own hands leave field work undone and who can pay
            hiring = sorted(((dem.get((hid, "fields"), 0.0) - done.get((hid, "fields"), 0.0), hid) for hid in v.houses
                             if dem.get((hid, "fields"), 0.0) - done.get((hid, "fields"), 0.0) > 2.0
                             and self._can_hire(hid, wage)), reverse=True)
            self._employer = {}
            for hid in (v.houses if v.p.get("hire", False) else ()):   # parked: made the population worse (see PR)
                own = dem.get((hid, "fields"), 0.0) - done.get((hid, "fields"), 0.0)
                if own <= 0.5:
                    emp = next((e for _, e in hiring if e != hid), None)
                    if emp:
                        self._employer[hid] = emp
            order = sorted(able, key=lambda p: stable_rng(v.seed, "order", u, wk, p.id).random())
            here: dict = defaultdict(list)
            practised: list = []
            for p in order:
                best, bu = None, -1e9
                for a in allowed[p.id]:
                    key = self._key(a, p)
                    left = dem.get(key, 0.0) - done.get(key, 0.0) if a.get("demand") else None
                    if a.get("demand") and left <= 0.5:
                        continue
                    util = self._utility(p, a, left, here, u, wk)
                    if util > bu:
                        best, bu = a, util
                if best is None:
                    continue
                key = self._key(best, p)
                eff = self._efficiency(p, best)
                days = DAYS * eff
                if best.get("demand"):
                    days = min(days, dem.get(key, 0.0) - done.get(key, 0.0))   # a week's work, no more than was needed
                    done[key] += days
                    if key[1] in ("fields", "demesne", "animals"):
                        self.year_done[key] += days
                    if best.get("demand") == "hired_fields":
                        self.hired[(p.household, key[0])][p.id] += days
                place = self._place(best, p)
                self._chose[(wk, p.id)] = (best["id"], place)
                here[place].append(p.id)
                self.at[p.id].add(place.split(":")[0])
                self.stats[(p.occupation, season(month), best["id"])] += days
                p.counters["fatigue"] = round(min(1.0, max(0.0, p.counters.get("fatigue", 0.0) + best.get("effort", 0.0))), 2)
                if best.get("skill"):
                    p.skills[best["skill"]] = round(min(0.98, p.skills[best["skill"]] + c.get("learn_per_week", 0.002)), 3)
                if best.get("technique"):
                    practised.append((p, best["technique"], place))
                if best.get("resource"):
                    self.countryside.add(best["resource"], p, days, best.get("yields") or land.specs(v)[best["resource"]]["yields"])
                if best["id"] == "fields":
                    h = v.houses[p.household]
                    h["tools"] = round(max(0.0, h.get("tools", 1.0) - c["tool_wear_per_day"] * days), 3)
                p.counters.setdefault("worked", Counter())[best["id"]] += 1
            for p, tech, place in practised:          # after the week: who worked beside whom
                knowhow.practise(v, p, tech, here.get(place, []), u)
            places_week.append(here)
        self._pay_hired(u, month)
        self._errands(u, month, places_week)
        self._locate(u, places_week)
        n_enc = self._encounters(u, places_week)
        working = sum(1 for p in able if p.counters.get("worked"))
        self.month_stats.append({"unit": u, "adults": len(live), "able": len(able), "working": working,
                                 "encounters": n_enc})
        for p in able:
            p.counters.pop("worked", None)
        self._consequences(u, month, dem, done, places_week)
        land.settle(v, u, self.countryside)
        self.countryside = land.Month()

    def _can_hire(self, hid, wage) -> bool:
        """A household hires only if hands, not oxen, limit its sowing (more days on strips no team can plough
        grow nothing), and it can pay a week's wages and still keep six months' food."""
        v = self.v
        h = v.houses[hid]
        fallow = S.param("fallow_share", v.pick)
        team = (h.hh.livestock / S.TEAM_OXEN) * S.param("acres_per_ploughland", v.pick) * (1 - fallow) + h.hh.team_acres
        if team < 0.9 * h.hh.land_acres * (1 - fallow):
            return False
        keep = 6 * mind_need(v, hid) * v.pm
        return h.hh.store_kg - keep > DAYS * wage * 2

    def _pay_hired(self, u, month):
        """Wages for the month's hired field work, paid in grain by the household that hired. The first hiring
        between two households in a year is a record (citing what left the employer short of hands, and the
        worker's household's need); the month's pay cites it."""
        from .village import Record
        v, C = self.v, self.v.cons
        wage = S.param("wage_kg_per_day", v.pick)
        year = u // 12
        for (whh, emp), by in sorted(self.hired.items()):
            days = sum(by.values())
            if days <= 0 or emp not in v.houses or whh not in v.houses:
                continue
            boss, worker = v.head_of(emp), v.people[max(by, key=by.get)]
            k = (whh, emp, year)
            if k not in self.hire_rec:
                why = [x for x in (v.houses[emp]["cause"].get("labour"), v.houses[emp]["cause"].get("members"),
                                   v.houses[whh]["cause"].get("food")) if x] or ["roll:hire"]
                rec = v.add_record(Record("", u, "economy", "work",
                                          f"{worker.name} takes work on {boss.name if boss else 'a neighbour'}'s fields, "
                                          f"for {wage:g} kg of grain a day.", worker.id, boss.id if boss else None, why,
                                          involved=[worker.id] + ([boss.id] if boss else [])))
                self.hire_rec[k] = rec.id
                if boss:
                    C.relationship(worker.id, boss.id, "trust", 0.03, rec.id, lo=0.0)
            pay = round(min(days * wage, max(0.0, v.houses[emp].hh.store_kg - 3 * mind_need(v, emp) * v.pm)), 1)
            if pay >= 1:
                C.act({"kind": "transfer", "from": emp, "to": whh, "amount": pay, "note": "wages for field work"},
                      self.hire_rec[k])
                v.houses[whh]["cause"]["food"] = self.hire_rec[k] if v.hattr(whh, "food") >= 1 else \
                    v.houses[whh]["cause"].get("food", self.hire_rec[k])
        self.hired.clear()

    def _month(self, u):
        from .village import ym
        return ym(u)[1]

    # ---- choosing

    def _key(self, a, p):
        if a.get("demand") == "repair_mill":
            return ("mill", "repair")
        if a.get("demand") == "hired_fields":          # work on another household's fields, for a wage
            emp = self._employer.get(p.household)
            return (emp, "fields") if emp else (p.household, "hired_none")
        return (p.household, a["demand"]) if a.get("demand") else (p.household, a["id"])

    def _locate(self, u, places_week):
        """Each adult's week as an object in the world (Places.at): the strip, building or ground they worked at,
        with the activity chosen (an errand to the mill or forge is its own place that week)."""
        pl = getattr(self.v, "places", None)
        self.located = []
        if pl is None:
            self._chose = {}
            return
        for wk, here in enumerate(places_week):
            for key in sorted(here):
                for pid in here[key]:
                    p = self.v.people[pid]
                    act, chosen_at = self._chose.get((wk, pid), ("errand", None))
                    self.located.append([wk, pid, act if chosen_at == key else "errand", pl.at(key, p, u, wk)])
        self._chose = {}

    def _place(self, a, p) -> str:
        if a.get("demand") == "hired_fields" and self._employer.get(p.household):
            return f"holding:{self._employer[p.household]}"
        pl = a.get("place", "house")
        return f"{pl}:{p.household}" if pl in ("holding", "house") else pl

    def lend_hands(self, from_hid: str, to_hid: str, days: float, rid: str) -> float:
        """Neighbours' hands on another household's fields: the days move from the helpers' own field work to
        the household that asked (one pair of hands cannot be in two places), and the year's work cites it."""
        have = self.year_done.get((from_hid, "fields"), 0.0)
        d = round(min(days, max(0.0, have)), 1) if from_hid in self.v.houses else 0.0
        if d <= 0:
            return 0.0
        self.year_done[(from_hid, "fields")] = have - d
        self.year_done[(to_hid, "fields")] = self.year_done.get((to_hid, "fields"), 0.0) + d
        self.helped[to_hid].add(rid)
        return d

    def _unable(self, p, u):
        """Why someone cannot work this month, and the record that made it so."""
        C = self.v.cons
        if C.has("wounded", p.id) and p.health < 0.5:
            return ("wounded", C.current("wounded", p.id).record)
        if p.health < self.cfg.get("sick_below", 0.35):
            h = self.v.houses[p.household]
            return ("sick", h["cause"].get("food") if h.get("hungry") else None)
        return None

    def _utility(self, p, a, left, here, u, wk) -> float:
        v, c = self.v, self.cfg
        w = c["weights"]
        util = a.get("base", 0.0)
        if left is not None:
            util += w["need"] * min(1.0, left / DAYS)
        if a.get("duty"):
            lord = v.state.get("lord")
            util += w["duty"] * (0.5 + p.persona["loyalty"] - 0.5 * (v.rel(p.id, lord)["affection"] < -0.3 if lord else 0))
        if p.occupation in a.get("jobs", []):
            util += w["job"]
        s, _ = P.appeal(a.get("appeal", {}), p.persona, p.skills)
        util += w["persona"] * s
        place = self._place(a, p)
        others = here.get(place, [])
        if others:
            util += w["company"] * sum(v.rel(p.id, q)["affection"] for q in others[:6]) / min(6, len(others))
        food = v.hattr(p.household, "food")
        if a.get("feeds") and food < 3:
            util += w["hunger"] * (3 - food) / 3
        util -= w["fatigue"] * p.counters.get("fatigue", 0.0) * a.get("effort", 0.0) * 10
        if a["id"] == "rest":
            util += w["fatigue"] * p.counters.get("fatigue", 0.0) * 1.5
        g = -math.log(-math.log(max(1e-9, stable_rng(v.seed, "work", u, wk, p.id, a["id"]).random())))
        return util + c.get("noise", 0.3) * g

    def _efficiency(self, p, a) -> float:
        e = max(0.2, min(1.0, p.health + 0.2))
        if a.get("technique"):                         # a skilled hand does more in a week than a learner
            e *= 0.85 + 0.2 * knowhow.prof(p, a["technique"])
        if a.get("heavy") and self.v.cons.has("maimed", p.id):
            e *= self.cfg.get("maimed_efficiency", 0.6)
        if a["id"] == "fields" and self.v.cons.has("tools_worn", p.household):
            e *= self.cfg.get("worn_tools_efficiency", 0.75)
        if p.age(self.v.now) < 14:
            e *= 0.6
        if p.counters.get("fatigue", 0) > 0.8:
            e *= 0.8
        return e

    # ---- errands: the mill and the smithy, once a month, without giving up a week's work

    def _errands(self, u, month, places_week):
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        miller = self._worker("miller", u)
        smith = self._worker("smith", u)
        mill_ok = miller is not None and not C.has("mill_broken", "mill")
        for hid, h in sorted(v.houses.items()):
            ms = [m for m in v.members(hid) if m.age(u) >= 12 and m.id not in (miller.id if miller else "",)]
            if not ms or h.hh.cls in ("slave",) or (miller and hid == miller.household):
                continue
            goer = max(ms, key=lambda m: stable_rng(v.seed, "errand", u, m.id).random() + m.persona["social"])
            wk = int(stable_rng(v.seed, "errand_week", u, hid).random() * WEEKS)
            if mill_ok:
                places_week[wk]["mill"].append(goer.id)
            else:
                h["unmilled"] = h.get("unmilled", 0) + 1
            if smith and C.has("tools_worn", hid) and hid != smith.household:
                places_week[(wk + 1) % WEEKS]["smithy"].append(goer.id)
        if mill_ok:
            self._mill(u, miller, places_week)
        if smith:
            self._smithy(u, smith, places_week)

    def _worker(self, job, u):
        ws = [p for p in self.v.living(u) if p.occupation == job and p.age(u) >= 14
              and not self.v.cons.has("wounded", p.id)]
        return sorted(ws, key=lambda p: p.born)[0] if ws else None

    def _mill(self, u, miller, places_week):
        """The miller grinds for whoever comes; if more come in a week than he can serve, he decides who waits."""
        from .generator import Situation
        from . import resolver
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        served = []
        for wk, here in enumerate(places_week):
            q = [pid for pid in here.get("mill", []) if pid != miller.id]
            if not q:
                continue
            cap = c["mill_capacity"] * (1.0 if self._worked_at(miller, here, "mill") else 0.5)
            if len(q) > cap:
                waiting = min(q, key=lambda pid: (v.rel(miller.id, pid)["affection"],
                                                  stable_rng(v.seed, "millq", u, pid).random()))
                sit = self._situation("mill_queue", miller, v.people[waiting], ["fact:mill_queue:" + str(u)])
                rec = resolver.resolve(v, sit, u) if sit else None
                if rec and rec.action == "make_them_wait":
                    q.remove(waiting)
                    v.houses[v.people[waiting].household]["unmilled"] = v.houses[v.people[waiting].household].get("unmilled", 0) + 1
            served += q
        if not served:
            return
        rec = v.add_record(Record("", u, "economy", "work", f"{miller.name} grinds at the mill for "
                                  f"{len(served)} households.", miller.id, cause=["fact:mill"], involved=[miller.id]))
        rec.technique = "milling"
        v.state["tech_used:milling"] = (u, rec.id)
        for pid in served:
            hid = v.people[pid].household
            kg = round(self._monthly_kg(hid) * c["multure"], 1)
            if kg > 0 and v.houses[hid]["food"] > 0.5:
                C.act({"kind": "transfer", "from": hid, "to": miller.household, "amount": kg}, rec.id)

    def _worked_at(self, p, here, place) -> bool:
        return p.id in here.get(place, [])

    def _monthly_kg(self, hid):
        from . import mind
        return mind.hh_need(self.v, hid) * self.v.pm

    def _smithy(self, u, smith, places_week):
        """The smith mends worn ploughshares and tools, for a fee, on credit, or not at all."""
        from . import resolver
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        h_lack = {}
        for wk, here in enumerate(places_week):
            for pid in list(here.get("smithy", [])):
                p = v.people[pid]
                hid = p.household
                if not C.has("tools_worn", hid):
                    continue
                lacking = craft.missing(v, smith.household, "smithing")
                if lacking:                                # a cold forge: no iron or no charcoal
                    if not h_lack.get(hid):
                        craft.lack_record(v, u, smith, p, "smithing", lacking)
                        h_lack[hid] = 1
                    continue
                fee = c["smith_fee_kg"]
                h = v.houses[hid]
                can = h["food"] * v.pm - 3 * self._monthly_kg(hid) >= fee or h["silver"] * v.pm >= fee
                if can:
                    q = craft.quality(v, smith, "smithing")
                    rough = q < c.get("rough_below", 0.75)
                    rec = v.add_record(Record("", u, "economy", "work", f"{smith.name} mends {p.name}'s ploughshare"
                                              + (", a rough job that will not last." if rough else "."),
                                              smith.id, p.id, cause=[C.current("tools_worn", hid).record]
                                              + [x for x in (v.houses[smith.household].extra.get("iron_record"),
                                                             v.houses[smith.household].extra.get("charcoal_record"),
                                                             smith.flags.get("took_up:smithing#rec")) if x],
                                              involved=[smith.id, p.id]))
                    rec.technique = "smithing"
                    v.state["tech_used:smithing"] = (u, rec.id)
                    if h["silver"] * v.pm >= fee:
                        C.resource(hid, "goods", -fee, rec.id)
                        C.resource(smith.household, "goods", fee, rec.id)
                    else:
                        C.act({"kind": "transfer", "from": hid, "to": smith.household, "amount": fee}, rec.id)
                    hand = knowhow.hand_of(v, smith, "smithing", u)
                    share = knowhow.specs(v).get("smithing", {}).get("hand_share", 0.0)
                    if hand is not None and share and hand.household != smith.household:
                        # the hand at the bellows takes his share of what the work earned
                        C.act({"kind": "transfer", "from": smith.household, "to": hand.household,
                               "amount": round(fee * share, 1), "note": "a hand's share of the fee"}, rec.id)
                        v.houses[hand.household]["cause"]["food"] = rec.id
                        rec.text += f" {hand.name} works beside {smith.name} and takes a share of the fee."
                        rec.involved.append(hand.id)
                        knowhow.practise(v, hand, "smithing", [smith.id], u)
                    craft.use(v, smith.household, "smithing")
                    self._mended(hid, rec.id, q)
                    C.memory(p, "poor_work" if rough else "good_work", smith.id, rec.id, round(q if not rough else 1 - q, 2),
                             f"{smith.name} {'botched' if rough else 'did good work on'} the ploughshare")
                else:
                    sit = self._situation("smith_credit", smith, p, [C.current("tools_worn", hid).record])
                    rec = resolver.resolve(v, sit, u) if sit else None
                    if rec and rec.action in ("mend_on_credit", "mend_for_work"):
                        craft.use(v, smith.household, "smithing")
                        self._mended(hid, rec.id, craft.quality(v, smith, "smithing"))

    def _mended(self, hid, rid, quality=1.0):
        self.v.houses[hid]["tools"] = quality          # a rough mend wears out sooner
        self.v.cons.close("tools_worn", hid, rid)

    def _situation(self, sid, actor, other, because):
        from .generator import Situation
        from .village import Ctx
        v = self.v
        s = next((x for x in v.pack["situation"] if x["id"] == sid), None)
        if s is None:
            return None
        ctx = Ctx(v, v.now, actor, other)
        opts = [v.pack["action"][x] | {"id": x} for x in s["actions"] if ctx.all(v.pack["action"][x].get("requires"))]
        if not opts:
            return None
        v.sit_stats[(sid, "detected")] += 1
        v.sit_stats[(sid, "resolved")] += 1
        return Situation(sid, actor, other, s.get("urgency", 1.0), opts, [b for b in because if b])

    # ---- meeting

    def _encounters(self, u, places_week) -> int:
        n = 0
        cap = self.cfg.get("meet_cap", 4)
        for wk, here in enumerate(places_week):
            for place, ids in here.items():
                ids = sorted(set(ids))
                if len(ids) < 2:
                    continue
                for p in ids:
                    others = [q for q in ids if q != p]
                    if len(others) > cap:              # in a crowd, people seek out friends and keep away from enemies
                        others = sorted(others, key=lambda q: stable_rng(self.v.seed, "meet", u, wk, p, q).random()
                                        - self._bond(p, q))[:cap]
                    for q in others:
                        if q not in self.met[p]:
                            self.met[p].add(q)
                            self.met[q].add(p)
                            n += 1
                            self.encounters[place.split(":")[0]] += 1
        return n

    def _bond(self, p, q) -> float:
        """How much p seeks out q in a crowd: liking and friendship draw them together, a grudge or the belief that
        q is a thief keeps them apart."""
        from . import mind
        v = self.v
        a, b = v.people.get(p), v.people.get(q)
        if a is None or b is None:
            return 0.0
        f, g = mind.strongest(a, "friendship", q), mind.strongest(a, "grievance", q)
        thief = mind.reputation(v.pack, a, q, "thief")[0]    # what p believes of q, heard or seen: kept at arm's length
        return (0.5 * v.rel(p, q)["affection"] + 0.5 * (f.weight if f else 0.0) - 0.6 * (g.weight if g else 0.0)
                - 0.6 * thief)

    # ---- what the month's work did to the world

    def _consequences(self, u, month, dem, done, places_week):
        from . import resolver
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        for hid, h in sorted(v.houses.items()):
            if not v.members(hid):
                continue
            if h.get("tools", 1.0) < c["tools_worn_below"] and not C.has("tools_worn", hid):
                head = v.head_of(hid)
                rec = v.add_record(Record("", u, "economy", "work", f"The ploughshare of {head.name if head else hid}'s "
                                          "household is worn and blunt.", head.id if head else None,
                                          cause=["fact:wear:" + hid], involved=[head.id] if head else []))
                C.open("tools_worn", hid, rec.id, "worn ploughshare and tools")
            if h.get("unmilled"):
                h["unmilled"] = 0
                h["quern"] = u                              # ground by hand at home: next month's housework is longer
                self.v.state.setdefault("hand_grinding", Counter())[hid] += 1
            # oxen left untended in the growing months stray into a neighbour's crops
            need = dem.get((hid, "animals"), 0.0)
            if need and month in c.get("crop_months", []) and done.get((hid, "animals"), 0.0) < c["untended_below"] * need:
                if v.roll("stray", hid, u) < c["stray_chance"]:
                    self._stray(u, hid)
        # the mill wears out
        if self._worker("miller", u) and not C.has("mill_broken", "mill") and v.roll("mill_breaks", u) < c["mill_break_chance"]:
            miller = self._worker("miller", u)
            rec = v.add_record(Record("", u, "economy", "work", f"The mill wheel breaks; {miller.name} cannot grind.",
                                      miller.id, cause=["roll:mill_breaks"], involved=[miller.id]))
            C.open("mill_broken", "mill", rec.id, "the mill wheel is broken")
            v.state["mill_repair_done"] = 0.0
            v.state["mill_broken_record"] = rec.id
        if C.has("mill_broken", "mill"):
            v.state["mill_repair_done"] = v.state.get("mill_repair_done", 0.0) + done.get(("mill", "repair"), 0.0)
            if v.state["mill_repair_done"] >= c["mill_repair_days"]:
                who = sorted({pid for here in places_week for pid in here.get("mill_works", [])})
                names = ", ".join(v.people[p].name for p in who) or "the miller"
                rec = v.add_record(Record("", u, "economy", "work", f"The mill wheel is mended by {names}.",
                                          who[0] if who else None, cause=[C.current("mill_broken", "mill").record],
                                          involved=who))
                C.close("mill_broken", "mill", rec.id)
                miller = self._worker("miller", u)
                for pid in who:
                    if miller and pid != miller.id and v.people[pid].household != miller.household:
                        C.relationship(pid, miller.id, "trust", 0.05, rec.id)
                        C.memory(miller, "gratitude", pid, rec.id, 0.3, f"{v.people[pid].name} helped mend the mill")
        for p in v.living(u):                  # rest restores; the work kept going
            if not any(p.id in here.get(f"house:{p.household}", []) for here in places_week):
                pass
            p.counters["fatigue"] = round(max(0.0, p.counters.get("fatigue", 0.0) - c["recover_per_month"]), 2)

    def _stray(self, u, hid):
        from . import resolver
        from .village import Record
        v, C = self.v, self.v.cons
        owner = v.head_of(hid)
        heads = [v.head_of(x) for x in sorted(v.houses) if x != hid and v.members(x) and v.houses[x]["land"] > 0
                 and v.houses[x].hh.cls not in ("lord", "slave")]
        heads = [x for x in heads if x is not None]
        if not owner or not heads:
            return
        victim = heads[int(v.roll("stray_into", hid, u) * len(heads))]
        rec = v.add_record(Record("", u, "economy", "work", f"{owner.name}'s ox, left untended, gets into "
                                  f"{victim.name}'s barley.", owner.id, victim.id, cause=["fact:untended:" + hid],
                                  involved=[owner.id, victim.id]))
        C.resource(victim.household, "food", -self.cfg["stray_damage_pm"] * v.pm, rec.id)
        v.houses[victim.household]["cause"]["food"] = rec.id
        sit = self._situation("animals_in_crops", victim, owner, [rec.id])
        if sit:
            resolver.resolve(v, sit, u)

    # ---- Michaelmas: the harvest depends on the work that went into it

    def before_harvest(self, u, year):
        """The shared economy's harvest sows min(arable, workers x acres a worker can manage). Its default
        workers are a share of the household's people; here we hand it the field days actually worked this
        year (and the days worked on the demesne), and it converts them (one rule, in settlements.py)."""
        v = self.v
        self._shares = {}
        for hid, h in v.houses.items():
            need = self.year_need.get((hid, "fields"), 0.0)
            if need <= 0 or not v.members(hid):
                continue
            days = self.year_done.get((hid, "fields"), 0.0)
            why = sorted(self.absent.get(hid, set()) | self.helped.get(hid, set()))   # hands away, and hands lent
            v.econ.apply({"kind": "work_done", "household": hid, "field_days": round(days, 1), "record": "fact:work",
                          **({"cause": why[-1]} if why else {})})
            self._shares[hid] = min(1.0, days / need)
        demesne = sum(d for (hid, k), d in self.year_done.items() if k == "demesne")
        v.econ.apply({"kind": "work_done", "settlement": v.sid, "demesne_days": round(demesne, 1), "record": "fact:work"})
        self.share_teams(u, year)

    def share_teams(self, u, year):
        """Co-aration: a household without oxen enough for its strips asks one with a team to spare (kin first,
        then whoever its head is on best terms with). The lender agrees unless there is bad blood; the borrower
        owes grain for it after the harvest (pack work.plough_fee_kg an acre). Without this a household that sold
        its ox could never plough again (the shared economy limits sowing by oxen)."""
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        s = v.econ.settlements[v.sid]
        fallow = S.param("fallow_share", v.pick)
        cap = {}
        for hid, h in v.houses.items():
            if h.hh.cls in ("slave",) or not v.members(hid) or h.hh.land_acres <= 0 and h.hh.cls != "lord":
                continue
            arable = h.hh.land_acres * (1 - fallow)
            fc = v.econ.field_capacity(h.hh, s, arable)
            team = (h.hh.livestock / S.TEAM_OXEN) * S.param("acres_per_ploughland", v.pick) * (1 - fallow)
            want = s.demesne_acres * (1 - fallow) if h.hh.cls == "lord" else min(arable, fc["labour_acres"])
            cap[hid] = {"want": want, "plough": fc["plough_acres"], "team": team}
        spare = {hid: x["team"] - x["want"] for hid, x in cap.items() if x["team"] - x["want"] >= 1.0}
        for hid, x in sorted(cap.items()):
            gap = x["want"] - x["plough"]
            if gap < 1.0 or not spare:
                continue
            me = v.head_of(hid)
            if me is None:
                continue
            def rank(o):
                them = v.head_of(o)
                if them is None:
                    return -9
                return (1.0 if v.kin(me, them) else 0.0) + v.rel(me.id, them.id)["affection"] + v.rel(me.id, them.id).get("trust", 0.0)
            for o in sorted(spare, key=lambda o: (-rank(o), o)):
                them = v.head_of(o)
                if them is None or o == hid:
                    continue
                r = v.rel(me.id, them.id)
                why = [x_ for x_ in (v.houses[hid]["cause"].get("animals"),) if x_] or [f"fact:capacity:{hid}:{year}"]
                if r["affection"] < -0.2 or any(m.kind in ("grievance", "cheated") and m.about == me.id and m.weight >= 0.5
                                                 for m in them.memories):
                    rec = v.add_record(Record("", u, "economy", "work", f"{me.name} has no team to plough with and asks "
                                              f"{them.name} to lend his; {them.name} will not.", me.id, them.id, why,
                                              involved=[me.id, them.id]))
                    C.memory(me, "grievance", them.id, rec.id, 0.3, f"{them.name} would not lend his team")
                    continue
                acres = round(min(gap, spare[o]), 1)
                fee = round(acres * c.get("plough_fee_kg", 10.0), 1)
                rec = v.add_record(Record("", u, "economy", "work", f"{them.name}'s team ploughs {acres:g} acres of "
                                          f"{me.name}'s strips, for {fee:g} kg of grain after the harvest.", them.id, me.id,
                                          why, involved=[me.id, them.id]))
                C.act({"kind": "plough_share", "household": hid, "from": o, "acres": acres}, rec.id)
                C.obligation(hid, o, "debt", fee, rec.id, year + 1, note="for the loan of a plough team")
                C.relationship(me.id, them.id, "trust", 0.05, rec.id, lo=0.0)
                v.houses[hid]["cause"]["animals"] = rec.id
                spare[o] -= acres
                if spare[o] < 1.0:
                    del spare[o]
                break

    def after_harvest(self, u, year, hrec, sigs):
        """Records for what the year's work did: fields short of hands (the economy's labour_short signal,
        citing whatever kept people away), owed week-work not done (arrears), wages not earned."""
        from .village import Record
        v, c, C = self.v, self.cfg, self.v.cons
        lord = v.state.get("lord_house")
        wage = S.param("wage_kg_per_day", v.pick)
        short = {g["household"]: g for g in sigs if g.get("kind") == "labour_short"}
        for hid, h in sorted(v.houses.items()):
            ms = v.members(hid)
            if not ms:
                continue
            head = v.head_of(hid)
            causes = [x for x in ([hrec] + sorted(self.absent.get(hid, set()) | self.helped.get(hid, set()))) if x]
            need = self.year_need.get((hid, "fields"), 0.0)
            if hid in self._shares:
                g = short.get(hid)
                text = (f"{head.name if head else hid}'s household works {round(self.year_done.get((hid, 'fields'), 0))} of "
                        f"{round(need)} days its fields needed this year")
                text += (f"; {g['unsown_acres']} acres go unsown." if g else ".")
                if g:
                    rec = v.add_record(Record("", u, "economy", "work", text, head.id if head else None,
                                              cause=causes + [f["id"] for f in g.get("causes", [])
                                                              if f["id"].startswith("fact:labour")],
                                              involved=[m.id for m in ms]))
                    h["cause"]["food"] = rec.id
                    h["cause"]["labour"], h["cause"]["labour_year"] = rec.id, year   # the shortage record cites it
                    rid = rec.id
                else:
                    rid = None
                self.labour_records.append({"year": year, "household": hid, "share": round(self._shares[hid], 2),
                                            "record": rid, "unsown_acres": g["unsown_acres"] if g else 0.0})
            owed = self.year_need.get((hid, "demesne"), 0.0)
            if owed > 0 and lord and lord != hid:
                got = self.year_done.get((hid, "demesne"), 0.0)
                miss = max(0.0, owed - got)
                if miss > c.get("labour_slack_days", 10):
                    from . import reeve
                    dec = reeve.arrears(v, head, miss, causes or ["fact:labour"], u)   # the reeve's own reckoning
                    if dec is None or dec.action != "let_it_pass":
                        r2 = v.add_record(Record("", u, "economy", "work", f"{head.name if head else hid}'s household owes "
                                                 f"{round(miss)} days of week-work it did not do; the reeve counts it as arrears.",
                                                 head.id if head else None, cause=[dec.id] if dec else (causes or ["fact:labour"]),
                                                 involved=[m.id for m in ms]))
                        C.obligation(hid, lord, "arrears", miss * wage, r2.id, year + 1, "week-work not done")
            hired = self.year_need.get((hid, "hired"), 0.0)
            if hired > 0:
                got = max(0.0, self.year_done.get((hid, "demesne"), 0.0) - owed)
                miss = max(0.0, hired - got)
                if miss > c.get("labour_slack_days", 10):
                    r3 = v.add_record(Record("", u, "economy", "work", f"{head.name if head else hid}'s household earns "
                                             f"wages for only {round(got)} of {round(hired)} days on the demesne.",
                                             head.id if head else None, cause=causes or ["fact:labour"],
                                             involved=[m.id for m in ms]))
                    C.resource(hid, "food", -miss * wage, r3.id)
        self.year_done.clear()
        self.year_need.clear()
        self.absent.clear()
        self.helped.clear()

    # ---- measures

    def summary(self) -> dict:
        by_job = defaultdict(lambda: defaultdict(float))
        for (occ, sea, act), d in self.stats.items():
            by_job[occ][f"{sea}:{act}"] += round(d, 1)
        ms = self.month_stats
        return {"days_by_occupation_season_activity": {k: dict(sorted(v.items())) for k, v in sorted(by_job.items())},
                "share_of_able_adults_working": round(sum(m["working"] for m in ms) / max(1, sum(m["able"] for m in ms)), 3),
                "share_of_adults_able": round(sum(m["able"] for m in ms) / max(1, sum(m["adults"] for m in ms)), 3),
                "encounters": sum(m["encounters"] for m in ms),
                "encounters_by_place": dict(self.encounters.most_common()),
                "harvest_labour_share": _quantiles([x["share"] for x in self.labour_records]),
                "unsown_acres": round(sum(x["unsown_acres"] for x in self.labour_records), 1),
                "households_short_of_hands": sum(1 for x in self.labour_records if x["unsown_acres"] > 0)}


def _quantiles(xs):
    if not xs:
        return {}
    xs = sorted(xs)
    pick = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
    return {"p10": pick(0.1), "median": pick(0.5), "p90": pick(0.9), "n": len(xs)}
