"""The living region: what a viewer may show, and only what the simulation knows (step 4 of the visual prototype).

Active only with a pack that has a `[living]` table (`region_living.toml`); `region.toml` and `region_resist.toml`
runs never reach this code.

Three parts, each kept honest:

1. **Whereabouts.** Every represented person, every week of the regional clock: the settlement the simulation
   records them in (`region.people[...]["location"]`), and the records that put them somewhere else that week
   (a market trip, a robbery on a road, a court day, a raid at home). The realm acts once a month, so most weeks
   have no recorded activity: that is said, not filled in. No route or departure time is ever invented.
2. **Decisions by all eligible adults.** With `all_adults`, a grown dependant in a hungry household faces hunger
   through the same situation and the same `mind.decide` as the head: begging, working for food, asking kin,
   stealing, enduring, or leaving on their own. Holdings decide what each can do (a dependant owns no land to sell).
3. **Buildings with stable ids.** Every household's house, the lord's hall and the market place exist from the
   founding record. A house's occupancy is derived from its household. A hall becomes fortified only through a
   lord's decision, grain spent feeding the workers, labour demanded of tenants (each order decided by the tenant)
   and a completion record. A fortified hall defends its own household only when there are people in it to defend
   it; a hall with no one able in it holds nothing. When the work is done the lord decides whether his tenants
   may drive their beasts inside when outlaws come.
"""

from __future__ import annotations

from collections import defaultdict

LIVING_ACTIONS = {"fortify_seat", "leave_seat"}

# what each kind of record says about where its people were that week (anything else: their own settlement)
SITE = {"robbed_on_road": "route", "ruling": "court", "league_petition": "court", "order_outcome": "home"}


class Living:
    def __init__(self, w):
        self.w = w
        self.cfg = dict(w.pack["living"])
        if w.variant.get("heads_only"):
            self.cfg["all_adults"] = False
        self.week_no = -1
        self.weeks: list = []                     # week index -> (year, week of year, first day, last day)
        self.seen: dict[str, list] = {}           # person -> [(week index, place)] whenever it changes
        self.gone: dict[str, tuple] = {}          # person -> (week index, record) when they stop being represented
        self.buildings: dict[str, dict] = {}
        self.by_household: dict[str, str] = {}
        self.projects: dict[str, dict] = {}       # building -> fortification in progress
        self.asked: dict[str, int] = {}           # household -> month it last asked kin, a lender, the lord or community
        self.stats = defaultdict(int)
        self.aid = None
        if self.cfg.get("aid"):
            from .aid import Aid
            self.aid = Aid(self)
        self.found()

    # ------------------------------------------------------------ buildings

    def building(self, kind: str, settlement: str, household: str | None, cause: str, coverage: str) -> str:
        n = len(self.buildings) + 1
        bid = f"bld:{n:04d}"
        self.buildings[bid] = {"id": bid, "kind": kind, "settlement": settlement, "household": household,
                               "state": "standing", "fortified": False, "occupied": household is not None,
                               "provenance": "world-generated", "coverage": coverage, "record": cause,
                               "history": [cause]}
        if household:
            self.by_household[household] = bid
        return bid

    def found(self):
        w = self.w
        r0 = w.region.ledger[0]["id"]
        for sid in sorted(w.eco.settlements):
            st = w.eco.settlements[sid]
            for h in st.households:
                kind = w.kinds.get(h.id)
                if kind == "store":
                    continue
                if kind == "lordship":
                    self.building("hall", sid, h.id, r0, "occupancy derived; fortification fully causal")
                else:
                    self.building("house", sid, h.id, r0, "occupancy derived from the household; nothing else simulated")
        mk = w.pack["world"]["market"]["id"]
        self.building("market_place", mk, None, r0, "where buying, selling and the court happen; no structure simulated")
        rid = w.record("buildings_laid_out", f"{len(self.buildings)} buildings stand at the founding", [r0],
                       buildings=sorted(self.buildings))
        for b in self.buildings.values():
            b["record"], b["history"] = rid, [rid]

    def seat_of(self, lord) -> dict | None:
        bid = self.by_household.get(lord.household)
        b = self.buildings.get(bid) if bid else None
        return b if b and b["kind"] == "hall" else None

    def occupancy(self):
        """A house is empty when its household has gone: derived, with the record that emptied it."""
        w = self.w
        for b in self.buildings.values():
            if b["household"] and b["occupied"] and b["household"] not in w.heads:
                b["occupied"] = False
                last = next((r["id"] for r in reversed(w.region.ledger) if r.get("household") == b["household"]
                             and r["kind"] in ("left", "household_ended", "death")), None) or b["record"]
                b["state"] = "empty"
                b["history"].append(last)
                w.record("building_empty", f"the {b['kind']} of {w.label_inv(b['household'])} stands empty", [last],
                         building=b["id"], household=b["household"])

    # ------------------------------------------------------------ the fortifiable seat

    def raids_near(self, sid: str, months: int = 12) -> int:
        u0 = self.w.u - months
        return sum(1 for r in self.w.region.ledger if r["kind"] == "raid" and r.get("settlement") == sid and r.get("unit", 0) >= u0)

    def attr(self, p, name: str):
        w = self.w
        if self.aid is not None:
            v = self.aid.attr(p, name)
            if v is not None:
                return v
        if name == "raids_here":
            return min(3, self.raids_near(w.place(p)))
        if name == "seat_raided":
            return int(any(r["kind"] == "raid" and r.get("household") == p.household and r.get("unit", 0) >= w.u - 12
                           for r in w.region.ledger[-600:]))
        return None

    def requirement(self, req: str, a, t, ctx):
        w = self.w
        if self.aid is not None:
            res = self.aid.requirement(req, a, t, ctx)
            if res is not NotImplemented:
                return res
        if req == "seat_unfortified":
            b = self.seat_of(a)
            ok = b is not None and not b["fortified"] and b["id"] not in self.projects
            return None if ok else (f"missing:{req}", "has no hall that is unfortified and not being built")
        if req == "household_unasked":
            return None if self.asked.get(a.household) != w.u else (f"missing:{req}", "the household has already asked this month")
        if req == "all_adults":
            return None if self.cfg.get("all_adults") else (f"missing:{req}", "only heads decide (experiment)")
        return NotImplemented

    def lords(self):
        w = self.w
        for e in sorted(w.entities.values(), key=lambda e: e.id):
            if e.kind == "manor":
                lord = w.holder(e.id, "lord")
                if lord is not None and lord.id in w.region.people:
                    yield e, lord

    def month(self):
        w = self.w
        self.occupancy()
        if self.aid is not None:
            self.aid.month()
        if w.variant.get("no_fortify"):
            return
        for e, lord in self.lords():
            b = self.seat_of(lord)
            if b is None:
                continue
            if b["id"] in self.projects:
                self.build(e, lord, b)
            elif not b["fortified"] and w.u % 3 == 0 and self.raids_near(b["settlement"]) > 0:
                best, d = w.decide(lord, "seat_exposed", None, {}, cause=[f"fact:raids:{b['settlement']}:{w.u}"])
                if best and best["id"] == "fortify_seat":
                    rid = w.record("fortification_begun", f"{lord.name} sets men to work to fortify the hall", [d],
                                   actor=lord.id, building=b["id"])
                    self.projects[b["id"]] = {"manor": e.id, "lord": lord.id, "since": w.u, "record": rid,
                                              "labour": 0, "refused": 0, "fed_kg": 0.0}
                    b["state"] = "being fortified"
                    b["history"].append(rid)

    def build(self, e, lord, b):
        """One month's work: the lord demands days of work of up to `crew` tenants under the manor's labour right;
        each tenant decides; every day worked is fed from the lord's grain. Done when enough labour is in."""
        w = self.w
        pj = self.projects[b["id"]]
        if lord.id != pj["lord"]:
            pj["lord"] = lord.id                          # the work goes on under the heir, or stops with him
        right = next((r for r in e.rights if r.kind == "labour"), None)
        if right is None:
            return
        tenants = [w.persons[w.heads[hid]] for hid in sorted(w.heads) if w.heads[hid] in w.region.people
                   and hid != lord.household and w.kinds.get(hid) != "store"
                   and w.tenant_of(w.persons[w.heads[hid]]) == e.id and w.attr(w.persons[w.heads[hid]], "able")]
        for t in tenants[: self.cfg["crew"]]:
            o = w.issue(right, lord, t, "labour", self.cfg["days_per_order"], pj["record"])
            if o.status == "complied":
                pj["labour"] += 1
                src = max(w.controls(lord), key=lambda c: (w.available(c), c), default=lord.household)
                fed = w.move(src, t.household, self.cfg["food_per_order_kg"], o.record, "fed for work on the hall")
                pj["fed_kg"] = round(pj["fed_kg"] + fed, 1)
                w.record("works_on_hall", f"{t.name} works on {lord.name}'s hall", [o.record], actor=t.id, building=b["id"])
            else:
                pj["refused"] += 1
        if pj["labour"] >= self.cfg["labour_needed"]:
            rid = w.record("seat_fortified", f"{lord.name}'s hall is fortified: ditch, bank and palisade", [pj["record"]],
                           actor=lord.id, building=b["id"], labour=pj["labour"], refused=pj["refused"], fed_kg=pj["fed_kg"],
                           months=w.u - pj["since"])
            b["fortified"], b["state"] = True, "fortified"
            b["history"].append(rid)
            b["fortified_at"] = w.u
            self.stats["fortified"] += 1
            del self.projects[b["id"]]
            best, d = w.decide(lord, "seat_finished", None, {}, cause=[rid])
            b["shelters"] = e.id if best and best["id"] == "shelter_tenants" else None
            if b["shelters"]:
                w.record("hall_shelters", f"{lord.name} lets his tenants drive their beasts inside the palisade when "
                                          f"outlaws come", [d], actor=lord.id, building=b["id"], manor=e.id)

    def defenders(self, b: dict) -> list:
        """Who is in the hall to hold it: the able adults of its household and the lord's followers. A hall holds
        nothing by itself."""
        w = self.w
        hid = b["household"]
        if hid not in w.heads:
            return []
        lord = w.persons[w.heads[hid]]
        ps = [p for p in w.members(hid) if p.id in w.region.people and p.age(w.u) >= 16 and w.attr(p, "able")]
        ps += [f for f in w.followers(lord) if f.household != hid and w.place(f) == b["settlement"]]
        return ps

    def refuge(self, h, sid: str) -> dict | None:
        """The fortified hall that would take this household in: its own, or its lord's if he shelters tenants."""
        w = self.w
        bid = self.by_household.get(h.id)
        b = self.buildings.get(bid) if bid else None
        if b is not None and b["fortified"]:
            return b
        hd = w.persons.get(w.heads.get(h.id, ""))
        man = w.tenant_of(hd) if hd is not None else None
        return next((x for x in self.buildings.values() if x["fortified"] and x.get("shelters") == man and man
                     and x["settlement"] == sid), None)

    def seat_holds(self, h, sid: str, raid_record: str) -> bool:
        """A raid on a household a fortified hall takes in: the people in the hall may hold it."""
        w = self.w
        b = self.refuge(h, sid)
        if b is None:
            return False
        ds = self.defenders(b)
        power = self.cfg["wall_factor"] * sum(0.5 + p.skills["martial"] for p in ds)
        self.stats["raids_on_fortified_seat"] += 1
        if power > 0 and w.roll("seat_holds", sid, w.u) >= 1 / (1 + power):
            w.record("seat_held", f"the outlaws cannot take what {w.label_inv(h.id)} keeps inside the palisade: "
                                  f"{len(ds)} hold the hall", [raid_record],
                     building=b["id"], household=h.id, defenders=[p.id for p in ds])
            self.stats["seat_held"] += 1
            return True
        return False

    # ------------------------------------------------------------ dependants

    def depart(self, p, cause: str, why: str):
        """One person, not the household, leaves the hundred."""
        w = self.w
        r = w.record("left_alone", f"{p.name} leaves {w.label_inv(p.household)} and the hundred ({why})", [cause],
                     actor=p.id, household=p.household)
        w.release_offices(p, r)
        if w.security is not None:
            w.security.gone(p, r)
        w.eco.apply({"kind": "migrate", "person": p.id, "household": p.household})
        w.region.people.pop(p.id, None)
        p.away, p.away_since = "left", w.u
        w.stats["left_alone"] += 1

    # ------------------------------------------------------------ whereabouts

    def week(self, ctx):
        """Before anything else is known of the week: where the simulation has every represented person."""
        w = self.w
        self.week_no += 1
        k = self.week_no
        self.weeks.append((ctx["year"], ctx["week"], ctx["first"], ctx["last"]))
        for pid in sorted(w.region.people):
            place = w.region.people[pid]["location"]
            hist = self.seen.setdefault(pid, [])
            if not hist or hist[-1][1] != place:
                hist.append((k, place))
        for pid in self.seen:
            if pid not in w.region.people and pid not in self.gone:
                last = next((r["id"] for r in reversed(w.region.ledger) if r.get("actor") == pid
                             and r["kind"] in ("death", "left", "left_alone")), None)
                last = last or next((r["id"] for r in reversed(w.region.ledger) if r["kind"] == "left"
                                     and pid in r.get("people", [])), None)
                self.gone[pid] = (k, last)

    def whereabouts(self, pid: str, k: int) -> dict:
        """Where a person was in week `k`, and on what basis. Never a route, never a time within the week."""
        w = self.w
        y, wk, first, last = self.weeks[k]
        g = self.gone.get(pid)
        if g and k >= g[0]:
            return {"person": pid, "week": k, "place": None, "basis": "no longer represented", "record": g[1]}
        hist = self.seen.get(pid, [])
        place = next((pl for kk, pl in reversed(hist) if kk <= k), None)
        if place is None:
            return {"person": pid, "week": k, "place": None, "basis": "not yet represented"}
        evs = []
        for r in self._week_records(y, wk):
            if pid in (r.get("actor"), r.get("target")) or pid in r.get("people", []) or \
                    (r.get("household") and r.get("household") == w.persons[pid].household and r["kind"] in ("raid", "grain_raided", "livestock_stolen")):
                evs.append({"record": r["id"], "kind": r["kind"], "site": self.site(r, place)})
        return {"person": pid, "week": k, "year": y, "week_of_year": wk, "place": place,
                "basis": "residence recorded by the simulation", "activity": evs or "not simulated this week",
                "within_week": "position, route and hour not simulated"}

    def site(self, r: dict, home: str) -> str:
        w = self.w
        s = SITE.get(r["kind"])
        mk = w.pack["world"]["market"]["id"]
        if s == "route":
            return f"road:{r.get('route')}"
        if s == "court":
            return f"{mk} (court)"
        if r["kind"] == "decision" and r.get("action") in ("buy_grain", "sell_grain"):
            return f"{mk} (market)"
        if r["kind"] in ("grain_moved", "goods_moved") and "market" in r.get("text", ""):
            return f"{mk} (market)"
        return home

    def _week_records(self, y: int, wk: int) -> list:
        if not hasattr(self, "_by_week"):
            self._by_week = defaultdict(list)
            for r in self.w.region.ledger:
                self._by_week[(r.get("year"), r.get("week"))].append(r)
        return self._by_week.get((y, wk), [])

    def decision_coverage(self) -> dict:
        """Adult person-years with at least one decision of their own, heads and others (heads as at that year)."""
        w = self.w
        made = defaultdict(set)
        for r in w.region.ledger:
            if r["kind"] == "decision" and r.get("unit") is not None:
                made[r["unit"] // 12].add(r["actor"])
        out = defaultdict(lambda: [0, 0])
        for y in sorted(made):
            for k, (yy, wk, _, _) in enumerate(self.weeks):
                if yy - w.years[0] == y - w.years[0] and wk == 26:
                    break
            else:
                continue
            for pid, hist in self.seen.items():
                if not hist or hist[0][0] > k or (pid in self.gone and self.gone[pid][0] <= k):
                    continue
                p = w.persons[pid]
                if p.age(y * 12 + 6) < 16:
                    continue
                g = "head" if w.heads.get(p.household) == pid else "other adult"
                out[g][0] += 1
                out[g][1] += pid in made[y]
        return {g: {"adult_years": n, "with_a_decision": m, "share": round(m / n, 3) if n else None} for g, (n, m) in out.items()}

    def export(self) -> dict:
        """Plain data for a viewer: the weeks, every building with its provenance, coverage and the records that
        changed it, and every person's recorded residence (changes only) and when they stopped being represented.
        Activities per week come from `whereabouts(person, week)`, which reads the ledger."""
        w = self.w
        return {"weeks": [{"index": k, "year": y, "week": wk, "first_day": a, "last_day": b} for k, (y, wk, a, b) in enumerate(self.weeks)],
                "buildings": [dict(b) for b in sorted(self.buildings.values(), key=lambda b: b["id"])],
                "people": {pid: {"name": w.persons[pid].name, "household": w.persons[pid].household,
                                 "residence": [{"from_week": k, "place": pl} for k, pl in hist],
                                 "gone": {"week": self.gone[pid][0], "record": self.gone[pid][1]} if pid in self.gone else None}
                           for pid, hist in sorted(self.seen.items())},
                "coverage": {"residence": "recorded every week", "activity": "events in the realm's month-end week only",
                             "within_week": "not simulated: no positions, routes or hours",
                             "house": "exists from the founding; occupancy derived from its household",
                             "hall": "fortification fully causal (decision, labour, grain, record); shelter decided by the lord",
                             "market_place": "a site; no structure simulated", "watch": "an arrangement between people; no building"}}

    def report(self) -> dict:
        w = self.w
        bs = sorted(self.buildings.values(), key=lambda b: b["id"])
        return {"weeks": len(self.weeks), "people_tracked": len(self.seen), "gone": len(self.gone),
                "buildings": {k: sum(1 for b in bs if b["kind"] == k) for k in sorted({b["kind"] for b in bs})},
                "empty": sum(1 for b in bs if b["state"] == "empty"),
                "fortified": [{"building": b["id"], "settlement": b["settlement"], "at": b.get("fortified_at")}
                              for b in bs if b["fortified"]],
                "projects": {k: dict(v) for k, v in self.projects.items()}, "stats": dict(self.stats)}
