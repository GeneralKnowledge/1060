"""Simulation Core, first piece: succession, claims, war and territory.

When the rulership of a polity leaves the record (a reign is cut short, or a
recorded accession is released), this module takes the polity over. It decides
who claims the throne, who is chosen, who contests the choice by war, who
wins, who dies, and what territory changes hands. Every event it produces has
status `generated` and names its causes, so any outcome can be walked back to
the intervention that started it.

Rules, hand-set and not tuned against any recorded outcome:

- Claimants are living blood relatives of the last ruler (within six degrees),
  relatives by marriage, and anyone a pressure names as interested.
- Legitimacy falls with degree of kinship and is halved for children.
- The polity chooses by legitimacy and local power, with noise. A foreign
  ruler with no local power is at a disadvantage.
- A passed-over claimant who rules elsewhere and has enough interest invades.
- Armies come from people (version 1). The defender raises a levy from its
  estimated population, scaled by how many magnates turn out for this ruler
  (local power, legitimacy, years on the throne) and reduced for a large realm
  that cannot concentrate. The attacker raises an expedition from its own
  population, scaled by its interest and reduced by distance. The larger army
  usually wins (square law). Losses carry into the next battle that year.
- A defeated defender is killed, deposed, or buys peace with land. A defeated
  attacker is killed or withdraws under a truce.
- A ruler who was not killed dies in the year the record gives. A recorded
  death whose cause no longer happens is replaced by an ordinary lifespan.
- A recorded birth after the timelines diverge is kept only while both parents
  are alive in this timeline.

- With `strength = "units"` (version 2) the two armies are split into unit
  types and fight in rounds on ground the defender picks (`military.py`).

Population figures are estimates with their source and assumptions in
`data/population_estimates.json`. Wealth, ships and allies are not modelled.
`strength = "population"` is version 1; `strength = "area"` is version 0.

Deterministic for a given seed.
"""

from __future__ import annotations

import json
import math
import os
import random

from . import campaign, military, recruitment

PARAMS = {"w_legitimacy": 0.5, "w_power": 0.5, "noise": 0.1, "foreign": 0.5, "male_only": True,
          "press_interest": 0.5, "press_legitimacy": 0.5, "expedition": 0.6, "tired": 0.75,
          "battle_noise": 0.35, "defender_dies": 0.6, "attacker_dies": 0.5,
          "raid_chance": 0.2, "raid_km": 350, "minor_age": 15,
          # version 1: strength from people, not area
          "strength": "population", "levy_rate": 0.006, "expedition_rate": 0.015, "march_km": 250,
          "reach_km": 2000, "home_advantage": 1.15, "winner_loss": 0.2, "loser_loss": 0.5,
          "partition": 0.5, "truce_years": 10,
          # plausibility of people whose dates are missing or only known to the century
          "max_lifespan": 80, "max_claim_age": 70, "parent_age": 20,
          # a claim that runs through a mother or daughter counts for less (a period rule, not a law of nature)
          "through_women": 0.5,
          # version 2 ("units"): the same mobilisation, then a battle fought in rounds (military.py)
          "pack": "nw_europe_1000_1100",
          # version 2, stage 3: "settlements" raises armies from settlement rows and the pack's institutions;
          # "shares" splits a population levy by the pack's fixed culture proportions (the earlier way)
          "recruit": "settlements", "local_km": 60,
          "levy_gathers": "march", "calendar": True}       # "march": districts the host passes on its way join; "fight": only those by the battle
MODEL = {"area": "succession-v0", "population": "succession-v1", "units": "succession-v2"}
KIN = {1: 1.0, 2: 0.7, 3: 0.5, 4: 0.35, 5: 0.25, 6: 0.15}


def km_to_march(p, a, b) -> float:
    """Kilometres from point p to the straight march from a to b (lon, lat)."""
    k = 111.2 * math.cos(math.radians(p[1]))
    px, py = (p[0] - a[0]) * k, (p[1] - a[1]) * 111.2
    bx, by = (b[0] - a[0]) * k, (b[1] - a[1]) * 111.2
    t = max(0.0, min(1.0, (px * bx + py * by) / (bx * bx + by * by))) if (bx or by) else 0.0
    return math.hypot(px - t * bx, py - t * by)


def military_km(a, b) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


class Succession:
    def __init__(self, people: dict, pressures: list, scope, seed: int = 0, params: dict | None = None,
                 commanders: dict | None = None, travel=None, geography=None, settlements=None):
        self.people, self.pressures, self.scope, self.seed = people, pressures, set(scope), seed
        self.p = {**PARAMS, **(params or {})}
        self.commanders = commanders or {}
        self.year = None
        self.settlements = settlements          # anything with settlements_in(polity, year); None = stand-in rows
        self.musters: list[dict] = []
        self.geography = geography              # geography.Geography, or None = the pack's regional weights
        self.travel = travel                    # travel.Travel with a transport graph, or None = straight line
        self.pack = military.load_pack(self.p["pack"]) if self.p["strength"] == "units" else None
        self.battles: list[dict] = []
        self.free: dict[str, str] = {}          # polity -> id of what took it off the record
        self.pending: dict[str, str] = {}       # polity -> cause of the current vacancy
        self.king: dict[str, str] = {}          # polity -> ruler installed by the simulation
        self.last: dict[str, str] = {}          # polity -> most recent ruler of any kind
        self.died: dict[str, int] = {}          # person -> year they died in this timeline
        self.area_changed: dict[str, str] = {}
        self.vacant_years: dict[str, int] = {}
        self.problems: list[str] = []
        self.diverged: int | None = None
        self.truce: dict[tuple, int] = {}
        self.armies: list[dict] = []
        with open(os.path.join(os.path.dirname(__file__), "data", "population_estimates.json")) as f:
            self.pop = json.load(f)
        self.undone: dict[str, int] = {}        # person whose recorded death no longer happens -> new death year
        self.seat_event: dict[str, str] = {}
        self._anc: dict[str, dict] = {}
        self._born: dict[str, int | None] = {}
        self._n = 0

    # -- wiring (called by engine.run) --------------------------------------
    def attach(self, res, world, end_reigns):
        self.res, self.world, self._end_reigns = res, world, end_reigns

    def vacancy(self, pid, cause, year):
        if pid in self.scope:
            self.free.setdefault(pid, cause)
            self.pending[pid] = cause
            self.diverged = self.diverged or year

    def released(self, a, year):
        if a.kind == "death" and a.subject in self.people:
            # The recorded death had a cause that no longer happens. Give the
            # person an ordinary lifespan instead of the recorded date.
            b = self.people[a.subject].get("birth") or year - 40
            self.undone[a.subject] = max(b + self._rng(0, a.subject).randint(50, 72), year + self._rng(1, a.subject).randint(1, 10))
            self.diverged = self.diverged or year
        if a.kind == "reign_start" and a.subject in self.scope and a.subject not in self.free:
            self.free[a.subject] = a.id
            self.pending[a.subject] = a.id
            self.diverged = self.diverged or year

    def supersedes(self, a):
        if a.kind == "reign_start" and a.subject in self.free:
            return self.free[a.subject]
        if a.kind == "border" and a.subject in self.area_changed:
            return self.area_changed[a.subject]
        return None

    # -- helpers ------------------------------------------------------------
    def _rng(self, year, key):
        return random.Random(f"{self.seed}:{year}:{key}")

    def _emit(self, year, kind, subject, text, cause, entities, changes=(), weakened_by=()):
        self._n += 1
        eid = f"gen:{self._n}:{kind}:{subject}:{year}"
        cause = [c for c in cause if c]
        if not cause:
            self.problems.append(f"{eid} has no cause")
        self.res.causes[eid] = cause[0] if cause else ""
        self.res.chronicle.append({
            "id": eid, "year": year, "kind": kind, "subject": subject, "text": text, "status": "generated",
            "cause": cause, "weakened_by": list(weakened_by), "entities": sorted(entities),
            "changes": list(changes), "tier": "generated",
            "evidence": {"status": "generated", "derived_from": {"model": MODEL[self.p["strength"]], "seed": self.seed}}})
        return eid

    def name(self, q):
        return self.people.get(q, {}).get("name", q)

    def ancestors(self, q, depth=4):
        """{ancestor: (generations up, whether the line up to them passes through a mother)}."""
        if q not in self._anc:
            out, frontier = {q: (0, False)}, [q]
            for d in range(1, depth + 1):
                nxt = []
                for x in frontier:
                    person = self.people.get(x, {})
                    for par, female in ((person.get("father"), False), (person.get("mother"), True)):
                        if par and par not in out:
                            out[par] = (d, out[x][1] or female)
                            nxt.append(par)
                frontier = nxt
            self._anc[q] = out
        return self._anc[q]

    def kinship(self, a, b):
        """(degrees apart, whether the link runs through a woman), or (None, False)."""
        aa, bb = self.ancestors(a), self.ancestors(b)
        common = [(aa[x][0] + bb[x][0], aa[x][1] or bb[x][1]) for x in aa if x in bb]
        return min(common) if common else (None, False)

    def degree(self, a, b):
        return self.kinship(a, b)[0]

    def legitimacy(self, prev, q):
        if not prev or prev == q:
            return 0.0
        d, through_women = self.kinship(prev, q)
        leg = KIN.get(d, 0.0) if d else 0.0
        if leg and through_women:
            leg *= self.p["through_women"]
        if not leg:
            spouses = set(self.people.get(prev, {}).get("spouses", [])) | set(self.people.get(q, {}).get("spouses", []))
            if any(self.degree(s, q) in (1, 2) or self.degree(s, prev) in (1, 2) for s in spouses if s not in (prev, q)):
                leg = 0.15
        return leg

    def birth_year(self, q, _depth=0):
        """Recorded birth year, or the earliest plausible one worked out from a
        parent's (inferred, never shown as a fact), or None."""
        p = self.people.get(q, {})
        if p.get("birth") is not None:
            return p["birth"]
        if q not in self._born:
            est = None
            if _depth < 6:
                ups = [self.birth_year(par, _depth + 1) for par in (p.get("father"), p.get("mother")) if par]
                ups = [u for u in ups if u is not None]
                if ups:
                    est = max(ups) + self.p["parent_age"]
            self._born[q] = est
        return self._born[q]

    def death_year(self, q):
        if q in self.died:
            return self.died[q]
        if q in self.undone:
            return self.undone[q]
        p = self.people.get(q, {})
        b = self.birth_year(q)
        if p.get("death"):
            # a recorded span longer than a human life means the dates are only known to the century
            return min(p["death"], b + self.p["max_lifespan"]) if b is not None else p["death"]
        return b + 60 if b is not None else None

    def exists(self, q, year):
        p = self.people.get(q)
        if not p or q in self.res.dead or q in self.died:
            return False
        dy = self.death_year(q)
        if dy is None or dy <= year:
            return False
        b = self.birth_year(q)
        if b is None:
            return dy - year < 50               # no birth date at all: assume an adult life of normal length
        if b > year:
            return False
        if p.get("birth") is None and dy - year >= 50 + self.p["parent_age"]:
            return False                        # birth only inferred from a parent: do not stretch the life
        if self.diverged and b > self.diverged:
            for par in (p.get("father"), p.get("mother")):
                if par and self.died.get(par, 9999) < b:
                    return False                # a parent died early in this timeline
        return True

    def pressure(self, kind, q, pid, year):
        best = None
        for pr in self.pressures:
            if pr["kind"] == kind and pr["person"] == q and pr["polity"] == pid and pr["from"] <= year <= pr["to"]:
                if best is None or pr["strength"] > best["strength"]:
                    best = pr
        return best

    def base_of(self, q, pid, year):
        """Another polity this person rules, if any."""
        for other, reigns in self.res.rulers.items():
            if other != pid and other in self.res.alive and any(f":reign:{q}:" in rid for rid in reigns):
                return other
        pr = self.pressure("claim_interest", q, pid, year)
        if pr and pr.get("base") in self.res.alive and pr["base"] != pid:
            return pr["base"]
        return None

    def _kill(self, q, year, text, cause, entities):
        eid = self._emit(year, "death", q, text, cause, entities)
        self.res.dead[q] = eid
        self.died[q] = year
        for pid in [p for p, k in self.king.items() if k == q]:
            self._unseat(pid, q)
            self.pending[pid] = eid
        self._end_reigns(q, year, eid)
        return eid

    def _unseat(self, pid, q):
        self.king.pop(pid, None)
        for rid in [r for r in self.res.rulers.get(pid, {}) if f":reign:{q}:" in r]:
            del self.res.rulers[pid][rid]

    def _seat(self, pid, q, year, cause, how):
        pname = self.world["polities"][pid]["name"]
        eid = self._emit(year, "reign_start", f"{pid}:reign:{q}:{year}", f"{self.name(q)} {how} {pname}.",
                         cause, [pid], changes=[{"entity": pid, "field": "ruler", "to": q}])
        self.res.rulers.setdefault(pid, {})[f"{pid}:reign:{q}:{year}:gen"] = self.name(q)
        self.king[pid] = q
        self.last[pid] = q
        self.seat_event[pid] = eid
        return eid

    # -- yearly step ----------------------------------------------------------
    def step(self, year):
        self.year = year
        res = self.res
        for q in res.dead:
            self.died.setdefault(q, year)
        for pid in sorted(self.scope):
            if pid not in res.alive:
                self.king.pop(pid, None)
                continue
            for rid in res.rulers.get(pid, {}):
                self.last[pid] = rid.split(":reign:")[1].split(":")[0]
            for q in [r.split(":reign:")[1].split(":")[0] for r in res.rulers.get(pid, {}) if not r.endswith(":gen")]:
                if q in self.undone and self.undone[q] <= year and q not in res.dead:
                    self._kill(q, year, f"{self.name(q)} dies (an ordinary lifespan; the recorded death no longer happens).",
                               [res.released.get(f"death:{q}", ("", ""))[1]], [pid])
            if pid not in self.free:
                continue
            k = self.king.get(pid)
            if k and k not in res.dead and (self.death_year(k) or 9999) <= year:
                note = "an ordinary lifespan; the recorded death no longer happens" if k in self.undone else "date kept from the record"
                self._kill(k, year, f"{self.name(k)} dies ({note}).", [self.seat_event.get(pid), self.free[pid]], [pid])
            elif k and k in res.dead:
                self._unseat(pid, k)
                self.pending[pid] = res.dead[k]
            if not res.rulers.get(pid):
                self.succession(pid, year)
            if not res.rulers.get(pid):
                self.vacant_years[pid] = self.vacant_years.get(pid, 0) + 1
            for q in [self.king.get(pid)]:
                if q and (q in res.dead or not self.people.get(q, {"x": 1})):
                    self.problems.append(f"{year}: {pid} ruled by a dead person {q}")
            if res.alive[pid] <= 0:
                self.problems.append(f"{year}: {pid} has no territory")

    def succession(self, pid, year):
        res, P = self.res, self.p
        rng = self._rng(year, pid)
        cause = self.pending.get(pid) or self.free[pid]
        prev = self.last.get(pid)
        pname = self.world["polities"][pid]["name"]
        cands = {}
        for q, person in sorted(self.people.items()):
            if q == prev or not self.exists(q, year):
                continue
            if P["male_only"] and person.get("sex") == "f":
                continue
            leg = self.legitimacy(prev, q)
            interest = self.pressure("claim_interest", q, pid, year)
            local = self.pressure("local_power", q, pid, year)
            if leg >= 0.35 or interest or local:
                age = year - self.birth_year(q) if self.birth_year(q) is not None else 30
                if age > P["max_claim_age"]:
                    continue
                cands[q] = {"leg": leg * (0.5 if age < P["minor_age"] else 1.0),
                            "interest": interest["strength"] if interest else 0.0,
                            "local": local["strength"] if local else 0.0, "base": self.base_of(q, pid, year)}
        if not cands:
            q = f"gen:person:{pid}:{year}"
            self.people[q] = {"name": f"an unrecorded magnate of {pname}", "birth": year - 35, "death": year + 15,
                              "sex": "m", "father": None, "mother": None, "spouses": [], "generated": True}
            self._seat(pid, q, year, [cause], "is raised to rule")
            return
        for q, c in cands.items():
            score = P["w_legitimacy"] * c["leg"] + P["w_power"] * c["local"]
            if c["base"] and not c["local"]:
                score *= P["foreign"]
            c["score"] = score + rng.gauss(0, P["noise"])
        order = sorted(cands, key=lambda q: -cands[q]["score"])
        chosen = order[0]
        claims = {}
        pressing = [q for q in order if cands[q]["base"] and q != chosen and
                    (cands[q]["interest"] >= P["press_interest"] or cands[q]["leg"] >= P["press_legitimacy"])]
        for q in order[:3] + [q for q in pressing if q not in order[:3]]:
            c = cands[q]
            why = []
            if c["leg"]:
                d = self.degree(prev, q)
                why.append(f"kin of {self.name(prev)} at {d} degrees" if d else "kin by marriage")
            if c["local"]:
                why.append("the strongest magnate" if c["local"] >= 0.8 else "a powerful magnate")
            if c["interest"]:
                why.append("a standing claim")
            claims[q] = self._emit(year, "claim", q, f"{self.name(q)} claims {pname} ({', '.join(why)}).",
                                   [cause], [pid] + ([c["base"]] if c["base"] else []))
        acc = self._seat(pid, chosen, year, [claims[chosen], cause], "is chosen to rule")
        rivals = [q for q in pressing if self.truce.get((q, pid), 0) <= year]
        rng.shuffle(rivals)
        # one calendar for the year: each invader's day of setting out, and the invasions in the order they land
        days, host_since, host_free = {}, None, None
        if P["strength"] == "units" and self.travel and self.pack["rules"].get("campaign") and P["calendar"]:
            lands = {}
            for q in rivals:
                days[q] = campaign.set_out(self.pack["rules"], rng)
                j = self.travel.invasion(cands[q]["base"], pid, year=year, month=campaign.month_of(days[q])) if cands[q]["base"] in res.alive else None
                lands[q] = days[q] + ((j or {}).get("days") or 0)
            rivals.sort(key=lambda q: lands[q])
        fought, last_war = 0, None
        worn = 1.0                       # what earlier battles this year have left of the defending host's condition
        host_at = None                   # where the defending host stands after its last battle this year
        home = None                      # the defending army, reduced by each battle this year
        for q in rivals:
            if q in res.dead or self.king.get(pid) == q:
                continue
            c, base, holder = cands[q], cands[q]["base"], self.king[pid]
            if base not in res.alive:
                continue
            bname = self.world["polities"][base]["name"]
            war = self._emit(year, "war_start", f"war:{base}:{pid}:{year}", f"{bname} under {self.name(q)} invades {pname}.",
                             [claims[q], acc], [pid, base])
            hold = cands.get(holder, {"local": 0.3, "leg": 0.2})
            if P["strength"] == "area":             # version 0, kept for comparison
                s_a = math.sqrt(res.alive[base]) * P["expedition"] * (0.5 + 0.5 * max(c["interest"], c["leg"])) \
                    * rng.lognormvariate(0, P["battle_noise"])
                s_d = math.sqrt(res.alive[pid]) * (0.5 + 0.5 * hold["local"]) * P["tired"] ** fought \
                    * rng.lognormvariate(0, P["battle_noise"])
                wins, detail = s_a > s_d, {"attacker_strength": round(s_a, 1), "defender_strength": round(s_d, 1)}
            elif P["strength"] == "population":     # version 1: one roll on the two totals
                if home is None or self.king[pid] != home[0]:
                    home = [holder, self.home_army(pid, year, hold, rng)]
                s_a = self.expedition(base, pid, q, year, c, rng)
                s_d = home[1] * P["home_advantage"]
                wins = rng.random() < s_a ** 2 / (s_a ** 2 + s_d ** 2)
                detail = {"attacker_men": round(s_a), "defender_men": round(home[1]),
                          "defender_already_fought": fought}
                self.armies.append({"year": year, "attacker": q, "defender": holder, **detail})
                home[1] *= (1 - P["winner_loss"]) if not wins else (1 - P["loser_loss"])
            else:                                   # version 2: unit types, rounds, terrain, commanders
                rules = self.pack["rules"]
                # the calendar: when the invader sets out, how long news, gathering and the march take
                cal = None
                if q in days:
                    if home is None or self.king[pid] != home[0]:          # a new host, not yet gathered
                        host_since, host_free, host_at = None, None, None
                    cal = campaign.plan(rules, self.travel, base, pid, year, campaign.month_of(days[q]), host_at or pid,
                                        self.commander(holder)["boldness"], days[q], host_since, host_free)
                    if cal:
                        host_since, host_free = cal["host_since_day"], cal["battle_day"]
                place, point = self.meeting_place(base, pid, cal["set_out_month"] if cal else None)
                if home is None or self.king[pid] != home[0]:
                    home, worn = [holder, self.raise_home(pid, year, holder, hold, rng, point, cal)], 1.0
                host_at = point
                home[1].supply = worn * (cal["defender_supply"] if cal else 1.0)     # the defender eats too while he gathers and marches
                if cal:
                    supply = cal["attacker_supply"]
                else:
                    km = self.distance(base, pid)
                    supply = max(rules["supply_floor"], 1 - rules["supply_loss"] * km / rules["supply_km"])
                att = self.raise_expedition(base, pid, q, year, c, rng, supply, cal)
                if cal:
                    self.forage(att, cal, pid, year, point, war)
                gone = {}
                if cal:                                 # men whose term is over have drifted home before the fight
                    gone = {"attacker": recruitment.go_home(self.pack, att, cal["attacker_days_in_field"]),
                            "defender": recruitment.go_home(self.pack, home[1], cal["defender_days_in_field"])}
                terrain, ground = self.battle_ground(place, pid, home[1], att, rng)
                before = {"attacker": dict(att.units), "defender": dict(home[1].units)}
                result = military.fight(self.pack, att, home[1], terrain, rng)
                wins = {"attacker": True, "defender": False, None: None}[result["winner"]]
                raised, groups = {}, {}
                for side, army in (("attacker", att), ("defender", home[1])):
                    m = getattr(army, "muster", None)
                    if m:
                        groups[side] = recruitment.cohorts(m, pid if side == "defender" else base, year,
                                                          (cal or {}).get("battle_month" if side == "defender" else "set_out_month"))
                        raised[side] = {"basis": "settlements", "culture": m["culture"], "cohorts": groups[side], "stand_in": m["stand_in"], "settlements": m["rows"],
                                        "units": {u: round(n) for u, n in before[side].items()},
                                        "by_levy": {k: round(v) for k, v in m["by_levy"].items()},
                                        "too_poor_to_arm": round(m["too_poor_to_arm"]),
                                        **({"gone_home": {k: round(v) for k, v in gone[side].items()}} if gone.get(side) else {}),
                                        "losses_by_settlement": recruitment.losses_by_settlement(m, before[side], army.units)}
                        m["contingents"] = [{**x, "men": x["men"] * (army.units.get(x["unit"], 0) / before[side][x["unit"]]
                                                                     if before[side].get(x["unit"]) else 0)} for x in m["contingents"]]
                    else:
                        raised[side] = {"basis": "population_shares", "units": {u: round(n) for u, n in before[side].items()}}
                detail = {"attacker_men": result["start"]["attacker"], "defender_men": result["start"]["defender"],
                          "defender_already_fought": fought, "ground": ground, "raised": raised, "battle": result,
                          **({"calendar": cal} if cal else {}),
                          "commanders": {"attacker": att.commander, "defender": home[1].commander}}
                self.armies.append({"year": year, "attacker": q, "defender": holder, **{k: detail[k] for k in
                                    ("attacker_men", "defender_men", "defender_already_fought")}})
                self.battles.append({"year": year, "attacker": q, "defender": holder, "fought_before": fought,
                                     "ground": ground, "raised": raised, "calendar": cal, **result})
                worn *= rules["fatigue_per_battle"]
                home[1].supply = worn
                text = military.describe(self.pack, result, self.name(q), self.name(holder))
                if ground.get("described"):
                    text = text[:-1] + f" ({ground['described']})."
                battle = self._emit(year, "battle", f"war:{base}:{pid}:{year}", text, [war], [pid, base],
                                    weakened_by=[last_war] if last_war else [], changes=[detail])
                for side, army in (("attacker", att), ("defender", home[1])):       # per-cohort outcomes, keyed to this battle
                    if side in groups:
                        raised[side]["outcomes"] = recruitment.outcomes(self.pack, groups[side], before[side], army.units,
                                                                        result, side, battle, ground)
                        # the dead do not come home: tell the settlement layer, if it keeps people
                        if hasattr(self.settlements, "apply"):
                            dead: dict[str, float] = {}
                            by_id = {g["id"]: g for g in groups[side]}
                            for o in raised[side]["outcomes"]:
                                g = by_id[o["cohort"]]
                                if not g["stand_in"]:
                                    dead[g["settlement"]] = dead.get(g["settlement"], 0.0) + o["killed"]
                            raised[side]["written_back"] = [
                                {"settlement": sid, "men": round(n), "cause": battle,
                                 "result": self.settlements.apply({"kind": "levy_losses", "settlement": sid, "men": round(n), "cause": battle})}
                                for sid, n in sorted(dead.items()) if round(n) >= 1]
                fought, last_war = fought + 1, war
                if wins is None:
                    self._emit(year, "peace", f"war:{base}:{pid}:{year}",
                               f"Peace: after an indecisive battle {self.name(q)} withdraws and drops the claim for {P['truce_years']} years.",
                               [battle], [pid, base])
                    self.truce[(q, pid)] = year + P["truce_years"]
                    continue
                dies = military.commander_dies(self.pack, result, "defender" if wins else "attacker",
                                               (home[1] if wins else att).commander, rng)
                self.settle(pid, base, q, holder, year, wins, dies, battle, claims, rng)
                continue
            battle = self._emit(year, "battle", f"war:{base}:{pid}:{year}",
                                f"{self.name(q) if wins else self.name(holder)} wins the deciding battle.",
                                [war], [pid, base], weakened_by=[last_war] if last_war else [], changes=[detail])
            fought, last_war = fought + 1, war
            if wins:
                dies = rng.random() < P["defender_dies"]
            else:
                dies = rng.random() < P["attacker_dies"]
            self.settle(pid, base, q, holder, year, wins, dies, battle, claims, rng)
        if fought:
            self.raids(pid, year, last_war, rng)

    def settle(self, pid, base, q, holder, year, wins, dies, battle, claims, rng):
        """What a decided battle leads to: a death, a deposition, land for peace, or a truce."""
        res, P = self.res, self.p
        pname, bname = self.world["polities"][pid]["name"], self.world["polities"][base]["name"]
        if wins:
            if dies:
                self._kill(holder, year, f"{self.name(holder)} is killed in the battle.", [battle], [pid])
            elif P["strength"] != "area" and rng.random() < P["partition"]:
                # the defender survives and buys peace with land
                share = rng.uniform(0.25, 0.5)
                taken = round(res.alive[pid] * share)
                peace = self._emit(year, "peace", f"war:{base}:{pid}:{year}",
                                   f"Peace: {self.name(holder)} keeps the throne and cedes {taken:,} km2 of {pname} to {bname}.",
                                   [battle], [pid, base],
                                   changes=[{"entity": pid, "field": "area", "from": res.alive[pid], "to": res.alive[pid] - taken},
                                            {"entity": base, "field": "area", "from": res.alive[base], "to": res.alive[base] + taken}])
                res.alive[pid] -= taken
                res.alive[base] += taken
                self.area_changed.setdefault(pid, peace)
                self.area_changed.setdefault(base, peace)
                self.truce[(q, pid)] = year + P["truce_years"]
                return
            else:
                self._unseat(pid, holder)
                self._emit(year, "reign_end", f"{pid}:reign:{holder}:{year}", f"{self.name(holder)} is deposed.",
                           [battle], [pid])
            acc = self._seat(pid, q, year, [battle, claims[q]], "takes by conquest")
            self._emit(year, "relation_start", f"rel:personal_union:{base}+{pid}:{year}",
                       f"{bname} and {pname} share a ruler.", [acc], [pid, base])
        elif dies:
            self._kill(q, year, f"{self.name(q)} is killed in the battle.", [battle], [pid, base])
        elif P["strength"] != "area":
            self._emit(year, "peace", f"war:{base}:{pid}:{year}",
                       f"Peace: {self.name(q)} withdraws and drops the claim for {P['truce_years']} years.",
                       [battle], [pid, base])
            self.truce[(q, pid)] = year + P["truce_years"]

    def meeting_place(self, base, pid, month=None):
        """Where the attacker arrives: (described place or None, point or None).
        Known only with a route graph: its landing, or the realm's seat."""
        if not self.travel:
            return None, None
        j = self.travel.invasion(base, pid, year=self.year, month=month)
        node = (j or {}).get("landing") or (j or {}).get("to")
        point = self.travel.point(node) if node is not None else None
        return (self.geography.near(point) if self.geography else None), point

    def battle_ground(self, place, pid, defender, attacker, rng):
        """What the ground is. Where the meeting place is described, the
        defender picks among the kinds of ground that exist there. Otherwise
        the pack's regional weights are used and the record says so."""
        if place:
            terrain, site = military.choose_site(self.pack, self.geography.sites(place), defender, attacker, rng)
            return terrain, {"basis": "geography", **{k: site[k] for k in ("place", "biome", "relief", "cover", "wet", "water")},
                             "described": self.geography.describe(site), "evidence": self.geography.evidence(place)}
        return military.choose_terrain(self.pack, pid, defender, attacker, rng), {"basis": "regional_weights"}

    # -- armies from settlements (stage 3) ------------------------------------------
    def rows(self, pid, year):
        """Settlement rows for a realm: recorded ones if a settlement layer has
        any, otherwise one stand-in row built from the population estimate."""
        if self.settlements is not None:
            rows = self.settlements.settlements_in(pid, year)
            if rows:
                out = []
                for r in rows:                      # place each settlement, by its own position or its route node's
                    if r.get("lon") is None and r.get("node") and self.travel:
                        pt = self.travel.point(r["node"])
                        r = {**r, "lon": pt[0], "lat": pt[1]} if pt else r
                    out.append(r)
                # records that cover less than half the realm's estimated people are topped up, and the top-up is labelled
                people, _ = self.population(pid, year)
                size = self.pack["rules"]["recruitment"]["household_size"]
                known = sum(r.get("people") or (r.get("households") or 0) * size for r in out)
                if known < 0.5 * people:
                    out += [{**r, "id": f"standin:{pid}:remainder", "name": f"the rest of {pid} (no settlement records)"}
                            for r in recruitment.stand_in(self.pack, pid, people - known)]
                return out
        people, status = self.population(pid, year)
        return recruitment.stand_in(self.pack, pid, people)

    def _host(self, label, culture, rows, service, factors, commander, supply=1.0):
        """Muster each levy at its own turnout: `factors(levy, row)` gives the share that comes."""
        whole = recruitment.muster(self.pack, culture, rows, service)
        levies = {l["name"]: l for l in recruitment.institution(self.pack, culture)["levies"]}
        by_row = {r["id"]: r for r in rows}
        units, contingents, by_levy = {}, [], {}
        for c in whole["contingents"]:
            n = c["men"] * factors(levies[c["levy"]], by_row[c["settlement"]])
            if n <= 0:
                continue
            units[c["unit"]] = units.get(c["unit"], 0.0) + n
            by_levy[c["levy"]] = by_levy.get(c["levy"], 0.0) + n
            contingents.append({**c, "men": n})
        army = military.Army(label, units, commander, supply)
        army.muster = {**whole, "units": dict(units), "contingents": contingents, "men": sum(units.values()), "by_levy": by_levy}
        self.musters.append({"label": label, "service": service, "men": army.men, "units": dict(units), "by_levy": by_levy,
                             "stand_in": whole["stand_in"], "potential": whole["men"]})
        return army

    def raise_home(self, pid, year, holder, standing, rng, point=None, cal=None):
        P = self.p
        culture = military.culture_of(self.pack, pid)
        if P["recruit"] != "settlements":
            return military.raise_army(self.pack, self.name(holder), self.home_army(pid, year, standing, rng), culture, self.commander(holder))
        turnout, readiness = self.home_turnout(pid, year, standing, rng)
        radius = math.sqrt(self.res.alive[pid] / math.pi)
        # the host gathers at the realm's seat and marches to the fighting; a local levy joins if the march passes its district
        seat = self.travel.point(pid) if (self.travel and point is not None and P["levy_gathers"] == "march") else None
        start = seat or point
        march = military_km(start, point) if point is not None else 0.0
        reach = cal["levy_reach_km"] if cal else P["local_km"]     # with a calendar, how far a summons and the walk in get in the days spent gathering
        rules, month = self.pack["rules"], (cal or {}).get("battle_month")

        def season(levy):
            return campaign.field_share(rules, levy, month)

        def factors(levy, row):
            if "expedition" in levy["service"]:
                if cal is None:                           # no calendar: owed service is the realm's, as far as it can concentrate
                    return turnout * readiness
                if levy.get("kept"):                      # kept men are with their lord and march the day he does
                    return turnout
                # owed service has to be summoned and walk in like any other: a commander who marches at once leaves the far shires behind
            # a local levy likewise: only the settlements the summons reaches in time, along the march
            if row.get("stand_in") or point is None or row.get("lon") is None:
                return turnout * season(levy) * min(1.0, (math.pi * reach ** 2 + 2 * reach * march) / max(math.pi * radius ** 2, 1e-9))
            return turnout * season(levy) if km_to_march((row["lon"], row["lat"]), start, point) <= reach else 0.0
        return self._host(self.name(holder), culture, self.rows(pid, year), "defence", factors, self.commander(holder))

    def raise_expedition(self, base, pid, q, year, claim, rng, supply, cal=None):
        P = self.p
        culture = military.culture_of(self.pack, base)
        if P["recruit"] != "settlements":
            return military.raise_army(self.pack, self.name(q), self.expedition(base, pid, q, year, claim, rng), culture, self.commander(q), supply)
        share = self.expedition_turnout(base, pid, q, year, claim, rng)
        rules, month = self.pack["rules"], (cal or {}).get("set_out_month")
        return self._host(self.name(q), culture, self.rows(base, year), "expedition",
                          lambda levy, row: share * campaign.field_share(rules, levy, month), self.commander(q), supply)

    def forage(self, att, cal, pid, year, point, cause):
        """An invader out longer than his food lasts lives off the country round
        his landing. Where the settlement layer keeps stores, he takes them
        from the named places within reach, and what they do not hold he goes
        without: his supply is worked out again from what was really found.
        Without such a layer the pack's monthly share stands."""
        C = self.pack["rules"]["campaign"]
        if not cal["days_short"] or point is None or not hasattr(self.settlements, "apply"):
            return
        near = [r for r in self.rows(pid, year) if not r.get("stand_in") and r.get("lon") is not None
                and military_km(point, (r["lon"], r["lat"])) <= C["forage_km"]]
        if not near:
            return
        asked = att.men * C["ration_kg"] * cal["days_short"]
        held = {r["id"]: max(0.0, (r.get("store_kg") or 0) + (r.get("lord_store_kg") or 0)) for r in near}
        total, taken = sum(held.values()), {}
        for sid in sorted(held):                    # each place is asked in proportion to what it holds
            want = asked * held[sid] / total if total else 0.0
            if want >= 1:
                got = self.settlements.apply({"kind": "forage", "settlement": sid, "kg": want, "cause": cause}) or {}
                taken[sid] = got.get("taken_kg", (got.get("effect") or {}).get("taken_kg", 0.0))
        found = min(1.0, sum(taken.values()) / asked) if asked else 0.0
        rules = self.pack["rules"]
        supply = max(rules["supply_floor"], 1 - C["supply_loss_per_day"] * cal["days_short"] * (1 - found))
        cal.update({"foraged": {"asked_kg": round(asked), "taken_kg": round(sum(taken.values())), "found": round(found, 3),
                                "from": {k: round(v) for k, v in taken.items() if v >= 1}},
                    "attacker_supply": round(supply, 3)})
        att.supply = supply

    def commander(self, q):
        prof = self.commanders.get(q)
        return {k: prof[k] for k in ("skill", "boldness", "status")} if prof else military.default_commander(q)

    def distance(self, a, b):
        """Kilometres an army covers from polity a to polity b: by route when a
        transport graph was supplied, otherwise in a straight line."""
        if self.travel:
            j = self.travel.invasion(a, b, year=self.year)
            if j and j["km"] is not None:
                return j["km"]
        a, b = self.world["polities"][a].get("centroid"), self.world["polities"][b].get("centroid")
        return 111 * math.hypot((a[0] - b[0]) * math.cos(math.radians(b[1])), a[1] - b[1]) if a and b else 500

    # -- mobilisation ---------------------------------------------------------
    def population(self, pid, year):
        """(people, evidence status). An estimate, never a recorded fact."""
        table = self.pop["polities"]
        row = table.get(pid)
        if row and "same_as" in row:
            row = table[row["same_as"]]
        if not row:
            return self.res.alive.get(pid, 0) * self.pop["fallback"]["density_per_km2"], "generated"
        a, b = row["1000"], row["1100"]
        t = min(max((year - 1000) / 100, 0), 1)
        return a + (b - a) * t, row["status"]

    def participation(self, support, rng):
        """Share of the realm's magnates who turn out, from the ruler's standing."""
        return min(1.0, max(0.2, 0.35 + 0.65 * support + rng.gauss(0, 0.08)))

    def tenure(self, pid, q, year):
        since = [int(r.split(":")[3]) for r in self.res.rulers.get(pid, {}) if f":reign:{q}:" in r and r.split(":")[3].isdigit()]
        return min(year - min(since), 10) / 10 if since else 0.0

    def home_turnout(self, pid, year, standing, rng):
        """(share of those who owe service that answer this ruler, share a realm of this size can concentrate)."""
        support = 0.6 * standing["local"] + 0.4 * standing["leg"] + 0.3 * self.tenure(pid, self.king[pid], year)
        radius = math.sqrt(self.res.alive[pid] / math.pi)          # a large realm cannot concentrate its levy
        return self.participation(support, rng), 1 / (1 + radius / self.p["march_km"])

    def home_army(self, pid, year, standing, rng):
        people, _ = self.population(pid, year)
        turnout, readiness = self.home_turnout(pid, year, standing, rng)
        return people * self.p["levy_rate"] * turnout * readiness

    def expedition_turnout(self, base, pid, q, year, claim, rng):
        """Share of a realm's expedition-capable men who go: interest in the claim, the ruler's standing at home, distance."""
        support = 0.4 + 0.3 * self.tenure(base, q, year)           # a settled ruler at home
        km = self.distance(base, pid)
        return max(claim["interest"], claim["leg"]) * self.participation(support, rng) * math.exp(-km / self.p["reach_km"])

    def expedition(self, base, pid, q, year, claim, rng):
        people, _ = self.population(base, year)
        return people * self.p["expedition_rate"] * self.expedition_turnout(base, pid, q, year, claim, rng)

    def raids(self, pid, year, war, rng):
        """Neighbours take land while the polity is at war."""
        res, P = self.res, self.p
        here = self.world["polities"][pid].get("centroid")
        if not here:
            return
        for nb in sorted(res.alive):
            if nb == pid or nb in self.res.causes.get(war, ""):
                continue
            c = self.world["polities"][nb].get("centroid")
            if not c:
                continue
            km = 111 * math.hypot((c[0] - here[0]) * math.cos(math.radians(here[1])), c[1] - here[1])
            if km > P["raid_km"] or f"war:{nb}:{pid}:{year}" in war or rng.random() > P["raid_chance"]:
                continue
            taken = round(res.alive[pid] * rng.uniform(0.03, 0.08))
            eid = self._emit(year, "border", pid, f"{self.world['polities'][nb]['name']} takes {taken:,} km2 from "
                             f"{self.world['polities'][pid]['name']} while it is at war.", [war], [pid, nb],
                             changes=[{"entity": pid, "field": "area", "from": res.alive[pid], "to": res.alive[pid] - taken},
                                      {"entity": nb, "field": "area", "from": res.alive[nb], "to": res.alive[nb] + taken}])
            res.alive[pid] -= taken
            res.alive[nb] += taken
            self.area_changed.setdefault(pid, eid)
            self.area_changed.setdefault(nb, eid)
