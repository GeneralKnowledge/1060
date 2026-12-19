"""People as agents: the Simulation Core for lives that leave the record.

Plugged into `engine.run` through the engine's sim interface (attach,
vacancy, released, supersedes, step), stepped once a month.

A person follows their recorded life until one of two things happens:

1. a recorded event they were physically part of does not happen (released), or
2. they **hear** of something that did not happen in the record and that
   concerns someone they are tied to (their leader, a relative, a friend or
   rival, a member of their group).

News travels: an alternative or generated event is known at once to people
within 50 km of it, and reaches everyone else after the time a courier needs
to ride to where they are (50 km a day, roads 1.3x the straight line). A
general in Egypt does not know what happened at Babylon until the messenger
arrives, and he acts only then.

From then on the person is free. Rules (lives-v0, hand-set, NOT tuned against
any outcome; every number is in PARAMS):

- Mortality: Gompertz hazard a * exp(b * age) a year, applied monthly.
- Followers stay with their leader while the leader lives.
- On hearing that the person they serve has died, each officer decides from
  their own traits: an ambitious, less loyal officer takes the region he
  holds (or the nearest unclaimed region of the dead ruler's realm); a loyal
  one backs the heir, or the first loyal senior officer on the spot becomes
  regent and the others serve him.
- Independent rulers pursue their recorded goals (plans the sources report,
  labelled with their evidence) as campaigns, and fall out with rivals.
- Battles are resolved by `battle()`, a placeholder until the engine
  thread's military engine is ready (same call shape).

Every event this module produces has status `generated`, names its causes
and can be traced back to the change that started it. Random draws are keyed
by (seed, person, month, purpose), so a person who is not affected by a
change makes the same draws in every timeline.
"""

from __future__ import annotations

import math
import random

from .data import PRESENT, Dataset, age
from .timeline import Recorded, km, travel_days, unit, unit_date, unit_day

PARAMS = {
    "gompertz_a": 0.004, "gompertz_b": 0.055,       # 2%/y at 30, 6%/y at 50, 19%/y at 70
    "courier_km_day": 50, "army_km_day": 20, "together_km": 50, "unknown_whereabouts_days": 60,
    "seize_threshold": 0.35, "seize_noise": 0.15, "regent_loyalty": 0.6,
    "war_rate": 0.25, "loser_dies": 0.25, "campaign_success": 0.55, "campaign_death": 0.05,
    "battle_noise": 0.35, "war_reach_km": 2500,
}
MODEL = "lives-v0"


def battle(att: dict, dfn: dict, rng: random.Random, p: dict) -> dict:
    """Placeholder battle (to be replaced by the engine thread's military engine).

    att/dfn: {"commander": id, "strength": float, "skill": 0..1}. Strength here
    is the number of regions a side holds, plus one; skill is the
    commander's intellect and courage. Returns {"winner": "att"|"dfn"}."""
    a = att["strength"] * (0.5 + att["skill"]) * math.exp(rng.gauss(0, p["battle_noise"]))
    d = dfn["strength"] * (0.5 + dfn["skill"]) * 1.1 * math.exp(rng.gauss(0, p["battle_noise"]))
    return {"winner": "att" if a > d else "dfn", "model": "placeholder-battle-v0"}


class Agents:
    def __init__(self, ds: Dataset, changes=(), seed=0, params=None):
        self.ds, self.seed = ds, seed
        self.p = {**PARAMS, **(params or {})}
        self.rec = Recorded(ds)
        self.changes = {c.id: c for c in changes}
        self.salt = ",".join(f"{c.kind}:{c.target}:{c.date}" for c in sorted(changes, key=lambda c: c.id))
        self.defeats = {"pj:" + c.target: c for c in changes if c.kind == "defeat"}
        self.capitals = ds.raw.get("capitals", {})
        self.free: dict[str, int] = {}          # person -> unit they left the record
        self.free_cause: dict[str, str] = {}
        self.state: dict[str, dict] = {}
        self.legs: dict[str, list] = {}         # person -> [[place, from_unit, to_unit]]
        self.events: list[dict] = []
        self.events_by_id: dict[str, dict] = {}
        self.knowledge: dict[str, list] = {}    # person -> [{event, unit, how, days}]
        self.pending: list[tuple] = []
        self.claimed: dict[str, str] = {}       # region -> person
        # Natural deaths keep their recorded date (as in the engine's sim.py) unless a
        # change says the person survives; a death caused by an event that no longer
        # happens is replaced by an ordinary lifespan (the mortality rule).
        saved = {c.target for c in changes if c.kind == "survive"}
        self.natural = set()
        for pid, rec in ds.people.items():
            d = rec.get("died")
            if not d or pid in saved:
                continue
            ev = ds.events.get(d.get("event") or "")
            if ev is None or (ev["kind"] == "death" and ev.get("subject") == pid and not ev["requires"]):
                self.natural.add(pid)
        self.problems: list[str] = []
        self._n = 0
        self._seen = 0
        self.u = None

    # ---- engine interface ------------------------------------------------
    def attach(self, res, world, end_reigns):
        self.res = res

    def vacancy(self, pid, cause, year):
        pass

    def supersedes(self, a):
        """A free person's recorded death is replaced by their simulated life."""
        if a.kind == "death" and a.subject in self.free and a.subject not in self.natural:
            return self.free_cause[a.subject]
        # Nor can a recorded event rely on someone it needs who has left the record.
        for p in a.persons:
            if p in self.free and not (a.kind == "death" and p == a.subject):
                return self.free_cause[p]
        return None

    def released(self, a, u):
        eid = a.id[3:]
        why = self.res.released.get(a.id, ("", ""))
        cause = why[1] or a.id
        if a.id in self.defeats:
            self._defeat(self.ds.events[eid], u, "iv:" + self.defeats[a.id].id)
        e = self.ds.events.get(eid)
        if e:
            for pid, role in e["roles"].items():
                if role in PRESENT:
                    self.make_free(pid, u, a.id if why[0] == "blocked" else cause)
        if a.kind == "death" and a.subject in self.ds.people:
            self.make_free(a.subject, u, cause)

    def step(self, u):
        self.u = u
        # deaths the engine recorded this month become news for people who left the record
        for e in self.res.chronicle[self._seen:]:
            if e["status"] == "recorded" and e["kind"] == "death" and e["subject"] in self.ds.people and self.free:
                pid = e["subject"]
                w = self.where(pid, unit_day(u))
                self._news(self._record(u, "death", pid, w[0] if w else None, {pid: "victim"}, e["text"],
                                        [e["id"]], status="recorded", eid=e["id"]))
            if e["status"] == "alternative" and e["kind"] == "death":
                pid = e["subject"]
                where = self.where(pid, unit_day(u) - 20)
                text = self.changes.get(e["cause"][3:], None)
                rec = self._record(u, "death", pid, where[0] if where else None, {pid: "victim"},
                                   (text.note if text and text.note else e["text"]), [e["cause"]],
                                   status="alternative", eid=e["id"])
                self.make_free(pid, u, e["cause"])
                self._news(rec)
        self._seen = len(self.res.chronicle)
        due = [x for x in self.pending if x[0] <= u]
        self.pending = [x for x in self.pending if x[0] > u]
        for _, pid, ev, how, days in sorted(due, key=lambda x: (x[0], x[1], x[2]["id"])):
            self._learn(pid, ev, u, how, days)
        for pid in sorted(self.free):
            if self.alive(pid, u):
                self._live(pid, u)

    # ---- state ------------------------------------------------------------
    def alive(self, pid, u) -> bool:
        if pid in self.res.dead:
            return False
        b = self.ds.people[pid].get("born")
        if b and unit(b["date"]) > u:
            return False
        if b and b.get("requires") and ("pj:birth:" + pid) not in self.res.fired:
            return False
        return True

    def make_free(self, pid, u, cause):
        if pid in self.free or not self.alive(pid, u):
            return
        day = unit_day(u)
        w = self.rec.where(pid, day)
        regions = sorted({x["region"] for x in self.ds.posts
                          if x["person"] == pid and x["from"].first() <= day <= x["to"].last()
                          and x["region"] != "army"})
        place = w[0] if w else (self.capitals.get(regions[0]) if regions else None)
        serves = self.rec.leader(pid, day) or self._sovereign(pid, day)
        leader = serves if serves and self.alive(serves, u) and self.rec.leader(pid, day) else None
        self.free[pid] = u
        self.free_cause[pid] = cause
        self.state[pid] = {"place": place, "leader": leader, "serves": serves, "regions": regions,
                           "with": self.rec.leader(pid, day),
                           "goals": [g for g in self.ds.people[pid].get("goals", [])], "campaign": None,
                           "decided": set()}
        for r in regions:
            self.claimed.setdefault(r, pid)
        self.legs[pid] = [[place, u, None]]

    def _sovereign(self, pid, day):
        for g in self.ds.groups.values():
            lead = g.get("leader")
            if lead and lead != pid and any(m["person"] == pid and m["from"].first() <= day <= m["to"].last()
                                            for m in g["members"]):
                return lead
        for g in self.ds.groups.values():          # posted away from the group (Antigonus, Antipater)
            lead = g.get("leader")
            if lead and lead != pid and any(m["person"] == pid for m in g["members"]):
                return lead
        for r in self.ds.relations:              # explicit service (Antipater governs Macedon for the king)
            # service lasts while both live: its recorded end is the master's recorded death
            if r["kind"] == "serves" and r["a"] == pid and (r.get("from") is None or r["from"].first() <= day):
                return r["b"]
        return None

    def where(self, pid, day):
        u = self.free.get(pid)
        if u is not None and day >= unit_day(u) - 15:
            for place, a, b in reversed(self.legs[pid]):
                if unit_day(a) - 15 <= day:
                    return (place, "generated") if place else None
            return None
        return self.rec.where(pid, day)

    def move(self, pid, place, u):
        legs = self.legs[pid]
        if legs[-1][0] != place:
            legs[-1][2] = u
            legs.append([place, u, None])
        self.state[pid]["place"] = place

    def finish(self):
        for pid, legs in self.legs.items():
            d = self.res.dead.get(pid)
            if legs and legs[-1][2] is None:
                legs[-1][2] = self.events_by_id[d]["unit"] if d in self.events_by_id else self.u

    # ---- events and news -------------------------------------------------------
    def rng(self, pid, u, what):
        # Draws depend on the seed, the person, the month and the change that freed
        # them: one seed reproduces a timeline, and a person freed by a different
        # change gets different luck rather than a shared fate.
        return random.Random(f"{self.seed}:{self.salt}:{pid}:{u}:{what}")

    def _record(self, u, kind, subject, place, roles, text, cause, status="generated", eid=None):
        self._n += 1
        eid = eid or f"gen:{self._n}:{kind}:{subject}:{u}"
        cause = [c for c in cause if c]
        if not cause:
            self.problems.append(f"{eid} has no cause")
        rec = {"id": eid, "unit": u, "date": unit_date(u), "kind": kind, "subject": subject, "place": place,
               "roles": roles, "text": text, "cause": cause, "status": status,
               "evidence": {"status": status, "derived_from": {"model": MODEL, "seed": self.seed}}}
        self.events.append(rec)
        self.events_by_id[eid] = rec
        if status == "generated":
            self.res.causes[eid] = cause[0] if cause else ""
            self.res.chronicle.append({"id": eid, "year": u, "kind": kind, "subject": subject, "text": text,
                                       "status": "generated", "cause": cause, "entities": sorted(roles),
                                       "tier": "generated", "evidence": rec["evidence"], "roles": roles})
        return rec

    def _news(self, ev):
        """Schedule who hears of an event, and when."""
        place = self.ds.places.get(ev["place"]) if ev["place"] else None
        day = unit_day(ev["unit"])
        for q in self.ds.people:
            if not self.alive(q, ev["unit"]):
                continue
            if ev["roles"].get(q) in PRESENT:
                self._learn(q, ev, ev["unit"], "took part" if ev["roles"][q] != "witnessed" else "witnessed", 0)
                continue
            w = self.where(q, day)
            if place and w and w[0] in self.ds.places:
                d = km(place, self.ds.places[w[0]])
                if d <= self.p["together_km"]:
                    self._learn(q, ev, ev["unit"], "witnessed", 0)
                    continue
                days = travel_days(place, self.ds.places[w[0]], self.p["courier_km_day"])
                how = "messenger"
            else:
                days, how = self.p["unknown_whereabouts_days"], "messenger (whereabouts unknown: assumed delay)"
            self.pending.append((ev["unit"] + max(1, round(days / 30.44)), q, ev, how, round(days)))

    def _learn(self, pid, ev, u, how, days):
        if not self.alive(pid, u):
            return
        self.knowledge.setdefault(pid, []).append({"event": ev["id"], "unit": u, "how": how, "days": days})
        if pid not in self.free and ev["status"] != "recorded" and self._tied(pid, ev, unit_day(u)):
            self.make_free(pid, u, ev["id"])
        if pid in self.free and ev["kind"] == "death":
            self._on_death_news(pid, ev, u)

    def _tied(self, pid, ev, day) -> bool:
        others = set(ev["roles"]) | {ev["subject"]}
        others.discard(pid)
        if not others:
            return False
        for r in self.ds.relations:
            if pid in (r["a"], r["b"]) and ({r["a"], r["b"]} - {pid}) & others:
                if r.get("to") is None or r["to"].last() >= day - 365:
                    return True
        for g in self.ds.groups.values():
            mem = {m["person"] for m in g["members"] if m["from"].first() <= day <= m["to"].last() + 365}
            if pid in mem and mem & others:
                return True
        return self.rec.leader(pid, day) in others or self._sovereign(pid, day) in others

    # ---- behaviour ---------------------------------------------------------
    def traits(self, pid):
        t = {"ambition": 0.5, "courage": 0.5, "loyalty": 0.6, "intellect": 0.5, "charisma": 0.5}
        t.update(self.ds.people[pid].get("traits", {}))
        return t

    def _kill(self, pid, u, text, cause, place=None, kind="death"):
        place = place or self.state.get(pid, {}).get("place")
        ev = self._record(u, kind, pid, place, {pid: "victim"}, text, cause)
        self.res.dead[pid] = ev["id"]
        self._news(ev)
        return ev

    def _live(self, pid, u):
        st, t, day = self.state[pid], self.traits(pid), unit_day(u)
        b = self.ds.people[pid].get("born")
        a = age(b["date"], day) if b else 40
        h = self.p["gompertz_a"] * math.exp(self.p["gompertz_b"] * a)
        if pid not in self.natural and self.rng(pid, u, "mortality").random() < 1 - (1 - min(h, 0.99)) ** (1 / 12):
            self._kill(pid, u, f"{self.ds.short(pid)} dies (natural causes, age {a:.0f}).",
                       [self.free_cause[pid]])
            return
        lead = st["leader"]
        if lead and not self.alive(lead, u):
            lead = None
        if lead:
            w = self.where(lead, day)
            if w and w[0] != st["place"]:
                self.move(pid, w[0], u)
            return
        if st["campaign"]:
            self._campaign_step(pid, u)
            return
        if st["regions"] and u % 12 == 3:
            goal = next((g for g in st["goals"] if unit_day(unit(_d(g["from"]))) <= day), None)
            if goal and goal["region"] not in st["regions"]:
                self._start_campaign(pid, goal, u)
                return
        if st["regions"] and u % 12 == 4:
            self._rivalry(pid, u)

    def _on_death_news(self, pid, ev, u):
        st = self.state[pid]
        dead = ev["subject"]
        if dead != st["serves"] or dead in st["decided"]:
            return
        st["decided"].add(dead)
        t = self.traits(pid)
        rng = self.rng(pid, u, "succession:" + dead)
        heir = self._heir(dead, u)
        score = t["ambition"] * (1 - t["loyalty"]) + (0.3 if st["regions"] else 0) \
            + rng.gauss(0, self.p["seize_noise"])
        if score > self.p["seize_threshold"]:
            region = st["regions"][0] if st["regions"] else self._nearest_unclaimed(dead, st["place"], unit_day(u))
            if region:
                self.claimed[region] = pid
                if region not in st["regions"]:
                    st["regions"].append(region)
                st["leader"], st["serves"] = None, None
                cap = self.capitals.get(region, st["place"])
                rec = self._record(u, "seize", pid, cap, {pid: "commanded"},
                                   f"{self.ds.short(pid)} hears of {self.ds.short(dead)}'s death "
                                   f"and makes himself master of {region_name(region)}.", [self.free_cause[pid], ev["id"]])
                self.move(pid, cap, u)
                self._news(rec)
                return
        regent = next((q for q, s in self.state.items() if s.get("regent_for") == dead and self.alive(q, u)), None)
        on_the_spot = st.get("with") == dead or st["place"] == ev["place"]
        if regent is None and t["loyalty"] >= self.p["regent_loyalty"] and on_the_spot:
            st["regent_for"] = dead
            for r in self._realm(dead, unit_day(u)):
                if r not in self.claimed or self.claimed[r] == dead:
                    self.claimed[r] = pid
                    if r not in st["regions"]:
                        st["regions"].append(r)
            st["leader"], st["serves"] = None, heir
            who = f"for {self.ds.short(heir)}" if heir else "for an heir yet to be chosen"
            rec = self._record(u, "regency", pid, st["place"], {pid: "commanded"},
                               f"{self.ds.short(pid)} takes charge of the army and the realm as regent {who}.",
                               [self.free_cause[pid], ev["id"]])
            self._news(rec)
            return
        st["serves"] = regent or heir
        st["leader"] = regent
        target = regent or heir
        if target:
            self._record(u, "allegiance", pid, st["place"], {pid: "took_part"},
                         f"{self.ds.short(pid)} declares for {self.ds.short(target)}.", [self.free_cause[pid], ev["id"]])

    def _heir(self, dead, u):
        kids = [r["b"] for r in self.ds.relations if r["kind"] == "parent" and r["a"] == dead and self.alive(r["b"], u)]
        if kids:
            return kids[0]
        sibs = [r["b"] for r in self.ds.relations if r["kind"] == "parent" and r["b"] != dead
                and any(x["kind"] == "parent" and x["a"] == r["a"] and x["b"] == dead for x in self.ds.relations)
                and self.alive(r["b"], u)]
        return sibs[0] if sibs else None

    def _realm(self, pid, day):
        """Regions a person held at `day`: recorded posts then, plus what they took in this timeline."""
        held = {x["region"] for x in self.ds.posts if x["person"] == pid and x["region"] != "army"
                and x["from"].first() <= day <= x["to"].last() + 366}
        if pid in self.state:
            held |= set(self.state[pid]["regions"])
        return sorted(held)

    def _nearest_unclaimed(self, dead, place, day):
        here = self.ds.places.get(place)
        held = {x["region"] for x in self.ds.posts if x["person"] != dead and self.alive(x["person"], self.u)
                and x["from"].first() <= day <= x["to"].last() and x["person"] not in self.free}
        free = [r for r in self._realm(dead, day) if self.claimed.get(r, dead) == dead and r in self.capitals
                and r not in held]
        if not free or not here:
            return free[0] if free else None
        return min(free, key=lambda r: km(here, self.ds.places[self.capitals[r]]))

    def _followers(self, pid, u):
        return [q for q, s in self.state.items() if s.get("leader") == pid and self.alive(q, u)]

    def _start_campaign(self, pid, goal, u):
        st = self.state[pid]
        target = self.capitals.get(goal["region"])
        if not target or target not in self.ds.places:
            st["goals"].remove(goal)
            return
        here = self.ds.places.get(st["place"]) or self.ds.places[target]
        months = max(1, round(travel_days(here, self.ds.places[target], self.p["army_km_day"]) / 30.44))
        st["campaign"] = {"goal": goal, "arrive": u + months, "end": u + months + goal.get("months", 12),
                          "home": st["place"], "target": target}
        rec = self._record(u, "campaign_start", pid, st["place"],
                           {pid: "commanded", **{q: "took_part" for q in self._followers(pid, u)}},
                           f"{self.ds.short(pid)} sets out: {goal['text']} (a plan the sources report: "
                           f"{self.ds.att(goal)['label']}).", [self.free_cause[pid]])
        self._news(rec)

    def _campaign_step(self, pid, u):
        st, c = self.state[pid], self.state[pid]["campaign"]
        if u == c["arrive"]:
            self.move(pid, c["target"], u)
        if u < c["end"]:
            return
        t = self.traits(pid)
        rng = self.rng(pid, u, "campaign")
        ok = rng.random() < self.p["campaign_success"] + 0.25 * (t["intellect"] - 0.5)
        roles = {pid: "commanded", **{q: "took_part" for q in self._followers(pid, u)}}
        if ok:
            st["regions"].append(c["goal"]["region"])
            self.claimed[c["goal"]["region"]] = pid
            text = f"{self.ds.short(pid)}'s campaign succeeds: {region_name(c['goal']['region'])} is taken."
        else:
            text = f"{self.ds.short(pid)}'s campaign fails and the army turns back."
        rec = self._record(u, "campaign_end", pid, c["target"], roles, text, [self.free_cause[pid]])
        self._news(rec)
        st["goals"].remove(c["goal"])
        st["campaign"] = None
        if rng.random() < self.p["campaign_death"] * (0.5 + t["courage"]):
            self._kill(pid, u, f"{self.ds.short(pid)} is killed on campaign.", [rec["id"]], c["target"])
            return
        self.move(pid, c["home"] if not ok else c["target"], u)

    def _rivalry(self, pid, u):
        st, t = self.state[pid], self.traits(pid)
        here = self.ds.places.get(st["place"])
        for q in sorted(self.state):
            s2 = self.state[q]
            if q <= pid or not self.alive(q, u) or not s2["regions"] or s2.get("leader") or not here:
                continue
            there = self.ds.places.get(s2["place"])
            if not there or km(here, there) > self.p["war_reach_km"]:
                continue
            # Only rulers who answer to no one go to war with each other.
            hostile = s2.get("serves") is None and st.get("serves") is None
            if not hostile:
                continue
            rate = self.p["war_rate"] * (t["ambition"] + self.traits(q)["ambition"]) / 2
            rng = self.rng(pid + ":" + q, u, "war")
            if rng.random() >= rate:
                continue
            att, dfn = (pid, q) if t["ambition"] >= self.traits(q)["ambition"] else (q, pid)
            sa, sd = self.state[att], self.state[dfn]
            out = battle({"commander": att, "strength": len(sa["regions"]) + 1,
                          "skill": (self.traits(att)["intellect"] + self.traits(att)["courage"]) / 2},
                         {"commander": dfn, "strength": len(sd["regions"]) + 1,
                          "skill": (self.traits(dfn)["intellect"] + self.traits(dfn)["courage"]) / 2}, rng, self.p)
            win, lose = (att, dfn) if out["winner"] == "att" else (dfn, att)
            place = self.state[dfn]["place"]
            rec = self._record(u, "battle", win, place, {att: "commanded", dfn: "commanded"},
                               f"War between {self.ds.short(att)} and {self.ds.short(dfn)}: "
                               f"{self.ds.short(win)} wins ({out['model']}).", [self.free_cause[att], self.free_cause[dfn]])
            self._news(rec)
            if rng.random() < self.p["loser_dies"]:
                self._kill(lose, u, f"{self.ds.short(lose)} is killed after the defeat.", [rec["id"]], place)
            if self.state[lose]["regions"]:
                r = self.state[lose]["regions"].pop(0)
                self.state[win]["regions"].append(r)
                self.claimed[r] = win
            return

    def _defeat(self, e, u, cause):
        """A recorded victory turned into a defeat by an intervention."""
        cmd = [p for p, r in e["roles"].items() if r == "commanded"]
        loser = cmd[0]
        roles = {p: r for p, r in e["roles"].items() if self.alive(p, u)}
        rec = self._record(u, "battle", e["id"], e["place"], roles,
                           f"{e['name']}: {self.ds.short(loser)}'s army is defeated (the record says it won).",
                           [cause])
        self._news(rec)
        t = self.traits(loser)
        if self.rng(loser, u, "defeat").random() < 0.1 + 0.2 * t["courage"]:
            self._kill(loser, u, f"{self.ds.short(loser)} falls in the defeat at {e['name']}.", [rec["id"]], e["place"])
        else:
            self.make_free(loser, u, rec["id"])
            st = self.state.get(loser)
            if st:
                here = self.ds.places[e["place"]]
                caps = [self.capitals[r] for r in st["regions"] if r in self.capitals
                        and all(r not in self.state.get(q, {}).get("regions", []) for q in e["roles"] if q != loser)]
                if caps:
                    self.move(loser, min(caps, key=lambda c: km(here, self.ds.places[c])), u + 1)


def region_name(r: str) -> str:
    return r.replace("_", " ").title()


def _d(s):
    from .data import Date
    return Date.parse(s)
