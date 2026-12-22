"""The world of a generated village: people, households, food, health, lords, news.

This module is the *world simulation*. It decides what actually happens: the
weather and the harvest, hunger, births and deaths, rent, the arrival of a new
lord, soldiers passing through, how news travels and changes. People's choices
are made elsewhere (`mind.decide`), offered by the situation generator
(`generator.py`) and applied by the resolver (`resolver.py`).

History reaches the village only through the *world feed*: the History
Engine's chronicle, recorded or simulated. The village reads it and never
writes to it, so the villagers can never rewrite a historical event, and an
untouched engine run stays exactly the record. Everyone here is generated
(`origin = "generated"`, ids `gen:...`); nothing a villager does becomes
historical evidence.

Model `village-v1`, hand-set and untuned. Persistent ids: founders come from
the pack and the world seed; a child's id is its parents' ids and birth order;
an incomer's id is the slot they fill. Random draws are keyed by (run seed,
what, who, when), so two timelines draw the same until their states differ.
"""

from __future__ import annotations

import math
import operator
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .. import settlements as S
from . import abroad, activity, carrier, craft, credit, days, econ, generator, knowhow, land, lore, market, mind, places, reeve, resolver, rumour, work
from . import personality as P
from .personality import clamp, stable_rng

MODEL = "village-v2"
PACKS = Path(__file__).parent / "data" / "packs"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def unit(year: int, month: int = 7) -> int:
    return year * 12 + month - 1


def ym(u: int) -> tuple[int, int]:
    return u // 12, u % 12 + 1


def fmt(u: int) -> str:
    y, m = ym(u)
    return f"{MONTHS[m - 1]} {y}"


def parse_ym(s: str) -> int:
    y, m = (s.split("-") + ["7"])[:2]
    return unit(int(y), int(m))


def load_pack(name: str) -> dict:
    path = Path(name) if name.endswith(".toml") else PACKS / f"{name}.toml"
    pack = tomllib.loads(path.read_text())
    problems = resolver.validate(pack)
    if problems:
        raise ValueError(f"pack {name}: " + "; ".join(problems[:10]))
    return pack


@dataclass
class Person:
    id: str
    name: str
    sex: str
    born: int
    persona: dict
    skills: dict
    occupation: str
    household: str
    health: float = 1.0
    standing: float = 0.5              # reputation in the village
    stress: float = 0.0
    died: int | None = None
    death_cause: str = ""
    away: str | None = None            # town, retinue, greenwood: alive, not living in the village
    away_since: int | None = None
    spouse: str | None = None
    parents: tuple = ()
    children: list = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    secrets: dict = field(default_factory=dict)
    beliefs: dict = field(default_factory=dict)
    memories: list = field(default_factory=list)
    goal: str = ""
    origin: str = "generated"          # never "historical"
    role: str = ""
    persona0: dict = field(default_factory=dict)
    outside_spouses: int = 0
    incomer: bool = False
    culture: str = "english"
    traits: dict = field(default_factory=dict)     # catalogue traits beyond the legacy dimensions (personality.trait)
    traits0: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)   # bookkeeping, not story: fatigue, how often a life event came
    lore: dict = field(default_factory=dict)       # story -> what this person holds of it (lore.py)
    techniques: dict = field(default_factory=dict)  # name -> {proficiency, learned_from, since, record} (knowhow.py)

    def alive(self, u: int) -> bool:
        return self.born <= u and (self.died is None or self.died > u)

    def present(self, u: int) -> bool:
        return self.alive(u) and self.away in (None, "retinue")

    def age(self, u: int) -> float:
        return (u - self.born) / 12


@dataclass
class Record:
    id: str
    unit: int
    kind: str                          # world, economy, life, decision
    category: str
    text: str
    actor: str | None = None
    target: str | None = None
    cause: list = field(default_factory=list)
    status: str = "generated"
    situation: str = ""
    action: str = ""
    why: str = ""
    considered: list = field(default_factory=list)
    not_taken: str = ""                # the closest option passed over, and why
    could_not: list = field(default_factory=list)   # options the person could not take, and what they lacked
    response: str = ""
    response_why: str = ""
    outcome: str = ""
    involved: list = field(default_factory=list)
    acting_on: str = ""
    ref: str = ""                      # the economy signal or action this record reports
    technique: str = ""                # the technique this record is a use (or the learning) of
    cause_types: dict = field(default_factory=dict)   # cause id -> physical, economic, social, informational,
                                       # psychological, institutional or environmental (generator.CAUSE_KINDS)


# ---------------------------------------------------------------- conditions

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq, "!=": operator.ne}
COND = re.compile(r"^(not\s+)?([\w.:]+)(?:\s*(>=|<=|==|!=|>|<|in)\s*(.+))?$")
PATHY = re.compile(r"^(a|t|rel|h|th|village|world|know|believe|owes|owed|mem|memany|rep|hrep|news|credit)\.")


class Ctx:
    """What a condition, option or effect can see. `a` is the person deciding, `t` the other party."""

    def __init__(self, v: "Village", u: int, a: Person | None = None, t: Person | None = None):
        self.v, self.u, self.a, self.t = v, u, a, t

    def get(self, path: str):
        head, _, rest = path.partition(".")
        v = self.v
        if head in ("a", "t"):
            p = self.a if head == "a" else self.t
            if head == "t" and p is not None and (rest in p.persona or rest in p.skills or rest in p.traits):
                # another person's nature is the simulation's truth: others know only what they saw or heard
                # (rep.*, mem.*, rel.*), never the trait itself (Human Nature & Agency boundary)
                raise ValueError(f"t.{rest}: a decision may not read another person's traits or skills")
            return 0 if p is None else v.attr(p, rest, self.u)
        if head == "rel":
            if not (self.a and self.t):
                return 0.0
            if rest == "kin":
                return int(v.kin(self.a, self.t))
            if rest == "spouse":
                return int(self.a.spouse == self.t.id)
            return v.rel(self.a.id, self.t.id).get(rest, 0.0)
        if head in ("h", "th"):
            p = self.a if head == "h" else self.t
            return 0 if p is None else v.hattr(p.household, rest)
        if head == "credit":                     # doors the actor's household knows are closed to it (credit.py)
            if self.a is None:
                return 0
            if rest == "manor":
                return int(v.credit.is_closed(self.a.household, credit.MANOR, self.u))
            if rest == "closed" and self.t is not None:
                return int(v.credit.is_closed(self.a.household, self.t.household, self.u))
            if rest == "spare" and self.t is not None:     # their barn as this household last saw it
                return v.credit.spare(self.a.household, self.t.household, self.u)
            return 0
        if head == "month" and not rest:          # the calendar month, 1-12
            return ym(self.u)[1]
        if head == "village":
            return v.state.get(rest, 0)
        if head == "world":                      # only what anyone in the village can see
            return v.world.get(rest, 0)
        if head in ("know", "believe"):           # what the actor has heard and accepted, true or not
            return v.belief(self.a, head, rest) if self.a else 0
        if head in ("owes", "owed"):
            if not (self.a and self.t):
                return 0.0
            d, c = (self.a, self.t) if head == "owes" else (self.t, self.a)
            return v.debt_attr(d.household, c.household, rest, self.u)
        if head == "mem":
            return mind.recall(self.a, rest, self.t.id if self.t else None) if self.a else 0.0
        if head == "memany":
            return mind.recall(self.a, rest) if self.a else 0.0
        if head == "lore":                        # how strongly the actor holds to a reading of the stories they know
            return lore.strength(self.a, rest)[0] if self.a else 0.0
        if head == "rep":                         # what the actor believes of the other: their own view, never the truth
            return mind.reputation(v.pack, self.a, self.t.id, rest)[0] if (self.a and self.t) else 0.0
        if head == "hrep":                        # what the actor believes of anyone in the other's household
            return rumour.household_view(v, self.a, self.t.household, rest)[0] if (self.a and self.t) else 0.0
        if head == "news":                        # what the actor believes of the market: no grain, dear
            mid = rumour.nearest_market(v)
            return rumour.news(v, self.a, mid, rest)[0] if (self.a and mid) else 0.0
        try:
            return float(path)
        except ValueError:
            return path

    def num(self, path: str) -> float:
        x = self.get(path)
        try:
            return float(x)
        except (TypeError, ValueError):
            return 1.0 if x else 0.0

    def test(self, cond: str) -> bool:
        m = COND.match(cond.strip())
        if not m:
            raise ValueError(f"bad condition {cond!r}")
        neg, path, op, val = m.groups()
        x = self.get(path)
        if op is None:
            r = bool(x)
        elif op == "in":
            r = str(x) in [s.strip() for s in val.split(",")]
        else:
            y = self.get(val.strip()) if PATHY.match(val.strip()) else val.strip()
            try:
                r = OPS[op](float(x), float(y))
            except (TypeError, ValueError):
                r = OPS[op](str(x), str(y))
        return r != bool(neg)

    def all(self, conds) -> bool:
        return all(self.test(c) for c in conds or [])


# ---------------------------------------------------------------- the village

class Village:
    def __init__(self, pack: dict, seed: int = 0, world_seed: int = 1066, feed: list | None = None,
                 params: dict | None = None, start: str | None = None, end: str | None = None,
                 pick: str | None = None, domesday: str | None = "auto"):
        self.pack, self.seed, self.world_seed = pack, seed, world_seed
        self.p = {**pack.get("params", {}), **(params or {})}
        self.vid = pack["pack"]["village"]
        self.people: dict[str, Person] = {}
        self.houses: dict[str, econ.House] = {}
        self.rels: dict[tuple, dict] = {}
        self.ob_rec: dict[str, str] = {}         # economy obligation id -> the record that made it
        # one shared economy (history_engine.settlements): land, oxen, stores, rents and debts live there
        self.pick = pick or pack["economy"].get("pick", "typical")
        self.domesday = econ.default_domesday() if domesday == "auto" else domesday
        self.pm = S.param("grain_need_kg_per_person", self.pick) / 12      # kg in a person-month of food
        self.econ = S.Economy(seed=world_seed, pick=self.pick)
        self.settlement = self.econ.add(econ.settlement(pack, world_seed, self.pick, self.domesday))
        self.sid = self.settlement.id
        self.records: list[Record] = []
        self.state = dict(pack.get("village_state", {}))
        self.world = {"war": 0, "foreign_king": 0, "king": "", "foreign_lord": 0, "soldiers": 0}
        self.feed = sorted(feed or [], key=lambda e: (e["unit"], e["arrives"]))
        self.news: dict[str, dict] = {}
        self.levied: dict[str, str] = {}
        self.econ.roster = self.roster             # the economy reads who actually lives and works in each household
        self.cons = activity.Consequences(self)    # the shared activity/consequence contract and its ledger
        self.work = work.Work(self) if self.p.get("work", True) and pack.get("activity") else None
        self.market = market.VillageMarket(self) if self.p.get("market", True) and pack.get("market") is not None else None
        self.cohorts: dict[str, dict] = {}         # battle -> the village's men in the engine's cohorts, and their fate
        self.house_history: dict[str, list] = {}  # household -> its state after each harvest
        self.sit_stats = __import__("collections").Counter()   # (situation, detected|outranked|busy|resolved)
        self.audit: list[dict] = []                # months where grain appeared or vanished without a logged cause
        self._step_delta = 0.0
        self.snapshots: list[dict] = []
        self.n = 0
        self.now = self.start = parse_ym(start or pack["pack"]["start"])
        self.end = parse_ym(end or pack["pack"]["end"])
        self.occupations = {o["id"]: o for o in pack["occupation"]}
        self.found()
        if self.pack.get("technique"):
            knowhow.found(self)
        land.found(self)
        craft.found(self)
        lore.found(self)
        # the village as objects in the world (houses, strips, mill, church, roads, stream, common, wood): its own
        # random source, read by no decision (Living Atlas Phase 1 step 2)
        self.credit = credit.Credit(self)
        self.rumour = rumour.Rumours(self)
        self.places = places.Places(self) if self.p.get("places", True) else None
        # day plans (Living Atlas Phase 1 step 4): built only when asked for (the feed, the coherence check)
        self.days = days.Days(self) if self.p.get("days", False) and self.places is not None else None

    # ---- identity and founding

    def _name(self, key: str, sex: str, culture: str) -> str:
        pool = self.pack["names"][culture]["female" if sex == "f" else "male"]
        return stable_rng(self.pack["pack"]["id"], "name", key).choice(pool)

    def add(self, pid, sex, born, occupation, household, parents=(), persona=None, role="", culture="english",
            name=None, incomer=False) -> Person:
        par = [self.people[q].persona for q in parents if q in self.people]
        pers = P.draw(self.pack, pid, par or None, persona)
        if name is None:
            father = self.people.get(parents[0]) if parents else None
            taken = {self.people[c].name.split()[0] for c in (father.children if father else [])} | (
                {father.name.split()[0]} if father else set())
            pool = self.pack["names"][culture]["female" if sex == "f" else "male"]
            r = stable_rng(self.pack["pack"]["id"], "name", pid)
            name = r.choice(pool)
            for _ in range(8):
                if name not in taken:
                    break
                name = r.choice(pool)
            if father is not None:                       # a byname from the father: stable for this child in any timeline
                name = self.byname(name, father, sex)
            elif self.people and incomer:                # a newcomer named like someone here gets a byname from home
                live = {q.name for q in self.people.values() if q.died is None}
                if name in live:
                    name = f"{name} {'the Norman' if culture == 'norman' else 'from ' + r.choice(self.pack['names'].get('places', ['Kingsnorth', 'Willesborough', 'Wye', 'Hothfield', 'Kennington', 'Bethersden']))}"
        p = Person(pid, name, sex, born, pers,
                   P.skills(self.pack, pers, self.occupations[occupation], pid), occupation, household,
                   parents=tuple(parents), role=role, persona0=dict(pers), culture=culture, incomer=incomer)
        p.traits = P.draw_traits(self.pack, pid, pers, [P.profile(self.pack, self.people[q]) for q in parents
                                                        if q in self.people] or None, persona)
        p.traits0 = dict(p.traits)
        self.people[pid] = p
        for q in parents:
            if q in self.people:
                self.people[q].children.append(pid)
        return p

    @property
    def debts(self) -> dict:
        """(debtor household, creditor household) -> {amount (person-months), due, record, kind, obs}, read from
        the shared economy's obligations."""
        return econ.debts(self)

    def byname(self, given: str, father: "Person", sex: str) -> str:
        """Leofric Wulfnothson; or, when two men share the father's name and his is the longer one,
        "Eadwig, son of Osgod the ceorl"."""
        fg = father.name.split()[0].rstrip(",")
        if "," not in father.name and len(father.name.split()) > 1 and \
                any(q.id != father.id and q.name.split()[0].rstrip(",") == fg and q.sex == "m" for q in self.people.values()):
            return f"{given}, {'son' if sex == 'm' else 'daughter'} of {father.name}"
        return f"{given} {fg}son" if sex == "m" else f"{given} {fg}'s daughter"

    def new_house(self, occupation: str, people=(), land: float = 0.0, oxen: float = 0.0, food: float = 0.0,
                  cls: str | None = None, rid: str | None = None) -> str:
        """A new household in the shared economy (land taken from the demesne). Food and oxen it brings are
        logged with the record that made the household. Returns its id."""
        hh = self.econ.create_household(self.sid, cls or econ.CLASS_OF.get(occupation, "cottar"), list(people),
                                        land_acres=land, livestock=0.0, store_kg=0.0)
        for ob in hh.obligations:
            if ob.kind == "render":
                ob.to = self.state.get("lord_house", ob.to)
        self.houses[hh.id] = econ.House(self, hh, occupation)
        if getattr(self, "places", None) is not None:
            self.places.house_for(hh.id, self.now, rid)
        if hh.land_acres:
            self.econ.log.append({"kind": "village", "what": "land", "household": hh.id, "acres": hh.land_acres,
                                  "from": "demesne", "record": rid})
        if food:
            self.adjust(hh.id, food * self.pm, "food", rid)
        if oxen:
            hh.livestock = float(oxen)
            self.econ.log.append({"kind": "village", "what": "oxen", "household": hh.id, "head": oxen, "record": rid})
        return hh.id

    def buy_ox(self, hid: str, rid: str) -> bool:
        """An ox bought from outside the village (at market or from a drover) for grain at the economy's price."""
        price = S.param("ox_price_kg_grain", self.pick)
        h = self.houses[hid]
        if h.hh.store_kg < price:
            return False
        self.adjust(hid, -price, "food", rid)
        h.hh.livestock = round(h.hh.livestock + 1, 1)
        self.econ.log.append({"kind": "village", "what": "oxen", "household": hid, "head": 1, "record": rid})
        h["cause"]["animals"] = rid
        return True

    def adjust(self, hid: str, kg: float, what: str = "food", rid: str | None = None):
        """An outcome the economy has no action for (ale sold, a court's award, silver from town): logged in the
        economy's own log with the record that caused it."""
        hh = self.econ.household(hid)
        if what == "goods":
            hh.goods_kg = round(hh.goods_kg + kg, 1)
        else:
            hh.store_kg = round(hh.store_kg + kg, 1)
        self.econ.log.append({"kind": "village", "what": what, "household": hid, "kg": round(kg, 1),
                              "record": rid or self.state.get("acting_record", "")})

    def act(self, action: dict, rid: str) -> dict:
        """A person's choice, applied by the shared economy, with the record that made it."""
        r = self.econ.apply({**action, "record": rid})
        if r["effect"].get("obligation"):
            self.ob_rec[r["effect"]["obligation"]] = rid
        return r

    def found(self):
        """The founding households: the settlement's households (Domesday or a typical village), filled with
        people fixed by the pack and the world seed, the same in every timeline."""
        pop, s0 = self.pack["population"], self.start
        rng = stable_rng(self.pack["pack"]["id"], "found", self.world_seed)
        classes = pop["classes"]
        st = self.settlement
        lord_hh = self.econ.create_household(self.sid, "lord", [], 0.0)
        lord_hh.livestock = float(rng.randint(*self.occupations[pop["lord_occupation"]].get("animals", [0, 0])))
        self.state["lord_house"] = lord_hh.id
        st.recorded["holder_recorded"] = st.holder
        st.holder = lord_hh.id                      # rents and arrears go to the lord's household
        order = [lord_hh] + [h for h in st.households if h is not lord_hh]
        k = 0
        for i, hh in enumerate(order):
            hid = hh.id
            taken = [x["occupation"] for x in self.houses.values()]
            if i == 0:
                occ = pop["lord_occupation"]
            else:
                opts = {o: w for o, w in classes.get(hh.cls, {"cottar": 1}).items()
                        if taken.count(o) < self.occupations[o].get("max", 99)}
                occ = rng.choices(sorted(opts), [opts[o] for o in sorted(opts)])[0]
            self.houses[hid] = econ.House(self, hh, occ)
            for ob in hh.obligations:
                if ob.kind in ("render", "labour"):
                    ob.to = lord_hh.id
            k += 1
            head = self.add(f"gen:{self.vid}:{k}", "m", s0 - 12 * rng.randint(22, 50) - rng.randint(0, 11), occ, hid,
                            role="lord" if i == 0 else "head")
            if rng.random() < pop["married_share"]:
                k += 1
                wife = self.add(f"gen:{self.vid}:{k}", "f", head.born + 12 * rng.randint(-2, 9) + rng.randint(0, 11),
                                occ if occ in ("thegn", "slave") else "housewife", hid, role="wife")
                self.marry(head, wife, None)
                for _ in range(rng.choices([0, 1, 2, 3, 4, 5], [2, 3, 4, 3, 2, 1])[0]):
                    b = max(wife.born + 12 * 17, head.born + 12 * 19) + rng.randint(0, 12 * 22)
                    if b > s0 - 2:
                        continue
                    k += 1
                    self.add(f"gen:{self.vid}:{k}", rng.choice("mf"), b, occ if occ in ("thegn", "slave") else "child",
                             hid, parents=(head.id, wife.id), role="child")
            if rng.random() < pop["elder_share"]:
                k += 1
                e = self.add(f"gen:{self.vid}:{k}", rng.choice("mf"), head.born - 12 * rng.randint(20, 30), occ, hid,
                             role="elder")
                head.parents = (e.id,)
                e.children.append(head.id)
        seen: dict = {fx["name"]: 1 for fx in pop.get("person", [])}     # names the pack gives keep them
        tags = self.pack["names"].get("bynames", ["the younger", "the red", "the tall", "the short", "of the brook",
                                                     "of the green", "of the hill", "the fair"])
        for p in sorted(self.people.values(), key=lambda q: int(q.id.split(":")[-1])):
            first = p.name.split()[0]
            seen[first] = seen.get(first, 0) + 1
            if seen[first] > 1 and len(p.name.split()) == 1:
                if p.role == "wife" and p.spouse:
                    p.name = f"{first}, {self.people[p.spouse].name.split()[0]}'s wife"
                elif p.role == "elder":
                    p.name = f"Old {first}"
                else:
                    p.name = f"{first} the {self.occupations[p.occupation].get('noun', p.occupation)}"
        used: dict = {fx["name"]: 1 for fx in pop.get("person", [])}
        for p in sorted(self.people.values(), key=lambda q: int(q.id.split(":")[-1])):
            used[p.name] = used.get(p.name, 0) + 1
            if used[p.name] > 1:                       # still the same as someone: a byname, as villages did
                given = p.name.split(",")[0].split(" the ")[0].replace("Old ", "")
                p.name = f"{'Old ' if p.role == 'elder' else ''}{given} {tags[(used[p.name] - 2) % len(tags)]}"
        for p in self.people.values():                  # the founders' children: bynames from their fathers' final names
            father = self.people.get(p.parents[0]) if p.parents else None
            if father is not None and p.role == "child":
                p.name = self.byname(p.name.split()[0].rstrip(","), father, p.sex)
        for fx in pop.get("person", []):
            hid = order[fx["household"]].id
            head = next(p for p in self.people.values() if p.household == hid and p.role in ("head", "lord"))
            par = tuple(x for x in (head.id, head.spouse) if x) if fx.get("role") == "child" else ()
            p = self.add(fx["id"], fx["sex"], s0 - int(fx["age"] * 12), fx.get("occupation", "child"), hid,
                         parents=par, persona=fx.get("personality"), role=fx.get("role", "child"), name=fx["name"])
            p.flags["named_in_pack"] = 1
        # brothers set up in their own households: the founding pack can say which heads are brothers
        for a, b in pop.get("brothers", []):
            pa, pb = self.people[f"gen:{self.vid}:{a}"], self.people[f"gen:{self.vid}:{b}"]
            shared = pa.parents or (f"gen:{self.vid}:father_of_{a}",)
            pb.parents = pa.parents = tuple(shared)
        ids = sorted(self.people)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                r = stable_rng(self.pack["pack"]["id"], "rel0", a, b)
                pa, pb = self.people[a], self.people[b]
                close = pa.household == pb.household or self.kin(pa, pb)
                self.rels[(a, b)] = {"affection": round((0.5 if close else 0.0) + r.gauss(0.05, 0.15), 2),
                                     "rivalry": round(max(0.0, r.gauss(-0.1, 0.15)), 2),
                                     "trust": round(clamp(0.5 + (0.2 if close else 0) + r.gauss(0, 0.1)), 2), "last": "start"}
        for a, b, kind, val in pop.get("relation", []):
            r = self.rel(f"gen:{self.vid}:{a}", f"gen:{self.vid}:{b}")
            r[kind] = val
        self.state["lord"] = next(p.id for p in self.people.values() if p.role == "lord")
        self.sync()
        need = S.param("grain_need_kg_per_person", self.pick)
        for hid, h in self.houses.items():             # the year before: eaten, with a quarter-year left over (inferred)
            h.hh.store_kg = h.hh.mouths() * need * 1.25
            h.eaten = 12 * mind.hh_need(self, hid)
        self.michaelmas(unit(ym(s0)[0] - 1, 9), quiet=True)
        self.founding = {hid: {"land": h["land"], "oxen": h["animals"]} for hid, h in self.houses.items()}
        for hid, h in self.houses.items():             # eaten since that Michaelmas
            h.eaten = mind.hh_need(self, hid) * ((s0 - unit(ym(s0)[0] - 1, 9)) - 1)
        for p in self.people.values():
            self.adult_job(p, s0)
            p.goal = mind.goal(self.pack, p, s0, self)

    def adult_job(self, p: Person, u: int):
        if p.occupation == "child" and p.age(u) >= 14:
            if p.sex == "f":
                p.occupation = "housewife" if p.spouse else "maid"
            else:
                father = self.people.get(p.parents[0]) if p.parents else None
                job = father.occupation if father else "ceorl"
                if not knowhow.can_follow(self, p, job, u):     # a trade is learned, not born into
                    job = "ceorl"
                p.occupation = job if job in ("ceorl", "cottar", "smith", "miller", "slave") else "ceorl"
            fresh = P.skills(self.pack, p.persona, self.occupations[p.occupation], p.id)
            p.skills = {k: max(v, fresh[k]) for k, v in p.skills.items()}

    # ---- households

    def house(self, p: Person) -> dict:
        return self.houses[p.household]

    def members(self, hid: str) -> list[Person]:
        return [p for p in self.people.values() if p.household == hid and p.present(self.now)]

    def head_of(self, hid: str) -> Person | None:
        ms = sorted(self.members(hid), key=lambda p: (p.sex != "m", -p.age(self.now) if p.age(self.now) < 60 else 0))
        ms = [m for m in ms if m.age(self.now) >= 14]
        return ms[0] if ms else None

    def hattr(self, hid: str, name: str):
        h = self.houses.get(hid)
        if h is None:
            return 0
        need = mind.hh_need(self, hid) or 1
        if name == "food":
            return round(h["food"] / need, 2)          # months of food for this household
        if name == "surplus":
            return round(max(0.0, h["food"] / need - 12), 2)
        if name == "members":
            return len(self.members(hid))
        if name.startswith("cond:"):
            return self.cons.has(name[5:], hid)
        if name in ("oxen_short", "spare_after_ox"):     # the household's own fields and barn
            per_ox = S.param("acres_per_ploughland", self.pick) / S.TEAM_OXEN
            if name == "oxen_short":
                return round(max(0.0, h["land"] / per_ox - h["animals"]), 1)
            return round(h["food"] / need - S.param("ox_price_kg_grain", self.pick) / self.pm / need, 2)
        if name == "debt":
            return sum(d["amount"] for (dh, _), d in self.debts.items() if dh == hid)
        if name == "credit":
            return sum(d["amount"] for (_, ch), d in self.debts.items() if ch == hid)
        return h.get(name, 0)

    def debt_attr(self, dh: str, ch: str, name: str, u: int) -> float:
        d = self.debts.get((dh, ch))
        if not d:
            return 0.0
        if name == "overdue":
            return max(0.0, (u - d["due"]) / 12)
        return d.get(name, 0.0)

    # ---- relationships

    def rel(self, a: str, b: str) -> dict:
        key = (a, b) if a < b else (b, a)
        if key not in self.rels:
            self.rels[key] = {"affection": 0.0, "rivalry": 0.0, "trust": 0.5, "last": "start"}
        return self.rels[key]

    def kin(self, a: Person, b: Person) -> bool:
        return a.id in b.parents or b.id in a.parents or bool(set(a.parents) & set(b.parents))

    def marry(self, a: Person, b: Person, u: int | None, rid: str | None = None):
        """A marriage joins two households: the wife moves into her husband's household (in the shared economy
        too), bringing a dowry from her family's store if they can spare it. Recorded, so the household's
        later labour, food and inheritance can name the marriage behind them."""
        a.spouse, b.spouse = b.id, a.id
        r = self.rel(a.id, b.id)
        r["affection"] = max(r["affection"], 0.4)
        if u is not None:
            wife, husband = (a, b) if a.sex == "f" else (b, a)
            old = wife.household
            if wife.occupation in ("maid", "child"):
                wife.occupation = "housewife"
            if old == husband.household or old not in self.houses or husband.household not in self.houses:
                wife.household = husband.household
                if rid:
                    wife.flags["married#rec"] = husband.flags["married#rec"] = rid
                return
            head = self.head_of(old)
            rec = self.add_record(Record("", u, "life", "family", f"{wife.name} leaves "
                                         f"{(head.name + chr(39) + 's') if head and head.id != wife.id else 'her'} household "
                                         f"and moves into {husband.name}'s.", wife.id, husband.id, cause=[rid] if rid else ["start"],
                                         involved=[wife.id, husband.id] + ([head.id] if head else [])))
            self.econ.move_person(wife.id, old, husband.household)
            wife.household = husband.household
            spare = self.houses[old].food() - 2 * max(1.0, mind.hh_need(self, old)) if self.members(old) else 0.0
            dowry = round(min(self.pack.get("family", {}).get("dowry_pm", 4.0), max(0.0, spare)), 1)
            if dowry >= 0.5:
                self.cons.act({"kind": "transfer", "from": old, "to": husband.household, "amount": round(dowry * self.pm, 1),
                               "note": "dowry"}, rec.id)
                rec.text += f" Her family sends {dowry:g} months' food with her."
            self.houses[husband.household]["cause"]["members"] = rec.id
            wife.flags["married#rec"] = husband.flags["married#rec"] = rec.id
            self.sync()

    # ---- attributes

    def attr(self, p: Person, name: str, u: int):
        if name in p.persona:
            return p.persona[name]
        if name in p.skills:
            return p.skills[name]
        if name.startswith("flag:"):                 # set or not: a flag's value is when (or where) it was set
            return int(bool(p.flags.get(name[5:])))
        if name.startswith("cond:"):                 # an open condition on this person (wounded, maimed, ...)
            return self.cons.has(name[5:], p.id)
        if name.startswith("secret:"):
            return int(name[7:] in p.secrets)
        if name.startswith("goal:"):
            return int(p.goal == name[5:])
        if name == "age":
            return p.age(u)
        if name == "married":
            return int(bool(p.spouse) and self.people[p.spouse].alive(u))
        if name == "widowed":
            return int(bool(p.spouse) and not self.people[p.spouse].alive(u))
        if name == "children":
            return sum(1 for c in p.children if self.people[c].alive(u))
        if name == "young_children":
            return sum(1 for c in p.children if self.people[c].alive(u) and self.people[c].age(u) < 12)
        if name == "is_lord":
            return int(self.state.get("lord") == p.id)
        if name == "is_head":
            h = self.head_of(p.household)
            return int(h is not None and h.id == p.id)
        if name == "free":
            return int(p.occupation != "slave")
        if name == "months_since_birth":
            return u - p.flags.get("last_birth", -10 ** 6)
        return getattr(p, name, 0)

    def living(self, u: int) -> list[Person]:
        return [p for p in self.people.values() if p.present(u)]

    def roll(self, *key) -> float:
        return stable_rng(self.seed, *key).random()

    def add_record(self, rec: Record) -> Record:
        self.n += 1
        rec.id = f"v:{self.n}"
        self.records.append(rec)
        return rec

    # ---- news, rumour and eyewitnesses

    def belief(self, p: Person, head: str, key: str):
        """`know.<tag>`: has accepted news of such an event. `believe.<claim>`: the latest accepted version."""
        heard = sorted((b for b in p.beliefs.values() if b["accepted"]), key=lambda b: b["unit"])
        if head == "know":
            return int(any(key in b["tags"] or b["claims"].get(key) for b in heard if self.now - b["unit"] <= b.get("keep", 10 ** 6)))
        for b in reversed(heard):
            if key in b["claims"]:
                return b["claims"][key]
        return 0

    def happen(self, w: dict, u: int):
        """A world event happens. The record keeps the truth; the village does not know it yet."""
        self.news[w["id"]] = w
        rec = self.add_record(Record("", u, "world", "politics", w["text"], cause=[w["id"]], status=w["status"],
                                     outcome=w.get("note", "")))
        w["record"] = rec.id
        if "new_king" in w["tags"]:
            self.world["king"] = w.get("king", "")
            self.world["foreign_king"] = int(bool(w.get("foreign")))
            if w.get("foreign"):
                self.world["conquest"] = self.world.get("conquest") or u
                self.world["conquest_record"] = rec.id
        if "battle" in w["tags"]:
            self.battle_outcome(w, u)
        if w.get("army_near") and self.roll("army_near", w["id"]) < w["army_near"]:
            resolver.soldiers(self, w, u, rec)

    def arrive(self, w: dict, u: int):
        """News reaches the village by its channel: the lord's messenger, a summons, or a traveller."""
        ch = self.pack["channels"][w["channel"]]
        live = self.living(u)
        lord = self.people.get(self.state.get("lord", ""))
        if ch["to"] == "lord":
            first = [lord] if lord and lord.present(u) else []
        elif ch["to"] == "summoned":
            able = [p for p in live if Ctx(self, u, p).all(self.p["levy_when"])]
            if "men" in w:                       # the engine raised this many from here: who they are is ours
                n = int(w["men"]) + (self.roll("summon_frac", w["id"]) < w["men"] % 1)    # the engine counts expected men
                first = sorted(able, key=lambda p: self.roll("summon", p.id, w["id"]))[:n]
                self.cohorts[w["battle"]] = {"cohorts": w["cohorts"], "asked": round(w["men"], 2), "sent": n,
                                             "engine_people": w.get("engine_people"), "village_people": len(live), "summoned": [p.id for p in first],
                                             "able": len(able), "record": w["record"], "unit": u}
            else:
                first = [p for p in able if self.roll("summon", p.id, w["id"]) < w.get("weight", 1.0)]
            for p in first:
                p.flags["summoned"] = u
                p.flags["summons"] = w["battle"]
            for p in live:
                if p.away == "retinue":
                    self.levied[p.id] = w["battle"]
                    p.away = "levy"
                    p.flags["was_retinue"] = 1
        else:
            pool = [p for p in live if p.age(u) >= 14]
            ws = [0.2 + p.persona["social"] + (0.6 if p.occupation in ch.get("trades", []) else 0) for p in pool]
            first = [stable_rng(self.seed, "carrier", w["id"]).choices(pool, ws)[0]] if pool else []
        for p in first:
            self.learn(p, w, u, ch["source"], None, distort=ch.get("distort", 0.0))

    def learn(self, p: Person, w: dict, u: int, source: str, teller: str | None, distort: float = 0.0,
              claims: dict | None = None):
        if w["id"] in p.beliefs or not p.alive(u):
            return
        claims = dict(w["claims"] if claims is None else claims)
        if distort and w.get("rumour") and self.roll("distort", p.id, w["id"]) < distort:
            claims.update(w["rumour"]["claims"])
        true = claims == w["claims"]
        conf = mind.trust_in(self, p, teller, source)
        accepted = conf >= self.pack["knowledge"]["accept"]
        text = (w["rumour"]["text"] if not true else w["short"])
        p.beliefs[w["id"]] = {"unit": u, "tags": list(w["tags"]), "claims": claims, "source": source, "from": teller,
                              "true": true, "accepted": accepted, "confidence": round(conf, 2), "text": text,
                              "record": w["record"], "keep": w.get("keep", 10 ** 6)}
        kind = "witnessed" if source == "eyewitness" else "told"
        mind.remember(p, kind if accepted else "dismissed", teller, w["record"], u, 0.5 if accepted else 0.2,
                      ("" if accepted else "did not believe: ") + text, true)

    def spread(self, u: int):
        """People pass on what they believe: to their household, friends, now and then anyone. Word of mouth can
        change a story (the pack's rumour version); a teller passes on their own version, right or wrong."""
        k = self.pack["knowledge"]
        live = sorted(self.living(u), key=lambda q: q.id)
        for teller in live:
            for wid, b in list(teller.beliefs.items()):
                if u - b["unit"] > k["fresh_months"] or not b["accepted"]:
                    continue
                w = self.news[wid]
                for q in live:
                    if q.id == teller.id or wid in q.beliefs:
                        continue
                    aff = self.rel(teller.id, q.id)["affection"]
                    base = k["household"] if q.household == teller.household else k["friend"] if aff >= 0.3 else k["other"]
                    if self.roll("tell", teller.id, q.id, wid, u) < base * (0.5 + teller.persona["social"]):
                        self.learn(q, w, u, "word of mouth", teller.id, distort=k["distort"], claims=b["claims"])

    def tithe_estimate(self, y: int) -> float:
        """The share of this year's tithe kept for the poor (pack [alms]: by custom a third of the tithe went to
        the poor; model). The tithe is estimated from each holding's sowing as the shared economy computes it."""
        a = self.pack.get("alms")
        if not a:
            return 0.0
        q = self.econ.harvest_quality(y, self.settlement.region)
        fallow, yld, tithe = (S.param(k, self.pick) for k in ("fallow_share", "yield_kg_per_acre", "tithe_share"))
        sown = 0.0
        for h in self.settlement.households:
            if h.cls in ("slave", "lord") or h.land_acres <= 0:
                continue
            arable = h.land_acres * (1 - fallow)
            sown += min(arable, self.econ.field_capacity(h, self.settlement, arable)["own_acres"])
        return sown * yld * q["mult"] * tithe * a.get("share", 1 / 3)

    def alms(self, u: int):
        """The priest gives out the poor's share of the tithe, a little at a time, to households that have run
        out of food, the hungriest first. Recorded, and the cause of what that household eats next."""
        a = self.pack.get("alms")
        pool = self.state.get("alms_kg", 0.0)
        if not a or pool < 1:
            return
        months_left = (self.pack["economy"]["harvest_month"] - ym(u)[1]) % 12 or 12
        give_now = pool / months_left
        priest = next((p for p in self.living(u) if p.occupation == "priest" and p.present(u)), None)
        # the priest gives to the hunger he knows of: households he has seen lately (met at work, at the mill, or
        # in church when they come to pray), not to every empty store in the village
        seen = self.state.setdefault("priest_seen", {})
        if priest is not None and self.work is not None:
            for q in getattr(self.work, "met", {}).get(priest.id, ()):
                if q in self.people:
                    seen[self.people[q].household] = [u, seen.get(self.people[q].household, [0, "start"])[1]]
        for p in self.living(u):
            if p.flags.get("at_church", -99) == u and p.household in self.houses:
                seen[p.household] = [u, p.flags.get("at_church#rec", "start")]
        window = a.get("seen_months", 3)
        needy = sorted((self.hattr(hid, "food"), hid) for hid, h in self.houses.items()
                       if self.members(hid) and h.hh.cls not in ("lord",) and self.hattr(hid, "food") < a.get("below", 0.5)
                       and (priest is None or u - seen.get(hid, [-99])[0] <= window))
        for food, hid in needy:
            if give_now < 1:
                break
            kg = round(min(give_now, mind.hh_need(self, hid) * self.pm), 1)
            head = self.head_of(hid) or self.members(hid)[0]
            rec = self.add_record(Record("", u, "economy", "everyday",
                                         f"{priest.name if priest else 'The priest'} gives {head.name}'s household "
                                         f"alms from the tithe: {kg / self.pm:.1f} months' food.",
                                         priest.id if priest else None, head.id,
                                         [self.state.get("alms_record", "start"), self.houses[hid]["cause"].get("food", "start")]
                                         + [x for x in (seen.get(hid, [0, None])[1],) if x and x != "start"],
                                         involved=[head.id] + ([priest.id] if priest else [])))
            self.adjust(hid, kg, "food", rec.id)
            self.houses[hid]["cause"]["food"] = rec.id
            if priest:
                self.cons.memory(head, "gratitude", priest.id, rec.id, 0.3, "alms in a hungry month")
            give_now -= kg
            self.state["alms_kg"] = round(self.state["alms_kg"] - kg, 1)

    def talk(self, u: int):
        """Word about people. Those who met this month at work, the mill or the church may pass on what they think
        of a third person (a thief, a violent man, a cheat, a generous one: pack [reputation]). The listener takes
        it as far as they trust the teller and less if they like the one spoken of; a telling can grow in the
        retelling. What is passed on is the teller's view, right or wrong, and the listener's view becomes their
        own memory (heard_<kind>), which their later choices read through rep.<kind>. The first time someone
        hears a thing of someone it is a record, citing where the teller's view came from."""
        R = self.pack.get("reputation", {})
        k = self.pack.get("talk", {})
        met = getattr(self.work, "met", {}) if self.work is not None else {}
        if not R or not met:
            return
        for pid in sorted(met):
            p = self.people.get(pid)
            if p is None or not p.present(u) or p.age(u) < 14:
                continue
            views = []                         # (strength, kind, about, memory)
            for kind in sorted(R):
                for about in sorted({m.about for m in p.memories if m.about}):
                    st, m = mind.reputation(self.pack, p, about, kind)
                    if st >= k.get("min_view", 0.25) and m is not None:   # some things are more worth telling
                        views.append((st * R[kind].get("talk", 1.0), kind, about, m, st))
            if not views:
                continue
            _, kind, about, src, st = max(views, key=lambda x: (x[0], x[2]))
            for qid in sorted(met[pid]):
                q = self.people.get(qid)
                if q is None or q.id == about or q.age(u) < 14 or not q.present(u):
                    continue
                if self.roll("talk", p.id, q.id, about, u) >= k.get("chance", 0.15) * (0.5 + p.persona["social"]):
                    continue
                trust = self.rel(q.id, p.id).get("trust", 0.0)
                liking = self.rel(q.id, about)["affection"] if about in self.people else 0.0
                take = max(0.0, min(1.0, k.get("base_belief", 0.4) + trust - 0.5 * max(0.0, liking)))
                grow = 1.0 + (k.get("grow", 0.3) if self.roll("grow", p.id, q.id, about, u) < k.get("grow_chance", 0.2) else 0.0)
                w = round(min(1.0, st * take * grow), 3)
                if w < 0.1:
                    continue
                # how q takes it: as said, half heard (another kind), or of the wrong one of that household (rumour.py)
                hkind, habout, change = self.rumour.distort(p, q, kind, about, u)
                if change == "as heard" and grow > 1:
                    change = "grown"
                if hkind not in R:
                    hkind = kind
                had, _ = mind.reputation(self.pack, q, habout, hkind)
                rid = src.record
                if (had < 0.1 and w >= k.get("record_from", 0.25)) or change in ("half heard", "mixed up"):
                    subj = self.people[about].name if about in self.people else "someone"
                    text = f"{p.name} tells {q.name} that {subj} is {R[kind].get('word', kind)}"
                    if change == "grown":
                        text += ", and makes more of it than there was."
                    elif change == "half heard":
                        text += f"; {q.name} half hears it, and takes {subj} for {R[hkind].get('word', hkind)}."
                    elif change == "mixed up":
                        text += f"; {q.name} mistakes who is meant, and takes it of {self.people[habout].name}."
                    else:
                        text += "."
                    rec = self.add_record(Record("", u, "life", "relationships", text,
                                                 p.id, q.id, [src.record] if src.record else ["start"],
                                                 involved=[p.id, q.id] + [x for x in dict.fromkeys((about, habout))
                                                                          if x in self.people]))
                    rid = rec.id
                self.cons.memory(q, "heard_" + hkind, habout, rid, w, f"{p.name} says {hkind}",
                                 true=change not in ("half heard", "mixed up"))
                self.rumour.tell(u, p, q, kind, about, hkind, habout, change, src.record, rid)

    def notice(self, u: int):
        """What people see of each other when they meet: someone at prayer (they were at church this month), and
        after harvest a full barn (a household with more than a year's food and `plenty_months` to spare). Each is
        the observer's own memory, read through their reputation views (pack [reputation]); nothing is known of a
        household that no one met."""
        k = self.pack.get("notice", {})
        met = getattr(self.work, "met", {}) if self.work is not None else {}
        if not k or not met:
            return
        mo = ym(u)[1]
        for pid in sorted(met):
            p = self.people.get(pid)
            if p is None or not p.present(u) or p.age(u) < 14:
                continue
            for qid in sorted(met[pid]):
                q = self.people.get(qid)
                if q is None or q.age(u) < 14 or q.id == p.id:
                    continue
                # working beside someone who has grown skilled at the work: seen, and remembered (a good hand)
                if u - p.counters.get(f"saw_work:{q.id}", -99) >= 12:
                    grown = [t for t in q.techniques.values() if t.get("record") and t["record"] != "start"
                             and t["proficiency"] >= k.get("good_hand", 0.6)]
                    if grown:
                        p.counters[f"saw_work:{q.id}"] = u
                        t = max(grown, key=lambda x: x["proficiency"])
                        if not mind.recall(p, "good_work", q.id):
                            self.cons.memory(p, "good_work", q.id, t["record"], round(0.3 * t["proficiency"], 2),
                                             f"saw how well {q.name} works")
                if q.flags.get("at_church", -99) == u and not mind.recall(p, "saw_at_prayer", q.id):
                    self.cons.memory(p, "saw_at_prayer", q.id, q.flags.get("at_church#rec", "start"), 0.4,
                                     f"saw {q.name} at prayer")
                if mo >= k.get("plenty_from", 10) and q.household in self.houses and self.head_of(q.household) is q:
                    spare = self.hattr(q.household, "surplus")
                    if spare >= k.get("plenty_months", 6) and \
                            u - p.counters.get(f"saw_plenty:{q.id}", -99) >= 12:
                        p.counters[f"saw_plenty:{q.id}"] = u
                        self.cons.memory(p, "saw_plenty", q.id, self.houses[q.household]["cause"].get("food", "start"),
                                         round(min(0.5, spare / 24), 2), f"saw {q.name}'s full barn")

    def views(self, observers, kinds) -> dict:
        """Each observer's view (mind.reputation, read for many people at once): {(about, kind): [(strength,
        memory), ...]} over every observer who holds one."""
        R = self.pack.get("reputation", {})
        own = {}
        for kind in kinds:
            for mk in R.get(kind, {}).get("own", ()):
                own.setdefault(mk, []).append(kind)
            own.setdefault("heard_" + kind, []).append(kind)
            own.setdefault("name_" + kind, []).append(kind)
        out: dict = {}
        for p in observers:
            best: dict = {}
            for m in p.memories:
                if m.about is None or m.kind not in own:
                    continue
                for kind in own[m.kind]:
                    w = m.weight * (R[kind].get("hearsay", 0.7) if m.kind in ("heard_" + kind, "name_" + kind) else 1.0)
                    if w > best.get((m.about, kind), (0.0, None))[0]:
                        best[(m.about, kind)] = (min(1.0, w), m)
            for key, val in best.items():
                out.setdefault(key, []).append((val[0], val[1], p.id))
        return out

    def names(self, u: int):
        """A name in the village. Each neighbour's view of someone is their own (what they saw, or were told);
        when enough of the adults hold the same view, it has become a name the village knows them by, and that is
        recorded, citing the memories it rests on. When too few still hold it, the name fades. No score is raised:
        a name is only many people, each on their own grounds, thinking the same (pack [names])."""
        from .resolver import pron
        k = self.pack.get("names")
        if not k or ym(u)[1] != k.get("month", 12):
            return
        adults = [p for p in sorted(self.living(u), key=lambda q: q.id) if p.present(u) and p.age(u) >= 16]
        need = max(k.get("min", 4), k.get("share", 0.2) * len(adults))
        held = k.get("held", 0.3)
        V = self.views(adults, k["kinds"])
        R = self.pack["reputation"]
        for q in adults:
            for kind in k["kinds"]:
                vs = sorted((x for x in V.get((q.id, kind), []) if x[0] >= held and x[2] != q.id), key=lambda x: (-x[0], x[2]))
                key = f"name:{kind}"
                if len(vs) >= need and not q.flags.get(key):
                    why = list(dict.fromkeys(m.record for _, m, _ in vs if m.record and m.record != "start"))[:3]
                    rec = self.add_record(Record("", u, "local", "relationships", f"{q.name} has a name in the village: "
                                                 f"{len(vs)} of the neighbours think {pron(q, 'him')} {R[kind]['word']}.",
                                                 None, q.id, why or ["start"], involved=[q.id]))
                    for c in why:
                        rec.cause_types[c] = "informational"
                    q.flags[key], q.flags[key + "#rec"] = u, rec.id
                    lord = self.people.get(self.state.get("lord", ""))
                    if lord is not None and lord.alive(u) and lord.id != q.id:   # what the village says reaches the hall
                        self.cons.memory(lord, "name_" + kind, q.id, rec.id, k.get("lord_hears", 0.6),
                                         f"the village says {q.name} is {R[kind]['word']}")
                elif q.flags.get(key) and len(vs) >= need / 2:
                    # a standing name keeps being said: a lord who has not heard it (new to the manor, or it has
                    # slipped his mind) hears it again
                    lord = self.people.get(self.state.get("lord", ""))
                    if lord is not None and lord.alive(u) and lord.id != q.id and \
                            mind.reputation(self.pack, lord, q.id, kind)[0] < 0.5 * k.get("lord_hears", 0.6) * R[kind].get("hearsay", 0.7):
                        self.cons.memory(lord, "name_" + kind, q.id, q.flags.get(key + "#rec", "start"),
                                         k.get("lord_hears", 0.6), f"the village says {q.name} is {R[kind]['word']}")
                elif q.flags.get(key) and len(vs) < need / 2:
                    rec = self.add_record(Record("", u, "local", "relationships", f"Few now think {q.name} "
                                                 f"{R[kind]['word']}; the name has faded.", None, q.id,
                                                 [q.flags.get(key + "#rec", "start")], involved=[q.id]))
                    q.flags.pop(key, None)
                    q.flags[key + "#rec"] = rec.id

    def tell_newcomer(self, p, u: int, rid: str):
        """A newcomer hears, soon enough, what the village says of its people: its names (hearsay, discounted)."""
        k = self.pack.get("names")
        if not k:
            return
        for q in sorted(self.living(u), key=lambda x: x.id):
            for kind in k["kinds"]:
                if q.id != p.id and q.flags.get(f"name:{kind}"):
                    # a name spoken of at market has reached them before they came, and is held more firmly
                    far = q.flags.get(f"renown:{kind}#rec")
                    self.cons.memory(p, "name_" + kind, q.id, far or q.flags.get(f"name:{kind}#rec", rid),
                                     self.pack.get("abroad", {}).get("renown_hears", 0.7) if far else k.get("newcomer_hears", 0.5),
                                     f"the village says {q.name} is {self.pack['reputation'][kind]['word']}")

    def reeve(self) -> object:
        p = self.people.get(self.state.get("reeve") or "")
        return p if p is not None and p.alive(self.now) and p.present(self.now) and not p.away else None

    def choose_reeve(self, u: int):
        """At Michaelmas, a manor with no reeve has one chosen: the lord picks the man he thinks best (his own
        view of each: pack [reeve] weigh, read through rep.<kind>; never the truth), and that man decides whether
        to take it on (situation offered_reeve). A reeve's own labour service is remitted while he serves."""
        from . import resolver
        k = self.pack.get("reeve")
        lord = self.people.get(self.state.get("lord", ""))
        if not k or lord is None or not lord.alive(u) or self.reeve() is not None:
            return
        for score, p, why in self.reeve_candidates(u)[: k.get("tries", 2)]:
            sit = self.work._situation("offered_reeve", p, lord, why[:3])
            if sit is None:
                continue
            resolver.resolve(self, sit, u)
            if self.state.get("reeve") == p.id:
                return

    def reeve_candidates(self, u: int) -> list:
        """The heads the lord would ask, best first, each with the records his view of them rests on."""
        k = self.pack["reeve"]
        lord = self.people[self.state["lord"]]
        cands = []
        for hid in sorted(self.houses):
            p = self.head_of(hid)
            if p is None or hid == self.state.get("lord_house") or not p.present(u) or p.away or p.sex != "m" \
                    or not (k["age"][0] <= p.age(u) <= k["age"][1]) or p.occupation in k["not"] \
                    or u - p.flags.get("declined_reeve", -10 ** 6) < k.get("ask_again", 60):
                continue
            score, why = k.get("standing", 1.0) * p.standing, []
            for kind, w in k["weigh"].items():
                st, m = mind.reputation(self.pack, lord, p.id, kind)
                score += w * st
                if m is not None and w * st > 0.1 and m.record != "start":
                    why.append(m.record)
            if p.flags.get("risen") and p.flags.get("risen#rec"):    # bought land of the lord himself: he knows
                score += k.get("risen", 0.5)
                why.append(p.flags["risen#rec"])
            if p.flags.get("former_reeve") and mind.reputation(self.pack, lord, p.id, "cheat")[0] < 0.2:
                score += k.get("former", 0.3)                         # served before, and gave no cause for complaint
                why.append(p.flags["former_reeve#rec"])
            score += 0.3 * self.rel(lord.id, p.id)["affection"] + 0.05 * self.roll("reeve", u, p.id)
            cands.append((score, p, why))
        return sorted(cands, key=lambda x: (-x[0], x[1].id))

    def accidents(self, u: int):
        """Farm work hurts people: a fall from a rick, an ox's kick, a sickle in the leg. A chance a month for each
        working adult, weighted by how much field work the month holds (pack [work] field_season), and the
        hurt keep them from work until they mend (wounded). Pack [accident]; the rate is a model value."""
        k = self.pack.get("accident", {})
        if not k:
            return
        season = self.pack["work"]["field_season"]
        mo = ym(u)[1]
        share = season[mo - 1] / (sum(season) / 12)
        how = k.get("how", {})
        for p in sorted(self.living(u), key=lambda q: q.id):
            if not (14 <= p.age(u) <= 60) or not p.present(u) or p.away or self.cons.has("wounded", p.id) \
                    or p.occupation in ("lord", "knight", "thegn", "priest") or p.role == "lord":
                continue
            if self.roll("accident", p.id, u) >= k.get("per_year", 0.02) / 12 * share:
                continue
            what = how.get(str(mo), "is hurt in a fall")
            rec = self.add_record(Record("", u, "life", "health", f"{p.name} {what}, and cannot work for a while.",
                                         p.id, None, ["roll:accident"], involved=[p.id]))
            self.cons.person(p, "health", -k.get("health", 0.5), rec.id, lo=0.2)
            self.cons.open("wounded", p.id, rec.id, rec.text[:80])
            self.cons.memory(p, "fear", None, rec.id, 0.2, rec.text)

    def signs(self, u: int):
        """What a hidden affair lets others see. The truth leaves signs, and only the signs reach anyone's mind:
        a husband or wife may notice absences (less often if the one hiding it is good at hiding things), and
        someone who met both lovers this month may have seen them together. Signs are also seen where there is
        nothing: a spouse with little trust may read absences into an ordinary month, and two married people who
        are fond of each other may be seen together. The suspicion and gossip situations read these memories
        (mem.absences, mem.saw_together), never the secret, so a suspicion can be wrong and a real affair can go
        unnoticed. Pack [signs]."""
        k = self.pack.get("signs", {})
        if not k:
            return
        met = getattr(self.work, "met", {}) if self.work is not None else {}
        for p in sorted(self.people.values(), key=lambda x: x.id):
            if not p.present(u) or p.age(u) < 14:
                continue
            s_ = p.secrets.get("affair")
            sp = self.people.get(p.spouse) if p.spouse else None
            home = sp is not None and sp.present(u)
            hide = 1.2 - p.skills.get("intrigue", 0.5)
            q = self.people.get(s_.get("with")) if s_ else None
            if q is not None and q.present(u):
                rid = s_.get("record") or "start"
                if home and self.roll("absence", sp.id, p.id, u) < k.get("spouse_chance", 0.06) * hide:
                    self.cons.memory(sp, "absences", p.id, rid, 0.5, f"{p.name} is often away and will not say where")
                for wid in sorted(set(met.get(p.id, ())) & set(met.get(q.id, ()))):
                    w = self.people.get(wid)
                    if w is None or wid in (p.id, q.id) or w.age(u) < 12:
                        continue
                    if self.roll("seen", wid, p.id, q.id, u) < k.get("seen_chance", 0.08) * hide:
                        self.cons.memory(w, "saw_together", p.id, rid, 0.5, f"saw {p.name} with {q.name}")
                        self.cons.memory(w, "saw_together", q.id, rid, 0.5, f"saw {q.name} with {p.name}")
            elif home:                                     # nothing to see, but a doubting spouse may see it
                doubt = max(0.0, 0.5 - self.rel(sp.id, p.id).get("trust", 0.5))
                if self.roll("absence_wrong", sp.id, p.id, u) < k.get("wrong_spouse", 0.01) * doubt:
                    self.cons.memory(sp, "absences", p.id, "start", 0.4, f"{p.name} seems often away")
            if home and q is None and p.id in met:         # two fond married people, seen together by someone
                for oid in sorted(met[p.id]):
                    o = self.people.get(oid)
                    if o is None or o.id == p.spouse or o.sex == p.sex or not o.spouse or oid < p.id:
                        continue
                    if self.rel(p.id, o.id)["affection"] < k.get("fond", 0.4):
                        continue
                    for wid in sorted(set(met.get(p.id, ())) & set(met.get(oid, ())) - {p.id, oid}):
                        w = self.people.get(wid)
                        if w and w.age(u) >= 12 and self.roll("seen_wrong", wid, p.id, oid, u) < k.get("wrong_seen", 0.01):
                            self.cons.memory(w, "saw_together", p.id, "start", 0.4, f"saw {p.name} with {o.name}")
                            self.cons.memory(w, "saw_together", o.id, "start", 0.4, f"saw {o.name} with {p.name}")

    def battle_outcome(self, w: dict, u: int):
        """Military service, outcome to persistence, on the shared activity contract (`activity.py`).

        What is military here: who dies, is hurt or runs (the engine's outcome for the cohort, shared out by
        courage and skill), the pack's `[battle]` directions and reward rule. Everything else is the common
        vocabulary: each man's outcome record, conditions (wounded until healed; maimed for good), memories,
        relationships with the men beside him, standing, skill, personality drift by his own amount,
        availability (home again), resources (a reward) and news (the families of the dead)."""
        C = self.cons
        went = [pid for pid, wid in sorted(self.levied.items()) if wid == w["id"]]
        bt = self.pack.get("battle", {})
        lord = self.people.get(self.state.get("lord", ""))
        routed = bool((w.get("cohort") or {}).get("routed"))
        fate = self.cohorts.setdefault(w["id"], {"cohorts": [], "summoned": []}).setdefault("fate", {})
        survivors, dead = [], []
        for pid in went:
            p = self.people[pid]
            del self.levied[pid]
            if not p.alive(u):
                continue
            inst = C.instances.get(p.flags.pop("levy#inst", ""), None)
            sent_by = p.flags.pop("levy#rec", None) or w["record"]
            r = self.roll("battle", pid, w["id"])
            mod = 1 + 0.6 * (p.persona["courage"] - 0.5) - 0.6 * (p.skills["martial"] - 0.5)
            coh = w.get("cohort")
            if coh and coh["present"]:            # the engine's outcome for this cohort, shared out among its men
                risk = coh["killed"] / coh["present"] * mod
                hurt = coh["wounded"] / coh["present"]
                fled = coh["fled"] / coh["present"]
            else:
                risk, hurt, fled = w.get("loss", 0.2) * mod, 0.25, 0.0
            was_retinue = p.flags.pop("was_retinue", None)
            if r < risk:
                d = self.add_record(Record("", u, "life", "military", f"{p.name} falls in the fighting ({w['short']}).",
                                           pid, cause=[w["record"], sent_by], involved=[pid]))
                self.die(p, u, f"in battle ({w['short']})", d)
                fate[pid] = "killed"
                dead.append((p, d))
                if inst:
                    C.stage(inst, "outcome", d.id, "killed")
                continue
            lasting = False
            if r < risk + hurt:
                fate[pid] = "wounded"
                lasting = self.roll("maimed", pid, w["id"]) < bt.get("maimed_share", 0.35)
                text = (f"{p.name} comes home from {w['short']} wounded"
                        + (", and the wound never heals well." if lasting else "."))
                standing, pride = 0.06, 0.4
            elif r < risk + hurt + fled:
                fate[pid] = "fled"
                text = f"{p.name} comes home from {w['short']}; he ran when the line broke."
                standing, pride = -0.08, 0.0
            else:
                fate[pid] = "came home"
                text = f"{p.name} comes home from {w['short']} unhurt."
                standing, pride = 0.04, 0.3
            rec = self.add_record(Record("", u, "life", "military", text, pid, cause=[w["record"], sent_by],
                                         involved=[pid]))
            if inst:
                C.stage(inst, "outcome", rec.id, fate[pid])
            C.availability(p, "retinue" if was_retinue else None, rec.id)
            C.flag(p, "veteran", p.flags.get("veteran", 0) + 1, rec.id)
            p.flags["veteran_of"] = w["short"]
            C.person(p, "martial", 0.04, rec.id)
            if fate[pid] == "wounded":
                C.person(p, "health", -0.4, rec.id, lo=0.25)
                C.open("wounded", pid, rec.id, f"wounded at {w['short']}")
                if lasting:
                    C.open("maimed", pid, rec.id, f"an old wound from {w['short']}")
                    C.flag(p, "maimed", 1, rec.id)
                    C.person(p, "martial", -0.15, rec.id)
            C.person(p, "standing", standing, rec.id)
            C.person(p, "stress", 0.15 * (1 - p.persona["courage"]), rec.id)
            C.news(p, w, "eyewitness", rec.id)
            C.memory(p, "fear", "battle", rec.id, 0.3 + 0.4 * (1 - p.persona["courage"]), f"the fighting at {w['short']}")
            if fate[pid] == "fled":
                C.memory(p, "shame", "battle", rec.id, 0.4, f"running from {w['short']}")
            elif pride:
                C.memory(p, "pride", "battle", rec.id, pride, f"standing in the line at {w['short']}")
            changed = C.drift(p, bt.get("drift", {}).get(fate[pid].replace(" ", "_"), {}), ("battle", w["id"]), rec.id)
            if lasting:
                changed += C.drift(p, bt.get("drift", {}).get("maimed", {}), ("maimed", w["id"]), rec.id)
            rec.outcome = ", ".join(changed)
            self.reward(p, w, u, rec, bt.get("reward", {}), fate[pid], routed, lord)
            survivors.append((p, rec, inst))
        for p, rec, _ in survivors:               # recovery: men who stood together
            for q, _, _ in survivors:
                if q.id == p.id:
                    continue
                if p.id < q.id:
                    C.relationship(p.id, q.id, "affection", 0.15, rec.id)
                    C.relationship(p.id, q.id, "trust", 0.15, rec.id)
                C.memory(p, "comrade", q.id, rec.id, 0.4, f"{q.name} at {w['short']}")
            for q, d in dead:
                C.memory(p, "grief", q.id, d.id, 0.3, f"seeing {q.name} fall at {w['short']}")
            if dead:
                C.drift(p, bt.get("drift", {}).get("lost_comrade", {}), ("lost", w["id"]), rec.id)
        if dead:                                  # recovery: the survivors (or the news) bring it home
            told = [p.id for p, _, _ in survivors]
            names = [q.name for q, _ in dead]
            fallen = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            h = self.add_record(Record("", u, "life", "family", f"Word comes home that {fallen} fell at {w['short']}"
                                       + (f", brought by {', '.join(self.people[t].name for t in told)}." if told else "."),
                                       told[0] if told else None, None, cause=[d.id for _, d in dead],
                                       involved=[q.id for q, _ in dead] + told))
            for q, d in dead:
                for p in self.living(u):
                    r = self.rel(q.id, p.id)
                    close = p.spouse == q.id or q.id in p.children or p.id in q.children
                    if r["affection"] >= 0.4 or close:
                        wgt = 0.3 * r["affection"] + (0.3 if close else 0)
                        C.person(p, "stress", wgt, h.id)
                        C.memory(p, "grief", q.id, h.id, wgt + 0.2, f"the death of {q.name} at {w['short']}")
        for p, rec, inst in survivors:            # persistence: what stays is in conditions, memories, flags
            if inst:
                C.stage(inst, "persistence", rec.id)
        for p in self.living(u):                  # a summons nobody answered in time lapses with the battle
            if p.flags.get("summons") == w["id"] and "summoned" in p.flags:
                p.flags.pop("summoned", None)

    def reward(self, p: Person, w: dict, u: int, rec: Record, rule: dict, fate: str, routed: bool, lord):
        """A man who did well may be noticed: the lord gives him silver, and now and then takes him as his own man.
        Whether he did well is his skill and nerve plus luck; a beaten army hands out fewer rewards."""
        C = self.cons
        if not rule or fate not in ("came home", "wounded"):
            return
        chance = rule.get("base", 0.08) + rule.get("martial", 0.3) * (p.skills["martial"] - 0.5) \
            + rule.get("courage", 0.2) * (p.persona["courage"] - 0.5)
        if routed:
            chance *= rule.get("routed", 0.4)
        if self.roll("distinguished", p.id, w["id"]) >= chance:
            return
        gift = rule.get("silver_pm", 6.0)
        if lord and lord.present(u) and lord.id != p.id:
            text = f"{lord.name} rewards {p.name} for how he bore himself at {w['short']}"
            r = self.add_record(Record("", u, "life", "military", text + ".", lord.id, p.id, cause=[rec.id],
                                       involved=[lord.id, p.id]))
            take = min(gift, max(0.0, self.houses[lord.household]["silver"]))
            if take > 0 and lord.household != p.household:
                C.resource(lord.household, "goods", -take * self.pm, r.id)      # silver, counted as goods
                C.resource(p.household, "goods", take * self.pm, r.id)
            C.relationship(p.id, lord.id, "trust", 0.2, r.id)
            C.relationship(p.id, lord.id, "affection", 0.15, r.id)
            C.memory(p, "gratitude", lord.id, r.id, 0.5, text)
        else:
            r = self.add_record(Record("", u, "life", "military", f"{p.name} comes home with a share of the spoils "
                                       f"of {w['short']}.", p.id, cause=[rec.id], involved=[p.id]))
            C.resource(p.household, "goods", gift * 0.5 * self.pm, r.id)
        C.person(p, "standing", rule.get("standing", 0.1), r.id)
        C.flag(p, "distinguished", p.flags.get("distinguished", 0) + 1, r.id)
        changed = C.drift(p, rule.get("drift", {}), ("reward", w["id"]), r.id)
        if lord and lord.present(u) and lord.id != p.id and not p.flags.get("lords_man") and \
                p.skills["martial"] >= rule.get("promote_martial", 0.6) and \
                self.roll("promote", p.id, w["id"]) < rule.get("promote", 0.35):
            pr = self.add_record(Record("", u, "life", "military", f"{lord.name} takes {p.name} as his own man: "
                                        "he will ride with the lord and stand near him when the fyrd is called.",
                                        lord.id, p.id, cause=[r.id], involved=[lord.id, p.id]))
            C.flag(p, "lords_man", u, pr.id)
            C.person(p, "standing", rule.get("standing", 0.1), pr.id)
            changed += C.drift(p, rule.get("promote_drift", {}), ("promote", w["id"]), pr.id)
        r.outcome = ", ".join(changed)

    # ---- life and death

    def die(self, p: Person, u: int, cause: str, rec: Record | None):
        if p.died is not None:
            return
        was_home = p.present(u)                    # read before the death is set (else no one ever inherits)
        was_head = was_home and p.household in self.houses and bool(self.attr(p, "is_head", u))
        p.died, p.death_cause = u, cause
        if rec is not None:
            p.flags["died#rec"] = rec.id
        if rec is not None and self.work is not None and p.age(u) >= 12:
            self.work.absent[p.household].add(rec.id)      # the household's work this year is short of them
        if p.household in self.houses and p.id in self.houses[p.household].hh.people:
            self.econ.apply({"kind": "death", "household": p.household, "person": p.id, "worker": p.age(u) >= 14,
                             "record": rec.id if rec else "", **({"cause": rec.id} if rec else {})})
        if rec is not None and p.id not in rec.involved:
            rec.involved.append(p.id)
        if self.state.get("lord") == p.id:
            self.succeed_lord(p, u, rec)
        sons = sorted((self.people[c] for c in p.children if self.people[c].present(u) and self.people[c].sex == "m"
                       and self.people[c].age(u) >= 16 and self.people[c].household == p.household), key=lambda c: c.born)
        if len(sons) >= 2 and was_home and self.houses[p.household]["land"] >= self.pack["economy"]["inherit_min_acres"]:
            sons[0].flags["inheritance"] = u
            sons[0].flags["inheritance#rec"] = rec.id if rec else "start"
        if was_head:
            self.settle_holding(p, u, rec)
        if p.away not in (None, "retinue"):
            return                                  # the village hears later, if at all
        for q in self.living(u):
            r = self.rel(p.id, q.id)
            if r["affection"] >= 0.4 or q.spouse == p.id or p.id in q.children:
                w = 0.3 * r["affection"] + (0.3 if q.spouse == p.id or p.id in q.children else 0)
                q.stress = round(clamp(q.stress + w), 2)
                self.cons.memory(q, "grief", p.id, rec.id if rec else "", w + 0.2, f"the death of {p.name}")
                if rec is not None and q.spouse == p.id:
                    q.flags["widowed#rec"] = rec.id
                    self.cons.life(q, "widowed", rec.id, (p.id,))
                elif rec is not None and p.id in q.children:
                    self.cons.life(q, "lost_child", rec.id, (p.id,))

    def vacate(self, acres: float, rid: str):
        """A holding has gone back to the lord with no one to hold it: the manor's books list it as vacant."""
        self.state.setdefault("vacant", []).append([round(float(acres), 1), rid])

    def let_land(self, hid: str, acres: float, rid: str) -> float:
        """Demesne land let to a household (logged with the record that let it). Returns the acres let."""
        take = round(min(float(acres), self.settlement.demesne_acres), 1)
        if take <= 0:
            return 0.0
        self.settlement.demesne_acres -= take
        self.houses[hid].hh.land_acres += take
        self.econ.log.append({"kind": "village", "what": "land", "household": hid, "acres": take, "from": "demesne",
                              "record": rid})
        left = take
        for v in self.state.get("vacant", []):        # oldest vacancies are filled first
            d = min(v[0], left)
            v[0], left = round(v[0] - d, 1), left - d
        self.state["vacant"] = [v for v in self.state.get("vacant", []) if v[0] >= 0.5]
        return take

    def lord_view(self, p, kinds) -> tuple:
        """What the lord thinks of p, of the worst of `kinds` (poacher, thief...): his own memories and what he has
        been told (mind.reputation), never the truth. Returns (strength, memory or None)."""
        lord = self.people.get(self.state.get("lord", ""))
        best = (0.0, None)
        if lord is None:
            return best
        for kind in kinds:
            st, m = mind.reputation(self.pack, lord, p.id, kind)
            if st > best[0]:
                best = (st, m)
        return best

    def pass_over(self, p, why, u: int):
        """The reeve passes p over for a holding because of what the lord thinks of him; p knows why, and resents it."""
        if why is None or p.flags.get("passed_over") == u:
            return
        kind = next((k for k, spec in self.pack.get("reputation", {}).items() if why.kind in spec.get("own", ())
                     or why.kind == "heard_" + k), why.kind)
        word = self.pack.get("reputation", {}).get(kind, {}).get("word", kind)
        rec = self.add_record(Record("", u, "economy", "lordship", f"The reeve passes over {p.name} for the vacant "
                                     f"holding: the lord thinks {p.name} {word}.", None, p.id, [why.record]))
        rec.cause_types[why.record] = "informational"
        p.flags["passed_over"], p.flags["passed_over#rec"] = u, rec.id
        lord = self.people.get(self.state.get("lord", ""))
        if lord is not None:
            self.cons.memory(p, "grievance", lord.id, rec.id, 0.3, f"passed over for a holding by {lord.name}'s reeve")

    def relet(self, u: int):
        """Michaelmas: by the custom of the manor the lord's reeve lets a holding that has fallen vacant rather
        than leave it to the demesne. It is offered in turn to a few landless villagers (each decides on their own
        circumstances: pack situation vacant_holding); if none takes it, a tenant from elsewhere may come for it.
        What the reeve does is the manor's custom resolving, not anyone's private choice."""
        rl = self.pack.get("relet")
        if not rl or not self.state.get("lord"):
            return

        def landless(p):
            if not p.present(u) or p.away or p.age(u) < rl["age"][0] or p.age(u) > rl["age"][1]:
                return False
            if p.role == "lord" or p.household == self.state.get("lord_house") or p.occupation in rl["not"]:
                return False
            if p.household not in self.houses or self.houses[p.household]["land"] >= rl["landless_below"]:
                return False
            if u - p.flags.get("refused_holding", -10 ** 6) < rl["ask_again"]:
                return False                          # the reeve does not ask again so soon
            head = self.head_of(p.household)
            if head is not None and head.id == p.id:
                return True
            return p.sex == "m" and (p.spouse is not None or p.age(u) >= 20)

        asked = set()
        for k in range(rl["per_year"]):
            vac = self.state.get("vacant", [])
            acres = round(min(sum(v[0] for v in vac), rl["holding_acres"], self.settlement.demesne_acres), 1)
            if acres < rl["let_min"]:
                return
            pool = []
            for q in sorted((p for p in self.living(u) if p.id not in asked and landless(p)),
                            key=lambda q: self.roll("relet", u, k, q.id)):
                if len(pool) >= rl["tries"]:
                    break
                st, why = self.lord_view(q, rl.get("distrust", ()))
                if st >= rl.get("distrust_at", 1.1):
                    self.pass_over(q, why, u)
                    asked.add(q.id)
                    continue
                pool.append(q)
            tenant = self.roll("relet_tenant", u, k) < rl["tenant_chance"]
            if not pool and not tenant:
                return
            rec = self.add_record(Record("", u, "economy", "lordship", f"The reeve offers a vacant holding of {acres:g} "
                                         "acres for rent and the lord's work.", cause=[v[1] for v in vac][:4]))
            self.state["holding_offer"] = {"acres": acres, "record": rec.id, "taken": 0.0}
            for p in pool:
                asked.add(p.id)
                sit = self.work._situation("vacant_holding", p, None, [rec.id]) if self.work is not None else None
                if sit is not None:
                    resolver.resolve(self, sit, u)
                if self.state["holding_offer"]["taken"]:
                    break
                p.flags["refused_holding"] = u
            if not self.state["holding_offer"]["taken"]:
                if not tenant:
                    self.state.pop("holding_offer", None)
                    return
                r2 = self.add_record(Record("", u, "economy", "lordship", "No one in the village takes the holding; "
                                            "a tenant comes from elsewhere for it.", cause=[rec.id]))
                p = resolver.incomer(self, "tenant", u, r2, None)
                self.let_land(p.household, acres, r2.id)
                p.flags["took_holding"] = u
                p.flags["took_holding#rec"] = r2.id
                if self.roll("relet_wife", u, k) < rl["tenant_wife"]:
                    resolver.incomer(self, "spouse", u, r2, p)
            self.state.pop("holding_offer", None)

    def settle_holding(self, p: Person, u: int, rec: Record | None):
        """A head has died. If a grown member is still at home (a widow, a son) the holding stays with them: the
        widow's claim. If no one grown is left, the holding goes with an heir in another household of the village:
        sons first, then a daughter (and so her husband's household), so land follows marriages. The children
        still at home go with it. A second grown son elsewhere may dispute it (the inheritance situation). With no
        heir the land goes back to the lord. Every transfer cites the death, and the marriage that made the heir's
        household the one that inherits."""
        old = p.household
        if any(q.age(u) >= 14 for q in self.members(old)):
            return
        kids = [self.people[c] for c in p.children if self.people[c].present(u) and self.people[c].household != old
                and self.people[c].household in self.houses and self.people[c].age(u) >= 14]
        heirs = sorted(kids, key=lambda c: (c.sex != "m", c.born))
        h = self.houses[old]
        rid = rec.id if rec else "start"
        land, oxen = round(h.hh.land_acres, 1), round(h.hh.livestock, 1)
        minors = [q for q in self.members(old)]
        if not heirs:
            if land >= 1:
                r = self.add_record(Record("", u, "economy", "family", f"No one is left to hold {p.name}'s land; "
                                           f"{land:g} acres go back to the lord, and the croft stands empty.", p.id, None, [rid], involved=[p.id]))
                self.vacate(land, r.id)
                self.cons.act({"kind": "seize_land", "household": old, "acres": land, "note": "escheat"}, r.id)
            return
        heir = heirs[0]
        dst = heir.household
        why = [rid] + ([heir.flags["married#rec"]] if heir.flags.get("married#rec") else [])
        bits = []
        if land >= 1:
            bits.append(f"{land:g} acres")
        if oxen >= 1:
            bits.append(f"{oxen:g} oxen")
        r = self.add_record(Record("", u, "economy", "family", f"{heir.name} inherits {p.name}'s holding" + (f" ({', '.join(bits)})" if bits else "") + (f", and it goes into {self.head_of(dst).name}'s household"
                                   if self.head_of(dst) and self.head_of(dst).id != heir.id else "") + "."
                                   + (f" {', '.join(q.name for q in minors)} go with it." if minors else ""),
                                   heir.id, p.id, why, involved=[heir.id, p.id] + [q.id for q in minors]))
        if land > 0:
            self.cons.act({"kind": "seize_land", "household": old, "to": dst, "acres": land, "note": "inheritance"}, r.id)
        if oxen > 0:
            self.cons.act({"kind": "seize_livestock", "household": old, "to": dst, "head": oxen, "note": "inheritance"}, r.id)
        if h.hh.store_kg > 1:
            self.cons.act({"kind": "transfer", "from": old, "to": dst, "amount": round(h.hh.store_kg, 1),
                           "note": "inheritance"}, r.id)
        for q in minors:
            self.econ.move_person(q.id, old, dst)
            q.household = dst
        self.houses[dst]["cause"]["land"] = r.id
        rivals = [c for c in heirs[1:] if c.sex == "m" and c.age(u) >= 14]
        if heir.sex == "m" and rivals:
            heir.flags["inheritance"] = u
            heir.flags["inheritance#rec"] = r.id
        self.sync()

    def succeed_lord(self, p: Person, u: int, rec):
        heirs = [c for c in (self.people[x] for x in p.children) if c.present(u) and c.sex == "m" and c.age(u) >= 14]
        native = p.culture == "english"
        if heirs and not (native and self.world.get("foreign_king")):
            self.state["lord"] = heirs[0].id
            heirs[0].role, heirs[0].occupation = "lord", p.occupation
        else:
            self.state["lord"] = ""
            self.state["lord_vacant_since"] = u
            self.world["foreign_lord"] = 0

    def births(self, u: int):
        f = self.pack["fertility"]
        for m in sorted(self.living(u), key=lambda q: q.id):
            if m.sex != "f" or not (16 <= m.age(u) <= 44) or not self.attr(m, "married", u):
                continue
            if u - m.flags.get("last_birth", -10 ** 6) < f["gap_months"]:
                continue
            if self.roll("birth", m.id, u) >= f["monthly"] * (1.0 if m.age(u) < 35 else 0.5):
                continue
            father = self.people[m.spouse]
            n = sum(1 for c in m.children if father.id in self.people[c].parents) + 1
            pid = f"{m.id}+{father.id.split(':')[-1]}.{n}"
            sex = "m" if stable_rng(self.pack["pack"]["id"], "sex", pid).random() < 0.51 else "f"
            occ = father.occupation if father.occupation in ("thegn", "slave") else "child"
            c = self.add(pid, sex, u, occ, m.household, parents=(father.id, m.id), role="child", culture=father.culture)
            first = not any(self.people[x].alive(u) for x in m.children if x != c.id)
            m.flags["last_birth"] = u
            rec = self.add_record(Record("", u, "life", "family", f"{m.name} and {father.name} have a "
                                         f"{'son' if sex == 'm' else 'daughter'}, {c.name}.", m.id, father.id,
                                         [x for x in (m.flags.get("married#rec"),) if x] + ["roll:birth"],
                                         involved=[m.id, father.id, c.id]))
            if m.flags.get("married#rec"):                    # no marriage, no child: the birth depends on it
                rec.cause_types[m.flags["married#rec"]] = "social"
            m.flags["parent#rec"] = father.flags["parent#rec"] = rec.id     # the latest child: why they are parents now
            for q in self.members(m.household):
                if q.id != c.id:
                    self.rel(c.id, q.id)["affection"] = 0.6
            if first:
                self.cons.life(m, "parent", rec.id, (c.id,))
                self.cons.life(father, "parent", rec.id, (c.id,))
            if self.roll("childbed", m.id, u) < f["mother_dies"]:
                self.die(m, u, "in childbirth", rec)
                rec.text += f" {m.name} dies in childbirth."

    def mortality(self, u: int):
        m = self.pack["mortality"]
        for p in sorted((q for q in self.people.values() if q.alive(u)), key=lambda q: q.id):
            age = p.age(u)
            q = (m["infant"] if age < 1 else m["child"] if age < 5 else m["youth"] if age < 15 else m["adult"] if age < 45
                 else m["gompertz_a"] * math.exp(m["gompertz_b"] * (age - 45)))
            hungry = p.present(u) and self.hattr(p.household, "food") <= 0
            cold = p.present(u) and (age < 5 or age >= 60) and self.cons.has("cold", p.household)
            q *= (1 + 2.5 * (1 - p.health)) * (1 + m["hunger"] * hungry) * (1 + m["fever"] * (self.state.get("fever", 0) > 0))
            q *= 1 + m.get("cold", 0.0) * cold
            if self.roll("death", p.id, u) < 1 - (1 - min(q, 0.95)) ** (1 / 12):
                why = ("in infancy" if age < 1 and not cold else "of fever" if self.state.get("fever", 0) > 0 else
                       "of hunger" if hungry else "of the cold" if cold else "in infancy" if age < 1 else "of a childhood illness" if age < 12 else
                       "of old age" if age >= 60 else "of an illness")
                where = "" if p.present(u) else f" (away: {p.away})"
                cause = [self.houses[p.household]["cause"].get("food", "roll:mortality")] if hungry else \
                    [self.state.get("fever_record", "roll:mortality")] if why == "of fever" else \
                    [self.cons.current("cold", p.household).record] if why == "of the cold" else ["roll:mortality"]
                rec = self.add_record(Record("", u, "life", "everyday", f"{p.name} dies {why}, aged {int(age)}{where}.",
                                             p.id, cause=cause, involved=[p.id]))
                self.die(p, u, why, rec)
            elif p.present(u):
                p.health = round(min(1.0 - 0.2 * self.cons.has("maimed", p.id), p.health + 0.03), 2)
                if p.health >= 0.75 and self.cons.has("wounded", p.id):
                    self.cons.close("wounded", p.id, self.cons.current("wounded", p.id).record)
                p.stress = round(max(0.0, p.stress - 0.02), 2)

    # ---- economy

    def sync(self):
        """Who eats from each store: the household's people living in the village now. A son in the lord's
        retinue still lives in the village but eats at the lord's table, so he is no mouth at home."""
        for hid, h in self.houses.items():
            ids = [m.id for m in self.members(hid) if m.away != "retinue"]
            if ids != h.hh.people:
                h.hh.people = ids
                h.hh.members = float(len(ids))

    def economy(self, u: int):
        e, month = self.pack["economy"], ym(u)[1]
        self.sync()
        if self.market is not None:
            self.market.month(u)
        carrier.month(self, u)
        abroad.month(self, u)
        self.alms(u)
        for hid, h in sorted(self.houses.items()):
            ms = self.members(hid)
            if not ms:
                continue
            need = mind.hh_need(self, hid)
            have = max(0.0, h.food())
            if h.hh.cls == "slave":
                short = need if self.state.get("lord_short") else 0.0
            else:
                h.eaten += min(need, have)
                short = max(0.0, need - have)
            if short > 1e-6:
                for m in ms:
                    m.health = round(max(0.05, m.health - e["hunger_health"] * short / need), 2)
                if not h.get("hungry"):
                    h["hungry"] = u
                    rec = self.add_record(Record("", u, "economy", "everyday",
                                                 f"The household of {(self.head_of(hid) or ms[0]).name} runs out of food.",
                                                 cause=[h["cause"].get("food", "start")], involved=[m.id for m in ms]))
                    h["cause"]["food"] = rec.id
                    for m in ms:
                        if m.age(u) >= 14:
                            self.cons.life(m, "hunger", rec.id, (u,))
            else:
                h.pop("hungry", None)
        if month == e["harvest_month"]:
            self.michaelmas(u)
            self.relet(u)
            reeve.michaelmas(self, u)                   # the reeve's account; a term that has run ends
            self.choose_reeve(u)

    def michaelmas(self, u: int, quiet: bool = False):
        """The shared economy's harvest step: harvest, eating, tithe, rent and wages for the year, then its
        signals become village records that cite its fact ids."""
        y = ym(u)[0]
        need = S.param("grain_need_kg_per_person", self.pick)
        g_before = self.grain()
        for h in self.houses.values():                 # the layer takes a flat year's eating: give it what was eaten
            if h.hh.cls != "slave":
                h.hh.store_kg += h.hh.mouths() * need - h.eaten * self.pm
            h.eaten = 0.0
        dmg_rec = self.state.pop("damage_record", None)
        if self.work is not None and not quiet:
            self.work.before_harvest(u, y)
        alms_due = self.tithe_estimate(y) if not quiet else 0.0
        sigs = self.econ.step_harvest(y)
        self._step_delta += self.grain() - g_before
        q = self.econ.harvest_quality(y, self.settlement.region)
        self.state["harvest"] = q["mult"]
        self.state["harvest_at"], self.state["harvest#rec"] = u, q["id"]
        self.state["lord_short"] = 0
        hrec = None
        if not quiet:
            words = {"failure": "a failure", "poor": "poor", "normal": "fair", "good": "good"}
            hrec = self.add_record(Record("", u, "economy", "everyday", f"The harvest of {y} is {words.get(q['quality'], q['quality'])}"
                                          + (" (the fields were trampled by soldiers)" if dmg_rec else "") + ".",
                                          cause=[q["id"]] + ([dmg_rec] if dmg_rec else []), ref=q["id"]))
            self.state["harvest#rec"] = hrec.id
            if q["mult"] < 0.6:
                self.state["dearth"] = u
                self.state["dearth_record"] = hrec.id
        if self.work is not None and not quiet:     # the harvest depended on the work that went into it
            self.work.after_harvest(u, y, hrec.id if hrec else q["id"], sigs)
        if alms_due > 0 and hrec is not None:
            self.state["alms_kg"] = round(alms_due, 1)
            self.state["alms_record"] = hrec.id
        if self.market is not None and not quiet:   # how scarce grain is round the market this year
            self.market.after_harvest(u, y, sigs, hrec.id if hrec else None)
        lord = self.people.get(self.state.get("lord", ""))
        for g in sigs:
            h = self.houses.get(g.get("household", ""))
            ms = self.members(h.id) if h else []
            facts = [c["id"] for c in g.get("causes", []) if not c["id"].startswith("fact:harvest:")]
            cause = ([hrec.id] if hrec else [q["id"]]) + facts
            name = (self.head_of(h.id) or (ms[0] if ms else None)) if h else None
            if g["kind"] == "lord_income" and lord and lord.present(u) and g["amount"] > 0:
                # the layer sends the demesne's surplus to the holder; a resident lord keeps it in his own barn
                self.adjust(self.state["lord_house"], g["amount"], "food", hrec.id if hrec else q["id"])
            elif g["kind"] == "lord_short":
                self.state["lord_short"] = 1
                if not quiet:
                    self.add_record(Record("", u, "economy", "everyday", "The lord's barn runs short; the slaves go hungry.",
                                           cause=cause, ref=g["id"]))
            elif quiet or not name:
                continue
            elif g["kind"] == "shortage" and g["months_left"] < 9:
                short_hands = h["cause"].get("labour_year") == y and h["cause"].get("labour")
                lab = [c for f in g.get("causes", []) if f["id"].startswith("fact:labour") for c in f.get("causes", [])]
                cause = cause + [c for c in lab if c not in cause and c.startswith(("v:", "fact:", "roll:"))]
                r = self.add_record(Record("", u, "economy", "everyday",
                                           f"After the harvest, {name.name}'s household has food for about "
                                           f"{max(0, round(g['months_left']))} months.",
                                           cause=cause + ([short_hands] if short_hands else []), involved=[m.id for m in ms], ref=g["id"]))
                h["cause"]["food"] = r.id
            elif g["kind"] == "rent_unpaid":
                r = self.add_record(Record("", u, "economy", "politics",
                                           f"{name.name}'s household cannot pay all the rent at Michaelmas; "
                                           f"{g['amount'] / self.pm:.0f} months' food is owed to the lord.",
                                           cause=cause, involved=[m.id for m in ms], ref=g["id"]))
                self.ob_rec[f"{h.id}:arrears:{y}"] = r.id
                h["cause"]["food"] = r.id
        if self.world.get("foreign_lord") and not quiet:
            self.extra_dues(u, y, hrec)
        if not quiet:
            d = self.debts
            for hid, h in self.houses.items():
                self.house_history.setdefault(hid, []).append({
                    "year": y, "people": [m.id for m in self.members(hid)], "land": round(h["land"], 1),
                    "oxen": h["animals"], "food_months": round(h.food() / max(mind.hh_need(self, hid), 1e-9), 1)
                    if self.members(hid) else None, "goods_pm": round(h["silver"], 1),
                    "owes": round(sum(x["amount"] for (a, _), x in d.items() if a == hid), 1),
                    "owed": round(sum(x["amount"] for (_, c), x in d.items() if c == hid), 1),
                    "harvest_record": hrec.id})

    def extra_dues(self, u: int, y: int, hrec):
        """A foreign lord asks more than the old custom (pack: economy.foreign_rent, an assumption)."""
        f = self.pack["economy"]["foreign_rent"] - 1
        if f <= 0 or not self.state.get("lord"):
            return
        yld, fallow, render = (S.param(k, self.pick) for k in ("yield_kg_per_acre", "fallow_share", "render_share"))
        rec = self.add_record(Record("", u, "economy", "politics", "The new lord asks more than the old dues.",
                                     cause=[self.world.get("lord_record", "start"), hrec.id]))
        for hid, h in sorted(self.houses.items()):
            if h.hh.cls in ("slave", "lord") or not self.members(hid) or not h.hh.land_acres:
                continue
            due = h.hh.land_acres * (1 - fallow) * yld * render * f
            paid = min(due, max(0.0, h.hh.store_kg))
            if paid > 0:
                self.act({"kind": "transfer", "from": hid, "to": self.state["lord_house"], "amount": round(paid, 1),
                          "note": "extra dues"}, rec.id)
            if due - paid > 1:
                oid = f"{hid}:dues:{y}"
                h.hh.obligations.append(S.Obligation(self.state["lord_house"], "arrears", round(due - paid, 1), y + 1,
                                                     S.MICHAELMAS, id=oid, note="extra dues unpaid"))
                self.ob_rec[oid] = rec.id
            h["cause"]["food"] = rec.id

    # ---- lordship, travellers, returns

    def lordship(self, u: int):
        """After a foreign king, English thegns lose their land: a hazard per year, faster if the thegn is gone."""
        lp = self.pack["lordship"]
        if ym(u)[1] != 6:
            return
        if not self.state.get("lord"):                  # a vacancy: the king (or the earl) gives the manor to someone
            kind = "norman_lord" if self.world.get("foreign_king") else "english_lord"
            rec = self.add_record(Record("", u, "local", "politics", f"With no lord at {self.pack['pack']['place']['name']}, "
                                         "the manor is given to a newcomer.", cause=[self.world.get("lord_record", "start")]))
            resolver.incomer(self, kind, u, rec, None)
            self.world["lord_record"] = rec.id
            self.world["foreign_lord"] = int(kind == "norman_lord")
            return
        if not self.world.get("foreign_king") or self.world.get("foreign_lord"):
            return
        thegn = self.people.get(self.state.get("lord", ""))
        hz = lp["replace_if_absent"] if thegn is None or not thegn.present(u) else lp["replace_per_year"]
        if self.roll("new_lord", u) >= hz:
            return
        rec = self.add_record(Record("", u, "local", "politics",
                                     f"The new king's men give {self.pack['pack']['place']['name']} to a foreign lord"
                                     + (f"; {thegn.name} loses his land" if thegn and thegn.alive(u) else "") + ".",
                                     cause=[self.world.get("conquest_record", "start")]))
        resolver.incomer(self, "norman_lord", u, rec, None)
        if thegn and thegn.alive(u):
            thegn.flags["dispossessed"] = u
            thegn.role = "dispossessed"
            self.cons.memory(thegn, "grievance", self.state["lord"], rec.id, 0.9, "the loss of his land")
        self.world["lord_record"] = rec.id
        self.world["foreign_lord"] = 1

    def returns(self, u: int):
        r = self.pack["returns"]
        for p in sorted(self.people.values(), key=lambda q: q.id):
            if p.alive(u) and p.away == "town" and p.flags.get("news_choice") == "go_home" \
                    and u > p.flags.get("recognised", u):         # decided at market: home the month after
                dec = p.flags.pop("news_choice#rec")
                p.flags.pop("news_choice")
                rec = resolver.come_home(self, p, u)
                rec.cause += [p.flags.get("left_record", "start"), dec]
                rec.cause_types[dec] = "psychological"
                continue
            if not p.alive(u) or p.away not in ("town", "greenwood") or ym(u)[1] != 4:
                continue
            ties = sum(1 for q in self.living(u) if self.rel(p.id, q.id)["affection"] >= 0.3)
            hz = r["per_year"] * (1 + 0.3 * min(ties, 4)) * (2 if p.away == "greenwood" and not self.world.get("war") else 1)
            found = u - p.flags.get("recognised", -10 ** 6) <= 24 and p.flags.get("news_choice") != "stay_away"
            if found:
                hz *= self.pack.get("abroad", {}).get("found_return", 1.0)
            if self.roll("return", p.id, u) < hz:
                rec = resolver.come_home(self, p, u)
                rec.cause.append(p.flags.get("left_record", "start"))
                if found:
                    rec.cause.append(p.flags["recognised#rec"])
                    rec.cause_types[p.flags["recognised#rec"]] = "informational"

    def fever(self, u: int):
        if ym(u)[1] == 8 and self.roll("fever", ym(u)[0]) < self.pack["mortality"]["fever_per_year"]:
            self.state["fever"] = 3
            rec = self.add_record(Record("", u, "economy", "crisis", "A fever runs through the village.", cause=["roll:fever"]))
            self.state["fever_record"] = rec.id
        elif self.state.get("fever"):
            self.state["fever"] -= 1

    # ---- monthly upkeep and the census

    def upkeep(self, u: int):
        fade = self.p["fade"]
        for (a, b), r in self.rels.items():
            r["rivalry"] = round(max(0.0, r["rivalry"] - fade), 3)
            pa, pb = self.people[a], self.people[b]
            base = 0.4 if pa.spouse == b else 0.3 if self.kin(pa, pb) else 0.0   # feelings drift back to a baseline
            gap = r["affection"] - base
            if abs(gap) > 0.02:
                r["affection"] = round(r["affection"] - fade * 0.4 * (1 if gap > 0 else -1), 3)
        for p in self.people.values():
            if p.alive(u):
                mind.fade(p)
        if ym(u)[1] == 1:
            for p in self.people.values():
                if p.alive(u):
                    p.goal = mind.goal(self.pack, p, u, self)
        if ym(u)[1] == 12:
            live = {p.id for p in self.living(u)}
            snap = {"unit": u, "people": len(live), "friends": set(), "rivals": set(),
                    "debts": {k for k, d in self.debts.items() if d["amount"] > 0.5}}
            for (a, b), r in self.rels.items():
                if a in live and b in live:
                    if r["affection"] >= 0.3 and not self.kin(self.people[a], self.people[b]) and self.people[a].spouse != b:
                        snap["friends"].add((a, b))
                    if r["rivalry"] >= 0.3:
                        snap["rivals"].add((a, b))
            self.snapshots.append(snap)

    # ---- the monthly loop

    def grain(self) -> float:
        """All grain in the settlement: every household's store and the lord's barn (kg)."""
        return sum(h.store_kg for h in self.settlement.households) + self.settlement.lord_store_kg

    def _logged(self, since: int) -> float:
        """Net grain the economy's log accounts for since entry `since`: village outcomes, sales, foraging."""
        d = 0.0
        for e in self.econ.log[since:]:
            if e.get("kind") == "village" and e.get("what") == "food":
                d += e["kg"]
            elif e.get("kind") in ("buy", "sell") and e.get("good") == "grain" and "effect" in e:
                d += e["effect"].get("qty", 0.0) * (1 if e["kind"] == "buy" else -1)   # grain from or to the market
            elif "effect" in e:
                d += e["effect"].get("grain_kg", 0.0) - e["effect"].get("taken_kg", 0.0)
        return d

    def run(self) -> "Village":
        for u in range(self.start, self.end + 1):
            self.now = u
            g0, n0, self._step_delta = self.grain(), len(self.econ.log), 0.0
            for w in self.feed:
                if w["unit"] == u:
                    self.happen(w, u)
            for w in self.feed:
                if w["arrives"] == u:
                    self.arrive(w, u)
            for p in self.living(u):
                self.adult_job(p, u)
            if self.world.get("soldiers") and u > self.world.get("soldiers_until", 0):
                self.world["soldiers"] = 0
            self.accidents(u)
            if ym(u)[1] == 3:
                land.regrow(self, u)
            if self.pack.get("technique"):
                knowhow.month(self, u)
            if self.pack.get("chain"):
                craft.month(self, u)
            if self.places is not None:
                self.places.month(u)                 # strips follow the acres, the mill and forge their workers
            if self.work is not None:
                self.work.month(u)                   # the weeks' work, before Michaelmas reckons the year
            self.economy(u)
            self.fever(u)
            self.lordship(u)
            self.returns(u)
            self.credit.look(u)
            self.interactions(u)
            self.spread(u)
            self.talk(u)
            self.rumour.month(u)                 # news of the market, passed on by those who met
            self.notice(u)
            self.names(u)
            lore.month(self, u)
            self.signs(u)
            self.births(u)
            self.mortality(u)
            self.upkeep(u)
            if self.days is not None:
                self.days.month(u)                   # everyone's days this month, from what the month settled
            gap = self.grain() - g0 - self._step_delta - self._logged(n0)
            if abs(gap) > 1.0:
                self.audit.append({"unit": u, "unexplained_kg": round(gap, 1)})
        return self

    def roster(self, hid: str, year: int) -> list:
        """A household's living members as the shared economy counts its labour at each harvest: age, health,
        skill, the months they were away or unable to work this year, and the record that took them away."""
        out = []
        for p in sorted(self.people.values(), key=lambda q: q.id):
            if p.household != hid or not p.alive(self.now) or p.age(self.now) < 10:
                continue
            away = [k for k in range(1, 13) if p.counters.get(f"away:{year}:{k}")]
            cause = None
            if p.away not in (None, "retinue"):
                since = p.away_since if p.away_since is not None else self.now
                away = sorted(set(away) | {k for k in range(1, 13) if year * 12 + k - 1 >= since})
                cause = p.flags.get("levy#rec") or p.flags.get("left_record")
            elif away and self.cons.current("wounded", p.id):
                cause = self.cons.current("wounded", p.id).record
            out.append({"person": p.id, "age": int(p.age(self.now)), "health": round(p.health, 2),
                        "skill": round(max(0.0, min(0.25, (p.skills["stewardship"] - 0.3) / 2)), 3),
                        "away_months": away, **({"cause": cause} if cause else {})})
        return out

    def interactions(self, u: int):
        """Who gets to act this month. Situations differ in what they take from people:
        - `with = "named"` (or `other_named_only`): the other is only named (the lord who sends a summons, a lord one
          resents); only the actor is occupied;
        - a two-person situation occupies both, but a person can be drawn into up to `pair_capacity` (2) of
          other people's matters a month as well as deciding one of their own;
        - a person's own decision: one a month (more urgent first).
        `busy_rule = "strict"` restores the old rule (anyone involved in anything waits a month) and
        `"actor_only"` the other old one; the default is "capacity"."""
        rule = self.p.get("busy_rule", "capacity")
        named = {s["id"] for s in self.pack["situation"] if s.get("other_named_only") or s.get("with") == "named"}
        cap = self.p.get("pair_capacity", 2)
        busy: set = set()
        acted: set = set()
        drawn: dict = {}
        for sit in generator.detect(self, u):        # circumstances -> situations with options
            other = None if sit.sid in named else sit.other
            if rule == "strict":
                blocked = sit.actor.id in busy or (other is not None and other.id in busy)
            elif rule == "actor_only":
                blocked = sit.actor.id in acted or (sit.other is not None and sit.other.id in acted)
            else:
                blocked = sit.actor.id in acted or (other is not None and drawn.get(other.id, 0) >= cap)
            if blocked:
                self.sit_stats[(sit.sid, "busy")] += 1
                continue
            rec = resolver.resolve(self, sit, u)       # decide, apply rules, record
            if rec:
                self.sit_stats[(sit.sid, "resolved")] += 1
                busy.update(rec.involved)
                acted.add(sit.actor.id)
                if other is not None:
                    drawn[other.id] = drawn.get(other.id, 0) + 1

    # ---- checks

    def trace(self, rid: str) -> list[str]:
        """Walk a record back to its roots: chance (weather, fever, mortality, a person's restlessness),
        the founding state, or a world event from the History Engine."""
        by = {r.id: r for r in self.records}
        roots, todo, seen = [], [rid], set()
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            if x in by:
                todo.extend(by[x].cause)
            else:
                roots.append(x)
        return roots
