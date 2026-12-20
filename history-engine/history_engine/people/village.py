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

from . import generator, mind, resolver
from . import personality as P
from .personality import clamp, stable_rng

MODEL = "village-v1"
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
    response: str = ""
    response_why: str = ""
    outcome: str = ""
    involved: list = field(default_factory=list)
    acting_on: str = ""


# ---------------------------------------------------------------- conditions

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq, "!=": operator.ne}
COND = re.compile(r"^(not\s+)?([\w.:]+)(?:\s*(>=|<=|==|!=|>|<|in)\s*(.+))?$")
PATHY = re.compile(r"^(a|t|rel|h|th|village|world|know|believe|owes|owed|mem|memany)\.")


class Ctx:
    """What a condition, option or effect can see. `a` is the person deciding, `t` the other party."""

    def __init__(self, v: "Village", u: int, a: Person | None = None, t: Person | None = None):
        self.v, self.u, self.a, self.t = v, u, a, t

    def get(self, path: str):
        head, _, rest = path.partition(".")
        v = self.v
        if head in ("a", "t"):
            p = self.a if head == "a" else self.t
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
                 params: dict | None = None, start: str | None = None, end: str | None = None):
        self.pack, self.seed, self.world_seed = pack, seed, world_seed
        self.p = {**pack.get("params", {}), **(params or {})}
        self.vid = pack["pack"]["village"]
        self.people: dict[str, Person] = {}
        self.houses: dict[str, dict] = {}
        self.rels: dict[tuple, dict] = {}
        self.debts: dict[tuple, dict] = {}       # (debtor household, creditor household) -> {amount, due, record, kind}
        self.records: list[Record] = []
        self.state = dict(pack.get("village_state", {}))
        self.world = {"war": 0, "foreign_king": 0, "king": "", "foreign_lord": 0, "soldiers": 0}
        self.feed = sorted(feed or [], key=lambda e: (e["unit"], e["arrives"]))
        self.news: dict[str, dict] = {}
        self.levied: dict[str, str] = {}
        self.snapshots: list[dict] = []
        self.n = 0
        self.now = self.start = parse_ym(start or pack["pack"]["start"])
        self.end = parse_ym(end or pack["pack"]["end"])
        self.occupations = {o["id"]: o for o in pack["occupation"]}
        self.found()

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
                given = father.name.split()[0].rstrip(",")
                name = f"{name} {given}son" if sex == "m" else f"{name} {given}'s daughter"
        p = Person(pid, name, sex, born, pers,
                   P.skills(self.pack, pers, self.occupations[occupation], pid), occupation, household,
                   parents=tuple(parents), role=role, persona0=dict(pers), culture=culture, incomer=incomer)
        self.people[pid] = p
        for q in parents:
            if q in self.people:
                self.people[q].children.append(pid)
        return p

    def new_house(self, hid: str, occupation: str, rng=None) -> dict:
        o = self.occupations[occupation]
        lo, hi = o.get("land", [0, 0])
        r = rng or stable_rng(self.pack["pack"]["id"], "house", hid)
        land = round((lo + (hi - lo) * r.random()) * 4) / 4
        h = {"id": hid, "land": land, "animals": r.randint(*o.get("animals", [0, 0])),
             "food": float(o.get("food0", 30)), "silver": float(o.get("silver0", 0)),
             "cause": {}, "occupation": occupation}
        self.houses[hid] = h
        return h

    def found(self):
        """The founding households: fixed by the pack and the world seed, the same in every timeline."""
        pop, s0 = self.pack["population"], self.start
        rng = stable_rng(self.pack["pack"]["id"], "found", self.world_seed)
        occs = [o for o in self.pack["occupation"] if o.get("found", 0) > 0]
        k = 0
        for h in range(pop["households"]):
            hid = f"h{h}"
            taken = [x["occupation"] for x in self.houses.values()]
            ok = [o for o in occs if taken.count(o["id"]) < o.get("max", 99)]
            occ = pop["lord_occupation"] if h == 0 else rng.choices([o["id"] for o in ok], [o["found"] for o in ok])[0]
            self.new_house(hid, occ, rng)
            k += 1
            head = self.add(f"gen:{self.vid}:{k}", "m", s0 - 12 * rng.randint(22, 50) - rng.randint(0, 11), occ, hid,
                            role="lord" if h == 0 else "head")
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
        seen: dict = {}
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
        for fx in pop.get("person", []):
            hid = f"h{fx['household']}"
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

    def marry(self, a: Person, b: Person, u: int | None):
        a.spouse, b.spouse = b.id, a.id
        r = self.rel(a.id, b.id)
        r["affection"] = max(r["affection"], 0.4)
        if u is not None:
            wife, husband = (a, b) if a.sex == "f" else (b, a)
            wife.household = husband.household
            if wife.occupation in ("maid", "child"):
                wife.occupation = "housewife"

    # ---- attributes

    def attr(self, p: Person, name: str, u: int):
        if name in p.persona:
            return p.persona[name]
        if name in p.skills:
            return p.skills[name]
        if name.startswith("flag:"):
            return p.flags.get(name[5:], 0)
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
            first = [p for p in live if Ctx(self, u, p).all(self.p["levy_when"])
                     and self.roll("summon", p.id, w["id"]) < w.get("weight", 1.0)]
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

    def battle_outcome(self, w: dict, u: int):
        """The men who went were there: some die, many are hurt, the rest come home as eyewitnesses."""
        for pid, wid in list(self.levied.items()):
            if wid != w["id"]:
                continue
            p = self.people[pid]
            del self.levied[pid]
            if not p.alive(u):
                continue
            r = self.roll("battle", pid, w["id"])
            risk = w.get("loss", 0.2) * (1 + 0.6 * (p.persona["courage"] - 0.5) - 0.6 * (p.skills["martial"] - 0.5))
            if r < risk:
                d = self.add_record(Record("", u, "life", "military", f"{p.name} falls in the fighting ({w['short']}).",
                                           pid, cause=[w["record"]], involved=[pid]))
                self.die(p, u, f"in battle ({w['short']})", d)
                continue
            if r < risk + 0.25:
                p.health = round(max(0.25, p.health - 0.4), 2)
            if p.away == "levy":
                p.away = "retinue" if p.flags.pop("was_retinue", None) else None
            self.learn(p, w, u, "eyewitness", None)
            mind.remember(p, "fear", "battle", w["record"], u, 0.3 + 0.4 * (1 - p.persona["courage"]),
                          f"the fighting at {w['short']}")
            p.persona["courage"] = round(clamp(p.persona["courage"] + (0.04 if r > 0.6 else -0.05), 0.02, 0.98), 2)

    # ---- life and death

    def die(self, p: Person, u: int, cause: str, rec: Record | None):
        if p.died is not None:
            return
        p.died, p.death_cause = u, cause
        if rec is not None and p.id not in rec.involved:
            rec.involved.append(p.id)
        if self.state.get("lord") == p.id:
            self.succeed_lord(p, u, rec)
        sons = sorted((self.people[c] for c in p.children if self.people[c].present(u) and self.people[c].sex == "m"
                       and self.people[c].age(u) >= 16 and self.people[c].household == p.household), key=lambda c: c.born)
        if len(sons) >= 2 and p.present(u) and self.houses[p.household]["land"] >= 0.5:
            sons[0].flags["inheritance"] = u
            sons[0].flags["inheritance#rec"] = rec.id if rec else "start"
        if p.away not in (None, "retinue"):
            return                                  # the village hears later, if at all
        for q in self.living(u):
            r = self.rel(p.id, q.id)
            if r["affection"] >= 0.4 or q.spouse == p.id or p.id in q.children:
                w = 0.3 * r["affection"] + (0.3 if q.spouse == p.id or p.id in q.children else 0)
                q.stress = round(clamp(q.stress + w), 2)
                mind.remember(q, "grief", p.id, rec.id if rec else "", u, w + 0.2, f"the death of {p.name}")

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
            m.flags["last_birth"] = u
            rec = self.add_record(Record("", u, "life", "family", f"{m.name} and {father.name} have a "
                                         f"{'son' if sex == 'm' else 'daughter'}, {c.name}.", m.id, father.id,
                                         ["roll:birth"], involved=[m.id, father.id, c.id]))
            for q in self.members(m.household):
                if q.id != c.id:
                    self.rel(c.id, q.id)["affection"] = 0.6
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
            q *= (1 + 2.5 * (1 - p.health)) * (1 + m["hunger"] * hungry) * (1 + m["fever"] * (self.state.get("fever", 0) > 0))
            if self.roll("death", p.id, u) < 1 - (1 - min(q, 0.95)) ** (1 / 12):
                why = ("in infancy" if age < 1 else "of fever" if self.state.get("fever", 0) > 0 else
                       "of hunger" if hungry else "of a childhood illness" if age < 12 else
                       "of old age" if age >= 60 else "of an illness")
                where = "" if p.present(u) else f" (away: {p.away})"
                cause = [self.houses[p.household]["cause"].get("food", "roll:mortality")] if hungry else \
                    [self.state.get("fever_record", "roll:mortality")] if why == "of fever" else ["roll:mortality"]
                rec = self.add_record(Record("", u, "life", "everyday", f"{p.name} dies {why}, aged {int(age)}{where}.",
                                             p.id, cause=cause, involved=[p.id]))
                self.die(p, u, why, rec)
            elif p.present(u):
                p.health = round(min(1.0, p.health + 0.03), 2)
                p.stress = round(max(0.0, p.stress - 0.02), 2)

    # ---- economy

    def economy(self, u: int):
        e, month = self.pack["economy"], ym(u)[1]
        lord_h = self.people[self.state["lord"]].household if self.state.get("lord") in self.people else "h0"
        for hid, h in sorted(self.houses.items()):
            ms = self.members(hid)
            if not ms:
                continue
            need = mind.hh_need(self, hid)
            occ = self.occupations[h["occupation"]]
            h["food"] += occ.get("income", 0)
            if h["occupation"] == "slave":           # fed from the lord's store
                take = min(need, self.houses[lord_h]["food"])
                self.houses[lord_h]["food"] -= take
                h["food"] += take
            h["food"] -= need
            if h["food"] < 0:
                short = -h["food"]
                h["food"] = 0.0
                for m in ms:
                    m.health = round(max(0.05, m.health - e["hunger_health"] * short / need), 2)
                if not h.get("hungry"):
                    h["hungry"] = u
                    rec = self.add_record(Record("", u, "economy", "everyday",
                                                 f"The household of {(self.head_of(hid) or ms[0]).name} runs out of food.",
                                                 cause=[h["cause"].get("food", "start")], involved=[m.id for m in ms]))
                    h["cause"]["food"] = rec.id
            else:
                h.pop("hungry", None)
        if month == e["harvest_month"]:
            self.harvest(u)
        if month == e["rent_month"]:
            self.rent(u, lord_h)
        for key, d in list(self.debts.items()):
            if d["amount"] <= 0.01:
                del self.debts[key]

    def harvest(self, u: int):
        e = self.pack["economy"]
        lord_h = self.people[self.state["lord"]].household if self.state.get("lord") in self.people else "h0"
        y = ym(u)[0]
        r = self.roll("weather", y)
        acc, grade = 0.0, e["weather"][-1]
        for wgt in e["weather"]:
            acc += wgt["p"]
            if r < acc:
                grade = wgt
                break
        damage = self.state.pop("field_damage", 0.0)
        rec = self.add_record(Record("", u, "economy", "everyday", f"The harvest of {y} is {grade['name']}"
                                     + (" (the fields were trampled by soldiers)" if damage else "") + ".",
                                     cause=["roll:weather"] + ([self.state.get("damage_record")] if damage else [])))
        self.state["harvest"] = grade["yield"]
        for hid, h in sorted(self.houses.items()):
            ms = self.members(hid)
            workers = sum(1 for m in ms if 14 <= m.age(u) < 65) + 0.5 * sum(1 for m in ms if 10 <= m.age(u) < 14)
            labour = 1.0 if hid == lord_h else min(1.0, workers / max(1.0, 2 * h["land"])) if h["land"] else 0
            got = h["land"] * e["yield"] * grade["yield"] * labour * (1 - damage)
            h["food"] += got
            if grade["yield"] < 0.9 or damage:
                h["cause"]["food"] = rec.id
        if grade["yield"] < 0.6:
            self.state["dearth"] = u
            self.state["dearth_record"] = rec.id

    def rent(self, u: int, lord_h: str):
        e = self.pack["economy"]
        factor = e["foreign_rent"] if self.world.get("foreign_lord") else 1.0
        if not self.state.get("lord"):
            return
        rec = None
        for hid, h in sorted(self.houses.items()):
            if hid == lord_h or h["occupation"] in ("slave", "priest") or not self.members(hid) or not h["land"]:
                continue
            due = h["land"] * e["rent"] * factor
            paid = min(due, h["food"])
            h["food"] -= paid
            self.houses[lord_h]["food"] += paid
            if due - paid > 0.5:
                if rec is None:
                    rec = self.add_record(Record("", u, "economy", "politics",
                                                 "Rent falls due at Michaelmas; some cannot pay it in full.",
                                                 cause=[self.world.get("lord_record", "start")]))
                resolver.add_debt(self, hid, lord_h, due - paid, u, rec.id, "rent")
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
            mind.remember(thegn, "grievance", self.state["lord"], rec.id, u, 0.9, "the loss of his land")
        self.world["lord_record"] = rec.id
        self.world["foreign_lord"] = 1

    def returns(self, u: int):
        r = self.pack["returns"]
        for p in sorted(self.people.values(), key=lambda q: q.id):
            if not p.alive(u) or p.away not in ("town", "greenwood") or ym(u)[1] != 4:
                continue
            ties = sum(1 for q in self.living(u) if self.rel(p.id, q.id)["affection"] >= 0.3)
            hz = r["per_year"] * (1 + 0.3 * min(ties, 4)) * (2 if p.away == "greenwood" and not self.world.get("war") else 1)
            if self.roll("return", p.id, u) < hz:
                rec = resolver.come_home(self, p, u)
                rec.cause.append(p.flags.get("left_record", "start"))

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

    def run(self) -> "Village":
        for u in range(self.start, self.end + 1):
            self.now = u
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
            self.economy(u)
            self.fever(u)
            self.lordship(u)
            self.returns(u)
            busy: set = set()
            for sit in generator.detect(self, u):        # circumstances -> situations with options
                if sit.actor.id in busy or (sit.other and sit.other.id in busy):
                    continue
                rec = resolver.resolve(self, sit, u)       # decide, apply rules, record
                if rec:
                    busy.update(rec.involved)
            self.spread(u)
            self.births(u)
            self.mortality(u)
            self.upkeep(u)
        return self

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
