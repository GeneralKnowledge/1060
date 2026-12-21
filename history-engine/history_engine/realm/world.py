"""The realm layer on the regional world state: assets, entities, offices, rights, delegation and orders.

Built on Regional Society Test R1 (`region/`): one `Region` holds the one `settlements.Economy`, the person
registry, the weekly clock with six ordered phases, the ledger and the invariant audit. This module keeps no
inventory of its own. Grain is `Household.store_kg` or a settlement's `lord_store_kg`; land is
`Household.land_acres` or a settlement's `demesne_acres`; goods (the money of this prototype, in grain
equivalent) are `Household.goods_kg`. The harvest, the year's eating, tithe and storage losses are the
Economy's own rules at Michaelmas. The clock is the regional prototype's clock, not yet an authoritative
clock for the whole history engine: the engine's own timeline is not run here.

What the realm adds on top of those inventories:

* Assets: who owns, who possesses, who has custody and who controls each inventory. A tenant household
  possesses its plot and the manor owns it; the reeve has custody of the manor's barn and the lord controls
  it. Changes of owner or possessor are ledger records. Quantities are read from the Economy, never copied.
* Entities (manor, hundred court, one community per village) with offices that outlive their holders,
  members by rule, a store that is a real inventory, and rights.
* Rights in four parts: claimed (a ledger record), recognised (each person's own belief), delegated (a
  `Delegation` with scope, start and a revocation condition) and exercised (orders and their outcomes).
* Orders: a request from the person exercising a right to the person it binds, resolved by the receiver's
  own decision; a refusal is the issuer's decision in turn.

Every person is a `people.village.Person`. Rank is never stored: it is read off holdings, for reports only.
Every choice goes through `people.mind.decide` (see `decide`, the adapter). The options are a situation's
actions whose declared requirements hold now; the rest are kept with a machine-readable reason.
Decisions read beliefs and what a person can see, never another person's hidden state.
"""

from __future__ import annotations

import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .. import settlements as S
from ..people import mind
from ..people import personality as P
from ..people.personality import clamp, stable_rng
from ..people.village import Ctx, Person, load_pack
from ..region.state import Region

PACK = Path(__file__).parent / "data" / "hundred.toml"
MODEL = "realm-v0"
SYL = ["al", "be", "cyn", "dun", "ed", "frith", "god", "hild", "leof", "os", "sig", "wulf", "aeth", "ber",
       "ca", "dre", "elm", "gar", "hun", "mund", "ric", "stan", "wig", "win", "ward", "thryth"]
REGION = "realm"                     # the Economy's weather region for the generated hundred
SECURITY_ACTIONS = {"call_meeting", "join_league", "bear_it", "waylay", "organise_watch", "join_watch", "contribute", "fund_watch", "keep_to_ourselves",
                    "keep_guard", "ask_for_help", "protect_all", "claim_protection_due", "demand_due", "squeeze", "stand_down"}
HOUSEHOLD_REQUESTS = ("ask_kin", "borrow", "petition_lord", "petition_community", "ask_the_pool")   # answered per household
HOLD_CLS = {"lordship": "lord", "virgate": "villein", "half_virgate": "villein", "cottage": "cottar",
            "freehold": "free", "trade": "free", "landless": "vagrant", "store": "lord"}


def _read(path: Path) -> dict:
    """A pack file, with the packs it extends merged under it: its world and pack header replace the
    parent's, tables merge, situations are appended (one per id, the child's wins)."""
    pack = tomllib.loads(path.read_text())
    if "extends" not in pack:
        return pack
    parent = _read(path.parent / pack.pop("extends"))
    for k, v in pack.items():
        if k in ("world", "pack") or k not in parent:
            parent[k] = v
        elif k == "situation":
            ids = {x["id"] for x in v}
            parent[k] = [x for x in parent[k] if x["id"] not in ids] + v
        elif isinstance(v, dict) and isinstance(parent[k], dict):
            parent[k] = {**parent[k], **v}
        else:
            parent[k] = v
    return parent


def load(path: Path | str = PACK) -> dict:
    """The realm pack, with the village pack's personality, skills, labels and goals merged in: the same
    person schema and the same decision terms as the village."""
    pack = _read(Path(path))
    base = load_pack("england_1066")
    for k in ("personality", "skills"):
        pack[k] = base[k]
    pack["labels"] = {**base.get("labels", {}), **pack.get("labels", {})}
    pack["goals"] = {**base.get("goals", {}), **pack.get("goals", {})}
    return pack


# ---------------------------------------------------------------- the realm's records

@dataclass
class Asset:
    """Who stands in what relation to one inventory. `inventory` is a household id or a settlement id in the
    Economy; the quantity is always read from there."""
    id: str
    kind: str                 # land, grain, goods
    inventory: str
    owner: str                # person or entity: whose it is
    possessor: str            # household or entity that physically has it
    custodian: str = ""       # office (entity:office) that looks after it
    controller: str = ""      # office (entity:office) that may dispose of it
    tenure: str = ""          # land: "free", or the entity it is held of
    source: str = ""
    record: str = ""
    acres: float = 0.0        # land only: a parcel's size. Land is held in parcels; a household's or a
                              # settlement's acreage in the Economy is the sum of the parcels it possesses


@dataclass
class Office:
    """An office is not its holder: it keeps its rights when the holder dies, leaves or is dismissed."""
    id: str                   # entity:office
    entity: str
    name: str
    holder: str | None = None
    since: int | None = None
    record: str = ""


@dataclass
class Right:
    id: str
    entity: str
    kind: str
    type: str                 # taxation, economic, land, legal
    over: str                 # tenants, hundred, members, store, convicted (a household id for a debt)
    by: str                   # the office that holds and exercises it when not delegated
    source: str               # custom, claim, contract
    record: str = ""          # the claim record
    holder_person: str = ""   # a private right (a debt) held by a person
    obligation: str = ""      # the Economy obligation behind a private right


@dataclass
class Delegation:
    id: str
    right: str
    from_office: str
    to_office: str
    scope: str
    since: int
    until: int | None = None
    revoke_if: str = "the delegating office-holder comes to believe the delegate cheats them"
    revoked: int | None = None
    record: str = ""


@dataclass
class Entity:
    id: str
    kind: str
    name: str
    places: list
    offices: dict             # name -> Office
    rights: list
    store: str                # Economy inventory of its grain
    record: str = ""


@dataclass
class Order:
    id: str
    right: Right
    issuer: str
    receiver: str
    what: str                 # grain, labour
    qty: float
    unit: int
    record: str
    delays: int = 0
    status: str = "open"
    paid: float = 0.0


class RCtx(Ctx):
    """What a condition or an appeal term can see, for one person deciding (`a`) about another (`t`)."""

    def __init__(self, w: "Realm", u: int, a: Person | None = None, t: Person | None = None, extra: dict | None = None):
        self.w, self.u, self.a, self.t, self.extra = w, u, a, t, extra or {}
        self.v = w

    def get(self, path: str):
        if path in self.extra:
            return self.extra[path]
        head, _, rest = path.partition(".")
        w = self.w
        if head in ("a", "t"):
            p = self.a if head == "a" else self.t
            return 0 if p is None else w.attr(p, rest)
        if head == "rel":
            return w.rel(self.a.id, self.t.id).get(rest, 0.0) if (self.a and self.t) else 0.0
        if head in ("believe", "know"):
            b = self.a.beliefs.get(rest) if self.a else None
            return 1 if b and b.get("accepted") else 0
        if head == "mem":
            return mind.recall(self.a, rest, self.t.id if self.t else None) if self.a else 0.0
        if head == "memany":
            return mind.recall(self.a, rest) if self.a else 0.0
        try:
            return float(path)
        except ValueError:
            return path


# ---------------------------------------------------------------- the realm

class Realm:
    def __init__(self, pack: dict | None = None, seed: int = 1, variant: dict | None = None, weather: dict | None = None):
        self.pack = pack or load()
        self.seed = seed
        self.p = dict(self.pack["params"])
        self.variant = variant or {}
        y0 = self.pack["pack"]["start_year"]
        self.years = (y0, y0 + self.pack["pack"]["years"] - 1)
        # every year's harvest is set: ordinary unless the experiment says otherwise ("chance" draws them)
        if weather == "chance":
            given = {}
        else:
            given = {(y0 + k, REGION): (weather or {}).get(k, "normal") for k in range(self.pack["pack"]["years"])}
        eco = S.Economy(seed=seed, weather=given)
        cfg = {"region": {"id": "realm_hundred", "start": self.years[0], "end": self.years[1]}, "anchor": [],
               "sources": [str(PACK)]}
        self.region = Region(eco, cfg, seed)
        self.eco = eco
        eco.roster = self.roster
        self.persons: dict[str, Person] = {}      # everyone who ever lived here; the living are in region.people
        self.assets: dict[str, Asset] = {}
        self.entities: dict[str, Entity] = {}
        self.rights: dict[str, Right] = {}
        self.delegations: dict[str, Delegation] = {}
        self.orders: list[Order] = []
        self.rels: dict[tuple, dict] = {}
        self.stats = Counter()
        self.offered: dict[str, Counter] = defaultdict(Counter)
        self.could_not: dict[str, Counter] = defaultdict(Counter)
        self.chosen: dict[str, Counter] = defaultdict(Counter)
        self.opportunities: dict[str, Counter] = defaultdict(Counter)   # person -> situation -> times faced
        self.hungry: Counter = Counter()
        self.contacts: dict[str, set] = defaultdict(set)
        self.duties: dict[str, Counter] = defaultdict(Counter)
        self.market_offers: list = []
        self.market_demand = 0.0
        self.price = 1.0                           # grain's price in goods (1 = ordinary)
        self.court_cases: list = []
        self.known_hungry: dict[str, int] = {}
        self.relief = Counter()
        self.later: list = []
        self.debts: list = []
        self.remitted: dict[str, str] = {}
        self.carried = 0.0
        self.imported = 0.0
        self.u = self.years[0] * 12
        self.security = None
        self.found()
        if "security" in self.pack:
            from .protection import Security
            self.security = Security(self)
            self.security.start_rank = {hid: self.rank(self.persons[pid]) for hid, pid in sorted(self.heads.items())
                                        if self.kinds.get(hid) != "store"}
        self.liv = None
        if "living" in self.pack:
            from .living import Living
            self.liv = Living(self)

    # ------------------------------------------------------------ ledger and basics

    def record(self, kind: str, text: str, cause=(), **data) -> str:
        cs = [c for c in cause if c]
        cs = [c if (c.startswith(("reg:", "roll:", "fact:", "event:", "sig:", "config:")) or c == "start") else f"fact:{c}"
              for c in cs] or ["start"]
        return self.region.record(kind, cs, text=text, unit=self.u, **data)

    def roll(self, *key) -> float:
        return stable_rng(self.seed, *key).random()

    def living(self) -> list[Person]:
        return [self.persons[x] for x in sorted(self.region.people)]

    def rel(self, a: str, b: str) -> dict:
        return self.rels.setdefault((a, b), {"trust": 0.45, "affection": 0.3})

    def nudge(self, a: str, b: str, key: str, d: float):
        r = self.rel(a, b)
        r[key] = round(clamp(r.get(key, 0.3) + d), 3)

    def hh(self, p: Person) -> S.Household:
        return self.eco.household(p.household)

    def members(self, hid: str) -> list[Person]:
        return [self.persons[x] for x in self.eco.household(hid).people]

    def head(self, p: Person) -> Person:
        return self.persons[self.heads[p.household]]

    def is_head(self, p: Person) -> bool:
        return self.heads.get(p.household) == p.id

    def place(self, p: Person) -> str:
        return self.region.people[p.id]["location"] if p.id in self.region.people else self.hh(p).settlement

    def label(self, x: str | None) -> str:
        if x is None:
            return "-"
        if x in self.persons:
            return self.persons[x].name
        if x in self.entities:
            return self.entities[x].name
        return x

    # ------------------------------------------------------------ inventories (read from the Economy)

    def _inv(self, inv: str):
        return (self.eco.household(inv), "store_kg") if ":h" in inv else (self.eco.settlements[inv], "lord_store_kg")

    def months_since_harvest(self) -> int:
        return (self.u % 12 + 1 - S.MICHAELMAS) % 12

    def eaten(self, h: S.Household) -> float:
        return h.mouths() * self.need_year() / 12 * self.months_since_harvest()

    def inventory_exists(self, inv: str) -> bool:
        if ":h" not in inv:
            return inv in self.eco.settlements
        sid = inv.split(":h")[0]
        return sid in self.eco.settlements and any(h.id == inv for h in self.eco.settlements[sid].households)

    def available(self, inv: str) -> float:
        """Grain that can still be eaten or given from an inventory now. A household's store at harvest is the
        whole year's food: what this year's months have already used is not there to give (the Economy books
        the eating at Michaelmas)."""
        o, f = self._inv(inv)
        kg = getattr(o, f)
        if ":h" in inv:
            kg -= self.eaten(o)
        return round(max(0.0, kg), 1)

    def need_year(self) -> float:
        return S.param("grain_need_kg_per_person", self.eco.pick)

    def need_month(self, p: Person) -> float:
        return max(1.0, self.hh(p).mouths()) * self.need_year() / 12

    def grain(self, pid: str) -> float:
        return self.available(self.persons[pid].household)

    def land(self, p: Person) -> float:
        return round(self.hh(p).land_acres, 1)

    def goods(self, p: Person) -> float:
        return round(self.hh(p).goods_kg, 1)

    def move(self, src: str, dst: str, qty: float, cause: str, why: str) -> float:
        """Move grain between two Economy inventories, never more than is there to give; one ledger record."""
        q = round(min(qty, self.available(src)), 1)
        if q <= 0:
            return 0.0
        self.eco.apply({"kind": "transfer", "from": src, "to": dst, "amount": q, "cause": cause})
        self.record("grain_moved", f"{q:g} kg of grain from {self.label_inv(src)} to {self.label_inv(dst)} ({why})",
                    [cause], src=src, dst=dst, kg=q)
        self.stats["moved_kg"] += q
        return q

    def move_goods(self, src: str, dst: str, qty: float, cause: str, why: str) -> float:
        a, b = self.eco.household(src), self.eco.household(dst)
        q = round(min(qty, a.goods_kg), 1)
        if q <= 0:
            return 0.0
        a.goods_kg = round(a.goods_kg - q, 1)
        b.goods_kg = round(b.goods_kg + q, 1)
        self.record("goods_moved", f"{q:g} in goods from {self.label_inv(src)} to {self.label_inv(dst)} ({why})",
                    [cause], src=src, dst=dst, kg=q)
        return q

    def label_inv(self, inv: str) -> str:
        for e in self.entities.values():
            if e.store == inv:
                return e.name
        if inv in self.heads:
            return f"{self.persons[self.heads[inv]].name}'s household"
        return inv

    # ------------------------------------------------------------ offices, rights, delegation

    def offices_of(self, pid: str) -> list[Office]:
        return [o for e in self.entities.values() for o in e.offices.values() if o.holder == pid]

    def holder(self, eid: str, office: str) -> Person | None:
        o = self.entities[eid].offices.get(office)
        return self.persons[o.holder] if o and o.holder and o.holder in self.region.people else None

    def delegated_to(self, r: Right) -> Delegation | None:
        return next((d for d in self.delegations.values() if d.right == r.id and d.revoked is None
                     and (d.until is None or d.until > self.u)), None)

    def office_for(self, r: Right) -> str:
        """The office that exercises a right now: its delegate's, when a live delegation names an office with a
        holder; otherwise the office that holds it."""
        d = self.delegated_to(r)
        if d is not None and self.holder(r.entity, d.to_office.split(":")[-1]) is not None:
            return d.to_office.split(":")[-1]
        return r.by

    def rights_of(self, p: Person) -> list[Right]:
        mine = {(o.entity, o.name) for o in self.offices_of(p.id)}
        out = [r for e in self.entities.values() for r in e.rights if (e.id, self.office_for(r)) in mine]
        return out + [r for r in self.rights.values() if r.holder_person == p.id]

    def exerciser(self, r: Right) -> Person | None:
        if r.holder_person:
            return self.persons.get(r.holder_person) if r.holder_person in self.region.people else None
        return self.holder(r.entity, self.office_for(r))

    def controls(self, p: Person) -> list[str]:
        """Inventories a person may dispose of: their household's (as its head) and an entity's, by a right to
        dispose of or relieve from it."""
        out = [p.household] if self.is_head(p) else []
        for r in self.rights_of(p):
            if r.kind in ("dispose", "relieve"):
                out.append(self.entities[r.entity].store)
        return out

    def followers(self, p: Person) -> list[Person]:
        return [x for x in self.living() if x.flags.get("follows") == p.id]

    def is_member(self, p: Person, e: Entity) -> bool:
        if p.id not in self.region.people or p.age(self.u) < 16:
            return False
        if e.kind == "manor":
            return self.tenant_of(self.head(p)) == e.id
        # membership is read off holdings, never off a class or occupation label
        if e.kind == "community":
            return self.place(p) in e.places and self.hh(p).land_acres > 0          # a holding in the village
        if e.kind == "fellowship":
            return self.security is not None and self.security.member(p, e)
        if e.kind == "court":
            return self.is_head(p) and (self.hh(p).land_acres > 0 or self.hh(p).goods_kg >= 100)   # suitors: land or substance
        return False

    def tenant_of(self, hd: Person) -> str | None:
        held = [a.owner for a in self.parcels(hd.household) if a.owner in self.entities]
        return held[0] if held else None

    def member(self, p: Person, kind: str) -> Entity | None:
        return next((e for e in self.entities.values() if e.kind == kind and self.is_member(p, e)), None)

    def recog(self, p: Person, r: Right) -> float:
        b = p.beliefs.get("right:" + r.id)
        if b:
            return b["confidence"]
        return 0.65 if r.source == "contract" else 0.3

    def believe_right(self, p: Person, r: Right, conf: float, source: str, cause: str, teller: str | None = None):
        conf = round(clamp(conf), 3)
        b = p.beliefs.get("right:" + r.id)
        if b is None:
            p.beliefs["right:" + r.id] = {"text": f"{self.label(r.entity) if r.entity else 'a creditor'} may {r.kind}",
                                         "tags": ["right", r.kind], "claims": {"right": r.id}, "accepted": conf >= 0.4,
                                         "confidence": conf, "source": source, "from": teller, "unit": self.u,
                                         "record": cause, "true": True}
        else:
            b.update(confidence=conf, accepted=conf >= 0.4, unit=self.u, record=cause or b["record"], source=source)

    def shift_recog(self, p: Person, r: Right, d: float, source: str, cause: str):
        self.believe_right(p, r, self.recog(p, r) + d, source, cause)

    # ------------------------------------------------------------ what a person is, read off holdings

    def attr(self, p: Person, name: str):
        u = self.u
        if name == "adult":
            return int(p.age(u) >= 16)
        if name == "able":
            return int(p.age(u) >= 14 and p.health >= 0.4)
        if name == "months_food":
            return round(self.food_for(p) / self.need_month(p), 2)
        if name == "comfort":
            return round(min(1.0, self.food_for(p) / self.need_month(p) / 12), 2)
        if name == "means":
            # what goods would buy, in months of food at the market price (0..1 for up to six months)
            return round(min(1.0, self.goods(p) / max(1.0, self.price * self.need_month(p)) / 6), 2) if self.is_head(p) else 0.0
        if name == "surplus_kg":
            return round(self.grain(p.id) - 8 * self.need_month(p), 1) if self.is_head(p) else 0.0
        if name == "grain":
            return self.grain(p.id)
        if name == "land":
            return self.land(p)
        if name == "goods":
            return self.goods(p)
        if name == "office":
            return int(bool(self.offices_of(p.id)))
        if name == "hunger_streak":
            return p.counters.get("hunger_streak", 0)
        if name == "store_months":
            ent = [c for c in self.controls(p) if c != p.household]
            return round(min(4.0, sum(self.available(c) for c in ent) / max(1.0, 12 * self.need_month(p))), 2) if ent else 0.0
        if name == "market_price":
            return round(self.price - 1.0, 2)
        if name == "vacant_land":
            return round(sum(self.eco.settlements[pl].demesne_acres - self.demesne0.get(pl, 0.0) for e in self.entities.values()
                             if e.kind == "manor" and any(r.kind == "tenure" for r in self.rights_of(p) if r.entity == e.id)
                             for pl in e.places), 1)
        if name in ("standing", "health", "stress"):
            return getattr(p, name)
        if name == "age":
            return p.age(u)
        if self.security is not None:
            v = self.security.attr(p, name)
            if v is not None:
                return v
        if self.liv is not None:
            v = self.liv.attr(p, name)
            if v is not None:
                return v
        return getattr(p, name, 0)

    def food_for(self, p: Person) -> float:
        """Grain this person's household may eat: its own, and a manor's store its head disposes of."""
        hd = self.head(p)
        kg = self.grain(hd.id)
        for c in self.controls(hd):
            if c != hd.household and c in self.eco.settlements:
                kg += self.available(c)
        return kg

    # ------------------------------------------------------------ founding

    def name(self, key: str) -> str:
        rng = stable_rng(self.seed, "name", key)
        return (rng.choice(SYL) + rng.choice(SYL)).capitalize()

    def person(self, key: str, sex: str, age: float, hid: str) -> Person:
        pid = f"gen:{self.seed}:{key}"
        pr = P.draw(self.pack, f"{self.seed}:{key}")
        p = Person(pid, self.name(key), sex, self.u - int(age * 12), pr, P.skills(self.pack, pr, None, f"{self.seed}:{key}"),
                   occupation="", household=hid, persona0=dict(pr))
        self.persons[pid] = p
        h = self.eco.household(hid)
        h.people.append(pid)
        h.members = float(len(h.people))
        self.region.people[pid] = {"id": pid, "household": hid, "settlement": h.settlement, "location": h.settlement,
                                   "origin": "generated"}
        return p

    def household(self, sid: str, kind: str, acres: float, store: float = 0.0, goods: float = 0.0) -> S.Household:
        s = self.eco.settlements[sid]
        self.eco._hh_counter[sid] = self.eco._hh_counter.get(sid, len(s.households)) + 1
        hid = f"{sid}:h{self.eco._hh_counter[sid]:03d}"
        cls = HOLD_CLS.get(kind, kind)
        oxen = {"villein": 2.0, "free": 2.0 if acres else 0.0, "cottar": 1.0}.get(cls, 0.0)   # a cottar shares one ox in a team
        h = S.Household(hid, sid, cls, 0.0, acres, livestock=oxen, store_kg=store, goods_kg=goods, status="generated",
                        basis=f"generated {kind} holding (realm prototype)")
        if kind != "store":
            h.obligations.append(S.Obligation("church", "tithe", 0.0, id=f"{hid}:tithe"))
        s.households.append(h)
        self.kinds[hid] = kind
        return h

    def found(self):
        W = self.pack["world"]
        rng = stable_rng(self.seed, "found")
        self.heads: dict[str, str] = {}
        self.kinds: dict[str, str] = {}
        self.demesne0: dict[str, float] = {}
        r0 = self.record("realm_founded", "a hundred is generated: two villages and a market place", ["config:realm_hundred"],
                         seed=self.seed, variant=sorted(self.variant))
        for v in W["villages"] + [W["market"]]:
            s = S.Settlement(v["id"], v["name"], region=REGION, status="generated", note="generated place (realm prototype)")
            self.eco.add(s)
            self.region.meta[v["id"]] = {"name": v["name"], "anchor": None, "role": "market" if v is W["market"] else "village",
                                         "resolution": "full", "reason": "generated", "status": "generated",
                                         "basis": ["generated by the realm prototype"], "market_reach": v.get("market_reach", True)}
        man = None
        for v in W["villages"]:
            if v.get("manor") and not self.variant.get("no_manor"):
                man = self.entity("manor", f"manor:{v['id']}", f"the manor of the {v['name']}", [v["id"]], v["id"], r0)
            if not self.variant.get("no_community"):
                chest = self.household(v["id"], "store", 0.0)
                chest.basis = "the community's common chest: an inventory with no mouths (class lord: no cash needs)"
                self.entity("community", f"community:{v['id']}", f"the community of the {v['name']}", [v["id"]], chest.id, r0)
        if not self.variant.get("no_court"):
            box = self.household(W["market"]["id"], "store", 0.0)
            box.basis = "the hundred court's box of fines: an inventory with no mouths"
            self.entity("court", "court:hundred", "the hundred court", [v["id"] for v in W["villages"]] + [W["market"]["id"]],
                        box.id, r0)
        need = self.need_year()
        lord_hh = None
        n = 0
        for v in W["villages"] + [W["market"]]:
            for kind, acres, count in v["households"]:
                for _ in range(count):
                    n += 1
                    h = self.household(v["id"], kind, float(acres))
                    key = f"{v['id']}.{n}"
                    hd = self.person(key + ".1", "m" if rng.random() < 0.85 else "f", rng.uniform(24, 55), h.id)
                    self.heads[h.id] = hd.id
                    if rng.random() < 0.8:
                        sp = self.person(key + ".2", "f" if hd.sex == "m" else "m", max(18, hd.age(self.u) + rng.uniform(-8, 3)), h.id)
                        hd.spouse, sp.spouse = sp.id, hd.id
                    for c in range(rng.choice([0, 1, 2, 2, 3])):
                        ch = self.person(f"{key}.c{c}", rng.choice("mf"), rng.uniform(1, max(2, min(20, hd.age(self.u) - 18))), h.id)
                        ch.parents = (hd.id,) + ((hd.spouse,) if hd.spouse else ())
                        hd.children.append(ch.id)
                    if kind == "lordship":
                        lord_hh = h
                        for k in range(2):
                            r = self.person(f"{key}.ret{k}", "m", rng.uniform(20, 35), h.id)
                            r.flags["follows"] = hd.id
                    # a year's food at the last harvest; January is three months on from it
                    h.store_kg = round(h.mouths() * need * rng.uniform(0.75, 1.1), 1)
                    h.goods_kg = float({"virgate": 60, "half_virgate": 30, "cottage": 8, "freehold": 40 + acres * 2,
                                        "trade": W["merchant_money"], "lordship": 80}.get(kind, 10))
                    if kind == "trade":
                        h.store_kg = float(W["merchant_grain_kg"])
                    tenure = man.id if (man is not None and v.get("manor") and kind in ("virgate", "half_virgate", "cottage")) else "free"
                    self.asset_land(h, hd, tenure, "found", r0)
                    self.asset_grain(h, hd, "found", r0)
        for b in range(W["beggars"]):
            vid = W["villages"][b % len(W["villages"])]["id"]
            h = self.household(vid, "landless", 0.0, store=20.0)
            h.basis = "a person on their own with no holding"
            p = self.person(f"beggar.{b}", "m" if b % 2 == 0 else "f", rng.uniform(25, 45), h.id)
            self.heads[h.id] = p.id
            self.asset_land(h, p, "free", "found", r0)
            self.asset_grain(h, p, "found", r0)
        for v in W["villages"]:
            s = self.eco.settlements[v["id"]]
            if v.get("manor"):
                s.demesne_acres = float(W["demesne_acres"])
                s.lord_store_kg = float(W["manor_store_kg"])
                if man is None and lord_hh is not None:
                    # the same land and grain with no manor: the lord's household holds them as free land
                    self.new_parcel(lord_hh.id, s.demesne_acres, self.heads[lord_hh.id], "found", r0)
                    lord_hh.land_acres += s.demesne_acres
                    s.demesne_acres = 0.0
                    lord_hh.store_kg += s.lord_store_kg
                    s.lord_store_kg = 0.0
                    lord_hh.livestock = 6.0
                else:
                    self.new_parcel(s.id, s.demesne_acres, man.id if man else "common", "found", r0)
            self.demesne0[v["id"]] = s.demesne_acres
        if man is not None:
            self.assets["grain:" + man.id] = Asset("grain:" + man.id, "grain", man.store, man.id, man.id, f"{man.id}:reeve",
                                                   f"{man.id}:lord", "", "found", r0)
            self.appoint(man, "lord", self.persons[self.heads[lord_hh.id]], r0, "inherited the lordship")
            for r in man.rights:
                if r.kind in ("render", "labour"):
                    d = Delegation(f"del:{r.id}", r.id, f"{man.id}:lord", f"{man.id}:reeve", "tenants of the manor", self.u,
                                   record=r0)
                    self.delegations[d.id] = d
        for e in self.entities.values():
            if e.kind != "manor":
                o = f"{e.id}:{e.rights[0].by}"
                self.assets["grain:" + e.id] = Asset("grain:" + e.id, "grain", e.store, e.id, e.id, o, o, "", "found", r0)
        for e in list(self.entities.values()):
            if e.kind == "manor":
                self.fill_reeve(e, r0)
            elif e.kind == "community":
                self.fill_by_standing(e, "elder", r0)
            elif e.kind == "court":
                self.fill_by_standing(e, "hundredman", r0)
        for p in self.persons.values():
            for e in self.entities.values():
                for r in e.rights:
                    base = 0.55 if self.is_member(p, e) else 0.35
                    self.believe_right(p, r, base + 0.4 * (p.persona["loyalty"] - 0.5) + 0.1 * (rng.random() - 0.5), "custom", r0)
        for hid in self.heads:
            for a in self.eco.household(hid).people:
                for b in self.eco.household(hid).people:
                    if a != b:
                        self.rels[(a, b)] = {"trust": 0.75, "affection": 0.7, "kin": 1}
        self.grain0 = self.total_grain()

    def asset_land(self, h, hd: Person, tenure: str, source: str, rec: str):
        if h.land_acres > 0:
            owner = tenure if tenure in self.entities else hd.id
            self.new_parcel(h.id, h.land_acres, owner, source, rec)

    # ------------------------------------------------------------ land parcels

    def new_parcel(self, inv: str, acres: float, owner: str, source: str, rec: str) -> Asset:
        self._parcels = getattr(self, "_parcels", 0) + 1
        a = Asset(f"land:{self._parcels:04d}", "land", inv, owner, self.possessor_of(inv),
                  tenure=owner if owner in self.entities else "free", source=source, record=rec, acres=round(acres, 3))
        if owner in self.entities and self.entities[owner].kind == "manor":
            a.custodian, a.controller = f"{owner}:reeve", f"{owner}:lord"
        self.assets[a.id] = a
        return a

    def possessor_of(self, inv: str) -> str:
        """Who has a piece of land in hand: the household farming it, or for a settlement's own land the
        manor whose demesne it is, else the village community (common land), else no one ("common")."""
        if inv in self.eco.settlements:
            for kind in ("manor", "community"):
                e = next((e for e in self.entities.values() if e.kind == kind and e.places[0] == inv), None)
                if e is not None:
                    return e.id
            return "common"
        return inv

    def parcels(self, inv: str) -> list[Asset]:
        return sorted((a for a in self.assets.values() if a.kind == "land" and a.inventory == inv and a.acres > 1e-9),
                      key=lambda a: a.id)

    def owned_land(self, p: Person) -> float:
        return round(sum(a.acres for a in self.parcels(p.household) if a.owner == p.id), 3)

    def move_land(self, src: str, dst: str, acres: float, cause: str, why: str, owner: str | None = None,
                  economy: bool = True, only_owner: str | None = None, text: str | None = None) -> str | None:
        """Move `acres` from one inventory to another, parcel by parcel (splitting the last), keeping the
        Economy's acreage and the parcels in step. `owner` sets the new owner of what moves (None keeps it);
        `only_owner` moves only parcels with that owner. `economy=False` when the Economy has already moved
        the acreage itself (a household it closed). Returns the ledger record."""
        todo, moved = round(acres, 3), []
        for a in self.parcels(src):
            if todo <= 1e-9:
                break
            if only_owner is not None and a.owner != only_owner:
                continue
            if a.acres > todo + 1e-9:                  # split: the part that moves is a new parcel
                a.acres = round(a.acres - todo, 3)
                b = self.new_parcel(src, todo, a.owner, f"split from {a.id}", cause)
                b.tenure, b.custodian, b.controller = a.tenure, a.custodian, a.controller
                a = b
            todo = round(todo - a.acres, 3)
            moved.append(a)
        got = round(sum(a.acres for a in moved), 3)
        if not moved:
            return None
        if economy:
            if src in self.eco.settlements:
                self.eco.settlements[src].demesne_acres = round(self.eco.settlements[src].demesne_acres - got, 3)
            else:
                self.eco.household(src).land_acres = round(self.eco.household(src).land_acres - got, 3)
            if dst in self.eco.settlements:
                self.eco.settlements[dst].demesne_acres = round(self.eco.settlements[dst].demesne_acres + got, 3)
            else:
                self.eco.household(dst).land_acres = round(self.eco.household(dst).land_acres + got, 3)
        for a in moved:
            a.inventory, a.possessor = dst, self.possessor_of(dst)
            if owner is not None:
                a.owner = owner
                a.tenure = owner if owner in self.entities else "free"
                a.custodian, a.controller = (f"{owner}:reeve", f"{owner}:lord") if (
                    owner in self.entities and self.entities[owner].kind == "manor") else ("", "")
            a.record = cause
        return self.record("possession_changed", text or f"{got:g} acres move from {self.label_inv(src)} to {self.label_inv(dst)} ({why})",
                           [cause], parcels=[a.id for a in moved], src=src, dst=dst, acres=got,
                           owner=owner, possessor=self.possessor_of(dst))

    def reconcile(self) -> list:
        """Asset invariant: the parcels and the Economy say the same thing. Every household's and settlement's
        acreage equals the parcels it possesses; every parcel sits in an inventory that exists, with the
        possessor that inventory implies; a freehold in a household is owned by its current head; grain and
        goods assets point at a live inventory."""
        bad = []
        live = {h.id for st in self.eco.settlements.values() for h in st.households}
        by_inv = defaultdict(float)
        for a in self.assets.values():
            if a.kind == "land":
                if a.acres <= 1e-9:
                    continue
                by_inv[a.inventory] += a.acres
                if a.inventory not in live and a.inventory not in self.eco.settlements:
                    bad.append({"invariant": "assets", "asset": a.id, "text": f"parcel in a closed inventory {a.inventory}"})
                if a.possessor != self.possessor_of(a.inventory):
                    bad.append({"invariant": "assets", "asset": a.id, "possessor": a.possessor, "expected": self.possessor_of(a.inventory)})
                if a.tenure != (a.owner if a.owner in self.entities else "free"):
                    bad.append({"invariant": "assets", "asset": a.id, "tenure": a.tenure, "owner": a.owner})
                if a.inventory in live and a.tenure == "free" and a.inventory in self.heads \
                        and a.owner in self.persons and a.owner != self.heads[a.inventory]:
                    bad.append({"invariant": "assets", "asset": a.id, "owner": a.owner, "head": self.heads[a.inventory]})
            elif a.inventory not in live and a.inventory not in self.eco.settlements:
                bad.append({"invariant": "assets", "asset": a.id, "text": f"{a.kind} asset of a closed inventory {a.inventory}"})
        for st in self.eco.settlements.values():
            if abs(st.demesne_acres - by_inv.get(st.id, 0.0)) > 0.01:
                bad.append({"invariant": "assets", "inventory": st.id, "economy": st.demesne_acres, "parcels": round(by_inv.get(st.id, 0.0), 3)})
            for h in st.households:
                if abs(h.land_acres - by_inv.get(h.id, 0.0)) > 0.01:
                    bad.append({"invariant": "assets", "inventory": h.id, "economy": h.land_acres, "parcels": round(by_inv.get(h.id, 0.0), 3)})
        return bad

    def asset_grain(self, h, hd: Person, source: str, rec: str):
        self.assets["grain:" + h.id] = Asset("grain:" + h.id, "grain", h.id, hd.id, h.id, "", "", "", source, rec)
        self.assets["goods:" + h.id] = Asset("goods:" + h.id, "goods", h.id, hd.id, h.id, "", "", "", source, rec)

    def entity(self, kind: str, eid: str, name: str, places: list, store: str, rec: str) -> Entity:
        spec = self.pack["entity"][kind]
        e = Entity(eid, kind, name, places, {}, [], store)
        self.entities[eid] = e
        e.record = self.record("entity_formed", f"{name} exists, by custom", [rec], entity=eid, entity_kind=kind)
        for o in spec["offices"]:
            e.offices[o] = Office(f"{eid}:{o}", eid, o, record=e.record)
        for r in spec["right"]:
            cr = self.record("right_claimed", f"{name} claims the right to {r['kind']} over {r['over']} ({r['source']})",
                             [e.record], right=f"{eid}:{r['kind']}", source=r["source"])
            rt = Right(f"{eid}:{r['kind']}", eid, r["kind"], r["type"], r["over"], r.get("delegated_from") or r["by"], r["source"], cr)
            e.rights.append(rt)
            self.rights[rt.id] = rt
        return e

    def appoint(self, e: Entity, office: str, p: Person | None, cause: str, how: str):
        o = e.offices[office]
        old = o.holder
        o.holder, o.since = (p.id if p else None), self.u
        if p is None:
            return self.record("office_vacant", f"the {office} of {e.name} is vacant ({how})", [cause], office=o.id, was=old)
        o.record = self.record("office_filled", f"{p.name} becomes {office} of {e.name} ({how})", [cause], office=o.id,
                               actor=p.id, was=old)
        return o.record

    def fill_reeve(self, e: Entity, cause: str):
        """The lord chooses a reeve from the tenants: whom he trusts, with a head for stores."""
        lord = self.holder(e.id, "lord")
        cands = [p for p in self.living() if self.is_member(p, e) and self.is_head(p) and p.age(self.u) >= 20
                 and not (lord and mind.recall(lord, "cheated", p.id) + mind.recall(lord, "heard_skim", p.id) >= 0.3)]
        if not cands:
            return self.appoint(e, "reeve", None, cause, "no one to appoint")
        if lord is None:
            return self.appoint(e, "reeve", max(cands, key=lambda c: (c.standing, c.id)), cause, "chosen by the tenants")
        opts = [{"id": f"appoint:{c.id}", "appeal": {}, "base": 0.8 * self.rel(lord.id, c.id)["trust"]
                 + 0.6 * c.skills["stewardship"] + 0.3 * c.standing} for c in cands]
        best, considered, why = mind.decide(self, lord, opts, RCtx(self, self.u, lord), (self.u, lord.id, "appoint"))
        pick = self.persons[best["id"].split(":", 1)[1]]
        d = self.record("decision", f"{lord.name} appoints {pick.name} reeve", [cause], actor=lord.id, target=pick.id,
                        situation="appoint", action="appoint", why="whom he trusts and thinks able", considered=considered[:4])
        self.opportunities[lord.id]["appoint"] += 1
        self.appoint(e, "reeve", pick, d, "appointed by the lord")

    def fill_by_standing(self, e: Entity, office: str, cause: str):
        cands = [p for p in self.living() if self.is_member(p, e) and p.age(self.u) >= 25 and self.is_head(p)]
        pick = max(cands, key=lambda c: (round(c.standing + 0.2 * c.skills["diplomacy"] + 0.001 * self.land(c), 4), c.id)) if cands else None
        self.appoint(e, office, pick, cause, "chosen by the members" if pick else "no one to choose")

    def total_grain(self) -> float:
        t = self.region.totals()
        return round(t["store_kg"] + t["lord_store_kg"], 1)

    # ------------------------------------------------------------ options from requirements

    def requirement(self, req: str, a: Person, t: Person | None, ctx: dict) -> tuple[str, str] | None:
        """None if the requirement holds, else (code, words): the code is machine-readable
        (`missing:<requirement>`), the words are for a reader."""
        def miss(words):
            return (f"missing:{req}", words)
        kind, _, arg = req.partition(":")
        if req == "able":
            return None if self.attr(a, "able") else miss("too weak or too young")
        if req == "delegated":
            r = ctx.get("right")
            d = self.delegated_to(r) if r else None
            return None if d and any(o.id == d.to_office for o in self.offices_of(a.id)) else miss("exercises no delegated right")
        if req.startswith("followers"):
            return None if len(self.followers(a)) >= float(req.split(">=")[1]) else miss("has no one to follow them")
        if req == "able_to_pay":
            o = ctx.get("order")
            ok = o and (o.what == "labour" and self.attr(a, "able") or o.what == "grain" and self.grain(self.head(a).id) >= o.qty)
            return None if ok else miss("has not got what is demanded")
        if req == "able_to_pay_part":
            o = ctx.get("order")
            return None if o and o.what == "grain" and self.grain(self.head(a).id) >= o.qty * 0.4 else miss("has too little to pay even part")
        if req == "can_substitute":
            o = ctx.get("order")
            return None if o and o.what == "grain" and self.is_head(a) and self.goods(a) >= o.qty else miss("has no goods to offer instead")
        if req == "order_is_new_right":
            o = ctx.get("order")
            return None if o and (o.right.source == "claim" or self.recog(a, o.right) < 0.4) else miss("the demand rests on custom they accept")
        if kind == "cond":
            return None if RCtx(self, self.u, a, t, ctx.get("extra")).test(arg) else miss(f"not so: {arg}")
        if kind in ("own", "use", "control"):
            thing, _, n = arg.partition(">=")
            n = float(n or 0)
            if kind == "own":
                if not self.is_head(a):
                    return miss(f"owns no {thing} (not the head of a household)")
                have = {"grain": self.grain(a.id), "goods": self.goods(a), "money": self.goods(a),
                        "land": self.owned_land(a)}[thing]
                return None if have >= n else miss(f"owns no {thing}" if have <= 0 else f"owns too little {thing}")
            if kind == "use":
                return None if self.grain(self.head(a).id) >= n else miss("has no grain at home")
            have = max([self.available(c) for c in self.controls(a)] or [0.0])
            return None if have >= n else miss(f"controls no store of {thing}")
        if kind == "right":
            return None if any(r.kind == arg for r in self.rights_of(a)) else miss(f"holds no right to {arg}")
        if kind == "righttype":
            return None if any(r.type == arg for r in self.rights_of(a)) else miss(f"holds no {arg} authority")
        if kind == "claimable":
            spec = self.pack["claimable"][arg]
            ents = [r.entity for r in self.rights_of(a) if self.entities.get(r.entity) and self.entities[r.entity].kind == spec["entity"]]
            if not ents:
                return miss(f"speaks for no {spec['entity']}")
            return None if f"{ents[0]}:{arg}" not in self.rights else miss(f"already claims {arg}")
        if kind == "access":
            if not self.attr(a, "able"):
                return miss("too weak to travel")
            if arg == "market":
                return None if self.region.meta[self.place(a)].get("market_reach") else miss("no market within reach")
            if arg == "court":
                return None if any(e.kind == "court" for e in self.entities.values()) else miss("no court to go to")
        if kind == "member":
            return None if self.member(a, arg) else miss(f"not a member of any {arg}")
        if kind == "recognise":
            ek, _, rk = arg.partition(".")
            e = self.member(a, ek) or next((x for x in self.entities.values() if x.kind == ek), None)
            if e is None:
                return miss(f"there is no {ek}")
            r = next((x for x in e.rights if x.kind == rk), None)
            return None if r and self.recog(a, r) >= 0.4 else miss(f"does not believe the {ek} may {rk}")
        if kind == "office":
            return None if self.offices_of(a.id) else miss("holds no office")
        if kind == "other":
            return miss(f"no one to turn to ({arg.replace('_', ' ')})")
        if self.security is not None:
            res = self.security.requirement(req, a, t, ctx)
            if res is not NotImplemented:
                return res
        if self.liv is not None:
            res = self.liv.requirement(req, a, t, ctx)
            if res is not NotImplemented:
                return res
        raise ValueError(f"unknown requirement {req}")

    def options(self, a: Person, sit: dict, t: Person | None = None, ctx: dict | None = None,
                others: dict | None = None) -> tuple[list[dict], list[dict]]:
        """The situation's actions this person can take now, and the ones they cannot, each with the
        requirement that failed (`{action, code, why}`)."""
        ctx = ctx or {}
        opts, cant = [], []
        for x in sit["actions"]:
            act = self.pack["action"][x]
            tt, missing = t, None
            for req in act.get("requires", []):
                if req.startswith("other:"):
                    tt = (others or {}).get(req[6:])
                    if tt is None:
                        missing = self.requirement(req, a, None, ctx)
                        break
                    continue
                missing = self.requirement(req, a, tt, ctx)
                if missing:
                    break
            if missing:
                cant.append({"action": x, "code": missing[0], "why": missing[1]})
            else:
                opts.append(act | {"id": x, "_t": tt})
        return opts, cant

    # ------------------------------------------------------------ the decision adapter

    def decide(self, a: Person, sid: str, t: Person | None = None, ctx: dict | None = None, others: dict | None = None,
               cause=(), extra: dict | None = None):
        """Find the options, record the ones that cannot be taken, let `mind.decide` choose, record the choice
        with what the person held at that moment."""
        sit = next(s for s in self.pack["situation"] if s["id"] == sid)
        opts, cant = self.options(a, sit, t, ctx, others)
        self.opportunities[a.id][sid] += 1
        for c in cant:
            self.could_not[a.id][f"{c['action']}: {c['why']}"] += 1
        if not opts:
            return None, None
        for o in opts:
            self.offered[a.id][o["id"]] += 1
        a.goal = self.goal(a)
        detail = {}
        best, considered, why = mind.decide(self, a, opts, RCtx(self, self.u, a, t, extra),
                                            (self.u, a.id, sid, t.id if t else ""), detail)
        self.chosen[a.id][best["id"]] += 1
        if self.security is not None:
            self.security.after_decide(a, sid, opts, best)
        tt = best.get("_t") or t
        if tt is not None:
            self.contacts[a.id].add(tt.id)
            self.contacts[tt.id].add(a.id)
        rid = self.record("decision", f"{a.name} chooses to {best['id'].replace('_', ' ')}" + (f" ({tt.name})" if tt else ""),
                          list(cause), actor=a.id, target=tt.id if tt else None, situation=sid, action=best["id"],
                          why=why, considered=considered, not_taken=detail.get("not_taken", ""), could_not=cant,
                          offered=[o["id"] for o in opts], holdings=self.snapshot(a),
                          requires=self.pack["action"][best["id"]].get("requires", []))
        self.stats[f"chose:{sid}:{best['id']}"] += 1
        return best | {"_t": tt}, rid

    def snapshot(self, p: Person) -> dict:
        """What the decider held at the moment of choosing (the first link of a holding -> option chain)."""
        h = self.is_head(p)
        return {"land": self.land(p) if h else 0.0, "grain": self.grain(p.id) if h else 0.0, "goods": self.goods(p) if h else 0.0,
                "offices": [o.id for o in self.offices_of(p.id)], "rights": [r.id for r in self.rights_of(p)],
                "followers": len(self.followers(p))}

    def goal(self, p: Person) -> str:
        if self.attr(p, "months_food") < 2:
            return "safety"
        g = mind.strongest(p, "grievance")
        if g and g.weight >= 0.6 and p.persona["temperament"] + p.persona["ambition"] - p.persona["morality"] > 0.4:
            return "revenge"
        if self.offices_of(p.id) and p.persona["ambition"] + p.persona["pride"] >= 1.0:
            return "authority"
        if p.persona["ambition"] >= 0.6:
            return "land" if p.skills["stewardship"] >= p.skills["martial"] else "standing"
        if p.persona["courage"] <= 0.3:
            return "safety"
        return "family" if p.persona["social"] >= 0.45 else "quiet life"

    # ------------------------------------------------------------ beliefs

    def learn(self, p: Person, tag: str, text: str, conf: float, source: str, cause: str, teller: str | None = None, true: bool = True):
        b = p.beliefs.get(tag)
        if b and b["accepted"] and b["confidence"] >= conf:
            return
        p.beliefs[tag] = {"text": text, "tags": [tag], "claims": {}, "accepted": conf >= 0.4, "confidence": round(conf, 3),
                          "source": source, "from": teller, "unit": self.u, "record": cause, "true": true}

    def gossip(self):
        byplace = defaultdict(list)
        for p in self.living():
            byplace[self.place(p)].append(p)
        for place, ps in byplace.items():
            for a in ps:
                if a.age(self.u) < 14 or self.roll("talk", a.id, self.u) > self.p["gossip_pairs"]:
                    continue
                b = ps[int(self.roll("talkto", a.id, self.u) * len(ps))]
                if b is a:
                    continue
                trust = self.rel(b.id, a.id)["trust"]
                sh = a.beliefs.get("shortage")
                if sh and sh["accepted"]:
                    self.learn(b, "shortage", sh["text"], sh["confidence"] * (0.5 + trust * 0.5), "gossip", sh["record"], a.id, sh["true"])
                for k, x in list(a.beliefs.items()):
                    if k.startswith("right:") and k in b.beliefs and k[6:] in self.rights:
                        nb = b.beliefs[k]["confidence"] + 0.1 * trust * (x["confidence"] - b.beliefs[k]["confidence"])
                        self.believe_right(b, self.rights[k[6:]], nb, "gossip", b.beliefs[k]["record"], a.id)
                for m in a.memories:
                    if m.kind in ("thief", "heard_thief", "saw_skim", "heard_skim") and m.about and m.about != b.id and m.weight > 0.3:
                        kind = "heard_skim" if "skim" in m.kind else "heard_thief"
                        mind.remember(b, kind, m.about, m.record, self.u, m.weight * trust * 0.6, m.text, m.true)
                        break
                if self.security is not None:
                    self.security.tell(a, b, trust)
                if self.liv is not None and self.liv.aid is not None:
                    self.liv.aid.tell(a, b, trust)

    # ------------------------------------------------------------ orders

    def issue(self, r: Right, issuer: Person, receiver: Person, what: str, qty: float, cause: str) -> Order:
        """Exercise a right: who acts, under which right (and delegation), on whom, for what. Resolved at once
        by the receiver's decision."""
        d = self.delegated_to(r)
        by_del = d.id if d and any(o.id == d.to_office for o in self.offices_of(issuer.id)) else None
        rid = self.record("order", f"{issuer.name} demands {qty:g} {'kg of grain' if what == 'grain' else 'days of work'} "
                          f"from {receiver.name}, by the right of {self.label(r.entity) if r.entity else 'a creditor'} to {r.kind}",
                          [cause, r.record], actor=issuer.id, target=receiver.id, right=r.id, delegation=by_del,
                          what=what, qty=round(qty, 1))
        o = Order(rid, r, issuer.id, receiver.id, what, round(qty, 1), self.u, rid)
        self.orders.append(o)
        self.duties[issuer.id]["issued"] += 1
        self.duties[receiver.id]["received"] += 1
        self.contacts[issuer.id].add(receiver.id)
        self.contacts[receiver.id].add(issuer.id)
        self.resolve(o)
        return o

    def fear(self, receiver: Person, o: Order) -> float:
        top = self.holder(o.right.entity, o.right.by) if o.right.entity else self.persons.get(o.issuer)
        force = 0.3 if top is not None and self.followers(top) else 0.0
        return round(min(1.0, force + mind.recall(receiver, "fear")), 3)

    def court_right(self) -> Right | None:
        return next((r for e in self.entities.values() if e.kind == "court" for r in e.rights if r.kind == "judge"), None)

    def dest(self, r: Right) -> str:
        return self.persons[r.holder_person].household if r.holder_person else self.entities[r.entity].store

    def pay(self, o: Order, qty: float, cause: str, why: str) -> float:
        rcv = self.persons[o.receiver]
        src = self.head(rcv).household
        if o.right.obligation:
            got = round(min(qty, self.available(src)), 1)
            if got > 0:
                self.eco.apply({"kind": "repay", "household": src, "obligation": o.right.obligation, "amount": got})
                self.record("grain_moved", f"{got:g} kg repaid by {rcv.name}", [cause], src=src, dst=self.dest(o.right), kg=got)
        else:
            got = self.move(src, self.dest(o.right), qty, cause, why)
        o.paid = round(o.paid + got, 1)
        self.record("order_outcome", f"{rcv.name} pays {got:g} kg of the {o.right.kind}", [cause], order=o.id, paid=got)
        return got

    def resolve(self, o: Order):
        rcv, iss = self.persons[o.receiver], self.persons[o.issuer]
        if rcv.id not in self.region.people:
            o.status = "void"
            return
        left = (self.food_for(rcv) - (o.qty if o.what == "grain" else 0)) / self.need_month(rcv)
        court = self.court_right()
        extra = {"recog": round(2 * self.recog(rcv, o.right) - 1, 3), "fear": self.fear(rcv, o),
                 "hardship": round(1 - max(0.0, min(1.0, left / 6)), 3),
                 "recog_court": round(2 * self.recog(rcv, court) - 1, 3) if court else 0.0}
        if self.security is not None and self.security.res is not None:
            extra.update(self.security.res.order_extra(rcv, o))
        best, d = self.decide(rcv, "order", iss, {"order": o, "right": o.right, "extra": extra}, cause=[o.record], extra=extra)
        if best is None:
            o.status = "refused"
            return self.refused(o, None)
        act = best["id"]
        if act == "comply":
            o.status = "complied"
            if o.what == "grain":
                self.pay(o, o.qty, d, f"{o.right.kind} paid")
            else:
                self.record("order_outcome", f"{rcv.name}'s household does its days on the demesne", [d], order=o.id, days=o.qty)
            self.shift_recog(rcv, o.right, 0.01, "complied", d)
        elif act == "comply_part":
            o.status = "part"
            self.pay(o, o.qty * 0.5, d, f"half the {o.right.kind}")
        elif act == "offer_goods":
            o.status = "substituted"
            self.move_goods(self.head(rcv).household, self.goods_dest(o.right), o.qty, d, f"goods instead of grain for the {o.right.kind}")
        elif act == "delay":
            o.delays += 1
            o.status = "delayed"
            if o.delays >= 2:
                o.status = "refused"
                return self.refused(o, d)
            self.later.append((self.u + 1, o))
        elif act == "conceal":
            o.status = "concealed"
            self.pay(o, o.qty * 0.3, d, "paid less, saying there was no more")
            df = self.security.res.detect_factor(rcv) if self.security is not None and self.security.res is not None else 1.0
            if self.roll("detect", o.id) < (0.15 + 0.4 * iss.persona["intellect"]) * df:
                mind.remember(iss, "cheated", rcv.id, d, self.u, 0.6, f"{rcv.name} hid grain from the {o.right.kind}")
                self.nudge(iss.id, rcv.id, "trust", -0.2)
                o.status = "refused"
                return self.refused(o, d)
        elif act == "refuse":
            o.status = "refused"
            mind.remember(iss, "grievance", rcv.id, d, self.u, 0.4, f"{rcv.name} refused the {o.right.kind}")
            return self.refused(o, d)
        elif act == "appeal_court":
            o.status = "appealed"
            self.court_cases.append({"kind": "right", "order": o, "by": rcv.id, "record": d})
        elif act == "flee":
            o.status = "fled"
            self.leave(rcv, d, "fled the demand")

    def goods_dest(self, r: Right) -> str:
        if r.holder_person:
            return self.persons[r.holder_person].household
        lord = self.holder(r.entity, r.by)
        return lord.household if lord else self.entities[r.entity].store

    def refused(self, o: Order, d: str | None):
        iss = self.persons[o.issuer]
        rcv = self.persons[o.receiver]
        if iss.id not in self.region.people or rcv.id not in self.region.people:
            return
        court = self.court_right()
        extra = {"recog_court": round(2 * self.recog(iss, court) - 1, 3) if court else 0.0}
        tenant = rcv if self.tenant_of(self.head(rcv)) == o.right.entity else None
        best, dd = self.decide(iss, "refused", rcv, {"order": o, "right": o.right}, others={"tenant": tenant},
                               cause=[o.record, d], extra=extra)
        if best is None:
            return
        act = best["id"]
        if act == "enforce":
            o.status = "enforced"
            f = 1.0
            if self.security is not None and self.security.res is not None and (o.right.entity or "").startswith("fellowship:"):
                f = self.security.res.enforce_factor()
            got = self.pay(o, o.qty - o.paid if f == 1.0 else round(f * (o.qty - o.paid), 1), dd, f"seized for the {o.right.kind}") if o.what == "grain" else 0.0
            for p in self.members(rcv.household):
                mind.remember(p, "fear", iss.id, dd, self.u, 0.5, f"{iss.name}'s men took our grain")
                mind.remember(p, "grievance", iss.id, dd, self.u, 0.5, f"{iss.name} seized from us")
                self.shift_recog(p, o.right, -0.08, "seized", dd)
            self.stats["seized_kg"] += got
        elif act == "refer_up":
            top = self.holder(o.right.entity, o.right.by)
            if top is not None and top is not iss:
                # the lord hears the reeve's account of the refusal, not the household's
                rep = self.record("report", f"{iss.name} tells {top.name} that {rcv.name} refused the {o.right.kind}", [dd],
                                  actor=iss.id, target=top.id, about=rcv.id)
                mind.remember(top, "grievance", rcv.id, rep, self.u, 0.3, f"{iss.name} says {rcv.name} refused the {o.right.kind}")
                o2 = Order(o.id, o.right, top.id, rcv.id, o.what, round(o.qty - o.paid, 1), self.u, rep, status="referred")
                self.orders.append(o2)
                self.duties[top.id]["issued"] += 1
                o.status = "referred"
                self.refused(o2, rep)
        elif act == "take_to_court":
            self.court_cases.append({"kind": "refusal", "order": o, "by": iss.id, "record": dd})
        elif act == "evict":
            self.evict(iss, rcv, o.right.entity, dd)
        elif act == "remit_this":
            o.status = "remitted"
            mind.remember(rcv, "gratitude", iss.id, dd, self.u, 0.5, f"{iss.name} let the {o.right.kind} go")
            self.nudge(rcv.id, iss.id, "trust", 0.1)
            if o.right.obligation:
                self.eco.apply({"kind": "forgive", "household": self.head(rcv).household, "obligation": o.right.obligation})
        else:
            o.status = "let be"
            self.shift_recog(rcv, o.right, -0.03, "refused without consequence", dd)

    # ------------------------------------------------------------ interventions (experiments only)

    def grant_plot(self, p: Person, acres: float, cause: str, oxen: float = 1.0, why: str = "inherits a plot from a kinsman"):
        """Give the head of p's household a plot carved from the manor's demesne (the same land, one inventory),
        held of the manor, with a share in a plough team. Without a manor the plot is freehold from common land."""
        man = next((e for e in self.entities.values() if e.kind == "manor"), None)
        h = self.hh(p)
        h.livestock += oxen
        if man is not None:
            sid = man.places[0]
            take = min(acres, self.eco.settlements[sid].demesne_acres)
            return self.move_land(sid, h.id, take, cause, why, owner=man.id,
                                  text=f"{p.name} {why}: {take:g} acres held of {man.name}, with a share in a team")
        a = self.new_parcel(h.id, acres, self.head(p).id, "cleared from the waste (experiment)", cause)
        h.land_acres += acres
        return self.record("possession_changed", f"{p.name} {why}: {acres:g} acres of freehold", [cause], parcels=[a.id],
                           dst=h.id, acres=acres, owner=a.owner, possessor=h.id)

    def take_plot(self, p: Person, cause: str, why: str = "the plot is taken back"):
        h = self.hh(p)
        acres = h.land_acres
        ox = h.livestock
        h.livestock = 0.0
        r = None
        for owner in sorted({a.owner for a in self.parcels(h.id)}):
            part = sum(a.acres for a in self.parcels(h.id) if a.owner == owner)
            dest = self.entities[owner].store if owner in self.entities else h.settlement
            r = self.move_land(h.id, dest, part, cause, why, only_owner=owner,
                               owner=None if owner in self.entities else "common",
                               text=f"{p.name} loses {part:g} of {acres:g} acres and the team share ({why})")
        if r is None:
            return None
        for m in self.members(h.id):
            mind.remember(m, "grievance", None, r, self.u, 0.6, "we lost our land")
        return r

    def evict(self, iss: Person, rcv: Person, eid: str, cause: str):
        h = self.hh(rcv)
        acres = sum(a.acres for a in self.parcels(h.id) if a.owner == eid)   # only what is held of the entity
        r = self.move_land(h.id, self.entities[eid].store, acres, cause, "eviction", only_owner=eid,
                           text=f"{rcv.name}'s household is put off {acres:g} acres; the land goes back to {self.label(eid)}")
        if r is None:
            return
        for p in self.members(h.id):
            mind.remember(p, "grievance", iss.id, r, self.u, 0.9, "we were put off our land")
            mind.remember(p, "fear", iss.id, r, self.u, 0.6, "the lord puts people off their land")
        self.stats["evictions"] += 1

    # ------------------------------------------------------------ the year's work

    def roster(self, hid: str, year: int):
        """The Economy reads who works each holding at harvest from the people who live there."""
        if hid not in self.heads:
            return None
        return [{"person": p.id, "age": p.age(self.u), "health": p.health} for p in self.members(hid) if not p.flags.get("follows")]

    def labour_call(self):
        """Before harvest: the labour right is exercised over each tenant; the days done are reported to the
        Economy, whose harvest works the demesne with them and with no one else."""
        fallow = S.param("fallow_share", self.eco.pick)
        done = Counter()
        for e in self.entities.values():
            if e.kind != "manor":
                continue
            lab = next(r for r in e.rights if r.kind == "labour")
            iss = self.exerciser(lab)
            if iss is None:
                continue
            s = self.eco.settlements[e.places[0]]
            tenants = [self.persons[pid] for hid, pid in sorted(self.heads.items())
                       if pid in self.region.people and self.persons[pid] is not iss and self.tenant_of(self.persons[pid]) == e.id]
            per = s.demesne_acres * (1 - fallow) * S.DAYS_PER_ACRE / max(1, len(tenants))
            for hd in tenants:
                o = self.issue(lab, iss, hd, "labour", round(per, 1), lab.record)
                if o.status == "complied":
                    done[s.id] += per
        for sid in self.eco.settlements:
            self.eco.apply({"kind": "work_done", "settlement": sid, "demesne_days": round(done[sid], 1)})
        self.stats["labour_days"] += sum(done.values())

    def after_harvest(self):
        """Read the harvest the Economy has just made: who saw their crop fail, what the reeve tells the lord."""
        y = self.u // 12
        q = self.eco.harvest_quality(y, REGION)
        if q["mult"] < 0.8:
            for hid in self.heads:
                for m in self.members(hid):
                    if m.age(self.u) >= 12 and self.eco.household(hid).land_acres > 0:
                        self.learn(m, "shortage", "the harvest has failed", 0.9, "saw", q["id"])
        for e in self.entities.values():
            if e.kind == "manor":
                self.report(e, q)

    def report(self, e: Entity, q: dict):
        """The reeve tells the lord what the demesne gave. The lord's belief about a dearth rests on this report;
        a reeve may report less and keep the difference, and neighbours may see his barn fill."""
        lord, reeve = self.holder(e.id, "lord"), self.holder(e.id, "reeve")
        if lord is None:
            return
        true_kg = self.available(e.store)
        told, src = true_kg, q["id"]
        if reeve is not None and reeve is not lord:
            best, d = self.decide(reeve, "report", lord, {}, cause=[q["id"]])
            if best and best["id"] == "report_less":
                kept = self.move(e.store, reeve.household, true_kg * 0.12, d, "kept back by the reeve")
                told = true_kg - kept
                self.stats["skimmed_kg"] += kept
                for p in self.living():
                    if self.place(p) == self.place(reeve) and p is not reeve and self.roll("saw_skim", p.id, self.u) < 0.15:
                        mind.remember(p, "saw_skim", reeve.id, d, self.u, 0.6, f"saw grain carried to {reeve.name}'s barn")
            src = d or src
        rep = self.record("report", f"the lord is told the manor's barn holds {told:.0f} kg", [src],
                          actor=reeve.id if reeve else None, target=lord.id, told_kg=round(told, 1), true_kg=round(true_kg, 1))
        last = lord.flags.get("told_kg")
        lord.flags["told_kg"] = round(told, 1)
        if q["mult"] < 0.8 or (last and told < 0.6 * last):
            self.learn(lord, "shortage", "the reeve reports a poor harvest", 0.85, "report", rep, reeve.id if reeve else None,
                       true=q["mult"] < 0.8)

    def trade_income(self):
        """MODEL GAP, stated plainly: trade beyond the hundred is not simulated. A trading household is given
        a fixed yearly income in goods (pack world.trade_income_kg) so that it has a livelihood at all; it
        is recorded as a ledger event caused by the config, never by anyone's decision."""
        for hid, kind in sorted(self.kinds.items()):
            if kind == "trade" and hid in self.heads and self.heads[hid] in self.region.people:
                h = self.eco.household(hid)
                amt = float(self.pack["world"].get("trade_income_kg", 0))
                h.goods_kg = round(h.goods_kg + amt, 1)
                self.record("trade_income", f"trade beyond the hundred brings {amt:g} kg in goods (model gap)",
                            ["config:realm_hundred:trade_income"], household=hid, goods=amt, model_gap=True)

    def michaelmas(self):
        """Render: exercised by whoever holds the office that exercises it (the reeve, by delegation from the
        lord) over each tenant, by the size of the holding, not by what the barn holds."""
        for e in self.entities.values():
            if e.kind != "manor":
                continue
            render = next(r for r in e.rights if r.kind == "render")
            iss = self.exerciser(render)
            if iss is None:
                continue
            remit = self.remitted.pop(e.id, None)
            for hid, pid in sorted(self.heads.items()):
                hd = self.persons[pid]
                if pid not in self.region.people or hd is iss or self.tenant_of(hd) != e.id:
                    continue
                if any(o.name == "reeve" for o in self.offices_of(hd.id)):
                    continue                          # the reeve is quit of render while in office
                qty = self.land(hd) * self.p["render_kg_acre"] * (0.5 if remit else 1.0)
                self.issue(render, iss, hd, "grain", qty, remit or render.record)

    def requisition(self, e: Entity, cause: str):
        r = self.rights[f"{e.id}:requisition"]
        iss = self.exerciser(r)
        if iss is None:
            return
        for hid, pid in sorted(self.heads.items()):
            hd = self.persons[pid]
            if pid not in self.region.people or hd is iss or self.tenant_of(hd) != e.id:
                continue
            self.issue(r, iss, hd, "grain", round(self.land(hd) * 10, 1), cause)

    # ------------------------------------------------------------ people's own troubles

    def find(self, a: Person, role: str) -> Person | None:
        """The other party an option needs, from what `a` can know: kin, neighbours whose barns are seen to be
        full, people seen asking for food. Never from hidden truth."""
        here = [p for p in self.living() if p.id != a.id and self.place(p) == self.place(a) and p.age(self.u) >= 16]
        heads = [p for p in here if self.is_head(p) and p.household != a.household]

        def seen(p):                       # a barn's fullness is visible to neighbours
            return self.grain(p.id)
        if role == "kin_with_grain":
            c = [p for p in heads if self.rel(a.id, p.id).get("kin") and seen(p) > 8 * self.need_month(p)]
        elif role == "lender":
            c = [p for p in heads if seen(p) > 10 * self.need_month(p) and self.rel(p.id, a.id)["trust"] >= 0.35]
        elif role == "land_buyer":
            c = [p for p in heads if self.goods(p) >= 60]
        elif role == "employer":
            c = [p for p in heads if seen(p) > 6 * self.need_month(p) and self.land(p) > 0]
        elif role == "store_nearby":
            c = [p for p in heads if seen(p) > 200]
        elif role == "borrower":
            c = [p for p in heads if self.known_hungry.get(p.household, -99) >= self.u - 3]
        elif role == "hungry_near":
            c = [p for p in here if self.known_hungry.get(p.household, -99) >= self.u - 3 and p.household != a.household]
        elif role == "landless":
            c = [p for p in self.living() if self.is_head(p) and p.age(self.u) >= 18 and self.land(p) < 5
                 and any(self.place(p) in e.places for e in self.entities.values() if e.kind == "manor")]
        elif role in ("can_pay_gift", "tenant"):
            return None
        elif self.security is not None and role in ("protector", "league_organiser", "lord_of_place"):
            return self.security.find(a, role)
        else:
            raise ValueError(role)
        if not c:
            return None
        c.sort(key=lambda p: (-self.rel(a.id, p.id)["trust"], p.id))
        rng = stable_rng(self.seed, "find", role, a.id, self.u)
        return c[0] if rng.random() < 0.6 else rng.choice(c)

    def roles(self, s: dict) -> set:
        return {r[6:] for x in s["actions"] for r in self.pack["action"][x].get("requires", []) if r.startswith("other:")}

    def troubles(self):
        for a in self.living():
            if a.age(self.u) < 16 or a.id not in self.region.people:
                continue
            c = RCtx(self, self.u, a)
            for s in self.pack["situation"]:
                if s.get("trigger") == "code":
                    continue
                if s["id"] == "dearth_in_office" and self.u - a.flags.get("dearth_done", -99) < 12:
                    continue
                if s["id"] == "surplus" and self.u % 3:
                    continue
                if s["id"] == "insecure" and self.u % 3 != 1:
                    continue
                if s["id"] == "oppressed" and self.u % 3 != 2:
                    continue
                if s["id"] == "hunger" and not self.is_head(a) and not (self.liv is not None and self.liv.cfg.get("all_adults")):
                    continue
                if not c.all(s.get("when")):
                    continue
                others = {r: self.find(a, r) for r in self.roles(s)}
                cause = [a.beliefs.get("shortage", {}).get("record")] if s["id"] == "dearth_in_office" else \
                    [f"fact:state:{s['id']}:{a.id}:{self.u}"]
                best, d = self.decide(a, s["id"], None, {}, others=others, cause=cause)
                if best:
                    self.act(a, best, d)
                break

    def lend(self, src: str, dst: str, qty: float, cause: str) -> tuple[float, str | None]:
        """A loan through the Economy's own lend: grain moves and an obligation is created on the borrower."""
        q = round(min(qty, self.available(src)), 1)
        if q <= 0:
            return 0.0, None
        due = self.u // 12 + (1 if self.u % 12 + 1 >= S.MICHAELMAS else 0)
        r = self.eco.apply({"kind": "lend", "from": src, "to": dst, "amount": q, "due_year": due, "cause": cause})
        self.record("grain_moved", f"{q:g} kg lent by {self.label_inv(src)} to {self.label_inv(dst)}, due at Michaelmas {due}",
                    [cause], src=src, dst=dst, kg=q, obligation=r["effect"]["obligation"])
        return q, r["effect"]["obligation"]

    def act(self, a: Person, best: dict, d: str):
        x, t = best["id"], best.get("_t")
        if self.security is not None and x in SECURITY_ACTIONS:
            return self.security.act(a, best, d)
        if x == "ask_the_pool" and self.liv is not None and self.liv.aid is not None:
            return self.liv.aid.act(a, best, d)
        hd = self.head(a)
        need = self.need_month(a)
        if self.liv is not None and x in HOUSEHOLD_REQUESTS:
            self.liv.asked[a.household] = self.u
        if x in ("beg", "ask_kin", "petition_lord", "petition_community"):
            self.known_hungry[a.household] = self.u
            giver, store = t, None
            if x == "beg":
                giver = self.find(a, "store_nearby")
            elif x == "petition_lord":
                man = self.member(a, "manor")
                giver, store = (self.holder(man.id, "lord"), man.store) if man else (None, None)
            elif x == "petition_community":
                com = self.member(a, "community")
                giver, store = (self.holder(com.id, "elder"), com.store) if com else (None, None)
            if giver is None or giver is a:
                return
            store = store or giver.household
            ok = store in self.controls(giver) and self.available(store) >= 60
            gb, gd = self.decide(giver, "begged", a, {}, cause=[d]) if ok else (None, None)
            if gb and gb["id"] == "give":
                kg = self.p["relief_kg"] if x.startswith("petition") else self.p["alms_kg"] * (2 if x == "ask_kin" else 1)
                got = self.move(store, hd.household, kg, gd, "given to the hungry")
                mind.remember(a, "gratitude", giver.id, gd, self.u, 0.5, f"{giver.name} fed us")
                self.nudge(a.id, giver.id, "trust", 0.08)
                if x.startswith("petition"):
                    eid = next(e.id for e in self.entities.values() if e.store == store)
                    self.relief[eid] += got
                    for r in self.entities[eid].rights:
                        self.shift_recog(a, r, 0.04, "relieved", gd)
            else:
                mind.remember(a, "grievance", giver.id, gd or d, self.u, 0.25, f"{giver.name} refused us")
                self.nudge(a.id, giver.id, "trust", -0.08)
                self.stats[f"refused_help:{x}"] += 1
        elif x == "borrow" and t is not None:
            got, ob = self.lend(self.head(t).household, hd.household, 3 * need, d)
            if got:
                r = Right(f"debt:{ob}", "", "repay", "economic", hd.household, "creditor", "contract", d,
                          holder_person=self.head(t).id, obligation=ob)
                self.rights[r.id] = r
                self.debts.append(r)
                self.believe_right(a, r, 0.6 + 0.3 * (a.persona["morality"] - 0.5), "agreed", d)
        elif x == "sell_land" and t is not None:
            part = min(self.owned_land(hd), 4.0)       # only land the seller owns can be sold
            price = round(part * 15, 1)
            paid = self.move_goods(self.head(t).household, hd.household, price, d, "price of land") if part > 0 else 0.0
            if part > 0 and paid >= price * 0.9:
                self.move_land(hd.household, t.household, part, d, "sold", owner=self.head(t).id, only_owner=hd.id,
                               text=f"{hd.name} sells {part:g} acres to {self.head(t).name}")
                self.stats["land_sold"] += part
        elif x == "buy_grain":
            self.buy(hd, need * 3, d)
        elif x == "work_for_food" and t is not None:
            self.move(self.head(t).household, hd.household, need, d, "food for a month's work")
        elif x == "steal" and t is not None:
            self.steal(a, t, d)
        elif x == "move_away":
            if self.liv is not None and not self.is_head(a):
                self.liv.depart(a, d, "went away alone to look for food")
            else:
                self.leave(a, d, "went away to look for food")
        elif x == "sell_grain":
            ent = [c for c in self.controls(a) if c != hd.household]
            src = hd.household if self.grain(hd.id) >= 200 or not ent else ent[0]
            surplus = self.available(src) - (8 * need if src == hd.household else 0)
            self.market_offers.append([src, round(max(0, surplus) * 0.3, 1), 1.0, d, hd.household])
        elif x == "lend_grain" and t is not None:
            got, ob = self.lend(hd.household, self.head(t).household, 3 * self.need_month(t), d)
            if got:
                r = Right(f"debt:{ob}", "", "repay", "economic", self.head(t).household, "creditor", "contract", d,
                          holder_person=hd.id, obligation=ob)
                self.rights[r.id] = r
                self.debts.append(r)
                mind.remember(t, "gratitude", a.id, d, self.u, 0.5, f"{a.name} lent us grain")
        elif x == "give_alms" and t is not None:
            self.move(hd.household, self.head(t).household, self.p["alms_kg"] * 3, d, "alms")
            mind.remember(t, "gratitude", a.id, d, self.u, 0.4, f"{a.name} gave us alms")
            a.standing = round(clamp(a.standing + 0.02), 3)
        elif x in ("open_store", "remit_render", "hold_to_custom", "claim_requisition", "collect_for_relief", "wait_and_see", "sell_dear"):
            a.flags["dearth_done"] = self.u
            self.policy(a, x, d)
        elif x == "grant_land" and t is not None:
            for e in self.entities.values():
                if e.kind == "manor" and any(r.kind == "tenure" for r in self.rights_of(a) if r.entity == e.id):
                    s = self.eco.settlements[e.places[0]]
                    free = round(s.demesne_acres - self.demesne0[s.id], 1)
                    if free > 0:
                        self.move_land(s.id, t.household, free, d, "granted", owner=e.id,
                                       text=f"{a.name} grants {free:g} acres to {self.head(t).name}, held of {e.name}")
                        mind.remember(t, "gratitude", a.id, d, self.u, 0.6, f"{a.name} gave us land")
        elif x == "add_to_demesne":
            for e in self.entities.values():
                if e.kind == "manor":
                    self.demesne0[e.places[0]] = self.eco.settlements[e.places[0]].demesne_acres

    def policy(self, a: Person, x: str, d: str):
        self.stats[f"policy:{x}"] += 1
        if x == "sell_dear":
            for c in self.controls(a):
                if self.available(c) >= 500:
                    self.market_offers.append([c, round(self.available(c) * 0.3, 1), 1.5, d, self.head(a).household])
                    break
            return
        for r in self.rights_of(a):
            e = self.entities.get(r.entity)
            if e is None:
                continue
            hungry = sorted(hid for hid, u in self.known_hungry.items() if u >= self.u - 6 and hid in self.heads
                            and self.eco.household(hid).settlement in e.places and self.heads[hid] in self.region.people)
            if x == "open_store" and r.kind == "dispose" and e.kind == "manor":
                for hid in hungry:
                    kg = self.move(e.store, hid, self.p["relief_kg"], d, "relief from the manor's store")
                    self.relief[e.id] += kg
                    for m in self.members(hid):
                        mind.remember(m, "gratitude", a.id, d, self.u, 0.5, "the lord opened his barn")
                        for rr in e.rights:
                            self.shift_recog(m, rr, 0.05, "relieved", d)
            elif x == "remit_render" and r.kind == "remit":
                self.remitted[e.id] = d
            elif x == "claim_requisition" and r.kind == "tenure" and f"{e.id}:requisition" not in self.rights:
                spec = self.pack["claimable"]["requisition"]
                cr = self.record("right_claimed", f"{a.name} claims a new right for {e.name}: to requisition grain in a dearth",
                                 [d], actor=a.id, right=f"{e.id}:requisition", source="claim")
                rt = Right(f"{e.id}:requisition", e.id, "requisition", spec["type"], spec["over"], spec["delegated_from"], "claim", cr)
                e.rights.append(rt)
                self.rights[rt.id] = rt
                self.delegations[f"del:{rt.id}"] = Delegation(f"del:{rt.id}", rt.id, f"{e.id}:lord", f"{e.id}:reeve",
                                                              "tenants of the manor", self.u, record=cr)
                for p in self.living():
                    self.believe_right(p, rt, spec["start_recognition"] + 0.3 * (p.persona["loyalty"] - 0.5), "claim", cr)
                self.requisition(e, cr)
            elif x == "collect_for_relief" and r.kind == "collect":
                for p in self.living():
                    if self.is_head(p) and p is not a and self.is_member(p, e) and self.grain(p.id) > 10 * self.need_month(p):
                        self.issue(r, a, p, "grain", round(0.05 * self.grain(p.id), 1), d)
                for hid in hungry:
                    self.relief[e.id] += self.move(e.store, hid, self.p["relief_kg"], d, "relief from the common chest")

    def steal(self, a: Person, t: Person, d: str):
        hd = self.head(a)
        victim = self.head(t)
        got = self.move(victim.household, hd.household, 60, d, "stolen")
        if not got:
            return
        self.stats["thefts"] += 1
        seen = self.roll("seen", d) < 0.3
        if seen:
            mind.remember(victim, "thief", a.id, d, self.u, 0.9, f"{a.name} was seen at our barn")
            suspect, true = a, True
        elif self.roll("noticed", d) < 0.7:
            pool = [p for p in self.living() if p.id != victim.id and self.place(p) == self.place(victim) and p.age(self.u) >= 14]
            ws = [0.05 + mind.reputation(self.pack, victim, p.id, "thief")[0] + mind.recall(victim, "heard_thief", p.id)
                  + (0.6 if self.hh(p).land_acres <= 0 else 0) + (0.3 if p.id == a.id else 0) for p in pool]
            suspect = stable_rng(self.seed, "suspect", d).choices(pool, ws)[0] if pool else None
            true = suspect is a
            if suspect:
                mind.remember(victim, "thief", suspect.id, d, self.u, 0.5, f"suspects {suspect.name} took our grain", true)
        else:
            return
        if suspect is None:
            return
        self.stats["suspect_true" if true else "suspect_false"] += 1
        best, dd = self.decide(victim, "wronged", suspect, {}, cause=[d])
        if best is None:
            return
        x = best["id"]
        case = {"kind": "theft", "accused": suspect.id, "by": victim.id, "record": dd, "true": true, "seen": seen}
        if x == "accuse_at_court":
            self.court_cases.append(case)
        elif x == "complain_to_lord":
            man = self.member(victim, "manor")
            lord = self.holder(man.id, "lord") if man else None
            if lord is not None:
                self.judge(lord, case, man)
        elif x == "raise_hue":
            if true and self.roll("hue", dd) < 0.6:
                self.move(suspect.household, victim.household, 60, dd, "taken back by the hue")
            for p in self.living():
                if self.place(p) == self.place(victim) and p.age(self.u) >= 16:
                    mind.remember(p, "heard_thief", suspect.id, dd, self.u, 0.5, f"the hue was raised against {suspect.name}", true)
            if not true:
                mind.remember(suspect, "grievance", victim.id, dd, self.u, 0.7, f"{victim.name} raised the hue on me for nothing")
        elif x == "seize_back":
            self.move(suspect.household, victim.household, 60, dd, "seized back")
            if not true:
                mind.remember(suspect, "grievance", victim.id, dd, self.u, 0.8, f"{victim.name} robbed me, calling me a thief")

    def court(self):
        ent = next((e for e in self.entities.values() if e.kind == "court"), None)
        cases, self.court_cases = self.court_cases, []
        if ent is None:
            return
        judge = self.holder(ent.id, "hundredman")
        if judge is None:
            return
        for c in cases:
            self.judge(judge, c, ent)

    def judge(self, judge: Person, c: dict, ent: Entity):
        self.stats[f"cases:{ent.kind}:{c['kind']}"] += 1
        if c["kind"] == "theft":
            acc = self.persons[c["accused"]]
            if acc.id not in self.region.people:
                return
            ev = (0.8 if c["seen"] else 0.35) + 0.5 * mind.recall(judge, "heard_thief", acc.id) + 0.3 * mind.recall(judge, "thief", acc.id)
            ev += 0.2 if self.hh(acc).land_acres <= 0 else -0.3
            best, d = self.decide(judge, "case", acc, {}, cause=[c["record"]], extra={"evidence": round(min(1.0, ev) * 2 - 1, 3)})
            if best is None:
                return
            victim = self.persons[c["by"]]
            if best["id"] == "convict":
                self.stats["convictions_true" if c["true"] else "convictions_false"] += 1
                fine = next((r for r in ent.rights if r.kind in ("fine", "justice")), None)
                where = self.place(acc)                  # he may flee the fine before the news spreads
                if fine is not None:
                    self.issue(fine, judge, acc, "grain", 40.0, d)
                for p in self.living():
                    if self.place(p) == where:
                        mind.remember(p, "heard_thief", acc.id, d, self.u, 0.6, f"{acc.name} was found a thief", c["true"])
                if not c["true"]:
                    mind.remember(acc, "grievance", judge.id, d, self.u, 0.8, "convicted for what I did not do")
                    for r in ent.rights:
                        self.shift_recog(acc, r, -0.15, "wrongly convicted", d)
                for r in ent.rights:
                    self.shift_recog(victim, r, 0.05, "justice done", d)
            else:
                self.stats["acquittals"] += 1
                for r in ent.rights:
                    self.shift_recog(victim, r, -0.05, "no justice", d)
        else:
            o: Order = c["order"]
            rcv, iss = self.persons[o.receiver], self.persons[o.issuer]
            if rcv.id not in self.region.people or iss.id not in self.region.people:
                return
            # is the demand rightful? the judge's own belief in the right, and whom he trusts more
            ev = 2 * self.recog(judge, o.right) - 1 + 0.4 * (self.rel(judge.id, iss.id)["trust"] - self.rel(judge.id, rcv.id)["trust"])
            best, d = self.decide(judge, "case", rcv, {}, cause=[c["record"], o.record], extra={"evidence": round(max(-1, min(1, ev)), 3)})
            if best is None:
                return
            upheld = best["id"] == "convict"
            self.stats[f"ruling:{o.right.kind}:{'upheld' if upheld else 'struck'}"] += 1
            r = self.record("ruling", f"the hundred court {'upholds' if upheld else 'strikes down'} the {o.right.kind} demanded of {rcv.name}",
                            [d], actor=judge.id, target=rcv.id, right=o.right.id, upheld=upheld, order=o.id)
            o.status = "upheld" if upheld else "struck"
            if c.get("league") and self.security is not None and self.security.res is not None:
                self.security.res.ruled(c, upheld, r)
            for p in self.living():
                if self.is_member(p, ent):
                    self.shift_recog(p, o.right, 0.08 if upheld else -0.12, "court ruling", r)
            if upheld:
                self.issue(o.right, iss, rcv, o.what, round(o.qty - o.paid, 1), r)
            else:
                mind.remember(rcv, "gratitude", judge.id, r, self.u, 0.5, "the court stood by me")
                mind.remember(iss, "grievance", judge.id, r, self.u, 0.3, "the court overruled me")

    def debts_due(self):
        due, self.debts = self.debts, []
        for r in due:
            cre = self.persons.get(r.holder_person)
            dp = self.persons.get(self.heads.get(r.over, ""))
            if cre is None or dp is None or cre.id not in self.region.people or dp.id not in self.region.people:
                continue
            ob = next((o for o in self.eco.household(r.over).obligations if o.id == r.obligation), None)
            if ob is None or ob.amount <= 0:
                continue
            self.issue(r, cre, dp, "grain", ob.amount, r.record)

    def buy(self, hd: Person, want: float, cause: str):
        if self.security is not None and not self.security.trip(hd, want, cause):
            return                                   # robbed on the road: nothing bought
        self.market_demand += want
        for off in self.market_offers:
            src, kg, mult, rec, purse = off
            if kg <= 0 or want <= 0 or src == hd.household or purse == hd.household:
                continue
            if not self.inventory_exists(src) or not self.inventory_exists(purse):
                continue                             # the seller's household has gone since it offered
            pr = self.price * mult
            q = min(kg, want, self.goods(hd) / pr)
            if q < 5:
                continue
            got = self.move(src, hd.household, q, cause, "bought at market")
            self.move_goods(hd.household, purse, round(got * pr, 1), cause, "paid at market")
            off[1] = round(kg - got, 1)
            want -= got
            self.stats["bought_kg"] += got
        if want > 0 and self.goods(hd) > 5:
            # what the local market cannot supply comes from outside the hundred, dearer: grain enters the
            # region and goods leave it (the mirror of the Economy selling a surplus into goods at harvest)
            pr = self.price * self.p["import_markup"]
            q = round(min(want, self.goods(hd) / pr), 1)
            if q >= 5:
                h = self.hh(hd)
                h.goods_kg = round(h.goods_kg - q * pr, 1)
                h.store_kg = round(h.store_kg + q, 1)
                self.imported += q
                self.record("grain_imported", f"{hd.name} buys {q:g} kg brought from outside the hundred", [cause],
                            dst=hd.household, kg=q, goods=round(q * pr, 1))
                want -= q
        if want > 0:
            self.stats["market_unmet_kg"] += want

    def leave(self, p: Person, cause: str, why: str):
        """A household leaves the hundred with its grain and goods; the Economy gives its land back to the
        settlement's demesne (common land where there is no lord)."""
        hid = p.household
        group = list(self.members(hid))
        r = self.record("left", f"{p.name}" + (f" and {len(group) - 1} others" if len(group) > 1 else "") + f" leave the hundred ({why})",
                        [cause], actor=p.id, household=hid, people=[m.id for m in group])
        h = self.eco.household(hid)
        self.carried += h.store_kg
        h.store_kg = 0.0
        h.goods_kg = 0.0
        acres = h.land_acres
        for m in group:
            self.release_offices(m, r)
            if self.security is not None:
                self.security.gone(m, r)
            self.eco.apply({"kind": "migrate", "person": m.id, "household": hid})
            self.region.people.pop(m.id, None)
            m.away, m.away_since = "left", self.u
            self.stats["left"] += 1
        if not any(x.id == hid for x in self.eco.settlements[h.settlement].households):
            self.heads.pop(hid, None)             # the Economy closed the empty household
        if hid not in self.heads:
            # the Economy has already put the acreage into the settlement's own land; the parcels follow it.
            # A freehold keeps its owner (now absent); land held of an entity stays the entity's.
            if acres:
                self.move_land(hid, h.settlement, acres, r, "left behind", economy=False)
            for k in ("grain", "goods"):
                a = self.assets.pop(f"{k}:{hid}", None)
                if a:
                    self.record("asset_closed", f"the {k} of a household that has gone", [r], asset=a.id)

    # ------------------------------------------------------------ the month

    def hunger(self):
        """A household whose year's food is used up before the harvest goes hungry this month; health falls.
        A lord's household may eat from the manor's store he disposes of (an exercise of that right)."""
        for hid in sorted(self.heads):
            ms = self.members(hid)
            if not ms:
                continue
            h = self.eco.household(hid)
            hd = self.persons[self.heads[hid]]
            short = self.eaten(h) - h.store_kg
            if short > 0:
                for c in self.controls(hd):
                    if c != hid and c in self.eco.settlements and self.available(c) > 0:
                        self.move(c, hid, short + h.mouths() * self.need_year() / 12, f"fact:dispose:{c}:{self.u}",
                                  "the lord's household fed from the manor's store")
                        short = self.eaten(h) - h.store_kg
                        break
            sev = min(1.0, short / max(1.0, h.mouths() * self.need_year() / 12)) if short > 0 else 0.0
            for m in ms:
                if short > 0:
                    self.hungry[m.id] += 1
                    m.counters["hunger_streak"] = m.counters.get("hunger_streak", 0) + 1
                    m.health = round(max(0.0, m.health - self.p["starve_health"] * (0.4 + 0.6 * sev)), 3)
                    mind.remember(m, "fear", None, f"fact:hunger:{hid}:{self.u}", self.u, 0.2, "hunger")
                else:
                    m.counters["hunger_streak"] = 0
                    m.health = round(min(1.0, m.health + 0.04), 3)

    def mortality(self):
        for p in self.living():
            age = p.age(self.u)
            q = 0.0006 * math.exp(0.085 * (age - 30)) / 12 + (0.004 if age < 5 else 0)
            if p.health <= 0.05 or self.roll("die", p.id, self.u) < q * (1 + 6 * (1 - p.health)):
                cause = "hunger" if p.health <= 0.3 else "age or sickness"
                p.died, p.death_cause = self.u, cause
                r = self.record("death", f"{p.name} dies ({cause})", [f"fact:health:{p.id}:{self.u}"], actor=p.id)
                self.stats[f"died:{cause}"] += 1
                self.eco.apply({"kind": "death", "person": p.id, "household": p.household})
                self.region.people.pop(p.id, None)
                self.inherit(p, r)
                if self.security is not None:
                    self.security.gone(p, r)

    def inherit(self, p: Person, cause: str):
        hid = p.household
        nh = None
        if self.heads.get(hid) == p.id:
            live = [m for m in self.members(hid) if m.age(self.u) >= 14]
            sp = self.persons.get(p.spouse) if p.spouse else None
            kids = [m for m in live if m.id in p.children]
            nh = sp if sp and sp.id in self.region.people else (max(kids, key=lambda k: (k.age(self.u), k.id)) if kids else
                                                               (max(live, key=lambda k: (k.age(self.u), k.id)) if live else None))
            if nh is None and self.members(hid):
                nh = max(self.members(hid), key=lambda k: (k.age(self.u), k.id))
            if nh is not None:
                self.heads[hid] = nh.id
                moved = []
                for a in [self.assets.get(f"grain:{hid}"), self.assets.get(f"goods:{hid}"), *self.parcels(hid)]:
                    if a and a.owner == p.id:
                        a.owner, a.source, a.record = nh.id, "inherit", cause
                        moved.append(a.id)
                self.record("ownership_changed", f"{nh.name} heads the household and inherits its holdings", [cause],
                            household=hid, owner=nh.id, assets=moved)
            else:
                r = self.record("household_ended", "the household dies out", [cause], household=hid)
                # escheat: land held of an entity goes back to it; a freehold with no heir to the lord of the
                # place if there is one, else to the common land of the village
                sid = self.eco.household(hid).settlement
                lord = next((e.id for e in self.entities.values() if e.kind == "manor" and e.places[0] == sid), None)
                for owner in sorted({a.owner for a in self.parcels(hid)}):
                    part = sum(a.acres for a in self.parcels(hid) if a.owner == owner)
                    new = None if owner in self.entities else (lord or "common")
                    self.move_land(hid, sid, part, r, "escheat: no heir", owner=new, only_owner=owner)
        self.release_offices(p, cause, nh)

    def release_offices(self, p: Person, cause: str, heir: Person | None = None):
        for o in self.offices_of(p.id):
            e = self.entities[o.entity]
            if e.kind == "fellowship":
                continue                          # the fellowship's members choose (protection.Security.gone)
            self.appoint(e, o.name, None, cause, "holder gone")
            if o.name == "lord":
                if heir is not None and heir.id in self.region.people:
                    self.appoint(e, "lord", heir, cause, "inherited the lordship")
            elif o.name == "reeve":
                self.fill_reeve(e, cause)
            else:
                self.fill_by_standing(e, o.name, cause)

    def doubts(self):
        """Delegation can be revoked: a lord who has come to believe his reeve cheats him may dismiss him."""
        for e in self.entities.values():
            if e.kind != "manor":
                continue
            lord, reeve = self.holder(e.id, "lord"), self.holder(e.id, "reeve")
            if not lord or not reeve:
                continue
            heard = mind.recall(lord, "heard_skim", reeve.id) + mind.recall(lord, "cheated", reeve.id)
            if heard < 0.3:
                continue
            opts = [{"id": "dismiss_reeve", "appeal": {"temperament": 0.5, "pride": 0.4, "loyalty": -0.3}, "base": -0.2 + heard},
                    {"id": "keep_reeve", "appeal": {"loyalty": 0.5}, "base": 0.3 + 0.5 * self.rel(lord.id, reeve.id)["trust"]}]
            self.opportunities[lord.id]["doubt_reeve"] += 1
            best, considered, why = mind.decide(self, lord, opts, RCtx(self, self.u, lord, reeve), (self.u, lord.id, "doubt"))
            m = mind.strongest(lord, "heard_skim", reeve.id) or mind.strongest(lord, "cheated", reeve.id)
            d = self.record("decision", f"{lord.name} chooses to {best['id'].replace('_', ' ')} ({reeve.name})", [m.record if m else ""],
                            actor=lord.id, target=reeve.id, situation="doubt_reeve", action=best["id"], why=why, considered=considered)
            self.chosen[lord.id][best["id"]] += 1
            if best["id"] == "dismiss_reeve":
                self.stats["reeves_dismissed"] += 1
                # the delegation is to the office, not to the man: it stays with whoever is reeve next
                self.appoint(e, "reeve", None, d, "dismissed by the lord")
                mind.remember(reeve, "grievance", lord.id, d, self.u, 0.7, "dismissed as reeve")
                self.fill_reeve(e, d)
            else:
                for mm in lord.memories:
                    if mm.about == reeve.id and mm.kind in ("heard_skim", "cheated"):
                        mm.weight *= 0.5

    def month(self, ctx: dict):
        """One month of the realm, run inside the regional decisions phase on the month's last week."""
        self.u = ctx["year"] * 12 + ctx["month"] - 1
        m = ctx["month"]
        self.market_offers = [o for o in self.market_offers if o[1] > 0]
        redo, self.later = [o for t, o in self.later if t <= self.u], [(t, o) for t, o in self.later if t > self.u]
        for o in redo:
            self.resolve(o)
        if m == 8:
            self.labour_call()
        if m == S.MICHAELMAS:
            self.after_harvest()
        if m == 10:
            self.michaelmas()
            self.trade_income()
            self.debts_due()
        self.troubles()
        if self.security is not None:
            self.security.month()
        if self.liv is not None:
            self.liv.month()
        if m % self.p["court_every"] == 1:
            self.court()
        self.doubts()
        self.gossip()
        self.hunger()
        self.mortality()
        for p in self.living():
            mind.fade(p)
        supply = sum(o[1] for o in self.market_offers)
        self.price = round(min(4.0, max(0.6, 1 + (self.market_demand - supply) / max(200.0, supply))), 3)
        self.market_demand = 0.0
        if m == 12 and self.eco.harvest_quality(self.u // 12, REGION)["mult"] >= 0.8:
            for p in self.living():
                sh = p.beliefs.get("shortage")
                if sh and sh["accepted"] and self.u - sh["unit"] > 9:
                    sh["accepted"] = False

    def run(self, hooks: dict | None = None):
        """Run on the regional clock: the realm's month runs in the decisions phase of each month's last week.
        `hooks` maps a month unit to fn(realm), run before that month (interventions for experiments)."""
        from ..region.run import Run
        hooks = dict(hooks or {})

        def step(run, ctx):
            if not ctx["month_ends"]:
                return
            u = ctx["year"] * 12 + ctx["month"] - 1
            if u in hooks:
                self.u = u
                hooks[u](self)
            self.month(ctx)

        def audit(run, ctx):
            if ctx["month_ends"]:
                run.violations += [dict(v, year=ctx["year"], month=ctx["month"]) for v in self.reconcile()]

        hk = {"decisions": [step], "records": [audit]}
        if self.liv is not None:
            hk["world"] = [lambda run, ctx: self.liv.week(ctx)]
        self.run_ = Run(self.region, hooks=hk).run(*self.years)
        return self

    # ------------------------------------------------------------ checks and summaries

    def exercised(self) -> dict:
        """Per right: claimed (its record), recognised (mean and spread of the beliefs of those it binds) and
        exercised (orders by outcome). Power is what is exercised and complied with, not what is claimed."""
        out = {}
        for r in self.rights.values():
            if r.holder_person:
                continue
            e = self.entities[r.entity]
            bound = [p for p in self.living() if self.is_member(p, e)] if r.over not in ("store", "convicted") else []
            st = Counter(o.status for o in self.orders if o.right.id == r.id)
            n = sum(st.values())
            vals = [self.recog(p, r) for p in bound]
            out[r.id] = {"source": r.source, "recognised_mean": round(sum(vals) / len(vals), 3) if vals else None,
                         "recognised_spread": round(max(vals) - min(vals), 3) if vals else None, "orders": n,
                         **{k.replace(" ", "_"): st[k] for k in ("complied", "part", "substituted", "delayed", "concealed", "refused",
                                                                "referred", "enforced", "appealed", "upheld", "struck",
                                                                "remitted", "fled", "let be")},
                         "compliance": round((st["complied"] + 0.5 * st["part"] + st["substituted"]) / n, 3) if n else None}
        return out

    def summary(self) -> dict:
        grain = sorted(self.grain(pid) for hid, pid in self.heads.items() if pid in self.region.people and self.kinds[hid] != "lordship")
        n, tot = len(grain), sum(grain)
        gini = (sum((2 * i - n + 1) * g for i, g in enumerate(grain)) / (n * tot)) if n and tot else 0.0
        return {"people": len(self.persons), "alive": len(self.region.people), "died_hunger": self.stats["died:hunger"],
                "died_other": self.stats["died:age or sickness"], "left": self.stats["left"],
                "hunger_months": sum(self.hungry.values()), "thefts": self.stats["thefts"],
                "false_suspects": self.stats["suspect_false"], "convictions_true": self.stats["convictions_true"],
                "convictions_false": self.stats["convictions_false"], "evictions": self.stats["evictions"],
                "relief_kg": round(sum(self.relief.values()), 1), "seized_kg": round(self.stats["seized_kg"], 1),
                "skimmed_kg": round(self.stats["skimmed_kg"], 1), "reeves_dismissed": self.stats["reeves_dismissed"],
                "bought_kg": round(self.stats["bought_kg"], 1), "grain_gini": round(gini, 3), "orders": len(self.orders),
                "policies": {k[7:]: v for k, v in sorted(self.stats.items()) if k.startswith("policy:")},
                "violations": len(self.run_.violations) if hasattr(self, "run_") else None,
                "digest": self.region.digest(), "records": len(self.region.ledger)}

    def rank(self, p: Person) -> str:
        """A description read off holdings, for reports only: nothing in the simulation reads it."""
        offs = [o.name for o in self.offices_of(p.id)]
        if offs:
            return "+".join(sorted(offs))
        if p.flags.get("follows"):
            return "follower"
        if self.hh(p).cls == "vagrant":
            return "landless, alone"
        land = self.land(self.head(p))
        if land <= 0 and self.goods(self.head(p)) > 500:
            return "trader"
        return "landless" if land <= 0 else "smallholder" if land < 10 else "middling" if land < 25 else "large holder"
