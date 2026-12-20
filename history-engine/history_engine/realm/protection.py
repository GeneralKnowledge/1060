"""Regional Protection and Authority Emergence: insecurity, and whatever people do about it.

Nobody is made a protector and nobody has a right to be paid for protection. Insecurity comes from outlaws
(a modelled pressure, see `[security]` in data/region.toml) and from hungry people of the hundred who choose
to waylay travellers. People who feel unsafe decide, with the same `mind.decide` as every other choice,
whether to organise a watch, join one, contribute to one, have their community fund one, or keep to
themselves. A protector decides every three months whether to keep the guard, ask for help, guard everyone,
claim a due, demand it, squeeze, or stand down.

Protection and authority are kept apart:
* protecting someone gives no right over them;
* claiming a due (`claim_protection_due`) forms a fellowship with an office of captain and claims a right,
  and each person's recognition of it starts from their own experience of the protection, not from the claim;
* demanding the due is an order like any other: the household decides whether to comply, pay part, refuse,
  appeal to the court or flee; the captain decides what to do about a refusal.

Everything that happens is a ledger record; grain moves through the Economy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..people import mind
from ..people.personality import stable_rng

ACTIONS = {"waylay", "organise_watch", "join_watch", "contribute", "fund_watch", "keep_to_ourselves",
           "keep_guard", "ask_for_help", "protect_all", "claim_protection_due", "demand_due", "squeeze", "stand_down"}
ATTRS = {"protector_near", "insecurity", "protecting", "follower", "clients", "covers_all", "short_of_upkeep", "injured",
         "followers", "road_fear"}


STYLE_NATURE = {
    "exploitative": {"morality": 0.05, "ambition": 0.95, "temperament": 0.9, "pride": 0.9},
    # wants to be paid for the work, but fairly: ambitious and careful with stores, not cruel
    "reciprocal": {"ambition": 0.8, "morality": 0.75, "stewardship": 0.85, "temperament": 0.3},
}

@dataclass
class Protection:
    """One person's protection: an arrangement, not a right. `entity` is set only if they claim a due."""
    id: str                       # prot:<n>
    protector: str
    village: str
    since: int
    record: str
    origin: dict                  # holdings and description of the protector when it began
    clients: set = field(default_factory=set)       # households that gave help (or were made to pay)
    given: Counter = field(default_factory=Counter)  # household -> grain given freely
    cover_all: bool = False
    funded_by: set = field(default_factory=set)      # communities that paid for it
    entity: str | None = None
    claimed_at: int | None = None
    repelled: int = 0
    failed: int = 0
    squeezes: int = 0
    demands: int = 0
    holders: list = field(default_factory=list)      # who has led it, in order
    ended: int | None = None
    end_how: str = ""
    peak_followers: int = 0


class Security:
    def __init__(self, w):
        self.w = w
        self.cfg = dict(w.pack["security"])
        W = w.pack["world"]
        self.routes = {r["id"]: r for r in W.get("routes", [])}
        self.exposure = dict(W.get("exposure", {}))
        self.prots: dict[str, Protection] = {}       # by protection id
        self.by_person: dict[str, str] = {}          # active protector -> protection id
        self.stats = Counter()
        self.waylayers: dict[str, list] = defaultdict(list)   # route -> people lying in wait this month
        self.cover_months: Counter = Counter()       # household -> months covered
        self.single_cover: Counter = Counter()       # household -> months covered by exactly one protector
        self.months_seen: Counter = Counter()        # household -> months alive in a village with any protector
        self.raided: Counter = Counter()             # household -> raids that took something
        self.paid: Counter = Counter()               # household -> grain given or paid for protection
        self.forced: Counter = Counter()             # household -> grain paid under a demand
        self.start_rank: dict[str, str] = {}
        self.res = None
        if "resistance" in self.cfg:               # region_resist.toml only; region.toml is the frozen baseline
            from .resistance import Resistance
            self.res = Resistance(self)

    # ------------------------------------------------------------ helpers

    def route_of(self, place: str) -> dict | None:
        return next((r for r in self.routes.values() if place in (r["a"], r["b"]) and "cheaping" in (r["a"], r["b"])
                     and place != "cheaping"), None)

    def active(self) -> list[Protection]:
        return [x for x in self.prots.values() if x.ended is None]

    def prot_of(self, pid: str) -> Protection | None:
        k = self.by_person.get(pid)
        return self.prots.get(k) if k else None

    def guards(self, x: Protection) -> list:
        w = self.w
        lead = w.persons[x.protector]
        out = [lead] if lead.id in w.region.people and w.attr(lead, "able") else []
        return out + [f for f in w.followers(lead) if w.attr(f, "able")]

    def power(self, x: Protection) -> float:
        return round(sum(0.5 + g.skills["martial"] for g in self.guards(x)), 3)

    def covers(self, x: Protection, hid: str) -> bool:
        w = self.w
        lead = w.persons[x.protector]
        return hid == lead.household or hid in x.clients or x.cover_all or (
            w.eco.household(hid).settlement == x.village and any(f.household == hid for f in w.followers(lead)))

    def defence(self, hid: str, village: str) -> tuple[float, list]:
        xs = [x for x in self.active() if x.village == village and self.covers(x, hid)]
        return sum(self.power(x) for x in xs), xs

    def fear(self, p, tag: str, conf: float, text: str, cause: str, source: str = "saw", teller=None):
        b = p.beliefs.get(tag)
        if b is None or b["confidence"] < conf:
            p.beliefs[tag] = {"text": text, "tags": ["danger"], "claims": {}, "accepted": conf >= 0.4,
                              "confidence": round(min(1.0, conf), 3), "source": source, "from": teller,
                              "unit": self.w.u, "record": cause, "true": True}

    def conf(self, p, tag: str) -> float:
        b = p.beliefs.get(tag)
        return b["confidence"] if b else 0.0

    # ------------------------------------------------------------ what a person is, read off holdings and beliefs

    def attr(self, p, name: str):
        w = self.w
        if name == "insecurity":
            pl = w.place(p)
            r = self.route_of(pl)
            return round(min(1.0, max(self.conf(p, f"danger:v:{pl}"), self.conf(p, f"danger:r:{r['id']}") if r else 0.0,
                                      0.5 * mind.recall(p, "fear"))), 3)
        if name == "road_fear":
            r = self.route_of(w.place(p))
            return self.conf(p, f"danger:r:{r['id']}") if r else 0.0
        if name == "protector_near":
            return int(any(x.village == w.place(p) for x in self.active()))
        if name == "protecting":
            return int(p.id in self.by_person)
        if name == "follower":
            lead = p.flags.get("follows")
            return int(bool(lead) and lead in w.region.people)
        x = self.prot_of(p.id)
        if name == "clients":
            return len(x.clients) if x else 0
        if name == "covers_all":
            return int(bool(x and x.cover_all))
        if name == "short_of_upkeep":
            return int(w.u - p.flags.get("short_upkeep", -99) <= 3)
        if name == "injured":
            return int(w.u - p.flags.get("hurt", -99) <= 6)
        if name == "followers":
            return round(min(1.0, len(w.followers(p)) / 4), 2)
        if self.res is not None:
            return self.res.attr(p, name)
        return None

    def requirement(self, req: str, a, t, ctx):
        w = self.w

        def miss(words):
            return (f"missing:{req}", words)
        if req == "head":
            return None if w.is_head(a) else miss("not the head of a household")
        if req == "protection_open":
            v = w.variant
            if v.get("no_protection"):
                return miss("no one may organise protection (experiment)")
            if v.get("barred") == a.id:
                return miss("this person is kept out of protection (experiment)")
            if v.get("one_protector") and self.prots:
                return miss("someone already organised protection (experiment: one protector)")
            if v.get("one_per_village") and any(x.village == w.place(a) for x in self.active()):
                return miss("someone already keeps watch here (experiment: one protector per village)")
            return None
        if req == "can_claim_protection":
            if w.variant.get("voluntary_only"):
                return miss("no due may be claimed (experiment: voluntary only)")
            x = self.prot_of(a.id)
            if x is None:
                return miss("protects no one")
            return None if x.entity is None else miss("already claims a due")
        if req == "access:road":
            return None if self.route_of(w.place(a)) else miss("no road to lie in wait on")
        if self.res is not None:
            return self.res.requirement(req, a, t, ctx)
        return NotImplemented

    def find(self, a, role: str):
        w = self.w
        if role != "protector":
            return self.res.find(a, role) if self.res is not None else NotImplemented
        here = w.place(a)
        c = [w.persons[x.protector] for x in self.active() if x.village == here and x.protector != a.id
             and x.protector in w.region.people]
        if not c:
            return None
        c.sort(key=lambda p: (-w.rel(a.id, p.id)["trust"], p.id))
        return c[0]

    def member(self, p, e) -> bool:
        w = self.w
        x = next((x for x in self.prots.values() if x.entity == e.id), None)
        if x is None or x.ended is not None:
            return False
        lead = w.holder(e.id, "captain")
        return p.household in x.clients or (lead is not None and p.flags.get("follows") == lead.id)

    def after_decide(self, a, sid: str, opts: list, best: dict):
        if self.res is not None:
            self.res.after_decide(a, sid, opts, best)
        if sid == "hunger" and any(o["id"] == "buy_grain" for o in opts) and best["id"] != "buy_grain" \
                and self.attr(a, "road_fear") > 0.4:
            self.stats["market_avoided"] += 1

    # ------------------------------------------------------------ the month

    def pressure(self) -> float:
        w = self.w
        last = w.eco.harvest_quality(w.u // 12 - (1 if w.u % 12 < 8 else 0), "realm")["mult"]
        return self.cfg["outlaw_rate"] * (self.cfg["dearth_mult"] if last < 0.8 else 1.0)

    def month(self):
        w = self.w
        for p in w.living():
            for k, b in list(p.beliefs.items()):
                if k.startswith("danger:"):
                    b["confidence"] = round(b["confidence"] * self.cfg["fade"], 3)
                    b["accepted"] = b["confidence"] >= 0.4
        self.raids()
        self.upkeep()
        if self.res is not None:
            self.res.month()
        if w.u % 3 == 0:
            for x in sorted(self.active(), key=lambda x: x.id):
                lead = w.persons[x.protector]
                if lead.id in w.region.people and x.ended is None:
                    best, d = w.decide(lead, "protecting", None, {}, cause=[x.record])
                    if best:
                        self.act(lead, best, d)
        for x in self.active():
            x.peak_followers = max(x.peak_followers, len(w.followers(w.persons[x.protector])))
        for st in w.eco.settlements.values():
            prots = [x for x in self.active() if x.village == st.id]
            for h in st.households:
                if h.id not in w.heads or w.kinds.get(h.id) == "store":
                    continue
                if prots:
                    self.months_seen[h.id] += 1
                    n = sum(self.covers(x, h.id) for x in prots)
                    if n:
                        self.cover_months[h.id] += 1
                    if n == 1:
                        self.single_cover[h.id] += 1
        self.waylayers.clear()

    def raids(self):
        w = self.w
        rate = self.pressure()
        for sid in sorted(w.eco.settlements):
            p = rate * self.exposure.get(sid, 0.5) * (self.res.raid_factor(sid) if self.res is not None else 1.0)
            if w.roll("raid", sid, w.u) >= p:
                continue
            st = w.eco.settlements[sid]
            pool = [h for h in st.households if h.id in w.heads and w.kinds.get(h.id) != "store"
                    and (h.livestock >= 1 or w.available(h.id) > 100)]
            if not pool:
                continue
            rng = stable_rng(w.seed, "raid_target", sid, w.u)
            h = rng.choices(pool, [1 + h.livestock for h in pool])[0]
            self.stats["raids"] += 1
            r0 = w.record("raid", f"outlaws come by night to {w.label_inv(h.id)} in the {sid}",
                          [f"roll:raid:{sid}:{w.u}", "config:realm_region:security"], household=h.id, settlement=sid)
            if w.liv is not None and w.liv.seat_holds(h, sid, r0):
                continue
            power, xs = self.defence(h.id, sid)
            residents = [q for q in w.living() if w.place(q) == sid and q.age(w.u) >= 12]
            if power > 0 and w.roll("repel", sid, w.u) >= 1 / (1 + power):
                lead = w.persons[xs[0].protector]
                rr = w.record("raid_repelled", f"{lead.name}'s watch drives the outlaws off", [r0], actor=lead.id,
                              protection=xs[0].id, household=h.id)
                self.stats["raids_repelled"] += 1
                for x in xs:
                    x.repelled += 1
                for q in residents:
                    self.fear(q, f"danger:v:{sid}", 0.5, f"outlaws come to the {sid}", rr)
                    if self.covers(xs[0], q.household) and q.id != lead.id:
                        w.nudge(q.id, lead.id, "trust", 0.08)
                        mind.remember(q, "gratitude", lead.id, rr, w.u, 0.4, f"{lead.name}'s watch drove the outlaws off")
                lead.standing = round(min(1.0, lead.standing + 0.03), 3)
                gs = self.guards(xs[0])
                if gs and w.roll("hurt", sid, w.u) < self.cfg["hurt_chance"]:
                    g = gs[int(w.roll("who_hurt", sid, w.u) * len(gs))]
                    g.health = round(max(0.05, g.health - self.cfg["injury"]), 3)
                    g.flags["hurt"] = w.u
                    w.record("hurt", f"{g.name} is hurt driving the outlaws off", [rr], actor=g.id)
                continue
            if h.livestock >= 1:
                h.livestock -= 1
                rr = w.record("livestock_stolen", f"outlaws drive off an ox from {w.label_inv(h.id)}", [r0],
                              household=h.id, oxen=1)
                self.stats["oxen_stolen"] += 1
            else:
                kg = round(min(self.cfg["raid_grain_kg"], w.available(h.id)), 1)
                h.store_kg = round(h.store_kg - kg, 1)
                rr = w.record("grain_raided", f"outlaws carry off {kg:g} kg of grain from {w.label_inv(h.id)}", [r0],
                              household=h.id, kg=kg)
                self.stats["grain_raided_kg"] += kg
            self.raided[h.id] += 1
            for x in xs:
                x.failed += 1
                lead = w.persons[x.protector]
                for q in w.members(h.id):
                    w.nudge(q.id, lead.id, "trust", -0.1)
            for q in residents:
                self.fear(q, f"danger:v:{sid}", 0.9 if q.household == h.id else 0.65, f"outlaws raided the {sid}", rr)
                if q.household == h.id:
                    mind.remember(q, "fear", None, rr, w.u, 0.6, "outlaws robbed us")

    def upkeep(self):
        """A protector feeds the men who guard with him, from the fellowship's chest if there is one, else his
        own household's grain; men not fed may drift away."""
        w = self.w
        for x in sorted(self.active(), key=lambda x: x.id):
            lead = w.persons[x.protector]
            if lead.id not in w.region.people:
                continue
            for f in w.followers(lead):
                if f.household == lead.household:
                    continue
                src = None
                if x.entity and w.available(w.entities[x.entity].store) >= self.cfg["upkeep_kg"]:
                    src = w.entities[x.entity].store
                elif w.available(lead.household) >= self.cfg["upkeep_kg"] + 2 * w.need_month(lead):
                    src = lead.household
                if src:
                    w.move(src, f.household, self.cfg["upkeep_kg"], x.record, f"{lead.name} feeds a man of the watch")
                else:
                    lead.flags["short_upkeep"] = w.u
                    if w.roll("drift", f.id, w.u) < 0.35 - 0.3 * (f.persona["loyalty"] - 0.5):
                        f.flags.pop("follows", None)
                        w.record("left_watch", f"{f.name} leaves {lead.name}'s watch, unfed", [x.record], actor=f.id, target=lead.id)

    # ------------------------------------------------------------ the road

    def trip(self, hd, want: float, cause: str) -> bool:
        """A trip to market along the household's road. False if robbed on the way (nothing is bought)."""
        w = self.w
        r = self.route_of(w.place(hd))
        if r is None:
            return True
        self.stats["trips"] += 1
        lurk = [p for p in self.waylayers.get(r["id"], []) if p.id in w.region.people and p.household != hd.household]
        power, xs = self.defence(hd.household, w.place(hd))
        p = (self.cfg["road_rate"] * r["wild"] * self.pressure() / self.cfg["outlaw_rate"] + 0.3 * len(lurk)) / (1 + power)
        if w.roll("road", hd.id, w.u) >= p:
            return True
        carried = min(w.goods(hd), want * w.price * w.p["import_markup"])
        take = round(carried * self.cfg["rob_share"], 1)
        robber = lurk[0] if lurk else None
        if robber is not None:
            got = w.move_goods(hd.household, robber.household, take, cause, "taken on the road")
            rr = w.record("robbed_on_road", f"{hd.name} is robbed of {got:g} in goods on the {r['id']} road", [cause],
                          actor=robber.id, target=hd.id, route=r["id"], goods=got)
            if w.roll("know_robber", rr) < 0.4:
                mind.remember(hd, "thief", robber.id, rr, w.u, 0.8, f"{robber.name} robbed me on the road")
        else:
            h = w.hh(hd)
            got = round(min(take, h.goods_kg), 1)
            h.goods_kg = round(h.goods_kg - got, 1)
            rr = w.record("robbed_on_road", f"{hd.name} is robbed of {got:g} in goods by outlaws on the {r['id']} road",
                          [cause, "config:realm_region:security"], target=hd.id, route=r["id"], goods=got)
        self.stats["robberies"] += 1
        for x in xs:
            x.failed += 1
        for q in w.members(hd.household):
            self.fear(q, f"danger:r:{r['id']}", 0.9, f"robbers on the {r['id']} road", rr)
        mind.remember(hd, "fear", robber.id if robber else None, rr, w.u, 0.6, "robbed on the road")
        return False

    def tell(self, a, b, trust: float):
        """Gossip: fear of a place or a road passes on, weakened by trust."""
        if self.res is not None:
            self.res.tell(a, b, trust)
        for k, x in list(a.beliefs.items()):
            if k.startswith("danger:") and x["confidence"] >= 0.4:
                self.fear(b, k, x["confidence"] * self.cfg["heard"] * (0.5 + 0.5 * trust), x["text"], x["record"], "gossip", a.id)

    # ------------------------------------------------------------ choices

    def act(self, a, best: dict, d: str):
        w = self.w
        x_id, t = best["id"], best.get("_t")
        cfg = self.cfg
        if x_id in ("call_meeting", "join_league", "bear_it"):
            if self.res is not None:
                self.res.act_member(a, best, d)
            return
        if x_id == "waylay":
            r = self.route_of(w.place(a))
            self.waylayers[r["id"]].append(a)
            self.stats["waylay"] += 1
        elif x_id == "organise_watch":
            n = len(self.prots) + 1
            x = Protection(f"prot:{n}", a.id, w.place(a), w.u, d,
                           {"describe": w.rank(a), "holdings": w.snapshot(a), "martial": round(a.skills["martial"], 2),
                            "standing": round(a.standing, 2)})
            x.holders.append(a.id)
            x.record = w.record("protection_offered", f"{a.name} starts keeping watch over the {x.village}", [d],
                                actor=a.id, protection=x.id, village=x.village, origin=x.origin)
            self.prots[x.id] = x
            self.by_person[a.id] = x.id
            self.stats["protectors"] += 1
            # experimental condition: in this world whoever takes up protection has this nature (a successor
            # keeps their own); with no style set, protectors are whoever they already were
            for k, v in STYLE_NATURE.get(w.variant.get("style"), {}).items():
                a.persona[k] = v
        elif x_id == "join_watch" and t is not None:
            a.flags["follows"] = t.id
            w.record("joined_watch", f"{a.name} joins {t.name}'s watch", [d], actor=a.id, target=t.id)
            w.nudge(t.id, a.id, "trust", 0.1)
        elif x_id == "contribute" and t is not None:
            x = self.prot_of(t.id)
            dst = w.entities[x.entity].store if x.entity else t.household
            got = w.move(w.head(a).household, dst, 30, d, f"help for {t.name}'s watch")
            if got:
                x.clients.add(a.household)
                x.given[a.household] += got
                self.paid[a.household] += got
                w.nudge(t.id, a.id, "trust", 0.05)
                w.record("contribution", f"{a.name} gives {got:g} kg to {t.name}'s watch, unasked", [d], actor=a.id,
                         target=t.id, protection=x.id, kg=got, freely=True)
        elif x_id == "fund_watch" and t is not None:
            com = w.member(a, "community")
            x = self.prot_of(t.id)
            if com and x and com.store in w.controls(a):
                got = w.move(com.store, w.entities[x.entity].store if x.entity else t.household, 60, d,
                             f"the community pays {t.name}'s watch")
                if got:
                    x.funded_by.add(com.id)
                    x.cover_all = True
                    w.record("contribution", f"{a.name} gives {got:g} kg from the common chest to {t.name}'s watch, "
                                             f"for the whole village", [d], actor=a.id, target=t.id, protection=x.id,
                             kg=got, freely=True, community=com.id)
        elif x_id in ("keep_to_ourselves", "keep_guard"):
            pass
        else:
            x = self.prot_of(a.id)
            if x is None:
                return
            if x_id == "ask_for_help":
                for hd in self.heads_in(x.village, exclude=a):
                    if w.grain(hd.id) < 20:
                        continue
                    gb, gd = w.decide(hd, "asked_to_help", a, {}, cause=[d])
                    if gb and gb["id"] == "give_help":
                        dst = w.entities[x.entity].store if x.entity else a.household
                        got = w.move(hd.household, dst, 25, gd, f"help for {a.name}'s watch")
                        x.clients.add(hd.household)
                        x.given[hd.household] += got
                        self.paid[hd.household] += got
                        w.nudge(a.id, hd.id, "trust", 0.05)
            elif x_id == "protect_all":
                x.cover_all = True
                w.record("protection_widened", f"{a.name}'s watch now guards every household of the {x.village}", [d],
                         actor=a.id, protection=x.id)
            elif x_id == "claim_protection_due":
                self.claim(a, x, d)
            elif x_id in ("demand_due", "squeeze") and x.entity:
                e = w.entities[x.entity]
                r = next(r for r in e.rights if r.kind == "protection_due")
                share = 0.15 if x_id == "squeeze" else 0.06
                bound = [hd for hd in self.heads_in(x.village, exclude=a)
                         if x_id == "squeeze" or hd.household in x.clients or x.cover_all]
                if x_id == "squeeze":
                    x.squeezes += 1
                    w.record("squeeze", f"{a.name} demands from every household of the {x.village}, protected or not",
                             [d], actor=a.id, protection=x.id)
                else:
                    x.demands += 1
                recent = x.repelled - getattr(x, "_repelled_at_demand", 0)
                x._repelled_at_demand = x.repelled
                for hd in bound:
                    qty = round(max(20.0, share * w.grain(hd.id)), 1)
                    if w.variant.get("style") == "reciprocal":
                        # proportionate to the service: grows with raids driven off since the last demand
                        qty = round(min(share * w.grain(hd.id), 10.0 + 8.0 * recent), 1)
                    if w.grain(hd.id) < 10 or qty <= 0:
                        continue
                    if self.res is not None and self.res.blocked(x, hd):
                        continue
                    o = w.issue(r, a, hd, "grain", qty, d)
                    if self.res is not None:
                        self.res.demanded(x, hd, o)
                        if o.status == "enforced":
                            self.res.seized(hd.household)
                    if o.paid:
                        self.forced[hd.household] += o.paid
                        self.paid[hd.household] += o.paid
                        x.clients.add(hd.household)
            elif x_id == "stand_down":
                self.end(x, d, f"{a.name} gives up keeping watch")

    def heads_in(self, village: str, exclude=None) -> list:
        w = self.w
        return [w.persons[pid] for hid, pid in sorted(w.heads.items())
                if pid in w.region.people and w.kinds.get(hid) != "store" and w.place(w.persons[pid]) == village
                and (exclude is None or pid != exclude.id)]

    def claim(self, a, x: Protection, d: str):
        """The protector claims a due: a fellowship forms (offices: captain), with a claimed right over the
        households it protects. Recognition starts from each person's own experience of the watch."""
        w = self.w
        hh = w.household(x.village, "store", 0.0)
        hh.basis = "the fellowship's chest: an inventory with no mouths"
        e = w.entity("fellowship", f"fellowship:{a.id}", f"{a.name}'s fellowship", [x.village], hh.id, d)
        x.entity = e.id
        x.claimed_at = w.u
        from .world import Asset, Right
        w.assets["grain:" + e.id] = Asset("grain:" + e.id, "grain", hh.id, e.id, e.id, f"{e.id}:captain",
                                          f"{e.id}:captain", "", "claim", d)
        w.appoint(e, "captain", a, d, "the one who keeps the watch")
        cr = w.record("right_claimed", f"{a.name} claims a due from the households the watch protects", [d],
                      actor=a.id, right=f"{e.id}:protection_due", source="claim")
        r = Right(f"{e.id}:protection_due", e.id, "protection_due", "taxation", "clients", "captain", "claim", cr)
        e.rights.append(r)
        w.rights[r.id] = r
        base = self.cfg.get("start_recognition", w.pack["claimable"]["protection_due"]["start_recognition"])
        for p in w.living():
            if w.place(p) != x.village or p.age(w.u) < 16:
                continue
            trust = w.rel(p.id, a.id)["trust"]
            helped = p.household in x.clients or x.cover_all
            conf = base + (0.5 if helped else 0.2) * trust + 0.25 * mind.recall(p, "gratitude", a.id) \
                + 0.2 * (p.persona["loyalty"] - 0.5)
            w.believe_right(p, r, conf, "own experience of the watch", cr)
        self.stats["claims"] += 1

    def end(self, x: Protection, cause: str, why: str):
        w = self.w
        x.ended, x.end_how = w.u, why
        lead = w.persons[x.protector]
        self.by_person.pop(x.protector, None)
        for f in w.followers(lead):
            if f.household != lead.household:
                f.flags.pop("follows", None)
        w.record("protection_ended", why, [cause], protection=x.id, actor=x.protector)

    def gone(self, p, cause: str):
        """A protector died or left. A fellowship's captaincy passes on (an office outlives its holder); a
        watch that was only one person's arrangement ends with them."""
        x = self.prot_of(p.id)
        if x is None:
            return
        w = self.w
        if x.entity is None:
            return self.end(x, cause, f"{p.name}'s watch ends with {p.name}")
        e = w.entities[x.entity]
        cands = [f for f in w.followers(p) if f.id in w.region.people and f.age(w.u) >= 18 and f.household != p.household]
        cands += [w.persons[w.heads[h]] for h in sorted(x.clients) if h in w.heads and w.heads[h] in w.region.people
                  and h != p.household]          # not the dead captain's own heir, who is a client by inheritance
        cands = [c for c in cands if c.id not in self.by_person]
        if not cands:
            w.appoint(e, "captain", None, cause, "no one takes it up")
            return self.end(x, cause, f"{p.name}'s fellowship has no one to lead it")
        nxt = max(cands, key=lambda c: (round(c.standing + c.skills["martial"] + 0.5 * w.rel(c.id, p.id)["trust"], 4), c.id))
        rec = w.appoint(e, "captain", nxt, cause, "chosen by the fellowship")
        if self.res is not None:
            clients = [w.persons[w.heads[h]] for h in sorted(x.clients) if h in w.heads and w.heads[h] in w.region.people]
            right = next((r for r in e.rights if r.kind == "protection_due"), None)
            self.res.successions.append({
                "protection": x.id, "unit": w.u, "from": p.name, "to": nxt.name,
                "followers_before": len(w.followers(p)),
                "loyalty_to_old": round(sum(w.rel(c.id, p.id)["trust"] for c in clients) / len(clients), 3) if clients else None,
                "loyalty_to_new": round(sum(w.rel(c.id, nxt.id)["trust"] for c in clients) / len(clients), 3) if clients else None,
                "recognised": round(sum(w.recog(c, right) for c in clients) / len(clients), 3) if clients and right else None,
                "chest_kg": w.available(e.store), "clients": len(x.clients),
                "open_orders": sum(1 for o in w.orders if o.right.entity == e.id and o.status in ("open", "delayed"))})
        stay = 0
        for f in w.followers(p):
            if f.id == nxt.id:
                f.flags.pop("follows", None)
            elif w.roll("stay", f.id, w.u) < 0.5 + 0.5 * f.persona["loyalty"]:
                f.flags["follows"] = nxt.id
                stay += 1
            else:
                f.flags.pop("follows", None)
        self.by_person.pop(p.id, None)
        x.protector = nxt.id
        x.holders.append(nxt.id)
        x.village = w.place(nxt)
        self.by_person[nxt.id] = x.id
        w.record("protection_passed", f"{nxt.name} leads the fellowship after {p.name}; {stay} of the watch stay",
                 [rec], protection=x.id, actor=nxt.id, was=p.id)
        if self.res is not None:
            self.res.successions[-1]["followers_after"] = stay

    # ------------------------------------------------------------ what happened

    def report(self) -> dict:
        w = self.w
        out = []
        for x in sorted(self.prots.values(), key=lambda x: x.id):
            ent = w.entities.get(x.entity) if x.entity else None
            rights = [r for r in ent.rights] if ent else []
            ex = w.exercised().get(rights[0].id) if rights else None
            kind = "watch, voluntary" if not x.entity else "fellowship claiming a due"
            if x.squeezes:
                kind = "fellowship that squeezes"
            out.append({"id": x.id, "founder": w.persons[x.holders[0]].name, "founder_id": x.holders[0], "origin": x.origin["describe"],
                        "martial": x.origin["martial"], "village": x.village, "since": x.since, "ended": x.ended,
                        "end_how": x.end_how, "claimed_at": x.claimed_at, "holders": len(x.holders),
                        "leaders": [w.persons[h].name for h in x.holders], "survived_founder": len(x.holders) > 1 and x.ended is None,
                        "clients": len(x.clients), "given_freely_kg": round(sum(x.given.values()), 1), "cover_all": x.cover_all,
                        "funded_by_community": sorted(x.funded_by), "repelled": x.repelled, "failed": x.failed,
                        "peak_followers": x.peak_followers, "kind": kind, "demands": x.demands, "squeezes": x.squeezes,
                        "recognised_mean": ex["recognised_mean"] if ex else None, "compliance": ex["compliance"] if ex else None,
                        "orders": ex["orders"] if ex else 0, "refused": ex["refused"] if ex else 0,
                        "appealed": ex["appealed"] if ex else 0})
        # who is protected, who pays, who is left out, by description at the start
        groups = defaultdict(lambda: Counter())
        for hid, rank in self.start_rank.items():
            g = groups[rank]
            g["households"] += 1
            g["months_with_a_protector_near"] += self.months_seen[hid]
            g["months_covered"] += self.cover_months[hid]
            g["raided"] += self.raided[hid]
            g["paid_kg"] += self.paid[hid]
            g["paid_under_demand_kg"] += self.forced[hid]
            g["excluded"] += int(self.months_seen[hid] >= 6 and self.cover_months[hid] == 0)
        by_rank = {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in sorted(groups.items())}
        cm = sum(self.cover_months.values())
        dependency = round(sum(self.single_cover.values()) / cm, 3) if cm else None
        free = sum(sum(x.given.values()) for x in self.prots.values())
        forced = sum(self.forced.values())
        cov = [x for x in self.active()]
        extra = {"resistance": self.res.report()} if self.res is not None else {}
        return {**extra, "protections": out, "stats": dict(self.stats), "by_rank": by_rank,
                "dependency_single_protector": dependency, "given_freely_kg": round(free, 1),
                "paid_under_demand_kg": round(forced, 1),
                "history": self.history(out), "active_at_end": len(cov)}

    def history(self, out: list) -> str:
        """A one-line classification of the run's political history (reports only)."""
        if not out:
            return "no one organised protection"
        parts = []
        for x in out:
            s = f"{x['origin']} in the {x['village']}: {x['kind']}"
            if x["recognised_mean"] is not None:
                s += f", recognised {x['recognised_mean']:.2f}"
            if x["survived_founder"]:
                s += ", outlived its founder"
            elif x["ended"] is not None:
                s += f", ended ({x['end_how']})"
            parts.append(s)
        return "; ".join(parts)
