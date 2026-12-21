"""Collective resistance, protector styles and the controlled variables of "Protector, tyrant and community".

Active only with the `region_resist.toml` pack (`[security] resistance = true`); `region.toml` runs are the
frozen baseline and never reach this code.

Collective action is made hard on purpose. A household must
1. feel the weight of demands it does not accept (`a.oppression`, from its own recognition of the due and
   what was taken from it),
2. learn that others feel the same (grievances pass only by gossip, between people who talk, weighted by
   trust: `a.shared_grievance`),
3. be willing to call a meeting, or trust whoever called one enough to join,
4. and then agree, through the organiser's decision, on what to do together: conceal grain together,
   petition the court, petition the lord, back a rival protector, take up arms, leave together, wait or
   disband.
Arms of the "Collective action: information, coordination and retaliation" experiment (variants, each changes one
identifiable circumstance and gives leagues no strength bonus):
  private          captains cannot learn of a league through its members (no informers)
  delayed          members cannot let it slip in a league's first `inform_delay` months
  weak_enforcement the captain's seizures and the grain taken to break a league succeed only in part
  outside_support  any league may take its case to the hundred court, and a ruling against the due shields
                   every member of that league for a year
  vetting          an organiser takes in only people who trust them more than they trust the captain
  honest_leaks     the corrected information model: the organiser never betrays their own league; the captain
                   hears only from a member other than the organiser, or from someone who was asked and declined.
                   Without it (the frozen behaviour of commit 0a08e38) any member, the organiser included, may let
                   it slip, so a league nobody joined could only be betrayed by the one person who called it.

Every member who still trusts the captain may let it slip; a captain who hears of a league decides whether
to break it, concede, or ignore it. An armed rising is a contest of strength with real losses on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..people import mind
from ..people.personality import stable_rng


@dataclass
class League:
    id: str
    prot: str                 # the protection (fellowship) it stands against
    village: str
    organiser: str
    since: int
    record: str
    members: set = field(default_factory=set)
    peak: int = 1
    concealing_until: int = -1
    known: bool = False
    heard_at: int = -99
    ended: int | None = None
    outcome: str = ""
    acts: list = field(default_factory=list)
    joined: dict = field(default_factory=dict)    # person -> (month, record) they joined
    quit: dict = field(default_factory=dict)      # person -> (month, why)
    informer: str | None = None
    informer_trust: float | None = None           # the informer's trust in the captain when they told
    heard_after: int | None = None                # months from founding until the captain heard
    informer_was: str | None = None               # organiser / member / approached (asked to join and declined)
    approached: set = field(default_factory=set)  # people who could have joined (organiser known and trusted) and did not


class Resistance:
    def __init__(self, sec):
        self.sec = sec
        self.w = sec.w
        self.cfg = sec.cfg
        self.leagues: dict[str, League] = {}
        self.heard: dict[str, set] = {}            # person -> who told them of grievances against a captain
        self.burden: dict[str, int] = {}           # household -> last month a fellowship demanded from it
        self.enforced: dict[str, int] = {}         # household -> last month a fellowship seized from it
        self.banned: set = set()                   # protections the lord has forbidden to demand from his tenants
        self.conceded: dict[str, int] = {}         # protection -> month until which its captain conceded
        self.oxen0 = {h.id: h.livestock for st in self.w.eco.settlements.values() for h in st.households}
        self.wealth0 = {sid: self.wealth(sid) for sid in self.w.eco.settlements}
        self.oxen_bought = 0
        self.successions: list = []
        self.shield: dict[str, int] = {}           # league -> month until which a court ruling shields its members
        self.punished_kg = 0.0                     # taken from league households to break or punish them

    # ------------------------------------------------------------ helpers

    def wealth(self, sid: str) -> float:
        st = self.w.eco.settlements[sid]
        return sum(h.store_kg + h.goods_kg + 250 * h.livestock for h in st.households if self.w.kinds.get(h.id) != "store")

    def enforce_factor(self) -> float:
        return self.cfg.get("weak_enforcement_factor", 0.5) if self.w.variant.get("weak_enforcement") else 1.0

    def ruled(self, case: dict, upheld: bool, rid: str):
        """The hundred court ruled on a league's petition. With outside support, a ruling against the due shields
        every member of the league for a year (the court's word covers the group, not one order)."""
        l = self.leagues.get(case.get("league"))
        if l is None:
            return
        l.acts.append(("upheld" if upheld else "struck", self.w.u))
        if not upheld and self.w.variant.get("outside_support"):
            self.shield[l.id] = self.w.u + 12
            self.w.record("court_shields", "the hundred court's ruling covers every household of the league for a year",
                          [rid], league=l.id)

    def raid_factor(self, sid: str) -> float:
        d = self.cfg.get("wealth_draw", 0.0) or (0.5 if self.w.variant.get("wealth_draws") else 0.0)
        if not d or not self.wealth0.get(sid):
            return 1.0
        return 1.0 + d * max(0.0, self.wealth(sid) / self.wealth0[sid] - 1.0)

    def open(self) -> bool:
        return bool(self.cfg.get("resistance")) and not self.w.variant.get("no_collective")

    def fellowship_here(self, p):
        sec, w = self.sec, self.w
        return next((x for x in sec.active() if x.entity and x.village == w.place(p)), None)

    def league_of(self, p):
        return next((l for l in self.leagues.values() if l.ended is None and p.id in l.members), None)

    def right_of(self, x):
        e = self.w.entities[x.entity]
        return next(r for r in e.rights if r.kind == "protection_due")

    def strength(self, l: League) -> float:
        w = self.w
        ms = [w.persons[m] for m in l.members if m in w.region.people]
        return round(sum(0.3 + m.skills["martial"] for m in ms if w.attr(m, "able")), 3)

    # ------------------------------------------------------------ attributes and requirements

    def attr(self, p, name: str):
        w, sec = self.w, self.sec
        if name == "oppression":
            x = self.fellowship_here(p)
            if x is None or w.u - self.burden.get(p.household, -99) > 12:
                return 0.0
            r = self.right_of(x)
            seized = 1.0 if w.u - self.enforced.get(p.household, -99) <= 12 else 0.0
            return round(min(1.0, 0.8 * (1 - w.recog(p, r)) + 0.4 * seized), 3)
        if name == "shared_grievance":
            return round(min(1.0, len(self.heard.get(p.id, ())) / 4), 3)
        l = self.league_of(p)
        if name == "in_league":
            return int(l is not None)
        if name == "league_size":
            return len(l.members) if l else 0
        if name == "league_strength":
            if l is None:
                return 0.0
            x = sec.prots[l.prot]
            s, pw = self.strength(l), sec.power(x)
            return round(s / (s + pw), 3) if s + pw else 0.0
        if name == "rival_near":
            x = self.fellowship_here(p)
            return int(any(y.village == w.place(p) and y is not x for y in sec.active()))
        if name == "league_threat":
            ls = [l for l in self.leagues.values() if l.ended is None and l.known and sec.prots[l.prot].protector == p.id]
            return round(min(1.0, max((self.strength(l) / (self.strength(l) + sec.power(sec.prots[l.prot]) or 1)
                                        for l in ls), default=0.0)), 3)
        if name == "captain_trust":
            x = self.fellowship_here(p)
            return w.rel(p.id, x.protector)["trust"] if x else 0.0
        if name == "oxen_lost":
            return round(max(0.0, self.oxen0.get(p.household, 0.0) - w.hh(p).livestock), 2) if w.is_head(p) else 0.0
        if name == "can_buy_ox":
            return int(bool(w.variant.get("ox_market")) and w.is_head(p) and w.goods(p) >= self.cfg["ox_price_goods"])
        return None

    def requirement(self, req: str, a, t, ctx):
        w, sec = self.w, self.sec

        def miss(words):
            return (f"missing:{req}", words)
        if req == "court_reachable":
            if w.variant.get("outside_support"):
                return None
            return w.requirement("member:court", a, t, ctx)
        if req == "collective_open":
            return None if self.open() else miss("households may only answer one by one (experiment)")
        if req.startswith("style:"):
            style, act = w.variant.get("style"), req[6:]
            allowed = {None: {"ask", "protect_all", "claim", "demand", "squeeze"},
                       "voluntary": {"protect_all"},
                       "reciprocal": {"ask", "protect_all", "claim", "demand"},
                       "exploitative": {"claim", "demand", "squeeze"}}[style]
            return None if act in allowed else miss(f"not done by a {style} protector (experiment)")
        if req == "claim_ready":
            x = sec.prot_of(a.id)
            f, c = len(w.followers(a)), len(x.clients) if x else 0
            need = (1, 1) if w.variant.get("style") == "exploitative" else (2, 3)
            return None if f >= need[0] and c >= need[1] else miss("too few men or households behind them")
        if req == "squeeze_ready":
            need = 1 if w.variant.get("style") == "exploitative" else 2
            return None if len(w.followers(a)) >= need else miss("too few men to make everyone pay")
        return NotImplemented

    def find(self, a, role: str):
        w = self.w
        if role == "league_organiser":
            here = w.place(a)
            c = [w.persons[l.organiser] for l in self.leagues.values() if l.ended is None and l.village == here
                 and l.organiser in w.region.people and l.organiser != a.id
                 and w.rel(a.id, l.organiser)["trust"] >= 0.35
                 and (not w.variant.get("vetting")
                      or w.rel(a.id, l.organiser)["trust"] > w.rel(a.id, self.sec.prots[l.prot].protector)["trust"])]
            return max(c, key=lambda p: (w.rel(a.id, p.id)["trust"], p.id)) if c else None
        if role == "lord_of_place":
            man = next((e for e in w.entities.values() if e.kind == "manor" and w.place(a) in e.places), None)
            lord = w.holder(man.id, "lord") if man else None
            x = self.fellowship_here(a)
            return lord if lord is not None and (x is None or lord.id != x.protector) else None
        return NotImplemented

    # ------------------------------------------------------------ hooks from the protection code

    def after_decide(self, a, sid: str, opts: list, best: dict):
        """Someone who could have joined a league and chose not to now knows of it (records only)."""
        if sid != "oppressed" or best["id"] == "join_league":
            return
        for o in opts:
            if o["id"] == "join_league" and o.get("_t") is not None:
                l = self.league_of(o["_t"])
                if l is not None:
                    l.approached.add(a.id)

    def demanded(self, x, hd, o):
        self.burden[hd.household] = self.w.u

    def order_extra(self, rcv, o) -> dict:
        l = self.league_of(rcv)
        return {"league": 1.0 if l is not None and l.prot in {x.id for x in self.sec.prots.values() if x.entity == o.right.entity} else 0.0}

    def detect_factor(self, rcv) -> float:
        l = self.league_of(rcv)
        return 0.4 if l is not None and l.concealing_until >= self.w.u else 1.0

    def seized(self, hid: str):
        self.enforced[hid] = self.w.u

    def tell(self, a, b, trust: float):
        """Grievances against a captain pass between people who talk, and only if they trust each other."""
        if not self.open():
            return
        if self.attr(a, "oppression") > 0.3 and trust >= 0.35 and self.w.place(a) == self.w.place(b):
            self.heard.setdefault(b.id, set()).add(a.id)
            self.heard.setdefault(a.id, set())

    def blocked(self, x, hd) -> bool:
        """A demand the captain has conceded, or that the lord has forbidden for his tenants."""
        w = self.w
        if self.conceded.get(x.id, -1) >= w.u:
            return True
        if any(until >= w.u and hd.id in self.leagues[lid].joined for lid, until in self.shield.items()):
            return True
        return x.id in self.banned and w.tenant_of(hd) is not None

    # ------------------------------------------------------------ the month

    def month(self):
        w, sec = self.w, self.sec
        for l in sorted(self.leagues.values(), key=lambda l: l.id):
            if l.ended is not None:
                continue
            for m in sorted(l.members):
                if m not in w.region.people or w.persons[m].household not in w.heads:
                    l.quit.setdefault(m, (w.u, "died or left"))
            l.members = {m for m in l.members if m in w.region.people and w.persons[m].household in w.heads}
            if l.organiser not in l.members:
                # the organiser died or left: the boldest who remain take it on, or the league ends
                if not l.members:
                    self.close(l, "its people are gone", l.record)
                    continue
                nxt = max((w.persons[m] for m in l.members), key=lambda p: (p.persona["courage"], p.id))
                w.record("league_led", f"{nxt.name} takes up the league after {w.persons[l.organiser].name}", [l.record],
                         actor=nxt.id, league=l.id)
                l.organiser = nxt.id
            x = sec.prots[l.prot]
            if x.ended is not None:
                self.close(l, "the fellowship it stood against is gone", l.record)
                continue
            if len(l.members) < 2 and w.u - l.since > 6:
                self.close(l, "no one joined", l.record)
                continue
            # someone who still trusts the captain may let it slip
            cap = w.persons[x.protector]
            v = w.variant
            leak = not v.get("private") and not (v.get("delayed") and w.u - l.since < self.cfg.get("inform_delay", 6))
            if not l.known and leak:
                if v.get("honest_leaks"):
                    who = sorted((l.members - {l.organiser}) | {m for m in l.approached if m in w.region.people})
                else:
                    who = sorted(l.members)
                for m in who:
                    tr = w.rel(m, cap.id)["trust"]
                    if w.roll("inform", m, w.u) < self.cfg["informer_chance"] * tr * 2:
                        l.known = True
                        l.informer, l.informer_trust, l.heard_after = m, round(tr, 3), w.u - l.since
                        l.informer_was = "organiser" if m == l.organiser else "member" if m in l.members else "approached"
                        r = w.record("league_heard", f"{cap.name} hears that {w.persons[l.organiser].name} has called "
                                                     f"households together", [l.record], actor=cap.id, league=l.id, told_by=m)
                        l.acts.append(("heard", w.u))
                        self.captain_hears(cap, l, x, r)
                        break
            if w.u % 3 == 2 and l.ended is None and l.organiser in w.region.people:
                org = w.persons[l.organiser]
                court = w.court_right()
                extra = {"recog_court": round(2 * w.recog(org, court) - 1, 3) if court else 0.0}
                best, d = w.decide(org, "league", cap, {}, cause=[l.record], extra=extra)
                if best:
                    self.act(org, best, d, l, x)
        if w.variant.get("ox_market") and w.u % 12 == 9:
            for p in w.living():
                if w.is_head(p) and self.attr(p, "oxen_lost") > 0 and self.attr(p, "can_buy_ox"):
                    best, d = w.decide(p, "lacking_oxen", None, {}, cause=[f"fact:oxen:{p.household}:{w.u}"])
                    if best and best["id"] == "buy_ox":
                        h = w.hh(p)
                        price = self.cfg["ox_price_goods"]
                        h.goods_kg = round(h.goods_kg - price, 1)
                        h.livestock += 1
                        self.oxen_bought += 1
                        w.record("ox_bought", f"{p.name} buys an ox at market", [d], household=h.id, goods=price, oxen=1)

    def act_member(self, a, best, d):
        """`oppressed` choices: call a meeting, join one, or bear it."""
        w, sec = self.w, self.sec
        x = self.fellowship_here(a)
        if x is None:
            return
        if best["id"] == "call_meeting":
            n = len(self.leagues) + 1
            r = w.record("league_formed", f"{a.name} calls households together against {w.persons[x.protector].name}'s demands",
                         [d], actor=a.id, protection=x.id)
            self.leagues[f"league:{n}"] = League(f"league:{n}", x.id, x.village, a.id, w.u, r, {a.id}, joined={a.id: (w.u, r)})
        elif best["id"] == "join_league" and best.get("_t") is not None:
            l = self.league_of(best["_t"])
            if l is not None:
                l.members.add(a.id)
                l.peak = max(l.peak, len(l.members))
                rj = w.record("league_joined", f"{a.name} stands with {best['_t'].name}", [d], actor=a.id, league=l.id)
                l.joined[a.id] = (w.u, rj)

    def captain_hears(self, cap, l, x, cause):
        w = self.w
        best, d = w.decide(cap, "league_heard", w.persons[l.organiser], {}, cause=[cause])
        if best is None:
            return
        l.acts.append((best["id"], w.u))
        if best["id"] == "break_league":
            org = w.persons[l.organiser]
            src = w.head(org).household
            got = w.move(src, w.entities[x.entity].store, round(self.cfg.get("break_take", 0.5) * self.enforce_factor() * w.available(src), 1), d, "taken to break the league")
            self.punished_kg += got
            self.seized(src)
            for m in sorted(l.members):
                p = w.persons[m]
                mind.remember(p, "fear", cap.id, d, w.u, 0.6, f"{cap.name} broke up our meeting")
                mind.remember(p, "grievance", cap.id, d, w.u, 0.6, f"{cap.name} punished us for meeting")
                if m != l.organiser and w.roll("quit", m, w.u) > p.persona["courage"]:
                    l.members.discard(m)
                    l.quit[m] = (w.u, "afraid after the league was broken")
            w.record("league_broken", f"{cap.name}'s men take {got:g} kg from {org.name} for calling the meeting", [d],
                     actor=cap.id, target=org.id, league=l.id, kg=got, left=len(l.members))
            if len(l.members) < 2:
                self.close(l, "broken by the captain", d)
        elif best["id"] == "concede":
            self.conceded[x.id] = w.u + 12
            w.record("captain_concedes", f"{cap.name} lets the due rest for a year", [d], actor=cap.id, league=l.id)
            self.close(l, "the captain conceded", d)

    def act(self, org, best, d, l: League, x):
        w, sec = self.w, self.sec
        cap = w.persons[x.protector]
        k = best["id"]
        l.acts.append((k, w.u))
        ms = [w.persons[m] for m in sorted(l.members) if m in w.region.people]
        if k == "conceal_together":
            l.concealing_until = w.u + 6
            w.record("league_conceals", f"the households with {org.name} agree to hide their grain together", [d],
                     actor=org.id, league=l.id, members=len(ms))
        elif k == "league_to_court":
            o = next((o for o in reversed(w.orders) if o.right.entity == x.entity and o.receiver in l.members), None)
            if o is not None:
                r = w.record("league_petition", f"{org.name} and {len(ms) - 1} others ask the hundred court whether "
                                                f"{cap.name} may take a due", [d], actor=org.id, league=l.id, order=o.id)
                w.court_cases.append({"kind": "right", "order": o, "by": org.id, "record": r, "backers": len(ms), "league": l.id})
        elif k == "league_to_lord":
            lord = self.find(org, "lord_of_place")
            if lord is not None:
                lb, ld = w.decide(lord, "petitioned", cap, {}, cause=[d])
                if lb and lb["id"] == "forbid_demands":
                    self.banned.add(x.id)
                    w.record("lord_forbids", f"{lord.name} forbids {cap.name} to take a due from his tenants", [ld],
                             actor=lord.id, target=cap.id, league=l.id)
                    mind.remember(cap, "grievance", lord.id, ld, w.u, 0.5, f"{lord.name} stands between me and my due")
                    for m in ms:
                        w.nudge(m.id, lord.id, "trust", 0.1)
                elif lb and lb["id"] == "side_with_captain":
                    w.record("lord_sides", f"{lord.name} tells the households to pay {cap.name}", [ld], actor=lord.id, league=l.id)
                    for m in ms:
                        w.nudge(m.id, lord.id, "trust", -0.1)
        elif k == "back_rival":
            rival = next((w.persons[y.protector] for y in sec.active() if y.village == l.village and y is not x
                          and y.protector in w.region.people), None)
            if rival is None:
                cands = [m for m in ms if w.attr(m, "able") and m.id not in sec.by_person
                         and sec.requirement("protection_open", m, None, {}) is None]
                if not cands:
                    return
                rival = max(cands, key=lambda m: (m.skills["martial"], m.id))
                sec.act(rival, {"id": "organise_watch"}, d)
            y = sec.prot_of(rival.id)
            for m in ms:
                if m.id != rival.id:
                    x.clients.discard(m.household)
                    y.clients.add(m.household)
            w.record("league_backs_rival", f"the households with {org.name} turn to {rival.name} for protection", [d],
                     actor=org.id, target=rival.id, league=l.id, members=len(ms))
        elif k == "take_up_arms":
            s, pw = self.strength(l), sec.power(x)
            win = w.roll("rising", l.id, w.u) < s / (s + pw) if s + pw else False
            if win:
                r = w.record("rising_succeeds", f"{org.name} and {len(ms) - 1} others drive {cap.name} out", [d],
                             actor=org.id, target=cap.id, league=l.id, strength=s, against=pw)
                sec.end(x, r, f"{cap.name} is driven out by the households")
                w.leave(cap, r, "driven out")
                for p in w.living():
                    if w.place(p) == l.village:
                        w.believe_right(p, self.right_of(x), 0.02, "the fellowship was overthrown", r)
                self.close(l, "drove the captain out", r)
            else:
                r = w.record("rising_fails", f"{org.name}'s rising against {cap.name} fails", [d], actor=org.id,
                             target=cap.id, league=l.id, strength=s, against=pw)
                for m in ms:
                    if w.roll("rising_hurt", m.id, w.u) < 0.5:
                        m.health = round(max(0.05, m.health - self.cfg["league_hurt"]), 3)
                        w.record("hurt", f"{m.name} is hurt in the failed rising", [r], actor=m.id)
                    mind.remember(m, "fear", cap.id, r, w.u, 0.8, "the rising failed")
                src = w.head(org).household
                got = w.move(src, w.entities[x.entity].store, round(0.6 * self.enforce_factor() * w.available(src), 1), r, "taken after the rising")
                self.punished_kg += got
                self.seized(src)
                self.close(l, "crushed", r)
        elif k == "leave_together":
            r = w.record("league_leaves", f"the households with {org.name} leave rather than pay", [d], actor=org.id, league=l.id)
            for m in ms:
                if m.id in w.region.people and w.is_head(m):
                    w.leave(m, r, "left rather than pay the due")
            self.close(l, "left the hundred", r)
        elif k == "disband":
            self.close(l, "disbanded", d)

    def close(self, l: League, why: str, cause: str):
        w = self.w
        l.ended, l.outcome = w.u, why
        w.record("league_ended", f"the league ends: {why}", [cause], league=l.id)

    # ------------------------------------------------------------ what happened

    def report(self) -> dict:
        w, sec = self.w, self.sec
        ls = []
        for l in sorted(self.leagues.values(), key=lambda l: l.id):
            ls.append({"organiser": l.organiser, "founder": next(iter(sorted(l.joined, key=lambda m: l.joined[m][0])), None),
                       "joined": {m: u for m, (u, _) in sorted(l.joined.items())}, "quit": dict(sorted(l.quit.items())),
                       "informer": l.informer, "informer_trust": l.informer_trust, "heard_after": l.heard_after,
                       "informer_was": l.informer_was, "approached": sorted(l.approached),
                       "acts_at": l.acts, "id": l.id, "against": l.prot, "village": l.village, "since": l.since,
                       "members_peak": l.peak, "members_end": len(l.members), "known": l.known, "acts": [a for a, _ in l.acts],
                       "ended": l.ended, "outcome": l.outcome or "still standing"})
        return {"leagues": ls, "oxen_bought": self.oxen_bought, "punished_kg": round(self.punished_kg, 1), "banned": sorted(self.banned),
                "conceded": sorted(self.conceded), "successions": self.successions}
