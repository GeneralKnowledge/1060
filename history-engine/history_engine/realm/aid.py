"""Mutual aid: a temporary grain agreement between neighbouring households (review of 2026-12-21).

Active only with a pack whose `[living]` table has `aid = true` (`region_aid.toml`); the variant `no_aid` switches
it off in the same world, which is the counterfactual. Nothing here is scripted to succeed.

- **Forming.** After harvest, a head with grain to spare who knows neighbours went hungry this year may propose
  pooling (`neighbours_in_need`). The pool is its own store; the proposer keeps it.
- **Joining.** Neighbours the proposer trusts are asked; each decides (`pool_invited`) on trust in the keeper, their
  own spare grain and their memory of hunger.
- **Contributing.** Every autumn each member decides (`pool_autumn`) whether to put in a tenth of what they hold
  above a year's need. They know only their own stores and what they believe of the others.
- **Knowing.** The keeper sees every contribution. Others learn who put in only by seeing it (a neighbour present
  that week) or by gossip from someone who believes it, so beliefs about who contributed can be wrong.
- **Asking.** A hungry household (member or not) may ask the pool (`ask_the_pool` in the hunger situation). The
  keeper decides (`pool_request`) on what they believe the asker put in, trust and the pool's size: give, give
  part, or refuse. Every ask, gift and refusal is recorded; refusals leave grievance, gifts gratitude.
- **Capture.** A keeper whose own household runs short, or who is greedy, may take from the pool for themselves
  (`pool_keeper`); a member present may see it.
- **Disputes.** At the autumn meeting a member who believes someone takes without putting in, or that the keeper
  helps himself, may accuse them, leave, or call for the pool to be shared out and ended (`pool_meeting`).
- **Ending.** Fewer than two members, a keeper gone with nobody willing to take it up, or a share-out: the grain
  left goes back in proportion to what the keeper recorded each put in.

No collective strength, no guaranteed protection, no enforcement: a refusal is all a keeper can do, and leaving is
all a member can do.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..people import mind

AID_ACTIONS = {"ask_the_pool"}


@dataclass
class Pool:
    id: str
    village: str
    store: str
    keeper: str
    founder: str
    since: int
    record: str
    members: dict = field(default_factory=dict)       # household -> month joined
    put_in: dict = field(default_factory=lambda: defaultdict(float))    # household -> kg (the keeper's tally)
    taken: dict = field(default_factory=lambda: defaultdict(float))     # household -> kg received
    keeper_took: float = 0.0
    ended: int | None = None
    outcome: str = ""
    keepers: list = field(default_factory=list)
    ever: set = field(default_factory=set)            # every household that was ever a member
    events: list = field(default_factory=list)


class Aid:
    def __init__(self, liv):
        self.liv = liv
        self.w = liv.w
        self.cfg = liv.cfg
        self.pools: dict[str, Pool] = {}
        self.believe: dict[str, dict] = defaultdict(dict)   # observer -> {household: (put in?, record)}
        self.stats = defaultdict(float)

    def on(self) -> bool:
        return bool(self.cfg.get("aid")) and not self.w.variant.get("no_aid")

    # ------------------------------------------------------------ helpers

    def pool_of(self, hid: str) -> Pool | None:
        return next((x for x in self.pools.values() if x.ended is None and hid in x.members), None)

    def pool_here(self, place: str) -> Pool | None:
        return next((x for x in sorted(self.pools.values(), key=lambda x: x.id) if x.ended is None and x.village == place), None)

    def spare(self, p) -> float:
        w = self.w
        return max(0.0, w.grain(w.head(p).id) - 12 * w.need_month(p))     # above a year's need for the household

    def believed_put_in(self, observer, hid: str) -> float:
        """What the observer believes this household put in: the keeper knows; others only what they saw or heard."""
        x = self.pool_of(hid)
        if x is None:
            return 0.0
        if observer.id == x.keeper:
            return x.put_in.get(hid, 0.0)
        b = self.believe[observer.id].get(hid)
        return 1.0 if b and b[0] else 0.0

    # ------------------------------------------------------------ attributes, requirements, roles

    def attr(self, p, name: str):
        w = self.w
        if name == "neighbours_hungry":
            here = w.place(p)
            return min(1.0, sum(1 for h, u in w.known_hungry.items() if u >= w.u - 12 and h != p.household
                                and h.split(":h")[0] == here) / 4)
        if name == "spare_grain":
            return round(min(1.0, self.spare(p) / 600), 3) if w.is_head(p) else 0.0
        if name == "in_pool":
            return int(self.pool_of(p.household) is not None)
        if name == "pool_kg":
            x = self.pool_of(p.household) or self.pool_here(w.place(p))
            return round(min(1.0, w.available(x.store) / 300), 3) if x else 0.0
        if name == "asker_put_in":
            return 0.0
        if name == "free_riders_believed":
            x = self.pool_of(p.household)
            if x is None:
                return 0.0
            fr = [h for h in x.members if h != p.household and x.taken.get(h, 0) > 0 and self.believed_put_in(p, h) <= 0]
            return min(1.0, len(fr) / 2)
        if name == "keeper_suspected":
            x = self.pool_of(p.household)
            return round(mind.recall(p, "saw_keeper_take", x.keeper), 3) if x else 0.0
        if name == "own_short":
            return int(w.grain(w.head(p).id) < 3 * w.need_month(p))
        return None

    def requirement(self, req: str, a, t, ctx):
        w = self.w
        if req == "aid_open":
            return None if self.on() else (f"missing:{req}", "no grain agreements in this world (experiment)")
        if req == "pool_near":
            x = self.pool_of(a.household) or self.pool_here(w.place(a))
            return None if x is not None and w.available(x.store) >= 10 else (f"missing:{req}", "no pool of grain near with grain in it")
        if req == "no_pool_here":
            return None if self.pool_here(w.place(a)) is None else (f"missing:{req}", "there is already a pool here")
        if req == "has_spare":
            return None if self.spare(a) >= self.cfg["aid_min_spare_kg"] else (f"missing:{req}", "has no grain to spare")
        return NotImplemented

    # ------------------------------------------------------------ the month

    def month(self):
        if not self.on():
            return
        w = self.w
        m = w.u % 12
        for x in sorted(self.pools.values(), key=lambda x: x.id):
            if x.ended is None:
                self.tidy(x)
        if m == self.cfg["aid_autumn_month"]:
            for x in sorted(self.pools.values(), key=lambda x: x.id):
                if x.ended is None:
                    self.autumn(x)
            for p in w.living():
                if w.is_head(p) and p.age(w.u) >= 18:
                    self.consider_founding(p)
        for x in sorted(self.pools.values(), key=lambda x: x.id):
            if x.ended is None:
                self.keeper_month(x)

    def consider_founding(self, p):
        w = self.w
        if self.pool_of(p.household) is not None:
            return
        best, d = w.decide(p, "neighbours_in_need", None, {}, cause=[f"fact:hungry_neighbours:{w.place(p)}:{w.u}"])
        if not best or best["id"] != "propose_pooling":
            return
        st = w.household(w.place(p), "store", 0.0)
        st.basis = "a pool of grain kept by one household for its neighbours: an inventory with no mouths"
        n = len(self.pools) + 1
        r = w.record("pool_proposed", f"{p.name} proposes that neighbours put grain by together against hunger", [d],
                     actor=p.id, store=st.id)
        x = Pool(f"pool:{n}", w.place(p), st.id, p.id, p.id, w.u, r, {p.household: w.u}, keepers=[p.id], ever={p.household})
        self.pools[x.id] = x
        self.stats["pools"] += 1
        # neighbours the proposer trusts are asked; each decides
        for q in w.living():
            if q.id == p.id or not w.is_head(q) or w.place(q) != x.village or self.pool_of(q.household) is not None:
                continue
            if w.rel(p.id, q.id)["trust"] < self.cfg["aid_invite_trust"]:
                continue
            extra = {"keeper_trust": round(2 * w.rel(q.id, p.id)["trust"] - 1, 3)}
            b2, d2 = w.decide(q, "pool_invited", p, {}, cause=[r], extra=extra)
            if b2 and b2["id"] == "join_pool":
                x.members[q.household] = w.u
                x.ever.add(q.household)
                w.record("pool_joined", f"{q.name} joins {p.name}'s pool", [d2], actor=q.id, pool=x.id)
            else:
                w.record("pool_declined", f"{q.name} will not join {p.name}'s pool", [d2] if d2 else [r], actor=q.id, pool=x.id)
                self.stats["declined"] += 1
        if len(x.members) < 2:
            self.end(x, "no one joined", r)
            return
        self.autumn(x, first=True)

    def autumn(self, x: Pool, first: bool = False):
        """Each member decides whether to put in; then (not in the founding autumn) the meeting."""
        w = self.w
        for hid in sorted(x.members):
            if hid not in w.heads or x.ended is not None:
                continue
            p = w.persons[w.heads[hid]]
            extra = {"keeper_trust": round(2 * w.rel(p.id, x.keeper)["trust"] - 1, 3),
                     "others_put_in": round(sum(self.believed_put_in(p, h) > 0 for h in x.members if h != hid) / max(1, len(x.members) - 1), 3)}
            best, d = w.decide(p, "pool_autumn", w.persons[x.keeper], {}, cause=[x.record], extra=extra)
            if best and best["id"] == "put_in":
                kg = round(self.cfg["aid_share"] * self.spare(p), 1)
                got = w.move(hid, x.store, kg, d, "put by in the pool") if kg >= 5 else 0.0
                if got:
                    x.put_in[hid] += got
                    self.stats["contributed_kg"] += got
                    rr = w.record("pool_put_in", f"{p.name} puts {got:g} kg by in the pool", [d], actor=p.id, pool=x.id, kg=got)
                    self.witness(x, p, rr, True)
            elif best:
                rr = w.record("pool_held_back", f"{p.name} puts nothing by this year", [d], actor=p.id, pool=x.id)
                self.stats["held_back"] += 1
                self.witness(x, p, rr, False)
        if not first:
            self.meeting(x)

    def witness(self, x: Pool, p, rec: str, put: bool):
        """The keeper always knows. A neighbour may see it; otherwise they know nothing yet."""
        w = self.w
        for hid in sorted(x.members):
            if hid not in w.heads or hid == p.household:
                continue
            q = w.persons[w.heads[hid]]
            if q.id == x.keeper or w.roll("see_put", q.id, rec) < self.cfg["aid_see_chance"]:
                self.believe[q.id][p.household] = (put, rec)

    def tell(self, a, b, trust: float):
        """What one believes of who put in passes to someone who talks with them and trusts them."""
        if not self.on() or trust < 0.3:
            return
        for hid, (put, rec) in list(self.believe[a.id].items()):
            if hid != b.household and hid not in self.believe[b.id] and self.w.roll("tell_put", a.id, b.id, hid, self.w.u) < trust:
                self.believe[b.id][hid] = (put, rec)

    def act(self, a, best, d):
        """`ask_the_pool` (hunger): the keeper decides."""
        w = self.w
        x = self.pool_of(a.household) or self.pool_here(w.place(a))
        if x is None or x.keeper not in w.region.people:
            return
        k = w.persons[x.keeper]
        hid = a.household
        need = 2 * w.need_month(a)
        extra = {"asker_put_in": 1.0 if self.believed_put_in(k, hid) > 0 else (-0.5 if hid in x.members else -1.0),
                 "pool_kg": round(min(1.0, w.available(x.store) / 300), 3),
                 "asker_took_before": round(min(1.0, x.taken.get(hid, 0) / 100), 3)}
        r0 = w.record("pool_asked", f"{a.name} asks {k.name} for grain from the pool", [d], actor=a.id, target=k.id, pool=x.id,
                      member=hid in x.members)
        self.stats["asked"] += 1
        if hid == k.household:
            ans, d2 = {"id": "give"}, r0          # the keeper's own household asks nobody: counted as the keeper taking
        else:
            ans, d2 = w.decide(k, "pool_request", a, {}, cause=[r0], extra=extra)
        if not ans:
            return
        if ans["id"] in ("give", "give_part"):
            kg = need if ans["id"] == "give" else need / 2
            got = w.move(x.store, hid, kg, d2, "from the pool")
            x.taken[hid] += got
            self.stats["given_kg"] += got
            self.stats["given_to_members_kg" if hid in x.members else "given_to_others_kg"] += got
            if hid == k.household:
                x.keeper_took += got
            elif got:
                mind.remember(a, "gratitude", k.id, d2, w.u, 0.4, f"{k.name} gave us grain from the pool")
                w.nudge(a.id, k.id, "trust", 0.05)
        else:
            self.stats["refused"] += 1
            w.record("pool_refused", f"{k.name} refuses {a.name} grain from the pool", [d2], actor=k.id, target=a.id, pool=x.id)
            mind.remember(a, "grievance", k.id, d2, w.u, 0.5 if hid in x.members else 0.3, f"{k.name} would not give us from the pool")
            w.nudge(a.id, k.id, "trust", -0.08)

    def keeper_month(self, x: Pool):
        w = self.w
        if x.keeper not in w.region.people or w.available(x.store) < 20:
            return
        k = w.persons[x.keeper]
        if not (self.attr(k, "own_short") or w.u % 3 == 1):
            return
        best, d = w.decide(k, "pool_keeper", None, {}, cause=[x.record])
        if best and best["id"] == "take_for_self":
            got = w.move(x.store, k.household, round(min(w.available(x.store), 3 * w.need_month(k)), 1), d, "the keeper takes from the pool")
            x.keeper_took += got
            self.stats["keeper_took_kg"] += got
            rr = w.record("keeper_takes", f"{k.name} takes {got:g} kg from the pool for his own household", [d],
                          actor=k.id, pool=x.id, kg=got)
            for hid in sorted(x.members):
                if hid in w.heads and hid != k.household and w.roll("see_take", hid, rr) < self.cfg["aid_see_chance"]:
                    q = w.persons[w.heads[hid]]
                    mind.remember(q, "saw_keeper_take", k.id, rr, w.u, 0.7, f"I saw {k.name} take from the pool for himself")

    def meeting(self, x: Pool):
        """Once a year: each member may stay, accuse someone of taking without putting in, accuse the keeper,
        leave, or call for the pool to be shared out."""
        w = self.w
        for hid in sorted(x.members):
            if x.ended is not None or hid not in w.heads or hid not in x.members:
                continue
            p = w.persons[w.heads[hid]]
            if p.id == x.keeper:
                continue
            fr = [h for h in sorted(x.members) if h != hid and x.taken.get(h, 0) > 0 and self.believed_put_in(p, h) <= 0
                  and h in w.heads]
            others = {"free_rider": w.persons[w.heads[fr[0]]] if fr else None}
            best, d = w.decide(p, "pool_meeting", w.persons[x.keeper], {}, others=others, cause=[x.record])
            if not best:
                continue
            a = best["id"]
            x.events.append((a, w.u))
            if a == "accuse_free_rider" and best.get("_t") is not None:
                t = best["_t"]
                true = x.put_in.get(t.household, 0) <= 0
                rr = w.record("pool_dispute", f"{p.name} says {t.name} takes from the pool and puts nothing in", [d],
                              actor=p.id, target=t.id, pool=x.id, true=true)
                self.stats["disputes"] += 1
                self.stats["disputes_true" if true else "disputes_false"] += 1
                mind.remember(t, "grievance", p.id, rr, w.u, 0.4 if true else 0.7, f"{p.name} called me a taker at the pool")
                w.nudge(t.id, p.id, "trust", -0.1)
                k = w.persons[x.keeper]
                kb, kd = w.decide(k, "pool_dispute_heard", t, {}, cause=[rr])
                if kb and kb["id"] == "put_out":
                    x.members.pop(t.household, None)
                    w.record("pool_put_out", f"{k.name} puts {t.name} out of the pool", [kd], actor=k.id, target=t.id, pool=x.id)
                    mind.remember(t, "grievance", k.id, kd, w.u, 0.6, f"{k.name} put us out of the pool")
                elif kb and kb["id"] == "defend":
                    w.nudge(p.id, k.id, "trust", -0.05)
            elif a == "accuse_keeper":
                k = w.persons[x.keeper]
                rr = w.record("pool_dispute", f"{p.name} says {k.name} keeps the pool for himself", [d], actor=p.id,
                              target=k.id, pool=x.id, true=x.keeper_took > 0)
                self.stats["disputes"] += 1
                self.stats["disputes_true" if x.keeper_took > 0 else "disputes_false"] += 1
                w.nudge(p.id, k.id, "trust", -0.15)
                mind.remember(k, "grievance", p.id, rr, w.u, 0.5, f"{p.name} called me a thief before the neighbours")
            elif a == "leave_pool":
                x.members.pop(hid, None)
                w.record("pool_left", f"{p.name} leaves the pool", [d], actor=p.id, pool=x.id)
                self.stats["left_pool"] += 1
            elif a == "call_to_end":
                self.end(x, f"shared out at {p.name}'s call", d)
        if x.ended is None and len([h for h in x.members if h in w.heads]) < 2:
            self.end(x, "too few left", x.record)

    def tidy(self, x: Pool):
        """Members who have gone; a keeper who has gone (another member may take it up, or the pool ends)."""
        w = self.w
        for hid in list(x.members):
            if hid not in w.heads:
                x.members.pop(hid)
        if x.keeper in w.region.people and w.persons[x.keeper].household in w.heads:
            return
        cands = [w.persons[w.heads[h]] for h in sorted(x.members) if h in w.heads]
        for c in sorted(cands, key=lambda c: (-w.rel(c.id, x.keeper)["trust"], c.id)):
            best, d = w.decide(c, "pool_keeperless", None, {}, cause=[x.record])
            if best and best["id"] == "take_up_keeping":
                w.record("pool_new_keeper", f"{c.name} takes up the keeping of the pool", [d], actor=c.id, pool=x.id)
                x.keeper = c.id
                x.keepers.append(c.id)
                return
        self.end(x, "the keeper is gone and no one takes it up", x.record)

    def end(self, x: Pool, why: str, cause: str):
        """The grain left goes back in proportion to what the keeper recorded each put in."""
        w = self.w
        x.ended, x.outcome = w.u, why
        left = w.available(x.store)
        tot = sum(v for h, v in x.put_in.items() if h in w.heads)
        r = w.record("pool_ended", f"the pool ends: {why}", [cause], pool=x.id, left_kg=round(left, 1))
        if left > 0 and tot > 0:
            for h in sorted(x.put_in):
                if h in w.heads and x.put_in[h] > 0:
                    w.move(x.store, h, round(left * x.put_in[h] / tot, 1), r, "shared out when the pool ended")
        if w.available(x.store) > 0:
            k = x.keeper if x.keeper in w.region.people else None
            dst = w.persons[k].household if k and w.persons[k].household in w.heads else None
            if dst:
                w.move(x.store, dst, w.available(x.store), r, "left with the keeper when the pool ended")

    # ------------------------------------------------------------ what happened

    def accuracy(self) -> dict:
        """How often what members believe about who put in is right."""
        w = self.w
        right = wrong = 0
        for obs, bs in self.believe.items():
            for hid, (put, _) in bs.items():
                x = next((x for x in self.pools.values() if hid in x.put_in or hid in x.members), None)
                if x is None:
                    continue
                truth = x.put_in.get(hid, 0) > 0
                right += put == truth
                wrong += put != truth
        unknown = 0
        for x in self.pools.values():
            hs = set(x.members) | set(x.put_in)
            for h in hs:
                for g in hs:
                    if h != g and h in w.heads and g not in self.believe.get(w.heads[h], {}):
                        unknown += 1
        return {"beliefs_right": right, "beliefs_wrong": wrong, "not_known": unknown}

    def report(self) -> dict:
        ps = []
        for x in sorted(self.pools.values(), key=lambda x: x.id):
            ps.append({"id": x.id, "village": x.village, "since": x.since, "ended": x.ended, "outcome": x.outcome or "still running",
                       "months": (x.ended if x.ended is not None else self.w.u) - x.since, "members_ever": len(x.ever),
                       "members_end": len(x.members), "put_in_kg": round(sum(x.put_in.values()), 1),
                       "taken_kg": round(sum(x.taken.values()), 1), "keeper_took_kg": round(x.keeper_took, 1),
                       "keepers": len(x.keepers), "takers_who_put_nothing": sum(1 for h, v in x.taken.items() if v > 0 and x.put_in.get(h, 0) <= 0),
                       "meeting": dict(__import__("collections").Counter(a for a, _ in x.events))})
        return {"pools": ps, "stats": {k: round(v, 1) for k, v in self.stats.items()}, "information": self.accuracy()}
