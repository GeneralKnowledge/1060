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

What members believe is scoped to one pool and one season: (pool, household) -> {season: put in or not}. Withdrawals
are known the same way (the keeper knows; others by seeing or hearing). Nobody reads the pool's tally except the
keeper, and nobody reads another household's store.

Controlled variants (2026-12-21 review; experiments, not rules proposed for the world), each one change:

- `member_priority`: the agreement holds back enough for members (two months' need each); outsiders are served only
  from what lies above that.
- `nonmember_budget`: gifts to outsiders in a pool year are limited to `aid_nonmember_share` of what was put in at
  the last autumn.
- `keeper_challenge`: when a member accuses the keeper at the meeting, every other member decides whether to back it;
  with a majority the accuser keeps the pool from then on.
- `accurate_info`: every member sees every contribution, hold-back, gift and keeper's taking.
- `shareout_net`: at the end grain goes back in proportion to what each put in less what each took out (default:
  gross contributions, withdrawals not subtracted).
"""

from __future__ import annotations

from collections import Counter, defaultdict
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
    season_put: dict = field(default_factory=dict)    # (household, season) -> kg put in that autumn (the tally)
    takes: list = field(default_factory=list)         # (household, kg, member then?, had put in before?, kind, unit)
    returned: dict = field(default_factory=lambda: defaultdict(float))  # household -> kg shared back at the end
    last_autumn_kg: float = 0.0
    outsiders_since_autumn: float = 0.0
    shareout: str = ""
    able: dict = field(default_factory=dict)          # (household, season) -> had enough spare to put anything in


class Aid:
    def __init__(self, liv):
        self.liv = liv
        self.w = liv.w
        self.cfg = liv.cfg
        self.pools: dict[str, Pool] = {}
        # observer -> {(pool, household): {season: (put in?, record)}}
        self.believe: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
        self.took_seen: dict[str, dict] = defaultdict(dict)   # observer -> {(pool, household): record}
        self.stats = defaultdict(float)

    def on(self) -> bool:
        return bool(self.cfg.get("aid")) and not self.w.variant.get("no_aid")

    def var(self, name: str) -> bool:
        return bool(self.w.variant.get(name))

    def see_chance(self) -> float:
        return 1.0 if self.var("accurate_info") else self.cfg["aid_see_chance"]

    def season(self) -> int:
        return (self.w.u - self.cfg["aid_autumn_month"]) // 12

    # ------------------------------------------------------------ helpers

    def pool_of(self, hid: str) -> Pool | None:
        return next((x for x in self.pools.values() if x.ended is None and hid in x.members), None)

    def pool_here(self, place: str) -> Pool | None:
        return next((x for x in sorted(self.pools.values(), key=lambda x: x.id) if x.ended is None and x.village == place), None)

    def spare(self, p) -> float:
        w = self.w
        return max(0.0, w.grain(w.head(p).id) - 12 * w.need_month(p))     # above a year's need for the household

    def believed_put_in(self, observer, hid: str, x: Pool | None = None) -> float:
        """Whether the observer believes this household has put into this pool: the keeper keeps the tally; others
        know only what they saw or heard about this pool. Not knowing counts as not believing."""
        x = x or self.pool_of(hid)
        if x is None:
            return 0.0
        if observer.id == x.keeper:
            return x.put_in.get(hid, 0.0)
        seasons = self.believe[observer.id].get((x.id, hid), {})
        return 1.0 if any(put for put, _ in seasons.values()) else 0.0

    def believed_took(self, observer, hid: str, x: Pool) -> bool:
        if observer.id == x.keeper:
            return any(h == hid for h, *_ in x.takes)
        return (x.id, hid) in self.took_seen[observer.id]

    def believed_free_riders(self, p, x: Pool) -> list:
        w = self.w
        return [h for h in sorted(x.members) if h != p.household and h in w.heads and self.believed_took(p, h, x)
                and self.believed_put_in(p, h, x) <= 0]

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
            return min(1.0, len(self.believed_free_riders(p, x)) / 2)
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
        x.last_autumn_kg, x.outsiders_since_autumn = 0.0, 0.0
        for hid in sorted(x.members):
            if hid not in w.heads or x.ended is not None:
                continue
            p = w.persons[w.heads[hid]]
            extra = {"keeper_trust": round(2 * w.rel(p.id, x.keeper)["trust"] - 1, 3),
                     "others_put_in": round(sum(self.believed_put_in(p, h, x) > 0 for h in x.members if h != hid) / max(1, len(x.members) - 1), 3)}
            best, d = w.decide(p, "pool_autumn", w.persons[x.keeper], {}, cause=[x.record], extra=extra)
            x.able[(hid, self.season())] = self.cfg["aid_share"] * self.spare(p) >= 5
            if best and best["id"] == "put_in":
                kg = round(self.cfg["aid_share"] * self.spare(p), 1)
                got = w.move(hid, x.store, kg, d, "put by in the pool") if kg >= 5 else 0.0
                if got:
                    x.put_in[hid] += got
                    x.season_put[(hid, self.season())] = x.season_put.get((hid, self.season()), 0.0) + got
                    x.last_autumn_kg += got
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
            if q.id == x.keeper or w.roll("see_put", q.id, rec) < self.see_chance():
                self.believe[q.id][(x.id, p.household)][self.season()] = (put, rec)

    def witness_take(self, x: Pool, hid: str, rec: str):
        w = self.w
        for m in sorted(x.members):
            if m not in w.heads or m == hid:
                continue
            q = w.persons[w.heads[m]]
            if q.id != x.keeper and w.roll("see_take", q.id, rec) < self.see_chance():
                self.took_seen[q.id][(x.id, hid)] = rec

    def tell(self, a, b, trust: float):
        """What one believes of who put in or took out passes to someone who talks with them and trusts them."""
        if not self.on() or trust < 0.3:
            return
        u = self.w.u
        for (pid, hid), seasons in list(self.believe[a.id].items()):
            if hid == b.household:
                continue
            for sea, (put, rec) in list(seasons.items()):
                if sea not in self.believe[b.id][(pid, hid)] and self.w.roll("tell_put", a.id, b.id, hid, sea, u) < trust:
                    self.believe[b.id][(pid, hid)][sea] = (put, rec)
        for (pid, hid), rec in list(self.took_seen[a.id].items()):
            if hid != b.household and (pid, hid) not in self.took_seen[b.id] and self.w.roll("tell_took", a.id, b.id, hid, u) < trust:
                self.took_seen[b.id][(pid, hid)] = rec

    def act(self, a, best, d):
        """`ask_the_pool` (hunger): the keeper decides."""
        w = self.w
        x = self.pool_of(a.household) or self.pool_here(w.place(a))
        if x is None or x.keeper not in w.region.people:
            return
        k = w.persons[x.keeper]
        hid = a.household
        member = hid in x.members
        need = 2 * w.need_month(a)
        extra = {"asker_put_in": 1.0 if self.believed_put_in(k, hid, x) > 0 else (-0.5 if member else -1.0),
                 "pool_kg": round(min(1.0, w.available(x.store) / 300), 3),
                 "asker_took_before": round(min(1.0, sum(kg for h, kg, *_ in x.takes if h == hid) / 100), 3)}
        r0 = w.record("pool_asked", f"{a.name} asks {k.name} for grain from the pool", [d], actor=a.id, target=k.id, pool=x.id,
                      member=member)
        self.stats["asked"] += 1
        self.stats["asked_members" if member else "asked_outsiders"] += 1
        cap = self.outsider_cap(x) if not member else None
        if cap is not None and cap < 5:
            # the agreement's own terms (variant), not the keeper's choice
            self.stats["refused_by_terms"] += 1
            w.record("pool_refused", f"{k.name} tells {a.name} the pool's grain is held for its members", [r0], actor=k.id,
                     target=a.id, pool=x.id, by_terms=True)
            mind.remember(a, "grievance", k.id, r0, w.u, 0.2, f"{k.name} said the pool was not for us")
            return
        if hid == k.household:
            ans, d2 = {"id": "give"}, r0          # the keeper's own household asks nobody: counted as the keeper taking
        else:
            ans, d2 = w.decide(k, "pool_request", a, {}, cause=[r0], extra=extra)
        if not ans:
            return
        if ans["id"] in ("give", "give_part"):
            kg = need if ans["id"] == "give" else need / 2
            if cap is not None:
                kg = min(kg, cap)
            put_before = x.put_in.get(hid, 0) > 0
            got = w.move(x.store, hid, kg, d2, "from the pool")
            if not got:
                return
            x.taken[hid] += got
            self.stats["given_kg"] += got
            self.stats["given_to_members_kg" if member else "given_to_others_kg"] += got
            kind = "keeper" if hid == k.household else ("member" if member else "outsider")
            x.takes.append((hid, got, member, put_before, kind, w.u))
            if not member:
                x.outsiders_since_autumn += got
            if hid == k.household:
                x.keeper_took += got
            else:
                mind.remember(a, "gratitude", k.id, d2, w.u, 0.4, f"{k.name} gave us grain from the pool")
                w.nudge(a.id, k.id, "trust", 0.05)
            rg = w.record("pool_gave", f"{a.name}'s household has {got:g} kg from the pool", [d2] if d2 != r0 else [r0],
                          actor=k.id, target=a.id, pool=x.id, kg=got, member=member)
            self.witness_take(x, hid, rg)
        else:
            self.stats["refused"] += 1
            w.record("pool_refused", f"{k.name} refuses {a.name} grain from the pool", [d2], actor=k.id, target=a.id, pool=x.id)
            mind.remember(a, "grievance", k.id, d2, w.u, 0.5 if member else 0.3, f"{k.name} would not give us from the pool")
            w.nudge(a.id, k.id, "trust", -0.08)

    def outsider_cap(self, x: Pool) -> float | None:
        """What the agreement lets the keeper give an outsider (variants only; None = no limit)."""
        w = self.w
        caps = []
        if self.var("member_priority"):
            reserve = sum(2 * w.need_month(w.persons[w.heads[h]]) for h in x.members if h in w.heads)
            caps.append(max(0.0, w.available(x.store) - reserve))
        if self.var("nonmember_budget"):
            caps.append(max(0.0, self.cfg.get("aid_nonmember_share", 0.25) * x.last_autumn_kg - x.outsiders_since_autumn))
        return min(caps) if caps else None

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
            if not got:
                return
            x.keeper_took += got
            x.takes.append((k.household, got, k.household in x.members, x.put_in.get(k.household, 0) > 0, "keeper", w.u))
            self.stats["keeper_took_kg"] += got
            rr = w.record("keeper_takes", f"{k.name} takes {got:g} kg from the pool for his own household", [d],
                          actor=k.id, pool=x.id, kg=got)
            for hid in sorted(x.members):
                if hid in w.heads and hid != k.household and w.roll("see_take", hid, rr) < self.see_chance():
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
            fr = self.believed_free_riders(p, x)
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
                if self.var("keeper_challenge"):
                    self.challenge(x, p, rr)
            elif a == "leave_pool":
                x.members.pop(hid, None)
                w.record("pool_left", f"{p.name} leaves the pool", [d], actor=p.id, pool=x.id)
                self.stats["left_pool"] += 1
            elif a == "call_to_end":
                self.end(x, f"shared out at {p.name}'s call", d)
        if x.ended is None and len([h for h in x.members if h in w.heads]) < 2:
            self.end(x, "too few left", x.record)

    def challenge(self, x: Pool, accuser, rr: str):
        """Variant `keeper_challenge`: every other member decides whether to back the accusation; with a majority of
        the members other than the keeper, the accuser keeps the pool from then on."""
        w = self.w
        k = w.persons[x.keeper]
        voters = [w.persons[w.heads[h]] for h in sorted(x.members) if h in w.heads and w.heads[h] not in (k.id, accuser.id)]
        backers, ds = [accuser.id], [rr]
        for q in voters:
            b, d = w.decide(q, "pool_challenge", k, {}, cause=[rr])
            if b and b["id"] == "back_challenge":
                backers.append(q.id)
                ds.append(d)
        self.stats["challenges"] += 1
        if 2 * len(backers) > len(voters) + 1:
            w.record("pool_keeper_replaced", f"the neighbours take the keeping of the pool from {k.name} and give it to {accuser.name}",
                     ds, actor=accuser.id, target=k.id, pool=x.id, backers=len(backers), of=len(voters) + 1)
            mind.remember(k, "grievance", accuser.id, rr, w.u, 0.6, f"{accuser.name} took the pool's keeping from me")
            x.keeper = accuser.id
            x.keepers.append(accuser.id)
            self.stats["keepers_replaced"] += 1
        else:
            w.record("pool_challenge_failed", f"too few back {accuser.name} against {k.name}", ds, actor=accuser.id,
                     target=k.id, pool=x.id, backers=len(backers), of=len(voters) + 1)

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
        """The grain left goes back by the keeper's tally: in proportion to gross contributions (default), or with
        variant `shareout_net` to contributions less what each household took out. The rule is recorded."""
        w = self.w
        x.ended, x.outcome = w.u, why
        left = w.available(x.store)
        rule = "net" if self.var("shareout_net") else "gross"
        took = defaultdict(float)
        for h, kg, *_ in x.takes:
            took[h] += kg
        weight = {h: (max(0.0, v - took[h]) if rule == "net" else v) for h, v in x.put_in.items() if h in w.heads and v > 0}
        if rule == "net" and not any(weight.values()):
            rule, weight = "gross (nobody in credit)", {h: v for h, v in x.put_in.items() if h in w.heads and v > 0}
        x.shareout = rule
        tot = sum(weight.values())
        r = w.record("pool_ended", f"the pool ends: {why}", [cause], pool=x.id, left_kg=round(left, 1), shareout=rule)
        if left > 0 and tot > 0:
            for h in sorted(weight):
                if weight[h] > 0:
                    got = w.move(x.store, h, round(left * weight[h] / tot, 1), r, "shared out when the pool ended")
                    x.returned[h] += got
        if w.available(x.store) > 0:
            k = x.keeper if x.keeper in w.region.people else None
            dst = w.persons[k].household if k and w.persons[k].household in w.heads else None
            if dst:
                x.returned[dst] += w.move(x.store, dst, w.available(x.store), r, "left with the keeper when the pool ended")

    # ------------------------------------------------------------ what happened

    def accuracy(self) -> dict:
        """What members other than the keeper believe about who put in, scored against that pool's tally for that
        season. Not knowing is counted apart: decisions treat it as "did not put in"."""
        w = self.w
        out = Counter()
        for obs, bs in self.believe.items():
            for (pid, hid), seasons in bs.items():
                x = self.pools[pid]
                if obs in x.keepers:
                    continue
                for sea, (put, _) in seasons.items():
                    truth = x.season_put.get((hid, sea), 0) > 0
                    out["beliefs_right" if put == truth else "beliefs_wrong"] += 1
        # every member-season contribution a fellow member (not the keeper) did not know about
        for x in self.pools.values():
            for (hid, sea), kg in x.season_put.items():
                for m in x.ever:
                    if m == hid or m not in w.heads or w.heads[m] in x.keepers:
                        continue
                    if sea not in self.believe.get(w.heads[m], {}).get((x.id, hid), {}):
                        out["put_in_not_known"] += 1
                    else:
                        out["put_in_known"] += 1
        return dict(out)

    def flows(self, x: Pool) -> dict:
        """Who took what, split as the review asked; net benefit per household ever in the pool."""
        took = defaultdict(float)
        for h, kg, *_ in x.takes:
            took[h] += kg
        keeper_hh = {self.w.persons[k].household for k in x.keepers if k in self.w.persons}
        mwc = {h for h, kg, member, put_before, kind, _ in x.takes if kind == "member" and not put_before}
        put_any = {h for (h, _), kg in x.season_put.items() if kg > 0}
        held_while_able = {h for (h, sea), ok in x.able.items() if ok and h not in put_any}
        mwc_kg = lambda pick: round(sum(kg for h, kg, m, pb, kind, _ in x.takes if kind == "member" and not pb and pick(h)), 1)
        out = {h for h, kg, member, put_before, kind, _ in x.takes if kind == "outsider"}
        net = {h: round(took[h] + x.returned.get(h, 0) - x.put_in.get(h, 0), 1) for h in set(x.ever) | set(took) | set(x.put_in)}
        return {
            "members_took_without_putting_in": len(mwc),
            "members_took_without_putting_in_kg": round(sum(kg for h, kg, m, pb, kind, _ in x.takes if kind == "member" and not pb), 1),
            "of_which_could_have_put_in": len(mwc & held_while_able),
            "of_which_could_have_put_in_kg": mwc_kg(lambda h: h in held_while_able),
            "of_which_never_had_spare": len(mwc - held_while_able),
            "of_which_never_had_spare_kg": mwc_kg(lambda h: h not in held_while_able),
            "outsider_households_helped": len(out),
            "outsider_relief_kg": round(sum(kg for h, kg, m, pb, kind, _ in x.takes if kind == "outsider"), 1),
            "contributors_received_nothing": sum(1 for h, v in x.put_in.items() if v > 0 and took[h] <= 0 and h not in keeper_hh),
            "keeper_took_kg": round(sum(kg for h, kg, m, pb, kind, _ in x.takes if kind == "keeper"), 1),
            "returned_kg": round(sum(x.returned.values()), 1),
            "net": net, "keeper_households": sorted(keeper_hh),
        }

    def report(self) -> dict:
        ps = []
        for x in sorted(self.pools.values(), key=lambda x: x.id):
            f = self.flows(x)
            ps.append({"id": x.id, "village": x.village, "since": x.since, "ended": x.ended, "outcome": x.outcome or "still running",
                       "months": (x.ended if x.ended is not None else self.w.u) - x.since, "members_ever": len(x.ever),
                       "members_end": len(x.members), "put_in_kg": round(sum(x.put_in.values()), 1),
                       "taken_kg": round(sum(kg for _, kg, *_ in x.takes), 1), "keepers": len(x.keepers),
                       "shareout": x.shareout, "meeting": dict(Counter(a for a, _ in x.events)), **f})
        return {"pools": ps, "stats": {k: round(v, 1) for k, v in self.stats.items()}, "information": self.accuracy()}
