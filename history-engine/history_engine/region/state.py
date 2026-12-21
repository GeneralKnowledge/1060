"""The shared regional world state (spec section 3).

One `Region` per run. It holds the one `settlements.Economy` every subsystem
reads and writes, the person registry, the knowledge each settlement holds,
persistent conditions and the ledger. Nothing keeps its own copy of a
settlement, a household or a person.

Resolution (spec section 2). A household is *full* when it has a person list
and *aggregate* when it has only a head count. Both use the same `Household`
API. An aggregate household is promoted to full, with deterministic person
ids, the first time something needs one of its members; the promotion is a
ledger record with its cause. Head counts are whole numbers from the start so
promotion never changes how many mouths a household feeds (invariant 7).
"""

from __future__ import annotations

import hashlib
import json
import random

from ..settlements import Economy, Household

INVARIANTS = ("one_place", "conservation", "no_double_count", "knowledge_local", "caused", "determinism",
              "resolution")


class Region:
    def __init__(self, economy: Economy, config: dict, seed: int = 0):
        self.economy = economy
        self.config = config
        self.seed = seed
        self.meta: dict = {}            # settlement id -> {anchor, role, resolution, reason, basis, ...}
        self.people: dict = {}          # person id -> {id, household, settlement, location, origin}
        self.knowledge: dict = {}       # settlement id -> {event id: {arrived_day, year, from, km, basis}}
        self.conditions: list = []      # {id, settlement, kind, start, end, cause}
        self.ledger: list = []          # every change: {id, week, phase, kind, causes, ...}
        self.army: set = set()          # person ids away in an army (R5); never counted as household workers
        self.clock = {"year": None, "week": None, "day": None, "phase": "start"}
        self._n = 0

    # -- the ledger ------------------------------------------------------------
    def record(self, kind: str, causes: list, **data) -> str:
        """Append one change. `causes` are ids: ledger records, `roll:...`, `start`, `fact:...`,
        or engine chronicle ids (`event:...`)."""
        self._n += 1
        rid = f"reg:{self._n:07d}"
        self.ledger.append({"id": rid, "kind": kind, "causes": list(causes), "year": self.clock["year"],
                            "week": self.clock["week"], "phase": self.clock["phase"], **data})
        return rid

    # -- resolution ------------------------------------------------------------
    def households(self):
        for s in self.economy.settlements.values():
            yield from s.households

    def is_full(self, h: Household) -> bool:
        return bool(h.people) or h.members == 0

    def add_people(self, h: Household, cause: str, origin: str = "generated") -> list:
        """Give a household its person list: `{household}:p{k}`, one per head counted."""
        n = round(h.members)
        ids = [f"{h.id}:p{k + 1:02d}" for k in range(n)]
        for pid in ids:
            self.people[pid] = {"id": pid, "household": h.id, "settlement": h.settlement, "location": h.settlement,
                                "origin": origin}
        h.people = list(ids)
        h.members = float(len(ids))
        return ids

    def promote(self, hid: str, cause: str) -> list:
        """Aggregate -> full, on demand. Returns the person ids (unchanged if already full)."""
        h = self.economy.household(hid)
        if h.people:
            return list(h.people)
        ids = self.add_people(h, cause)
        self.record("promote", [cause], household=hid, settlement=h.settlement, people=len(ids))
        return ids

    # -- invariants ------------------------------------------------------------
    def totals(self) -> dict:
        """Grain and goods in the whole region (kg)."""
        st = sum(h.store_kg for h in self.households())
        gd = sum(h.goods_kg for h in self.households())
        lord = sum(s.lord_store_kg for s in self.economy.settlements.values())
        return {"store_kg": round(st, 1), "goods_kg": round(gd, 1), "lord_store_kg": round(lord, 1)}

    def check(self) -> list:
        """Invariants 1, 3, 5 and 7 on the current state (2 is checked by the run around each phase,
        4 by the decision code that cites news, 6 by replaying a run). Returns violations."""
        bad = []
        where: dict = {}
        for h in self.households():
            if h.people and abs(h.members - len(h.people)) > 1e-9:
                bad.append({"invariant": "resolution", "household": h.id, "members": h.members, "people": len(h.people)})
            if not h.people and abs(h.members - round(h.members)) > 1e-9:
                bad.append({"invariant": "resolution", "household": h.id, "members": h.members,
                            "text": "aggregate head count is not whole: promotion would change mouths"})
            for p in h.people:
                if p in where:
                    bad.append({"invariant": "one_place", "person": p, "households": [where[p], h.id]})
                where[p] = h.id
                rec = self.people.get(p)
                if rec is None or rec["household"] != h.id:
                    bad.append({"invariant": "one_place", "person": p, "household": h.id,
                                "registry": rec and rec["household"]})
            for c in h.crew or ():
                if c.get("person") in self.army:
                    bad.append({"invariant": "no_double_count", "person": c["person"], "household": h.id})
        for pid, rec in self.people.items():
            if pid not in where:
                bad.append({"invariant": "one_place", "person": pid, "text": "in the registry but in no household"})
        ids = {r["id"] for r in self.ledger}
        for r in self.ledger:
            for c in r["causes"]:
                if not (c in ids or c == "start" or c.startswith(("roll:", "fact:", "event:", "sig:", "config:"))):
                    bad.append({"invariant": "caused", "record": r["id"], "cause": c})
            if not r["causes"]:
                bad.append({"invariant": "caused", "record": r["id"], "text": "no cause"})
        return bad

    # -- summaries ---------------------------------------------------------------
    def counts(self) -> dict:
        out = {}
        for sid, s in self.economy.settlements.items():
            full = [h for h in s.households if h.people]
            out[sid] = {"name": s.name, "households": len(s.households), "full_households": len(full),
                        "people": int(sum(h.mouths() for h in s.households)),
                        "simulated_people": sum(len(h.people) for h in full)}
        return out

    def digest(self) -> str:
        """Hash of the ledger and the economy's state: same seed and config -> same digest (invariant 6)."""
        blob = json.dumps({"ledger": self.ledger, "state": self.economy.state(),
                           "knowledge": self.knowledge, "people": self.people}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def rng(self, *key) -> random.Random:
        return random.Random(":".join(map(str, ("region", self.seed, *key))))
