"""The weekly loop with six phases on one shared world state (spec section 4).

Each week runs, in order:
  1 world      engine events whose date falls in the week are released
  2 news       word of released events reaches settlements (arrival day kept)
  3 activity   settlement and household activity, journeys (hooks; urban activity is R2)
  4 resources  prices, supply, the Michaelmas harvest (`Economy.step_harvest`)
  5 decisions  character decisions and consequences (hooks; people are R3)
  6 records    ledger, conditions, the monthly invariant audit

Stages R2-R5 plug into phases through `hooks` ({phase: [fn(run, ctx)]}), so the
order and the audit stay the same as the simulation grows.

R1 limit, said plainly: the engine still runs its own timeline first (record
runs read nothing from the region), and phase 1 releases its chronicle week by
week. Reading the live economy when an army is raised is stage R5; until then
nothing the region does can change the engine, and test T10 checks that the
engine's chronicle is the same with the region on or off.

News in R1 travels by the route graph at messenger speed (news.reaching's
basis) to each settlement as a whole; carried by people, with versions and
confidence, is stage R3.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict

from ..settlements import MICHAELMAS

PHASES = ("world", "news", "activity", "resources", "decisions", "records")
MAY_CHANGE_STORES = {"resources", "decisions"}     # invariant 2: grain moves only here
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MICHAELMAS_DAY = 29


def year_len(y: int) -> int:
    return 366 if y % 4 == 0 else 365            # Julian calendar


def month_start(y: int, m: int) -> int:
    d = sum(MONTH_DAYS[: m - 1])
    return d + (1 if y % 4 == 0 and m > 2 else 0)


def month_of(y: int, day: int) -> int:
    for m in range(12, 0, -1):
        if day >= month_start(y, m):
            return m
    return 1


class Run:
    def __init__(self, region, chronicle: list | None = None, world: dict | None = None, travel=None,
                 hooks: dict | None = None, statuses=("recorded", "alternative", "generated")):
        self.region = region
        self.chronicle = sorted(chronicle or [], key=lambda e: (e["year"], self._month(e), e["id"]))
        self.world = world
        self.travel = travel
        self.hooks = {p: list((hooks or {}).get(p, ())) for p in PHASES}
        self.statuses = statuses
        self.released: list = []         # (record id, entry, absolute day)
        self.pending: list = []          # news on its way: {settlement, event, record, arrive}
        self.signals = Counter()
        self.signals_by = defaultdict(Counter)
        self.violations: list = []
        self.audits = 0
        self.ctx: dict = {}

    @staticmethod
    def _month(e) -> int:
        return int(e.get("month") or (e.get("data") or {}).get("month") or 1)

    # -- the loop -----------------------------------------------------------------
    def run(self, start: int | None = None, end: int | None = None) -> Run:
        rc = self.region.config["region"]
        start, end = start or rc["start"], end or rc["end"]
        self.t0 = time.time()
        self.base_day = {}
        d0 = 0
        for y in range(start, end + 1):
            self.base_day[y] = d0
            d0 += year_len(y)
        for y in range(start, end + 1):
            n = year_len(y)
            for w in range((n + 6) // 7):
                first, last = 7 * w, min(7 * w + 6, n - 1)
                self.ctx = {"year": y, "week": w, "first": first, "last": last,
                            "month": month_of(y, first), "abs_first": self.base_day[y] + first,
                            "abs_last": self.base_day[y] + last,
                            "month_ends": any(month_of(y, d) != month_of(y, d + 1) for d in range(first, last + 1)
                                              if d + 1 < n) or last == n - 1}
                for ph in PHASES:
                    self._phase(ph)
        self.seconds = round(time.time() - self.t0, 2)
        return self

    def _phase(self, ph: str):
        reg = self.region
        reg.clock.update(year=self.ctx["year"], week=self.ctx["week"], day=self.ctx["first"], phase=ph)
        before = reg.totals()
        getattr(self, f"p_{ph}")()
        for fn in self.hooks[ph]:
            fn(self, self.ctx)
        after = reg.totals()
        if ph not in MAY_CHANGE_STORES and after != before:
            self.violations.append({"invariant": "conservation", "phase": ph, "year": self.ctx["year"],
                                    "week": self.ctx["week"], "before": before, "after": after})

    # -- phase 1: world and political events ------------------------------------------
    def p_world(self):
        c = self.ctx
        for e in self.chronicle:
            if e["year"] != c["year"] or e.get("status") not in self.statuses:
                continue
            day = month_start(c["year"], self._month(e))
            if c["first"] <= day <= c["last"]:
                rid = self.region.record("event_released", [f"event:{e['id']}"], event=e["id"], event_kind=e.get("kind"),
                                         text=e.get("text"), status=e.get("status"),
                                         date_basis="month given" if self._month(e) != 1 or e.get("month") else
                                                    "year only: placed in January (inferred)")
                abs_day = self.base_day[c["year"]] + day
                self.released.append((rid, e, abs_day))
                self._send_news(rid, e, abs_day)

    # -- phase 2: news ---------------------------------------------------------------
    def _send_news(self, rid, e, abs_day):
        if self.world is None or self.travel is None:
            return
        from ..news import origin
        pid, at = origin(e, self.world)
        if not at:
            return
        for sid, m in self.region.meta.items():
            to = m.get("node") or ((m["lon"], m["lat"]) if m.get("lon") is not None else None)
            if to is None:
                continue
            j = self.travel.journey(pid, to, "messenger", self.ctx["month"], year=e["year"])
            if not j or j.get("days") is None:
                continue
            self.pending.append({"settlement": sid, "event": e["id"], "record": rid, "arrive": abs_day + j["days"],
                                 "km": j["km"], "basis": j["basis"], "from": pid})

    def p_news(self):
        c, reg = self.ctx, self.region
        keep = []
        for n in self.pending:
            if n["arrive"] <= c["abs_last"]:
                got = reg.knowledge.setdefault(n["settlement"], {})
                if n["event"] not in got:
                    got[n["event"]] = {"arrived_day": n["arrive"], "km": n["km"], "basis": n["basis"], "from": n["from"]}
                    reg.record("news_arrived", [n["record"]], settlement=n["settlement"], event=n["event"],
                               days=n["arrive"] - next(d for r, _, d in self.released if r == n["record"]))
            else:
                keep.append(n)
        self.pending = keep

    # -- phase 3: activity -------------------------------------------------------------
    def p_activity(self):
        pass                                     # R2 urban activities and R3 people plug in here

    # -- phase 4: economic and military resources --------------------------------------
    def p_resources(self):
        c = self.ctx
        day = month_start(c["year"], MICHAELMAS) + MICHAELMAS_DAY - 1
        if not (c["first"] <= day <= c["last"]):
            return
        sigs = self.region.economy.step_harvest(c["year"])
        by = Counter(s["kind"] for s in sigs)
        for s in sigs:
            self.signals_by[(s.get("settlement"), c["year"])][s["kind"]] += 1
        self.signals.update(by)
        regions = sorted({s.region for s in self.region.economy.settlements.values()})
        self.region.record("harvest", [f"fact:harvest:{r}:{c['year']}" for r in regions],
                           signals=dict(sorted(by.items())))

    # -- phase 5: decisions ---------------------------------------------------------------
    def p_decisions(self):
        pass                                     # R3 people and R4 institutions plug in here

    # -- phase 6: records and the audit ---------------------------------------------------
    def p_records(self):
        if not self.ctx["month_ends"]:
            return
        bad = self.region.check()
        self.audits += 1
        self.violations += [dict(v, year=self.ctx["year"], month=self.ctx["month"]) for v in bad]

    # -- report ------------------------------------------------------------------------
    def report(self) -> dict:
        reg = self.region
        counts = reg.counts()
        rows = []
        for sid, m in reg.meta.items():
            k = counts[sid]
            first = {}
            for ev, info in reg.knowledge.get(sid, {}).items():
                first[ev] = info["arrived_day"]
            rows.append({"id": sid, "name": m["name"], "anchor": m["anchor"], "reason": m["reason"],
                         "resolution": m["resolution"], "status": m["status"], "households": k["households"],
                         "full_households": k["full_households"], "people": k["people"],
                         "simulated_people": k["simulated_people"], "news_items": len(first),
                         "basis": m["basis"], "signals": {f"{y}": dict(sorted(v.items()))
                                                          for (s, y), v in sorted(self.signals_by.items()) if s == sid}})
        kinds = Counter(r["kind"] for r in reg.ledger)
        return {"region": reg.config["region"]["id"], "seed": reg.seed, "pick": reg.economy.pick,
                "years": [reg.config["region"]["start"], reg.config["region"]["end"]],
                "settlements": rows,
                "totals": {"settlements": len(rows), "households": sum(r["households"] for r in rows),
                           "people": sum(r["people"] for r in rows),
                           "simulated_people": sum(r["simulated_people"] for r in rows)},
                "events_released": len(self.released), "ledger": dict(sorted(kinds.items())),
                "signals": dict(sorted(self.signals.items())), "audits": self.audits,
                "violations": len(self.violations), "violation_examples": self.violations[:5],
                "digest": reg.digest(), "seconds": getattr(self, "seconds", None)}


def run_region(region, chronicle=None, world=None, travel=None, hooks=None, start=None, end=None) -> Run:
    return Run(region, chronicle, world, travel, hooks).run(start, end)
