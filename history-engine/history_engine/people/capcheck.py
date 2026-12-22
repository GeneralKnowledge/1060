"""Targeted capability tests: forced opportunities and paired counterfactuals (docs/people_capabilities.md).

    python -m history_engine.people.capcheck [--seeds 1,2,3] [--scenario record] [--per 4] [--offline] [--out DIR]

A naturalistic run can miss a rare capability because nobody had the reason or the chance. Two targeted tests:

forced opportunity   whenever a capability's action is among a person's options, it is chosen (the first few
                     times in a run). Does the simulation resolve it, and does anything follow?
paired counterfactual the same seed twice, once as it happened and once with one instance changed (a marriage
                     blocked, a farmer hurt, a theft not done, a suspicion kept quiet, a grievance never formed).
                     The people it touched should diverge more than random others, and the consequences linked
                     to it by cause should vanish when it does not happen.

The results feed the feature check: `featurecheck --capcheck DIR/capcheck.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import generator, mind
from . import village as V
from .featurecheck import _involves, _kids_index, _reach, load_capabilities, _offered
from .personality import stable_rng

WINDOW = 120          # months compared after the change
HOPS = 6


def _feed(scenario, seed, offline):
    if offline:
        return []
    from .society import world_run
    return world_run(V.load_pack("england_1066"), scenario, seed)[1]


def _sig(r):
    return (r.unit, r.situation or r.category, r.action or r.kind)


def _psig(r, x):
    """What a record is for person x: when, what, and with whom (the other people in it). Who someone meets or
    accuses matters as much as whether they do."""
    return _sig(r) + (tuple(sorted(_involves(r) - {x})),)


@contextlib.contextmanager
def patched(block=None, force=None, forget=None, injure=None, log=None):
    """block: (sid_rx, actor, unit, action_rx); force: (action_rx, sid_rx, limit); forget: (person, kind_rx, unit);
    injure: (unit, person); log: dict collecting households (January), memories and forced choices."""
    saved = (mind.decide, mind.remember, generator.detect, V.Village.fever)
    dec, rem, det, fev = saved
    state = {"forced": 0, "blocked": 0, "forgot": 0, "injured": None}

    def decide(v, actor, options, ctx, key, *a, **k):
        if block and key[1] == block[1] and key[2] == block[2] and re.search(block[0], key[0]):
            keep = [o for o in options if not re.search(block[3], o["id"])]
            if keep and len(keep) < len(options):
                options = keep
                state["blocked"] += 1
        if force and state["forced"] < force[2] and re.search(force[1], key[0]):
            hit = [o for o in options if re.search(force[0], o["id"])]
            if hit:
                options = hit[:1]
                state["forced"] += 1
        return dec(v, actor, options, ctx, key, *a, **k)

    def remember(p, kind, *a, **k):
        unit = a[2] if len(a) > 2 else k.get("unit")
        if forget and p.id == forget[0] and unit == forget[2] and re.search(forget[1], kind):
            state["forgot"] += 1
            return None
        if log is not None and kind == "grievance" and (a[3] if len(a) > 3 else k.get("weight", 0)) >= 0.3:
            log.setdefault("mem", []).append((p.id, kind, unit))
        return rem(p, kind, *a, **k)

    def detect(v, u):
        if log is not None and V.ym(u)[1] == 1:
            log.setdefault("hh", {})[V.ym(u)[0]] = {p.id: p.household for p in v.living(u)}
        return det(v, u)

    def fever(self, u):
        if injure and u == injure[0] and injure[1] in self.people:
            p = self.people[injure[1]]
            if p.alive(u):
                p.health = min(p.health, 0.25)
                rec = self.add_record(V.Record("", u, "life", "health", f"{p.name} is badly hurt in a fall and cannot work.",
                                               p.id, None, []))
                state["injured"] = rec.id
                if getattr(self, "cons", None) is not None:
                    with contextlib.suppress(Exception):
                        self.cons.open("wounded", p.id, rec.id, "hurt in a fall")
        return fev(self, u)

    mind.decide, mind.remember, generator.detect, V.Village.fever = decide, remember, detect, fever
    try:
        yield state
    finally:
        mind.decide, mind.remember, generator.detect, V.Village.fever = saved


def _run(feed, seed, end=None, **kw):
    pack = V.load_pack("england_1066")
    with patched(**kw) as st:
        v = V.Village(pack, seed, 1066, [dict(x) for x in feed], end=end).run()
    return v, st


def _end(u):
    y, m = V.ym(u)
    return f"{y:04d}-{m:02d}"


def factual(args):
    """The run as it happened, and the instances each counterfactual will change."""
    feed, seed, defs, per = args
    log = {}
    v, _ = _run(feed, seed, log=log)
    by = {r.id: r for r in v.records}
    kids = _kids_index(v)
    rng = stable_rng(seed, "capcheck")
    hh = log.get("hh", {})
    def members(pid, u):
        year = hh.get(V.ym(u)[0], {})
        h = year.get(pid)
        return {x for x, y in year.items() if y == h} if h else {pid}
    def alive(p, u):
        return p.born <= u and (p.died is None or p.died > u)
    def controls(s, u, n):
        pool = sorted(p.id for p in v.people.values() if alive(p, u) and p.age(u) >= 12 and p.id not in s)
        return rng.sample(pool, min(n, len(pool)))
    late = v.end - WINDOW
    insts = {}
    for d in defs:
        cand = []
        if d["how"] == "block":
            for r in v.records:
                if r.actor and r.unit <= late and re.search(d["action"], r.action or "") and re.search(d["situation"], r.situation or ""):
                    cand.append(r)
        elif d["how"] == "forget":
            cand = [x for x in log.get("mem", []) if x[2] is not None and x[2] <= late and re.search(d["memory"], x[1])]
        elif d["how"] == "injure":
            us = list(range(v.start + 24, late, 37))
            for u in us:
                pool = sorted(p.id for p in v.people.values() if alive(p, u) and 20 <= p.age(u) <= 50)
                if pool:
                    cand.append((u, rng.choice(pool)))
        if len(cand) > per:
            step = len(cand) / per
            cand = [cand[int(i * step)] for i in range(per)]
        out = []
        for c in cand:
            if d["how"] == "block":
                u, s = c.unit, set()
                for x in _involves(c):
                    s |= members(x, u)
                desc = _reach(c.id, lambda x: kids.get(x, ()), HOPS)
                linked = sorted({_sig(by[k]) + (tuple(sorted(x for x in _involves(by[k]) if v.people[x].born <= u)),)
                                 for k in desc if by[k].unit <= u + WINDOW and k in by},
                                key=str)
                spec = {"block": (c.situation or ".", c.actor, u, d["action"])}
            elif d["how"] == "forget":
                pid, kind, u = c
                s, linked = members(pid, u), []
                spec = {"forget": (pid, d["memory"], u)}
            else:
                u, pid = c
                s, linked = members(pid, u), []
                spec = {"injure": (u, pid)}
            ctrl = controls(s, u, 3 * len(s))
            out.append({"u": u, "s": sorted(s), "c": ctrl, "linked": linked, "spec": spec})
        insts[d["id"]] = out
    sigs = defaultdict(list)
    for r in v.records:
        for x in _involves(r):
            sigs[x].append(_psig(r, x))
    for d in insts.values():                     # people who exist in both runs at the change (ids are shared)
        for inst in d:
            inst["known"] = sorted(p.id for p in v.people.values() if p.born <= inst["u"])
    return {"seed": seed, "insts": insts, "sigs": dict(sigs), "end": v.end}


def counterfactual(args):
    feed, seed, inst = args
    spec = {k: tuple(x) for k, x in inst["spec"].items()}
    v, st = _run(feed, seed, end=_end(inst["u"] + WINDOW), **spec)
    keep = set(inst["s"]) | set(inst["c"])
    sigs = defaultdict(list)
    for r in v.records:
        for x in _involves(r) & keep:
            sigs[x].append(_psig(r, x))
    linked = []
    if st["injured"]:
        by = {r.id: r for r in v.records}
        kids = _kids_index(v)
        u = inst["u"]
        desc = _reach(st["injured"], lambda x: kids.get(x, ()), HOPS)
        linked = sorted({_sig(by[k]) + (tuple(sorted(x for x in _involves(by[k]) if v.people[x].born <= u)),)
                         for k in desc if by[k].unit <= u + WINDOW}, key=str)
    allsig = {_sig(r) + (tuple(sorted(x for x in _involves(r) if x in v.people and v.people[x].born <= inst["u"])),)
              for r in v.records if r.unit <= inst["u"] + WINDOW}
    return {"sigs": dict(sigs), "state": {k: x for k, x in st.items()}, "linked": linked, "allsig": [list(x) for x in allsig]}


def _div(a, b):
    A, B = Counter(a), Counter(b)
    u = sum((A | B).values())
    return 1 - sum((A & B).values()) / u if u else 0.0


def forced(args):
    feed, seed, cid, rx, srx, end = args
    v, st = _run(feed, seed, end=end, force=(rx, srx, 3))
    kids = _kids_index(v)
    by = {r.id: r for r in v.records}
    hits = [r for r in v.records if re.search(rx, r.action or "") and re.search(srx, r.situation or "")]
    caused = others = 0
    for r in hits:
        desc = _reach(r.id, lambda x: kids.get(x, ()), HOPS)
        caused += bool(desc)
        others += any(_involves(by[k]) - _involves(r) for k in desc)
    return cid, {"forced": st["forced"], "resolved": bool(hits), "records": len(hits), "caused": caused, "others": others,
                 "example": hits[0].text if hits else ""}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m history_engine.people.capcheck", description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--scenario", default="record")
    ap.add_argument("--per", type=int, default=4, help="instances per counterfactual per seed")
    ap.add_argument("--forced-end", default="1080-12")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of counterfactual ids to run (default all)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default="build/capcheck")
    a = ap.parse_args(argv)
    t0 = time.time()
    seeds = [int(x) for x in a.seeds.split(",")]
    defs = load_capabilities(part="counterfactual")
    if a.only:
        defs = [d for d in defs if d["id"] in a.only.split(",")]
    feeds = {s: _feed(a.scenario, s, a.offline) for s in seeds}
    pack = V.load_pack("england_1066")
    with ProcessPoolExecutor(a.jobs) as ex:
        facts = list(ex.map(factual, [(feeds[s], s, defs, a.per) for s in seeds]))
        jobs = [(d["id"], f["seed"], i, inst) for f in facts for d in defs for i, inst in enumerate(f["insts"][d["id"]])]
        cfs = list(ex.map(counterfactual, [(feeds[s], s, inst) for _, s, _, inst in jobs]))
        # forced opportunity: capabilities offered by the pack that the factual runs never show
        seen = Counter()
        caps = load_capabilities()
        for f in facts:
            for xs in f["sigs"].values():
                for x in xs:
                    act = x[2]
                    seen[act] += 1
        ftasks = []
        for c in caps:
            if c.get("via") == "process" or not _offered(c, pack):
                continue
            for alt in c["any"]:
                if "action" in alt and not any(re.search(alt["action"], k or "") for k in seen):
                    ftasks.append((feeds[seeds[0]], seeds[0], c["id"], alt["action"], alt.get("situation", "."), a.forced_end))
                    break
        forced_res = dict(ex.map(forced, ftasks))
    out = {"counterfactual": {}, "forced": forced_res, "config": {"seeds": seeds, "scenario": a.scenario, "per": a.per,
           "window_months": WINDOW, "offline": a.offline}, "secs": round(time.time() - t0)}
    fsig = {f["seed"]: f["sigs"] for f in facts}
    for d in defs:
        rows = []
        for (cid, seed, i, inst), cf in zip(jobs, cfs):
            if cid != d["id"]:
                continue
            u = inst["u"]
            known = set(inst.get("known", ()))
            win = lambda xs: [tuple(x[:3]) + (tuple(o for o in x[3] if o in known),) if len(x) > 3 else tuple(x)
                              for x in xs if u < x[0] <= u + WINDOW]
            sd = statistics.mean(_div(win(fsig[seed].get(x, [])), win(cf["sigs"].get(x, []))) for x in inst["s"]) if inst["s"] else 0
            cd = statistics.mean(_div(win(fsig[seed].get(x, [])), win(cf["sigs"].get(x, []))) for x in inst["c"]) if inst["c"] else 0
            changed = any(cf["state"].get(k) for k in ("blocked", "forgot", "injured"))
            if d["how"] == "injure":         # the event is in the changed run; does it vanish from the factual?
                fall = {tuple(x[:3]) for xs in fsig[seed].values() for x in xs}
                linked = [tuple(x) for x in cf["linked"]]
                gone = sum(1 for x in linked if tuple(x[:3]) not in fall)
            else:
                cfall = {tuple(x) for x in map(tuple, cf["allsig"])}
                linked = [tuple(x) for x in inst["linked"]]
                gone = sum(1 for x in linked if x not in cfall)
            rows.append({"seed": seed, "u": u, "changed": changed, "state": cf["state"], "person": inst["spec"], "s_div": round(sd, 3), "c_div": round(cd, 3),
                         "linked": len(linked), "vanished": gone})
        ok = [r for r in rows if r["changed"]]
        if d["how"] == "spec":
            res = {"verdict": "not testable", "n": 0, "rows": [], "needs": d.get("needs", "")}
        elif not ok:
            res = {"verdict": "not testable", "n": 0, "rows": rows}
        else:
            ms, mc = statistics.median(r["s_div"] for r in ok), statistics.median(r["c_div"] for r in ok)
            more = sum(r["s_div"] > r["c_div"] for r in ok) / len(ok)
            lk = sum(r["linked"] for r in ok)
            van = sum(r["vanished"] for r in ok) / lk if lk else None
            verdict = ("shown" if ms - mc >= 0.1 and more >= 0.7 else "weak" if ms > mc else "not shown")
            # acceptance (user, 2026-12-20): a causal link is present, and removing the event removes it
            accept = verdict == "shown" and bool(lk) and van is not None and van >= 0.5
            res = {"verdict": verdict, "n": len(ok), "s_div": round(ms, 3), "c_div": round(mc, 3), "more": round(more, 2),
                   "linked": lk, "vanished": None if van is None else round(van, 3), "accepted": accept, "rows": rows}
        res["capability"], res["name"] = d.get("capability"), d["name"]
        out["counterfactual"][d["id"]] = res
    os.makedirs(a.out, exist_ok=True)
    # featurecheck reads counterfactuals keyed by capability
    out["by_capability"] = {r["capability"]: {"verdict": r["verdict"], "test": k} for k, r in out["counterfactual"].items() if r.get("capability")}
    json.dump(out, open(os.path.join(a.out, "capcheck.json"), "w"), indent=1)
    open(os.path.join(a.out, "capcheck.md"), "w").write(markdown(out))
    print(markdown(out))


def markdown(out):
    L = ["# Targeted capability tests\n", f"Seeds {out['config']['seeds']}, scenario {out['config']['scenario']}, "
         f"{out['config']['per']} instances per seed, {out['config']['window_months']} months compared; {out['secs']} s.\n",
         "## Paired counterfactuals\n",
         "Divergence: share of a person's records in the 10 years after that differ between the two runs (0 = identical). "
         "Touched = the people and households the change involved; others = random residents. Linked consequences "
         "vanished = of the records the factual run links to the event by cause, how many are gone when it does not happen.\n",
         "| Test | Verdict | Instances | Touched diverge | Others diverge | Touched more | Linked consequences vanished | Accepted |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for k, r in out["counterfactual"].items():
        if r["n"]:
            van = "n/a" if r["vanished"] is None else f"{100 * r['vanished']:.0f}% of {r['linked']}"
            L.append(f"| {r['name']} | {r['verdict']} | {r['n']} | {r['s_div']:.2f} | {r['c_div']:.2f} | {100 * r['more']:.0f}% | {van} | {'yes' if r.get('accepted') else 'no'} |")
        else:
            L.append(f"| {r['name']} | not testable{' (needs ' + r['needs'] + ')' if r.get('needs') else ''} | 0 | | | | | no |")
    L += ["", "## Forced opportunities\n", "Capabilities the pack offers but the factual runs never showed: whenever the action is "
          "among someone's options, it is chosen (up to 3 times, to " + "the forced end).\n",
          "| Capability | Times forced | Resolves | Records | Led somewhere | Reached others | Example |", "| --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for k, r in sorted(out["forced"].items()):
        L.append(f"| {k} | {r['forced']} | {'yes' if r['resolved'] else 'no'} | {r['records']} | {r['caused']} | {r['others']} | {r['example'][:90]} |")
    if not out["forced"]:
        L.append("| (none: every offered action happened naturally) | | | | | | |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
