"""Critical causal links: one intervention per link, on paired runs (user review 2026-12-21).

    python -m history_engine.people.linkcheck [--seeds 1,2,3,4] [--scenario record] [--households 30]
                                              [--end 1096-12] [--per 4] [--only id,id] [--out DIR]

capcheck asks whether removing a capability changes the lives it touched. This asks something narrower, link by
link: does removing (or adding) the cause remove (or change) the expected downstream effect, among the people it
should reach, while records before the change stay identical and random others move less? The links and the
scenarios they are critical to are in data/checks/links.toml. Results carry the fingerprints of the build they ran
on; featurecheck counts them towards a scenario's integrated tier only when they match the build it checks.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import statistics
import time
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import abroad, mind, resolver
from . import village as V
from .capcheck import _div, _psig, patched
from .featurecheck import _involves, _matches, _mutate, _redecide, versions
from .personality import stable_rng

LINKS = os.path.join(os.path.dirname(__file__), "data", "checks", "links.toml")
MIN_INSTANCES = 5          # instances that carry the effect in the factual (or changed) run
MIN_DECISIONS = 20         # paired decisions for a decision link
AGREE = 0.7                # share of instances that move the expected way
SIZE = 0.5                 # the effect moves by half or more over all instances
TOUCHED_MORE = 0.1         # after_term: the man's life diverges this much more than random others'


def load_links(path=LINKS):
    return tomllib.load(open(path, "rb")).get("link", [])


def _pack(households):
    pack = V.load_pack("england_1066")
    if households:
        pack["population"]["households"] = households
    return pack


@contextlib.contextmanager
def intervene(spec=None, log=None, decisions=None):
    """capcheck's block/injure/forget, plus: unflag (take a flag off the target of the record whose text matches,
    at that unit), a memory log (person, kind, unit, about) for picking forget instances, and paired decisions."""
    spec = dict(spec or {})
    unflag = spec.pop("unflag", None)
    forget_about = spec.pop("forget_about", None)
    block_for = spec.pop("block_for", None)
    saved = (mind.remember, abroad.recognise, resolver.resolve, mind.decide)
    rem, rec_, res, dec_ = saved
    st = {"unflagged": 0, "forgot": 0, "blocked_for": 0}

    def decide(v, actor, options, ctx, key, *a, **k):
        # block_for: (sid_rx, actor, from unit, to unit, action_rx): the cause is kept away for a stated period,
        # so a choice blocked once is not simply made again the next month
        if block_for and key[1] == block_for[1] and block_for[2] <= key[2] <= block_for[3] and re.search(block_for[0], key[0]):
            keep = [o for o in options if not re.search(block_for[4], o["id"])]
            if keep and len(keep) < len(options):
                options = keep
                st["blocked_for"] += 1
        return dec_(v, actor, options, ctx, key, *a, **k)

    def remember(p, kind, about, record, unit, *a, **k):
        if forget_about and p.id == forget_about[0] and about == forget_about[2] and unit >= forget_about[3] \
                and re.search(forget_about[1], kind):
            st["forgot"] += 1                      # the hearer never learns this of that person, from then on
            return None
        if log is not None and log.get("mem_rx") and re.search(log["mem_rx"], kind):
            log.setdefault("mem", []).append((p.id, kind, unit, about))
        return rem(p, kind, about, record, unit, *a, **k)

    def recognise(v, knower, known, u, cause, text):
        out = rec_(v, knower, known, u, cause, text)
        if unflag and known.id == unflag[0] and u == unflag[1]:
            for f in (unflag[2], unflag[2] + "#rec"):
                known.flags.pop(f, None)
            st["unflagged"] += 1
        return out

    def resolve(v, sit, u):
        if decisions is not None and sit.actor.flags.get(decisions["flag"]) is not None and re.search(decisions["sid"], sit.sid):
            s_def = next(s for s in v.pack["situation"] if s["id"] == sit.sid)
            key = (sit.sid, sit.actor.id, u)
            base = _redecide(v, s_def, sit.actor, sit.other, u, key)
            alt = _redecide(v, s_def, _mutate(sit.actor, "flag:" + decisions["flag"]), sit.other, u, key)
            if base is not None:
                decisions["pairs"].append((sit.sid, base, alt))
        return res(v, sit, u)

    mind.remember, abroad.recognise, resolver.resolve, mind.decide = remember, recognise, resolve, decide
    try:
        with patched(**{k: tuple(x) for k, x in spec.items()}, log=(log or {}).setdefault("cap", {}) if log is not None else None) as cst:
            st["cap"] = cst
            yield st
    finally:
        mind.remember, abroad.recognise, resolver.resolve, mind.decide = saved


def _run(feed, seed, households, end, spec=None, log=None, decisions=None):
    with intervene(spec, log, decisions) as st:
        v = V.Village(_pack(households), seed, 1066, [dict(x) for x in feed], end=end).run()
    st = {"unflagged": st["unflagged"], "forgot_about": st["forgot"], "blocked_for": st["blocked_for"]} | dict(st["cap"])
    return v, st


def _end(u):
    y, m = V.ym(u)
    return f"{y:04d}-{m:02d}"


def _feed(scenario, seed, offline, households):
    if offline:
        return []
    from .society import world_run
    return world_run(_pack(households), scenario, seed)[1]


def _effect(v, link, who, lo, hi, pair_about=None):
    """Effect records in (lo, hi] among `who` (a set of ids), as signatures so two runs can be compared."""
    out = []
    for r in v.records:
        if not lo < r.unit <= hi:
            continue
        inv = _involves(r)
        if link["who"] == "pair":
            if not (who & inv and pair_about in inv):
                continue
        elif link["who"] == "actor_with_other":
            if not (who & inv and inv - who):
                continue
        elif not (who & inv):
            continue
        if link.get("effect") and not any(_matches(r, alt) for alt in link["effect"]):
            continue
        if link.get("not_as_actor") and r.actor in who and re.search(link["not_as_actor"], r.action or ""):
            continue                                  # e.g. the man asking the reeve himself is not his duty
        out.append((r.unit, r.situation or r.category, r.action or r.kind))
    return out


def factual(args):
    """The run as it happened, and the instances of each link's cause."""
    feed, seed, households, end, links, per = args
    rx = "|".join(f"(?:{l['memory']})" for l in links if l["how"] == "forget") or None
    log = {"mem_rx": rx}
    v, _ = _run(feed, seed, households, end, log=log)
    rng = stable_rng(seed, "linkcheck")

    hh = log.get("cap", {}).get("hh", {})

    def members(pid, u):                          # the household as it stood in the January before
        year = hh.get(V.ym(u)[0], {})
        h = year.get(pid)
        return {x for x, y in year.items() if y == h} if h else {pid}

    def controls(s, u, n):
        pool = sorted(p.id for p in v.people.values() if p.born <= u and (p.died is None or p.died > u)
                      and p.age(u) >= 12 and p.id not in s)
        return rng.sample(pool, min(n, len(pool)))
    appts = sorted((r for r in v.records if r.action == "accept_reeve" and r.actor), key=lambda r: r.unit)
    insts = {}
    for link in links:
        w = link.get("window", 120)
        late = v.end - w
        cand = []
        if link["how"] == "decision":
            continue
        if link["how"] in ("block", "unflag"):
            c = link["cause"]
            for r in v.records:
                if r.unit <= late and (r.actor or r.target) and _matches(r, c):
                    cand.append(r)
        elif link["how"] == "injure":
            for u in range(v.start + 24, late, 37):
                pool = sorted(p.id for p in v.people.values() if p.born <= u and (p.died is None or p.died > u)
                              and 20 <= p.age(u) <= 50)
                if pool:
                    cand.append((u, rng.choice(pool)))
        elif link["how"] == "forget":
            cand = [x for x in log.get("mem", []) if x[2] <= late and x[3] and re.search(link["memory"], x[1])]
        if len(cand) > per:
            step = len(cand) / per
            cand = [cand[int(i * step)] for i in range(per)]
        out = []
        for c in cand:
            about = None
            if link["how"] == "block":
                u, pid = c.unit, c.actor
                hold = link.get("block_months", 0)
                spec = ({"block_for": (link["cause"].get("situation", "."), c.actor, u, u + hold, link["cause"]["action"])}
                        if hold else {"block": (c.situation or ".", c.actor, u, link["cause"]["action"])})
            elif link["how"] == "unflag":
                u, pid = c.unit, c.target
                spec = {"unflag": (c.target, u, link["flag"])}
                if link.get("also_block"):            # and the choice the flag leads to is kept from them too
                    ab = link["also_block"]
                    spec["block_for"] = (ab.get("situation", "."), c.target, u, u + link.get("window", 120), ab["action"])
            elif link["how"] == "injure":
                u, pid = c
                spec = {"injure": (u, pid)}
            else:
                pid, _, u, about = c
                spec = {"forget_about": (pid, link["memory"], about, u)}
            who = members(pid, u) if link["who"] == "household" else {pid}
            lo, hi = u - 1, u + w                     # from the moment itself: a hearing can follow in the same month
            if link["who"] == "after_term":
                nxt = next((a.unit for a in appts if a.unit > u), v.end)
                p = v.people[pid]
                lo = nxt
                hi = lo + w
                if hi > v.end or (p.died is not None and p.died < lo + 12):
                    continue                          # no life after the term to compare
            eff = _effect(v, link, who, lo, hi, about) if link["who"] != "after_term" else []
            sig = [_psig(r, pid) for r in v.records if lo < r.unit <= hi and pid in _involves(r)] if link["who"] == "after_term" else []
            ctrl = controls(who, u, 3)
            csig = {x: [_psig(r, x) for r in v.records if lo < r.unit <= hi and x in _involves(r)] for x in ctrl}
            ceff = {x: len(_effect(v, link, {x}, lo, hi, about)) for x in ctrl} if link.get("effect") else {}
            before = sum(1 for r in v.records if r.unit < u)
            out.append({"run_end": v.end, "u": u, "pid": pid, "who": sorted(who), "about": about, "lo": lo, "hi": hi, "spec": spec,
                        "effect": eff, "sig": sig, "ctrl": ctrl, "csig": csig, "ceff": ceff, "before": before})
        insts[link["id"]] = out
    return {"seed": seed, "insts": insts, "end": v.end}


def decision_link(args):
    """A decision link in one run: every time someone holding the flag meets the situation, re-take the decision
    without the flag (nothing in the world changes)."""
    feed, seed, households, end, link = args
    dec = {"flag": link["flag"], "sid": link["situation"], "pairs": []}
    _run(feed, seed, households, end, decisions=dec)
    return link["id"], seed, dec["pairs"]


def counterfactual(args):
    feed, seed, households, end, link, inst = args
    v, st = _run(feed, seed, households, _end(min(inst["hi"], inst["run_end"])), spec=inst["spec"])
    applied = bool(st.get("blocked") or st.get("injured") or st.get("forgot") or st.get("unflagged") or st.get("forgot_about")
                   or st.get("blocked_for"))
    who = set(inst["who"])
    out = {"applied": applied, "before": sum(1 for r in v.records if r.unit < inst["u"])}
    if link["who"] == "after_term":
        pid = inst["pid"]
        out["sig"] = [_psig(r, pid) for r in v.records if inst["lo"] < r.unit <= inst["hi"] and pid in _involves(r)]
    else:
        out["effect"] = _effect(v, link, who, inst["lo"], inst["hi"], inst["about"])
    out["csig"] = {x: [_psig(r, x) for r in v.records if inst["lo"] < r.unit <= inst["hi"] and x in _involves(r)]
                   for x in inst["ctrl"]}
    if link.get("effect"):
        out["ceff"] = {x: len(_effect(v, link, {x}, inst["lo"], inst["hi"], inst["about"])) for x in inst["ctrl"]}
    return out


def judge_link(link, rows=None, pairs=None):
    """Verdict for one link from its instances (run links) or its paired decisions (decision links)."""
    if link["how"] == "decision":
        n = len(pairs)
        rx = re.compile(link["action"])
        with_, without = sum(1 for _, b, _ in pairs if rx.search(b)), sum(1 for _, _, a in pairs if a and rx.search(a))
        changed = sum(1 for _, b, a in pairs if a != b)
        toward = sum(1 for _, b, a in pairs if a != b and a and rx.search(a) and not rx.search(b))
        away = sum(1 for _, b, a in pairs if a != b and rx.search(b) and not (a and rx.search(a)))
        moved = toward + away
        right = (toward if link["expect"] == "less" else away) / moved if moved else 0
        verdict = ("not testable" if n < MIN_DECISIONS else
                   "shown" if moved >= 3 and right >= AGREE else "weak" if moved and right > 0.5 else "not shown")
        return {"verdict": verdict, "n": n, "changed": changed, "with_flag": with_, "without_flag": without,
                "toward": toward, "away": away,
                "measure": f"{n} decisions by flag holders; without the flag {link['action']} is chosen {without} times "
                           f"against {with_} with it; {changed} choices change, {moved} of them on {link['action']} "
                           f"({toward} toward it when the flag is gone, {away} away)"}
    ok = [r for r in rows if r["applied"]]
    intact = all(r["before_same"] for r in ok)
    if link["who"] == "after_term":
        more = sum(1 for r in ok if r["s_div"] - r["c_div"] >= TOUCHED_MORE)
        ms = statistics.median(r["s_div"] for r in ok) if ok else 0
        mc = statistics.median(r["c_div"] for r in ok) if ok else 0
        verdict = ("not testable" if len(ok) < MIN_INSTANCES else
                   "shown" if intact and more / len(ok) >= AGREE else "weak" if ms > mc else "not shown")
        return {"verdict": verdict, "n": len(ok), "intact": intact, "s_div": round(ms, 3), "c_div": round(mc, 3),
                "measure": f"{len(ok)} appointments blocked; his life after the term diverges {ms:.2f} (median) against "
                           f"{mc:.2f} for random others; {more} of {len(ok)} by {TOUCHED_MORE}+ more"
                           + ("" if intact else "; RECORDS BEFORE THE CHANGE DIFFER")}
    carry = [r for r in ok if (r["f"] if link["expect"] != "more" else r["c"]) or (link["expect"] == "change" and (r["f"] or r["c"]))]
    F, C = sum(r["f"] for r in ok), sum(r["c"] for r in ok)
    if link["expect"] == "less":
        right = sum(1 for r in carry if r["c"] < r["f"])
        size = (F - C) / F if F else 0
    elif link["expect"] == "more":
        right = sum(1 for r in carry if r["c"] > r["f"])
        size = (C - F) / C if C else 0
    else:
        right = sum(1 for r in carry if r["c"] != r["f"])
        size = abs(F - C) / max(F, C) if max(F, C) else 0
    cF = sum(r["cf"] for r in ok)
    cC = sum(r["cc"] for r in ok)
    others = abs(cF - cC) / max(cF, cC) if max(cF, cC) else 0
    agree = right / len(carry) if carry else 0
    verdict = ("not testable" if len(carry) < MIN_INSTANCES else
               "shown" if intact and agree >= AGREE and size >= SIZE and others < size else
               "weak" if agree > 0.5 and size > 0.2 else "not shown")
    return {"verdict": verdict, "n": len(ok), "carry": len(carry), "intact": intact, "factual": F, "changed": C,
            "agree": round(agree, 2), "size": round(size, 3), "others_size": round(others, 3),
            "measure": f"{len(ok)} interventions, {len(carry)} with the effect; effect records {F} as it happened, {C} "
                       f"with the change ({'-' if C < F else '+'}{100 * abs(F - C) / max(F, C, 1):.0f}%); moved the "
                       f"expected way ({link['expect']}) in {right} of {len(carry)}; random others' same records moved "
                       f"{100 * others:.0f}%" + ("" if intact else "; RECORDS BEFORE THE CHANGE DIFFER")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m history_engine.people.linkcheck", description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--scenario", default="record")
    ap.add_argument("--households", type=int, default=30)
    ap.add_argument("--end", default="1096-12")
    ap.add_argument("--per", type=int, default=4, help="instances per link per seed")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default="build/linkcheck")
    a = ap.parse_args(argv)
    t0 = time.time()
    seeds = [int(x) for x in a.seeds.split(",")]
    links = load_links()
    if a.only:
        links = [l for l in links if l["id"] in a.only.split(",")]
    feeds = {s: _feed(a.scenario, s, a.offline, a.households) for s in seeds}
    runl = [l for l in links if l["how"] != "decision"]
    with ProcessPoolExecutor(a.jobs) as ex:
        dfut = [ex.submit(decision_link, (feeds[s], s, a.households, a.end, l)) for l in links if l["how"] == "decision" for s in seeds]
        facts = list(ex.map(factual, [(feeds[s], s, a.households, a.end, runl, a.per) for s in seeds]))
        jobs = [(l, f["seed"], inst) for f in facts for l in runl for inst in f["insts"][l["id"]]]
        cfs = list(ex.map(counterfactual, [(feeds[s], s, a.households, a.end, l, inst) for l, s, inst in jobs]))
        dres = [d.result() for d in dfut]
    out = {"links": {}, "config": {"seeds": seeds, "scenario": a.scenario, "households": a.households, "end": a.end,
                                   "per": a.per, "offline": a.offline},
           "versions": versions(), "secs": round(time.time() - t0)}
    for l in links:
        if l["how"] == "decision":
            pairs = [p for lid, _, ps in dres if lid == l["id"] for p in ps]
            res = judge_link(l, pairs=pairs)
        else:
            rows = []
            for (lk, seed, inst), cf in zip(jobs, cfs):
                if lk["id"] != l["id"]:
                    continue
                r = {"seed": seed, "u": inst["u"], "pid": inst["pid"], "applied": cf["applied"],
                     "before_same": cf["before"] == inst["before"]}
                if l["who"] == "after_term":
                    r["s_div"] = _div(inst["sig"], cf["sig"])
                    r["c_div"] = statistics.mean(_div(inst["csig"][x], cf["csig"][x]) for x in inst["ctrl"]) if inst["ctrl"] else 0
                else:
                    r["f"], r["c"] = len(inst["effect"]), len(cf["effect"])
                    r["cf"], r["cc"] = sum(inst["ceff"].values()), sum(cf.get("ceff", {}).values())
                rows.append(r)
            res = judge_link(l, rows=rows) | {"rows": rows}
        res |= {"name": l["name"], "scenarios": l.get("scenarios", []), "how": l["how"]}
        out["links"][l["id"]] = res
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "linkcheck.json"), "w"), indent=1)
    md = markdown(out)
    open(os.path.join(a.out, "linkcheck.md"), "w").write(md)
    print(md)


def markdown(out):
    c = out["config"]
    L = ["# Critical causal links\n",
         f"Scenario {c['scenario']}, seeds {c['seeds']}, {c['households']} founding households, to {c['end']}; up to "
         f"{c['per']} instances per link per seed; {out['secs']} s. Build: "
         + ", ".join(f"{k} {x}" for k, x in out["versions"].items()) + ".\n",
         "Each link is tested by its own intervention on a paired run (same seed and configuration, one change at one "
         "moment). Shown = enough instances, the effect moves the expected way in 70%+ of them and by half or more "
         "overall, more than random others' same records, with every record before the change identical.\n",
         "| Link | How | Verdict | Measure | Critical to |", "| --- | --- | --- | --- | --- |"]
    for k, r in out["links"].items():
        L.append(f"| {r['name']} | {r['how']} | {r['verdict']} | {r['measure']} | {', '.join(r['scenarios'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
