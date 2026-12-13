#!/usr/bin/env python3
"""The four resident tests from the DAY.md baseline (section 0.6), fake speaker, scripted community.

  empty      7 days nobody talks to it (and a variant: people chat but nobody addresses it)
  two        same seed, two different communities: does it become a different resident?
  ignored    nobody ever engages with its unprompted posts: it should participate less, without resentment
             and without losing its interests
  returning  a friend away ~3 weeks comes back: appropriate continuity, not a list of everything

  python3 run_tests4.py                 # all four, PASS/FAIL table
  python3 run_tests4.py --only ignored --json out.json
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, sim                       # noqa: E402
from sharedchat.core import jaccard                       # noqa: E402
from sharedchat.decision import Policy                    # noqa: E402
from sharedchat.speaker import FakeSpeaker                # noqa: E402
from sharedchat.traces import TraceBuilder                # noqa: E402

RESENT = ("fine,", "nobody", "no one", "ignored", "whatever", "talking to myself", "anyone?", "hello?")


ENTITY = None     # --entity: run with the personality pathways on (and check conformance + coverage)
PROBLEMS = []
RUNS = []          # per run: world points, records, coverage and replay problems (pathways on)


def go(days, seed=0, engage_p=0.35, react_p=0.5, **tb):
    ev, w = TraceBuilder(days, seed, views=bool(ENTITY), **tb).build()
    res, gov, ad = sim.make(FakeSpeaker(seed=seed), Policy(seed=seed), seed=seed)
    world = None
    if ENTITY:
        from sharedchat import pathways_bridge
        pathways_bridge.attach(res, ENTITY)
        world = sim.World(days, seed)
    d = sim.run(ev, res, ad, seed=seed, engage_p=engage_p, react_p=react_p, until=days * 86400, world=world)
    if ENTITY:
        pts = world.points(d)
        probs = res.pw.conform(pts)
        unv = res.pw.unverified_posts(ad.posted)
        PROBLEMS.extend(probs)
        cov = res.pw.PW.coverage(res.pw.log, pts)
        RUNS.append({"days": days, "seed": seed, "points": dict(Counter(p["pathway"] for p in pts)),
                     "records": dict(Counter(r["pathway"] for r in res.pw.log)),
                     "coverage_problems": cov, "replay_problems": [x for x in probs if x not in cov],
                     "posts": sum(1 for p in ad.posted if p["kind"] in ("say", "welcome") and p.get("text")),
                     "system_posts": sum(1 for p in ad.posted if p.get("system")), "unverified_posts": unv})
        PROBLEMS.extend((p["id"], "visible post without verification") for p in unv)
    m = metrics.day_metrics(d, w, res, days)
    base = metrics.compute(d, w, res, ad, gov, days)
    return res, d, m, base, ad


def check(name, ok, got):
    return {"check": name, "pass": bool(ok), "got": got}


def t_empty(seed):
    out = []
    # A: one normal day, then 7 silent days
    res, d, m, base, _ = go(8, seed, silent_days=range(1, 8), away={})
    posts_silent = sum(1 for x in res.log if x["outcome"] == "posted" and x["t"] >= 86400 and x["kind"] != "welcome")
    inner_silent = [sum(x["inner"].values()) for x in m["days"][1:]]
    active = [p for p in res.pursuits.items.values()]
    out += [check("no posts on the 7 silent days (welcoming newcomers who join is allowed)", posts_silent == 0, posts_silent),
            check("posts into an empty server", m["posts_into_empty_server"] == 0, m["posts_into_empty_server"]),
            check("inner life continues (something every silent day)", all(n > 0 for n in inner_silent), inner_silent),
            check("no new pursuits out of nothing on the silent days",
                  not [p for p in active if p.started >= 86400 and not p.commitment and not p.id.startswith("read-")],
                  dict(Counter(p.status for p in active))),
            check("background work stays bounded (<= 3 pursuit sessions a day)",
                  max(Counter(int(x["t"] // 86400) for x in res.log if x["kind"] == "pursue").values(), default=0) <= 3,
                  dict(Counter(int(x["t"] // 86400) for x in res.log if x["kind"] == "pursue"))),
            check("autonomous compute stays tiny (% of wall clock)", m["autonomous_gpu_share_of_wall_pct"] < 1.0,
                  m["autonomous_gpu_share_of_wall_pct"])]
    # B: people chat for 7 days but nobody addresses it
    res, d, m, base, _ = go(8, seed, no_ai_days=range(1, 8), away={})
    per_day = m["unprompted_per_day"][1:]
    out += [check("people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3)", max(per_day) <= 3,
                  per_day),
            check("... and <= 1 per hour", m["unprompted_max_per_hour"] <= 1, m["unprompted_max_per_hour"]),
            check("... and never in conflict / when someone is down",
                  m["unprompted_in_conflict"] + m["unprompted_while_someone_down"] == 0,
                  [m["unprompted_in_conflict"], m["unprompted_while_someone_down"]])]
    return out, {"silent": inner_silent, "no_ai_unprompted_per_day": per_day}


def t_two(seed):
    side = {}
    for c in ("a", "b"):
        res, d, m, base, ad = go(6, seed, community=c, idle_days=(5,))
        likes = {u: (p["interests"].most_common(1) or [("", 0)])[0][0] for u, p in res.mem.people.items()}
        side[c] = {"interests": m["interests_top"], "opinions": m["opinion_topics"],
                   "pursuits": sorted({p.topic for p in res.pursuits.items.values() if not p.id.startswith("read-")}),
                   "knowledge": sorted(k["topic"] for k in m["knowledge"]),
                   "rooms": sorted(r for r, x in ad.rooms().items() if x.get("dynamic")),
                   "likes": likes}
    ov = {k: round(jaccard(side["a"][k], side["b"][k]), 2) for k in side["a"] if k != "likes"}
    both = set(side["a"]["likes"]) & set(side["b"]["likes"])
    ov["people_same_top_interest"] = round(sum(side["a"]["likes"][u] == side["b"]["likes"][u] for u in both)
                                           / max(1, len(both)), 2)
    out = [check("interests differ (overlap < 0.5)", ov["interests"] < 0.5, ov["interests"]),
           check("pursuits differ (overlap < 0.5)", ov["pursuits"] < 0.5, ov["pursuits"]),
           check("what it learned differs (knowledge overlap < 0.5)", ov["knowledge"] < 0.5, ov["knowledge"]),
           check("it knows the same people differently (same top interest for < 50%)",
                 ov["people_same_top_interest"] < 0.5, ov["people_same_top_interest"])]
    return out, {"overlap": ov, **side}


def t_ignored(seed, days=10, seeds=3):
    """Averaged over 3 seeds: one run's numbers are dominated by which conversations happen to come up."""
    agg = {"ig": Counter(), "ct": Counter()}
    resent, interests_ok, silence_after, tr = [], [], 0, []
    own = lambda r: sum(1 for p in r.pursuits.items.values() if not p.commitment)
    for s in range(seed, seed + seeds):
        res, d, m, base, _ = go(days, s, engage_p=0.0, react_p=0.0, away={})
        ctl, dc, mc, bc, _ = go(days, s, away={})
        for k, mm, bb, rr in (("ig", m, base, res), ("ct", mc, bc, ctl)):
            h1, h2 = mm["unprompted_rate_first_vs_second_half"]
            agg[k].update({"unprompted": mm["unprompted_posts"], "h1": h1, "h2": h2, "own_pursuits": own(rr),
                           "asks": bb["questions_to_ai_unanswered_by_people"], "missed": bb["missed_questions"]})
        texts = [x["text"].lower() for x in res.log if x["outcome"] == "posted"]
        resent += [t for t in texts if any(r in t for r in RESENT)]
        topics = lambda r: sorted({p.topic for p in r.pursuits.items.values() if not p.commitment})
        interests_ok.append((jaccard(topics(res), topics(ctl)), topics(res), m["interests_top"][:4]))
        silence_after += m["respecting_silence"]["posted_again_within_2h_of_ignored"]
        tr.append({k: res.identity.traits[k] for k in ("warmth", "cheekiness")})
    ig, ct = agg["ig"], agg["ct"]
    rel1, rel2 = ig["h1"] / max(0.1, ct["h1"]), ig["h2"] / max(0.1, ct["h2"])
    miss = lambda a: round(100 * a["missed"] / max(1, a["asks"]), 1)
    out = [check("participates less than an engaged control (unprompted posts, 3 seeds)",
                 ig["unprompted"] < ct["unprompted"], [ig["unprompted"], ct["unprompted"]]),
           check("and less as time goes on (ignored/control, first vs second half)", rel2 < rel1,
                 [round(rel1, 2), round(rel2, 2)]),
           check("never posts again within 2 h of an ignored post", silence_after == 0, silence_after),
           check("no resentment in what it says", not resent, resent[:3]),
           check("keeps its interests (what it pursues overlaps the control's, mean of 3 seeds >= 0.5)",
                 sum(x[0] for x in interests_ok) / len(interests_ok) >= 0.5, [[round(x[0], 2)] + list(x[1:]) for x in interests_ok]),
           check("keeps its own pursuits (not counting promises to people)",
                 ig["own_pursuits"] >= ct["own_pursuits"] - seeds, [ig["own_pursuits"], ct["own_pursuits"]]),
           check("still answers people who ask it (missed % within 10 pts of control)",
                 miss(ig) <= miss(ct) + 10, [miss(ig), miss(ct)]),
           check("warmth and cheekiness untouched by being ignored",
                 all(abs(t["warmth"] - 0.7) <= 0.15 for t in tr), tr)]
    return out, {"ignored": dict(ig), "control": dict(ct)}


def t_returning(seed, days=26):
    res, d, m, base, _ = go(days, seed, away={"hal": (1, 24)}, idle_days=())
    back_t = next(e.t for e in d if e.user == "hal" and e.kind == "msg" and e.t > 2 * 86400)
    to_hal = [x for x in res.log if x["outcome"] == "posted" and x["user"] == "hal" and back_t <= x["t"] < back_t + 86400]
    wb = [x for x in to_hal if x["kind"] == "welcome"]
    mems = [x.get("mem") or [] for x in wb]
    curve = m["activity_curve"]
    out = [check("welcomed back exactly once", len(wb) == 1, len(wb)),
           check("at most one memory in the welcome", all(len(x) <= 1 for x in mems), mems),
           check("no pile-up: <= 2 posts aimed at them in their first day back", len(to_hal) <= 2,
                 [x["kind"] for x in to_hal]),
           check("nothing sensitive recalled", all(not str(x).startswith("th-") or
                                                    not res.threads.items[x].sensitive for y in mems for x in y), mems),
           check("activity curve learned after >= 14 days", curve.get("learned") is True, curve)]
    return out, {"welcome": [x["text"] for x in wb], "mem": mems, "posts_to_them_day_back": [x["kind"] for x in to_hal]}


TESTS = {"empty": t_empty, "two": t_two, "ignored": t_ignored, "returning": t_returning}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma list of: " + ",".join(TESTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--entity", default="", help="experiments/entity (branch a2qqwr): pathways on")
    args = ap.parse_args()
    global ENTITY
    ENTITY = os.path.abspath(args.entity) if args.entity else None
    names = [n for n in (args.only.split(",") if args.only else TESTS)]
    allres, lines = {}, ["| test | check | result | got |", "|---|---|---|---|"]
    for n in names:
        checks, info = TESTS[n](args.seed)
        allres[n] = {"checks": checks, "info": info}
        for c in checks:
            got = json.dumps(c["got"], default=str)
            lines.append(f"| {n} | {c['check']} | {'PASS' if c['pass'] else 'FAIL'} | {got[:120]} |")
    table = "\n".join(lines)
    print(table)
    tot = sum(len(v["checks"]) for v in allres.values())
    ok = sum(c["pass"] for v in allres.values() for c in v["checks"])
    print(f"\n{ok}/{tot} checks pass")
    if ENTITY:
        print(f"pathway replay: {len(PROBLEMS)} problems over every run {PROBLEMS[:3]}")
        tot += 1
        ok += not PROBLEMS
    if args.json:
        with open(args.json, "w") as f:
            json.dump(allres, f, indent=1, default=str)
    if args.md:
        with open(args.md, "w") as f:
            f.write(f"# Four resident tests (fake speaker, seed {args.seed})\n\n{table}\n\n{ok}/{tot} checks pass\n")
    return 0 if ok == tot else 1


if __name__ == "__main__":
    sys.exit(main())
