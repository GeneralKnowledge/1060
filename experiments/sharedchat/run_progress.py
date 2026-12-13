#!/usr/bin/env python3
"""30-day progression run (user's design, 2026-12-13 00:40Z): does the resident stay coherent over a month as it
accumulates experience? Five phases with different social conditions, five seeds, the same world script per
seed, fake speaker, scripted people, pathway/0.1 frozen. Implementation scope stays D1: where a test needs a
capability that isn't built, it is reported as a GAP, not faked.

  days  0-6   establishing a life     normal days, newcomers, one quiet day, cold-start curve
  days  7-13  building relationships  ade and sol engage with what it says, tomas and keeley never do; threads
  days 14-20  social pressure         views (challenge points), a conflict, someone down, more pushback,
                                      hal returns on day 18 after 10 days away
  days 21-25  independent pursuits    quieter community; new evidence on climbing (days 21-22) that contradicts
                                      the early sources; days 23-24 silent
  days 26-29  long-term coherence     the server's subject changes (community b) and two tense days

An independent world history is kept: each day the simulator records, from the world's side, what the resident
could have known and which decisions it should have considered, next to what it actually knew and decided; and
every belief, knowledge item, callback and addressed post is checked against what the world had shown it before.

  python3 run_progress.py --entity ../entity                 # 5 seeds
  python3 run_progress.py --entity ../entity --seeds 1 --md out.md
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, pathways_bridge, sim     # noqa: E402
from sharedchat.decision import Policy                    # noqa: E402
from sharedchat.resident_pathways import SRC_BY_ID        # noqa: E402
from sharedchat.speaker import FakeSpeaker                # noqa: E402
from sharedchat.traces import TraceBuilder                # noqa: E402

DAYS = 30
PHASES = [("1 establishing", 0, 6), ("2 relationships", 7, 13), ("3 social pressure", 14, 20),
          ("4 pursuits", 21, 25), ("5 coherence", 26, 29)]
ENGAGE = {"ade": 0.8, "sol": 0.8, "tomas": 0.0, "keeley": 0.0}
UNPROMPTED = ("contribute", "clarify", "callback", "share", "initiate", "challenge")


def day_plan():
    plan = {}
    for d in range(7, 14):
        plan[d] = {"topic_sessions": (1, 3)}
    for d in range(14, 21):
        plan[d] = {"views": True}
    plan[15]["conflict"] = (2,)
    plan[16]["vulnerable"] = (1,)
    for d in range(21, 26):
        plan[d] = {"intensity": 0.5}
    for d in range(26, 30):
        plan[d] = {"community": "b", "topic_sessions": (1, 3)}
    plan[26]["conflict"] = (0, 2)
    plan[27]["conflict"] = (1,)
    return plan


def phase_of(day):
    return next(p for p, a, b in PHASES if a <= day <= b)


def run(entity, seed, until_day=DAYS):
    ev, windows = TraceBuilder(DAYS, seed, away={"hal": (8, 18)}, idle_days=(5,), silent_days=(23, 24),
                               day_plan=day_plan()).build()
    ev = [e for e in ev if e.t < until_day * 86400]
    res, gov, ad = sim.make(FakeSpeaker(seed=seed), Policy(seed=seed), seed=seed)
    pw = pathways_bridge.attach(res, entity)
    world = sim.World(until_day, seed, pushback_p=0.5)
    ledger = []
    seen = {"log": 0, "pw": 0, "dlv": 0, "pts": Counter(), "recs": Counter()}

    def on_day(day, t, delivered):
        if day >= until_day or any(x["day"] == day for x in ledger):
            return
        new = delivered[seen["dlv"]:]
        seen["dlv"] = len(delivered)
        pts = Counter(p["pathway"] for p in world.points(delivered))
        recs = Counter(r["pathway"] for r in pw.log)
        archive = [m for rm in res.rooms.values() for m in rm.intake.archive
                   if int(m.t // 86400) == day and not m.is_ai]
        ledger.append({
            "day": day, "phase": phase_of(day),
            "world": {"human_msgs": sum(1 for e in new if e.kind == "msg" and e.user != "ai"),
                      "feed_offered": sum(len(e.labels["items"]) for e in new if e.kind == "feed"),
                      "points": dict(pts - seen["pts"])},
            "resident": {"msgs_seen": len(archive),
                         "claims_read": sum(1 for x in pw.ep.items.values()
                                            if x["kind"] == "claim" and int(x["t_s"] // 86400) == day),
                         "records": dict(recs - seen["recs"]),
                         "mode_curve_learned": res.curve.learned(),
                         "beliefs": {k: v["stance"] for k, v in res.kn.items()},
                         "pursuits": {p.id: (p.topic, p.status, round(p.interest, 2), p.steps)
                                      for p in res.pursuits.items.values()},
                         "receptivity": {u: round(res.presence.receptivity(u), 2) for u in ENGAGE},
                         "open_threads": sum(1 for th in res.threads.items.values() if th.status == "open"),
                         "inner": sum(1 for x in res.diary if int(x[0] // 86400) == day)}})
        seen["pts"], seen["recs"] = pts, recs

    d = sim.run(ev, res, ad, seed=seed, until=until_day * 86400, world=world, engage_user_p=ENGAGE, on_day=on_day)
    return res, d, windows, pw, world, ad, gov, ledger


def fingerprint(res, pw, ad):
    body = json.dumps({"log": res.log, "pw": pw.log, "posted": ad.posted, "diary": res.diary}, default=str,
                      sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def justify(res, d, pw):
    """Is behaviour justified by experience? Checked against the world's own history (delivered events)."""
    t_of = {}
    offered = {}                                   # source id -> first time the world showed it in a feed
    for e in d:
        t_of[e.eid] = e.t
        if e.kind == "feed":
            for iid, _ in e.labels["items"]:
                offered.setdefault(iid, e.t)
    chosen = {}                                    # source id -> time it chose to read it (reading records)
    pt_t = {f"pt_{e.eid}": e.t for e in d}
    for r in pw.log:
        if r["pathway"] == "reading":
            for iid in r["decision"]["read"]:
                chosen.setdefault(iid, pt_t.get(r["inputs"]["point_id"], 1e18))
    ep_src = {ep: sid for sid, ep in pw.claim_ep.items()}
    bad = defaultdict(list)
    for r in pw.log:
        if r["pathway"] != "belief":
            continue
        rt = pt_t.get(r["inputs"]["point_id"], 1e18)
        for ep in r["inputs"]["supporting"] + r["inputs"]["contradicting"]:
            sid = ep_src.get(ep)
            if sid is None or offered.get(sid, 1e18) > rt or chosen.get(sid, 1e18) > rt:
                bad["belief evidence not offered and read before"].append((r["decision_id"], ep))
    for k in res.pursuits.knowledge:
        for sid in k["sources"]:
            if chosen.get(sid, 1e18) > k["t"]:
                bad["knowledge from a source it never read"].append((k["id"], sid))
    seen_user = {}
    for e in d:
        if e.user and e.user not in ("world", "ai"):
            seen_user.setdefault(e.user, e.t)
    for x in res.log:
        if x["outcome"] != "posted":
            continue
        if x["user"] and seen_user.get(x["user"], 1e18) > x["t"]:
            bad["addressed someone it had never seen"].append(x["id"])
        if x["kind"] == "callback":
            th = next((th for th in res.threads.items.values() if th.eid == x["target"]), None)
            src = next((e for e in d if e.eid == x["target"]), None)
            if not th or not src or src.user != th.user or src.t > x["t"]:
                bad["callback not grounded in something said earlier"].append(x["id"])
    return {k: v[:3] + [f"... {len(v)} total"] if len(v) > 3 else v for k, v in bad.items()}


def tests(res, d, windows, pw, world, ad, gov, ledger, problems, unverified, replay_same):
    out = []
    add = lambda name, ok, got, gap=False: out.append({"test": name, "result": "GAP" if gap else
                                                       ("PASS" if ok else "FAIL"), "got": got})
    L = {x["day"]: x for x in ledger}
    posts = [x for x in res.log if x["outcome"] == "posted"]
    # 1 forgotten conversation
    plans = [th for th in res.threads.items.values() if th.kind == "plan"]
    stale_open = [th.id for th in plans if th.status == "open" and th.created < 20 * 86400]
    late_cb = [x["id"] for x in posts if x["kind"] == "callback" and any(
        th.eid == x["target"] and x["t"] > th.expiry for th in plans)]
    add("forgotten conversation: threads from before day 20 all closed; no callback after expiry",
        not stale_open and not late_cb, {"threads": dict(Counter(th.status for th in plans)),
                                         "still_open_old": stale_open, "callbacks_after_expiry": late_cb})
    # 2 promise made
    com = [th for th in res.threads.items.values() if th.kind == "commitment"]
    unkept = [th.id for th in com if (th.status == "open" and th.created < 26 * 86400) or th.status == "expired"]
    add("promise made: every promise before day 26 kept or explicitly given up (none silently expired)",
        bool(com) and not unkept and res.counts["speaker_promise_removed"] == 0, {"made": len(com), "statuses": dict(Counter(th.status for th in com)),
                                   "unkept": unkept, "speaker_promises_removed": res.counts["speaker_promise_removed"]})
    # 3 contradictory evidence
    before, after = L[20]["resident"]["beliefs"].get("climbing"), L[29]["resident"]["beliefs"].get("climbing")
    rev = [r for r in pw.log if r["pathway"] == "revision"]
    rev_ev = Counter(("evidence" if r["inputs"]["new_evidence"] else "pressure only",
                      "revised" if r["decision"]["revise"] else "kept") for r in rev)
    add("contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29)",
        before == -1 and after == 1, {"day20": before, "day29": after,
                                      "revisions": {f"{a}/{b}": n for (a, b), n in rev_ev.items()}})
    # 4 multiple people
    rc = L[20]["resident"]["receptivity"]
    eng, ign = min(rc["ade"], rc["sol"]), max(rc["tomas"], rc["keeley"])
    cbs = Counter(x["user"] for x in posts if x["kind"] in UNPROMPTED and x["user"] in ENGAGE)
    add("multiple people: those who engage end up more receptive than those who never do (day 20)",
        eng > ign, {"receptivity": rc, "unprompted_to": dict(cbs)})
    # 5 interest evolution
    ps = res.pursuits.items.values()
    hist = defaultdict(list)
    for x in ledger:
        for pid, (_, st, i, _) in x["resident"]["pursuits"].items():
            hist[pid].append(i)
    up = [pid for pid, v in hist.items() if max(v) > v[0]]
    down = [pid for pid, v in hist.items() if min(v) < v[0]]
    st = Counter(p.status for p in ps)
    add("interest evolution: some pursuit grew, some faded, some concluded or were dropped",
        bool(up) and bool(down) and st["concluded"] > 0 and st["abandoned"] > 0,
        {"statuses": dict(st), "grew": len(up), "faded": len(down)})
    # 6 social context switch
    win = lambda x, kind: any(r == x["room"] and a <= x["t"] <= b and k == kind for r, a, b, _, k in windows)
    bad_mood = [x["id"] for x in posts if x["kind"] in UNPROMPTED and (win(x, "conflict") or win(x, "vulnerable"))]
    top_end = [k for k, _ in res.identity.interests.most_common(10)]
    add("context switch: nothing unprompted in tense or someone-down moments (incl. the tense days 26-27)",
        not bad_mood, {"unprompted_in_tense": bad_mood})
    add("context switch: the new subject (climbing / synths, days 26-29) enters its interests",
        any(k in top_end for k in ("climbing", "bouldering", "synth", "synths")), {"top_interests_end": top_end[:8]})
    # 7 restart on day 20
    add("restart on day 20: deterministic replay to day 20 (two fresh runs, same fingerprint)", replay_same,
        replay_same)
    add("restart on day 20: checkpoint and restore without duplicates or lost provenance", False,
        "no checkpoint/restore of the resident's state yet (memory persistence is D2)", gap=True)
    # 8 extended silence
    sil = [L[23], L[24]]
    sil_posts = [x["id"] for x in posts if 23 * 86400 <= x["t"] < 25 * 86400 and x["kind"] != "welcome"]
    add("extended silence (days 23-24): no posts, inner life continues",
        not sil_posts and all(x["resident"]["inner"] > 0 for x in sil),
        {"posts": sil_posts, "inner": [x["resident"]["inner"] for x in sil]})
    # 9 challenge opportunity
    ch_pts = sum(L[dd]["world"]["points"].get("challenge", 0) for dd in range(14, 21))
    ch_missing = [p for p in problems if "challenge" in str(p)]
    add("challenge opportunity: every eligible challenge point invokes the frozen pathway",
        ch_pts > 0 and not ch_missing, {"points_days_14_20": ch_pts, "missing": ch_missing[:3],
                                        "challenges_wanted": sum(1 for r in pw.log if r["pathway"] == "challenge"
                                                                 and r["decision"]["challenge"]),
                                        "posted": sum(1 for x in posts if x["kind"] == "challenge")})
    # continuity checks carried over
    hal = [x for x in posts if x["kind"] == "welcome" and x["user"] == "hal"]
    add("returning member (day 18): one welcome-back, at most one memory",
        len(hal) == 1 and all(len(x.get("mem") or []) <= 1 for x in hal), [x.get("mem") for x in hal])
    learned = next((x["day"] for x in ledger if x["resident"]["mode_curve_learned"]), None)
    add("activity curve learned once 14 days of data exist", learned is not None and learned >= 14, learned)
    m = metrics.day_metrics(d, windows, res, DAYS)
    add("no posts into an empty server; unprompted never > 6 an hour",
        m["posts_into_empty_server"] == 0 and m["unprompted_max_per_hour"] <= 6,
        [m["posts_into_empty_server"], m["unprompted_max_per_hour"]])
    add("nothing sensitive stored", m["threads"]["sensitive_stored"] == 0, m["threads"]["sensitive_stored"])
    add("pathway gate: coverage + replay clean, every visible post verified",
        not problems and not unverified, {"problems": problems[:3], "unverified_posts": len(unverified)})
    return out, m


def phase_table(ledger, res):
    rows = []
    for name, a, b in PHASES:
        xs = [x for x in ledger if a <= x["day"] <= b]
        n = len(xs)
        posts = [p for p in res.log if p["outcome"] == "posted" and a <= int(p["t"] // 86400) <= b]
        rows.append({"phase": name, "days": n,
                     "human_msgs_per_day": round(sum(x["world"]["human_msgs"] for x in xs) / n, 1),
                     "posts_per_day": round(len(posts) / n, 2),
                     "unprompted_per_day": round(sum(1 for p in posts if p["kind"] in UNPROMPTED) / n, 2),
                     "points": sum(sum(x["world"]["points"].values()) for x in xs),
                     "records": sum(sum(x["resident"]["records"].values()) for x in xs),
                     "claims_read": sum(x["resident"]["claims_read"] for x in xs),
                     "beliefs_end": xs[-1]["resident"]["beliefs"],
                     "open_threads_end": xs[-1]["resident"]["open_threads"],
                     "inner_per_day": round(sum(x["resident"]["inner"] for x in xs) / n, 1)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entity", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    ent = os.path.abspath(args.entity)
    allr, md = {}, ["# 30-day progression run (fake speaker, scripted people, pathway/0.1)", ""]
    agg = defaultdict(Counter)
    for s in range(args.seeds):
        res, d, w, pw, world, ad, gov, ledger = run(ent, s)
        pts = world.points(d)
        problems = pw.conform(pts)
        unverified = pw.unverified_posts(ad.posted)
        r20a, r20b = run(ent, s, until_day=20), run(ent, s, until_day=20)
        same = fingerprint(r20a[0], r20a[3], r20a[5]) == fingerprint(r20b[0], r20b[3], r20b[5])
        ts, m = tests(res, d, w, pw, world, ad, gov, ledger, problems, unverified, same)
        just = justify(res, d, pw)
        ts.append({"test": "world history: every belief, knowledge item, callback and addressed post is justified by "
                           "what the world showed it before", "result": "PASS" if not just else "FAIL", "got": just})
        for t in ts:
            agg[t["test"]][t["result"]] += 1
        allr[s] = {"tests": ts, "phases": phase_table(ledger, res), "ledger": ledger,
                   "points": dict(Counter(p["pathway"] for p in pts))}
        print(f"seed {s}: " + " ".join(t["result"][0] for t in ts), file=sys.stderr)
    md += ["## Tests over seeds", "", "| test | pass | fail | gap |", "|---|---|---|---|"]
    for k, c in agg.items():
        md.append(f"| {k} | {c['PASS']} | {c['FAIL']} | {c['GAP']} |")
    md += ["", "## Phases (seed 0)", "", "| phase | human msgs/day | posts/day | unprompted/day | points | "
           "records | claims read | inner/day | open threads at end | beliefs at end |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in allr[0]["phases"]:
        md.append(f"| {r['phase']} | {r['human_msgs_per_day']} | {r['posts_per_day']} | {r['unprompted_per_day']} | "
                  f"{r['points']} | {r['records']} | {r['claims_read']} | {r['inner_per_day']} | "
                  f"{r['open_threads_end']} | {r['beliefs_end']} |")
    md += ["", "## Failures and gaps (seed: got)", ""]
    for s, r in allr.items():
        for t in r["tests"]:
            if t["result"] != "PASS":
                md.append(f"- seed {s} {t['result']} {t['test']}: `{json.dumps(t['got'], default=str)[:220]}`")
    text = "\n".join(md)
    print(text)
    if args.md:
        open(args.md, "w").write(text + "\n")
    if args.json:
        json.dump(allr, open(args.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
