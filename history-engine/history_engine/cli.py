"""Command line: fetch the sources, build a world, replay it, branch it."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import fetch
from .anchors import build_anchors
from .build import Window, build_world
from .engine import Intervention, compare, run


def _load(path):
    with open(path) as f:
        return json.load(f)


def cmd_build(a):
    w = Window(a.start, a.end)
    clio = fetch.fetch_cliopatria(a.cache)
    world = build_world(clio, None, None, w)
    qids = sorted({p["qid"] for p in world["polities"].values() if p["qid"]})
    rulers = fetch.fetch_rulers(qids, a.cache)
    inv = fetch.fetch_invadergis(a.cache)
    world = build_world(clio, rulers, inv, w)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(world, f)
    print(json.dumps(world["stats"], indent=1))


def cmd_replay(a):
    world = _load(a.world)
    anchors, stats = build_anchors(world)
    res = run(anchors, world)
    print(json.dumps({**stats, "fired": len(res.fired), "released": len(res.released),
                      "events": len(res.chronicle), "alive_at_end": len(res.alive)}, indent=1))
    if a.chronicle:
        with open(a.chronicle, "w") as f:
            for e in res.chronicle:
                f.write(json.dumps(e) + "\n")
    for e in res.chronicle:
        if a.polity and a.polity in e["entities"]:
            print(e["year"], e["text"])
    return 0 if not res.released else 1


def cmd_branch(a):
    world = _load(a.world)
    anchors, _ = build_anchors(world)
    base = run(anchors, world)
    iv = Intervention("1", a.year, a.kind, a.target)
    alt = run(anchors, world, [iv])
    out = compare(base, alt)
    out["intervention_applied"] = not alt.never_applied
    print(json.dumps(out, indent=1))
    if a.show:
        for e in alt.chronicle:
            if e["status"] == "alternative":
                print(e["year"], "ALT", e["text"])
        for aid, (why, ref) in sorted(alt.released.items(), key=lambda kv: kv[0])[:a.show]:
            print("released", aid, why, ref)


def _people(cache):
    people = json.load(open(fetch.fetch_people(cache)))
    return people


def cmd_enrich(a):
    from . import enrich
    world = _load(a.world)
    people = _people(a.cache)
    missing = sorted({r["person"] for p in world["polities"].values() for r in p.get("reigns", [])} - set(people))
    extra = json.load(open(fetch.fetch_people_by_id(missing, a.cache)))
    people.update({k: v for k, v in extra.items() if k not in people})
    kb, rep = enrich.run(world, people, a.ck3)
    os.makedirs("build", exist_ok=True)
    kb.save("build/kb_ew.jsonl")                              # includes private comparison records
    kb.save("build/kb_ew_public.jsonl", public_only=True)
    with open("build/enrich_ew.json", "w") as f:
        json.dump(rep, f, indent=1)
    cmd_coverage(a)


def cmd_coverage(a):
    rep = json.load(open("build/enrich_ew.json"))
    r = rep["ruler_coverage_region"]
    n = r["polity_years"]
    print(f"England and Wales, {rep['window'][0]}-{rep['window'][1]}: who ruled, by polity-year")
    print(f"  independent record          {r['independent']:5d}  {r['independent'] / n:5.0%}")
    print(f"  game proposal, person known {r['plus_game_proposals_person_matched']:5d}  {r['plus_game_proposals_person_matched'] / n:5.0%}")
    print(f"  game proposal only          {r['plus_game_only']:5d}  {r['plus_game_only'] / n:5.0%}")
    missing = n - r['independent'] - r['plus_game_proposals_person_matched'] - r['plus_game_only']
    print(f"  nothing                     {missing:5d}  {missing / n:5.0%}")
    for pid, c in rep["ruler_coverage_by_polity"].items():
        print(f"    {pid:28s} years {c['years']:3d}  independent {c['independent_ruler']:3d}  "
              f"matched proposal {c['game_proposal_person_matched']:3d}  game only {c['game_proposal_only']:3d}")
    for k in ("holder_records_by_support", "k_england_vs_independent_rulers_by_year",
              "parent_links_for_matched_people", "title_years_placed_in_a_polity", "dependencies_available"):
        print(k.replace("_", " ") + ":", json.dumps(rep[k]))


def cmd_baseline(a):
    import hashlib
    from .anchors import canonical
    world = _load(a.world)
    anchors, stats = build_anchors(world)
    res = run(anchors, world)
    now = {"anchors": len(anchors), "sha256": hashlib.sha256(canonical(anchors).encode()).hexdigest(),
           "polities": len(world["polities"]), "cause_links": stats["cause_links"],
           "released_untouched": len(res.released),
           "polity_years_with_ruler": world["stats"].get("polity_years_with_ruler")}
    if a.write:
        with open(a.file, "w") as f:
            json.dump({"name": "europe-1000-1499", **now}, f, indent=1)
        return 0
    ref = json.load(open(a.file))
    same = all(ref.get(k) == v for k, v in now.items())
    print(json.dumps({"baseline": {k: ref.get(k) for k in now}, "current": now, "identical": same}, indent=1))
    return 0 if same else 1


def cmd_chain(a):
    from .anchors import apply_overlay
    world = _load(a.world)
    path = a.overlay if os.path.exists(a.overlay) else os.path.join(os.path.dirname(__file__), "chains", a.overlay + ".json")
    ov = json.load(open(path))
    world["people"] = ov.get("people", {})
    anchors = apply_overlay(build_anchors(world)[0], ov)
    base = run(anchors, world)
    print(f"untouched: {len(anchors)} anchors, {len(base.released)} released")
    if not a.kill:
        return 0 if not base.released else 1
    alt = run(anchors, world, [Intervention("1", a.year, "kill_person", a.kill)])
    out = compare(base, alt)
    by_id = {x.id: x for x in anchors}
    print(json.dumps({k: out[k] for k in ("recorded_events_that_did_not_happen", "lost_by_kind",
                                          "polities_touched", "weakened_events")}, indent=1))
    print("untraced releases:", len(out["untraced_releases"]))
    for aid in a.why or []:
        if aid not in alt.released:
            print(f"\n{aid}: still happens")
            continue
        print(f"\n{aid}: does not happen, because")
        chain = alt.trace(aid)
        for cur, nxt in zip(chain, chain[1:]):
            link = next((x for x in by_id[cur].data.get("links", []) if x["anchor"] == nxt), None)
            how = f"{link['type']}, {link['basis']}" if link else alt.released[cur][0].replace("_", " ")
            print(f"  <- {nxt}   [{how}]")


def cmd_find(a):
    world = _load(a.world)
    anchors, _ = build_anchors(world)
    for x in anchors:
        if a.text.lower() in (x.id + " " + str(x.data.get("name", ""))).lower():
            print(x.year, x.kind, x.id, x.data.get("name", ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="history_engine", description=__doc__)
    sub = p.add_subparsers(required=True)
    b = sub.add_parser("build", help="download sources and write a world file")
    b.add_argument("--cache", default="data_cache")
    b.add_argument("--out", default="build/world.json")
    b.add_argument("--start", type=int, default=1000)
    b.add_argument("--end", type=int, default=1499)
    b.set_defaults(fn=cmd_build)
    r = sub.add_parser("replay", help="untouched run; exit 1 if any anchor fails to fire")
    r.add_argument("--world", default="build/world.json")
    r.add_argument("--chronicle")
    r.add_argument("--polity", help="print this polity's chronicle")
    r.set_defaults(fn=cmd_replay)
    c = sub.add_parser("branch", help="apply one intervention and compare with the untouched run")
    c.add_argument("--world", default="build/world.json")
    c.add_argument("--kind", required=True, choices=["block", "end_polity", "end_reign", "kill_person"])
    c.add_argument("--target", required=True)
    c.add_argument("--year", type=int, default=0)
    c.add_argument("--show", type=int, default=0)
    c.set_defaults(fn=cmd_branch)
    f = sub.add_parser("find", help="search anchors by id or name")
    f.add_argument("text")
    f.add_argument("--world", default="build/world.json")
    f.set_defaults(fn=cmd_find)
    e = sub.add_parser("enrich", help="reconcile a local CK3 history folder with the independent record (England and Wales)")
    e.add_argument("--ck3", required=True, help="path to a local game folder containing history/ and common/")
    e.add_argument("--world", default="build/world.json")
    e.add_argument("--cache", default="data_cache")
    e.set_defaults(fn=cmd_enrich)
    cv = sub.add_parser("coverage", help="print the last enrichment's coverage report")
    cv.set_defaults(fn=cmd_coverage)
    bl = sub.add_parser("baseline", help="compare the current build with the frozen baseline; exit 1 if it differs")
    bl.add_argument("--world", default="build/world.json")
    bl.add_argument("--file", default="baseline/europe-1000-1499.json")
    bl.add_argument("--write", action="store_true")
    bl.set_defaults(fn=cmd_baseline)
    ch = sub.add_parser("chain", help="add a causal-chain overlay, replay it, and optionally kill someone early")
    ch.add_argument("--overlay", default="england_1066")
    ch.add_argument("--world", default="build/world.json")
    ch.add_argument("--kill", help="person id")
    ch.add_argument("--year", type=int, default=0)
    ch.add_argument("--why", nargs="*", help="anchor ids to explain")
    ch.set_defaults(fn=cmd_chain)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
