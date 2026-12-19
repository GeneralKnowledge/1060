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
    c.add_argument("--kind", required=True, choices=["block", "end_polity", "end_reign"])
    c.add_argument("--target", required=True)
    c.add_argument("--year", type=int, default=0)
    c.add_argument("--show", type=int, default=0)
    c.set_defaults(fn=cmd_branch)
    f = sub.add_parser("find", help="search anchors by id or name")
    f.add_argument("text")
    f.add_argument("--world", default="build/world.json")
    f.set_defaults(fn=cmd_find)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
