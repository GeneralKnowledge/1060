"""python -m history_engine.region [--config hastings_1065 ...] [--seed N] [--pick typical] [--json FILE]

Builds the region from the config and the evidence adapter's Domesday records
(build/evidence/dom, from `python -m history_engine evidence --source dom --fetch`),
runs the six-phase weekly loop over the config's years and prints what it built,
what happened and whether every invariant held.

With build/world.json present the engine's record run supplies phase 1's events
(the overlay named by --overlay); --no-engine runs the region on its own.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .load import load_config, load_region
from .run import run_region


def engine_chronicle(world_path: str, overlay: str, until: int):
    from ..anchors import apply_overlay, build_anchors
    from ..engine import run
    here = os.path.dirname(os.path.dirname(__file__))
    with open(world_path) as f:
        world = json.load(f)
    with open(os.path.join(here, "chains", overlay + ".json")) as f:
        ov = json.load(f)
    anchors = apply_overlay(build_anchors(world)[0], ov)
    res = run(anchors, world, until=until)
    return world, res.chronicle


def main(argv=None):
    p = argparse.ArgumentParser(prog="history_engine.region", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["hastings_1065"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pick", default="typical", choices=["low", "typical", "high", "lean", "easy"])
    p.add_argument("--world", default="build/world.json")
    p.add_argument("--overlay", help="engine overlay (default: the config's region.overlay)")
    p.add_argument("--no-engine", action="store_true")
    p.add_argument("--json", help="write the full report here")
    a = p.parse_args(argv)
    from ..routes import Graph
    from ..travel import Travel
    cfg = load_config(a.config)
    graph = Graph.shared()
    reg = load_region(cfg, graph=graph, seed=a.seed, pick=a.pick)
    world = chron = travel = None
    if not a.no_engine and os.path.exists(a.world):
        a.overlay = a.overlay or cfg["region"].get("overlay")
        world, chron = engine_chronicle(a.world, a.overlay, cfg["region"]["end"])
        travel = Travel(graph, world)
    r = run_region(reg, chron, world, travel)
    rep = r.report()
    rep["engine"] = {"world": a.world if world else None, "overlay": a.overlay if world else None,
                     "chronicle_entries": len(chron or []), "graph_layers": getattr(graph, "loaded", None)}
    print(f"{rep['region']}  seed {rep['seed']}  pick {rep['pick']}  {rep['years'][0]}-{rep['years'][1]}  "
          f"map {rep['engine']['graph_layers']}  engine events in window {rep['events_released']}")
    print(f"{'settlement':<22}{'res':<9}{'hh':>6}{'full':>6}{'people':>8}{'sim':>7}{'news':>6}  why")
    for s in rep["settlements"]:
        print(f"{s['name'][:21]:<22}{s['resolution']:<9}{s['households']:>6}{s['full_households']:>6}"
              f"{s['people']:>8}{s['simulated_people']:>7}{s['news_items']:>6}  {s['reason']}")
        for b in s["basis"]:
            print(f"{'':<24}- {b}")
    t = rep["totals"]
    print(f"total: {t['settlements']} settlements, {t['households']} households, {t['people']} people, "
          f"{t['simulated_people']} simulated individually")
    print(f"harvest signals: {rep['signals']}")
    print(f"ledger: {rep['ledger']}")
    print(f"audits {rep['audits']}, invariant violations {rep['violations']}, digest {rep['digest']}, "
          f"{rep['seconds']} s")
    for v in rep["violation_examples"]:
        print("  violation:", v)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1, default=str)
    return 1 if rep["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
