"""Run a village inside a History Engine timeline.

`world_run` runs the engine (untouched, or with one intervention and the
succession simulation attached) and turns its chronicle into the village's
world feed. `village_run` then runs the village on that feed. The engine never
sees the village: generated lives cannot change the historical layer.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from . import feed as F
from .village import Village, load_pack

HERE = os.path.dirname(os.path.dirname(__file__))
SCOPE = ["kingdom_of_england", "duchy_of_normandy", "old_kingdom_of_norway"]


@lru_cache(maxsize=4)
def _base(world_path: str, overlay: str):
    from ..anchors import apply_overlay, build_anchors
    world = json.load(open(world_path))
    people = json.load(open(os.path.join(HERE, "chains", overlay + "_people.json")))
    world["people"] = {k: v["name"] for k, v in people.items()}
    ov = json.load(open(os.path.join(HERE, "chains", overlay + ".json")))
    anchors = apply_overlay(build_anchors(world)[0], ov)
    cpath = os.path.join(HERE, "chains", overlay + "_commanders.json")
    commanders = json.load(open(cpath))["commanders"] if os.path.exists(cpath) else {}
    return world, people, ov, anchors, commanders


def world_run(pack: dict, scenario: str = "record", seed: int = 0, world_path: str = "build/world.json",
              overlay: str = "england_1066"):
    """One engine run. Returns (result, feed, base result) so a caller can check the record is untouched."""
    from ..engine import Intervention, run
    from ..sim import Succession
    world, people, ov, anchors, commanders = _base(world_path, overlay)
    until = int(pack["pack"]["end"][:4])
    sc = pack["scenario"][scenario]
    if "kill" not in sc and "block" not in sc:
        res = run(anchors, world, until=until)
        return res, F.build(res.chronicle, world, pack, people), []
    iv = Intervention("1", sc["year"], "kill_person" if "kill" in sc else "block", sc.get("kill") or sc.get("block"))
    sim = Succession(dict(people), ov.get("pressures", []), SCOPE, seed, {"strength": "units"}, commanders)
    res = run(anchors, world, [iv], sim=sim, until=until)
    return res, F.build(res.chronicle, world, pack, people, sim.battles), sim.battles


def village_run(pack_name: str = "england_1066", scenario: str = "record", seed: int = 0, world_seed: int = 1066,
                world_path: str = "build/world.json", end: str | None = None, feed: list | None = None,
                world_seed_engine: int | None = None) -> tuple[Village, object]:
    pack = load_pack(pack_name)
    res = None
    if feed is None:
        res, feed, _ = world_run(pack, scenario, seed if world_seed_engine is None else world_seed_engine, world_path)
    v = Village(pack, seed, world_seed, [dict(x) for x in feed], end=end).run()
    return v, res
