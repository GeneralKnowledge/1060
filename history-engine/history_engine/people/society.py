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


def engine_layer(pack: dict, world: dict, world_seed: int = 1066, pick: str | None = None, domesday: str | None = "auto"):
    """What the engine needs to raise armies from the village: the transport graph, travel, geography, and a
    settlement layer holding the village's settlement (the same Domesday or typical-village settlement the
    village runs on, placed at its nearest route node). The engine raises its cohorts from this copy; the
    village keeps the people and decides who the men are."""
    from .. import settlements as S
    from ..geography import Geography
    from ..routes import Graph
    from ..travel import Travel
    from . import econ
    graph = Graph.load()
    pick = pick or pack["economy"].get("pick", "typical")
    dom = econ.default_domesday() if domesday == "auto" else domesday
    eco = S.Economy(world_seed, graph=graph, pick=pick, keep_signals=False)
    st = econ.settlement(pack, world_seed, pick, dom)
    pl = pack["pack"]["place"]
    st.node = graph.nearest(st.lon if st.lon is not None else pl["lon"], st.lat if st.lat is not None else pl["lat"])
    eco.add(st)
    for y in range(int(pack["pack"]["start"][:4]) - 3, int(pack["pack"]["start"][:4])):
        eco.step_harvest(y)
    return Travel(graph, world), Geography.load(), eco, st.id


def world_run(pack: dict, scenario: str = "record", seed: int = 0, world_path: str = "build/world.json",
              overlay: str = "england_1066", world_seed: int = 1066, pick: str | None = None, domesday: str | None = "auto"):
    """One engine run. Returns (result, feed, battles). An untouched run is the record; a changed one runs the
    succession simulation with armies raised from settlements (the village's among them)."""
    from ..engine import Intervention, run
    from ..sim import Succession
    world, people, ov, anchors, commanders = _base(world_path, overlay)
    until = int(pack["pack"]["end"][:4])
    sc = pack["scenario"][scenario]
    if "kill" not in sc and "block" not in sc:
        res = run(anchors, world, until=until)
        return res, F.build(res.chronicle, world, pack, people), []
    iv = Intervention("1", sc["year"], "kill_person" if "kill" in sc else "block", sc.get("kill") or sc.get("block"))
    travel, geo, eco, sid = engine_layer(pack, world, world_seed, pick, domesday)
    sim = Succession(dict(people), ov.get("pressures", []), SCOPE, seed, {"strength": "units"}, commanders,
                     travel=travel, geography=geo, settlements=eco)
    res = run(anchors, world, [iv], sim=sim, until=until)
    return res, F.build(res.chronicle, world, pack, people, sim.battles, settlement=sid), sim.battles


def village_run(pack_name: str = "england_1066", scenario: str = "record", seed: int = 0, world_seed: int = 1066,
                world_path: str = "build/world.json", end: str | None = None, feed: list | None = None,
                world_seed_engine: int | None = None, pick: str | None = None,
                domesday: str | None = "auto") -> tuple[Village, object]:
    pack = load_pack(pack_name)
    res = None
    if feed is None:
        res, feed, _ = world_run(pack, scenario, seed if world_seed_engine is None else world_seed_engine, world_path,
                                 world_seed=world_seed, pick=pick, domesday=domesday)
    v = Village(pack, seed, world_seed, [dict(x) for x in feed], end=end, pick=pick, domesday=domesday).run()
    return v, res
