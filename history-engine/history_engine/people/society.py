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
    settlement layer holding the village's settlement exactly as the village founds it (same households,
    people counted, land, oxen and stores in January of the start year), placed at its nearest route node.

    The boundary is one-way. The engine runs the whole timeline first and raises every army from this copy,
    which it does not step through later harvests; it only takes its battle dead off it. The village then
    runs on its own live copy, reads the battles and their cohorts from the engine's chronicle, chooses which
    of its men they were and shares out their fate. Later growth or decline of the village does not change
    what the engine asks of it (the cohort record carries both counts so the gap can be seen)."""
    from ..geography import Geography
    from ..routes import Graph
    from ..travel import Travel
    from .village import Village
    graph = Graph.shared()        # seed + Gough roads + rivers, whatever the evidence adapter has built
    v0 = Village(pack, 0, world_seed, [], pick=pick, domesday=domesday)       # founding only: no months run
    eco, st = v0.econ, v0.settlement
    eco.graph, eco.keep_signals = graph, False
    pl = pack["pack"]["place"]
    st.node = graph.nearest(st.lon if st.lon is not None else pl["lon"], st.lat if st.lat is not None else pl["lat"])
    return Travel(graph, world), Geography.load(), eco, st.id


def _travel(world):
    from ..routes import Graph
    from ..travel import Travel
    return Travel(Graph.shared(), world)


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
        return res, F.build(res.chronicle, world, pack, people, travel=_travel(world)), []
    iv = Intervention("1", sc["year"], "kill_person" if "kill" in sc else "block", sc.get("kill") or sc.get("block"))
    travel, geo, eco, sid = engine_layer(pack, world, world_seed, pick, domesday)
    founded = round(sum(h.mouths() for h in eco.settlements[sid].households))     # what the engine raises from
    sim = Succession(dict(people), ov.get("pressures", []), SCOPE, seed, {"strength": "units"}, commanders,
                     travel=travel, geography=geo, settlements=eco)
    res = run(anchors, world, [iv], sim=sim, until=until)
    return res, F.build(res.chronicle, world, pack, people, sim.battles, settlement=sid,
                              settlement_people=founded, travel=travel), sim.battles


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
