"""Living Atlas, Phase 1 step 1: the simulation does not depend on how it is shown.

Rule (docs/living-atlas-architecture.md): observation never changes outcomes. Today the atlas is a replay,
so "observation" is the exporter and the layout. These tests pin that:

- running the village under the exporter's read-only hooks gives the same records and consequence ledger as
  running it plainly;
- a different layout seed (where houses, strips and woods are drawn) changes positions only, never who did
  what, when, or why.

When live mode arrives, the same digest is compared across different camera paths and follow targets.
"""
import hashlib
import json

import pytest

from history_engine.atlas import village as atlas_village
from history_engine.people import visual
from history_engine.people.society import load_pack
from history_engine.people.village import Village

HOUSEHOLDS, SEED, YEAR, MONTHS = 12, 1, 1067, 6
END = f"{YEAR}-{MONTHS:02d}"


def _strict(x):
    raise TypeError(f"unhashable ledger value {type(x).__name__}: extend _digest rather than drop it")


def _digest(v) -> str:
    """Every record, every consequence-ledger entry in full (nested effects included), and each person's end
    state. A ledger value that is not plain JSON fails the test instead of being skipped."""
    h = hashlib.sha256()
    for r in v.records:
        h.update(json.dumps([r.id, r.unit, r.kind, r.category, r.text, r.actor, r.target, list(r.cause)]).encode())
    for e in v.cons.ledger:
        h.update(json.dumps(e, sort_keys=True, default=_strict).encode())
    for pid in sorted(v.people):
        p = v.people[pid]
        h.update(json.dumps([pid, p.born, p.died, p.household, round(p.health, 9), p.occupation,
                             sorted(p.skills.items())], default=_strict).encode())
    return h.hexdigest()


# Fields that belong to the layout (where things are drawn), not to the simulation. Everything else in the feed
# must be identical whatever the layout seed.
GEOMETRY = {"pos", "points", "polygon", "size", "angle", "seed", "width"}


def _normalised(world, months, weeks):
    """The feed with layout-dependent parts removed or reduced to what the simulation decided.

    Until world objects move into the simulation (Phase 1 step 2) the layout also decides how a household's land
    is cut into strips, so parcels are compared as acres per possessor, and a weekly activity's place as the kind
    of object and whose it is, not the strip id."""
    by_id = {o["id"]: o for o in world["objects"]}
    objects, acres = [], {}
    for o in world["objects"]:
        if o["kind"] == "parcel":
            key = (o["possessor"], o["provenance"])
            acres[key] = round(acres.get(key, 0.0) + o["acres"], 1)
        else:
            objects.append({k: x for k, x in o.items() if k not in GEOMETRY})

    def place(obj_id):
        o = by_id[obj_id]
        return [o["kind"], o.get("possessor") or o.get("household") or o["id"]] if o["kind"] == "parcel" else [o["id"]]

    w = {k: x for k, x in world.items() if k not in ("terrain", "objects", "meta")}
    w["meta"] = {k: x for k, x in world["meta"].items() if k != "layout_seed"}
    w["objects"], w["acres"] = sorted(objects, key=lambda o: o["id"]), sorted([list(k) + [a] for k, a in acres.items()], key=str)
    m = {k: x for k, x in months.items() if k != "layout_seed"}
    k = dict(weeks, activity={wk: [a[:3] + place(a[3]) + a[4:] for a in acts] for wk, acts in weeks["activity"].items()})
    return w, m, k


def _plain_run():
    pack = load_pack("england_1066")
    pack["population"]["households"] = HOUSEHOLDS
    v = Village(pack, SEED, 1066, [], end=END)
    v.run()
    return v


@pytest.fixture(scope="module")
def watched(monkeypatch_module):
    seen = {}

    class Watched(Village):
        def run(self):
            seen["v"] = self
            return super().run()

    monkeypatch_module.setattr(visual, "Village", Watched)
    exp = visual.export(offline=True, households=HOUSEHOLDS, seed=SEED, start=f"{YEAR}-01", months=MONTHS,
                        end=END, tests=0, domesday=None, horizon=0)
    return seen["v"], exp


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_exporter_hooks_do_not_change_the_world(watched):
    v, _ = watched
    assert v.records, "the run produced no records"
    assert _digest(v) == _digest(_plain_run())


def test_layout_seed_changes_geometry_not_simulation_facts(watched):
    _, exp = watched
    exp = dict(exp, _trade_households=set())
    a, b = atlas_village.build(exp, 1), atlas_village.build(exp, 2)
    houses = [{o["id"]: o["pos"] for o in w["objects"] if o["kind"] == "house"} for w in (a[0], b[0])]
    assert houses[0].keys() == houses[1].keys() and houses[0] != houses[1], "the two layouts must differ"
    assert a[0]["terrain"] != b[0]["terrain"]
    na, nb = _normalised(*a), _normalised(*b)
    for part, x, y in zip(("world", "months", "weeks"), na, nb):
        assert x == y, f"{part}: a simulation fact changed with the layout seed"
    assert sum(len(v) for v in na[2]["activity"].values()) > 0 and na[1]["months"]


def test_boundaries_hold():
    from history_engine.atlas import boundaries
    assert boundaries.check() == []


def _tree(tmp_path, files):
    for rel, text in files.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    for pkg in ("history_engine", "history_engine/atlas", "history_engine/people"):
        (tmp_path / pkg).mkdir(parents=True, exist_ok=True)
        (tmp_path / pkg / "__init__.py").touch()
    (tmp_path / "history_engine/people/visual.py").touch()
    (tmp_path / "history_engine/people/village.py").touch()
    (tmp_path / "atlas_client").mkdir(exist_ok=True)


@pytest.mark.parametrize("files, expect", [
    ({"history_engine/people/a.py": "from history_engine.atlas import layout\n"}, "imports the atlas"),
    ({"history_engine/people/a.py": "def f():\n    import history_engine.atlas.export as E\n"}, "imports the atlas"),
    ({"history_engine/people/a.py": "from ..atlas import village\n"}, "imports the atlas"),
    ({"history_engine/people/a.py": "m = __import__('history_engine.atlas')\n"}, "imports the atlas"),
    ({"history_engine/people/a.py": "import importlib\nm = importlib.import_module(name)\n"}, "dynamic import"),
    ({"history_engine/atlas/x.py": "from ..people import village\n"}, "not a listed feed entry point"),
    ({"history_engine/atlas/x.py": "import history_engine.people.village\n"}, "not a listed feed entry point"),
    ({"atlas_client/ui/deep.gd": 'var d = load("res://database/x.json")\n'}, "outside the feed"),
    ({"atlas_client/ui/deep.gd": "var h = HTTPRequest.new()\n"}, "uses HTTPRequest"),
    ({"atlas_client/main.gd": 'JavaScriptBridge.eval("fetch(1)")\n'}, "JavaScript bridge"),
    ({"atlas_client/main.gd": 'var f = FileAccess.open("user://w.json", FileAccess.WRITE)\n'}, "writes a file"),
])
def test_boundary_check_catches(tmp_path, monkeypatch, files, expect):
    from history_engine.atlas import boundaries
    _tree(tmp_path, files)
    monkeypatch.setattr(boundaries, "ROOT", tmp_path / "history_engine")
    monkeypatch.setattr(boundaries, "CLIENT", tmp_path / "atlas_client")
    problems = boundaries.check()
    assert any(expect in p for p in problems), problems


def test_boundary_check_allows_the_feed(tmp_path, monkeypatch):
    from history_engine.atlas import boundaries
    _tree(tmp_path, {"history_engine/atlas/x.py": "from ..people import visual\nimport json\n",
                     "atlas_client/main.gd": 'var w = load("res://data/world.json")\nvar k = load("res://kit/kit.glb")\n'
                                             'var q = JavaScriptBridge.eval("window.location.search || \'\'")\n'})
    monkeypatch.setattr(boundaries, "ROOT", tmp_path / "history_engine")
    monkeypatch.setattr(boundaries, "CLIENT", tmp_path / "atlas_client")
    assert boundaries.check() == []


# ---- the world feed contract (history_engine/atlas/feed.py) ----

def test_village_export_meets_the_feed_contract(watched):
    from history_engine.atlas import feed
    _, exp = watched
    assert feed.validate(*atlas_village.build(dict(exp, _trade_households=set()), 1)) == []


def test_feed_example_meets_the_contract():
    from pathlib import Path
    from history_engine.atlas import feed
    ex = json.loads((Path(__file__).parents[1] / "docs" / "atlas-feed-example.json").read_text())
    assert feed.validate(ex["world"], ex["months"], ex["weeks"]) == []


def _example():
    from pathlib import Path
    return json.loads((Path(__file__).parents[1] / "docs" / "atlas-feed-example.json").read_text())


@pytest.mark.parametrize("break_it, expect", [
    (lambda e: e["world"]["objects"].append(dict(e["world"]["objects"][1])), "duplicate id"),
    (lambda e: e["world"]["objects"][1].update(provenance="guessed"), "provenance"),
    (lambda e: e["world"]["objects"][3].update(possessor="ashford:h999"), "is not a household"),
    (lambda e: e["world"]["people"][0]["appearance"].update(identity_seed="ashford:h004"), "identity_seed"),
    (lambda e: e["weeks"]["activity"]["0"][0].__setitem__(3, "strip:9999"), "not a world object"),
    (lambda e: e["months"]["months"]["12804"]["records"][0]["causes"].append("because"), "not a reference"),
    (lambda e: e["weeks"]["day_plans"]["0:0"]["gen:ashford:17"][2].update(start=5.0), "overlap"),
    (lambda e: e["weeks"]["day_plans"]["0:0"]["gen:ashford:17"][-1].update(end=25), "0 <= start < end <= 24"),
    (lambda e: e["months"]["months"]["12804"]["state"]["people"]["gen:ashford:17"].update(causes=[]), "event fields"),
    (lambda e: e["weeks"].update(schema="atlas-feed/9"), "unknown schema"),
])
def test_feed_contract_catches(break_it, expect):
    from history_engine.atlas import feed
    e = _example()
    break_it(e)
    problems = feed.validate(e["world"], e["months"], e["weeks"])
    assert any(expect in p for p in problems), problems
