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


def _digest(v) -> str:
    h = hashlib.sha256()
    for r in v.records:
        h.update(json.dumps([r.id, r.unit, r.kind, r.category, r.text, r.actor, r.target, list(r.cause)]).encode())
    for e in v.cons.ledger:
        h.update(json.dumps({k: x for k, x in sorted(e.items()) if isinstance(x, (str, int, float, bool)) or x is None},
                            sort_keys=True, default=str).encode())
    return h.hexdigest()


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


def test_layout_seed_changes_positions_not_events(watched):
    _, exp = watched
    exp = dict(exp, _trade_households=set())
    w1, m1, k1 = atlas_village.build(exp, 1)
    w2, m2, k2 = atlas_village.build(exp, 2)
    assert m1["months"] == m2["months"]                         # records and state, month by month
    for k in k1["activity"]:                                    # who did what each week; only the spot may move
        assert [a[:3] for a in k1["activity"][k]] == [a[:3] for a in k2["activity"][k]]
    assert k1["gone"] == k2["gone"] and k1["residence"] == k2["residence"]
    assert [p["id"] for p in w1["people"]] == [p["id"] for p in w2["people"]]


def test_boundaries_hold():
    from history_engine.atlas import boundaries
    assert boundaries.check() == []
