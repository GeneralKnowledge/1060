"""Living atlas: layout ids and labels, determinism, and an exporter that never invents whereabouts."""
import json

import pytest

from history_engine.atlas import COVERAGE, PROVENANCE, generate
from history_engine.atlas.export import export
from history_engine.realm import experiments as E
from history_engine.realm import world as W


def realm(seed=1):
    return W.Realm(W.load(E.RESIST_PACK), seed=seed, weather=E.REGION_WEATHER)


def test_layout_deterministic_and_labelled():
    a, b = generate(realm()), generate(realm())
    assert json.dumps(a) == json.dumps(b)
    for o in a["objects"] + [a["terrain"]]:
        assert o["provenance"] in PROVENANCE and o["coverage"] in COVERAGE, o["id"]
    assert len({o["id"] for o in a["objects"]}) == len(a["objects"])


def test_every_household_and_parcel_has_one_object():
    w = realm()
    lay = generate(w)
    ids = {o["id"] for o in lay["objects"]}
    for hid in w.kinds:
        assert f"bld:{hid}" in ids
    for a in w.assets.values():
        if a.kind == "land":
            assert a.id in ids
    for rid in w.security.routes:
        assert rid in ids


def test_layout_seed_moves_things_but_keeps_ids():
    a, b = generate(realm(), seed=1), generate(realm(), seed=7)
    assert {o["id"] for o in a["objects"] if o["kind"] != "ford"} == {o["id"] for o in b["objects"] if o["kind"] != "ford"}
    pa = {o["id"]: o.get("pos") for o in a["objects"] if o["kind"] == "house"}
    pb = {o["id"]: o.get("pos") for o in b["objects"] if o["kind"] == "house"}
    assert pa.keys() == pb.keys() and pa != pb


def test_woodland_follows_road_wildness():
    lay = generate(realm())
    for o in lay["objects"]:
        if o["kind"] == "road":
            assert abs(o["wood_share"] - o["wild"]) <= 0.1, o


def test_no_castle_only_a_site_and_a_hall():
    lay = generate(realm())
    kinds = {o["kind"] for o in lay["objects"]}
    assert "castle" not in kinds
    site = [o for o in lay["objects"] if o["kind"] == "seat_site"]
    assert site and all(o["coverage"] == "not yet implemented" for o in site)


@pytest.fixture(scope="module")
def exported():
    return export(1, pack=E.RESIST_PACK)[:2]


@pytest.fixture(scope="module")
def living():
    return export(1)


def test_whereabouts_only_from_records(exported):
    world, months = exported
    ids = {r["id"] for m in months["months"].values() for r in m["records"]}
    objs = {o["id"] for o in world["objects"]} | {"away"}
    n = 0
    for m in months["months"].values():
        for person, where, basis, how in m["located"]:
            assert basis in ids and where in objs and how.startswith(("recorded:", "derived:"))
            n += 1
    assert n > 0
    assert any(x["what"].startswith("weekly whereabouts") for x in world["meta"]["missing"])


def test_export_has_events_beliefs_and_states(exported):
    world, months = exported
    kinds = {r["kind"] for m in months["months"].values() for r in m["records"]}
    assert {"raid", "robbed_on_road"} & kinds
    states = [m["state"] for m in months["months"].values() if "state" in m]
    assert any(s["beliefs"] for s in states) and any(s["watches"] for s in states)
    assert all(b["occupancy"] in ("lived in", "empty", "ended") for s in states for b in s["buildings"].values())


def test_living_region_uses_the_simulations_building_ids(living):
    world, months, weeks = living
    w = W.Realm(W.load(E.LIVING_PACK), seed=1, weather=E.REGION_WEATHER)
    ids = {o["id"] for o in world["objects"]}
    assert set(w.liv.buildings) <= ids                  # every simulated building is on the map, under its own id
    assert not [o for o in world["objects"] if o["kind"] == "seat_site"]   # the hall itself is the seat
    assert not any(x["what"].startswith("weekly whereabouts") for x in world["meta"]["missing"])


def test_living_hall_fortified_only_after_its_record(living):
    world, months, weeks = living
    recs = {r["id"]: (int(u), r) for u, m in months["months"].items() for r in m["records"]}
    done = [(u, r) for u, r in recs.values() if r["kind"] == "seat_fortified"]
    for u, m in months["months"].items():
        for bid, st in m.get("state", {}).get("buildings", {}).items():
            if st.get("fortified"):
                assert any(r.get("building") == bid and du < int(u) for du, r in done), (u, bid)
                assert recs[st["last_record"]][0] < int(u)


def test_living_weeks_only_from_records(living):
    world, months, weeks = living
    recs = {r["id"] for m in months["months"].values() for r in m["records"]}
    objs = {o["id"] for o in world["objects"]}
    places = {o["id"] for o in world["objects"] if o["kind"] == "place"}
    assert len(weeks["weeks"]) > 500
    n = 0
    for k, acts in weeks["activity"].items():
        for pid, rid, kind, where, how in acts:
            assert rid in recs and where in objs and "(record)" in how
            n += 1
    assert n > 0
    for pid, res in weeks["residence"].items():
        assert all(place in places for _, place in res)
