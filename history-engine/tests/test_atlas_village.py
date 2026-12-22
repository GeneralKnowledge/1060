"""The one-village atlas export (visual slice): every drawn thing is labelled, land matches the simulation,
and nobody is placed where the simulation did not put them."""
import json
import math
import os

import pytest

from history_engine.atlas import village


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("village")
    summary = village.write(str(d), seed=1, year=1067, months=12, households=12)
    docs = {n: json.load(open(os.path.join(d, n + ".json"))) for n in ("world", "months", "weeks")}
    return summary, docs


def test_every_object_labelled(out):
    _, d = out
    labels = d["world"]["labels"]
    for o in d["world"]["objects"]:
        assert o["provenance"] in labels["provenance"], o["id"]
        assert o["coverage"] in labels["coverage"], o["id"]
        assert o.get("coverage_note"), o["id"]


def test_strip_acres_match_simulated_land(out):
    _, d = out
    held = {}
    for o in d["world"]["objects"]:
        if o["kind"] == "parcel" and o["provenance"] == "simulated" and "appears" not in o:
            held[o["possessor"]] = held.get(o["possessor"], 0.0) + o["acres"]
    first = d["months"]["months"][min(d["months"]["months"], key=int)]["state"]["buildings"]
    for h in d["world"]["households"]:
        land = first.get(f"bld:{h['id']}", {}).get("land", 0)
        if h["class"] != "lord" and land > 0:
            assert math.isclose(held.get(h["id"], 0.0), land, abs_tol=0.1), h["id"]
    assert held


def test_one_house_per_household_and_church(out):
    _, d = out
    ids = {o["id"] for o in d["world"]["objects"]}
    assert "bld:church" in ids and "bld:mill" in ids
    for h in d["world"]["households"]:
        assert f"bld:{h['id']}" in ids


def test_week_places_are_objects_and_people_known(out):
    _, d = out
    ids = {o["id"] for o in d["world"]["objects"]}
    people = {p["id"] for p in d["world"]["people"]}
    acts = d["weeks"]["activity"]
    assert sum(len(a) for a in acts.values()) > 0
    for k, rows in acts.items():
        for pid, rec, act, obj, note in rows:
            assert pid in people and obj in ids and rec.startswith("wk:") and note


def test_layout_repeats(out, tmp_path):
    _, d = out
    village.write(str(tmp_path), seed=1, year=1067, months=12, households=12)
    again = json.load(open(tmp_path / "world.json"))
    assert again["objects"] == d["world"]["objects"]
