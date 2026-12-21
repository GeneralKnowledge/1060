"""The countryside as working places: wood for the hearth, foraging, fishing and the lord's game, with stocks that
people use up and that grow back, a cold hearth that kills the weak, and poachers caught and judged."""
import copy

from history_engine.people import land
from history_engine.people.village import Village, load_pack, unit

PACK = load_pack("england_1066")


def _run(pack=PACK, end="1080-12", seed=1):
    return Village(pack, seed, 1066, [], end=end, domesday=None).run()


def test_stocks_start_full_and_are_used():
    v = Village(PACK, 1, 1066, [], end="1066-12", domesday=None)
    for rid, s in land.specs(v).items():
        assert v.state[f"stock:{rid}"] == float(s["stock"])
    v.run()
    assert any(v.state[f"stock:{rid}"] < float(s["stock"]) for rid, s in land.specs(v).items())


def test_gathering_feeds_households_and_cites_its_record():
    v = _run(end="1070-12")
    recs = {r.id: r for r in v.records}
    gathered = [e for e in v.econ.log if e.get("kind") == "village" and e.get("what") == "food"
                and recs.get(e.get("record")) and recs[e["record"]].text.startswith(("Foraging", "Fishing"))]
    assert gathered, "foraging or fishing never fed a household"
    assert all(e["kg"] > 0 for e in gathered)


def test_wood_keeps_the_hearth_and_none_means_cold():
    v = _run(end="1075-12")
    texts = [r.text for r in v.records]
    assert any(t.startswith("Gathering wood for the fire") for t in texts)
    # without the wood, households sit in the cold and the very young and old die of it
    pack = copy.deepcopy(PACK)
    pack["resource"]["wood"]["stock"] = 1          # a wood with nothing in it
    pack["resource"]["wood"]["regrow"] = 0.0
    w = _run(pack, end="1075-12")
    cold = [r for r in w.records if "sits in the cold" in r.text]
    assert cold
    deaths = [r for r in w.records if "dies of the cold" in r.text]
    assert len(deaths) > len([r for r in v.records if "dies of the cold" in r.text])   # a hearth that never warms
    ids = {r.id for r in cold}
    assert all(set(r.cause) & ids for r in deaths), "a death of cold must cite the cold hearth"


def test_a_stock_worked_thin_yields_less_and_grows_back():
    v = Village(PACK, 1, 1066, [], end="1066-12", domesday=None)
    s = land.specs(v)["fish"]
    v.state["stock:fish"] = 0.1 * s["stock"]
    assert land.available(v, "fish") < s["thin_below"]
    land.regrow(v, unit(1067, 3))
    assert v.state["stock:fish"] > 0.1 * s["stock"]
    assert any("fished out" in r.text for r in v.records)


def test_poachers_are_caught_and_judged_by_what_the_lord_saw():
    v = _run(end="1085-12")
    caught = [r for r in v.records if r.situation == "caught_poaching"]
    assert caught, "no poacher was ever caught"
    taking = {r.id for r in v.records if r.text.startswith("Taking the lord's game")}
    assert all(set(r.cause) & taking for r in caught), "judgement must cite the poaching it saw"
    assert {r.action for r in caught} - {None}


def test_no_wood_no_gathering():
    pack = copy.deepcopy(PACK)
    pack["population"]["has_woodland"] = False
    v = _run(pack, end="1068-12")
    assert "stock:wood" not in v.state and "stock:game" not in v.state
    assert not any(r.text.startswith(("Gathering wood", "Taking the lord's game")) for r in v.records)
