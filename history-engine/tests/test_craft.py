"""Production chains: the smith needs iron (bought) and charcoal (burned from the village's wood), the quality of a
mend follows the smith's skill, and a cold forge leaves ploughshares blunt."""
import copy

from history_engine.people import craft, knowhow
from history_engine.people.village import Village, load_pack

PACK = load_pack("england_1066")


def _run(pack=PACK, end="1078-12", seed=1):
    return Village(pack, seed, 1066, [], end=end, domesday=None).run()


def test_the_village_has_a_smith_with_stock():
    v = Village(PACK, 1, 1066, [], end="1066-02", domesday=None)
    smiths = [p for p in v.people.values() if p.occupation == "smith"]
    assert smiths and knowhow.prof(smiths[0], "smithing") >= 0.5
    assert craft.stock(v, smiths[0].household, "iron") > 0 and craft.stock(v, smiths[0].household, "charcoal") > 0


def test_mending_uses_iron_bought_and_charcoal_burned_from_the_wood():
    v = _run()
    texts = [r.text for r in v.records]
    assert any("ploughshare" in t and " mends " in t for t in texts)
    assert any(t.startswith("Burning charcoal") for t in texts), "the smith never burned charcoal"
    assert any("kg of iron" in t for t in texts), "the smith never bought iron"
    assert not v.audit, "buying iron must keep the grain audit balanced"


def test_a_cold_forge_leaves_the_share_blunt_and_says_why():
    pack = copy.deepcopy(PACK)
    pack["chain"]["smithing"]["start"] = {"iron": 0, "charcoal": 24}
    pack["chain"]["smithing"]["bought"]["iron"]["price_kg"] = 10 ** 6       # no one can pay for iron
    v = _run(pack)
    by = {r.id: r for r in v.records}
    stopped = [r for r in v.records if "cannot mend" in r.text]
    assert stopped and not any(" mends " in r.text and "ploughshare" in r.text for r in v.records)
    cold = [r for r in v.records if "the forge is cold" in r.text]
    assert cold and all(any(c in by and "forge is cold" in by[c].text for c in r.cause) for r in stopped
                        if r.unit > cold[0].unit)


def test_a_poor_smith_makes_rough_mends_that_wear_out_sooner():
    v = _run(end="1074-12")
    good = sum(1 for r in v.records if " mends " in r.text and "ploughshare" in r.text)
    pack = copy.deepcopy(PACK)
    pack["chain"]["smithing"]["quality"] = [0.4, 0.4]                      # every mend is rough
    w = _run(pack, end="1074-12")
    rough = [r for r in w.records if "rough job" in r.text]
    assert rough
    worn = lambda x: sum(1 for r in x.records if "worn and blunt" in r.text)
    assert worn(w) > worn(v), "rough mends should bring shares back to the smithy sooner"
    assert good
