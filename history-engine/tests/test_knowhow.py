"""Carried know-how: the village can do only what its people can, and a technique moves only through people.

The lost-miller test: the village loses everyone who can work the mill. The mill stands idle and households grind
by hand. Then three counterfactuals: no newcomer ever comes; a newcomer comes but nobody learns from him; the old
miller had trained an apprentice before he died."""
import copy

import pytest

from history_engine.people import knowhow
from history_engine.people.village import Record, Village, load_pack, unit

PACK = load_pack("england_1066")
LOSS = unit(1070, 2)


def _run(pack, end="1095-12", kill_apprentices=True, seed=1):
    """Run with every holder of milling dying in February 1070 (and their apprentices, unless kept)."""
    v = Village(pack, seed, 1066, [], end=end, domesday=None)
    base = v.accidents

    def accidents(u):
        if u == LOSS:
            for p in sorted(v.people.values(), key=lambda q: q.id):
                if not p.alive(u) or knowhow.prof(p, "milling") <= 0:
                    continue
                if not kill_apprentices and p.flags.get("apprentice_of:milling"):
                    continue
                rec = v.add_record(Record("", u, "life", "health", f"{p.name} dies of a fever (test).", p.id, None, ["start"]))
                v.die(p, u, "of a fever (test)", rec)
        base(u)
    v.accidents = accidents
    return v.run()


def _milling_years(v, y0=1070, y1=1095):
    return sum(1 for y in range(y0, y1 + 1) if knowhow.holders(v, "milling", unit(y, 6)))


def _idle(v):
    return [r for r in v.records if r.technique == "milling" and "stands idle" in r.text]


@pytest.fixture(scope="module")
def lost():
    return _run(PACK)


def test_founders_who_follow_a_trade_carry_it():
    v = Village(PACK, 1, 1066, [], end="1060-02", domesday=None)
    millers = [p for p in v.people.values() if p.occupation == "miller"]
    assert millers and all(knowhow.prof(p, "milling") >= 0.5 for p in millers)
    assert all(p.techniques["milling"]["learned_from"] == "start" for p in millers)


def test_losing_the_last_miller_stops_the_mill(lost):
    idle = _idle(lost)
    assert idle and idle[0].unit >= LOSS
    assert any("died" in r.text for r in idle)              # the idle mill goes back to the death that caused it
    by = {r.id: r for r in lost.records}
    assert any(c in by and "dies" in by[c].text for r in idle for c in r.cause)
    ground = [r for r in lost.records if "grinds at the mill" in r.text and LOSS <= r.unit < idle[0].unit + 1]
    assert not ground


def test_a_newcomer_brings_it_back(lost):
    came = [r for r in lost.records if r.technique == "milling" and "comes to the village" in r.text]
    assert came, "no miller ever came"
    assert any("grinds at the mill" in r.text and r.unit > came[0].unit for r in lost.records)
    newcomer = next(p for p in lost.people.values() if p.techniques.get("milling", {}).get("learned_from") == "elsewhere")
    assert newcomer.incomer


def test_without_a_newcomer_the_village_stays_without_milling(lost):
    pack = copy.deepcopy(PACK)
    pack["technique"]["milling"]["newcomer"] = ""
    v = _run(pack)
    assert _milling_years(v) < _milling_years(lost)
    assert not [r for r in v.records if "comes to the village" in r.text and r.technique == "milling"]
    hand = sum(v.state.get("hand_grinding", {}).values())
    assert hand > sum(lost.state.get("hand_grinding", {}).values())


def test_if_nobody_learns_the_skill_leaves_with_the_newcomer(lost):
    pack = copy.deepcopy(PACK)
    pack["action"]["teach_trade"]["base"] = -9.0           # no master ever offers to teach
    pack["technique"]["milling"]["watch_chance"] = 0.0
    pack["technique"]["milling"]["moves_on"] = 0.5
    v = _run(pack, end="1100-12")
    learned = [p for p in v.people.values() if p.techniques.get("milling", {}).get("learned_from") not in
               (None, "start", "elsewhere")]
    assert not learned
    gone = [r for r in v.records if r.technique == "milling" and "stands idle" in r.text]
    assert len(gone) >= 2 or _milling_years(v, 1070, 1100) < _milling_years(lost, 1070, 1095) + 5


def test_a_trained_apprentice_keeps_the_mill_going(lost):
    v = _run(PACK, kill_apprentices=False)
    kept = [p for p in v.people.values() if p.flags.get("apprentice_of:milling") and p.alive(LOSS)]
    if not kept:
        pytest.skip("no apprentice was in training in 1070 in this seed")
    assert _milling_years(v) >= _milling_years(lost)


def test_every_rule_table_says_where_its_numbers_come_from():
    """The world's rules keep real evidence apart from our own modelling choices and invented rules."""
    from history_engine.people import resolver
    assert resolver.provenance_gaps(PACK) == []
    bad = copy.deepcopy(PACK)
    del bad["provenance"]["court"]
    assert any("[court]" in x for x in resolver.provenance_gaps(bad))
