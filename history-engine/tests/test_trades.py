"""Livelihoods from a trade: an apprentice who can now work alone is kept on as a paid hand, or let go to find
his own living. A hand takes a share of each fee, which feeds his household; one let go decides for himself
whether to take the trade elsewhere."""
import copy

import pytest

from history_engine.people import knowhow, resolver
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1072-12", domesday=None).run()


def _stage(base):
    """A working smith and a youth of another household, apprenticed to him and now skilled enough."""
    v = copy.deepcopy(base)
    u = v.end
    smith = next(p for p in sorted(v.people.values(), key=lambda q: q.id) if p.occupation == "smith" and p.present(u))
    youth = next(p for p in sorted(v.people.values(), key=lambda q: q.id) if p.present(u) and not p.away and 16 <= p.age(u) <= 25
                 and p.household != smith.household and p.occupation not in ("slave", "smith"))
    rec = v.add_record(Record("", u - 48, "decision", "work", "apprenticed (test)", smith.id, youth.id, ["start"]))
    knowhow.give(youth, "smithing", 0.55, smith.id, u - 48, rec.id)
    youth.flags["apprentice_of:smithing"] = smith.id
    for m in ("iron", "charcoal"):
        v.houses[smith.household].extra[m] = 50.0
    return v, smith, youth


def _decide(v, smith, youth, only):
    sit = v.work._situation("journeyman", smith, youth, [youth.techniques["smithing"]["record"]])
    sit.options = [o for o in sit.options if o["id"] == only]
    v.state["tech_teaching"] = "smithing"
    rec = resolver.resolve(v, sit, v.end)
    v.state.pop("tech_teaching", None)
    return rec


def test_the_master_decides_at_martinmas(base):
    v, smith, youth = _stage(base)
    n = len(v.records)
    knowhow._journeyman(v, "smithing", knowhow.specs(v)["smithing"], v.end)
    made = [r for r in v.records[n:] if r.situation == "journeyman"]
    assert len(made) == 1 and made[0].actor == smith.id and made[0].target == youth.id
    assert youth.techniques["smithing"]["record"] in made[0].cause      # rests on the skill he gained


def test_a_hand_kept_on_takes_a_share_of_each_fee(base):
    v, smith, youth = _stage(base)
    kept = _decide(v, smith, youth, "keep_on_hand")
    assert "is taken on as a hand" in kept.text and youth.flags["hand_of:smithing#rec"] == kept.id
    client = next(p for p in sorted(v.people.values(), key=lambda q: q.id) if p.present(v.end) and p.age(v.end) >= 20
                  and p.household not in (smith.household, youth.household) and v.houses[p.household]["food"] > 6)
    worn = v.add_record(Record("", v.end, "economy", "work", "the share is worn (test)", client.id, cause=["start"]))
    v.cons.open("tools_worn", client.household, worn.id, "worn (test)")
    store = v.houses[youth.household].hh.store_kg
    v.work._smithy(v.end, smith, [{"smithy": [client.id]}])
    mend = next(r for r in reversed(v.records) if " mends " in r.text)
    assert youth.name in mend.text and "share of the fee" in mend.text
    assert v.houses[youth.household].hh.store_kg > store
    assert any(e.get("kind") == "transfer" and e.get("record") == mend.id and e.get("to") == youth.household
               for e in v.econ.log)


def test_a_hand_let_go_decides_his_own_living(base):
    v, smith, youth = _stage(base)
    v.p["choice_noise"] = 0.0
    go = _decide(v, smith, youth, "let_hand_go")
    assert go.response in ("take_trade_elsewhere", "stay_on_the_land") and youth.flags.get("let_go")
    assert (youth.away == "town") == (go.response == "take_trade_elsewhere")
    # the same youth kept on is not let go: two different lives from one choice of the master's
    v2, smith2, youth2 = _stage(base)
    _decide(v2, smith2, youth2, "keep_on_hand")
    assert not youth2.flags.get("let_go") and not youth2.away
