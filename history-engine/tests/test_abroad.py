"""What travels beyond the village. Each chain end to end, with its counterfactual:
a name -> spoken of at market -> work brought from outside, and newcomers who already heard it;
a newcomer's past -> someone from their old place -> the neighbours told -> they will not trust him with an errand;
one who left -> met at market -> given news of home -> chooses: home next month, citing the choice, or stays away."""
import copy

import pytest

from history_engine.people import abroad, carrier, mind, resolver
from history_engine.people.village import Record, Village, load_pack, ym

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1070-12", domesday=None).run()


def _heads(v):
    u = v.end
    return [v.head_of(h) for h in sorted(v.houses) if v.head_of(h) and h != v.state["lord_house"]
            and v.houses[h].hh.cls not in ("slave", "lord") and v.head_of(h).present(u) and not v.head_of(h).away]


def _rec(v, who, text="buys grain (test)"):
    return v.add_record(Record("", v.end, "economy", "everyday", f"{who.name} {text}.", who.id, cause=["start"]))


def _sure(v, **kw):
    v.pack = copy.deepcopy(v.pack)
    v.pack["abroad"].update(kw)


def test_a_name_spoken_of_at_market_brings_work_from_outside(base):
    v = copy.deepcopy(base)
    _sure(v, tell_chance=10.0, custom_chance=1.0, meet_leaver=0.0, meet_from_place=0.0)
    u = v.end
    hs = _heads(v)
    smith, teller = hs[0], hs[1]
    smith.occupation = "smith"
    for q in v.living(u):
        for k in list(q.flags):
            if k.startswith("renown:"):
                q.flags.pop(k)
    named = _rec(v, smith, "has a name (test)")
    smith.flags["name:skilled"], smith.flags["name:skilled#rec"] = u, named.id
    v.cons.memory(teller, "good_work", smith.id, named.id, 0.9, "mended my share well")

    other = copy.deepcopy(v)                        # counterfactual: nobody goes to market
    trip = _rec(v, teller)
    abroad.at_market(v, teller, u, trip)
    word = v.records[smith.flags["renown:skilled#rec"]] if isinstance(v.records, dict) else \
        next(r for r in v.records if r.id == smith.flags["renown:skilled#rec"])
    assert "spreads at the market" in word.text and named.id in word.cause and trip.id in word.cause

    before = v.houses[smith.household]["food"]
    abroad.month(v, u)
    work = [r for r in (v.records.values() if isinstance(v.records, dict) else v.records)
            if "brings work to" in r.text and smith.id in r.involved]
    assert work and word.id in work[-1].cause
    assert v.houses[smith.household]["food"] > before

    abroad.month(other, u)                           # the same smith, the same name, but never spoken of outside
    assert not [r for r in (other.records.values() if isinstance(other.records, dict) else other.records)
                if "brings work to" in r.text]

    # a newcomer arriving later has heard it already, and more firmly than the village's own talk
    rec = _rec(v, smith, "sees a tenant come (test)")
    p = resolver.incomer(v, "settler", u, rec, None)
    m = mind.strongest(p, "name_skilled", smith.id)
    assert m is not None and m.record == word.id and m.weight == pytest.approx(v.pack["abroad"]["renown_hears"])


def test_a_newcomers_past_follows_him(base):
    v = copy.deepcopy(base)
    _sure(v, past_chance=1.0, past_kinds=["thief"], know_chance=1.0, tells=100, meet_leaver=0.0,
          meet_from_place=0.0, tell_chance=0.0)
    u = v.end
    hs = _heads(v)
    old = hs[0]                                      # someone who came from the same place, years ago
    v.state.setdefault("origin", {})[old.id] = "Wye"
    v.pack["abroad"]["places"] = ["Wye"]
    v.pack["names"].pop("places", None)
    other = copy.deepcopy(v)
    other.state["origin"].pop(old.id)                # counterfactual: no one here knows where he came from

    rec = _rec(v, old, "sees a newcomer take a holding (test)")
    p = resolver.incomer(v, "tenant", u, rec, None)
    assert p.flags.get("past") == "thief"
    seen = v.records[p.flags["recognised#rec"]] if isinstance(v.records, dict) else \
        next(r for r in v.records if r.id == p.flags["recognised#rec"])
    assert "recognises" in seen.text and "knows him from Wye" in seen.text and rec.id in seen.cause
    told = [h for h in _heads(v) if h.id not in (old.id, p.id)]
    assert mind.reputation(v.pack, old, p.id, "thief")[0] > 0.3
    assert all(mind.reputation(v.pack, h, p.id, "thief")[1].record == seen.id for h in told)

    # he takes up carrying; a neighbour who was told walks rather than trust him with an errand
    def errand(w, newcomer):
        newcomer.sex = "m"
        w.state["carrier"] = newcomer.id
        newcomer.flags["carrier"], newcomer.flags["carrier#rec"] = u, rec.id
        w.houses[newcomer.household].hh.livestock = max(w.houses[newcomer.household].hh.livestock, 2)
        h = next(x for x in _heads(w) if x.id not in (old.id, newcomer.id))
        return carrier.errand(w, h.household, h, u, _rec(w, h), "grain")

    assert errand(v, p) is False
    q = resolver.incomer(other, "tenant", u, _rec(other, old, "sees a newcomer take a holding (test)"), None)
    assert q.flags.get("past") == "thief" and not q.flags.get("recognised")
    assert errand(other, q) is True


def _meet_leaver(base, choice):
    v = copy.deepcopy(base)
    _sure(v, meet_leaver=1.0, meet_from_place=0.0, tell_chance=0.0, found_return=1000.0)
    v.pack["action"] = copy.deepcopy(v.pack["action"])
    v.pack["action"][choice]["base"] = 50.0
    u = v.end
    hs = _heads(v)
    gone = next(q for q in v.living(u) if q.age(u) >= 16 and q.id not in {h.id for h in hs}
                and q.id != v.state.get("lord"))
    for q in v.people.values():
        if q.away == "town":
            q.away = "greenwood_test"
    left = _rec(v, gone, "leaves for the towns (test)")
    gone.away, gone.away_since, gone.flags["left_record"] = "town", u - 24, left.id
    trip = _rec(v, hs[0])
    abroad.at_market(v, hs[0], u, trip)
    met = next(r for r in v.records if r.id == gone.flags["recognised#rec"])
    assert "recognises" in met.text and "news of home" in met.text and trip.id in met.cause and left.id in met.cause
    dec = next(r for r in v.records if r.id == gone.flags["news_choice#rec"])
    assert dec.situation == "news_of_home" and dec.action == choice and met.id in dec.cause
    return v, gone, met, dec


def test_one_who_left_is_met_at_market_and_chooses_to_come_home(base):
    v, gone, met, dec = _meet_leaver(base, "go_home")
    v.returns(v.end + 1)                                  # home the month after, whatever the season
    assert gone.away is None
    home = next(r for r in v.records if r.id == gone.flags["returned#rec"])
    assert dec.id in home.cause and gone.flags["left_record"] in home.cause


def test_one_who_chooses_to_stay_away_is_not_drawn_back_by_the_news(base):
    v, gone, met, dec = _meet_leaver(base, "stay_away")
    v.pack["returns"] = dict(v.pack["returns"], per_year=0.0)   # only the news could bring him now
    v.returns(v.end + 1)
    april = v.end + (4 - ym(v.end)[1]) % 12 or v.end + 12
    v.returns(april)
    assert gone.away == "town"
