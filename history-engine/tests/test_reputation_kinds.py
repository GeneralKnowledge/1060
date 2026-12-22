"""Reputation kinds beyond wrongdoing: a good hand, a poor hand, as good as their word, well off, devout. Each is
the observer's own view, from what they saw (a mend done for them, a debt paid back to them, a full barn, someone
at prayer) or heard, and each changes what others offer: who is learned from, lent to, married, asked for help."""
from history_engine.people import mind
from history_engine.people.village import Ctx, Village, load_pack

PACK = load_pack("england_1066")


def _score(v, actor, other, action, response):
    """The appeal of one response to `other`'s request, from actor's point of view (no chance term)."""
    opt = next(r for r in PACK["action"][action]["response"] if r["id"] == response) | {"id": response}
    _, considered, _ = mind.decide(v, actor, [opt], Ctx(v, v.now, actor, other), ("test",))
    return considered[0][1]


def _pair(v):
    ps = sorted((p for p in v.people.values() if p.age(v.start) >= 25), key=lambda p: p.id)
    return ps[0], ps[1]


def test_views_come_from_what_each_person_saw():
    v = Village(PACK, 1, 1066, [], end="1085-12", domesday=None).run()
    kinds = {m.kind for p in v.people.values() for m in p.memories}
    for k in ("good_work", "kept_word", "saw_plenty", "saw_at_prayer"):
        assert k in kinds, f"no one ever saw anything that makes a {k} memory"
    # each view belongs to its holder: two people can think differently of the same smith
    smith = next(p for p in v.people.values() if p.occupation == "smith")
    views = {mind.reputation(PACK, p, smith.id, "skilled")[0] for p in v.people.values() if p.id != smith.id}
    assert len(views) > 1


def test_a_debt_paid_back_makes_the_lender_readier_next_time():
    v = Village(PACK, 1, 1066, [], end="1060-02", domesday=None)
    lender, borrower = _pair(v)
    before = _score(v, lender, borrower, "borrow", "lend")
    v.cons.memory(lender, "kept_word", borrower.id, "test", 0.8, "paid back")
    assert Ctx(v, v.now, lender, borrower).num("rep.reliable") > 0
    assert _score(v, lender, borrower, "borrow", "lend") > before


def test_a_good_hand_is_learned_from_and_a_poor_one_avoided():
    v = Village(PACK, 1, 1066, [], end="1060-02", domesday=None)
    youth, master = _pair(v)
    base = _score(v, youth, master, "teach_trade", "learn_from")
    v.cons.memory(youth, "good_work", master.id, "test", 0.8, "good work")
    good = _score(v, youth, master, "teach_trade", "learn_from")
    youth.memories = [m for m in youth.memories if m.kind != "good_work"]
    v.cons.memory(youth, "poor_work", master.id, "test", 0.8, "botched")
    poor = _score(v, youth, master, "teach_trade", "learn_from")
    assert good > base > poor


def test_a_suitor_believed_well_off_is_more_welcome_without_reading_his_land():
    v = Village(PACK, 1, 1066, [], end="1060-02", domesday=None)
    her, him = _pair(v)
    base = _score(v, her, him, "court", "accept")
    v.cons.memory(her, "heard_well_off", him.id, "test", 0.8, "they say he is well off")
    assert _score(v, her, him, "court", "accept") > base
    accept = next(r for r in PACK["action"]["court"]["response"] if r["id"] == "accept")
    assert not any(k.startswith("th.") for k in accept["appeal"]), "the decision must not read the suitor's holding"


def test_smiths_mends_leave_clients_with_a_view_of_his_work():
    v = Village(PACK, 2, 1066, [], end="1080-12", domesday=None).run()
    mends = [r for r in v.records if " mends " in r.text and "ploughshare" in r.text]
    assert mends
    seen = [m for p in v.people.values() for m in p.memories if m.kind in ("good_work", "poor_work")]
    # a view of someone's work rests on work seen: a mend for oneself, or the skill they grew, seen at work beside
    # them (Village.notice); never on nothing
    grown = {t["record"] for p in v.people.values() for t in p.techniques.values()}   # how each came by a skill
    grown |= {r.id for r in v.records if getattr(r, "technique", None)}              # and earlier, before it rusted
    assert {m.record for m in seen} <= {r.id for r in mends} | grown | {"start"}
    assert any(m.record in {r.id for r in mends} for m in seen)
