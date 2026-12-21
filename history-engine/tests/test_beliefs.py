"""People act on what they believe, not on what is true: suspicion from what was seen, word about people that
changes as it is passed on, false accusations, and views that outlast the facts."""
import pytest

from history_engine.people import mind
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def runs():
    return [Village(PACK, s, 1066, [], end="1100-12", domesday=None).run() for s in (1, 2, 3)]


def _guilty(v, thief_id, victim_id):
    t = v.people[thief_id]
    return any(name == "theft" and s.get("with") == victim_id for name, s in t.secrets.items()) or \
        v.people[thief_id].flags.get("thief")


def test_suspicion_rests_on_what_was_seen_and_can_be_wrong(runs):
    """The robbed suspect whoever their people saw about; sometimes that is an innocent neighbour."""
    robbed = [(v, r) for v in runs for r in v.records if r.situation == "robbed"]
    assert robbed
    innocent = [(v, r) for v, r in robbed if not _guilty(v, r.target, r.actor)]
    assert innocent, "nobody is ever wrongly suspected"


def test_neighbours_can_think_differently_of_the_same_man(runs):
    found = 0
    for v in runs:
        for r in v.people.values():
            views = [mind.reputation(v.pack, p, r.id, "thief")[0] for p in v.people.values() if p.id != r.id]
            if any(x >= 0.3 for x in views) and any(x == 0 for x in views):
                found += 1
    assert found


def test_word_about_people_spreads_and_grows(runs):
    told = [r for v in runs for r in v.records if " tells " in r.text]
    assert told
    assert any("makes more of it" in r.text for r in told)
    for v in runs:                            # what is passed on is a memory the listener's choices can read
        heard = [m for p in v.people.values() for m in p.memories if m.kind.startswith("heard_")]
        assert heard


def _judgment(v, r):
    """The accusation, the court's hearing of it (citing the accusation) and its sentence or clearing (citing
    the hearing)."""
    hearing = {x.id for x in v.records if r.id in x.cause and "gives judgment" in x.text}
    return {r.id} | hearing | {x.id for x in v.records if hearing & set(x.cause)}


def test_false_accusation_marks_a_life(runs):
    cases = [(v, r) for v in runs for r in v.records if r.action == "accuse_at_court" and "innocent" in r.outcome]
    assert cases, "no innocent man was ever accused"
    for v, r in cases:
        t = v.people[r.target]
        if not t.alive(r.unit + 1):
            continue
        court = _judgment(v, r)
        assert any(m.record in court for m in t.memories) or len(t.memories) >= 40     # remembers it (cap aside)


def test_suspicion_outlasts_an_acquittal(runs):
    cleared = [(v, r) for v in runs for r in v.records if r.action == "accuse_at_court" and r.outcome.endswith("no")]
    assert cleared
    for v, r in cleared:                 # the judgment that cleared him left the accuser still suspecting him
        court = _judgment(v, r)
        assert any(e["kind"] == "memory" and e["what"] == "suspects" and e["person"] == r.actor
                   and e["about"] == r.target and e["record"] in court for e in v.cons.ledger)
    # and the suspicion is still held a year later (memory fades; it is not wiped by the verdict)
    import copy
    from history_engine.people import resolver
    v = copy.deepcopy(runs[0])
    u = v.end
    a, t = [p for p in sorted(v.people.values(), key=lambda q: q.id) if p.present(u) and p.age(u) >= 20][:2]
    v.pack = dict(v.pack, court=dict(v.pack["court"], guilty=0.0, innocent=0.0, standing=0.0, witness=0.0, oath=0.0))
    rec = v.add_record(Record("", u, "decision", "conflict", "accuses (test)", a.id, t.id, ["start"]))
    resolver.moot(v, a, t, "theft", u, rec)
    assert rec.outcome.endswith("no")
    for _ in range(12):
        mind.fade(a)
    assert mind.recall(a, "suspects", t.id) > 0.2, "the accuser forgot the suspicion soon after the court cleared the man"


def test_an_affair_is_suspected_only_through_its_signs():
    """With no signs to see, no one ever suspects or gossips, however many affairs there are: the suspicion and
    gossip situations read what people saw, never the secret itself."""
    import copy
    pack = copy.deepcopy(PACK)
    pack["signs"] = {k: 0.0 for k in pack["signs"]} | {"fond": 1.0}
    for s in (1, 2, 3):
        v = Village(pack, s, 1066, [], end="1100-12", domesday=None).run()
        assert not [r for r in v.records if r.situation in ("suspicion", "gossip")]


def test_a_false_sign_can_bring_an_innocent_to_be_confronted(runs):
    """Signs are seen where there is nothing; the one confronted answers from their own truth."""
    rs = [r for v in runs for r in v.records if r.situation == "suspicion" and r.action == "confront"]
    assert any(r.response == "protest" for r in rs), "nobody innocent is ever suspected"


def test_friends_swear_at_the_court(runs):
    """Oath-helpers: neighbours bound to the accused (or the accuser) by liking, kin or friendship swear for them,
    and the one they stood by remembers it."""
    sworn = [(v, r) for v in runs for r in v.records if r.action == "accuse_at_court" and " swear" in r.text]
    assert sworn
    names = {p.id for v, r in sworn for p in v.people.values() if p.name + " swear" in r.text or p.name + "," in r.text}
    assert any(m.kind == "gratitude" and m.about in names
               for v, r in sworn for pid in (r.actor, r.target) for m in v.people[pid].memories)
