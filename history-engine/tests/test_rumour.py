"""What someone has heard changes how they treat the man it is about, in everyday company and not only when he
asks for something: told he is a thief, they confide in him less, keep their own counsel, and stand apart from
him at work. The choice cites what they heard."""
import copy

import pytest

from history_engine.people import mind, resolver
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


@pytest.fixture(scope="module")
def base():
    return Village(PACK, 1, 1066, [], end="1068-12", domesday=None).run()


def _pairs(v, k=6):
    u = v.end
    ad = [p for p in sorted(v.people.values(), key=lambda q: q.id) if p.present(u) and not p.away and p.age(u) >= 16]
    return [(ad[i], ad[i + 1]) for i in range(0, min(2 * k, len(ad) - 1), 2)
            if ad[i].household != ad[i + 1].household][:k]


def _told(v, hearer, about):
    rec = v.add_record(Record("", v.end, "news", "relationships", f"{hearer.name} is told that {about.name} is a thief "
                              "(test).", hearer.id, about.id, ["start"]))
    v.cons.memory(hearer, "heard_thief", about.id, rec.id, 0.8, f"told {about.name} is a thief")
    return rec


def test_told_he_is_a_thief_they_keep_their_counsel(base):
    conf, cited = {0: 0, 1: 0}, 0
    for (h, s), told, i in [(pr, t, i) for pr in _pairs(base) for t in (0, 1) for i in range(6)]:
        w = copy.deepcopy(base)
        a, t = w.people[h.id], w.people[s.id]
        tale = _told(w, a, t) if told else None
        sit = w.work._situation("companionship", a, t, [])
        rec = resolver.resolve(w, sit, w.end + i)
        conf[told] += rec.action == "confide"
        if tale and rec.action == "keep_distance":
            cited += tale.id in rec.cause
    assert conf[0] > conf[1], conf
    assert cited > 0


def test_and_stand_apart_from_him_at_work(base):
    for h, s in _pairs(base, 3):
        w = copy.deepcopy(base)
        before = w.work._bond(h.id, s.id)
        _told(w, w.people[h.id], w.people[s.id])
        assert w.work._bond(h.id, s.id) < before
        assert mind.reputation(w.pack, w.people[h.id], s.id, "thief")[0] > 0
