"""Crime and violence: blows, witnesses, kin who take up a grievance, beasts stolen and sold, killings, and the
hundred court that hears witnesses and takes wergild or outlaws. Every choice reads only what the chooser saw,
heard or remembers; the simulation resolves what really happened."""
from history_engine.people import resolver, violence
from history_engine.people.village import Record, Village, load_pack

PACK = load_pack("england_1066")


def _v(seed=1):
    v = Village(PACK, seed, 1066, [], end="1066-12", domesday=None)
    v.run()
    return v


def _two(v, other_household=True):
    ps = sorted((p for p in v.people.values() if p.alive(v.now) and p.present(v.now) and 20 <= p.age(v.now) <= 45
                 and p.sex == "m"), key=lambda p: p.id)
    a = ps[0]
    t = next(p for p in ps[1:] if (p.household != a.household) == other_household)
    return a, t


def _rec(v, text, a, t):
    return v.add_record(Record("", v.now, "life", "conflict", text, a.id, t.id, ["start"], involved=[a.id, t.id]))


def test_a_blow_leaves_a_grievance_kin_who_share_it_and_witnesses():
    v = _v()
    a, t = _two(v)
    for q in v.people.values():                 # make sure someone was about
        if q.id not in (a.id, t.id) and q.present(v.now) and q.age(v.now) >= 14:
            v.work.met[a.id].add(q.id)
    v.pack = dict(v.pack, violence=dict(v.pack["violence"], see_chance=1.0, kill_chance=0.0))
    rec = _rec(v, f"{a.name} goes for {t.name}.", a, t)
    violence.brawl(v, a, t, rec)
    assert any(m.kind == "grievance" and m.about == a.id for m in t.memories)
    assert t.flags.get("assaulted") and a.secrets.get("assault", {}).get("with") == t.id
    kin = violence.kin(v, t)
    assert all(any(m.kind == "grievance" and m.about == a.id for m in k.memories) for k in kin if k.id != a.id)
    seen = [q for q in v.people.values() if any(m.kind == "saw_violence" and m.about == a.id for m in q.memories)]
    assert seen and "saw it" in rec.text


def test_the_court_hears_witnesses_and_the_dead_mans_price_is_paid_or_the_killer_outlawed():
    v = _v()
    a, t = _two(v)
    kin = violence.kin(v, t)
    accuser = kin[0] if kin else None
    assert accuser is not None
    v.pack = dict(v.pack, violence=dict(v.pack["violence"], see_chance=1.0))
    for q in v.people.values():
        if q.id not in (a.id, t.id) and q.present(v.now) and q.age(v.now) >= 14:
            v.work.met[a.id].add(q.id)
    rec = _rec(v, f"{a.name} lies in wait for {t.name}.", a, t)
    v.pack["violence"]["ambush_fails"] = 0.0
    violence.ambush(v, a, t, rec)
    assert not t.alive(v.now) and a.secrets["murder"]["with"] == t.id
    assert accuser.flags.get("kin_killed")
    court = _rec(v, f"{accuser.name} accuses {a.name} of the killing.", accuser, a)
    v.pack["court"] = dict(v.pack["court"], guilty=1.0, witness=0.5)
    resolver.moot(v, accuser, a, "murder", v.now, court)
    assert "what they saw" in court.text                     # the witnesses speak
    assert "guilty, convicted with chance 95%" in court.outcome  # the court can still get it wrong
    # the judgment is its own record, and it depends on the accusation that brought the case
    assert any(r.cause == [court.id] and "gives judgment" in r.text for r in v.records)
    # found guilty: the dead man's price, or outlawry if it cannot be paid
    crime = v.pack["court"]["crime"]["murder"]
    verdict = _rec(v, "verdict", accuser, a)
    resolver._wergild(v, accuser, a, crime, verdict, v.now, v.pack["court"])
    assert "wergild" in verdict.text and a.flags.get("violent")
    assert ("outlawed" in verdict.text) == (a.away == "greenwood")


def test_a_stolen_beast_is_sold_and_the_owner_finds_it_gone():
    v = _v()
    a, t = _two(v)
    h = v.houses[t.household]
    h.hh.livestock = max(2.0, h.hh.livestock)
    n0, g0 = h["animals"], v.econ.household(a.household).goods_kg
    rec = _rec(v, f"{a.name} goes by night to {t.name}'s fold.", a, t)
    violence.beast_theft(v, a, t, rec)
    assert h["animals"] == n0 - 1
    assert v.econ.household(a.household).goods_kg > g0
    assert t.flags.get("robbed") and a.secrets["theft"]["with"] == t.id


def test_violence_happens_in_a_long_run_and_every_choice_names_its_reasons():
    hits = {}
    for seed in (1, 2):
        v = Village(PACK, seed, 1066, [], end="1100-12", domesday=None).run()
        for r in v.records:
            if "come to blows" in r.text:
                hits.setdefault("blows", []).append(r)
            if r.situation in ("covet_beast", "assaulted", "blood_debt"):
                hits.setdefault(r.situation, []).append(r)
    assert hits.get("blows"), "no quarrel ever came to blows"
    assert hits.get("covet_beast")
    for rs in hits.values():
        for r in rs:
            assert r.cause, r.text
