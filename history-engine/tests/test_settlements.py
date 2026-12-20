import json

from history_engine.settlements import Economy, PARAMS, GOOD_WHEN_HIGH, build_settlement, from_domesday, param, typical_village


def village(seed=1, pick="typical"):
    e = Economy(seed=seed, pick=pick)
    s = e.add(typical_village("v1", "Testham", 25))
    return e, s


def test_every_param_has_range_basis_and_direction():
    for name, ((lo, mid, hi), what, basis) in PARAMS.items():
        assert lo <= mid <= hi and what and basis
        assert name in GOOD_WHEN_HIGH
    assert param("yield_kg_per_acre", "lean") < param("yield_kg_per_acre", "easy")
    assert param("grain_need_kg_per_person", "lean") > param("grain_need_kg_per_person", "easy")


def test_village_is_not_artificially_prosperous():
    e, s = village()
    sig = e.step_harvest(1066)
    short = {e.household(x["household"]).cls for x in sig if x["kind"] == "shortage"}
    assert {"bordar", "cottar"} <= short                   # smallholders are short even in a normal year
    for pick in ("lean", "easy"):
        e2, _ = village(pick=pick)
        assert e2.step_harvest(1066)
    lean = sum(x["kind"] == "shortage" for x in village(pick="lean")[0].step_harvest(1066))
    easy = sum(x["kind"] == "shortage" for x in village(pick="easy")[0].step_harvest(1066))
    assert lean > len([x for x in sig if x["kind"] == "shortage"]) > easy


def test_signals_have_stable_ids_and_causes():
    a, _ = village()
    b, _ = village()
    sa, sb = a.step_harvest(1067), b.step_harvest(1067)
    assert [x["id"] for x in sa] == [x["id"] for x in sb]
    assert len({x["id"] for x in sa}) == len(sa)
    for x in sa:
        assert x["causes"] and all(c["id"] and c["text"] for c in x["causes"])
        assert x["causes"][0]["id"] == "fact:harvest:england:1067"


def test_weather_shared_across_timelines_by_world_seed():
    a, b, c = Economy(seed=7), Economy(seed=7), Economy(seed=8)
    years = range(1000, 1100)
    qa = [a.harvest_quality(y, "england")["quality"] for y in years]
    assert qa == [b.harvest_quality(y, "england")["quality"] for y in years]
    assert qa != [c.harvest_quality(y, "england")["quality"] for y in years]
    assert {"failure", "poor", "normal", "good"} <= set(qa)
    d = Economy(seed=7, weather={(1066, "england"): "failure"})
    assert d.harvest_quality(1066, "england")["how"] == "given"


def test_debt_chain_lend_due_repay():
    e, s = village()
    e.step_harvest(1066)
    poor = next(h for h in s.households if h.cls == "bordar")
    rich = next(h for h in s.households if h.cls == "villein")
    before = rich.store_kg
    r = e.apply({"kind": "lend", "from": rich.id, "to": poor.id, "amount": 300, "due_year": 1067})
    assert rich.store_kg == before - 300
    sig = e.step_harvest(1067)
    due = [x for x in sig if x["kind"] == "debt_due" and x["obligation"] == r["effect"]["obligation"]]
    assert due and due[0]["creditor"] == rich.id and due[0]["overdue_months"] == 0
    e.apply({"kind": "forgive", "household": poor.id, "obligation": r["effect"]["obligation"]})
    assert not [x for x in e.step_harvest(1068) if x["kind"] == "debt_due" and x.get("obligation") == r["effect"]["obligation"]]


def test_rent_arrears_in_a_failed_year():
    e = Economy(seed=1, pick="lean", weather={(1066, "england"): "failure"})
    e.add(typical_village("v1", "Testham", 25))
    sig = e.step_harvest(1066)
    assert not [x for x in sig if x["kind"] == "debt_due"]      # arrears fall due next Michaelmas
    unpaid = [x for x in sig if x["kind"] == "rent_unpaid"]
    assert unpaid and all(x["creditor"] == "lord" for x in unpaid)
    h = e.household(unpaid[0]["household"])
    assert any(o.kind == "arrears" for o in h.obligations)
    later = [x for x in e.step_harvest(1067) if x["kind"] == "debt_due" and x["household"] == h.id]
    assert later and later[0]["overdue_months"] == 0


def test_households_people_and_actions():
    e, s = village()
    h = e.create_household("v1", "villein", ["p:1", "p:2"], land_acres=10)
    assert h.id == "v1:h026" and h.mouths() == 2 and h.status == "generated"
    e.move_person("p:2", h.id, s.households[0].id)
    assert h.people == ["p:1"] and "p:2" in s.households[0].people
    h.goods_kg = 100
    assert e.apply({"kind": "sell_goods", "household": h.id})["effect"]["grain_kg"] == 60
    e.apply({"kind": "forage", "settlement": "v1", "share": 0.5, "fields_damaged": 0.3})
    sig = e.step_harvest(1066)
    assert any(c["id"] == "fact:damage:v1:1066" for x in sig if x["kind"] != "lord_income" for c in x["causes"])
    e.apply({"kind": "migrate", "person": "p:1", "household": h.id})
    assert h not in s.households
    try:
        e.apply({"kind": "nonsense"})
        assert False
    except ValueError:
        pass


def test_from_domesday_keeps_recorded_counts(tmp_path):
    p = tmp_path / "records.jsonl"
    rows = [
        {"subject": "dom:place:1", "predicate": "located_at", "object": "", "location": {"lon": 0.5, "lat": 50.9}},
        {"subject": "dom:place:1", "predicate": "households", "object": "",
         "data": {"total": 12.0, "by_class": {"villagers": 8.0, "smallholders": 3.0, "slaves": 1.0}}},
        {"subject": "dom:place:1", "predicate": "ploughlands", "object": "", "data": {"value": 4.0}},
        {"subject": "dom:place:1", "predicate": "held_by", "object": "dom:holder:godwin", "data": {"rank_in_place": 1}},
        {"subject": "dom:place:1", "predicate": "tenant_in_chief", "object": "dom:holder:count_robert",
         "data": {"rank_in_place": 1}},
        {"subject": "dom:place:1", "predicate": "annual_value", "object": "", "data": {"value": 240.0, "when": "1066"}},
        {"subject": "dom:place:2", "predicate": "dwellings_estimated", "object": "", "data": {"value": 8.0}},
        {"subject": "dom:place:3", "predicate": "in_shire", "object": "dom:shire:SUS"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    [s] = from_domesday(str(p), ["1"])
    assert len(s.households) == 12 and s.holder == "dom:holder:godwin" and s.status == "verified"
    assert from_domesday(str(p), ["1"], year=1086)[0].holder == "dom:holder:count_robert"
    tenant = sum(h.land_acres for h in s.households)
    assert abs(tenant + s.demesne_acres - 4 * 120) < 2
    assert s.recorded["households"] == 12 and s.recorded["annual_value_pence"] == {"1066": 240.0}
    both = from_domesday(str(p))
    assert [x.id for x in both] == ["dom:place:1", "dom:place:2"]           # place 3 has no households
    assert both[1].status == "inferred" and len(both[1].households) == 8
    assert [x.id for x in from_domesday(str(p), near=(0.5, 50.9), within_km=5)] == ["dom:place:1"]


def test_build_settlement_ids_stable():
    a = build_settlement("x", "X", {"villein": 3, "bordar": 2}, seed=3)
    b = build_settlement("x", "X", {"villein": 3, "bordar": 2}, seed=3)
    assert [h.id for h in a.households] == [h.id for h in b.households] == [f"x:h00{i}" for i in range(1, 6)]


def test_settlements_in_realm():
    from history_engine.routes import Graph
    g = Graph.load()
    e = Economy(seed=1, graph=g)
    s = typical_village("v1", "Testham", 10, node="london")
    e.add(s)
    e.add(typical_village("v2", "Rouenville", 10, node="rouen"))
    eng = [r for r in g.realm("london", 1066)]
    rows = e.settlements_in(eng[0], 1066)
    assert [r["id"] for r in rows] == ["v1"] and rows[0]["households"] == 10 and rows[0]["holder"] == "lord"


def test_levy_losses_spread_over_households():
    e, s = village()
    before = sum(h.mouths() for h in s.households)
    r = e.apply({"kind": "levy_losses", "settlement": "v1", "men": 5})
    assert r["effect"]["men_removed"] == 5
    assert sum(h.mouths() for h in s.households) == before - 5
    big = e.apply({"kind": "levy_losses", "settlement": "v1", "men": 1000})
    assert big["effect"]["not_removed"] > 0
    assert all(h.mouths() >= 1 for h in s.households if h.cls in ("free", "villein", "bordar", "cottar"))


def test_restore_undoes_levy_losses_and_goods_wear():
    e, s = village()
    e.mark()
    before = [h.mouths() for h in s.households]
    e.apply({"kind": "levy_losses", "settlement": "v1", "men": 20})
    assert [h.mouths() for h in s.households] != before
    e.restore()
    assert [h.mouths() for h in s.households] == before
    for y in range(1050, 1080):
        e.step_harvest(y)
    vil = max(h.goods_kg for h in s.households if h.cls == "villein")
    yearly = max(x["amount"] for x in e.step_harvest(1080) if x["kind"] == "surplus")
    assert vil < yearly / param("goods_wear") * 1.5          # goods settle, they do not pile up


def test_forage_by_kg():
    e, s = village()
    e.step_harvest(1066)
    held = sum(h.store_kg for h in s.households) + s.lord_store_kg
    r = e.apply({"kind": "forage", "settlement": "v1", "kg": held / 4, "cause": "battle:x"})
    assert abs(r["effect"]["taken_kg"] - held / 4) < 5 and r["cause"] == "battle:x"
    r2 = e.apply({"kind": "forage", "settlement": "v1", "kg": 10 * held})
    assert r2["effect"]["taken_kg"] <= held


def test_restore_undoes_forage():
    e, s = village()
    e.step_harvest(1066)
    e.mark()
    before = (s.lord_store_kg, [h.store_kg for h in s.households])
    e.apply({"kind": "forage", "settlement": "v1", "kg": 1000, "fields_damaged": 0.2})
    e.restore()
    assert (s.lord_store_kg, [h.store_kg for h in s.households]) == before and s.damaged_share == 0


def test_losing_workers_cuts_the_harvest():
    def run(lost):
        e = Economy(1, weather={(y, "england"): "normal" for y in range(1060, 1075)})
        s = e.add(typical_village("v1", "T", 25))
        e.step_harvest(1065)
        h = next(x for x in s.households if x.cls == "villein")
        for _ in range(lost):
            e.apply({"kind": "join_retinue", "household": h.id})
        sig = []
        for y in range(1066, 1070):
            sig += e.step_harvest(y)
        return h, [x for x in sig if x.get("household") == h.id]
    h0, s0 = run(0)
    h2, s2 = run(2)
    assert not [x for x in s0 if x["kind"] == "labour_short"]
    short = [x for x in s2 if x["kind"] == "labour_short"]
    assert short and short[0]["unsown_acres"] > 0
    assert any(c["id"].startswith("fact:labour:") for c in short[0]["causes"])
    assert h2.store_kg + h2.goods_kg < h0.store_kg + h0.goods_kg        # fewer mouths, but worse off


def test_small_listed_household_is_helped_until_it_loses_a_worker():
    """A villein family listed as two people on a full holding is not short at
    its first harvest (kin, neighbours and hired hands are counted, inferred);
    losing one of the two halves its own labour and the help that came with it."""
    def run(lost, pick="typical"):
        e = Economy(1, weather={(y, "england"): "normal" for y in range(1060, 1070)}, pick=pick)
        s = e.add(typical_village("v1", "T", 25))
        h = next(x for x in s.households if x.cls == "villein")
        h.people = ["p:a", "p:b"]
        h.land_acres = 40.0
        sig = e.step_harvest(1065)
        first = [x for x in sig if x.get("household") == h.id]
        if lost:
            e.apply({"kind": "death", "person": "p:b", "household": h.id})
        sig = [x for x in e.step_harvest(1066) if x.get("household") == h.id]
        return h, first, sig
    h, first, sig = run(0)
    assert not [x for x in first + sig if x["kind"] == "labour_short"] and h.help_acres > 0
    h, _, sig = run(1)
    [short] = [x for x in sig if x["kind"] == "labour_short"]
    assert short["unsown_acres"] > 0.4 * 40 * (1 - param("fallow_share"))
    assert any(c["id"].startswith("fact:help:") for c in short["causes"])
    _, first, _ = run(0, "lean")                      # lean: help covers only half the gap
    assert [x for x in first if x["kind"] == "labour_short"]


def test_men_and_lord_teams_split_the_arable(tmp_path):
    p = tmp_path / "records.jsonl"
    rows = [
        {"subject": "dom:place:1", "predicate": "located_at", "object": "", "location": {"lon": 0.5, "lat": 50.9}},
        {"subject": "dom:place:1", "predicate": "households", "object": "",
         "data": {"total": 10.0, "by_class": {"villagers": 8.0, "smallholders": 2.0}}},
        {"subject": "dom:place:1", "predicate": "ploughlands", "object": "", "data": {"value": 8.0}},
        {"subject": "dom:place:1", "predicate": "plough_teams", "object": "", "data": {"total": 5.0, "lord": 2.0, "men": 3.0}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    [s] = from_domesday(str(p), ["1"])
    a = param("acres_per_ploughland")
    assert abs(sum(h.land_acres for h in s.households) - 3 * a) < 2 and s.demesne_acres == 2 * a
    assert "plough teams" in s.note


def _crew_run(crew, oxen=None, land=40.0, years=(1065, 1066), change=None):
    from history_engine.settlements import Economy as E
    e = E(1, weather={(y, "england"): "normal" for y in range(1060, 1070)})
    s = e.add(typical_village("v1", "T", 25))
    h = next(x for x in s.households if x.cls == "villein")
    h.land_acres = land
    if oxen is not None:
        h.livestock = oxen
    e.apply({"kind": "crew", "household": h.id, "people": crew})
    e.step_harvest(years[0])
    if change:
        change(e, h)
    sig = e.step_harvest(years[1])
    sown = next(c["text"] for x in sig if x.get("household") == h.id for c in x["causes"] if c["id"].startswith("fact:holding:"))
    return h, float(sown.split(" sows ")[1].split(" of ")[0]), sig


def test_crew_age_health_skill_and_diminishing_returns():
    from history_engine.settlements import person_capacity
    assert person_capacity(30) == 1.0 and person_capacity(70) < person_capacity(50) < 1.0
    assert person_capacity(12) < 0.5 and person_capacity(30, health=0.5) == 0.5 and person_capacity(30, skill=0.2) == 1.2
    four = [{"person": f"p{i}", "age": a} for i, a in enumerate((35, 32, 16, 12))]
    _, a4, _ = _crew_run(four, change=lambda e, h: None)
    _, a3, _ = _crew_run(four, change=lambda e, h: e.apply({"kind": "death", "person": "p0", "household": h.id}))
    assert a3 < a4                                                   # one fewer worker, less sown
    e = Economy(1)
    s = e.add(typical_village("v1", "T", 25))
    h = next(x for x in s.households if x.cls == "free")
    h.livestock = 8
    e.apply({"kind": "crew", "household": h.id, "people": [{"capacity": 1}]})
    one = e.field_capacity(h, s, 100)
    e.apply({"kind": "crew", "household": h.id, "people": [{"capacity": 1}, {"capacity": 1}]})
    two = e.field_capacity(h, s, 100)
    assert two["labour_acres"] < 2 * one["labour_acres"]            # the second worker adds less


def test_away_at_harvest_and_oxen_limit():
    crew = [{"person": "a", "age": 30}, {"person": "b", "age": 28}]
    _, home, _ = _crew_run(crew)
    _, away, _ = _crew_run(crew, change=lambda e, h: e.apply({"kind": "crew", "household": h.id, "people": [
        {"person": "a", "age": 30, "away_months": [8, 9]}, {"person": "b", "age": 28}]}))
    assert away < home                                               # on service at harvest: not counted twice
    _, kept, _ = _crew_run(crew, oxen=2, land=60)
    _, seized, sig = _crew_run(crew, oxen=2, land=60, change=lambda e, h: e.apply(
        {"kind": "seize_livestock", "household": h.id, "to": "v1", "head": 2}))
    assert seized < kept
    assert any(x["kind"] == "labour_short" and x["limit"] == "oxen" for x in sig)


def test_work_done_wins_over_crew_for_one_year_and_oxen_still_cap():
    e = Economy(1)
    s = e.add(typical_village("v1", "T", 25))
    h = next(x for x in s.households if x.cls == "villein")
    h.livestock = 1
    e.apply({"kind": "crew", "household": h.id, "people": [{"capacity": 1}, {"capacity": 1}]})
    e.apply({"kind": "work_done", "household": h.id, "field_days": 600})
    fc = e.field_capacity(h, s, 100)
    assert fc["reported"] and fc["workers"] == 10 and fc["limit"] == "oxen"
    e.step_harvest(1066)
    assert h.reported is None and not e.field_capacity(h, s, 100)["reported"]   # next year: the crew again


def test_labour_short_cites_the_death_that_took_the_worker():
    e = Economy(1, weather={(y, "england"): "normal" for y in range(1060, 1070)})
    s = e.add(typical_village("v1", "T", 25))
    h = next(x for x in s.households if x.cls == "villein")
    h.land_acres = 40.0
    e.apply({"kind": "crew", "household": h.id, "people": [{"person": "a", "age": 30}, {"person": "b", "age": 25}]})
    e.step_harvest(1065)
    e.apply({"kind": "death", "person": "a", "household": h.id, "cause": "v:battle:hastings:a"})
    [short] = [x for x in e.step_harvest(1066) if x["kind"] == "labour_short" and x["household"] == h.id]
    fact = next(c for c in short["causes"] if c["id"].startswith("fact:labour:"))
    assert "v:battle:hastings:a" in fact["causes"]
    e2 = Economy(1)
    s2 = e2.add(typical_village("v1", "T", 25))
    e2.apply({"kind": "levy_losses", "settlement": "v1", "men": 2, "cause": "battle:1"})
    assert sum(any(c["id"] == "battle:1" for c in x.labour_causes) for x in s2.households) == 2


def test_every_labour_short_after_a_loss_names_a_cause():
    """Causal attribution is required: a shortfall after a loss always cites the
    act that took the hands (a crew with someone away at harvest included)."""
    e = Economy(1, weather={(y, "england"): "normal" for y in range(1060, 1070)})
    s = e.add(typical_village("v1", "T", 25))
    crew = [{"person": "a", "age": 30}, {"person": "b", "age": 25}]
    for h in s.households:
        if h.cls == "villein":
            h.land_acres = 40.0
            e.apply({"kind": "crew", "household": h.id, "people": crew})
    e.step_harvest(1065)
    vs = [h for h in s.households if h.cls == "villein"]
    e.apply({"kind": "crew", "household": vs[0].id, "people": [dict(crew[0], away_months=[8, 9]), crew[1]]})
    e.apply({"kind": "join_retinue", "household": vs[1].id, "person": "a"})
    e.apply({"kind": "seize_livestock", "household": vs[2].id, "to": "v1", "head": vs[2].livestock})
    short = [x for x in e.step_harvest(1066) if x["kind"] == "labour_short"]
    assert {x["household"] for x in short} >= {vs[0].id, vs[1].id}
    for x in short:
        fact = next(c for c in x["causes"] if c["id"].startswith("fact:labour:"))
        assert fact["causes"], x["household"]


def test_roster_drives_labour_over_seasons_and_debt_carries_the_cause():
    """The economy reads the village's own people each harvest: a summons
    takes labour for a season, return restores it, a death lasts and stays
    cited, a child growing up adds labour; a loan after the shortage carries
    the shortage and the death as causes, and so does migration with that debt."""
    people = {"dad": {"age": 34}, "mum": {"age": 30}, "kid": {"age": 9}}
    away, dead = {}, set()

    def roster(hid, year):
        if hid != target:
            return None
        return [{"person": p, "age": v["age"] + (year - 1065),
                 **({"away_months": [8, 9], "cause": away[year]} if p == "dad" and year in away else {})}
                for p, v in people.items() if p not in dead]

    e = Economy(1, weather={(y, "england"): "normal" for y in range(1060, 1080)})
    s = e.add(typical_village("v1", "T", 25))
    h = next(x for x in s.households if x.cls == "villein")
    target, h.land_acres = h.id, 40.0
    e.roster = roster

    def sown(sig):
        return next(float(c["text"].split(" sows ")[1].split(" of ")[0]) for x in sig if x.get("household") == h.id
                    for c in x["causes"] if c["id"].startswith("fact:holding:"))

    def lab(sig):
        return [x for x in sig if x["kind"] == "labour_short" and x["household"] == h.id]

    base = sown(e.step_harvest(1065))
    away[1066] = "v:summons:1066"
    sig = e.step_harvest(1066)
    assert sown(sig) < base and "v:summons:1066" in next(c for c in lab(sig)[0]["causes"] if c["id"].startswith("fact:labour"))["causes"]
    assert sown(e.step_harvest(1067)) >= base - 0.1               # home again
    dead.add("dad")
    e.apply({"kind": "death", "household": h.id, "person": "dad", "cause": "v:death:dad"})
    hit = [sown(e.step_harvest(y)) for y in (1068, 1069)]
    assert all(x < base for x in hit)
    sig = e.step_harvest(1070)
    assert "v:death:dad" in next(c for c in lab(sig)[0]["causes"] if c["id"].startswith("fact:labour"))["causes"]
    assert sown(e.step_harvest(1075)) > hit[0]                   # the child is grown
    h.last_short = {"id": "sig:shortage:x:1070", "year": 1070, "causes": ["v:death:dad"]}
    loan = e.apply({"kind": "lend", "from": "v1", "to": h.id, "amount": 100, "due_year": 1072, "year": 1070})
    assert "v:death:dad" in loan["causes"] and "sig:shortage:x:1070" in loan["causes"]
    mig = e.apply({"kind": "migrate", "household": h.id, "person": "kid"})
    assert any("v:death:dad" in d["causes"] for d in mig["debts"])
