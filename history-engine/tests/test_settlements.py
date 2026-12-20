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
