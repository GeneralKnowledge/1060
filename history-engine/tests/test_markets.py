from history_engine.markets import Market, MarketBook
from history_engine.settlements import Economy, typical_village


def region(weather):
    e = Economy(1, weather=weather)
    a = typical_village("a", "Ashford", 25)
    b = typical_village("b", "Woolton", 25)
    a.lon, a.lat, b.lon, b.lat = 0.0, 51.0, 0.1, 51.0
    e.add(a), e.add(b)
    e.add_markets([Market("m1", "Town", "market", 0.05, 51.0, from_year=1000, weekdays=["Wed"], status="verified"),
                   Market("f1", "Town fair", "fair", 0.05, 51.0, from_year=1000, feast=(7, 22)),
                   Market("late", "New town", "market", 0.06, 51.0, from_year=1200),
                   Market("far", "Far", "market", 2.0, 52.0, from_year=1000)])
    return e


def test_open_markets_by_date_reach_and_feast():
    e = region({})
    ids = [o["market"] for o in e.markets_open("a", 1066, 11, 2)]
    assert ids == ["m1"]                                      # not yet granted, too far, fair not this week
    assert "f1" in [o["market"] for o in e.markets_open("a", 1066, 7, 4)]


def test_dearth_raises_grain_price_and_trade_is_logged():
    e = region({(1066, "england"): "normal", (1067, "england"): "failure"})
    for y in (1065, 1066, 1067):
        e.step_harvest(y)
    good, bad = e.market_price("m1", "grain", 1066, 11), e.market_price("m1", "grain", 1067, 11)
    assert bad["pence"] > 1.5 * good["pence"] and bad["causes"][0]["id"] == "fact:harvest:england:1067"
    h = next(x for x in e.settlements["a"].households if x.cls == "villein")
    r = e.apply({"kind": "sell", "household": h.id, "market": "m1", "good": "grain", "qty": 100,
                 "year": 1067, "month": 11, "week": 2, "person": "p:7"})
    assert r["effect"]["qty"] == 100 and h.goods_kg > 0
    p = next(x for x in e.settlements["b"].households if x.cls == "bordar")
    p.goods_kg = 10 ** 6
    r2 = e.apply({"kind": "buy", "household": p.id, "market": "m1", "good": "grain", "qty": 10 ** 7,
                  "year": 1067, "month": 11, "week": 2, "person": "p:9"})
    assert r2["effect"]["market_ran_out"]
    assert [x["person"] for x in e.market_log("m1", 1067, 11, 2)] == ["p:7", "p:9"]
    e.mark()
    before = p.store_kg
    e.apply({"kind": "sell", "household": p.id, "market": "m1", "good": "grain", "qty": 5, "year": 1067, "month": 11, "week": 3})
    e.restore()
    assert p.store_kg == before


def test_work_done_sets_labour():
    e = region({})
    h = next(x for x in e.settlements["a"].households if x.cls == "villein")
    e.apply({"kind": "work_done", "household": h.id, "field_days": 60})
    sig = e.step_harvest(1066)
    assert [x for x in sig if x["kind"] == "labour_short" and x["household"] == h.id]
