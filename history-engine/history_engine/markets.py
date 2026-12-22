"""Markets and fairs: where households sell and buy, at prices that follow
the harvest round them.

Places and dates come from the evidence adapter:
  - the Gazetteer of Markets and Fairs to 1516 (build/evidence/markets, private:
    read locally, never committed), one market or fair per grant or first mention;
  - Domesday Book's recorded markets (build/evidence/dom, recorded_features),
    which stand for markets in use by 1086 with their start unknown.
A grant is a licence, not proof a market was held, and a 1086 market used for
1066 is an inference; every market says which it is.

Money is kept as goods_kg (grain equivalent at BASE_PENCE_PER_KG), the same
unit the settlement layer and the engine's recruitment use. Every price is a
model estimate with its basis in PRICE; nothing here is a recorded price.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .routes import SINUOSITY, SPEEDS, km_between

BASE_PENCE_PER_KG = 0.1          # one kg of goods = 0.1d, as recruitment's pence_per_kg_goods
PRICE = {
    "grain": {"base": 0.1, "unit": "kg", "basis": "wheat a few pence a bushel (about 27 kg); model"},
    "oxen": {"base": 25.0, "unit": "head", "basis": "an ox about 2s; model"},
}
WEATHER_PRICE = {"failure": 2.0, "poor": 1.4, "normal": 1.0, "good": 0.8}   # model: dearth multiplies grain prices
SEASON_PRICE = {5: 1.15, 6: 1.2, 7: 1.2, 8: 1.1}                         # model: dearer before the harvest
BALANCE_WEIGHT = 0.5             # model: how far local shortage against surplus moves the grain price
MARKET_SHARE = 0.5               # model: share of a catchment's sold surplus that comes to its market
REACH_DAYS = 1.0                 # a market serves places within a day on foot
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


@dataclass
class Market:
    id: str
    name: str
    kind: str                       # market | fair
    lon: float
    lat: float
    node: str | None = None
    from_year: int | None = None    # grant or first mention; None = start unknown
    weekdays: list = field(default_factory=list)
    feast: tuple | None = None      # (month, day) for a fair
    status: str = "inferred"
    source: str = ""
    note: str = ""

    def week_of_feast(self):
        return None if not self.feast else (self.feast[0], min(4, (self.feast[1] - 1) // 7 + 1))


def load(markets_records: str | None = None, dom_records: str | None = None, graph=None,
         include_undated: bool = False, dom_entities: str | None = None) -> list[Market]:
    """Markets and fairs from the evidence adapter's records. Domesday markets
    are dated 'by 1086'; gazetteer entries by grant or first mention; undated
    gazetteer entries only with include_undated (status inferred)."""
    out: list[Market] = []
    if markets_records:
        locs, rows = {}, []
        with open(markets_records) as f:
            for line in f:
                r = json.loads(line)
                if r["predicate"] == "located_at" and r.get("location"):
                    locs[r["subject"]] = r["location"]
                elif r["predicate"] in ("market", "fair"):
                    rows.append(r)
        for r in rows:
            loc = locs.get(r["subject"])
            if not loc:
                continue
            d = r.get("data") or {}
            year = (r.get("valid_from") or [None])[0]
            if year is None and not include_undated:
                continue
            feast = None
            if r["predicate"] == "fair":
                m = re.search(r"\((\d{1,2}) (" + "|".join(MONTHS) + r")\)", d.get("wording", ""))
                if m:
                    feast = (MONTHS[m.group(2)], int(m.group(1)))
            name = r["subject"].rsplit(":", 1)[-1].replace("_", " ").title()
            out.append(Market(d.get("record") or r["subject"], name, r["predicate"], loc["lon"], loc["lat"],
                              from_year=year, weekdays=list(d.get("days") or []), feast=feast,
                              status=r.get("status", "inferred"), source="markets",
                              note=f"{d.get('first_year_is') or 'start unknown'}; a grant is a licence, not proof it was held"))
    if dom_records:
        locs, names, mk = {}, {}, []
        with open(dom_records) as f:
            for line in f:
                r = json.loads(line)
                if r["predicate"] == "located_at" and r.get("location"):
                    locs[r["subject"]] = r["location"]
                elif r["predicate"] == "recorded_features" and ((r.get("data") or {}).get("entries") or {}).get("market"):
                    mk.append(r)
        if dom_entities:
            with open(dom_entities) as f:
                for line in f:
                    e = json.loads(line)
                    if e.get("id", "").startswith("dom:place:"):
                        names[e["id"]] = e.get("name")
        for r in mk:
            loc = locs.get(r["subject"])
            if not loc:
                continue
            out.append(Market(f"dom-market:{r['subject']}", names.get(r["subject"]) or r["subject"], "market", loc["lon"], loc["lat"],
                              from_year=1086, status="verified", source="dom",
                              note="recorded in Domesday Book (1086); in use by then, start unknown"))
    if graph is not None:
        for m in out:
            m.node = graph.nearest(m.lon, m.lat)
    return out


class MarketBook:
    """Markets attached to an Economy: which are open, prices, stock, and who came."""

    def __init__(self, economy, markets: list[Market]):
        self.econ = economy
        self.markets = {m.id: m for m in markets}
        self.balance: dict = {}          # (market, year) -> (short_kg, surplus_kg) after that year's harvest
        self.stock: dict = {}            # (market, year) -> grain kg on offer
        self.log: dict = {}              # (market, year, month, week) -> entries
        self._reach: dict = {}

    # -- where ----------------------------------------------------------------
    def _near(self, settlement: str, year: int) -> dict:
        key = (settlement, year)
        if key not in self._reach:
            s = self.econ.settlements[settlement]
            g = self.econ.graph
            walk = SPEEDS["foot"]["road"][1] / SINUOSITY["road"]       # km a day as the crow flies, same as the graph's foot
            if g is not None and s.node:
                # off-graph legs (settlement to its place, place to the market) at the graph's walking speed
                n0 = g.nodes[s.node]
                lead = km_between((s.lon, s.lat), (n0["lon"], n0["lat"])) / walk if s.lon is not None else 0.0
                days = g.reach(s.node, "foot", year, 6, REACH_DAYS)
                got = {}
                for m in self.markets.values():
                    if m.node not in days:
                        continue
                    if m.node == s.node and s.lon is not None and m.lon is not None:
                        d = km_between((s.lon, s.lat), (m.lon, m.lat)) / walk          # same place: walk straight there
                    else:
                        n1 = g.nodes[m.node]
                        tail = km_between((m.lon, m.lat), (n1["lon"], n1["lat"])) / walk if m.lon is not None else 0.0
                        d = lead + days[m.node] + tail
                    if d <= REACH_DAYS:
                        got[m.id] = d
                self._reach[key] = got
            elif s.lon is not None:          # no graph: straight line at the graph's walking speed
                self._reach[key] = {m.id: km_between((s.lon, s.lat), (m.lon, m.lat)) / walk
                                    for m in self.markets.values()
                                    if km_between((s.lon, s.lat), (m.lon, m.lat)) <= walk * REACH_DAYS}
            else:
                self._reach[key] = {}
        return self._reach[key]

    def open(self, settlement: str, year: int, month: int, week: int, assume_1086_for_earlier: bool = True) -> list[dict]:
        """Markets and fairs a settlement's people can reach in a day that are
        held in this week: weekly markets every week, a fair in its feast week."""
        out = []
        for mid, days in sorted(self._near(settlement, year).items(), key=lambda kv: kv[1]):
            m = self.markets[mid]
            dated = m.from_year is not None and m.from_year <= year
            early = m.from_year == 1086 and m.source == "dom" and year < 1086 and assume_1086_for_earlier
            if not (dated or early or m.from_year is None):
                continue
            if m.kind == "fair" and m.week_of_feast() != (month, week):
                continue
            out.append({"market": mid, "name": m.name, "kind": m.kind, "days": round(days, 2), "node": m.node,
                        "status": "inferred" if early or m.from_year is None else m.status,
                        "basis": m.note + ("; a 1086 market used for an earlier year (inferred)" if early else "")})
        return out

    # -- prices ---------------------------------------------------------------
    def catchment(self, market: str, year: int) -> list[str]:
        return [sid for sid in self.econ.settlements if market in self._near(sid, year)]

    def note_harvest(self, year: int, signals: list):
        """Called with step_harvest's signals: each market's local shortage against surplus."""
        short, sur = {}, {}
        for x in signals:
            if x["kind"] == "shortage":
                short[x["settlement"]] = short.get(x["settlement"], 0.0) + x["amount"]
            elif x["kind"] == "surplus":
                sur[x["settlement"]] = sur.get(x["settlement"], 0.0) + x["amount"]
        for mid in self.markets:
            c = self.catchment(mid, year)
            if not c:
                continue
            sh, su = sum(short.get(s, 0) for s in c), sum(sur.get(s, 0) for s in c)
            self.balance[(mid, year)] = (sh, su)
            self.stock[(mid, year)] = su * MARKET_SHARE

    def price(self, market: str, good: str, year: int, month: int) -> dict:
        """Price in pence per unit, with its parts. The harvest year runs from
        Michaelmas, so months before October use the previous harvest."""
        hy = year if month >= 10 else year - 1
        base = PRICE[good]["base"]
        m = self.markets[market]
        region = next((self.econ.settlements[s].region for s in self.catchment(market, year)), "england")
        w = self.econ.harvest_quality(hy, region)
        sh, su = self.balance.get((market, hy), (0.0, 0.0))
        b = (sh - su) / (sh + su) if sh + su else 0.0
        if good == "grain":
            f = WEATHER_PRICE[w["quality"]] * SEASON_PRICE.get(month, 1.0) * (1 + BALANCE_WEIGHT * b)
        else:                                 # oxen: distress selling in a hungry year pushes the price down
            f = 1 - 0.3 * max(0.0, b)
        return {"market": market, "good": good, "pence": round(base * f, 4), "unit": PRICE[good]["unit"],
                "causes": [{"id": w["id"], "text": f"harvest {hy}: {w['quality']}"},
                           {"id": f"fact:market_balance:{market}:{hy}",
                            "text": f"round {m.name} market: {round(sh)} kg short against {round(su)} kg sold"}],
                "status": "inferred", "basis": PRICE[good]["basis"]}

    # -- trade ----------------------------------------------------------------
    def trade(self, action: dict) -> dict:
        """sell / buy {household, market, good, qty, year, month, week, person?}."""
        h = self.econ.household(action["household"])
        mid, good, qty = action["market"], action["good"], float(action["qty"])
        y, mo = action["year"], action["month"]
        p = self.price(mid, good, y, mo)
        unit = p["pence"] / BASE_PENCE_PER_KG          # goods_kg per unit
        undo = self.econ._undo
        undo += [(h, "store_kg", h.store_kg), (h, "goods_kg", h.goods_kg), (h, "livestock", h.livestock)]
        hy = y if mo >= 10 else y - 1
        afford, avail = 0.0, 0.0
        if action["kind"] == "sell":
            have = max(h.store_kg, 0.0) if good == "grain" else h.livestock
            qty = min(qty, have)
            if good == "grain":
                h.store_kg -= qty
                self.stock[(mid, hy)] = self.stock.get((mid, hy), 0.0) + qty
            else:
                h.livestock -= qty
            h.goods_kg += qty * unit
        else:
            afford = max(h.goods_kg, 0.0) / unit if unit else 0.0
            avail = self.stock.get((mid, hy), 0.0) if good == "grain" else float("inf")
            qty = max(0.0, min(qty, afford, avail))
            h.goods_kg -= qty * unit
            if good == "grain":
                h.store_kg += qty
                self.stock[(mid, hy)] = avail - qty
            else:
                h.livestock += qty
        entry = {"person": action.get("person"), "household": h.id, "settlement": h.settlement, "kind": action["kind"],
                 "good": good, "qty": round(qty, 2), "asked": float(action["qty"]), "pence_each": p["pence"],
                 "causes": p["causes"]}
        self.log.setdefault((mid, y, mo, action.get("week", 1)), []).append(entry)
        short = action["kind"] == "buy" and good == "grain" and qty < float(action["qty"]) - 1e-9 and avail <= afford
        poor = action["kind"] == "buy" and qty < float(action["qty"]) - 1e-9 and not short
        return {"qty": round(qty, 2), "pence_each": p["pence"],
                "goods_kg_change": round((qty * unit) * (1 if action["kind"] == "sell" else -1), 1),
                "market_ran_out": short, "could_not_afford": poor, "causes": p["causes"]}

    def attend(self, action: dict) -> dict:
        h = self.econ.household(action["household"])
        self.log.setdefault((action["market"], action["year"], action["month"], action.get("week", 1)), []).append(
            {"person": action.get("person"), "household": h.id, "settlement": h.settlement, "kind": "attend"})
        return {}

    def who_came(self, market: str, year: int, month: int, week: int) -> list[dict]:
        return list(self.log.get((market, year, month, week), []))
