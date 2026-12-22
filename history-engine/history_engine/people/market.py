"""The village's market: where households short of grain try to buy it, at prices the harvest round the market
sets (history_engine.markets, through the shared economy's market book).

Markets come from Domesday's recorded markets within a day's walk when the evidence is loaded; otherwise one
stand-in market at the village (status inferred: most English villages were within a day of some market by
1086, but which one is not known here). Every price and stock is the market book's model estimate.

What it adds to lives:
  - after each harvest, a scarce market (more grain short than offered round it) is a record;
  - when grain is dear (1.25 times the usual price or more), that is a record citing the scarcity or harvest;
  - a household running low sends someone to buy; if the market has none left, or they cannot pay, that is a
    record, and it becomes the cause of the household's food (so hunger, and then borrowing, cite it).
"""

from __future__ import annotations

from .. import markets as M


class VillageMarket:
    def __init__(self, v):
        self.v = v
        cfg = v.pack.get("market", {})
        self.cfg = cfg
        ms = []
        if v.domesday:
            try:
                ms = M.load(dom_records=v.domesday)
            except (OSError, ValueError, KeyError):
                ms = []
        s = v.settlement
        self.standin = False
        book_ms = ms
        if v.settlement.lon is None or not ms:
            book_ms = []
        if book_ms:
            v.econ.add_markets(book_ms)
            if not v.econ.market_book._near(v.sid, 1066):
                book_ms = []
        if not book_ms:
            self.standin = True
            lon = s.lon if s.lon is not None else v.pack["pack"]["place"]["lon"]
            lat = s.lat if s.lat is not None else v.pack["pack"]["place"]["lat"]
            if s.lon is None:
                s.lon, s.lat = lon, lat
            m = M.Market("market:standin:" + v.sid, cfg.get("name", "the market"), "market", lon, lat,
                         status="inferred", source="model",
                         note="stand-in: no recorded market within a day is loaded here; one is assumed (model)")
            v.econ.add_markets([m])
        self.book = v.econ.market_book
        self.short_rec: dict = {}            # harvest year -> record of the scarcity round the market
        self.dear_rec: dict = {}             # harvest year -> record of grain being dear
        self.tried: dict = {}                # (household, harvest year) -> record of a failed trip

    def reach(self, year):
        return sorted(self.book._near(self.v.sid, year).items(), key=lambda kv: kv[1])

    def after_harvest(self, u, year, sigs, hrec):
        """Round the market: how short against how much offered, after this harvest."""
        from .village import Record
        self.book.note_harvest(year, sigs)
        near = self.reach(year)
        if not near:
            return
        mid = near[0][0]
        sh, su = self.book.balance.get((mid, year), (0.0, 0.0))
        if sh > self.cfg.get("scarce_ratio", 0.5) * max(su, 1.0):
            name = self.book.markets[mid].name
            rec = self.v.add_record(Record("", u, "economy", "everyday",
                                           f"Round {name}, grain is scarce after the harvest of {year}: "
                                           f"about {round(sh)} kg short against {round(su * M.MARKET_SHARE)} kg on offer.",
                                           cause=[hrec, f"fact:market_balance:{mid}:{year}"] if hrec else
                                           [f"fact:market_balance:{mid}:{year}"]))
            self.short_rec[year] = rec.id

    def month(self, u):
        """Households low on food try to buy grain; a dear price is recorded once a harvest year."""
        from .village import Record, ym
        v = self.v
        y, mo = ym(u)
        hy = y if mo >= 10 else y - 1
        near = self.reach(y)
        if not near:
            return
        mid = near[0][0]
        name = self.book.markets[mid].name
        p = self.book.price(mid, "grain", y, mo)
        ratio = p["pence"] / M.PRICE["grain"]["base"]
        bal = f"fact:market_balance:{mid}:{hy}"
        if ratio >= self.cfg.get("dear_ratio", 1.25) and hy not in self.dear_rec:
            why = [self.short_rec[hy]] if hy in self.short_rec else [p["causes"][0]["id"]]
            rec = v.add_record(Record("", u, "economy", "everyday",
                                      f"Grain is dear at {name}: the price is {ratio:.1f} times the usual.",
                                      cause=why + [bal]))
            self.dear_rec[hy] = rec.id
        low = self.cfg.get("buy_below_months", 1.5)
        for hid, h in sorted(v.houses.items()):
            if h.hh.cls in ("slave", "lord") or not v.members(hid):
                continue
            if v.hattr(hid, "food") >= low or (hid, hy) in self.tried:
                continue
            head = v.head_of(hid)
            if head is None or head.age(u) < 14:
                continue
            want = round(2 * len(v.members(hid)) * v.pm, 1)          # two months' food for everyone
            why = [self.dear_rec.get(hy) or self.short_rec.get(hy) or bal]
            if h.hh.goods_kg <= 1.0:
                rec = v.add_record(Record("", u, "economy", "everyday",
                                          f"{head.name} has nothing to buy grain with at {name}"
                                          + (f", where it is {ratio:.1f} times the usual price." if ratio >= 1.1 else "."),
                                          head.id, None, why, involved=[head.id]))
                self.tried[(hid, hy)] = rec.id
                h["cause"]["food"] = rec.id
                continue
            if self._stays_home(hid, head, mid, u):
                continue
            rec = v.add_record(Record("", u, "economy", "everyday", "", head.id, None, why, involved=[head.id]))
            r = v.cons.act({"kind": "buy", "household": hid, "market": mid, "good": "grain", "qty": want,
                            "year": y, "month": mo, "week": 1, "person": head.id}, rec.id)
            eff = r.get("effect", r)
            got = eff.get("qty", 0.0)
            if eff.get("market_ran_out"):
                rec.text = f"{head.name} goes to {name} for grain, and there is " + \
                    ("none left to buy." if got < 1 else f"only {round(got)} kg left to buy.")
            elif eff.get("could_not_afford"):
                rec.text = (f"{head.name} goes to {name} for grain but can pay for only {round(got)} kg"
                            + (f", at {ratio:.1f} times the usual price." if ratio >= 1.1 else "."))
            else:
                rec.text = f"{head.name} buys {round(got)} kg of grain at {name}."
            from . import carrier
            carrier.errand(v, hid, head, u, rec, "grain")       # walked, or carried by the carter
            v.rumour.saw_market(head, mid, rec, eff, ratio)    # what he brings home of the market
            if eff.get("market_ran_out") or eff.get("could_not_afford"):
                self.tried[(hid, hy)] = rec.id
                h["cause"]["food"] = rec.id

    def _stays_home(self, hid, head, mid, u) -> bool:
        """Word that the market has no grain, or that it is dear (rumour.py), makes going there a choice: the
        household may stay home on it, right or wrong. Without such word, a household short of food just goes."""
        from . import resolver, rumour
        v = self.v
        k = v.pack.get("rumour", {})
        views = {kind: rumour.news(v, head, mid, kind) for kind in sorted(k.get("news", {}))}
        if not views or max(st for st, _ in views.values()) < k.get("min_act", 0.15):
            return False
        sit = v.work._situation("market_news", head, None, [m.record for _, m in views.values() if m is not None])
        if sit is None:
            return False
        dec = resolver.resolve(v, sit, u)
        if dec.action != "keep_from_market":
            return False
        v.rumour.stays_home(hid, head, mid, dec, {kind: st for kind, (st, _) in views.items()})
        v.houses[hid]["cause"]["food"] = dec.id
        return True
