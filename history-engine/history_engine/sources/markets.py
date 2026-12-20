"""Gazetteer of Markets and Fairs in England and Wales to 1516 (Samantha Letters,
Centre for Metropolitan History, IHR). All rights reserved; private use only, so
this source is registered as private and its records never go into public outputs.

Each place entry gives an Ordnance Survey grid reference (in hectometres), then
one line per market (M) or fair (F): the basis in brackets (Charter, Letter
Close, Prescriptive: borough ...), the market day or fair feast, the grant
date, who granted it to whom, and the record cited (CChR, CR, PR ...).

What becomes a statement:
  located_at         from the grid reference (the place; settlement precision)
  market, fair       one per line: valid_from = grant or first record, data = basis, days, grantor
                     text, cited record; status verified when a grant date is given (the
                     gazetteer cites the enrolled grant), inferred when only "prescriptive"
                     or "recorded" (in use, start unknown)

A grant is a licence: it does not prove the market was held, or held for long.
"""

from __future__ import annotations

import html
import os
import re
import time

from ..evidence import Adapter, Assertion
from ..kb import Source

BASE = "https://archives.history.ac.uk/gazetteer/"
COUNTIES = ("beds berks bucks cambs cheshire cornwall cumb derbys devon dorset durham essex gloucs hants herefs "
            "herts hunts kent lancs leics lincs middx norf nhants northum notts oxon rutland salop somer staffs "
            "suff surrey sussex warws westmor wilts worcs yorks wales").split()
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
CAL = "julian"

_ENTRY = re.compile(r'<a name="[^"]*"></a>\s*<B>([^<]+)</B>\s*([^<]*)', re.I)
_ROW = re.compile(r'<b>([MF])</B>\s*</TD>\s*<TD[^>]*>(.*?)</td>', re.I | re.S)
_GRANT = re.compile(r"gr\s+(?:(\d{1,2})\s+)?(?:(" + "|".join(MONTHS) + r")\s+)?(\d{4})")
_YEAR = re.compile(r"\b(1[0-5]\d\d)\b")


def _text(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def _grid(s):
    m = re.match(r"\s*(\d{4})\s+(\d{4})", s)
    return (int(m.group(1)) * 100, int(m.group(2)) * 100) if m else None


class MarketsAdapter(Adapter):
    id = "markets"
    name = "Gazetteer of Markets and Fairs in England and Wales to 1516 (Letters, CMH/IHR)"
    dimensions = ("economy_demography", "routes")
    regions = ("england", "wales")
    period = (1000, 1516)
    private_outputs = True

    def __init__(self, cache: str):
        super().__init__(cache)
        self.dir = os.path.join(cache, "markets")
        self._to_wgs = None

    def fetch(self):
        import urllib.request
        os.makedirs(self.dir, exist_ok=True)
        for c in COUNTIES:
            p = os.path.join(self.dir, c + ".html")
            if not os.path.exists(p):
                urllib.request.urlretrieve(BASE + c + ".html", p)
                time.sleep(1)
        return self.dir

    def available(self):
        return all(os.path.exists(os.path.join(self.dir, c + ".html")) for c in COUNTIES)

    def sources(self):
        return [
            Source("royal_rolls", "Enrolled royal grants and records (Charter, Close, Patent, Pipe Rolls, Quo "
                   "Warranto ...)", "public domain (originals)", True, "historical_record",
                   evidence_class="contemporary_document"),
            Source("markets", "Letters, Gazetteer of Markets and Fairs in England and Wales to 1516 (CMH/IHR)",
                   "all rights reserved; private use only", True, "reference_dataset",
                   visibility="private", root_source="royal_rolls", evidence_class="modern_scholarship",
                   derives_from=("royal_rolls",)),
        ]

    def _lonlat(self, e, n):
        if self._to_wgs is None:
            from pyproj import Transformer  # optional dependency
            self._to_wgs = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        lon, lat = self._to_wgs.transform(e, n)
        return round(lon, 5), round(lat, 5)

    def places(self):
        """Yield (county, place, header_text, [(kind, text)])."""
        for c in COUNTIES:
            with open(os.path.join(self.dir, c + ".html"), encoding="latin-1") as f:
                s = f.read()
            for block in re.split(r"<table>", s, flags=re.I)[1:]:
                m = _ENTRY.search(block)
                if not m:
                    continue
                rows = [(k.upper(), _text(t)) for k, t in _ROW.findall(block)]
                yield c, _text(m.group(1)).title(), _text(m.group(2) + block[m.end():].split("</td>", 1)[0]), rows

    def entities(self):
        for c, name, head, _ in self.places():
            yield f"markets:{c}:{_slug(name)}", "settlement", name, {"county": c}

    def assertions(self):
        for c, name, head, rows in self.places():
            pid = f"markets:{c}:{_slug(name)}"
            g = _grid(head)
            if g:
                lon, lat = self._lonlat(*g)
                yield Assertion(pid, "located_at", "", "markets", f"{c}/{name}", status="inferred",
                                confidence="high", location={"lon": lon, "lat": lat, "os_grid": list(g)},
                                spatial_resolution="settlement (100 m grid)", evidence_kind="scholarship",
                                derivation={"model": "gazetteer grid reference", "inputs": ["modern place"],
                                            "assumptions": "the medieval market lies at the modern place"})
            for i, (kind, text) in enumerate(rows):
                basis = re.match(r"\(([^)]*)\)", text)
                basis = basis.group(1) if basis else ""
                gm = _GRANT.search(text)
                if gm:
                    d, mo, y = int(gm.group(1) or 0), MONTHS.get(gm.group(2) or "", 0), int(gm.group(3))
                    vf, res, status = (y, mo, d), "day" if d else "month" if mo else "year", "verified"
                else:
                    ym = _YEAR.search(text)
                    vf = (int(ym.group(1)), 0, 0) if ym else None
                    res, status = ("year" if ym else "placeholder"), "inferred"
                head_txt = text[len(basis) + 2:] if basis else text
                days = [d for d in DAYS if re.search(r"\b" + d + r"\b", head_txt.split(";")[0])]
                yield Assertion(pid, "market" if kind == "M" else "fair", "", "markets", f"{c}/{name}/{kind}{i}",
                                status=status, confidence="high" if gm else "low", valid_from=vf, resolution=res,
                                calendar=CAL, evidence_kind="scholarship", attested=("royal_rolls",),
                                wording=text,
                                derivation=None if gm else {
                                    "model": "first record or prescriptive right",
                                    "inputs": [basis], "assumptions": "in use by the first year mentioned"},
                                note="a grant is a licence, not proof the market was held" if gm else
                                     "start unknown; in use by this date",
                                data={"basis": basis, "days": days if kind == "M" else [],
                                      "first_year_is": "grant" if gm else "first mention"})


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
