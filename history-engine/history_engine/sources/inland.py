"""Inland Navigation in England and Wales before 1348 (Oksanen, ADS 2019, archive
inlandnav_lt_2019 / arch-3427-1; copyright Eljas Oksanen, ADS terms, recorded as CC BY 4.0).

Four layers (shapefiles, British National Grid):
  direct_evidence    navigable stretches: known_bulk (bulk shipment in the Purveyance accounts
                     or below a major harbour, first half of the 14th century) and
                     direct_evidence (historical or archaeological evidence c. 1000-1348)
  indirect_evidence  navigation suggested by place-names or evidence open to interpretation
  heads_of_navigation  furthest known point by class (DE / IE / KB), last dated use before 1348,
                     obstructions (weirs, mills), references
  pn_river_traffic   place-names naming river traffic (ea-tun "river settlement", hythe ...),
                     with century, locational certainty 0-5

The site blocks automated downloads; the person downloaded the four zip files
by hand. Put the unpacked shapefiles in data_cache/inlandnav/.

Exports a river travel graph (segment endpoints snapped to 200 m become nodes,
each segment an edge of mode river) and, when the Gough graph has been built,
a combined graph with short road transfers between river nodes and Gough way
stations within 5 km.
"""

from __future__ import annotations

import json
import math
import os

from ..evidence import Adapter, Assertion
from ..kb import Source

LAYERS = ("direct_evidence", "indirect_evidence", "heads_of_navigation", "pn_river_traffic")
PERIOD = ((1000, 0, 0), (1348, 0, 0))
CLASS_STATUS = {"known_bulk": "verified", "direct_evidence": "verified", "indirect_evidence": "inferred"}
SNAP_M = 200
TRANSFER_KM = 5.0


class InlandAdapter(Adapter):
    id = "inland"
    name = "Inland Navigation in England and Wales before 1348 (Oksanen, ADS 2019)"
    dimensions = ("routes", "evidence_quality")
    regions = ("england", "wales")
    period = (1000, 1348)

    def __init__(self, cache: str, build: str = "build/evidence"):
        super().__init__(cache)
        self.dir = os.path.join(cache, "inlandnav")
        self.build = build
        self._tf = None

    def fetch(self):
        raise RuntimeError("ADS blocks automated downloads: download the four shapefile zips from the "
                           "archive's downloads page and unpack them into " + self.dir)

    def available(self):
        return all(os.path.exists(os.path.join(self.dir, n + ".shp")) for n in LAYERS)

    def sources(self):
        return [
            Source("inland_witnesses", "Medieval records of river transport (Purveyance accounts, Pipe and Patent "
                   "Rolls, charters, place-names, archaeology), c. 700-1348", "public domain (originals)", True,
                   "historical_record", evidence_class="contemporary_document"),
            Source("inland", "Oksanen 2019, Inland Navigation in England and Wales before 1348: GIS Database (ADS)",
                   "CC BY 4.0 (ADS terms; copyright Eljas Oksanen)", True, "map_dataset",
                   root_source="inland_witnesses", evidence_class="modern_scholarship",
                   derives_from=("inland_witnesses",)),
        ]

    # -- reading ------------------------------------------------------------------------
    def _reader(self, name):
        import shapefile  # pyshp, optional dependency
        enc = "utf-8"
        return shapefile.Reader(os.path.join(self.dir, name), encoding=enc, encodingErrors="replace")

    def _ll(self, e, n):
        if self._tf is None:
            from pyproj import Transformer
            self._tf = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        lon, lat = self._tf.transform(e, n)
        return round(lon, 5), round(lat, 5)

    def segments(self):
        """[(id, record dict, [(lon, lat)...], (start EN), (end EN))]."""
        out = []
        for layer in ("direct_evidence", "indirect_evidence"):
            r = self._reader(layer)
            for i, sr in enumerate(r.iterShapeRecords()):
                pts = sr.shape.points
                if len(pts) < 2:
                    continue
                rec = sr.record.as_dict()
                out.append((f"inland:{layer}:{i}", rec, [self._ll(*p) for p in pts], tuple(pts[0]), tuple(pts[-1])))
        return out

    def entities(self):
        seen = set()
        for _, rec, *_ in self.segments():
            n = rec["Name"].strip()
            if n and n not in seen:
                seen.add(n)
                yield f"inland:waterway:{_slug(n)}", "territory", n, {"kind": "waterway"}

    def assertions(self):
        for sid, rec, ll, _, _ in self.segments():
            cls = rec["Class"]
            st = CLASS_STATUS.get(cls, "unknown")
            yield Assertion(sid, "navigable_segment", f"inland:waterway:{_slug(rec['Name'])}", "inland", sid,
                            status=st, confidence="high" if cls == "known_bulk" else "medium" if st == "verified"
                            else "low", valid_from=PERIOD[0], valid_to=PERIOD[1], resolution="interval",
                            to_resolution="year", evidence_kind="scholarship", attested=("inland_witnesses",),
                            location={"start": list(ll[0]), "end": list(ll[-1]),
                                      "geometry_ref": f"inland/waterways.geojson#{sid}"},
                            spatial_resolution="traced river course",
                            derivation=None if st == "verified" else {
                                "model": "navigation inferred from place-names or ambiguous evidence",
                                "inputs": [rec["Course"]], "assumptions": "boats reached this stretch"},
                            note=rec["Notes"] or "evidence datable c. 1000-1348, not to a single year",
                            data={"class": cls, "km": round(rec["Length"] / 1000, 2), "course_source": rec["Course"],
                                  "head": rec["Head_N"]})
        r = self._reader("heads_of_navigation")
        for i, rec in enumerate(r.records()):
            rec = rec.as_dict()
            classes = [c.strip() for c in rec["Class"].split(",")]
            st = "verified" if ("DE" in classes or "KB" in classes) else "inferred"
            last = rec["Last_Date"].strip()
            yr = int(last) if last.isdigit() else None
            yield Assertion(f"inland:head:{i}", "head_of_navigation", f"inland:waterway:{_slug(rec['Waterway'])}",
                            "inland", f"heads_of_navigation/{i}", status=st,
                            valid_from=PERIOD[0], valid_to=(yr, 0, 0) if yr else PERIOD[1],
                            resolution="interval", to_resolution="year", evidence_kind="scholarship",
                            attested=("inland_witnesses",), wording=rec["References"],
                            location={"lon": self._ll(rec["Easting"], rec["Northing"])[0],
                                      "lat": self._ll(rec["Easting"], rec["Northing"])[1], "os_grid": rec["Grid_Ref"]},
                            spatial_resolution="settlement",
                            derivation=None if st == "verified" else {
                                "model": "head of navigation from place-name evidence", "inputs": classes,
                                "assumptions": "boats reached this point"},
                            note=rec["Notes"],
                            data={"place": rec["Head_Navi"], "classes": classes, "last_use_before_1348": last,
                                  "last_use_year": yr,
                                  "obstructions": rec["Obstruct"]})
        r = self._reader("pn_river_traffic")
        for i, rec in enumerate(r.records()):
            rec = rec.as_dict()
            c = rec["Century"].strip()
            cen = int(c[:-2]) if c[:-2].isdigit() else None
            lon, lat = self._ll(rec["Easting"], rec["Northing"])
            lcr = int(rec["LCR"] or 0)
            yield Assertion(f"inland:pn:{i}", "river_traffic_place_name", "", "inland", f"pn_river_traffic/{i}",
                            status="inferred", confidence="medium" if lcr >= 4 else "low",
                            valid_from=((cen - 1) * 100, 0, 0) if cen else None,
                            resolution="century" if cen else "placeholder", evidence_kind="scholarship",
                            attested=("inland_witnesses",), wording=rec["Headform"],
                            location={"lon": lon, "lat": lat, "os_grid": rec["Grid_Ref"],
                                      "locational_certainty": lcr},
                            spatial_resolution="settlement",
                            derivation={"model": "place-name meaning", "inputs": [rec["Generic"], rec["Diagnostic"]],
                                        "assumptions": "the name records river traffic when it was coined"},
                            note=rec["Notes"],
                            data={"county": rec["County"], "element": rec["Generic"], "meaning": rec["Transl"],
                                  "first_recorded_century": c, "charter_date": rec["Chrtr_Date"],
                                  "references": rec["References"]})

    # -- exports ----------------------------------------------------------------------------
    def exports(self, kb):
        segs = self.segments()
        feats, nodes, edges = [], {}, []

        def node(en, ll):
            k = f"inland:n:{round(en[0] / SNAP_M)}_{round(en[1] / SNAP_M)}"
            nodes.setdefault(k, {"lon": ll[0], "lat": ll[1]})
            return k

        for sid, rec, ll, a, b in segs:
            feats.append({"type": "Feature", "properties": {"id": sid, "name": rec["Name"], "class": rec["Class"]},
                          "geometry": {"type": "LineString", "coordinates": [list(p) for p in ll]}})
            na, nb = node(a, ll[0]), node(b, ll[-1])
            if na == nb:
                continue
            edges.append({"from": na, "to": nb, "mode": "river", "km": round(rec["Length"] / 1000, 2),
                          "waterway": rec["Name"], "class": rec["Class"],
                          "status": CLASS_STATUS.get(rec["Class"], "unknown"), "from_year": None,
                          "evidence_period": [1000, 1348], "source": "inland", "record": f"inland:{sid}",
                          "root_source": ["inland_witnesses"], "licence": "CC BY 4.0"})
        river = {"nodes": nodes, "edges": edges,
                 "note": "navigable rivers c. 1000-1348; segment ends snapped to 200 m; same speed both ways"}
        out = {"waterways.geojson": {"type": "FeatureCollection", "features": feats}, "river_graph.json": river}
        gp = os.path.join(self.build, "gough", "travel_graph.json")
        if os.path.exists(gp):
            with open(gp) as f:
                g = json.load(f)
            comb = {"nodes": {**g["nodes"], **nodes}, "edges": list(g["edges"]) + edges,
                    "note": "Gough roads (about 1360, from_year gated) + rivers (c. 1000-1348) + transfers <= 5 km"}
            for sk, sv in g["nodes"].items():
                for nk, nv in nodes.items():
                    d = _km((sv["lon"], sv["lat"]), (nv["lon"], nv["lat"]))
                    if d <= TRANSFER_KM:
                        comb["edges"].append({"from": sk, "to": nk, "mode": "road", "km": round(max(d, 0.5), 2),
                                              "transfer": True, "status": "inferred", "source": "inland",
                                              "note": "landing within 5 km of a way station"})
            out["travel_graph_combined.json"] = comb
        return out


def _km(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def _slug(s):
    import re
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")
