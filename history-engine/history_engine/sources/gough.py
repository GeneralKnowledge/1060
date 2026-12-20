"""The Gough Map (about 1360): way stations, red lines with written mileages, and
the real roads under them, from Oksanen and Brookes (2024, ADS, CC BY 4.0) as
tabulated in Hotham, "The Gough Map, Measured" (Zenodo 24043678, CC BY 4.0).

Source chain: Gough Map (the witness) -> Oksanen and Brookes GIS (scholarly
reconstruction of the routes, using Roman roads, charters and road books) ->
Hotham 2026 (tables). Statements rest on the map itself (stations, lines,
written miles) or on the reconstruction (the road traces and their periods).

Road period codes from the database (key read by Hotham): 1 Roman road,
2 evidence before Domesday, 3 dated medieval evidence after Domesday,
4 other medieval evidence, 5 early modern road books only, 6 river, 0 undated.

Exports a travel graph in the shape `travel.Travel` reads: way stations as
nodes, red lines as road edges with km along the traced road.
"""

from __future__ import annotations

import csv
import json
import os
import zipfile

from ..evidence import Adapter, Assertion
from ..kb import Source
from ._zenodo import fetch_files

RECORD = "24043678"
ZIP = "gough-map_data_and_code.zip"
MAP_DATE = (1360, 0, 0)
PERIOD = {1: "roman", 2: "before_domesday", 3: "dated_medieval", 4: "other_medieval",
          5: "early_modern_only", 6: "river", 0: "undated"}
# Earliest period the road's own evidence speaks for (None = no medieval evidence).
EVIDENCE_FROM = {1: "roman (use in 1066 inferred)", 2: "by 1086", 3: "after 1086, dated", 4: "medieval, undated",
                 5: "early modern only", 6: "river", 0: None}
# Share of a red line's road km with Roman or pre-Domesday evidence needed to use it before 1360.
EARLY_SHARE = 0.8
# How firmly a traced road is known to have been in use in the Middle Ages.
PERIOD_STATUS = {2: "verified", 3: "verified", 4: "verified", 1: "inferred", 6: "inferred",
                 5: "inferred", 0: "unknown"}


class GoughAdapter(Adapter):
    id = "gough"
    name = "The Gough Map, about 1360 (Oksanen and Brookes 2024 via Hotham 2026)"
    dimensions = ("routes", "evidence_quality")
    regions = ("england", "wales", "scotland")
    period = (1350, 1370)

    def __init__(self, cache: str):
        super().__init__(cache)
        self.dir = os.path.join(cache, "zenodo", "gough")
        self.data = os.path.join(self.dir, "x", "gough-map", "data")

    def fetch(self):
        fetch_files(RECORD, [ZIP], self.dir)
        if not os.path.isdir(self.data):
            with zipfile.ZipFile(os.path.join(self.dir, ZIP)) as z:
                z.extractall(os.path.join(self.dir, "x"))
        return self.dir

    def available(self):
        return os.path.exists(os.path.join(self.data, "red_lines.csv"))

    def sources(self):
        return [
            Source("gough_map", "The Gough Map, about 1360 (Bodleian Library, MS. Gough Gen. Top. 16)",
                   "public domain (original)", True, "historical_record",
                   evidence_class="contemporary_document"),
            Source("gough_ads", "Oksanen and Brookes 2024, The Routes and Roads of the Gough Map: GIS "
                   "Database (ADS, doi:10.5284/1124312)", "CC BY 4.0", True, "map_dataset",
                   evidence_class="modern_scholarship", derives_from=("gough_map",)),
            Source("gough", "Hotham 2026, The Gough Map, Measured (Zenodo 24043678)", "CC BY 4.0", True,
                   "map_dataset", root_source="gough_map", evidence_class="database",
                   derives_from=("gough_ads",)),
        ]

    def _csv(self, name):
        with open(os.path.join(self.data, name), newline="") as f:
            return list(csv.DictReader(f))

    def entities(self):
        for r in self._csv("stations.csv"):
            if r["kind"] != "way station":
                continue
            yield (f"gough:station:{r['id']}", "settlement", r["name"],
                   {"county": r["county"], "region": r["region"]})

    def assertions(self):
        for r in self._csv("stations.csv"):
            if r["kind"] != "way station":
                continue
            yield Assertion(f"gough:station:{r['id']}", "way_station", "", "gough", f"stations/{r['id']}",
                            valid_from=MAP_DATE, resolution="decade", observed=MAP_DATE,
                            location={"lon": float(r["lon"]), "lat": float(r["lat"])},
                            spatial_resolution="settlement", evidence_kind="cartographic",
                            confidence={"high": "high", "med": "medium"}.get(r["conf"], "low"),
                            wording=r["note"], data={"map_label_legible": r["legibility"] == "1"})
        for r in self._csv("red_lines.csv"):
            shares = {PERIOD[int(k[1:])]: float(r[k]) for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p0")
                      if r.get(k) not in ("", None) and float(r[k]) > 0}
            miles = float(r["value"]) if r["value"] not in ("", None) else None
            yield Assertion(f"gough:station:{r['a']}", "route_to", f"gough:station:{r['b']}", "gough",
                            f"red_lines/{r['line']}", valid_from=MAP_DATE, resolution="decade",
                            observed=MAP_DATE, evidence_kind="cartographic",
                            confidence="medium" if r["faded"] == "True" else "high",
                            note=r["note"],
                            data={"mode": "road", "written_miles": miles,
                                  "straight_km": float(r["straight_km"]) if r["straight_km"] else None,
                                  "road_km": float(r["road_km"]) if r["road_km"] else None,
                                  "road_period_shares": shares,
                                  "main_period": PERIOD.get(int(r["main_period"])) if r["main_period"] else None,
                                  "segments": r["segments"].split()})
        with open(os.path.join(self.data, "roads.geojson")) as f:
            roads = json.load(f)["features"]
        for ft in roads:
            p = ft["properties"]
            code = int(p.get("p") or 0)
            yield Assertion(f"gough:road:{p['id']}", "road_segment", "", "gough", f"roads/{p['id']}",
                            status=PERIOD_STATUS.get(code, "unknown"), evidence_kind="scholarship",
                            attested=("gough_ads",), resolution="placeholder",
                            location={"geometry_ref": f"gough/roads.geojson#{p['id']}"},
                            spatial_resolution="traced road, simplified",
                            derivation=None if PERIOD_STATUS.get(code) == "verified" else {
                                "model": "road traced under a Gough Map red line",
                                "inputs": [PERIOD.get(code, "undated")],
                                "assumptions": "in use in the period of the map"},
                            note=p.get("c") or "",
                            data={"period": PERIOD.get(code, "undated"), "km": p.get("km"),
                                  "evidence_from": EVIDENCE_FROM.get(code),
                                  "map_ref": p.get("m")})

    def exports(self, kb):
        """travel_graph.json (stations and red lines) and roads.geojson (geometry for road_segment)."""
        nodes = {f"gough:station:{r['id']}": {"lon": float(r["lon"]), "lat": float(r["lat"]), "name": r["name"]}
                 for r in self._csv("stations.csv") if r["kind"] == "way station"}
        edges = []
        for r in self._csv("red_lines.csv"):
            a, b = f"gough:station:{r['a']}", f"gough:station:{r['b']}"
            if a not in nodes or b not in nodes:
                continue
            km = float(r["road_km"] or r["straight_km"] or 0) or None
            # The map dates the route to about 1360. Only a route running mostly on roads with
            # Roman or pre-Domesday evidence is let into earlier journeys (as an inference).
            early = sum(float(r[k] or 0) for k in ("p1", "p2"))
            edges.append({"from": a, "to": b, "mode": "road", "km": km,
                          "from_year": None if early >= EARLY_SHARE else MAP_DATE[0],
                          "pre_1066_share": round(early, 3),
                          "pre_1066_status": "inferred" if early >= EARLY_SHARE else "unknown",
                          "written_miles": float(r["value"]) if r["value"] else None,
                          "main_period": PERIOD.get(int(r["main_period"])) if r["main_period"] else None,
                          "source": "gough", "record": f"gough:red_lines/{r['line']}",
                          "status": "verified", "root_source": ["gough_map"], "licence": "CC BY 4.0",
                          "year": 1360, "resolution": "decade"})
        with open(os.path.join(self.data, "roads.geojson")) as f:
            roads = json.load(f)
        return {"travel_graph.json": {"nodes": nodes, "edges": edges,
                                      "note": "Gough Map red lines, about 1360; km along the traced road"},
                "roads.geojson": roads}
