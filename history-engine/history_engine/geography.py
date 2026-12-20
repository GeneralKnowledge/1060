"""Physical geography of places: what the land is like, apart from how anyone
fights on it.

A place has a mix of biomes (farmland, woodland, marsh, ...), a mix of relief
(flat, rolling, steep), and may have a river and a coast. From those this
module lists the *sites* that exist around the place: physical descriptors
such as "dense cover, dry, steep, no water" with the share of the surroundings
each takes up. It knows nothing about tactics. A military content pack says
which tactical terrain each kind of site makes (`military.terrain_for`), so a
pack for another period can read the same land differently.

Biomes and their properties are data (`data/geography_seed.json`), as are the
places. Every value carries the file's evidence status; land cover for the
11th century is an estimate, and says so.
"""

from __future__ import annotations

import json
import math
import os

DATA = os.path.join(os.path.dirname(__file__), "data", "geography_seed.json")


def _km(a, b) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


class Geography:
    def __init__(self, data: dict):
        self.data = data
        self.biomes, self.places = data["biomes"], data["places"]
        self.vocabulary = data["vocabulary"]
        for pid, p in self.places.items():
            assert set(p["biomes"]) <= set(self.biomes), f"{pid}: unknown biome"
            assert abs(sum(p["biomes"].values()) - 1) < 1e-6 and abs(sum(p["relief"].values()) - 1) < 1e-6, f"{pid}: shares must sum to 1"

    @classmethod
    def load(cls, path: str = DATA) -> "Geography":
        with open(path) as f:
            return cls(json.load(f))

    def near(self, point, max_km: float = 40) -> str | None:
        """The described place nearest to a (lon, lat) point, if one is close enough."""
        if point is None or not self.places:
            return None
        best = min(sorted(self.places), key=lambda k: _km(point, (self.places[k]["lon"], self.places[k]["lat"])))
        d = _km(point, (self.places[best]["lon"], self.places[best]["lat"]))
        return best if d <= max_km else None

    def sites(self, place: str) -> list[dict]:
        """Kinds of ground around a place, each with the share of the surroundings it covers.

        Biome and relief are combined as if independent, which is crude: it
        allows a steep marsh. A place on a river also has crossing sites.
        """
        p = self.places[place]
        cross = self.data.get("crossing_share", 0) if p.get("river") else 0
        out = []
        for b, sb in sorted(p["biomes"].items()):
            for r, sr in sorted(p["relief"].items()):
                base = {"place": place, "biome": b, "cover": self.biomes[b]["cover"], "wet": self.biomes[b]["wet"], "relief": r}
                out.append({**base, "water": "none", "share": sb * sr * (1 - cross)})
                if cross:
                    out.append({**base, "water": "river", "river": p["river"], "share": sb * sr * cross})
        return out

    def evidence(self, place: str) -> dict:
        return {"source": self.data.get("source"), "status": self.data.get("status"),
                "uncertainty": self.data.get("uncertainty"), "basis": self.places[place].get("basis")}

    def describe(self, site: dict) -> str:
        where = self.places[site["place"]]["name"]
        ground = {"flat": "level", "rolling": "rolling", "steep": "steep"}[site["relief"]]
        water = f" at a crossing of the {site['river']}" if site.get("water") == "river" else ""
        return f"{ground} {self.biomes[site['biome']]['name']} near {where}{water}"
