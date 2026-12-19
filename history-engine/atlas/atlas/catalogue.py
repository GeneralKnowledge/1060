"""Load and validate the World Events Atlas catalogue (see ../SCHEMA.md)."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "catalogue"
HYPOTHESES = ROOT / "hypotheses.toml"
WIKIDATA_LINKS = ROOT / "wikidata_links.json"

FAMILIES = {
    "battle", "campaign", "revolution", "state_formation", "state_fragmentation", "succession",
    "religious", "migration", "disaster", "economic", "technology", "exploration", "social", "treaty",
}
REGIONS = {
    "british_isles", "europe_west", "europe_central", "europe_east", "europe_north", "mediterranean",
    "balkans_anatolia", "middle_east", "iran", "central_asia_steppe", "south_asia", "china",
    "japan_korea", "southeast_asia", "africa_north", "africa_west", "africa_east",
    "africa_central_south", "americas_north", "americas_meso", "americas_andes", "americas_south",
    "oceania", "global",
}
LINKS = ("necessary", "triggering", "enabling", "contributing")
HARD = ("necessary", "triggering")
STATUSES = ("verified", "corroborated", "inferred", "unknown", "generated")
ENTITY_KINDS = {"p": "political_entity", "c": "character", "d": "dynasty", "g": "cultural_group",
                "i": "institution", "r": "religious_organisation"}
VALIDATION_PERIODS = [(-500, 200), (600, 900), (1000, 1300), (1300, 1600), (1600, 1900)]

_DATE = re.compile(r"^(-?\d{1,4})(?:-(\d{2}))?(?:-(\d{2}))?$")
_SLUG = re.compile(r"^[a-z0-9_]+$")
ALLOWED = {"id", "name", "aka", "family", "sub", "start", "end", "circa", "span", "region", "place",
           "enwiki", "tier", "sides", "actors", "winner", "causes", "factors", "resources", "outcome",
           "consequences", "debated", "status", "sources", "alternatives"}


@dataclass(frozen=True)
class Date:
    year: int
    month: int = 0
    day: int = 0

    @property
    def resolution(self) -> str:
        return "day" if self.day else "month" if self.month else "year"

    def key(self) -> tuple:
        return (self.year, self.month, self.day)


def parse_date(s: str) -> Date:
    m = _DATE.match(s)
    if not m:
        raise ValueError(f"bad date {s!r}")
    y = int(m.group(1))
    if y == 0:
        raise ValueError("there is no year 0; use -1 for 1 BCE")
    return Date(y, int(m.group(2) or 0), int(m.group(3) or 0))


@dataclass
class Event:
    id: str
    raw: dict
    file: str
    start: Date
    end: Date
    causes: list = field(default_factory=list)  # [(event id, link type)]

    def __getattr__(self, k):
        try:
            return self.__dict__["raw"][k]
        except KeyError as e:
            raise AttributeError(k) from e

    @property
    def participants(self) -> list:
        return [x for side in self.raw.get("sides", []) for x in side] + list(self.raw.get("actors", []))

    @property
    def polities(self) -> list:
        return [x for x in self.participants if x.startswith("p:")]

    @property
    def status(self) -> str:
        return self.raw.get("status", "inferred")

    @property
    def sources(self) -> list:
        return self.raw.get("sources", ["curator"])


def load_events(path: Path = CATALOGUE) -> list[Event]:
    events = []
    for f in sorted(path.glob("*.toml")):
        data = tomllib.loads(f.read_text(encoding="utf-8"))
        for raw in data.get("event", []):
            start = parse_date(raw["start"])
            end = parse_date(raw["end"]) if "end" in raw else start
            causes = []
            for c in raw.get("causes", []):
                eid, _, link = c.partition(":")
                causes.append((eid, link))
            events.append(Event(raw["id"], raw, f.name, start, end, causes))
    return events


def load_hypotheses(path: Path = HYPOTHESES) -> list[dict]:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("hypothesis", [])


def load_wikidata_links(path: Path = WIKIDATA_LINKS) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def validate(events: list[Event], hypotheses: list[dict] | None = None) -> list[str]:
    """Return a list of problems; empty means the catalogue is consistent."""
    errs: list[str] = []
    by_id: dict[str, Event] = {}
    for e in events:
        where = f"{e.file}:{e.id}"
        if e.id in by_id:
            errs.append(f"{where}: duplicate id")
        by_id[e.id] = e
        if not _SLUG.match(e.id):
            errs.append(f"{where}: id must be lower-case slug")
        for k in ("name", "family", "start", "region", "outcome", "tier", "enwiki"):
            if k not in e.raw:
                errs.append(f"{where}: missing {k}")
        extra = set(e.raw) - ALLOWED
        if extra:
            errs.append(f"{where}: unknown fields {sorted(extra)}")
        if e.raw.get("family") not in FAMILIES:
            errs.append(f"{where}: unknown family {e.raw.get('family')!r}")
        for r in e.raw.get("region", []):
            if r not in REGIONS:
                errs.append(f"{where}: unknown region {r!r}")
        if e.raw.get("tier") not in (1, 2, 3):
            errs.append(f"{where}: tier must be 1, 2 or 3")
        if e.end.key() < e.start.key():
            errs.append(f"{where}: ends before it starts")
        if e.status not in STATUSES:
            errs.append(f"{where}: unknown status {e.status!r}")
        if e.status == "verified" and e.sources == ["curator"]:
            errs.append(f"{where}: 'verified' needs a cited source, not the curator")
        if e.status == "generated":
            errs.append(f"{where}: generated records belong to the simulation, not the catalogue")
        for x in e.participants:
            kind, _, slug = x.partition(":")
            if kind not in ENTITY_KINDS or not _SLUG.match(slug):
                errs.append(f"{where}: bad participant {x!r}")
        if "winner" in e.raw:
            w = e.raw["winner"]
            if not (w == "inconclusive" or (isinstance(w, int) and 0 <= w < len(e.raw.get("sides", [])))):
                errs.append(f"{where}: winner must index sides")
        if e.raw.get("family") == "battle" and len(e.raw.get("sides", [])) < 2:
            errs.append(f"{where}: battle needs two sides")
    for e in events:
        for cid, link in e.causes:
            where = f"{e.file}:{e.id}"
            if link not in LINKS:
                errs.append(f"{where}: unknown link type {link!r} for {cid}")
            if cid == e.id:
                errs.append(f"{where}: causes itself")
            elif cid not in by_id:
                errs.append(f"{where}: unknown cause {cid!r}")
            elif by_id[cid].start.year > e.start.year:
                errs.append(f"{where}: cause {cid} starts after it ({by_id[cid].start.year} > {e.start.year})")
    errs += [f"cycle: {' -> '.join(c)}" for c in _cycles(by_id)]
    for h in hypotheses or []:
        if h.get("status") != "generated":
            errs.append(f"hypothesis {h.get('id')}: status must be 'generated'")
        for a in h.get("about", []):
            if a not in by_id:
                errs.append(f"hypothesis {h.get('id')}: unknown event {a!r}")
    return errs


def _cycles(by_id: dict) -> list:
    state, out = {}, []

    def visit(n, path):
        state[n] = 1
        for c, _ in by_id[n].causes:
            if c not in by_id:
                continue
            if state.get(c) == 1:
                out.append(path[path.index(c):] + [c] if c in path else [n, c])
            elif c not in state:
                visit(c, path + [c])
        state[n] = 2

    for n in by_id:
        if n not in state:
            visit(n, [n])
    return out


def effects(events: list[Event]) -> dict[str, list]:
    """event id -> [(effect id, link type)]: the reverse of `causes`."""
    out: dict[str, list] = {e.id: [] for e in events}
    for e in events:
        for c, link in e.causes:
            out.setdefault(c, []).append((e.id, link))
    return out


def downstream(events: list[Event], root: str, hard_only: bool = True) -> dict[str, list]:
    """Events reachable from `root` through effects, with the path that reaches each.
    hard_only: follow only necessary/triggering links (what the engine releases)."""
    eff = effects(events)
    seen = {root: [root]}
    queue = [root]
    while queue:
        n = queue.pop(0)
        for m, link in eff.get(n, []):
            if hard_only and link not in HARD:
                continue
            if m not in seen:
                seen[m] = seen[n] + [m]
                queue.append(m)
    seen.pop(root)
    return seen


def upstream(events: list[Event], root: str) -> list[tuple]:
    """Causal chain behind an event: [(depth, cause id, link type)] depth-first."""
    by_id = {e.id: e for e in events}
    out, seen = [], set()

    def walk(n, d):
        for c, link in by_id[n].causes:
            out.append((d, c, link))
            if c not in seen and c in by_id:
                seen.add(c)
                walk(c, d + 1)

    walk(root, 1)
    return out
