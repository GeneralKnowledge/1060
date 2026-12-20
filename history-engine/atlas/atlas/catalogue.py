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
LINK_RECORDS = ROOT / "links.toml"
EFFECTS = ROOT / "effects.toml"
EFFECT_KINDS = {"territory", "polity_created", "polity_ended", "ruler", "union", "treaty_obligation",
                "alliance", "claim", "population", "casualties", "prestige", "institution", "religion",
                "trade_route", "technology"}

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
           "consequences", "debated", "status", "sources", "alternatives", "needs"}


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
    def roles(self) -> list[dict]:
        """People in the event, split into person, role and whether the event is
        their own act. `needed` people are the event: if they die first, it does
        not happen. Everyone else holds a role (commander, signatory, ...) that
        someone else could fill, so their death only vacates the role.
        Default: the first person in `actors` is needed for families that are
        personal acts; an explicit `needs = [...]` overrides it."""
        people = [p for p in self.participants if p.startswith("c:")]
        if "needs" in self.raw:
            needed = set(self.raw["needs"])
        else:
            first = next((p for p in self.raw.get("actors", []) if p.startswith("c:")), None)
            needed = {first} if first and self.raw["family"] in PERSONAL_FAMILIES else set()
        in_sides = {x for side in self.raw.get("sides", []) for x in side}
        role = ROLE_BY_FAMILY.get(self.raw["family"], "leader")
        return [{"person": p, "role": "commander" if p in in_sides else role, "needed": p in needed}
                for p in people]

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


PERSONAL_FAMILIES = {"succession", "state_formation", "religious", "exploration", "technology",
                     "revolution", "social", "economic"}
ROLE_BY_FAMILY = {"succession": "claimant", "state_formation": "founder", "religious": "founder",
                  "exploration": "explorer", "technology": "inventor", "treaty": "signatory",
                  "revolution": "leader", "battle": "commander", "campaign": "commander"}
DEFINITIONAL = ("part_of", "actor_exists", "ends", "response")
PATHWAY = ("precondition", "pressure")
CONFIDENCE = {"high": 0.9, "medium": 0.7, "low": 0.4}
COUNTERFACTUAL = ("definitional", "hypothesised", "tested")


def load_link_records(path: Path = LINK_RECORDS) -> dict[tuple, dict]:
    """(cause, effect) -> link record (mechanism, strength, scope, confidence, ...)."""
    if not path.exists():
        return {}
    return {(r["cause"], r["effect"]): r
            for r in tomllib.loads(path.read_text(encoding="utf-8")).get("link", [])}


def load_effects(path: Path = EFFECTS) -> dict[str, list]:
    """event id -> applicable effects (world-state changes), kept apart from the
    descriptive `consequences` text."""
    out: dict[str, list] = {}
    if path.exists():
        for r in tomllib.loads(path.read_text(encoding="utf-8")).get("effect", []):
            out.setdefault(r["event"], []).append(r)
    return out


def validate_effects(events: list[Event], effects_by_event: dict[str, list]) -> list[str]:
    by_id = {e.id: e for e in events}
    errs = []
    for eid, rows in sorted(effects_by_event.items()):
        for r in rows:
            where = f"effect {eid}/{r.get('kind')}"
            if eid not in by_id:
                errs.append(f"{where}: unknown event")
                continue
            if r.get("kind") not in EFFECT_KINDS:
                errs.append(f"{where}: unknown kind")
            subj = r.get("subject", "")
            if ":" in subj and subj not in by_id[eid].participants:
                errs.append(f"{where}: subject {subj!r} is not a participant")
            if ":" not in subj and subj not in REGIONS:
                errs.append(f"{where}: subject {subj!r} is neither a participant nor a region")
            if r.get("when") not in ("start", "end") or r.get("applies") not in ("yes", "later"):
                errs.append(f"{where}: when must be start|end, applies yes|later")
            if r.get("status") not in STATUSES or r.get("status") == "generated":
                errs.append(f"{where}: bad status")
            m = r.get("magnitude")
            if m is not None and not (len(m) == 2 and m[0] <= m[1]):
                errs.append(f"{where}: magnitude must be [low, high]")
    return errs


def validate_links(events: list[Event], records: dict[tuple, dict]) -> list[str]:
    """Every listed cause has exactly one record that agrees with it, and a hard link
    is reserved for definitional relationships with a written mechanism."""
    errs = []
    listed = {(c, e.id): link for e in events for c, link in e.causes}
    for key in sorted(set(records) - set(listed)):
        errs.append(f"links.toml: {key[0]} -> {key[1]} is not a listed cause")
    for key, link in sorted(listed.items()):
        r = records.get(key)
        where = f"link {key[0]} -> {key[1]}"
        if r is None:
            errs.append(f"{where}: no record in links.toml")
            continue
        if r.get("type") != link:
            errs.append(f"{where}: type {r.get('type')!r} in links.toml, {link!r} in the catalogue")
        kind = r.get("kind")
        if link in HARD and kind not in DEFINITIONAL:
            errs.append(f"{where}: a {link} link must be {'/'.join(DEFINITIONAL)}, not {kind!r}")
        if link not in HARD and kind not in PATHWAY:
            errs.append(f"{where}: a {link} link must be {'/'.join(PATHWAY)}, not {kind!r}")
        if link in HARD and not r.get("mechanism"):
            errs.append(f"{where}: a hard link needs a mechanism")
        if not 0 < float(r.get("strength", 0)) <= 1:
            errs.append(f"{where}: strength must be in (0, 1]")
        if r.get("confidence") not in CONFIDENCE:
            errs.append(f"{where}: confidence must be one of {sorted(CONFIDENCE)}")
        if r.get("counterfactual") not in COUNTERFACTUAL:
            errs.append(f"{where}: counterfactual must be one of {COUNTERFACTUAL}")
        if r.get("counterfactual") == "tested" and not r.get("test"):
            errs.append(f"{where}: 'tested' needs a test reference")
    return errs


def pressure(events: list[Event], records: dict[tuple, dict], root: str,
             decay: float = 0.3, floor: float = 0.05) -> dict[str, tuple]:
    """Influence of `root` on later events through every link, fading with distance:

        P_n = P_0 * prod(C_i * S_i) * exp(-decay * d)

    C = confidence weight, S = link strength, d = number of links (P_0 = 1). The
    strongest path wins. Returns event -> (P_n, path) for P_n >= floor. This is a
    modifier on simulation odds, never a trigger. `decay` is a placeholder until it
    is fitted on held-out periods.
    """
    import heapq
    import math
    eff = effects(events)
    best = {root: (1.0, [root])}
    heap = [(-1.0, 0, root, [root], 1.0)]
    while heap:
        _, d, n, path, prod = heapq.heappop(heap)
        for m, _link in eff.get(n, []):
            r = records.get((n, m), {})
            p2 = prod * CONFIDENCE.get(r.get("confidence"), 0.4) * float(r.get("strength", 0.4))
            val = p2 * math.exp(-decay * (d + 1))
            if val >= floor and val > best.get(m, (0, None))[0]:
                best[m] = (val, path + [m])
                heapq.heappush(heap, (-val, d + 1, m, path + [m], p2))
    best.pop(root)
    return best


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
        for x in e.raw.get("needs", []):
            if x not in e.participants:
                errs.append(f"{where}: needs {x!r}, who is not a participant")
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
