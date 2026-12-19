"""Historical knowledge base: what we believe, from whom, and how firmly.

Entities (characters, dynasties, political entities, titles, territories,
institutions) are separate objects. Everything said about them is a statement
with a validity period, a source and an evidence status. Statements are never
merged or overwritten: two sources that disagree are both kept.

Evidence status:
  verified      supported by a historical reference source
  corroborated  two or more independent sources agree
  inferred      reconstructed from dates, names or relationships
  unknown       not supported by any independent source (includes records that
                only a game or mod asserts: see `independent`)
  generated     created by the simulation
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

STATUSES = ("verified", "corroborated", "inferred", "unknown", "generated")
ENTITY_TYPES = ("character", "dynasty", "political_entity", "title", "territory", "settlement",
                "institution", "cultural_group", "religious_organisation", "group", "location")
# Source.evidence_type values. The last two never support a verified or
# corroborated statement on their own: a religious text or a later tradition
# is recorded as what it is, never promoted to established fact.
EVIDENCE_TYPES = ("reference_dataset", "map_dataset", "draft_dataset", "game_files", "derived",
                  "historical_narrative", "inscription", "archaeology", "letter", "curator",
                  "religious_text", "tradition")
UNPROMOTABLE = ("religious_text", "tradition")


@dataclass
class Source:
    id: str
    name: str
    licence: str
    independent: bool          # False = game- or mod-derived comparison material
    evidence_type: str         # one of EVIDENCE_TYPES
    visibility: str = "public"     # private = local comparison only, never exported or committed
    root_source: str = ""          # what the dataset itself derives from; two sources with one
                                   # root do not corroborate each other


@dataclass
class Statement:
    subject: str
    predicate: str
    object: str
    valid_from: tuple | None = None    # (y, m, d); m/d are 0 when unknown
    valid_to: tuple | None = None
    resolution: str = "year"           # of valid_from: day | year | decade | century | interval | placeholder
    to_resolution: str = ""            # of valid_to, when it differs
    observed: tuple | None = None      # when the source recorded it
    calendar: str = ""                 # e.g. "julian, year starts 25 March"
    location: dict | None = None       # {lon, lat} or {cell} or {geometry_ref}
    spatial_resolution: str = ""       # exact | settlement | region | cell size
    derived_from: dict | None = None   # for inferred/generated values: {model, inputs, assumptions}
    source: str = ""
    status: str = "unknown"
    confidence: str = "medium"         # high | medium | low | disputed
    independent: bool = True
    note: str = ""
    data: dict = field(default_factory=dict)


class KB:
    def __init__(self):
        self.sources: dict[str, Source] = {}
        self.entities: dict[str, dict] = {}
        self.statements: list[Statement] = []
        self._same: dict[str, str] = {}

    def add_source(self, s: Source):
        self.sources[s.id] = s

    def add_entity(self, eid: str, etype: str, name: str, **attrs):
        assert etype in ENTITY_TYPES, etype
        e = self.entities.setdefault(eid, {"type": etype, "name": name})
        e.update(attrs)

    def say(self, subject, predicate, obj, source, status, **kw) -> Statement:
        assert status in STATUSES, status
        src = self.sources[source]
        st = Statement(subject, predicate, obj, source=source, status=status,
                       independent=src.independent, **kw)
        # A record that only a game asserts can never be more than unknown.
        if not src.independent and st.status in ("verified", "corroborated"):
            raise ValueError("game-derived statement cannot be verified or corroborated")
        # Likewise a statement that rests only on religious texts or later tradition.
        cited = [self.sources[x] for x in st.data.get("attested", [])] or [src]
        if st.status in ("verified", "corroborated") and all(c.evidence_type in UNPROMOTABLE for c in cited):
            raise ValueError("a statement resting only on religious texts or tradition "
                             "cannot be verified or corroborated")
        self.statements.append(st)
        return st

    # Identity: same_as links are statements too (status inferred), so they can be inspected.
    def link(self, a: str, b: str, source: str, confidence: str, note: str):
        self.say(a, "same_as", b, source, "inferred", confidence=confidence, note=note)
        ra, rb = self.canon(a), self.canon(b)
        if ra != rb:
            keep, drop = sorted((ra, rb), key=lambda x: (not x.startswith("wd:"), x))
            self._same[drop] = keep

    def canon(self, eid: str) -> str:
        while eid in self._same:
            eid = self._same[eid]
        return eid

    def find(self, predicate=None, subject=None, obj=None, year=None):
        for s in self.statements:
            if predicate and s.predicate != predicate:
                continue
            if subject and self.canon(s.subject) != self.canon(subject):
                continue
            if obj and self.canon(s.object) != self.canon(obj):
                continue
            if year is not None:
                if s.valid_from and s.valid_from[0] > year:
                    continue
                if s.valid_to and s.valid_to[0] < year:
                    continue
            yield s

    def corroborating(self, statements: list) -> bool:
        """True when the statements come from two or more independent sources with different roots."""
        roots = {self.sources[s.source].root_source or s.source for s in statements if s.independent}
        return len(roots) >= 2

    def save(self, path: str, public_only: bool = False):
        """Write JSON lines. With `public_only`, private sources and everything
        that rests on them (their statements and identity links) are left out."""
        private = {k for k, s in self.sources.items() if s.visibility == "private"}

        def hidden(eid):
            return public_only and eid.split(":")[0] in private

        with open(path, "w") as f:
            for s in self.sources.values():
                if not (public_only and s.id in private):
                    f.write(json.dumps({"source": asdict(s)}) + "\n")
            for eid, e in self.entities.items():
                if not hidden(eid):
                    f.write(json.dumps({"entity": eid, **e}) + "\n")
            for s in self.statements:
                if public_only and (s.source in private or hidden(s.subject) or hidden(s.object)):
                    continue
                f.write(json.dumps({"statement": asdict(s)}) + "\n")
