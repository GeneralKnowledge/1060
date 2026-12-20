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


# What kind of witness a source is. Only the first four can establish a fact.
EVIDENCE_CLASSES = ("contemporary_document", "archaeology", "later_chronicle", "modern_scholarship",
                    "database", "tradition", "game", "derived", "unknown")
ESTABLISHING = ("contemporary_document", "archaeology", "later_chronicle", "modern_scholarship")
CLASS_OF_TYPE = {"reference_dataset": "database", "map_dataset": "database", "draft_dataset": "database",
                 "game_files": "game", "derived": "derived", "historical_narrative": "later_chronicle",
                 "inscription": "contemporary_document", "letter": "contemporary_document",
                 "archaeology": "archaeology", "curator": "modern_scholarship",
                 "religious_text": "tradition", "tradition": "tradition"}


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
    evidence_class: str = ""       # one of EVIDENCE_CLASSES; empty = worked out from evidence_type
    derives_from: tuple = ()       # ids of the sources this one transcribes, cites or copies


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

    # -- source independence ---------------------------------------------------
    def evidence_class(self, source_id: str) -> str:
        src = self.sources.get(source_id)
        if not src:
            return "unknown"
        return src.evidence_class or CLASS_OF_TYPE.get(src.evidence_type, "unknown")

    def parents(self, source_id: str) -> list[str]:
        src = self.sources.get(source_id)
        if not src:
            return []
        return list(dict.fromkeys(list(src.derives_from) + ([src.root_source] if src.root_source else [])))

    def roots(self, source_id: str) -> set[str]:
        """The underlying witnesses a source rests on: follow what it transcribes,
        cites or copies until nothing further is stated. A source that states no
        derivation is its own root."""
        out, seen, todo = set(), set(), [source_id]
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            up = self.parents(cur)
            if up:
                todo += up
            else:
                out.add(cur)
        return out

    def copy_chain(self, source_id: str) -> bool:
        """True when a database rests on another database."""
        return self.evidence_class(source_id) == "database" and \
            any(self.evidence_class(p) == "database" for p in self.parents(source_id))

    def witnesses(self, st: Statement) -> list[str]:
        """What a statement cites: its own `data.attested` list if it has one
        (a database row transcribing one charter), otherwise its source."""
        return list(st.data.get("attested") or [st.source])

    def support(self, statements: list) -> dict:
        """How much independent evidence stands behind a set of statements that
        say the same thing. Records that share any root are one group and count
        once. A group establishes something only if one of its roots is a
        contemporary document, archaeology, a later chronicle or modern
        scholarship: a database whose own sources are not stated, a game, a
        tradition or our own inference does not."""
        rooted = []
        for st in statements:
            if not st.independent:
                continue
            roots = set()
            for w in self.witnesses(st):
                roots |= self.roots(w)
            rooted.append(roots)
        groups: list[set] = []
        for roots in rooted:
            joined = [g for g in groups if g & roots]
            for g in joined:
                roots = roots | g
                groups.remove(g)
            groups.append(roots)
        classes = {r: self.evidence_class(r) for g in groups for r in g}
        established = [g for g in groups if any(classes[r] in ESTABLISHING for r in g)]
        return {"records": len(statements), "independent_records": len(rooted), "groups": len(groups),
                "repeats": len(rooted) - len(groups), "established_groups": len(established),
                "roots": {r: classes[r] for r in sorted(classes)},
                "unstated_roots": sorted(r for r, c in classes.items() if c in ("database", "unknown")),
                "database_copying": any(self.copy_chain(w) for st in statements for w in self.witnesses(st)),
                "corroborated": len(established) >= 2}

    def corroborating(self, statements: list) -> bool:
        """True when two or more groups of records with no shared root each rest
        on an establishing kind of evidence. Three databases repeating one
        charter are one group; two databases that do not say what they rest on
        are a consistency check, not corroboration."""
        return self.support(statements)["corroborated"]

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
