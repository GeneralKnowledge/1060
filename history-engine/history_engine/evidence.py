"""Historical Evidence Adapter: one way in for every outside source.

Each source gets an adapter that turns its records into `Assertion`s. The
adapter registers the source chain (the dataset, the editions it copies, the
original witness) so the knowledge base can tell three records of one charter
from three independent witnesses. Loading converts assertions into knowledge
base statements without losing the source's own record id, its wording or
transcription reference, the date precision and calendar, or competing
readings.

Every load also says which readiness dimensions and regions it improves and
whether its evidence is independent, so a new integration can be judged by
what it adds rather than by how many rows it has.

Nothing an adapter reads is committed: raw files live in `data_cache/`
and outputs in `build/`, both ignored by git.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field

from .kb import ESTABLISHING, KB, Source

# The readiness dimensions (one score each, never averaged).
DIMENSIONS = ("polities", "rulers", "succession", "economy_demography", "events", "routes",
              "evidence_quality")

# What kind of evidence a single record is, independent of the dataset that carries it.
EVIDENCE_KINDS = ("documentary", "cartographic", "archaeological", "chronicle", "scholarship",
                  "database", "inference", "game")


@dataclass
class Assertion:
    """One claim from one source record, before it becomes a statement."""
    subject: str
    predicate: str
    object: str
    source: str                         # a registered Source id
    record: str                         # the source's own record id (row, line, entity URI)
    status: str = "verified"
    confidence: str = "medium"
    valid_from: tuple | None = None
    valid_to: tuple | None = None
    resolution: str = "year"
    to_resolution: str = ""
    observed: tuple | None = None
    calendar: str = ""
    location: dict | None = None
    spatial_resolution: str = ""
    evidence_kind: str = "documentary"
    wording: str = ""                   # original wording, or a reference to the transcription
    attested: tuple = ()                # specific witnesses this one record rests on
    derivation: dict | None = None      # {model, inputs, assumptions} for inferred values
    alternatives: str = ""              # shared key for competing readings of the same fact
    note: str = ""
    data: dict = field(default_factory=dict)


class Adapter:
    """Subclass per source. `available()` says whether the raw files are in the cache."""
    id = ""
    name = ""
    dimensions: tuple = ()
    regions: tuple = ()
    period: tuple = ()                  # (first year, last year) the source speaks about
    writes: tuple = ()                  # source ids whose statements go to the outputs (default: all)

    def __init__(self, cache: str):
        self.cache = cache

    def available(self) -> bool:
        raise NotImplementedError

    def sources(self) -> list[Source]:
        raise NotImplementedError

    def entities(self):
        """Yield (id, type, name, attrs)."""
        return iter(())

    def assertions(self):
        raise NotImplementedError

    def exports(self, kb: KB) -> dict:
        """Extra files for consumers: {filename: object}. Optional."""
        return {}


def to_statement(kb: KB, a: Assertion):
    assert a.evidence_kind in EVIDENCE_KINDS, a.evidence_kind
    data = dict(a.data)
    data["record"] = f"{a.source}:{a.record}"
    data["evidence_kind"] = a.evidence_kind
    if a.wording:
        data["wording"] = a.wording
    if a.attested:
        data["attested"] = list(a.attested)
    if a.alternatives:
        data["alternatives"] = a.alternatives
    return kb.say(a.subject, a.predicate, a.object, a.source, a.status, valid_from=a.valid_from,
                  valid_to=a.valid_to, resolution=a.resolution, to_resolution=a.to_resolution,
                  observed=a.observed, calendar=a.calendar, location=a.location,
                  spatial_resolution=a.spatial_resolution, derived_from=a.derivation,
                  confidence=a.confidence, note=a.note, data=data)


def load(kb: KB, adapter: Adapter) -> dict:
    """Register the source chain, add entities and statements, and report what the load adds."""
    for s in adapter.sources():
        kb.add_source(s)
    n_ent = 0
    for eid, etype, name, attrs in adapter.entities():
        kb.add_entity(eid, etype, name, **attrs)
        n_ent += 1
    first = len(kb.statements)
    for a in adapter.assertions():
        to_statement(kb, a)
    new = kb.statements[first:]
    return report(kb, adapter, new, n_ent)


def report(kb: KB, adapter: Adapter, statements: list, n_entities: int) -> dict:
    used = sorted({s.source for s in statements})
    roots = {}
    for sid in used:
        for r in kb.roots(sid):
            roots[r] = kb.evidence_class(r)
    for s in statements:
        for w in s.data.get("attested", ()):
            for r in kb.roots(w):
                roots[r] = kb.evidence_class(r)
    # A load made only of derived (or game) values adds no independent evidence, whatever its roots.
    own = {kb.evidence_class(sid) for sid in used}
    independent = any(c in ESTABLISHING for c in roots.values()) and not own <= {"derived", "game"}
    return {
        "adapter": adapter.id,
        "name": adapter.name,
        "entities": n_entities,
        "statements": len(statements),
        "by_predicate": dict(Counter(s.predicate for s in statements).most_common()),
        "by_status": dict(Counter(s.status for s in statements).most_common()),
        "by_evidence_kind": dict(Counter(s.data.get("evidence_kind") for s in statements).most_common()),
        "dimensions": list(adapter.dimensions),
        "regions": list(adapter.regions),
        "period": list(adapter.period),
        "sources": {sid: {"licence": kb.sources[sid].licence, "visibility": kb.sources[sid].visibility,
                          "derives_from": list(kb.sources[sid].derives_from)} for sid in used},
        "roots": roots,
        # Independent = the records rest on a document, archaeology, a chronicle or scholarship,
        # not only on a database or a game. Shared roots across adapters still count once.
        "independent_evidence": independent,
        "database_copying": any(kb.copy_chain(sid) for sid in used),
    }


def record_rows(kb: KB, statements) -> list[dict]:
    """Flat rows for consumers: each statement with its licence, visibility and roots."""
    rows = []
    for s in statements:
        src = kb.sources[s.source]
        rows.append({
            "subject": s.subject, "predicate": s.predicate, "object": s.object,
            "valid_from": s.valid_from, "valid_to": s.valid_to, "resolution": s.resolution,
            "observed": s.observed, "calendar": s.calendar, "location": s.location,
            "spatial_resolution": s.spatial_resolution, "status": s.status,
            "confidence": s.confidence, "source": s.source, "licence": src.licence,
            "visibility": src.visibility, "root_source": sorted(kb.roots(s.source)),
            "derived_from": s.derived_from, "note": s.note, "data": s.data,
        })
    return rows


def write_outputs(kb: KB, adapter: Adapter, rep: dict, out_dir: str, public_only: bool = True) -> dict:
    """build/evidence/<id>/: records.jsonl, entities.jsonl, report.json and any adapter exports."""
    d = os.path.join(out_dir, adapter.id)
    os.makedirs(d, exist_ok=True)
    private = {k for k, s in kb.sources.items() if s.visibility == "private"}
    mine = set(adapter.writes) or {s.id for s in adapter.sources()}
    sts = [s for s in kb.statements if s.source in mine and not (public_only and s.source in private)]
    paths = {}
    p = os.path.join(d, "records.jsonl")
    with open(p, "w") as f:
        for row in record_rows(kb, sts):
            f.write(json.dumps(row) + "\n")
    paths["records"] = p
    p = os.path.join(d, "entities.jsonl")
    prefix = adapter.id + ":"
    with open(p, "w") as f:
        for eid, e in kb.entities.items():
            if eid.startswith(prefix):
                f.write(json.dumps({"id": eid, **e}) + "\n")
    paths["entities"] = p
    for name, obj in adapter.exports(kb).items():
        p = os.path.join(d, name)
        with open(p, "w") as f:
            json.dump(obj, f)
        paths[name] = p
    p = os.path.join(d, "report.json")
    with open(p, "w") as f:
        json.dump(rep, f, indent=1)
    paths["report"] = p
    return paths
