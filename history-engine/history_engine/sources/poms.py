"""People of Medieval Scotland 1093-1371 (PoMS), from its RDF dump of May 2020
(King's Digital Lab data catalogue, CC BY-NC 4.0).

PoMS does not state facts about people; it records factoids: a place in a
document where something is said about one or more people, each person in a
role. This adapter keeps that shape. Every statement carries the PoMS factoid
id as its record, the document it comes from (traditional reference and PoMS
source id) and how the document names the person (original text and
translation), so a reader can go back to the charter.

Source chain: the documents (charters, brieves, agreements and seal matrices,
edited in RRS and elsewhere) -> PoMS database. Factoids from one document are
not independent of each other: `data.document` says which document, so
corroboration can count documents rather than rows.

What becomes a statement:
  located_at, part_of      places (coordinates are the project's modern identification: inferred)
  associated_with_place    person's lordship or base, as PoMS records it
  floruit                  computed by PoMS from the dated evidence (inferred)
  held_title               title or occupation factoids (role title-holder)
  related_to               relationship factoids, "[subject] is the [type] of [object]"
  transaction              one per legal act (gift, confirmation ...), with participants and possessions
  took_part_in             person -> transaction, with the role (grantor, witness, beneficiary ...)
  held_possession          possession factoids (role holder)

Dates: the factoid's own date, else its document's ("24 December 1165 X 1178"
becomes an interval 1165-1178). A transaction that the document only mentions
(not the document's own act) happened by the document's date: valid_to only.
Scottish documents use the Julian calendar.
"""

from __future__ import annotations

import os
import re
import zipfile
from collections import defaultdict

from ..evidence import Adapter, Assertion
from ..kb import Source

URL = ("https://data.kdl.kcl.ac.uk/dataset/fe2baf69-a0e1-492b-8206-2d06ba055806/resource/"
       "482fa506-fd82-4c88-9f7f-5854e8bb73a4/download/poms-triples-may2020.zip")
ZIP = "poms-triples-may2020.zip"
E = "https://www.poms.ac.uk/rdf/entity/"
V = "https://www.poms.ac.uk/rdf/ontology#"
CAL = "julian"
WEB = "https://www.poms.ac.uk/record/"

ROLE_TITLE, ROLE_SUBJ, ROLE_OBJ, ROLE_HOLDER = "Role/75", "Role/74", "Role/73", "Role/76"
INSTITUTION = {"HistoricalInstitution"}
GROUP = {"HistoricalMixedGenderGroup", "Group"}


def _short(uri):
    """'https://www.poms.ac.uk/rdf/entity/Person/12' -> 'Person/12'; ontology terms -> local name."""
    if uri.startswith(E):
        return uri[len(E):]
    return uri.rsplit("#", 1)[-1]


def _clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def _id(ref):
    """'Person/12' -> 'poms:person:12'."""
    kind, n = ref.split("/", 1)
    return f"poms:{kind.lower()}:{n}"


class PomsAdapter(Adapter):
    id = "poms"
    name = "People of Medieval Scotland 1093-1371 (PoMS RDF dump, May 2020)"
    dimensions = ("rulers", "succession", "polities", "economy_demography", "evidence_quality")
    regions = ("scotland", "northern_england")
    period = (1093, 1371)

    def __init__(self, cache: str):
        super().__init__(cache)
        self.dir = os.path.join(cache, "poms")
        self.data = os.path.join(self.dir, "x", "poms-triples")
        self._g = None

    def fetch(self):
        import urllib.request
        os.makedirs(self.dir, exist_ok=True)
        z = os.path.join(self.dir, ZIP)
        if not os.path.exists(z):
            urllib.request.urlretrieve(URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.join(self.dir, "x"))
        return self.dir

    def available(self):
        return os.path.exists(os.path.join(self.data, "main-data.ttl"))

    def sources(self):
        return [
            Source("scottish_documents", "Scottish charters, brieves, agreements and seal matrices 1093-1371 "
                   "(as edited in RRS and other editions)", "public domain (originals)", True,
                   "historical_record", evidence_class="contemporary_document"),
            Source("poms", "People of Medieval Scotland 1093-1371 (Beam, Bradley, Broun, Hamilton, Hammond "
                   "et al.), RDF dump May 2020", "CC BY-NC 4.0", True, "reference_dataset",
                   root_source="scottish_documents", evidence_class="database",
                   derives_from=("scottish_documents",)),
        ]

    # -- reading the RDF ---------------------------------------------------------
    def graph(self):
        """{ 'Factoid/1': {'hasSource': ['Source/9'], 'type': ['TransactionFactoid'], ...}, ...}"""
        if self._g is not None:
            return self._g
        import pyoxigraph as ox  # optional dependency, only needed for this adapter
        g: dict = defaultdict(lambda: defaultdict(list))
        for name in ("main-data.ttl", "geographic-data.ttl"):
            for t in ox.parse(path=os.path.join(self.data, name), format=ox.RdfFormat.TURTLE):
                s = t.subject.value
                if not s.startswith(E):
                    continue
                o = t.object
                val = _short(o.value) if isinstance(o, ox.NamedNode) else o.value
                g[_short(s)][_short(t.predicate.value)].append(val)
        self._g = g
        return g

    @staticmethod
    def _one(node, key, default=""):
        v = node.get(key)
        return v[0] if v else default

    def _name(self, ref):
        n = self.graph().get(ref, {})
        return _clean(self._one(n, "hasName") or self._one(n, "hasPersonDisplayName"))

    def _date(self, node):
        """(valid_from, valid_to, resolution, to_resolution) from the From/To fields, or None."""
        def num(k):
            v = self._one(node, k)
            try:
                return int(v) if v else 0
            except ValueError:
                return 0
        y = num("hasFromYear")
        if not y:
            return None
        m, d = num("hasFromMonth"), num("hasFromDay")
        res = "day" if d else "month" if m else "year"
        ty = num("hasToYear")
        if ty and (ty, num("hasToMonth"), num("hasToDay")) != (y, m, d):
            tm, td = num("hasToMonth"), num("hasToDay")
            return (y, m, d), (ty, tm, td), "interval", "day" if td else "month" if tm else "year"
        return (y, m, d), None, res, ""

    # -- entities ------------------------------------------------------------------
    def entities(self):
        g = self.graph()
        for ref, n in g.items():
            kind = ref.split("/", 1)[0]
            types = set(n.get("type", ()))
            if kind == "Person":
                etype = "institution" if types & (INSTITUTION | GROUP) else "character"
                attrs = {"kind": ("institution" if types & INSTITUTION else "group" if types & GROUP else
                                  "female" if "HistoricalFemale" in types else "male"),
                         "url": self._one(n, "hasAssociatedWebpage") or WEB + "person/" + ref.split("/")[1]}
                fs, fe = self._one(n, "hasFloruitStartYr"), self._one(n, "hasFloruitEndYr")
                if fs and fs != "0":
                    attrs["floruit"] = [int(fs), int(fe or fs)]
                if n.get("hasLinkToPoNE"):
                    attrs["pone"] = self._one(n, "hasLinkToPoNE")
                yield _id(ref), etype, _clean(self._one(n, "hasPersonDisplayName")), attrs
            elif kind == "Place":
                level = self._one(n, "hasLevel")
                etype = "territory" if level == "0" else "settlement"
                yield _id(ref), etype, _clean(self._one(n, "hasName")), {
                    "area": _clean(self._one(n, "hasUtilTopAncestor")),
                    "note": "area = modern (pre-1975) county or country, not a medieval unit"}
            elif kind == "TitleType":
                yield _id(ref), "title", _clean(self._one(n, "hasName")), {}

    # -- statements ------------------------------------------------------------------
    def _document(self, sref):
        s = self.graph().get(sref, {})
        lang = self._one(s, "hasLanguage")
        doc = {"id": sref, "ref": _clean(self._one(s, "hasSourceTrad")),
               "hammond": self._one(s, "hasHammondNumber"),
               "language": lang.split("/", 1)[-1] if lang else ""}
        if s.get("isOrigContemp"):
            doc["original_contemporary"] = True
        return doc

    def assertions(self):
        g = self.graph()
        refs = defaultdict(list)          # factoid -> [person references]
        prefs = defaultdict(list)         # factoid -> [possession references]
        for ref, n in g.items():
            if ref.startswith("PersonReference/"):
                for f in n.get("hasFactoid", ()):
                    refs[f].append(n)
            elif ref.startswith("PossessionReference/"):
                for f in n.get("hasFactoid", ()):
                    prefs[f].append(n)
        for ref, n in g.items():
            kind = ref.split("/", 1)[0]
            if kind == "Place":
                yield from self._place(ref, n)
            elif kind == "Person":
                yield from self._person(ref, n)
            elif kind == "Factoid":
                yield from self._factoid(ref, n, refs.get(ref, []), prefs.get(ref, []))

    def _place(self, ref, n):
        lat, lon = self._one(n, "hasGeographicLatitude"), self._one(n, "hasGeographicLongitude")
        if not lat:
            m = re.match(r"POINT\(([-\d.]+) ([-\d.]+)\)", self._one(n, "hasGeoData"))
            if m:
                lon, lat = m.groups()
        if lat and lon:
            yield Assertion(_id(ref), "located_at", "", "poms", ref, status="inferred", confidence="medium",
                            location={"lon": float(lon), "lat": float(lat)}, spatial_resolution="settlement",
                            evidence_kind="scholarship",
                            derivation={"model": "PoMS place identification",
                                        "inputs": ["place-name in the documents"],
                                        "assumptions": "the medieval place lies at the identified modern one"})
        if n.get("hasParent"):
            yield Assertion(_id(ref), "part_of", _id(self._one(n, "hasParent")), "poms", ref,
                            evidence_kind="scholarship", note="PoMS place hierarchy (modern areas)")

    def _person(self, ref, n):
        for p in n.get("linkedToPlace", ()):
            yield Assertion(_id(ref), "associated_with_place", _id(p), "poms", ref, evidence_kind="scholarship",
                            note="PoMS editorial link (lordship, base or origin)")
        fs, fe = self._one(n, "hasFloruitStartYr"), self._one(n, "hasFloruitEndYr")
        if fs and fs != "0":
            yield Assertion(_id(ref), "floruit", "", "poms", ref, status="inferred", confidence="medium",
                            valid_from=(int(fs), 0, 0), valid_to=(int(fe or fs), 0, 0), resolution="interval",
                            to_resolution="year", calendar=CAL, evidence_kind="inference",
                            derivation={"model": "PoMS floruit", "inputs": ["dated factoids naming the person"],
                                        "assumptions": "first and last dated mention"})

    def _factoid(self, ref, n, prs, pos):
        g = self.graph()
        types = set(n.get("type", ()))
        sref = self._one(n, "hasSource")
        doc = self._document(sref) if sref else {}
        date = self._date(n) or (self._date(g.get(sref, {})) if sref else None)
        if date is None:
            vf = vt = None
            res, tres, dnote = "placeholder", "", "undated"
        else:
            vf, vt, res, tres = date
            dnote = ""
        firm = _clean(self._one(n, "hasFirmDate") or self._one(g.get(sref, {}), "hasFirmDate"))
        common = dict(source="poms", record=ref, calendar=CAL, evidence_kind="documentary",
                      confidence="high" if n.get("isFirmDate") else "medium")
        desc = _clean(self._one(n, "hasShortDesc"))
        base = {"document": doc, "date_text": firm, "summary": desc}
        if doc.get("language") == "Entered_from_an_English_summary":
            base["entered_from_summary"] = True

        def when(primary=True):
            if primary or vf is None:
                return dict(valid_from=vf, valid_to=vt, resolution=res, to_resolution=tres, note=dnote)
            # Mentioned, not made, by the document: it had happened by the document's latest date.
            return dict(valid_from=None, valid_to=vt or vf, resolution="placeholder",
                        to_resolution=tres or res,
                        note="mentioned in a later document: happened by its date")

        def wording(pr):
            return _clean(self._one(pr, "hasOriginalText"))

        def person(pr):
            return _id(self._one(pr, "referencesPerson"))

        if "TitleOccupationFactoid" in types:
            title = self._one(n, "hasTitleType")
            for pr in prs:
                if self._one(pr, "hasRole") != ROLE_TITLE or not title:
                    continue
                yield Assertion(person(pr), "held_title", _id(title), wording=wording(pr),
                                data={**base, "title": self._name(title),
                                      "named_as": _clean(self._one(pr, "hasNameTranslation"))},
                                **when(), **common)
        elif "RelationshipFactoid" in types:
            rt = self._one(n, "hasRelationship")
            meta = self._one(g.get(rt, {}), "hasMetatype")
            subs = [pr for pr in prs if self._one(pr, "hasRole") == ROLE_SUBJ]
            objs = [pr for pr in prs if self._one(pr, "hasRole") == ROLE_OBJ]
            for s in subs:
                for o in objs:
                    yield Assertion(person(s), "related_to", person(o), wording=wording(s),
                                    alternatives=f"poms:rel:{min(person(s), person(o))}:{max(person(s), person(o))}",
                                    data={**base, "relationship": self._name(rt),
                                          "kind": self._name(meta) if meta else ""},
                                    **when(), **common)
        elif "TransactionFactoid" in types:
            primary = bool(n.get("isPrimary"))
            tt = self._one(n, "isTransactionType")
            tid = _id(ref).replace("poms:factoid:", "poms:transaction:")
            people = [{"person": person(pr), "role": self._name(self._one(pr, "hasRole")),
                       "order": int(self._one(pr, "hasOrderNo") or 0), "wording": wording(pr)}
                      for pr in prs if pr.get("referencesPerson")]
            possessions = [self._possession(self._one(pp, "referencesPossession")) for pp in pos]
            yield Assertion(tid, "transaction", _id(tt) if tt else "", wording=desc,
                            data={**base, "type": self._name(tt), "made_by_document": primary,
                                  "participants": people, "possessions": possessions,
                                  "places": [_id(p) for p in n.get("hasPlace", ())]},
                            **when(primary), **common)
            for p in people:
                yield Assertion(p["person"], "took_part_in", tid, wording=p["wording"],
                                data={"role": p["role"], "order": p["order"], "type": self._name(tt),
                                      "document": doc},
                                **when(primary), **common)
        elif "PossessionFactoid" in types:
            for pr in prs:
                if self._one(pr, "hasRole") != ROLE_HOLDER:
                    continue
                for pp in pos:
                    p = self._possession(self._one(pp, "referencesPossession"))
                    yield Assertion(person(pr), "held_possession", p["id"], wording=wording(pr),
                                    data={**base, "possession": p}, **when(), **common)

    def _possession(self, ref):
        n = self.graph().get(ref, {})
        cls = [t for t in n.get("type", ()) if t.startswith("Possession") and t != "Possession"]
        return {"id": _id(ref) if ref else "", "name": _clean(self._one(n, "hasName")),
                "class": cls[0] if cls else "", "place": _id(self._one(n, "hasPlace")) if n.get("hasPlace") else ""}
