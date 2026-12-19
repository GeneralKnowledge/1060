"""Export the Atlas as a History Engine overlay (history_engine/chains format).

Each event becomes one anchor `atlas:<event id>` whose `requires` are its
causal links. The engine splits them itself: necessary and triggering links
release the anchor when the cause does not happen, contributing and enabling
links only mark it weakened.

People are reconciled to Wikidata (entities.json) and become `persons`: an
event needs every linked participant alive, so the engine's `kill_person`
intervention releases what that person would have done. Polities travel in
`data` as `wd:` ids; `alive` stays empty until they are joined to the
engine's Cliopatria polities (`clio:`), or every event would need a polity
the Atlas-only world does not contain.
"""

from __future__ import annotations

import json

from .catalogue import ROOT, Event, load_events, load_wikidata_links

ENTITIES = ROOT / "entities.json"


def load_entities() -> dict:
    return json.loads(ENTITIES.read_text(encoding="utf-8")) if ENTITIES.exists() else {}

KIND = {"battle": "battle"}


def _resolution(e: Event) -> str:
    if e.raw.get("circa") or e.raw.get("span"):
        return "interval" if e.raw.get("span", 0) >= 5 else "year"
    return e.start.resolution if e.start.resolution != "month" else "year"


def to_overlay(events: list[Event] | None = None, links: dict | None = None,
               entities: dict | None = None) -> dict:
    events = events if events is not None else load_events()
    links = links if links is not None else load_wikidata_links()
    entities = entities if entities is not None else load_entities()

    def ent_id(slug):
        q = entities.get(slug, {}).get("qid")
        return f"wd:{q}" if q else f"atlas:{slug}"
    anchors = []
    for e in sorted(events, key=lambda x: (x.start.key(), x.id)):
        wd = links.get(e.id, {})
        anchors.append({
            "id": f"atlas:{e.id}",
            "year": e.start.year,
            "kind": KIND.get(e.raw["family"], "event"),
            "subject": f"atlas:{e.id}",
            "text": f"{e.raw['name']}: {e.raw['outcome']}",
            # people who must be alive: removing one (kill_person) releases this event
            "persons": sorted({entities[p]["qid"] for p in e.participants
                               if p.startswith("c:") and entities.get(p, {}).get("qid")}),
            "requires": [{"anchor": f"atlas:{c}", "type": link, "basis": "inferred",
                          "note": "Atlas curator's causal reading"} for c, link in e.causes],
            "evidence": {"source": "atlas:curator", "status": e.status,
                         "resolution": _resolution(e), "independent": False,
                         "wikidata": wd.get("qid"), "wikidata_date": wd.get("date")},
            "data": {"family": e.raw["family"], "tier": e.raw["tier"], "region": e.raw["region"],
                     "participants": [ent_id(p) for p in e.participants], "winner": e.raw.get("winner")},
        })
    return {
        "id": "world_events_atlas",
        "title": "World Events Atlas: major turning points, 1763 BCE to 1896",
        "note": ("Curated catalogue. Every causal link is an interpretation (basis inferred). "
                 "Dates are curator values; wikidata_date says whether Wikidata agrees."),
        "anchors": anchors,
    }
