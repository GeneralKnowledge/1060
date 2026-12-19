"""Export the Atlas as a History Engine overlay (history_engine/chains format).

Each event becomes one anchor `atlas:<event id>` whose `requires` are its
causal links. The engine splits them itself: necessary and triggering links
release the anchor when the cause does not happen, contributing and enabling
links only mark it weakened.

Participants are not yet reconciled to the engine's entity ids (`wd:Q…`,
`clio:<slug>`), so they travel in `data` and no `alive`/`persons` conditions
are set. That reconciliation is the entity-registry step.
"""

from __future__ import annotations

from .catalogue import Event, load_events, load_wikidata_links

KIND = {"battle": "battle"}


def _resolution(e: Event) -> str:
    if e.raw.get("circa") or e.raw.get("span"):
        return "interval" if e.raw.get("span", 0) >= 5 else "year"
    return e.start.resolution if e.start.resolution != "month" else "year"


def to_overlay(events: list[Event] | None = None, links: dict | None = None) -> dict:
    events = events if events is not None else load_events()
    links = links if links is not None else load_wikidata_links()
    anchors = []
    for e in sorted(events, key=lambda x: (x.start.key(), x.id)):
        wd = links.get(e.id, {})
        anchors.append({
            "id": f"atlas:{e.id}",
            "year": e.start.year,
            "kind": KIND.get(e.raw["family"], "event"),
            "subject": f"atlas:{e.id}",
            "text": f"{e.raw['name']}: {e.raw['outcome']}",
            "requires": [{"anchor": f"atlas:{c}", "type": link, "basis": "inferred",
                          "note": "Atlas curator's causal reading"} for c, link in e.causes],
            "evidence": {"source": "atlas:curator", "status": e.status,
                         "resolution": _resolution(e), "independent": False,
                         "wikidata": wd.get("qid"), "wikidata_date": wd.get("date")},
            "data": {"family": e.raw["family"], "tier": e.raw["tier"], "region": e.raw["region"],
                     "participants": e.participants, "winner": e.raw.get("winner")},
        })
    return {
        "id": "world_events_atlas",
        "title": "World Events Atlas: major turning points, 1763 BCE to 1896",
        "note": ("Curated catalogue. Every causal link is an interpretation (basis inferred). "
                 "Dates are curator values; wikidata_date says whether Wikidata agrees."),
        "anchors": anchors,
    }
