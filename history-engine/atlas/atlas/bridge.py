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

from .catalogue import ROOT, Event, load_events, load_effects, load_link_records, load_wikidata_links

ENTITIES = ROOT / "entities.json"


def load_entities() -> dict:
    return json.loads(ENTITIES.read_text(encoding="utf-8")) if ENTITIES.exists() else {}

KIND = {"battle": "battle"}


def _resolution(e: Event) -> str:
    if e.raw.get("circa") or e.raw.get("span"):
        return "interval" if e.raw.get("span", 0) >= 5 else "year"
    return e.start.resolution if e.start.resolution != "month" else "year"


def _link(cause: str, effect: str, link: str, records: dict) -> dict:
    r = records.get((cause, effect), {})
    return {"anchor": f"atlas:{cause}", "type": link, "basis": "inferred",
            "note": r.get("mechanism") or "Atlas curator's causal reading",
            "strength": r.get("strength"), "kind": r.get("kind"), "confidence": r.get("confidence"),
            "scope": r.get("scope", []), "alternatives": r.get("alternatives", []),
            "counterfactual": r.get("counterfactual")}


def _alive_in(polity: dict, year: int) -> bool:
    return any(sp[0]["from"] <= year <= sp[-1]["to"] for sp in polity.get("spans", []))


def to_overlay(events: list[Event] | None = None, links: dict | None = None,
               entities: dict | None = None, world: dict | None = None) -> dict:
    """world: an engine world (e.g. the frozen Europe 1000-1499 baseline). When given,
    each event needs its participant polities that the world holds and that are alive
    in the event's year (`alive`), so ending a state releases the events it takes part in."""
    from . import places as pl
    events = events if events is not None else load_events()
    links = links if links is not None else load_wikidata_links()
    entities = entities if entities is not None else load_entities()
    records = load_link_records()
    effects = load_effects()
    place = pl.load()
    locs = {r["id"]: r for r in place["locations"]}
    world_pol = (world or {}).get("polities", {})

    def ent_id(slug):
        q = entities.get(slug, {}).get("qid")
        return f"wd:{q}" if q else f"atlas:{slug}"
    anchors = []
    for e in sorted(events, key=lambda x: (x.start.key(), x.id)):
        wd = links.get(e.id, {})
        loc = locs.get(place["event_location"].get(e.id))
        clio = sorted({c for p in e.polities for c in place["polities"].get(p, [])})
        alive = sorted(c for c in clio if c in world_pol and _alive_in(world_pol[c], e.start.year))
        anchors.append({
            "id": f"atlas:{e.id}",
            "year": e.start.year,
            "kind": KIND.get(e.raw["family"], "event"),
            "subject": f"atlas:{e.id}",
            "text": f"{e.raw['name']}: {e.raw['outcome']}",
            # people the event IS (their own act): killing one releases it. Role holders
            # (commanders, signatories) are in data.roles; their death leaves the role open.
            "persons": sorted({entities[r["person"]]["qid"] for r in e.roles
                               if r["needed"] and entities.get(r["person"], {}).get("qid")}),
            "requires": [_link(c, e.id, link, records) for c, link in e.causes],
            "alive": alive,
            "evidence": {"source": "atlas:curator", "status": e.status,
                         "resolution": _resolution(e), "independent": False,
                         "wikidata": wd.get("qid"), "wikidata_date": wd.get("date")},
            "data": {"family": e.raw["family"], "tier": e.raw["tier"], "region": e.raw["region"],
                     "participants": [ent_id(p) for p in e.participants], "winner": e.raw.get("winner"),
                     "roles": [{"person": ent_id(r["person"]), "role": r["role"], "needed": r["needed"]}
                               for r in e.roles],
                     "location": loc["id"] if loc else None,
                     "held_by": pl.holder(loc, e.start.year) if loc else [],
                     "polities": clio,
                     "effects": [{k: v for k, v in r.items() if k != "event"} for r in effects.get(e.id, [])]},
        })
    return {
        "id": "world_events_atlas",
        "title": "World Events Atlas: major turning points, 1763 BCE to 1896",
        "note": ("Curated catalogue. Every causal link is an interpretation (basis inferred). "
                 "Dates are curator values; wikidata_date says whether Wikidata agrees."),
        "anchors": anchors,
    }
