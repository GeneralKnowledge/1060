"""How word of an event reaches a place.

Generic and small: any chronicle entry that touches a polity starts where that
polity is, and travels to a listener at a speed set by the caller. It returns
when the news arrives and how far it came, which is what a model of rumour and
garbling needs. It does not decide what people believe: that belongs to the
people who hear it.

With a transport graph (`travel.Travel(graph, world)`) the news follows the
fastest open route and each item says so (`basis: routes`). Without one it
falls back to the great-circle distance between polity centroids at one speed
(`basis: straight_line`). News that has no open route does not arrive.
"""

from __future__ import annotations

import math

from .travel import Travel


def origin(entry: dict, world: dict):
    """Where an event happened: the first polity it names that has a position."""
    for pid in entry.get("entities", []):
        c = world["polities"].get(pid, {}).get("centroid")
        if c:
            return pid, c
    return None, None


def reaching(chronicle: list, world: dict, listener, since: int | None = None, until: int | None = None,
             statuses=("alternative", "generated"), travel: Travel | None = None, month: int | None = None) -> list[dict]:
    """News arriving at `listener` (a polity id, a graph node or a (lon, lat) point), in order of arrival.

    Each item carries the chronicle entry's id, so a local reaction can name the
    distant event as its cause and the chain stays unbroken.
    """
    travel = travel or Travel(None, world)
    out = []
    for e in chronicle:
        if e["status"] not in statuses or (since is not None and e["year"] < since) or (until is not None and e["year"] > until):
            continue
        pid, at = origin(e, world)
        if not at:
            continue
        j = travel.journey(pid, listener, "messenger", month, year=e["year"])
        if not j or j["days"] is None:
            continue
        out.append({"event": e["id"], "year": e["year"], "kind": e["kind"], "text": e["text"], "status": e["status"],
                    "from": pid, "km": j["km"], "days": j["days"], "basis": j["basis"], "modes": j["modes"],
                    "local": pid == listener, **{k: j[k] for k in ("later_evidence", "evidence_gap_years") if k in j}})
    return sorted(out, key=lambda n: (n["year"], n["days"], n["event"]))
