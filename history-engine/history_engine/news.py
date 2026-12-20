"""How word of an event reaches a place.

Generic and small: any chronicle entry that touches a polity starts where that
polity is, and travels to a listener at a speed set by the caller. It returns
when the news arrives and how far it came, which is what a model of rumour and
garbling needs. It does not decide what people believe: that belongs to the
people who hear it.

Distances are great-circle between polity centroids, so they are rough. Routes,
seas and seasons are not modelled yet.
"""

from __future__ import annotations

import math

SPEED_KM_PER_DAY = 50          # a placeholder for mounted messengers and coastal shipping; not a measured figure


def km(a, b) -> float:
    """Great-circle distance between two (lon, lat) points."""
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def origin(entry: dict, world: dict):
    """Where an event happened: the first polity it names that has a position."""
    for pid in entry.get("entities", []):
        c = world["polities"].get(pid, {}).get("centroid")
        if c:
            return pid, c
    return None, None


def reaching(chronicle: list, world: dict, listener, since: int | None = None, until: int | None = None,
             statuses=("alternative", "generated"), speed: float = SPEED_KM_PER_DAY) -> list[dict]:
    """News arriving at `listener` (a polity id or a (lon, lat) point), in order of arrival.

    Each item carries the chronicle entry's id, so a local reaction can name the
    distant event as its cause and the chain stays unbroken.
    """
    here = world["polities"][listener]["centroid"] if isinstance(listener, str) else listener
    out = []
    for e in chronicle:
        if e["status"] not in statuses or (since is not None and e["year"] < since) or (until is not None and e["year"] > until):
            continue
        pid, at = origin(e, world)
        if not at:
            continue
        d = km(at, here)
        out.append({"event": e["id"], "year": e["year"], "kind": e["kind"], "text": e["text"], "status": e["status"],
                    "from": pid, "km": round(d), "days": math.ceil(d / speed), "local": pid == listener})
    return sorted(out, key=lambda n: (n["year"], n["days"], n["event"]))
