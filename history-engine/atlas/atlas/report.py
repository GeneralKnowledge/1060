"""Coverage report: what the Atlas holds, by period, region and family, and what is missing."""

from __future__ import annotations

from collections import Counter

from .catalogue import VALIDATION_PERIODS, Event, effects, load_events, load_wikidata_links


def period_of(year: int) -> str:
    for a, b in VALIDATION_PERIODS:
        if a <= year < b or (b == 1900 and year == 1900):
            return f"{_y(a)} to {_y(b)}"
    return "outside the validation periods"


def _y(y: int) -> str:
    return f"{-y} BCE" if y < 0 else f"{y}"


def coverage(events: list[Event] | None = None, links: dict | None = None) -> dict:
    events = events if events is not None else load_events()
    links = links if links is not None else load_wikidata_links()
    eff = effects(events)
    by_period = Counter(period_of(e.start.year) for e in events)
    by_region = Counter(r for e in events for r in e.raw["region"])
    by_family = Counter(e.raw["family"] for e in events)
    link_types = Counter(t for e in events for _, t in e.causes)
    wd = Counter("no item" if not links.get(e.id, {}).get("qid") else links[e.id]["date"] for e in events)
    battles = [e for e in events if e.raw["family"] == "battle"]
    return {
        "events": len(events),
        "tier": dict(sorted(Counter(e.raw["tier"] for e in events).items())),
        "by_period": dict(by_period.most_common()),
        "by_region": dict(by_region.most_common()),
        "by_family": dict(by_family.most_common()),
        "causal_links": sum(len(e.causes) for e in events),
        "link_types": dict(link_types.most_common()),
        "no_recorded_cause": sum(1 for e in events if not e.causes),
        "no_recorded_effect": sum(1 for e in events if not eff.get(e.id)),
        "isolated": sum(1 for e in events if not e.causes and not eff.get(e.id)),
        "with_outcome": sum(1 for e in events if e.raw.get("outcome")),
        "with_consequences": sum(1 for e in events if e.raw.get("consequences")),
        "with_resources": sum(1 for e in events if e.raw.get("resources")),
        "with_debate": sum(1 for e in events if e.raw.get("debated")),
        "with_alternatives": sum(1 for e in events if e.raw.get("alternatives")),
        "battles_with_winner": f"{sum(1 for e in battles if 'winner' in e.raw)}/{len(battles)}",
        "participants": len({p for e in events for p in e.participants}),
        "wikidata": dict(wd.most_common()),
        "wikidata_with_winner": sum(1 for v in links.values() if v.get("winner")),
        "statuses": dict(Counter(e.status for e in events)),
    }


def most_connected(events: list[Event], n: int = 10) -> list[tuple]:
    eff = effects(events)
    return sorted(((len(eff.get(e.id, [])), e.id) for e in events), reverse=True)[:n]
