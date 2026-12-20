"""The calendar of one invasion: when it sets out, how long everything takes,
and what the waiting costs (stage 5: logistics, weather and seasons).

Nothing here knows a period or a people. The pack's `rules.campaign` gives the
months hosts set out in, how long a defender may spend gathering, how fast a
summons goes out and men walk in, how many days of food a host carries, and,
month by month, how much of its need a host can find in the country (`forage`)
and what share of working households the fields keep at home (`field_work`).
Travel times come from the travel layer, so a closed road or sea lane, or a
slow season on the route graph, changes the calendar.

The trade the calendar sets up: a defender who waits gathers the levies of a
wider country, and an invader kept waiting eats through what he carried. The
defender eats too, by the same rule, from the day he starts to gather. How
long the defender waits follows his commander's boldness; it is a decision,
not an optimum.
"""

from __future__ import annotations

import math


def month_after(month: int, days: float) -> int:
    return (month - 1 + int(days // 30)) % 12 + 1


def plan(rules: dict, travel, base, target, year: int, month: int, start, boldness: float) -> dict | None:
    """The calendar of an invasion of `target` from `base` setting out in
    `month`, against a host that is at `start` (a point or a place) when the
    news comes. None when the pack has no campaign rules or nothing is known
    about the way."""
    C = rules.get("campaign")
    if not C or travel is None:
        return None
    crossing = travel.invasion(base, target, year=year, month=month)
    if not crossing or crossing.get("days") is None:
        return None
    node = crossing.get("landing") or crossing.get("to")
    point = travel.point(node)
    start = travel.point(start) if start is not None else None
    if point is None or start is None:
        return None
    landed = month_after(month, crossing["days"])
    news = travel.journey(point, start, "messenger", landed, year) or {}
    march = travel.journey(start, point, "army", landed, year) or {}
    lo, hi = C["gather_days"]
    gather = lo + (1 - boldness) * (hi - lo)
    reach = gather / (1 / C["summons_km_per_day"] + 1 / C["muster_km_per_day"])
    waited = (news.get("days") or 0) + gather + (march.get("days") or 0)
    in_field = crossing["days"] + waited
    fought = month_after(month, in_field)
    short = max(0.0, in_field - C["carried_days"])
    forage = C["forage"][fought - 1]
    supply = max(rules["supply_floor"], 1 - C["supply_loss_per_day"] * short * (1 - forage))
    # the same rule for the defender: he is in the field from the day he starts to gather
    home_days = gather + (march.get("days") or 0)
    home_short = max(0.0, home_days - C["carried_days"])
    home_supply = max(rules["supply_floor"], 1 - C["supply_loss_per_day"] * home_short * (1 - forage))
    return {"basis": "calendar", "set_out_month": month, "crossing_days": crossing["days"], "crossing_km": crossing.get("km"),
            "landing": node, "landed_month": landed, "news_days": news.get("days"), "gather_days": round(gather, 1),
            "levy_reach_km": round(reach), "march_days": march.get("days"), "march_km": march.get("km"),
            "travel_basis": sorted({j.get("basis") for j in (crossing, news, march) if j.get("basis")}),
            "attacker_days_in_field": round(in_field, 1), "battle_month": fought, "carried_days": C["carried_days"],
            "days_short": round(short, 1), "forage": forage, "field_work": C["field_work"][fought - 1],
            "attacker_supply": round(supply, 3),
            "defender_days_in_field": round(home_days, 1), "defender_supply": round(home_supply, 3), "status": "generated",
            **({"later_evidence": True} if any(j.get("later_evidence") for j in (crossing, news, march)) else {})}


def field_share(rules: dict, levy: dict, month: int | None) -> float:
    """Share of a levy's men the season lets go. Only a levy counted on
    working households is held by field work; men kept on land value are not."""
    C = rules.get("campaign")
    if not C or month is None or levy.get("from") != "households":
        return 1.0
    return 1 - C["field_work"][month - 1]
