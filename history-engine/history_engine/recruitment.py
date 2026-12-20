"""Raising armies from settlements.

An army is the men its settlements owe and can equip, not a share of a
population split by fixed proportions. This module reads settlement rows
(households by class, annual value, goods; the shape `Economy.settlements_in`
returns) and a realm's military institutions from the content pack, and
returns contingents: so many men of a troop type from each settlement, under
a named obligation, behind a named holder.

Nothing about a period is in the code. The obligations, their rates, what kit
costs and who can pay for it are all in the pack (`institutions`,
`equipment.kit_cost_pence`, `rules.recruitment`).

Where a realm has no settlement records, `stand_in` builds one row from its
population estimate and says so on every contingent drawn from it.
"""

from __future__ import annotations

import math

PICK = {"low": 0, "typical": 1, "high": 2}


def _val(x, pick="typical"):
    return x[PICK[pick]] if isinstance(x, (list, tuple)) else x


def stand_in(pack: dict, polity: str, people: float, status: str = "generated") -> list[dict]:
    """One row standing for a whole realm whose settlements are not recorded."""
    r = pack["rules"]["recruitment"]
    households = people / r["household_size"]
    return [{"id": f"standin:{polity}", "name": f"all of {polity} (no settlement records)", "holder": None,
             "status": status, "stand_in": True, "households": households, "people": people,
             "by_class": {c: households * s for c, s in r["stand_in_class_shares"].items()},
             "goods_kg": households * r["stand_in_goods_kg_per_household"],
             "annual_value_pence": households * r["stand_in_value_per_household_pence"]}]


def institution(pack: dict, culture: str) -> dict:
    return pack["institutions"].get(culture, pack["institutions"]["default"])


def muster(pack: dict, culture: str, rows: list, service: str, pick: str = "typical") -> dict:
    """Men owed and equipped, by troop type, with the contingent each comes from.

    A levy on value raises one man per so many pence; the kit he gets is the
    best that the share of that value spent on arms will buy. A levy on
    households raises one man per so many households of the named classes;
    his kit is the best his household's goods will buy, and a settlement too
    poor for the cheapest kit sends no one. Rows without a recorded value or
    goods use the pack's averages and are flagged.
    """
    rules, cost = pack["rules"]["recruitment"], pack["equipment"]["kit_cost_pence"]
    units: dict[str, float] = {}
    contingents, unarmed, assumed = [], 0.0, 0
    for row in rows:
        households = row.get("households") or 0
        if households <= 0:
            continue
        value = row.get("annual_value_pence")
        if value is None:
            value, assumed = households * rules["stand_in_value_per_household_pence"], assumed + 1
        goods = row.get("goods_kg")
        if goods is None:
            goods = households * rules["stand_in_goods_kg_per_household"]
        purse = goods / households * rules["pence_per_kg_goods"]          # what one household could spend on arms
        for levy in institution(pack, culture)["levies"]:
            if service not in levy["service"]:
                continue
            per = _val(levy["per"], pick)
            if levy["from"] == "value":
                men, budget = value / per, per * rules["kit_share_of_value"]
            else:
                men, budget = sum(row.get("by_class", {}).get(c, 0) for c in levy["classes"]) / per, purse
            if men <= 0:
                continue
            kit = next((u for u in levy["kit"] if _val(cost[u], pick) <= budget), None)
            if kit is None:
                unarmed += men
                continue
            parts = {kit: men}
            bows = levy.get("bow_share", 0)
            if bows and "archers" in pack["units"] and _val(cost["archers"], pick) <= budget:
                parts = {kit: men * (1 - bows), "archers": men * bows}
            for u, n in parts.items():
                units[u] = units.get(u, 0.0) + n
                contingents.append({"settlement": row["id"], "holder": row.get("holder"), "levy": levy["name"], "unit": u,
                                    "men": n, "status": row.get("status", "unknown"), "stand_in": bool(row.get("stand_in"))})
    contingents = _pooled(contingents, {l["name"]: l["pool_by"] for l in institution(pack, culture)["levies"] if l.get("pool_by")})
    return {"units": units, "contingents": contingents, "men": sum(units.values()), "too_poor_to_arm": unarmed,
            "rows": len(rows), "rows_with_assumed_value": assumed, "stand_in": any(r.get("stand_in") for r in rows),
            "culture": culture, "service": service}


def _pooled(contingents: list, pools: dict) -> list:
    """Where a levy says `pool_by`, the fractions of a man owed by settlements
    that share that key (their holder, say) are pooled into whole men, sent
    from the settlements owing the largest fractions. The total is unchanged:
    at most one part-man is left per group. Stand-in rows and rows without the
    key are left as they are."""
    if not pools:
        return contingents
    out, groups = [], {}
    for c in contingents:
        key = c.get(pools.get(c["levy"], ""))
        if c["levy"] in pools and key and not c["stand_in"]:
            groups.setdefault((c["levy"], c["unit"], key), []).append(c)
        else:
            out.append(c)
    for members in groups.values():
        whole = {id(c): math.floor(c["men"]) for c in members}
        spare = sum(c["men"] for c in members) - sum(whole.values())
        for c in sorted(members, key=lambda c: (-(c["men"] - math.floor(c["men"])), str(c["settlement"]))):
            if spare <= 1e-9:
                break
            give = 1.0 if spare >= 1 - 1e-9 else spare
            whole[id(c)] += give
            spare -= give
        out += [{**c, "men": whole[id(c)], "pooled": True} for c in members if whole[id(c)] > 0]
    return out


def scaled(m: dict, factor: float) -> dict:
    """The share of a muster that actually turns out."""
    return {**m, "units": {u: n * factor for u, n in m["units"].items()},
            "contingents": [{**c, "men": c["men"] * factor} for c in m["contingents"]], "men": m["men"] * factor,
            "turnout": factor}


def losses_by_settlement(m: dict, before: dict, after: dict) -> dict:
    """Spread each troop type's losses over the settlements that sent it."""
    out: dict[str, float] = {}
    for c in m["contingents"]:
        b = before.get(c["unit"], 0)
        if b > 0:
            lost = c["men"] * (b - after.get(c["unit"], 0)) / b
            out[c["settlement"]] = out.get(c["settlement"], 0.0) + lost
    return {k: round(v, 1) for k, v in out.items()}


def cohorts(m: dict, polity: str, year: int, month: int | None = None) -> list[dict]:
    """The contingents of a muster as cohorts: groups of men from one settlement
    under one obligation, fighting as one troop type. `members` and `leader`
    are for whoever tracks named people; this module only counts men."""
    return [{"id": f"cohort:{polity}:{year}:{c['settlement']}:{c['levy']}:{c['unit']}".replace(" ", "_"),
             "settlement": c["settlement"], "polity": polity, "raised_year": year, "raised_month": month,
             "unit_type": c["unit"], "levy": c["levy"], "holder": c.get("holder"), "men": c["men"],
             "members": [], "leader": None, "stand_in": c.get("stand_in", False)} for c in m["contingents"] if c["men"] > 0]


def outcomes(pack: dict, groups: list, before: dict, after: dict, result: dict, side: str, battle_id: str, ground: dict) -> list[dict]:
    """What happened to each cohort in one battle. Losses follow the cohort's
    troop type; of those lost a share die and the rest are wounded; if the
    side broke, a share of the survivors scatter."""
    a = pack["rules"].get("aftermath", {"killed_share": 0.35, "scatter_if_routed": 0.5})
    routed = result.get("broken") == side
    out = []
    for g in groups:
        b = before.get(g["unit_type"], 0)
        share = (b - after.get(g["unit_type"], 0)) / b if b > 0 else 0.0
        lost = g["men"] * share
        out.append({"cohort": g["id"], "battle": battle_id, "present": round(g["men"], 1), "loss_share": round(share, 3),
                    "killed": round(lost * a["killed_share"], 1), "wounded": round(lost * (1 - a["killed_share"]), 1),
                    "fled": round((g["men"] - lost) * a["scatter_if_routed"], 1) if routed else 0.0,
                    "morale_end": result["morale"][side], "routed": routed, "ground": ground})
    return out


def go_home(pack: dict, army, days: float) -> dict:
    """Men whose term of service is over drift home. A levy with `term_days`
    loses a share of its men for every day the host has been out beyond it
    (`rules.campaign.leave_per_day_over_term`); a levy without a term stays.
    They are not casualties: nothing is written back to their settlements.
    Applied to the same host again later, only the further loss is taken.
    Returns men gone home by levy."""
    m = getattr(army, "muster", None)
    rate = (pack["rules"].get("campaign") or {}).get("leave_per_day_over_term")
    if not m or not rate:
        return {}
    levies = {l["name"]: l for l in institution(pack, m["culture"])["levies"]}
    kept = m.setdefault("kept", {})                  # share of each levy still with the host
    gone: dict[str, float] = {}
    for c in m["contingents"]:
        term = levies[c["levy"]].get("term_days")
        if term is None or days <= term:
            continue
        share = max(0.0, 1 - rate * (days - term))
        left = c["men"] * (1 - share / kept.get(c["levy"], 1.0)) if kept.get(c["levy"], 1.0) > 0 else 0.0
        if left <= 0:
            continue
        c["men"] -= left
        army.units[c["unit"]] = max(0.0, army.units.get(c["unit"], 0.0) - left)
        m["by_levy"][c["levy"]] = m["by_levy"].get(c["levy"], 0.0) - left
        gone[c["levy"]] = gone.get(c["levy"], 0.0) + left
    for name in gone:
        kept[name] = max(0.0, 1 - rate * (days - levies[name]["term_days"]))
    m["men"] = sum(army.units.values())
    return gone
