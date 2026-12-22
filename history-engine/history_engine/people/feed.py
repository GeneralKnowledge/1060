"""The world feed: what the History Engine's chronicle means for one village.

Reads a run's chronicle (recorded, alternative or generated) and returns the
items the village can be touched by, each with when it happens, when news of it
arrives and by which channel, what it claims (who is king, who won), and a
pack-defined garbled version that word of mouth can turn it into. Items keep
the chronicle id, so a villager's reaction names the distant event as its cause
and the chain stays unbroken back to the intervention.

Realm events (the village's own kingdom) arrive by the lord's messenger or a
summons. Events in neighbouring polities arrive through `news.reaching` (the
engine thread's distance-and-delay model) and by travellers, so they are more
likely to be garbled.
"""

from __future__ import annotations

import math
import re

from .. import news as enews
from .village import unit

REIGN = re.compile(r":reign:([^:]+):")


def rulers_elsewhere(world: dict, chronicle: list, realm: set) -> set:
    out = set()
    for pid, pol in world["polities"].items():
        if pid not in realm:
            out.update(r["person"] for r in pol.get("reigns", []))
    for e in chronicle:
        if e["kind"] == "reign_start" and not (set(e.get("entities", [])) & realm):
            m = REIGN.search(e["id"] + ":" + str(e.get("subject", "")))
            if m:
                out.add(m.group(1))
    return out


def village_cohort(b: dict, side: str | None, settlement: str | None, people: float | None = None) -> dict | None:
    """The village's own contingent in an engine battle: its cohorts (men by levy and troop type), what
    happened to them, and the campaign calendar, summed over the village's cohorts on the realm's side."""
    if not side or not settlement:
        return None
    r = (b.get("raised") or {}).get(side) or {}
    mine = [c for c in r.get("cohorts", []) if c["settlement"] == settlement]
    if not mine:
        return None
    ids = {c["id"] for c in mine}
    outs = [o for o in r.get("outcomes", []) if o["cohort"] in ids]
    tot = lambda k: round(sum(o[k] for o in outs), 1)
    cal = b.get("calendar") or {}
    return {"cohorts": sorted(ids), "men": round(sum(c["men"] for c in mine), 1),
            "engine_people": people,
            "levies": sorted({c["levy"] for c in mine}), "units": sorted({c["unit_type"] for c in mine}),
            "raised_month": next((c["raised_month"] for c in mine if c.get("raised_month")), None),
            "present": tot("present"), "killed": tot("killed"), "wounded": tot("wounded"), "fled": tot("fled"),
            "routed": any(o["routed"] for o in outs),
            "calendar": {k: cal[k] for k in ("set_out_month", "battle_month", "march_days", "gather_days", "days_in_field",
                                             "levy_reach_km") if k in cal}}


def build(chronicle: list, world: dict, pack: dict, people: dict, battles: list | None = None,
          settlement: str | None = None, settlement_people: float | None = None, travel=None) -> list[dict]:
    pk, nw = pack["pack"], pack["news"]
    realm = set(pk["realm"])
    rec_tab = pack.get("recorded", {})
    y0, y1 = int(pk["start"][:4]), int(pk["end"][:4])
    here = (pk["place"]["lon"], pk["place"]["lat"])
    foreign_rulers = rulers_elsewhere(world, chronicle, realm)
    name = lambda q: people.get(q, {}).get("name", q)
    king, king_id = "", ""
    foreign_line: set = set()
    out = []
    gen_battles = [b for b in (battles or [])]
    bi = 0
    # distant news: delay from the engine's model, from the listed neighbours only
    far = {n["event"]: n for n in enews.reaching(chronicle, world, here, since=y0, until=y1,
                                                  statuses=("recorded", "alternative", "generated"), travel=travel)
           if n["from"] in set(nw["neighbours"]) and n["kind"] in nw["kinds"]}
    for e in chronicle:
        if not (y0 <= e["year"] <= y1):
            continue
        ents = set(e.get("entities", []))
        is_realm = bool(ents & realm) or e["id"] in rec_tab or (e["status"] == "recorded" and "England" in e["text"]
                                                                  and e["kind"] in ("war_start", "battle", "claim"))
        item = None
        if is_realm and e["kind"] == "reign_start":
            m = REIGN.search(e["id"] + ":" + str(e.get("subject", "")))
            q = m.group(1) if m else ""
            father = people.get(q, {}).get("father")
            foreign = q in foreign_rulers or q in foreign_line or father in foreign_line
            if foreign:
                foreign_line.add(q)
            prev, prev_id = king, king_id
            king, king_id = name(q), q
            conquest = foreign and prev and prev_id not in foreign_line
            item = dict(tags=["new_king"] + (["foreign_king"] if foreign else []), channel="messenger",
                        claims={"king": king, "foreign_king": int(foreign)}, king=king, foreign=foreign,
                        short=f"{king} is king",
                        rumour={"claims": {"king": prev}, "text": f"they say {prev} is alive and will come back"} if conquest else None)
            prev_id = q
        elif is_realm and e["kind"] == "claim":
            item = dict(tags=["danger"], channel="traveller", claims={"danger": 1}, keep=12,
                        short=e["text"].rstrip("."), rumour={"claims": {"danger": 1}, "text": "a fleet is coming"})
        elif is_realm and e["kind"] == "war_start":
            item = dict(tags=["war", "danger"], channel="messenger", claims={"war": 1}, keep=18, short=e["text"].rstrip("."),
                        rumour={"claims": {"war": 1}, "text": "the whole south coast is burning"})
        elif is_realm and e["kind"] == "battle":
            t = rec_tab.get(e["id"], {})
            b = None
            if e["status"] == "generated" and bi < len(gen_battles):
                b, bi = gen_battles[bi], bi + 1
            won = int(t["realm_won"]) if "realm_won" in t else int(bool(king) and e["text"].startswith(king.split()[0]))
            if b is not None:
                side = "defender" if b["defender"] == king_id else "attacker" if b["attacker"] == king_id else None
                won = int(side is not None and b["winner"] == side)
                loss = b["loss_share"][side] if side else 0.2
                coh = village_cohort(b, side, settlement, settlement_people)
            else:
                loss = t.get("loss", 0.3 if not won else 0.1)
                coh = None
            item = dict(tags=["battle"], channel="traveller", claims={"realm_won": won}, loss=loss,
                        short=e["text"].split(":")[0].rstrip("."),
                        army_near=t.get("army_near", 0.0 if won else nw["army_near_default"]),
                        army_text=t.get("army_text", "An army passes through the district, taking food as it goes."),
                        rumour={"claims": {"realm_won": 1 - won},
                                "text": "the English won after all" if not won else "the English were beaten"})
            item["levy_weight"] = t.get("levy", nw["levy_default"])
            if coh is not None:                  # the engine raised men from this village: they are the levy
                item["cohort"] = coh
                item["levy_weight"] = 1.0
                if coh["calendar"].get("battle_month"):
                    item["unit"] = unit(e["year"], coh["calendar"]["battle_month"])
                    item["note"] = "month from the engine's campaign calendar"
            elif b is not None:                  # the engine raised no one from here for this battle
                item["levy_weight"] = 0.0
        elif is_realm and e["kind"] == "peace":
            item = dict(tags=["peace"], channel="messenger", claims={"war": 0}, short=e["text"].rstrip("."), rumour=None)
        elif e["id"] in far:
            n = far[e["id"]]
            threat = bool(ents & realm) or "England" in e["text"]
            item = dict(tags=["foreign_news"] + (["danger"] if threat and e["kind"] in ("claim", "war_start") else []),
                        channel="traveller", claims={"overseas": e["kind"]}, short=e["text"].rstrip("."), keep=12,
                        km=n["km"], days=n["days"],
                        rumour={"claims": {"overseas": e["kind"], "danger": 1}, "text": nw["overseas_rumour"]}
                        if e["kind"] in ("claim", "war_start", "battle", "reign_start") else None)
        if item is None:
            continue
        t = rec_tab.get(e["id"], {})
        if "date" in t:
            y, mo = map(int, t["date"].split("-"))
            u = unit(y, mo)
        else:
            u = item.get("unit")
        item.update(id=e["id"], text=e["text"], status=e["status"], year=e["year"], unit=u)
        out.append(item)
    # months for year-only entries: spread in chronicle order within the year, after any dated entry before them
    by_year: dict = {}
    for it in out:
        by_year.setdefault(it["year"], []).append(it)
    for y, items in by_year.items():
        last = unit(y, 1)
        n = len(items)
        for i, it in enumerate(items):
            if it["unit"] is None:
                it["unit"] = max(last, unit(y, 1 + int(11 * i / max(1, n))))
                it["note"] = "month assumed (the record gives the year)"
            last = it["unit"]
    final = []
    for it in out:
        ch = pack["channels"][it["channel"]]
        delay = math.ceil(it["days"] / 30) if "days" in it else ch.get("delay", 1)
        it["arrives"] = it["unit"] + delay
        if "battle" in it["tags"] and it.get("levy_weight", 0) > 0:
            coh = it.get("cohort") or {}
            when = it["unit"] - 1
            if coh.get("raised_month"):           # summoned when the engine raised the cohort, before the battle
                when = min(unit(it["year"], coh["raised_month"]), it["unit"] - 1)
            lv = {"id": it["id"] + ":levy", "text": f"The fyrd is summoned ({it['short']}).", "status": it["status"],
                  "tags": ["levy"], "channel": "summons", "claims": {"levy": 1}, "short": "the fyrd is summoned",
                  "unit": when, "arrives": when, "battle": it["id"], "weight": it["levy_weight"],
                  "keep": 1, "rumour": None, "year": it["year"],
                  **({"men": coh["men"], "cohorts": coh["cohorts"], "engine_people": coh.get("engine_people")} if coh else {})}
            final.append(lv)
        final.append(it)
    return final
