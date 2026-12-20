"""Battle engine: unit types that counter one another, fought in rounds.

Nothing about a period or a culture lives in this file. Unit types, their
counter table, tactics, terrains, army compositions and the rule constants all
come from a content pack (`packs/*.json`). A pack for another period needs no
code change.

One round, for each side, follows the form  D = B x R x T x C x S:

  B  base effectiveness of the troops that can reach the enemy: each unit
     type's attack, weighted by the counter table against the enemy's mix,
     limited by the terrain's frontage and adjusted for the terrain.
  R  the dice: two six-sided dice, 7 counting as 1.0.
  T  the tactical matchup: this side's tactic against the other's, and how
     well the tactic suits the troops using it.
  C  the commander: skill moves damage up or down by a bounded amount.
  S  supply and condition: distance from home and earlier battles this year.

Damage becomes casualties according to the target's toughness, its tactic and
the cover the terrain gives the defender. Casualties lower morale; a side whose
morale breaks routs and is pursued. If nobody breaks, the battle is indecisive.

The dice are bounded so that numbers, matchups, ground and command decide most
battles and luck decides the close ones. Deterministic for a given generator.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field


def load_pack(name_or_path: str) -> dict:
    path = name_or_path if os.path.exists(name_or_path) else \
        os.path.join(os.path.dirname(__file__), "packs", name_or_path + ".json")
    with open(path) as f:
        pack = json.load(f)
    if "equipment" in pack:
        derive_units(pack)
    problems = check_pack(pack)
    if problems:
        raise ValueError(f"content pack {pack.get('id')}: " + "; ".join(problems))
    return pack


def kit(pack: dict, unit: str) -> dict:
    """A troop type's equipment, looked up: weapon, shield, armour, mount."""
    u, eq = pack["units"][unit], pack["equipment"]
    return {"weapon": eq["weapons"][u["weapon"]], "shield": eq["shields"][u["shield"]],
            "armour": eq["armour"][u["armour"]], "mount": eq["mounts"][u["mount"]]}


def derive_units(pack: dict) -> None:
    """Fill in each troop type's working figures from what it carries and how
    well it is trained. A pack that describes equipment states no attack,
    toughness or counter table of its own; they follow from the properties."""
    d = pack["rules"]["derive"]
    for name, u in pack["units"].items():
        k = kit(pack, name)
        w, mount = k["weapon"], k["mount"]
        ranged, mounted = w["missile"] > 0, mount["speed"] > 0
        harm = w["missile"] if ranged else w["lethality"]
        u["attack"] = round(d["attack_scale"] * harm * (d["attack_training_base"] + u["training"]), 3)
        u["toughness"] = round(d["toughness_base"] + d["toughness_protection"] * k["armour"]["protection"]
                               + d["toughness_training"] * u["training"], 3)
        u.setdefault("morale", round(d["morale_base"] + d["morale_training"] * u["training"] + d["morale_cohesion"] * u["cohesion"], 3))
        u["width"], u["ranged"] = mount["bulk"], ranged
        u["exposure"] = d["ranged_exposure"] if ranged else 1.0
        u["pursuit"] = round(d["pursuit_base"] + d["pursuit_speed"] * mount["speed"], 3) if not ranged else round(d["pursuit_base"] / 2, 3)
        u["reaches_rear"] = mounted
        tags = ["mounted" if mounted else "foot"]
        tags += ["heavy"] if k["armour"]["weight"] >= d["heavy_weight"] else []
        tags += ["shield"] if k["shield"]["cover"] > 0 else []
        tags += ["missile"] if ranged else []
        tags += ["shock"] if mounted and (mount["shock"] + w["shock"]) / 2 > 0.5 else []
        u["tags"] = tags
    pack["counters"] = {a: {b: round(matchup(pack, a, b), 3) for b in pack["units"]} for a in pack["units"]}


def matchup(pack: dict, attacker: str, target: str, order: float = 1.0) -> float:
    """How much harder (or softer) one troop type hits another, from their
    equipment. `order` is how well the target is keeping its formation, 0 to 1:
    the share of its starting morale it still has."""
    if "equipment" not in pack:
        return pack["counters"][attacker][target]
    i, a, t = pack["rules"]["interactions"], kit(pack, attacker), kit(pack, target)
    cohesion = pack["units"][target]["cohesion"] * max(i["cohesion_floor"], min(1.0, order))
    a_mounted, t_mounted = a["mount"]["speed"] > 0, t["mount"]["speed"] > 0
    f = 1.0
    if a["weapon"]["missile"] > 0:
        f *= 1 - i["missile_vs_cover"] * t["shield"]["cover"] - i["missile_vs_protection"] * t["armour"]["protection"] \
            + i["missile_vs_mount"] * t["mount"]["missile_exposure"]
    elif a_mounted:
        shock = (a["mount"]["shock"] + a["weapon"]["shock"]) / 2
        f *= 1 + i["charge_shock"] * shock
        if not t_mounted:
            f -= i["charge_vs_reach"] * t["weapon"]["reach"] * cohesion
        f *= 1 - i["melee_vs_cover"] * t["shield"]["cover"]
    else:
        if t_mounted:
            f *= 1 + i["foot_reach_vs_mount"] * a["weapon"]["reach"] * pack["units"][attacker]["cohesion"]
        elif t["weapon"]["missile"] == 0:
            f *= 1 + i["reach_difference"] * (a["weapon"]["reach"] - t["weapon"]["reach"])
        f *= 1 - i["melee_vs_cover"] * t["shield"]["cover"]
    return max(f, 0.1)


def shock_fear(pack: dict, striker: Army, engaged: dict, receiver: Army, terrain: str, as_attacker: bool, order: float) -> float:
    """Morale the receiving side loses this round to the force of the other's
    charge, beyond what its casualties cost. Zero for a pack without equipment."""
    if "equipment" not in pack:
        return 0.0
    i, ter = pack["rules"]["interactions"], pack["terrains"][terrain]
    total = sum(engaged.values())
    if total <= 0 or receiver.men <= 0:
        return 0.0
    force = 0.0
    for u, n in engaged.items():
        k = kit(pack, u)
        mounted = k["mount"]["speed"] > 0
        shock = (k["mount"]["shock"] + k["weapon"]["shock"]) / 2 if mounted else k["weapon"]["shock"] * i["foot_shock_share"]
        ground = _by_tag(pack, u, ter["both"]) * (_by_tag(pack, u, ter["attacker"]) if as_attacker else 1.0)
        force += n / total * shock * ground
    steady = sum(n * kit(pack, v)["weapon"]["reach"] * pack["units"][v]["cohesion"] for v, n in receiver.units.items()) / receiver.men
    steady *= max(i["cohesion_floor"], min(1.0, order))
    return i["shock_fear"] * force * max(0.0, 1 - steady)


def check_pack(pack: dict) -> list[str]:
    """A pack must be complete: the core has no defaults for missing unit types."""
    out, units = [], set(pack["units"])
    for u in units:
        missing = units - set(pack["counters"].get(u, {}))
        if missing:
            out.append(f"counters for {u} lack {sorted(missing)}")
    for c, cult in pack["cultures"].items():
        if set(cult["composition"]) - units:
            out.append(f"culture {c} uses unknown units")
        if abs(sum(cult["composition"].values()) - 1) > 1e-6:
            out.append(f"culture {c} shares do not sum to 1")
    for t, tac in pack["tactics"].items():
        if set(tac.get("versus", {})) - set(pack["tactics"]):
            out.append(f"tactic {t} names an unknown tactic")
    for r, weights in pack["regions"].items():
        if set(weights) - set(pack["terrains"]):
            out.append(f"region {r} names an unknown terrain")
    if "default" not in pack["cultures"] or "default" not in pack["regions"]:
        out.append("needs a default culture and a default region")
    return out


def default_commander(person: str) -> dict:
    """A middling profile for someone with no recorded one. Stable per person."""
    h = hashlib.sha256(person.encode()).digest()
    return {"skill": 0.35 + 0.3 * h[0] / 255, "boldness": 0.35 + 0.3 * h[1] / 255, "status": "generated"}


@dataclass
class Army:
    label: str
    units: dict                       # unit type -> men
    commander: dict = field(default_factory=lambda: {"skill": 0.5, "boldness": 0.5})
    supply: float = 1.0

    @property
    def men(self) -> float:
        return sum(self.units.values())


def raise_army(pack: dict, label: str, men: float, culture: str, commander: dict | None = None, supply: float = 1.0) -> Army:
    comp = pack["cultures"].get(culture, pack["cultures"]["default"])["composition"]
    return Army(label, {u: men * s for u, s in comp.items()}, commander or {"skill": 0.5, "boldness": 0.5}, supply)


def culture_of(pack: dict, polity: str) -> str:
    return pack["polities"].get(polity, "default")


def tag_share(pack: dict, army: Army, tag: str) -> float:
    return sum(n for u, n in army.units.items() if tag in pack["units"][u]["tags"]) / max(army.men, 1e-9)


def _by_tag(pack, unit, table):
    """Product of the table's entries for each tag the unit carries."""
    m = 1.0
    for tag in pack["units"][unit]["tags"]:
        m *= table.get(tag, 1.0)
    return m


def available_tactics(pack: dict, army: Army) -> list[str]:
    out = []
    for t, tac in pack["tactics"].items():
        if army.commander["skill"] < tac.get("min_skill", 0):
            continue
        if any(tag_share(pack, army, tag) < share for tag, share in tac.get("needs", {}).items()):
            continue
        any_of = tac.get("needs_any")
        if any_of and not any(tag_share(pack, army, tag) >= share for tag, share in any_of.items()):
            continue
        out.append(t)
    return out


def suitability(pack: dict, army: Army, tactic: str) -> float:
    """How well a tactic suits the troops: men-weighted affinity."""
    aff = pack["tactics"][tactic].get("affinity", {})
    return sum(n * _by_tag(pack, u, aff) for u, n in army.units.items()) / max(army.men, 1e-9)


def choose_tactic(pack: dict, army: Army, enemy_last: str | None, rng) -> tuple[str, bool]:
    """Personality and troops set the leaning; skill is the chance of reading the enemy."""
    reads = enemy_last is not None and rng.random() < army.commander["skill"]
    scores = {}
    for t in available_tactics(pack, army):
        tac = pack["tactics"][t]
        s = suitability(pack, army, t) / tac["damage_taken"] * (1 + tac["stance"] * (army.commander["boldness"] - 0.5))
        if reads:
            s *= tac.get("versus", {}).get(enemy_last, 1.0) ** 2
        scores[t] = max(s, 1e-6) ** pack["rules"]["decisiveness"]
    x = rng.random() * sum(scores.values())
    for t, s in scores.items():
        x -= s
        if x <= 0:
            return t, reads
    return t, reads


def choose_terrain(pack: dict, region: str, defender: Army, attacker: Army, rng) -> str:
    """The defender picks the ground. A better commander scouts more options."""
    weights = pack["regions"].get(region, pack["regions"]["default"])
    names = sorted(weights)
    options = {rng.choices(names, [weights[n] for n in names])[0] for _ in range(1 + round(2 * defender.commander["skill"]))}

    return max(sorted(options), key=lambda t: _ground_value(pack, t, defender, attacker))


def _ground_value(pack, t, defender, attacker):
    """How much a terrain favours the defender: a commander's rough judgement."""
    ter = pack["terrains"][t]
    mine = sum(n * pack["units"][u]["attack"] * _by_tag(pack, u, ter["both"]) for u, n in defender.units.items())
    theirs = sum(n * pack["units"][u]["attack"] * _by_tag(pack, u, ter["both"]) * _by_tag(pack, u, ter["attacker"])
                 for u, n in attacker.units.items())
    narrow = min(1.0, ter["frontage"] / max(attacker.men, 1)) if attacker.men > defender.men else 1.0
    return mine / max(theirs * narrow * ter["cover"], 1e-9)


def terrain_for(pack: dict, site: dict) -> str | None:
    """The tactical terrain a physical site makes, under this pack's reading of
    the land: the terrain whose `where` conditions all hold. None if no terrain
    claims it."""
    for name in sorted(pack["terrains"]):
        where = pack["terrains"][name].get("where")
        if where and all(site.get(k) in allowed for k, allowed in where.items()):
            return name
    return None


def uncovered_sites(pack: dict, vocabulary: dict) -> list[dict]:
    """Physical sites that no terrain, or more than one, claims. A pack used with
    a geography layer should leave this empty."""
    import itertools
    keys = sorted(vocabulary)
    out = []
    for combo in itertools.product(*(vocabulary[k] for k in keys)):
        site = dict(zip(keys, combo))
        claims = [n for n, t in pack["terrains"].items() if t.get("where") and all(site[k] in a for k, a in t["where"].items())]
        if len(claims) != 1:
            out.append({**site, "claims": claims})
    return out


def choose_site(pack: dict, sites: list, defender: Army, attacker: Army, rng) -> tuple[str, dict]:
    """The defender picks ground from what the land around the place offers.
    A better commander scouts more of it. Returns (terrain, site)."""
    usable = sorted((s for s in sites if terrain_for(pack, s) and s["share"] > 0),
                    key=lambda s: json.dumps(s, sort_keys=True))
    picks = rng.choices(usable, [s["share"] for s in usable], k=1 + round(2 * defender.commander["skill"]))
    best = max(picks, key=lambda s: (_ground_value(pack, terrain_for(pack, s), defender, attacker), json.dumps(s, sort_keys=True)))
    return terrain_for(pack, best), best


def _engaged(pack, army, terrain):
    """Men of each type who can reach the enemy this round."""
    rules, ter = pack["rules"], pack["terrains"][terrain]
    line = sum(n * pack["units"][u]["width"] for u, n in army.units.items() if not pack["units"][u]["ranged"])
    shots = sum(n for u, n in army.units.items() if pack["units"][u]["ranged"])
    f_line = min(1.0, ter["frontage"] / line) if line else 0.0
    f_shot = min(1.0, rules["ranged_depth"] * ter["frontage"] / shots) if shots else 0.0
    return {u: n * (f_shot if pack["units"][u]["ranged"] else f_line) for u, n in army.units.items()}


def _roll(pack, rng):
    """Two dice, mapped so that 7 is 1.0 and each pip is `dice_step`."""
    d = rng.randint(1, 6) + rng.randint(1, 6)
    return d, 1 + pack["rules"]["dice_step"] * (d - 7)


def _damage(pack, me, foe, eng_me, eng_foe, tactic, foe_tactic, terrain, attacking, rng, foe_order=1.0):
    """Damage dealt this round, as {target unit type: damage}, with the five factors."""
    rules, ter = pack["rules"], pack["terrains"][terrain]
    reach = {v: n for v, n in eng_foe.items() if n > 0} or {v: n for v, n in foe.units.items() if n > 0}
    aff = pack["tactics"][tactic].get("affinity", {})
    dice, r = _roll(pack, rng)
    t = pack["tactics"][tactic].get("versus", {}).get(foe_tactic, 1.0)
    c = 1 + rules["commander_swing"] * (me.commander["skill"] - 0.5)
    s = me.supply
    out, base = {}, 0.0
    for u, n in eng_me.items():
        # troops kept behind the line are hard to reach, except for units that can get round it
        flank = pack["units"][u].get("reaches_rear", False)
        target = {v: m * (1.0 if flank else pack["units"][v]["exposure"]) for v, m in reach.items()}
        tot = sum(target.values()) or 1e-9
        ground = _by_tag(pack, u, ter["both"]) * (_by_tag(pack, u, ter["attacker"]) if attacking else 1.0)
        power = n * pack["units"][u]["attack"] * ground * _by_tag(pack, u, aff) * rules["casualty_rate"]
        for v, share in target.items():
            b = power * share / tot * matchup(pack, u, v, foe_order)
            base += b
            out[v] = out.get(v, 0.0) + b * r * t * c * s
    return out, {"B": round(base, 1), "dice": dice, "R": round(r, 2), "T": t, "C": round(c, 2), "S": round(s, 2),
                 "D": round(base * r * t * c * s, 1)}


def _apply(pack, army, damage, taken, cover):
    """Turn damage into casualties; tougher troops lose fewer men."""
    lost = 0.0
    for v, d in damage.items():
        k = min(army.units[v], d / pack["units"][v]["toughness"] * taken * cover)
        army.units[v] -= k
        lost += k
    return lost


def start_morale(pack: dict, army: Army) -> float:
    base = sum(n * pack["units"][u]["morale"] for u, n in army.units.items()) / max(army.men, 1e-9)
    return base * (0.7 + 0.3 * army.supply) + 0.1 * (army.commander["skill"] - 0.5)


def fight(pack: dict, attacker: Army, defender: Army, terrain: str, rng) -> dict:
    """Fight one battle. Changes both armies' numbers. Returns the full record."""
    rules, ter = pack["rules"], pack["terrains"][terrain]
    start = {"attacker": attacker.men, "defender": defender.men}
    sides = {"attacker": attacker, "defender": defender}
    morale = {k: start_morale(pack, a) for k, a in sides.items()}
    morale0 = dict(morale)
    last = {"attacker": None, "defender": None}
    rounds, broken = [], None
    for n in range(1, rules["max_rounds"] + 1):
        if min(attacker.men, defender.men) < 1:
            broken = "attacker" if attacker.men < defender.men else "defender"
            break
        ta, read_a = choose_tactic(pack, attacker, last["defender"], rng)
        td, read_d = choose_tactic(pack, defender, last["attacker"], rng)
        ea, ed = _engaged(pack, attacker, terrain), _engaged(pack, defender, terrain)
        order = {k: morale[k] / max(morale0[k], 1e-9) for k in sides}      # how well each side still holds its formation
        da, why_a = _damage(pack, attacker, defender, ea, ed, ta, td, terrain, True, rng, order["defender"])
        dd, why_d = _damage(pack, defender, attacker, ed, ea, td, ta, terrain, False, rng, order["attacker"])
        lost_d = _apply(pack, defender, da, pack["tactics"][td]["damage_taken"], ter["cover"])
        lost_a = _apply(pack, attacker, dd, pack["tactics"][ta]["damage_taken"], 1.0)
        fa, fd = lost_a / start["attacker"], lost_d / start["defender"]
        swing = rules["morale_swing"] * (1 if fa > fd else -1 if fd > fa else 0)
        fear_a = shock_fear(pack, defender, ed, attacker, terrain, False, order["attacker"])
        fear_d = shock_fear(pack, attacker, ea, defender, terrain, True, order["defender"])
        morale["attacker"] -= rules["morale_loss_per_loss"] * fa + swing + fear_a
        morale["defender"] -= rules["morale_loss_per_loss"] * fd - swing + fear_d
        last = {"attacker": ta, "defender": td}
        rounds.append({"round": n, "attacker": {"tactic": ta, "read_enemy": read_a, **why_a, "lost": round(lost_a), "morale": round(morale["attacker"], 2)},
                       "defender": {"tactic": td, "read_enemy": read_d, **why_d, "lost": round(lost_d), "morale": round(morale["defender"], 2)}})
        # the morale test: one die each, so a shaken army may hold and a steady one may crack
        test = {k: morale[k] + rules["morale_die"] * (rng.randint(1, 6) - 3.5) for k in sorted(sides)}
        under = [k for k in sides if test[k] < rules["break_morale"]]
        if under:
            broken = min(under, key=lambda k: test[k])
            break
    winner = None
    pursued = 0.0
    if broken:
        winner = "defender" if broken == "attacker" else "attacker"
        loser, victor = sides[broken], sides[winner]
        chase = sum(n * pack["units"][u]["pursuit"] for u, n in victor.units.items()) / max(victor.men, 1e-9)
        share = min(0.5, rules["pursuit"] * (1 + chase))
        for u in loser.units:
            pursued += loser.units[u] * share
            loser.units[u] *= 1 - share
    return {"winner": winner, "broken": broken, "terrain": terrain, "rounds": rounds, "pursuit_losses": round(pursued),
            "start": {k: round(v) for k, v in start.items()},
            "end": {k: round(a.men) for k, a in sides.items()},
            "loss_share": {k: round(1 - sides[k].men / max(start[k], 1e-9), 3) for k in sides},
            "morale": {k: round(v, 2) for k, v in morale.items()}}


def commander_dies(pack: dict, result: dict, side: str, commander: dict, rng) -> bool:
    """Only the beaten commander is at risk: more so in a bloody defeat, and if bold."""
    r = pack["rules"]["commander_death"]
    p = r["base"] + r["per_loss"] * result["loss_share"][side] + r["boldness"] * (commander["boldness"] - 0.5)
    return rng.random() < min(max(p, 0.0), 0.95)


def describe(pack: dict, result: dict, attacker: str, defender: str) -> str:
    names = {"attacker": attacker, "defender": defender}
    ter = pack["terrains"][result["terrain"]]["name"]
    n = len(result["rounds"])
    if not result["winner"]:
        return f"{attacker} and {defender} fight on {ter} for {n} rounds without a decision."
    w, l = names[result["winner"]], names[result["broken"]]
    tac = [r[result["winner"]]["tactic"] for r in result["rounds"]]
    main = pack["tactics"][max(set(tac), key=tac.count)]["name"] if tac else "weight of numbers"
    return f"{w} beats {l} on {ter}: {l}'s army breaks in round {n} (mostly {main})."


def matchups(pack: dict, men: int, terrain: str, seeds: int, random_module) -> dict:
    """Each unit type alone against each other, equal numbers. Attacker win share."""
    out = {}
    for a in pack["units"]:
        for d in pack["units"]:
            wins = draws = 0
            for s in range(seeds):
                rng = random_module.Random(f"m:{a}:{d}:{s}")
                res = fight(pack, Army(a, {a: float(men)}), Army(d, {d: float(men)}), terrain, rng)
                wins += res["winner"] == "attacker"
                draws += res["winner"] is None
            out[(a, d)] = (wins / seeds, draws / seeds)
    return out
