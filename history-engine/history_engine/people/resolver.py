"""The resolver: a situation's chosen action becomes consequences.

The person chooses (`mind.decide`); the resolver applies the world's rules:
skill checks, the other party's own decision when the action asks something of
them, transfers of food and animals, debts, memories, relationship changes,
personality drift, people leaving or arriving. It writes one chronicle record
per decision, naming the records that caused the situation, so every
consequence can be walked back to the circumstances that produced it.
"""

from __future__ import annotations

import math
import re

from . import mind
from .personality import clamp, stable_rng


def resolve(v, sit, u: int):
    from .village import Ctx, Record
    a, t = sit.actor, sit.other
    key = (sit.sid, a.id, u)
    ctx = Ctx(v, u, a, t)
    act, considered, why = mind.decide(v, a, sit.options, ctx, key)
    s_def = next(s for s in v.pack["situation"] if s["id"] == sit.sid)
    rec = v.add_record(Record("", u, "decision", s_def["category"], "", a.id, t.id if t else None, list(sit.because),
                              situation=sit.sid, action=act["id"], considered=considered,
                              why=f"{a.name} chose to {act['id'].replace('_', ' ')}: {why}.", acting_on=sit.acting_on,
                              involved=[x.id for x in (a, t) if x]))
    a.flags["sit:" + sit.sid] = u
    lines = [say(v, s_def.get("text", ""), a, t), say(v, act.get("text", ""), a, t)]
    effects = list(act.get("effects", []))
    if act.get("response") and t is not None:
        rctx = Ctx(v, u, t, a)
        ropts = [o for o in act["response"] if rctx.all(o.get("requires"))]
        if ropts:
            r, rcons, rwhy = mind.decide(v, t, ropts, rctx, key + ("response",))
            rec.response = r["id"]
            rec.response_why = f"{t.name} chose to {r['id'].replace('_', ' ')}: {rwhy}."
            lines.append(say(v, r.get("text", ""), a, t))
            effects += r.get("effects", [])
            for k, d in r.get("drift", {}).items():
                t.persona[k] = round(clamp(t.persona[k] + d, 0.02, 0.98), 2)
    if act.get("check"):
        chk = act["check"]
        mine = a.skills[chk["skill"]]
        other = t.skills[chk["skill"]] if chk.get("vs") == "t" and t else float(chk.get("difficulty", 0.5))
        bonus = sum(w * ctx.num(p) for p, w in chk.get("bonus", {}).items())
        pr = 1 / (1 + math.exp(-6 * (mine - other + bonus)))
        ok = stable_rng(v.seed, "check", *key).random() < pr
        rec.outcome = f"{chk['skill']} {mine:.2f} vs {other:.2f}: {'succeeded' if ok else 'failed'} (chance {pr:.0%})"
        br = act.get("success" if ok else "fail", {})
        lines.append(say(v, br.get("text", ""), a, t))
        effects += br.get("effects", [])
    for k, d in act.get("drift", {}).items():
        a.persona[k] = round(clamp(a.persona[k] + d, 0.02, 0.98), 2)
    rec.text = " ".join(x for x in lines if x)
    for e in effects:
        effect(v, e, ctx, rec)
    if t is not None:
        v.rel(a.id, t.id)["last"] = rec.id
    mind.remember(a, "experienced", t.id if t else None, rec.id, u, 0.4, rec.text)
    return rec


# ---------------------------------------------------------------- effects

def effect(v, e: str, c, rec):
    w = e.split()
    roles = {"a": c.a, "t": c.t}
    if len(w) >= 3 and w[1] in ("+=", "-=", "="):
        path, op, val = w[0], w[1], float(w[2])
        head, _, name = path.partition(".")
        sign = 1 if op == "+=" else -1
        if head == "village":
            v.state[name] = round(v.state.get(name, 0) + sign * val if op != "=" else val, 3)
        elif head == "rel" and c.a and c.t:
            r = v.rel(c.a.id, c.t.id)
            lo = -1.0 if name == "affection" else 0.0
            r[name] = round(clamp(r.get(name, 0) + sign * val, lo, 1.0), 2)
            r["last"] = rec.id
        elif head in ("h", "th"):
            p = c.a if head == "h" else c.t
            if p:
                h = v.houses[p.household]
                h[name] = round(max(0.0, h.get(name, 0) + sign * val), 2)
                h["cause"][name] = rec.id
        elif head in ("a", "t") and roles[head]:
            p = roles[head]
            if name in p.persona:
                p.persona[name] = round(clamp(p.persona[name] + sign * val * v.p.get("drift", 1.0), 0.02, 0.98), 2)
            elif name in p.skills:
                p.skills[name] = round(clamp(p.skills[name] + sign * val, 0.02, 0.98), 2)
            else:
                lim = {"health": (0.0, 1.0), "stress": (0.0, 1.0), "standing": (0.0, 1.0)}.get(name, (-1e9, 1e9))
                setattr(p, name, round(clamp(getattr(p, name) + sign * val, *lim), 2))
                if name == "health" and p.health <= 0.01:
                    v.die(p, c.u, "of injuries" if rec.category in ("conflict", "military") else "worn down by hardship", rec)
        return
    verb, args = w[0], w[1:]
    R = roles.get
    if verb == "marry" and R(args[0]) and R(args[1]):
        v.marry(R(args[0]), R(args[1]), c.u)
    elif verb == "die" and R(args[0]):
        v.die(R(args[0]), c.u, " ".join(args[1:]), rec)
    elif verb == "leave" and R(args[0]):
        p = R(args[0])
        p.away, p.away_since = args[1], c.u
        p.flags["left_record"] = rec.id
        if args[1] == "retinue":
            p.occupation = "retainer"
    elif verb == "flag" and R(args[0]):
        R(args[0]).flags[args[1]] = c.u
        R(args[0]).flags[args[1] + "#rec"] = rec.id
    elif verb == "unflag" and R(args[0]):
        R(args[0]).flags.pop(args[1], None)
    elif verb == "secret" and R(args[0]):
        other = R(args[2]) if len(args) > 2 else None
        R(args[0]).secrets[args[1]] = {"with": other.id if other else None, "since": c.u, "record": rec.id}
        if other:
            other.secrets[args[1]] = {"with": R(args[0]).id, "since": c.u, "record": rec.id}
    elif verb == "end_secret" and R(args[0]):
        s = R(args[0]).secrets.pop(args[1], None)
        if s and s.get("with") in v.people:
            v.people[s["with"]].secrets.pop(args[1], None)
    elif verb == "memory":                      # memory <who> <kind> <about role|-> <weight>
        p = R(args[0])
        about = R(args[2]) if args[2] in roles else None
        if p:
            mind.remember(p, args[1], about.id if about else (args[2] if args[2] != "-" else None), rec.id, c.u,
                          float(args[3]), rec.text)
    elif verb == "debt" and R(args[0]) and R(args[1]):
        add_debt(v, R(args[0]).household, R(args[1]).household, float(args[2]), c.u, rec.id, "loan", int(args[3]))
    elif verb == "repay" and R(args[0]) and R(args[1]):
        repay(v, R(args[0]), R(args[1]), rec)
    elif verb == "forgive" and R(args[0]) and R(args[1]):
        v.debts.pop((R(args[1]).household, R(args[0]).household), None)
    elif verb == "transfer" and R(args[2]) and R(args[3]):
        what, amount = args[0], float(args[1])
        src, dst = v.houses[R(args[2]).household], v.houses[R(args[3]).household]
        x = min(amount, src[what])
        src[what] -= x
        dst[what] += x
        dst["cause"][what] = src["cause"][what] = rec.id
    elif verb == "sell_animal" and R(args[0]):
        h = v.houses[R(args[0]).household]
        if h["animals"] >= 1:
            h["animals"] -= 1
            h["food"] += v.pack["economy"]["animal_food"]
            h["cause"]["animals"] = rec.id
    elif verb == "seize" and R(args[0]) and R(args[1]):
        seize(v, R(args[0]), R(args[1]), rec)
    elif verb == "levy" and R(args[0]):
        p = R(args[0])
        v.levied[p.id] = p.flags.get("summons")
        p.away = "levy"
    elif verb == "soothe" and R(args[0]) and R(args[1]):     # soothe <who> <about> <fraction>: a grievance eases
        for m in R(args[0]).memories:
            if m.kind in ("grievance", "cheated") and m.about == R(args[1]).id:
                m.weight = round(m.weight * (1 - float(args[2])), 3)
    elif verb == "heal" and R(args[0]):                      # heal <who> <memory kind> <fraction>: a feeling fades faster
        for m in R(args[0]).memories:
            if m.kind == args[1]:
                m.weight = round(m.weight * (1 - float(args[2])), 3)
    elif verb == "ease" and R(args[0]) and R(args[1]):       # ease <debtor> <creditor> <amount>: debt worked off
        d = v.debts.get((R(args[0]).household, R(args[1]).household))
        if d:
            d["amount"] = round(max(0.0, d["amount"] - float(args[2])), 2)
            d["due"] = c.u + 6
    elif verb == "delay" and R(args[0]) and R(args[1]):      # delay <debtor> <creditor> <months>
        d = v.debts.get((R(args[0]).household, R(args[1]).household))
        if d:
            d["due"] = c.u + int(args[2])
    elif verb == "occupation" and R(args[0]):
        R(args[0]).occupation = args[1]
    elif verb == "lord" and R(args[0]):
        v.state["lord"] = R(args[0]).id
    elif verb == "incomer":
        incomer(v, args[0], c.u, rec, R(args[1]) if len(args) > 1 else None)
    elif verb == "new_house" and R(args[0]):
        p = R(args[0])
        hid = f"h:{p.id}"
        if hid not in v.houses:
            v.new_house(hid, "cottar")
            v.houses[hid]["food"] = 6.0
        old = p.household
        p.household = hid
        if p.spouse and v.people[p.spouse].household == old:
            v.people[p.spouse].household = hid
    else:
        raise ValueError(f"unknown effect {e!r}")


def add_debt(v, dh: str, ch: str, amount: float, u: int, rid: str, kind: str, months: int = 12):
    d = v.debts.setdefault((dh, ch), {"amount": 0.0, "due": u + months, "record": rid, "kind": kind, "since": u})
    d["amount"] = round(d["amount"] + amount, 2)
    d["record"] = rid if d["amount"] == round(amount, 2) else d["record"]


def repay(v, a, t, rec):
    d = v.debts.get((a.household, t.household))
    if not d:
        return
    h = v.houses[a.household]
    keep = 2 * mind.hh_need(v, a.household)
    x = min(d["amount"], max(0.0, h["food"] - keep))
    h["food"] -= x
    v.houses[t.household]["food"] += x
    d["amount"] = round(d["amount"] - x, 2)
    rec.outcome = (rec.outcome + "; " if rec.outcome else "") + f"repaid {x:.0f} of {x + d['amount']:.0f}"


def seize(v, creditor, debtor, rec):
    d = v.debts.get((debtor.household, creditor.household))
    if not d:
        return
    h, ch = v.houses[debtor.household], v.houses[creditor.household]
    val = v.pack["economy"]["animal_food"]
    while d["amount"] > 0.5 and h["animals"] >= 1:
        h["animals"] -= 1
        ch["animals"] += 1
        d["amount"] = round(d["amount"] - val, 2)
    if d["amount"] > 0.5 and h["land"] >= 0.25:
        h["land"] -= 0.25
        ch["land"] += 0.25
        d["amount"] = round(max(0.0, d["amount"] - v.pack["economy"]["land_value"]), 2)
        rec.outcome = (rec.outcome + "; " if rec.outcome else "") + "a quarter of the land taken"
    h["cause"]["food"] = h["cause"]["animals"] = h["cause"]["land"] = rec.id
    for m in v.members(debtor.household):
        mind.remember(m, "grievance", creditor.id, rec.id, v.now, 0.6, rec.text)


def soldiers(v, w, u, rec):
    """An army passes: food and animals taken, fields trampled, and everyone sees it."""
    from .village import Record
    s = v.pack["soldiers"]
    took = v.add_record(Record("", u, "economy", "military", w.get("army_text", "Soldiers pass through and take what they find."),
                               cause=[rec.id]))
    for hid, h in sorted(v.houses.items()):
        if v.roll("forage", hid, w["id"]) < s["share_hit"]:
            hidden = any(m.flags.get("hid_grain") and u - m.flags["hid_grain"] < 24 for m in v.members(hid))
            h["food"] *= 1 - s["food_taken"] * (0.3 if hidden else 1.0)
            h["animals"] = max(0, h["animals"] - (1 if v.roll("forage_animal", hid, w["id"]) < 0.6 else 0))
            h["cause"]["food"] = h["cause"]["animals"] = took.id
    v.state["field_damage"] = s["field_damage"]
    v.state["damage_record"] = took.id
    v.world["soldiers"] = 1
    v.world["soldiers_record"] = took.id
    v.world["soldiers_until"] = u + 1
    for p in v.living(u):
        mind.remember(p, "witnessed", None, took.id, u, 0.6, took.text)
        mind.remember(p, "fear", "soldiers", took.id, u, 0.5 * (1.2 - p.persona["courage"]), "soldiers in the village")


def incomer(v, kind: str, u: int, rec, partner):
    spec = v.pack["incomer"][kind]
    if partner is not None:
        partner.outside_spouses += 1
        pid = f"{partner.id}.spouse{partner.outside_spouses}"
        sex = "f" if partner.sex == "m" else "m"
        hid = partner.household
    else:
        v.state[f"slots_{kind}"] = v.state.get(f"slots_{kind}", 0) + 1
        pid = f"gen:{v.vid}:{kind}.{int(v.state[f'slots_{kind}'])}"
        sex = spec.get("sex", "m")
        hid = None
    r = stable_rng(v.pack["pack"]["id"], "incomer", pid)
    if hid is None:
        hid = "h0" if spec.get("becomes_lord") else f"h:{pid}"
        if hid not in v.houses:
            v.new_house(hid, spec["occupation"])
    occ = spec["occupation"]
    if partner is not None:
        occ = "housewife" if sex == "f" else (partner.occupation if partner.occupation in v.occupations else "ceorl")
    p = v.add(pid, sex, u - 12 * r.randint(*spec["age"]) - r.randint(0, 11), occ, hid, role=kind,
              culture=spec.get("culture", "english"), incomer=True, persona=spec.get("personality"))
    p.flags["arrived"] = u
    p.goal = mind.goal(v.pack, p, u, v)
    rec.involved.append(p.id)
    if spec.get("becomes_lord"):
        old = v.people.get(v.state.get("lord", ""))
        if old and old.household == "h0":
            for m in v.members("h0"):
                if m.id != p.id:
                    m.household = "h:dispossessed"
            v.houses.setdefault("h:dispossessed", {"id": "h:dispossessed", "land": 1.0, "animals": 1, "food": 20.0,
                                                   "silver": 0.0, "cause": {}, "occupation": "ceorl"})
        v.state["lord"] = p.id
        p.role = "lord"
    if partner is not None:
        v.marry(partner, p, u)
    rec.text += f" ({p.name} arrives.)"
    return p


def come_home(v, p, u):
    from .village import Record
    yrs = (u - (p.away_since or u)) / 12
    was = p.away
    gain = 0.0
    if was == "town":
        gain = round(max(0.0, stable_rng(v.seed, "fortune", p.id, u).gauss(1.0, 1.0) * (0.5 + p.skills["stewardship"]) * yrs), 1)
    p.away, p.away_since = None, None
    home = v.houses.get(p.household)
    if not home or not [m for m in v.members(p.household) if m.id != p.id]:
        hid = f"h:{p.id}"
        if hid not in v.houses:
            v.new_house(hid, "cottar")
        p.household = hid
        home = v.houses[hid]
    home["silver"] += gain
    home["food"] += gain * v.pack["economy"]["silver_food"]
    rec = v.add_record(Record("", u, "life", "travel",
                              f"{p.name} comes home after {yrs:.0f} years "
                              + ({"town": "in the towns" + (f", with {gain:.0f} pounds of silver" if gain >= 1 else ", no richer"),
                                  "greenwood": "as an outlaw in the woods"}.get(was, "away")) + ".",
                              p.id, cause=[], involved=[p.id]))
    p.flags["returned"] = u
    p.flags["returned#rec"] = rec.id
    return rec


# ---------------------------------------------------------------- words

def pron(p, w: str) -> str:
    if p is None:
        return w
    f = p.sex == "f"
    return {"she": "she" if f else "he", "her": "her" if f else "his", "herself": "herself" if f else "himself",
            "him": "her" if f else "him", "wife": "wife" if f else "husband", "spouse_word": "husband" if f else "wife", "sister": "sister" if f else "brother",
            "daughter": "daughter" if f else "son"}.get(w, w)


def say(v, text: str, a, t) -> str:
    if not text:
        return ""

    def sub(m):
        role, _, attr = m.group(1).partition(".")
        if role == "lord":
            lord = v.people.get(v.state.get("lord", ""))
            return lord.name if lord else "the lord"
        if role == "king":
            return v.world.get("king") or "the king"
        if role == "village":
            return v.pack["pack"]["place"]["name"]
        p = {"a": a, "t": t}.get(role)
        if p is None:
            return "someone"
        if not attr:
            return p.name
        if attr == "rel":
            return relation_word(v, p, a if p is t else t)
        return pron(p, attr)

    out = re.sub(r"\{([\w.]+)\}", sub, text)
    return out[0].upper() + out[1:]


def relation_word(v, p, other) -> str:
    if other is None:
        return "neighbour"
    if p.id == other.spouse:
        return pron(p, "wife")
    if set(p.parents) & set(other.parents):
        return pron(p, "sister")
    if p.id in other.children:
        return pron(p, "daughter")
    if p.id in other.parents:
        return "mother" if p.sex == "f" else "father"
    return "neighbour"


# ---------------------------------------------------------------- validation

VERBS = {"heal", "occupation", "soothe", "ease", "delay", "marry", "die", "leave", "flag", "unflag", "secret", "end_secret", "memory", "debt", "repay", "forgive",
         "transfer", "sell_animal", "seize", "levy", "lord", "incomer", "new_house"}


def validate(pack: dict) -> list[str]:
    from .generator import POOLS
    out = []
    dims = {d["id"] for d in pack["personality"]["dimension"]}
    sk = {s["id"] for s in pack["skills"]}
    acts = pack["action"]
    for s in pack["situation"]:
        if s.get("category") not in pack["pack"]["categories"]:
            out.append(f"situation {s['id']}: unknown category {s.get('category')}")
        if s.get("find") and s["find"] not in POOLS:
            out.append(f"situation {s['id']}: unknown pool {s['find']}")
        for x in s["actions"]:
            if x not in acts:
                out.append(f"situation {s['id']}: unknown action {x}")
    used = {x for s in pack["situation"] for x in s["actions"]}
    for x in set(acts) - used:
        out.append(f"action {x} is offered by no situation")
    for aid, a in acts.items():
        opts = [a] + a.get("response", [])
        effs = list(a.get("effects", [])) + a.get("success", {}).get("effects", []) + a.get("fail", {}).get("effects", [])
        for o in opts:
            for k in o.get("appeal", {}):
                if "." not in k and k not in dims | sk:
                    out.append(f"action {aid}: appeal names {k}")
            for k in o.get("drift", {}):
                if k not in dims:
                    out.append(f"action {aid}: drift names {k}")
        for r in a.get("response", []):
            effs += r.get("effects", [])
        if a.get("check") and a["check"]["skill"] not in sk:
            out.append(f"action {aid}: check names {a['check']['skill']}")
        for e in effs:
            w = e.split()
            if len(w) >= 3 and w[1] in ("+=", "-=", "="):
                continue
            if w[0] not in VERBS:
                out.append(f"action {aid}: unknown effect {e!r}")
            elif w[0] == "incomer" and w[1] not in pack.get("incomer", {}):
                out.append(f"action {aid}: unknown incomer {w[1]}")
    return out
