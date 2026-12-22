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

from .. import settlements as S
from . import credit, generator, mind
from .personality import clamp, stable_rng


def resolve(v, sit, u: int):
    from .village import Ctx, Record
    a, t = sit.actor, sit.other
    key = (sit.sid, a.id, u)
    ctx = Ctx(v, u, a, t)
    detail: dict = {}
    # learning from what did not work: the same trouble back again means what was tried last time did not end
    # it, so each recent try of an option counts against it (pack [learning]: window months, weight per try)
    L = v.pack.get("learning", {})
    win = L.get("window", 36)
    learns = sit.sid in L.get("situations", ())
    tries = {o["id"]: sum(1 for x in a.counters.get(f"tried:{sit.sid}:{o['id']}", ()) if u - x <= win) if learns else 0
             for o in sit.options}
    opts = [o | {"_tried": n, "_tried_w": L.get("weight", 0.35)} if n else o for o, n in
            ((o, tries[o["id"]]) for o in sit.options)]
    act, considered, why = mind.decide(v, a, opts, ctx, key, detail)
    if learns:
        a.counters.setdefault(f"tried:{sit.sid}:{act['id']}", []).append(u)
    s_def = next(s for s in v.pack["situation"] if s["id"] == sit.sid)
    have = {o["id"] for o in sit.options}
    barred = [x for x in s_def["actions"] if x not in have]           # could not: requirements not met
    if barred:
        detail["could_not"] = [f"{x.replace('_', ' ')} (needs {' and '.join(v.pack['action'][x].get('requires', []))})"
                               for x in barred]
    rec = v.add_record(Record("", u, "decision", s_def["category"], "", a.id, t.id if t else None, list(sit.because),
                              situation=sit.sid, action=act["id"], considered=considered,
                              not_taken=detail.get("not_taken", ""), could_not=detail.get("could_not", []),
                              why=f"{a.name} chose to {act['id'].replace('_', ' ')}: {why}.", acting_on=sit.acting_on,
                              involved=[x.id for x in (a, t) if x], cause_types=dict(sit.kinds)))
    a.flags["sit:" + sit.sid] = u
    if act.get("place"):                         # where the choice takes them: who sees them there (the priest)
        a.flags["at_" + act["place"]], a.flags["at_" + act["place"] + "#rec"] = u, rec.id
    # what moved the choice is a cause too: the marriage, the grudge, the friendship, the news that tipped it
    for w, path, x in sorted(detail.get("terms", []), key=lambda z: -z[0]):
        if w <= v.p.get("cause_term_min", 0.15):
            continue
        for f in path.split("*"):
            if "." not in f:
                continue
            rid, _ = generator.provenance(v, f, a, t)
            if rid and rid != "start" and rid not in rec.cause and rid != rec.id:
                rec.cause.append(rid)
                rec.cause_types[rid] = generator.cause_kind(f)
    lines = [say(v, s_def.get("text", ""), a, t), say(v, act.get("text", ""), a, t)]
    effects = list(act.get("effects", []))
    if act.get("response") and t is not None:
        rctx = Ctx(v, u, t, a)
        ropts = [o for o in act["response"] if rctx.all(o.get("requires"))]
        if ropts:
            rdetail = {}
            r, rcons, rwhy = mind.decide(v, t, ropts, rctx, key + ("response",), rdetail)
            rec.response = r["id"]
            # what moved the answer is a cause too: the lender's view of the borrower, the grudge, the debt
            for w, path, x in sorted(rdetail.get("terms", []), key=lambda z: -z[0]):
                if w <= v.p.get("cause_term_min", 0.15):
                    continue
                for f in path.split("*"):
                    if "." not in f:
                        continue
                    rid, _ = generator.provenance(v, f, t, a)
                    if rid and rid != "start" and rid not in rec.cause and rid != rec.id:
                        rec.cause.append(rid)
                        rec.cause_types[rid] = generator.cause_kind(f)
            rec.response_why = f"{t.name} chose to {r['id'].replace('_', ' ')}: {rwhy}."
            if rec.action in ("borrow", "ask_help"):      # the asker learns where the door is shut, or open again
                if r["id"] == "refuse":
                    v.credit.refuse(a.household, t.household, rec, u, "turned away")
                elif r["id"] == "nothing_to_spare":
                    v.credit.nothing_to_spare(a.household, t.household, rec, u)
                elif r["id"] == "lend":
                    v.credit.cite_reopening(a.household, t.household, rec)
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
            v.cons.relationship(c.a.id, c.t.id, name, sign * val, rec.id, lo=-1.0 if name == "affection" else 0.0)
        elif head in ("h", "th"):
            p = c.a if head == "h" else c.t
            if p:
                holding(v, p.household, name, sign * val, rec)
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
        v.marry(R(args[0]), R(args[1]), c.u, rec.id)
        v.cons.life(R(args[0]), "married", rec.id, (R(args[1]).id,))
        v.cons.life(R(args[1]), "married", rec.id, (R(args[0]).id,))
    elif verb == "die" and R(args[0]):
        v.die(R(args[0]), c.u, " ".join(args[1:]), rec)
    elif verb == "leave" and R(args[0]):
        leave(v, R(args[0]), args[1], c.u, rec)
    elif verb == "flag" and R(args[0]):
        R(args[0]).flags[args[1]] = c.u
        R(args[0]).flags[args[1] + "#rec"] = rec.id
    elif verb == "unflag" and R(args[0]):
        R(args[0]).flags.pop(args[1], None)
    elif verb == "secret" and R(args[0]):
        other = R(args[2]) if len(args) > 2 else None
        R(args[0]).secrets[args[1]] = {"with": other.id if other else None, "since": c.u, "record": rec.id}
        if other and "alone" not in args[3:]:           # "alone": only the one who did it knows (a theft by night)
            other.secrets[args[1]] = {"with": R(args[0]).id, "since": c.u, "record": rec.id}
    elif verb == "end_secret" and R(args[0]):
        s = R(args[0]).secrets.pop(args[1], None)
        if s and s.get("with") in v.people:
            v.people[s["with"]].secrets.pop(args[1], None)
    elif verb == "occupation" and R(args[0]):                 # occupation <who> <job>: a change of trade
        R(args[0]).occupation = args[1]
    elif verb == "carrier" and R(args[0]):                     # carrier <who>: takes up carrying for the village
        from . import carrier
        carrier.take_up(v, R(args[0]), rec)
    elif verb == "reeve" and R(args[0]):                       # reeve <who>: takes the office
        p = R(args[0])
        old = v.people.get(v.state.get("reeve") or "")
        if old is not None and old.id != p.id:                 # the one before no longer holds the office
            old.flags.pop("reeve", None)
        v.state["reeve"] = p.id
        p.flags["reeve"], p.flags["reeve#rec"] = c.u, rec.id
        v.cons.person(p, "standing", v.pack.get("reeve", {}).get("standing", 0.1), rec.id)
        rec.text += f" {p.name} is chosen as reeve of the manor" + (f", in place of {old.name}." if old and old.id != p.id else ".")
    elif verb == "hand" and R(args[0]) and R(args[1]):          # hand <master> <youth>: kept on for a share of fees
        from . import knowhow
        knowhow.take_on_hand(v, R(args[0]), R(args[1]), rec)
    elif verb == "apprentice" and R(args[0]) and R(args[1]):    # apprentice <master> <youth>
        from . import knowhow
        knowhow.apprentice(v, R(args[0]), R(args[1]), rec)
    elif verb in ("brawl", "ambush", "steal_beast") and R(args[0]) and R(args[1]):   # violence.py
        from . import violence
        {"brawl": violence.brawl, "ambush": violence.ambush, "steal_beast": violence.beast_theft}[verb](v, R(args[0]), R(args[1]), rec)
    elif verb == "offer" and R(args[0]):                        # offer <who>: an offering at their sacred place
        from . import lore
        lore.offer(v, R(args[0]), rec)
    elif verb == "self_teach" and R(args[0]):                   # self_teach <who>: works out a lost technique alone
        from . import knowhow
        knowhow.self_teach(v, R(args[0]), rec)
    elif verb == "help_fields" and R(args[0]) and R(args[1]) and getattr(v, "work", None) is not None:
        d = v.work.lend_hands(R(args[0]).household, R(args[1]).household, float(args[2]), rec.id)
        rec.outcome = (rec.outcome + "; " if rec.outcome else "") + f"{d:g} days of field work lent"
    elif verb == "tell_spouse" and R(args[0]):  # tell_spouse <who> <kind> <weight>: word reaches their spouse
        p = R(args[0])
        sp = v.people.get(p.spouse) if p.spouse else None
        if sp is not None and sp.present(c.u):
            v.cons.memory(sp, args[1], p.id, rec.id, float(args[2]), rec.text)
    elif verb == "at_court" and R(args[0]):      # at_court <who> <kind> <weight>: the hundred court's suitors (the
        p = R(args[0])                              # heads of households present) hear the case, and remember it
        for m in sorted(v.living(c.u), key=lambda q: q.id):
            if m.id != p.id and m.present(c.u) and m.age(c.u) >= 16 and (h := v.head_of(m.household)) is not None \
                    and h.id == m.id and m.id not in {x.id for x in roles.values() if x is not None and x.id != p.id}:
                v.cons.memory(m, args[1], p.id, rec.id, float(args[2]), rec.text)
    elif verb == "memory":                      # memory <who> <kind> <about role|-> <weight>
        p = R(args[0])
        about = R(args[2]) if args[2] in roles else None
        if p:
            v.cons.memory(p, args[1], about.id if about else (args[2] if args[2] != "-" else None), rec.id,
                          float(args[3]), rec.text)
    elif verb == "debt" and R(args[0]) and R(args[1]):          # debt <debtor> <creditor> <amount> <months>
        add_debt(v, R(args[0]).household, R(args[1]).household, float(args[2]), c.u, rec.id, "loan", int(args[3]))
    elif verb == "lend" and R(args[0]) and R(args[1]):          # lend <lender> <borrower> <amount> <months>
        src = v.houses[R(args[0]).household]
        x = min(float(args[2]), max(0.0, src.food()))
        if x > 0:
            y, m = divmod(c.u + int(args[3]), 12)
            v.act({"kind": "lend", "from": src.id, "to": R(args[1]).household, "amount": round(x * v.pm, 1),
                   "due_year": y, "due_month": m + 1}, rec.id)
            v.houses[R(args[1]).household]["cause"]["food"] = rec.id
    elif verb == "repay" and R(args[0]) and R(args[1]):
        repay(v, R(args[0]), R(args[1]), rec)
    elif verb == "forgive" and R(args[0]) and R(args[1]):
        d = v.debts.get((R(args[1]).household, R(args[0]).household))
        for ob in (d or {}).get("obs", []):
            v.act({"kind": "forgive", "household": R(args[1]).household, "obligation": ob.id}, rec.id)
    elif verb == "transfer" and R(args[2]) and R(args[3]):      # transfer food <amount> <from> <to>
        src, dst = v.houses[R(args[2]).household], v.houses[R(args[3]).household]
        x = min(float(args[1]), max(0.0, src.food()))
        if x > 0 and src.id != dst.id:
            v.act({"kind": "transfer", "from": src.id, "to": dst.id, "amount": round(x * v.pm, 1)}, rec.id)
        dst["cause"]["food"] = src["cause"]["food"] = rec.id
    elif verb == "sell_animal" and R(args[0]):
        h = v.houses[R(args[0]).household]
        if h["animals"] >= 1:
            v.act({"kind": "sell_livestock", "household": h.id, "head": 1}, rec.id)
            h["cause"]["food"] = h["cause"]["animals"] = rec.id
    elif verb == "manor_loan" and R(args[0]):              # manor_loan <who>: grain from the lord's barn, by custom
        manor_loan(v, R(args[0]), c.u, rec)
    elif verb == "buy_land" and R(args[0]):
        buy_land(v, R(args[0]), c.u, rec)
    elif verb == "buy_ox" and R(args[0]):
        if not v.buy_ox(R(args[0]).household, rec.id):
            rec.text += " (but cannot raise the price.)"
    elif verb == "seize" and R(args[0]) and R(args[1]):
        seize(v, R(args[0]), R(args[1]), rec)
    elif verb == "levy" and R(args[0]):
        p = R(args[0])
        v.levied[p.id] = p.flags.get("summons")
        p.flags["levy#rec"] = rec.id                       # the decision that sent him, for his story
        summons = rec.cause[0] if rec.cause else rec.id      # the summons was the opportunity
        inst = v.cons.begin("military_service", [p.id], "with the fyrd", summons)
        v.cons.stage(inst, "decision", rec.id)
        v.cons.stage(inst, "participation", rec.id)
        p.flags["levy#inst"] = inst.id
        v.cons.availability(p, "levy", rec.id)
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
        left = float(args[2]) * v.pm
        for ob in (d or {}).get("obs", []):            # labour in place of grain: the layer has no action for it
            x = min(left, ob.amount)
            ob.amount, left = round(ob.amount - x, 1), left - x
            ob.due_year, ob.due_month = divmod(c.u + 6, 12)[0], divmod(c.u + 6, 12)[1] + 1
            v.econ.log.append({"kind": "village", "what": "debt worked off", "obligation": ob.id, "kg": round(x, 1),
                               "record": rec.id})
    elif verb == "delay" and R(args[0]) and R(args[1]):      # delay <debtor> <creditor> <months>
        d = v.debts.get((R(args[0]).household, R(args[1]).household))
        for ob in (d or {}).get("obs", []):
            ob.due_year, m = divmod(c.u + int(args[2]), 12)
            ob.due_month = m + 1
            v.econ.log.append({"kind": "village", "what": "debt delayed", "obligation": ob.id, "record": rec.id})
    elif verb == "occupation" and R(args[0]):
        R(args[0]).occupation = args[1]
    elif verb == "lord" and R(args[0]):
        v.state["lord"] = R(args[0]).id
    elif verb == "incomer":
        incomer(v, args[0], c.u, rec, R(args[1]) if len(args) > 1 else None)
    elif verb == "wound" and R(args[0]):                   # wound <who> <health lost>: hurt badly enough to keep from work
        p = R(args[0])
        v.cons.person(p, "health", -float(args[1]), rec.id)
        if p.health < 0.75:
            v.cons.open("wounded", p.id, rec.id, rec.text[:80])
        rec.involved.append(p.id) if p.id not in rec.involved else None
    elif verb == "watch" and R(args[0]) and R(args[1]):    # watch <watcher> <suspect>: keeping an eye on them
        watch(v, R(args[0]), R(args[1]), c.u, rec)
    elif verb == "traces" and R(args[0]) and R(args[1]):  # traces <thief> <victim>: who the victim's people saw about
        traces(v, R(args[0]), R(args[1]), c.u, rec)
    elif verb == "moot" and R(args[0]) and R(args[1]):    # moot <accuser> <accused> <what>: the hundred court
        moot(v, R(args[0]), R(args[1]), args[2] if len(args) > 2 else "theft", c.u, rec)
    elif verb == "new_house" and R(args[0]):                 # new_house <who> [<from whom> <share of their land>]
        set_up_house(v, R(args[0]), c.u, rec, R(args[1]) if len(args) > 2 else None,
                     float(args[2]) if len(args) > 2 else 0.0, cls="villein" if len(args) > 2 else "cottar")
    elif verb == "take_holding" and R(args[0]):              # take_holding <who>: the holding the reeve offers
        take_holding(v, R(args[0]), c.u, rec)
    else:
        raise ValueError(f"unknown effect {e!r}")


def buy_land(v, p, u: int, rec):
    """A prosperous household buys acres from the lord's demesne with grain (as much as the price allows and the
    demesne can spare). It is counted among the better sort: standing rises, and the flag `risen` is read by
    those who must choose whom to trust with a holding or a loan."""
    cfg = v.pack["rise"]
    hid, lh = p.household, v.state.get("lord_house")
    price = cfg["price_kg_acre"]
    spare = max(0.0, v.houses[hid].food() - 12 * (mind.hh_need(v, hid) or 1)) * v.pm
    acres = min(cfg["acres"], int(spare // price), int(v.settlement.demesne_acres - 1))
    if acres < 1 or lh is None:
        rec.text += " (but the lord has no land to sell, or the barn too little to pay.)"
        return
    got = v.let_land(hid, acres, rec.id)
    v.act({"kind": "transfer", "from": hid, "to": lh, "amount": round(got * price, 1), "note": "price of land"}, rec.id)
    v.cons.person(p, "standing", cfg["standing"], rec.id)
    p.flags["risen"], p.flags["risen#rec"] = u, rec.id
    rec.text += f" ({got:g} acres.)"
    # land changing hands is seen by every household in the village: the buyer is thought well off (each one's
    # own memory, read through rep.well_off when they look for a lender, envy a barn, or think of a match)
    for hid2 in sorted(v.houses):
        h = v.head_of(hid2)
        # an everyday impression (mind.LIGHT): one that already thinks them well off needs no new memory
        if h is not None and hid2 != hid and h.present(u) and not h.away and \
                mind.reputation(v.pack, h, p.id, "well_off")[0] < cfg.get("seen", 0.3):
            v.cons.memory(h, "saw_plenty", p.id, rec.id, cfg.get("seen", 0.3), f"{p.name} bought land of the lord")


def watch(v, a, t, u: int, rec):
    """Watching a suspect can turn up something: if the suspect really did take from a's household (the truth,
    used only to resolve what can be seen), a may catch them near the store or with the goods. A watcher who
    suspects the wrong person sees nothing. What is seen is a memory that later choices can rest on."""
    cfg = v.pack.get("court", {})
    did = (t.secrets.get("theft") or {}).get("with")
    if did and did in {m.id for m in v.members(a.household)} | {a.id} and \
            v.roll("watch", a.id, t.id, u) < cfg.get("watch_catch", 0.35) * (1.2 - t.persona.get("intrigue", 0.5)):
        from .village import Record
        seen = v.add_record(Record("", u, "everyday", "conflict", f"Watching, {a.name} sees {t.name} with what went "
                                   "missing.", a.id, t.id, [rec.id]))
        seen.cause_types[rec.id] = "physical"
        v.cons.memory(a, "saw_near_store", t.id, seen.id, 0.8, f"{a.name} catches {t.name} with what was taken")
        rec.text += f" Before long {a.name} sees {t.name} with what went missing."
        rec.outcome = "seen"


def manor_loan(v, p, u: int, rec):
    """A tenant asks the reeve for grain from the manor's reserve in a hungry time. By the manor's custom the reeve
    lends what can be spared, as a debt to the lord due after the next harvest; a household already deep in the
    lord's debt, or a barn with nothing to spare, gets nothing. The reeve's answer is the manor's resolution: the
    asker only knew the lord's barn was there."""
    cfg = v.pack["manor_loan"]
    hid, lh = p.household, v.state.get("lord_house")
    need = mind.hh_need(v, hid) or 1
    owed = sum(d["amount"] for (dh, ch), d in v.debts.items() if dh == hid and ch == lh)
    spare = v.settlement.lord_store_kg - cfg["keep_kg"]
    amt = round(min(cfg["months"] * need * v.pm, spare), 1)
    st, why = v.lord_view(p, cfg.get("distrust", ()))
    if lh is not None and why is not None and st >= cfg.get("distrust_at", 1.1):
        rec.cause.append(why.record)                 # the lord's view of him, not what he did, is the reason
        rec.cause_types[why.record] = "informational"
        rec.text += f" The reeve will lend nothing to {p.name}: the lord has {p.name} marked."
        rec.outcome = "refused"
        v.credit.refuse(hid, credit.MANOR, rec, u, "marked by the lord")
        return
    if lh is None or owed >= cfg["owed_cap"] * need or amt < need * v.pm:
        rec.text += " " + ("The reeve will lend no more to a household so deep in the lord's debt." if lh and owed >= cfg["owed_cap"] * need
                           else "The reeve has nothing to spare.")
        rec.outcome = "refused"
        v.credit.refuse(hid, credit.MANOR, rec, u, "deep in debt" if lh and owed >= cfg["owed_cap"] * need else "nothing to spare")
        return
    from . import reeve as office
    dec = office.lends(v, p, rec, u)                  # a sitting reeve answers this asker himself
    if dec is not None and dec.action == "refuse_the_asker":
        rec.outcome = "refused"
        v.credit.refuse(hid, credit.MANOR, dec, u, "the reeve refused")
        return
    by = dec or rec
    v.credit.cite_reopening(hid, credit.MANOR, by)
    y, m = divmod(u + cfg["due_months"], 12)
    r = v.act({"kind": "lend", "from": v.sid, "to": hid, "amount": amt, "due_year": y, "due_month": m + 1,
               "note": "grain from the lord's barn"}, by.id)
    ob = next(o for o in v.econ.household(hid).obligations if o.id == r["effect"]["obligation"])
    ob.to = lh                                        # owed to the lord, repaid into his barn
    v.houses[hid]["cause"]["food"] = by.id
    by.text += f" The reeve lends {amt / v.pm / need:.0f} months' grain, to be repaid after the harvest."
    rec.outcome = "lent"


def set_up_house(v, p, u: int, rec, src_person=None, share: float = 0.0, cls: str = "cottar") -> str:
    """p moves out with spouse and children under 14 into a new household, with food to start from the old one
    and, if given, a share of src_person's land."""
    old = p.household
    hid = v.new_house(p.occupation if p.occupation in ("ceorl", "cottar", "smith", "miller") else "cottar", cls=cls,
                      rid=rec.id if rec is not None else None)
    if src_person is not None:
        src = v.houses[src_person.household]
        acres = round(src["land"] * share)
        if acres >= 1 and src.id != hid:
            v.act({"kind": "seize_land", "household": src.id, "to": hid, "acres": acres,
                   "note": "a share of the family land"}, rec.id)
    v.act({"kind": "transfer", "from": old, "to": hid, "amount": round(min(6.0, max(0.0, v.houses[old].food())) * v.pm, 1),
           "note": "food to start the new household"}, rec.id)
    p.household = hid
    if p.spouse and v.people[p.spouse].household == old:
        v.people[p.spouse].household = hid
    for q in v.people.values():
        if q.household == old and p.id in q.parents and q.age(u) < 14:
            q.household = hid
    v.houses[hid]["cause"]["food"] = rec.id
    v.sync()
    return hid


def take_holding(v, p, u: int, rec):
    """p takes up the vacant holding the lord's reeve offered (Village.relet): a head of a landless household
    takes the land into it; anyone else sets up a new household on it with spouse and small children."""
    offer = v.state.get("holding_offer")
    if not offer:
        return
    head = v.head_of(p.household)
    hid = p.household if head is not None and head.id == p.id else set_up_house(v, p, u, rec, cls="villein")
    got = v.let_land(hid, offer["acres"], rec.id)
    offer["taken"] = got
    p.flags["took_holding"] = u
    p.flags["took_holding#rec"] = rec.id
    if p.occupation == "cottar":
        p.occupation = "ceorl"
    rec.text += f" ({got:g} acres.) The croft passes to {p.name}."


def leave(v, p, where: str, u: int, rec):
    """Someone leaves the village (town, greenwood) or joins the lord's retinue. Leaving for good, a husband or
    wife takes the spouse and the children under 14 with them: parents do not walk off and leave small children
    to starve. If no one is left, the holding goes back to the lord. Each one who goes is one mouth and one pair
    of hands less for the household, in the shared economy too."""
    hid = p.household
    if hid in v.houses:
        v.sync()
    going = [p]
    if where not in ("retinue", "greenwood"):
        sp = v.people.get(p.spouse) if p.spouse else None
        if sp and sp.present(u) and sp.household == hid:
            going.append(sp)
        going += [k for k in v.members(hid) if k not in going and k.age(u) < 14
                  and set(k.parents) & {q.id for q in going}]
    for q in going:
        # others still eating from the household's store (a son in the retinue eats at the lord's table): the
        # shared economy dissolves a household whose last mouth migrates, so the last one is not sent
        others = [x for x in v.houses[hid].hh.people if x != q.id] if hid in v.houses else []
        if others and q.id in v.houses[hid].hh.people:      # one less mouth and pair of hands
            v.econ.apply({"kind": "join_retinue" if where == "retinue" else "migrate", "household": hid,
                          "person": q.id, "worker": q.age(u) >= 14, "cause": rec.id, "record": rec.id})
        q.away, q.away_since = where, u
        q.flags["left_record"] = rec.id
        if q is not p and rec is not None and q.id not in rec.involved:
            rec.involved.append(q.id)
    if len(going) > 1:
        rec.text += f" {' and '.join(q.name for q in going[1:])} go{'es' if len(going) == 2 else ''} too."
    if where == "retinue":
        p.occupation = "retainer"
    if hid in v.houses and not v.members(hid):
        h = v.houses[hid]
        if h.hh.land_acres >= 1:
            v.vacate(h.hh.land_acres, rec.id)
            v.cons.act({"kind": "seize_land", "household": hid, "acres": h.hh.land_acres, "note": "left empty"}, rec.id)
            rec.text += " The holding goes back to the lord."
    v.sync()


def traces(v, thief, victim, u: int, rec):
    """After a theft by night, what the victim's household might have seen: someone about near the store. It may
    be the thief (if they were met this month, with a chance that falls with the thief's intrigue), or someone
    innocent they also met (a wrong suspicion). These memories are all the victim has to go on; the truth is
    never consulted when they choose whom to suspect. Finding the store short is its own record (an
    observation the theft caused), and what they saw rests on it."""
    from .village import Record
    met = getattr(getattr(v, "work", None), "met", {}) or {}
    home = [m for m in v.members(victim.household) if m.age(u) >= 10]
    seen_by = [m for m in home if thief.id in met.get(m.id, ())]
    k = v.pack.get("court", {})
    notes = []                                       # (who remembers, kind, about, weight, what)
    for m in seen_by:
        if v.roll("trace", m.id, thief.id, u) < k.get("seen_chance", 0.5) * (1.2 - thief.skills.get("intrigue", 0.5)):
            notes.append((m, thief.id, 0.6, f"saw {thief.name} about near the store"))
            if m.id != victim.id:
                notes.append((victim, thief.id, 0.4, f"{m.name} saw {thief.name} about"))
    if home and v.roll("trail", thief.id, victim.id, u) < k.get("trail_chance", 0.3) * (1.2 - thief.skills.get("intrigue", 0.5)):
        # spilt grain, a trodden path: the trail leads to the thief's door
        notes.append((victim, thief.id, 0.5, f"a trail of spilt grain leads toward {thief.name}'s house"))
    for m in home:                                  # someone else who happened to be about
        others = sorted(x for x in met.get(m.id, ()) if x != thief.id and x in v.people and v.people[x].household != victim.household)
        if others and v.roll("trace_wrong", m.id, u) < k.get("wrong_chance", 0.25):
            o = v.people[stable_pick(v, others, "wrong", m.id, u)]
            notes.append((victim, o.id, 0.4, f"{o.name} was about that night"))
            break
    if not notes:
        return
    sus = sorted({about for _, about, _, _ in notes}, key=lambda x: v.people[x].name)
    found = v.add_record(Record("", u, "everyday", "conflict", f"{victim.name} finds grain gone from the store, and "
                                f"suspects {' or '.join(v.people[x].name for x in sus)}: "
                                f"{'; '.join(dict.fromkeys(w for _, _, _, w in notes))}.", victim.id, None, [rec.id],
                                involved=[victim.id] + sus))
    found.cause_types[rec.id] = "physical"
    victim.flags["robbed#rec"] = found.id
    for who, about, w, what in notes:
        v.cons.memory(who, "saw_near_store", about, found.id, w, what)


def stable_pick(v, xs, *key):
    from .personality import stable_rng
    return stable_rng(v.seed, *key).choice(xs)


def moot(v, a, t, what: str, u: int, rec):
    """The hundred court hears an accusation. It does not know the truth, but the truth leaves traces: a guilty
    man is more likely to be found out, a man already known as a thief more likely to be believed guilty, and
    standing counts. Found guilty: a fine (half to the one robbed as bot, half to the lord as wite), the name of
    thief, standing lost, and a grievance against the accuser. Cleared: the accuser loses standing and is
    resented. The pack's [court] table sets the odds and the fine."""
    k = v.pack.get("court", {})
    crime = {"flag": "thief", "memory": "thief", "word": "theft", "witness_memory": "saw_near_store"} | \
        k.get("crime", {}).get(what, {})
    wronged = v.people.get((t.secrets.get(what) or {}).get("with") or "")
    guilty = wronged is not None and (wronged.id == a.id or wronged.household == a.household
                                      or a.id in {x.id for x in violence_kin(v, wronged)})
    pr = k.get("guilty", 0.7) if guilty else k.get("innocent", 0.15)
    # the court's own rolls: an earlier conviction for the same kind of crime it gave judgment on itself (what
    # the institution remembers, not what the accused really did)
    roll = v.state.setdefault("court_roll", {})
    before = [rid for kind, rid in roll.get(t.id, []) if kind == crime["flag"]]
    pr += k.get("standing", 0.3) * (a.standing - t.standing) + (k.get("known_thief", 0.2) if before else 0.0)
    # oath-helpers: the accused clears himself with neighbours who will swear to his word, the accuser brings his
    # own. Who swears is a matter of friendship, kin and liking, and of what each swearer thinks of the accused
    # (a man they believe a thief finds no one to swear for him), never of the truth.
    def swearers(for_p, against):
        out = []
        for m in sorted(v.living(u), key=lambda q: q.id):
            if m.id in (a.id, t.id) or not m.present(u) or m.age(u) < 16:
                continue
            bond = v.rel(m.id, for_p.id)["affection"] + 0.5 * v.kin(m, for_p) + \
                0.5 * bool(mind.strongest(m, "friendship", for_p.id)) + \
                k.get("accepted_bond", 0.2) * bool(for_p.flags.get("accepted") or for_p.flags.get("risen")) - \
                k.get("stranger_bond", 0.2) * bool(for_p.flags.get("arrived") and not for_p.flags.get("accepted"))
            doubt = mind.reputation(v.pack, m, for_p.id, "thief")[0] if for_p is t else 0.0
            if bond - doubt - 0.5 * max(0.0, v.rel(m.id, against.id)["affection"]) >= k.get("oath_bond", 0.5):
                out.append(m)
        return out[: k.get("oath_max", 3)]
    for_t, for_a = swearers(t, a), swearers(a, t)
    pr += k.get("oath", 0.07) * (len(for_a) - len(for_t))
    # witnesses: those who remember seeing it (their own memory, right or wrong) speak against the accused
    seen = [m for m in sorted(v.living(u), key=lambda q: q.id) if m.present(u) and m.id not in (a.id, t.id)
            and mind.recall(m, crime["witness_memory"], t.id) >= 0.3][: k.get("witness_max", 3)]
    if seen:
        pr += k.get("witness", 0.15) * len(seen)
        rec.text += f" {', '.join(m.name for m in seen)} say{'s' if len(seen) == 1 else ''} what they saw."
        rec.involved += [m.id for m in seen if m.id not in rec.involved]
    if for_t or for_a:
        rec.text += "".join(f" {', '.join(m.name for m in xs)} swear{'s' if len(xs) == 1 else ''} for {who.name}."
                            for xs, who in ((for_t, t), (for_a, a)) if xs)
        rec.involved += [m.id for m in for_t + for_a if m.id not in rec.involved]
    pr = max(0.02, min(0.95, pr))
    convicted = v.roll("moot", a.id, t.id, u) < pr
    rec.outcome = (rec.outcome + "; " if rec.outcome else "") + \
        f"court: {'guilty' if guilty else 'innocent'}, convicted with chance {pr:.0%}: {'yes' if convicted else 'no'}"
    from .village import Record
    # the court's judgment is its own record: it depends on the accusation that brought the case
    court = v.add_record(Record("", u, "local", "conflict", f"The hundred court hears {a.name}'s charge "
                                f"of {crime['word']} against {t.name}.", a.id, t.id, [rec.id] + before[-1:],
                                involved=[a.id, t.id] + [m.id for m in seen + for_t + for_a]))
    for c in court.cause:
        court.cause_types[c] = "institutional"
    court.text += " The court gives judgment."
    # the sentence (or the clearing) is its own record, resting on the court's judgment: what follows cites it
    verdict = v.add_record(Record("", u, "local", "conflict", "", a.id, t.id, [court.id], involved=[a.id, t.id]))
    verdict.cause_types[court.id] = "institutional"
    for m in for_t:                                 # those who stood by him are remembered, by both sides
        v.cons.memory(t, "gratitude", m.id, court.id, 0.5, f"{m.name} swore for {t.name} at the court")
        v.cons.memory(a, "grievance", m.id, court.id, 0.2, f"{m.name} swore against {a.name}'s word")
    for m in for_a:
        v.cons.memory(a, "gratitude", m.id, court.id, 0.4, f"{m.name} swore for {a.name} at the court")
        v.cons.memory(t, "grievance", m.id, court.id, 0.3, f"{m.name} swore against {t.name}")
    if convicted:
        roll.setdefault(t.id, []).append([crime["flag"], verdict.id])
    if convicted and crime.get("wergild_pm"):
        _wergild(v, a, t, crime, verdict, u, k)
        return
    if convicted:
        fine = round(min(crime.get("fine_pm", k.get("fine_pm", 6.0)), max(0.0, v.houses[t.household].food())) * v.pm, 1)
        if fine > 0:
            v.cons.act({"kind": "transfer", "from": t.household, "to": a.household, "amount": round(fine / 2, 1),
                        "note": "bot to the one robbed"}, verdict.id)
            lord = v.state.get("lord_house")
            if lord and lord in v.houses and lord != t.household:
                v.cons.act({"kind": "transfer", "from": t.household, "to": lord, "amount": round(fine / 2, 1),
                            "note": "wite to the lord"}, verdict.id)
        t.flags[crime["flag"]], t.flags[crime["flag"] + "#rec"] = u, verdict.id
        for m in v.members(a.household):           # those at the court know it first-hand; the rest hear it said
            if m.age(u) >= 14:
                v.cons.memory(m, crime["memory"], t.id, verdict.id, 0.8, f"{t.name} was found guilty of {crime['word']}")
        v.cons.person(t, "standing", -k.get("standing_loss", 0.15), verdict.id)
        v.cons.memory(t, "grievance", a.id, verdict.id, 0.6, f"accused by {a.name} before the court")
        v.cons.memory(t, "shame", None, verdict.id, 0.5, f"fined for {crime['word']}")
        t.secrets.pop(what, None) if guilty else None
        verdict.text += f"The court finds {t.name} guilty of {crime['word']}, and {t.name} is fined" + \
            (f" ({fine / v.pm:.1f} months' food)." if fine > 0 else ", though there is nothing to pay with.")
    else:
        # the court clears him, but the accuser's suspicion does not simply go away
        v.cons.memory(a, "suspects", t.id, verdict.id, k.get("lingering_suspicion", 0.5), f"still thinks {t.name} took it")
        v.cons.person(a, "standing", -k.get("false_loss", 0.08), verdict.id)
        v.cons.memory(t, "grievance", a.id, verdict.id, 0.7 if not guilty else 0.3, f"falsely accused by {a.name}"
                      if not guilty else f"accused by {a.name}")
        v.cons.relationship(t.id, a.id, "affection", -0.4, verdict.id, lo=-1.0)
        verdict.text += f"The court clears {t.name} of {crime['word']}" + (", and the neighbours think the less of " + a.name + "." if not guilty else ".")


def violence_kin(v, p):
    from . import violence
    return violence.kin(v, p)


def _wergild(v, a, t, crime, rec, u, k):
    """A killing proven at the court: the killer's kin pay the dead man's price (wergild) to the dead man's kin,
    as much as they can; if they cannot pay it all, the killer is outlawed and must leave."""
    price = crime["wergild_pm"] * v.pm
    have = max(0.0, v.houses[t.household].food() - 1.0) * v.pm
    paid = round(min(price, have), 1)
    if paid > 0:
        v.cons.act({"kind": "transfer", "from": t.household, "to": a.household, "amount": paid,
                    "note": "wergild to the dead man's kin"}, rec.id)
    t.flags[crime["flag"]], t.flags[crime["flag"] + "#rec"] = u, rec.id
    for m in v.members(a.household):
        if m.age(u) >= 14:
            v.cons.memory(m, crime["memory"], t.id, rec.id, 0.9, f"{t.name} was found guilty of {crime['word']}")
    v.cons.person(t, "standing", -k.get("standing_loss", 0.15) * 2, rec.id)
    if paid >= price - 1e-6:
        rec.text += f"The court finds {t.name} guilty; {t.name}'s kin pay the wergild."
        v.cons.memory(t, "shame", None, rec.id, 0.7, f"found guilty of {crime['word']}")
        for m in v.members(a.household):           # the price paid eases the feud
            v.cons.memory(m, "grievance", t.id, rec.id, 0.0, "wergild paid")
            for mm in [x for x in m.memories if x.kind == "grievance" and x.about == t.id]:
                mm.weight = round(mm.weight * crime.get("wergild_eases", 0.5), 3)
    else:
        rec.text += f"The court finds {t.name} guilty; the wergild cannot be found, and {t.name} is outlawed."
        leave(v, t, "greenwood", u, rec)


def holding(v, hid: str, name: str, delta: float, rec):
    """h.<name> += / -= from a pack effect. Food and goods are village outcomes the economy has no action for
    (logged with the record); oxen lost go through seize_livestock; land gained comes from the demesne or
    new ground (logged), land lost goes back to the demesne through seize_land."""
    h = v.houses[hid]
    if name in ("food", "silver"):
        x = max(delta, -max(0.0, h[name]))
        v.adjust(hid, x * v.pm, "food" if name == "food" else "goods", rec.id)
    elif name == "animals":
        if delta < 0 and h["animals"] >= 1:
            v.act({"kind": "seize_livestock", "household": hid, "to": "", "head": min(-delta, h["animals"])}, rec.id)
        elif delta > 0:
            h.hh.livestock += delta
            v.econ.log.append({"kind": "village", "what": "oxen", "household": hid, "head": delta, "record": rec.id})
    elif name == "land":
        if delta < 0:
            v.act({"kind": "seize_land", "household": hid, "acres": min(-delta, h["land"])}, rec.id)
        else:
            st = v.settlement
            take = min(delta, st.demesne_acres) if rec.action != "clear_waste" else 0.0
            st.demesne_acres -= take
            h.hh.land_acres = round(h.hh.land_acres + delta, 1)
            v.econ.log.append({"kind": "village", "what": "land", "household": hid, "acres": delta,
                               "from": "demesne" if take else "new ground", "record": rec.id})
    else:
        h[name] = max(0.0, h.get(name, 0) + delta)
    h["cause"][name] = rec.id


def add_debt(v, dh: str, ch: str, amount: float, u: int, rid: str, kind: str, months: int = 12):
    """A debt with no grain changing hands now (a fee, a fine): an obligation in the shared economy."""
    y, m = divmod(u + months, 12)
    hh = v.econ.household(dh)
    v.state["ob_seq"] = v.state.get("ob_seq", 0) + 1
    oid = f"{dh}:{kind}:{int(v.state['ob_seq'])}"
    hh.obligations.append(S.Obligation(ch, "debt", round(amount * v.pm, 1), y, m + 1, id=oid, note=kind))
    v.ob_rec[oid] = rid


def repay(v, a, t, rec):
    d = v.debts.get((a.household, t.household))
    if not d:
        return
    h = v.houses[a.household]
    keep = 2 * mind.hh_need(v, a.household)
    can = max(0.0, h.food() - keep) * v.pm
    paid = 0.0
    for ob in sorted(d["obs"], key=lambda o: (o.due_year or 0, o.id)):
        x = min(can, ob.amount)
        if x <= 0:
            break
        v.act({"kind": "repay", "household": a.household, "obligation": ob.id, "amount": round(x, 1)}, rec.id)
        can -= x
        paid += x
    h["cause"]["food"] = rec.id
    if paid > 0:                                    # the creditor sees the debtor keep their word
        whole = max(1e-6, d["amount"] * v.pm)
        if paid >= whole - 0.5:
            rec.text += f" {a.name} keeps {pron(a, 'her')} word."
        v.cons.memory(t, "kept_word", a.id, rec.id, round(min(1.0, 0.3 + 0.7 * paid / whole), 2),
                      f"{a.name} paid back what was owed")
    rec.outcome = (rec.outcome + "; " if rec.outcome else "") + \
        f"repaid {paid / v.pm:.0f} of {d['amount']:.0f} months' food"


def seize(v, creditor, debtor, rec):
    """Oxen first, then land, valued at the economy's ox price and the pack's land price (both inferred)."""
    d = v.debts.get((debtor.household, creditor.household))
    if not d:
        return
    h = v.houses[debtor.household]
    owed = sum(ob.amount for ob in d["obs"])
    ox, acre = S.param("ox_price_kg_grain", v.pick), v.pack["economy"]["land_price_kg_per_acre"]
    value = 0.0
    while value < owed - 0.5 * v.pm and h["animals"] >= 1:
        v.act({"kind": "seize_livestock", "household": h.id, "to": creditor.household, "head": 1}, rec.id)
        value += ox
    if value < owed - 0.5 * v.pm and h["land"] >= 1:
        acres = min(h["land"], max(1, round((owed - value) / acre)))
        # land taken for a debt to the lord goes back to his demesne, not into his household's holding
        to = {} if creditor.household == v.state.get("lord_house") else {"to": creditor.household}
        v.act({"kind": "seize_land", "household": h.id, "acres": acres} | to, rec.id)
        value += acres * acre
        rec.outcome = (rec.outcome + "; " if rec.outcome else "") + f"{acres:g} acres of land taken"
    for ob in sorted(d["obs"], key=lambda o: (o.due_year or 0, o.id)):   # what was taken settles the debt, in kind
        x = min(ob.amount, value)
        if x > 0:
            ob.amount = round(ob.amount - x, 1)
            value -= x
            v.econ.log.append({"kind": "village", "what": "debt settled in kind", "obligation": ob.id, "kg": round(x, 1),
                               "record": rec.id})
    h["cause"]["food"] = h["cause"]["animals"] = h["cause"]["land"] = rec.id
    for m in v.members(debtor.household):
        v.cons.memory(m, "grievance", creditor.id, rec.id, 0.6, rec.text)


def soldiers(v, w, u, rec):
    """An army passes: the shared economy's forage takes grain from every store and damages the fields; oxen
    are driven off; everyone sees it."""
    from .village import Record
    s = v.pack["soldiers"]
    took = v.add_record(Record("", u, "economy", "military", w.get("army_text", "Soldiers pass through and take what they find."),
                               cause=[rec.id]))
    before = {hid: h.hh.store_kg for hid, h in v.houses.items()}
    v.act({"kind": "forage", "settlement": v.sid, "share": s["food_taken"] * s["share_hit"],
           "fields_damaged": s["field_damage"], "cause": w["id"]}, took.id)
    for hid, h in sorted(v.houses.items()):
        hidden = any(m.flags.get("hid_grain") and u - m.flags["hid_grain"] < 24 for m in v.members(hid))
        if hidden and before[hid] > h.hh.store_kg:
            v.adjust(hid, 0.7 * (before[hid] - h.hh.store_kg), "food", took.id)    # what was hidden is kept
        if h["animals"] >= 1 and v.roll("forage_animal", hid, w["id"]) < 0.6 * s["share_hit"]:
            v.act({"kind": "seize_livestock", "household": hid, "to": "", "head": 1}, took.id)
        h["cause"]["food"] = h["cause"]["animals"] = took.id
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
        hid = v.state["lord_house"] if spec.get("becomes_lord") else \
            v.new_house(spec["occupation"], food=spec.get("food", 6.0), rid=rec.id)
    occ = spec["occupation"]
    if partner is not None:
        # a husband moving in takes up work fit for a man (not his wife's place as housewife or maid)
        occ = "housewife" if sex == "f" else (partner.occupation if partner.occupation in v.occupations
                                              and partner.occupation not in ("housewife", "maid") else "ceorl")
    p = v.add(pid, sex, u - 12 * r.randint(*spec["age"]) - r.randint(0, 11), occ, hid, role=kind,
              culture=spec.get("culture", "english"), incomer=True, persona=spec.get("personality"))
    p.flags["arrived"] = u
    p.goal = mind.goal(v.pack, p, u, v)
    from . import knowhow
    knowhow.grown_skills(v, p, u, "elsewhere", rec.id)
    from . import lore
    lore.incomer(v, p, u, rec)                       # a story from where they came from, in their own reading
    rec.involved.append(p.id)
    if spec.get("becomes_lord"):
        lh = v.state["lord_house"]
        stay = [m for m in v.people.values() if m.household == lh and m.id != p.id and m.alive(u)]
        if stay:                                          # the old lord's family keep a free holding (inferred)
            dp = v.pack["lordship"]["dispossessed"]
            nh = v.new_house("ceorl", land=dp["acres"], oxen=dp["oxen"], cls="free", rid=rec.id)
            v.act({"kind": "transfer", "from": lh, "to": nh, "amount": round(dp["food"] * v.pm, 1),
                   "note": "the old lord's family leave with what they can"}, rec.id)
            for m in stay:
                m.household = nh
            v.houses[nh]["cause"]["food"] = rec.id
        v.state["lord"] = p.id
        p.role = "lord"
    if partner is not None:
        v.marry(partner, p, u, rec.id)
    rec.text += f" ({p.name} arrives.)"
    v.tell_newcomer(p, u, rec.id)
    from . import abroad
    abroad.past(v, p, kind, u, rec)                  # where they came from, and whether anyone here knows them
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
        p.household = v.new_house("cottar")
        home = v.houses[p.household]
        p.flags["home_new"] = 1
    rec = v.add_record(Record("", u, "life", "travel",
                              f"{p.name} comes home after {yrs:.0f} years "
                              + ({"town": "in the towns" + (f", with {gain:.0f} pounds of silver" if gain >= 1 else ", no richer"),
                                  "greenwood": "as an outlaw in the woods"}.get(was, "away")) + ".",
                              p.id, cause=[], involved=[p.id]))
    p.flags["returned"] = u
    p.flags["returned#rec"] = rec.id
    if p.flags.get("home_new") and v.places is not None:
        v.places.cite(p.household, u, rec.id)         # the house he takes is explained by his coming home
    if p.flags.pop("home_new", None):                  # a new household starts with a little food (inferred)
        v.adjust(home.id, 6.0 * v.pm, "food", rec.id)
    if gain > 0:                                       # silver brought home: goods, and grain bought with some of it
        v.adjust(home.id, gain * v.pack["economy"]["silver_food"] * v.pm, "food", rec.id)
        v.adjust(home.id, gain * v.pack["economy"]["silver_food"] * v.pm, "goods", rec.id)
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
         "transfer", "lend", "sell_animal", "buy_ox", "buy_land", "manor_loan", "seize", "levy", "lord", "incomer", "new_house", "moot", "at_court", "traces", "wound", "watch", "take_holding", "tell_spouse", "help_fields", "apprentice", "hand", "reeve", "carrier", "self_teach", "offer", "brawl", "ambush", "steal_beast", "occupation"}


PROVENANCE_KINDS = ("evidence", "model", "invented")
NO_NUMBERS = {"pack", "labels", "names", "channels", "recorded", "scenario", "skills", "occupation", "provenance"}


def provenance_gaps(pack: dict) -> list[str]:
    """Every table that sets numbers says where they come from (pack [provenance.<table>]): evidence, model or
    invented. The simulation owns its world; this keeps real-world inspiration apart from our own rules."""
    pv, out = pack.get("provenance", {}), []
    for name, t in pack.items():
        if name in NO_NUMBERS:
            continue
        if name not in pv:
            out.append(f"provenance: table [{name}] has no entry")
        elif pv[name].get("kind") not in PROVENANCE_KINDS:
            out.append(f"provenance: [{name}] kind must be one of {', '.join(PROVENANCE_KINDS)}")
        for k, x in (pv.get(name, {}).get("keys") or {}).items():
            if str(x).split(":")[0] not in PROVENANCE_KINDS:
                out.append(f"provenance: [{name}].{k} must start with one of {', '.join(PROVENANCE_KINDS)}")
    return out


def trait_problems(pack: dict) -> list[str]:
    """The trait catalogue and its correlations: known ids, legacy links to real dimensions, no correlation
    between two legacy traits (they were drawn independently), and a valid correlation matrix."""
    from . import personality as P
    out = []
    dims = {d["id"] for d in pack["personality"]["dimension"]}
    cat = P.catalogue(pack)
    ids = [t["id"] for t in cat]
    legacy = {t["id"] for t in cat if t.get("legacy")}
    for t in cat:
        if t.get("legacy") and t["legacy"] not in dims:
            out.append(f"trait {t['id']}: legacy dimension {t['legacy']} is not a personality dimension")
        if not t.get("legacy") and t["id"] in dims:
            out.append(f"trait {t['id']}: shares a dimension's name but has no legacy link")
    for pair, r in pack["personality"].get("correlation", {}).items():
        a, _, b = pair.partition("|")
        if a not in ids or b not in ids:
            out.append(f"correlation {pair}: unknown trait")
        elif a in legacy and b in legacy and r:
            out.append(f"correlation {pair}: both are legacy traits, drawn independently; must be 0")
        elif not -0.5 <= r <= 0.5:
            out.append(f"correlation {pair}: {r} is stronger than 0.5")
    if cat and not out:
        try:
            P._cholesky(P.correlation(pack, ids))
        except ValueError as e:
            out.append(str(e))
    return out


def validate(pack: dict) -> list[str]:
    from .generator import POOLS
    out = provenance_gaps(pack)
    from . import personality as P
    dims = P.persona_keys(pack)
    out += trait_problems(pack)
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
