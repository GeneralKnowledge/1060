"""Violence: quarrels that come to blows, beasts stolen to sell, killings, and those who saw.

Every act here is resolved by the simulation (who wins a fight, whether a blow kills, whether anyone is about to
see), and every person's later choice reads only what they saw, were told or remember: a witness remembers the
blow, the victim's kin remember the grievance and may take up the feud, and the hundred court hears what
witnesses and oath-helpers can say (resolver.moot), never the truth itself. Rates are pack [violence] model
values.
"""
from __future__ import annotations


def cfg(v) -> dict:
    return v.pack.get("violence", {})


def kin(v, p) -> list:
    """Those who take up a wrong done to p: the grown members of p's household, parents, children, siblings."""
    u = v.now
    out = {m.id: m for m in v.members(p.household) if m.age(u) >= 14 and m.id != p.id}
    for x in list(p.parents) + list(p.children):
        q = v.people.get(x)
        if q and q.alive(u) and q.age(u) >= 14:
            out[q.id] = q
    for x in p.parents:
        par = v.people.get(x)
        for s in (par.children if par else []):
            q = v.people.get(s)
            if q and q.id != p.id and q.alive(u) and q.age(u) >= 14:
                out[q.id] = q
    return [out[k] for k in sorted(out)]


def witnesses(v, a, t, rec, kind: str, weight: float, note: str) -> list:
    """Who happened to see: people a met this month (they were about), each with a chance (pack see_chance).
    Each remembers it of `a` as their own memory `kind`."""
    met = getattr(getattr(v, "work", None), "met", {}) or {}
    seen = []
    for qid in sorted(met.get(a.id, ())):
        q = v.people.get(qid)
        if q is None or q.id in (a.id, t.id if t else "") or not q.alive(v.now) or q.age(v.now) < 10:
            continue
        if v.roll("witness", kind, a.id, q.id, v.now) < cfg(v).get("see_chance", 0.3):
            v.cons.memory(q, kind, a.id, rec.id, weight, note)
            seen.append(q)
    if seen:
        rec.text += f" {', '.join(q.name for q in seen[:3])}{' and others' if len(seen) > 3 else ''} saw it."
        rec.involved += [q.id for q in seen if q.id not in rec.involved]
    return seen


def brawl(v, a, t, rec):
    """`brawl a t`: a quarrel comes to blows. The stronger and bolder usually has the better of it; the loser is
    hurt, and now and then a blow kills. The one who struck first is remembered for it by those who saw, the one
    struck bears a grievance and fear, and their kin take up the grievance (a feud can start here)."""
    k = cfg(v)
    u = v.now
    sa = a.health + a.persona["courage"] + 0.02 * min(40, a.age(u)) - 0.03 * max(0, a.age(u) - 45)
    st = t.health + t.persona["courage"] + 0.02 * min(40, t.age(u)) - 0.03 * max(0, t.age(u) - 45)
    r = v.roll("brawl", a.id, t.id, u)
    a_wins = r < 0.5 + 0.4 * (sa - st)
    win, lose = (a, t) if a_wins else (t, a)
    rec.text += f" They come to blows, and {win.name} has the better of it."
    a.secrets["assault"] = {"with": t.id, "since": u, "record": rec.id}
    witnesses(v, a, t, rec, "saw_violence", 0.6, f"saw {a.name} strike {t.name}")
    v.cons.memory(t, "grievance", a.id, rec.id, 0.7, f"struck by {a.name}")
    v.cons.memory(t, "fear", a.id, rec.id, 0.4 if a_wins else 0.1, f"afraid of {a.name}")
    t.flags["assaulted"] = u
    t.flags["assaulted#rec"] = rec.id
    for m in kin(v, t):
        if m.id != a.id:
            v.cons.memory(m, "grievance", a.id, rec.id, k.get("kin_grievance", 0.4), f"{a.name} struck {t.name}")
    if v.roll("brawl_kill", a.id, t.id, u) < k.get("kill_chance", 0.03):
        rec.text += f" {lose.name} falls and does not get up."
        death(v, lose, win, rec, "killed in a brawl", secret=False)
    else:
        _wound(v, lose, k.get("wound", 0.3), rec)


def _wound(v, p, amount, rec):
    v.cons.person(p, "health", -amount, rec.id)
    if p.health < 0.75:
        v.cons.open("wounded", p.id, rec.id, rec.text[:80])
    if p.id not in rec.involved:
        rec.involved.append(p.id)


def death(v, dead, killer, rec, how: str, secret: bool):
    """A killing: the dead's kin carry the loss as a grievance against whoever they believe did it. If it was in
    the open (a brawl), those who saw know; if by stealth, only the killer knows and the kin must find out."""
    from .village import Record
    u = v.now
    killer.secrets["murder"] = {"with": dead.id, "since": u, "record": rec.id}
    v.die(dead, u, how, rec)
    killer.flags["killed"] = u
    killer.flags["killed#rec"] = rec.id
    for m in kin(v, dead):
        if m.id == killer.id:
            continue
        m.flags["kin_killed"] = u
        m.flags["kin_killed#rec"] = rec.id
        m.flags["kin_killed_who"] = dead.id
        if not secret:
            v.cons.memory(m, "grievance", killer.id, rec.id, 0.9, f"{killer.name} killed {dead.name}")
    if secret:
        found = v.add_record(Record("", u, "life", "conflict", f"{dead.name} is found dead in the wood.", None, None,
                                    [rec.id], involved=[dead.id]))
        for m in kin(v, dead):
            m.flags["kin_killed#rec"] = found.id


def ambush(v, a, t, rec):
    """`ambush a t`: a killing by stealth. The killer's skill against the chance of being seen; if seen, the
    witness knows who did it, otherwise the kin know only that their own is dead."""
    k = cfg(v)
    u = v.now
    if v.roll("ambush", a.id, t.id, u) < k.get("ambush_fails", 0.35) * (1.3 - a.skills.get("intrigue", 0.5)):
        rec.text += f" {t.name} fights {a.name} off and gets away hurt."
        _wound(v, t, k.get("wound", 0.3), rec)
        v.cons.memory(t, "grievance", a.id, rec.id, 0.9, f"{a.name} tried to kill {t.name}")
        v.cons.memory(t, "fear", a.id, rec.id, 0.7, f"afraid of {a.name}")
        a.secrets["assault"] = {"with": t.id, "since": u, "record": rec.id}
        t.flags["assaulted"] = u
        t.flags["assaulted#rec"] = rec.id
        return
    rec.text += f" {t.name} does not come home."
    witnesses(v, a, t, rec, "saw_violence", 0.8, f"saw {a.name} on the path with {t.name} that day")
    death(v, t, a, rec, "killed by an unknown hand", secret=True)


def beast_theft(v, a, t, rec):
    """`steal_beast a t`: a beast taken by night and driven to market to sell. The goods are the thief's; the
    owner finds the beast gone (flag robbed); someone about may have seen the thief with it."""
    k = cfg(v)
    h = v.houses.get(t.household)
    if h is None or h["animals"] < 1:
        rec.text += " There is nothing in the fold worth the risk."
        return
    v.act({"kind": "seize_livestock", "household": t.household, "to": "", "head": 1}, rec.id)
    v.adjust(a.household, k.get("beast_kg", 60.0), "goods", rec.id)
    rec.text += f" The beast is driven off and sold at market."
    a.secrets["theft"] = {"with": t.id, "since": v.now, "record": rec.id}
    t.flags["robbed"] = v.now
    t.flags["robbed#rec"] = rec.id
    witnesses(v, a, t, rec, "saw_near_store", 0.6, f"saw {a.name} driving a beast by night")
