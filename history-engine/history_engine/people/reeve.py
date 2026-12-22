"""The reeve's office as work a man does, and what it leaves behind him.

A reeve is one of the villeins, chosen by the lord (Village.choose_reeve), who answers for the manor's work. Two
duties here, each his own decision:

- After harvest, a household that did less of its owed week-work than it should comes before him: he counts it as
  arrears (the household owes the lord, and resents him for it) or lets it pass (it does not, and is grateful). A
  reeve who lets things pass risks the lord hearing of it (pack [reeve] lord_hears_slack: a chance; the lord's own
  memory then, never the truth of what the reeve meant).
- A hungry household asks for grain from the lord's barn (resolver.manor_loan): when the manor's custom allows a
  loan at all, the reeve himself decides whether to lend to this asker (his own view of them: kin, friendship, what
  he thinks of them), and they remember it, gratitude or grievance.
- At Michaelmas he renders his account of the demesne: honestly, or keeping some back for himself (pack [reeve]
  skim_kg). A short account may be found out (find_short, less likely the better his stewardship); if it is, the
  lord thinks him a cheat, fines him and puts him out of the office. An honest account is remembered as good service
  (served_well, read as reliable).

His term runs `term` months; at its end the lord chooses again, on what he has seen of every man, the reeve
included. What the office leaves on the man is what the neighbours and the lord remember of how he served
(grievance, gratitude, cheated, served_well), each read later through their own views.
"""
from __future__ import annotations

from . import mind


def cfg(v) -> dict:
    return v.pack.get("reeve", {})


def arrears(v, head, miss_days: float, causes: list, u: int):
    """A household's missed week-work comes before the reeve. Returns the decision record, or None if there is
    no reeve to decide (or he is of that household): the arrears are then counted as before."""
    from . import resolver
    r = v.reeve()
    if r is None or head is None or r.household == head.household or not cfg(v).get("duties", True):
        return None
    sit = v.work._situation("reeve_arrears", r, head, causes)
    if sit is None:
        return None
    rec = resolver.resolve(v, sit, u)
    rec.text += f" ({round(miss_days)} days.)"
    if rec.action == "let_it_pass":
        _slack(v, r, head, rec, u, f"{r.name} let {head.name}'s week-work go uncounted")
    return rec


def lends(v, asker, ask, u: int):
    """The reeve's own answer to one who asks for the lord's grain (ask: the asking record). None if there is no
    sitting reeve, or the asker is of his household: the manor's custom answers alone."""
    from . import resolver
    r = v.reeve()
    if r is None or asker is None or r.household == asker.household or not cfg(v).get("duties", True):
        return None
    sit = v.work._situation("reeve_lends", r, asker, [ask.id])
    return resolver.resolve(v, sit, u) if sit is not None else None


def _slack(v, r, head, rec, u, what):
    if v.roll("slack_heard", r.id, head.id, u) < cfg(v).get("lord_hears_slack", 0.3):
        lord = v.people.get(v.state.get("lord", ""))
        if lord is not None and lord.alive(u):
            from .village import Record
            heard = v.add_record(Record("", u, "local", "politics", f"{lord.name} hears that {what}.", lord.id, r.id,
                                        [rec.id], involved=[lord.id, r.id]))
            heard.cause_types[rec.id] = "informational"
            v.cons.memory(lord, "cheated", r.id, heard.id, cfg(v).get("slack_weight", 0.4), what)


def michaelmas(v, u: int):
    """The sitting reeve renders his account; a finished term ends (Village.choose_reeve then asks again)."""
    from . import resolver
    from .village import Record
    k = cfg(v)
    r = v.reeve()
    lord = v.people.get(v.state.get("lord", ""))
    if r is None or lord is None or not lord.alive(u) or not k.get("duties", True):
        return
    sit = v.work._situation("reeve_account", r, lord, [r.flags.get("reeve#rec", "start")])
    if sit is not None:
        rec = resolver.resolve(v, sit, u)
        if rec.action == "keep_some_back":
            lh = v.state.get("lord_house")
            if lh in v.houses:
                v.act({"kind": "transfer", "from": lh, "to": r.household, "amount": k.get("skim_kg", 60.0),
                       "note": "kept back from the account"}, rec.id)
                v.houses[r.household]["cause"]["food"] = rec.id
            found = v.roll("account_found", r.id, u) < k.get("find_short", 0.35) * (1.3 - r.skills.get("stewardship", 0.5))
            if found:                                          # the truth resolves what can be found, nothing more
                f = v.add_record(Record("", u, "local", "politics", f"{lord.name} finds {r.name}'s account short, "
                                        f"puts him out of the office, and fines him.", lord.id, r.id, [rec.id],
                                        involved=[lord.id, r.id]))
                f.cause_types[rec.id] = "institutional"
                v.cons.memory(lord, "cheated", r.id, f.id, k.get("found_weight", 0.8), f"{r.name}'s short account")
                if lh in v.houses:
                    v.act({"kind": "transfer", "from": r.household, "to": lh,
                           "amount": k.get("skim_kg", 60.0) * k.get("fine_times", 2.0), "note": "reeve's fine"}, f.id)
                    v.houses[r.household]["cause"]["food"] = f.id
                v.cons.person(r, "standing", -k.get("dismissed_standing", 0.5), f.id)
                end(v, r, f, "dismissed_reeve")
                return
        else:
            v.cons.memory(lord, "served_well", r.id, rec.id, k.get("honest_weight", 0.6), f"{r.name}'s true account")
    if u - r.flags.get("reeve", u) >= k.get("term", 24):
        e = v.add_record(Record("", u, "local", "politics", f"{r.name}'s term as reeve ends.", r.id, None,
                                [r.flags.get("reeve#rec", "start")], involved=[r.id]))
        end(v, r, e, "former_reeve")


def end(v, r, rec, flag: str):
    v.state.pop("reeve", None)
    r.flags.pop("reeve", None)
    r.flags[flag], r.flags[flag + "#rec"] = v.now, rec.id
