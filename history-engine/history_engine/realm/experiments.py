"""Experiments on the realm prototype.

Every experiment builds its runs from the same seed, so every branch starts from the same initial world
(checked: the region digest before any intervention is identical). An intervention is a ledger event with a
`fact:experiment:` cause; everything after it is the simulation's own doing.

1. `ladder` (acceptance 1): the same person in different circumstances. A landless, B inherits a plot of
   manor land with a team share, C comes by a 1200 kg grain store, D is appointed reeve, E inherits the plot
   and loses it in year 4, F gains, loses and regains it. Reports options, opportunities by situation,
   could-not reasons, orders, contacts, outcomes and ledger chains holding -> option -> decision -> world
   change -> later consequence.
2. `competing` (acceptance 2): the manor's render, the community's collection and the court's fine fall on
   the same household's grain in the same month. Every claim is recorded, the grain can be paid only once,
   and no claim is valid just because it was made: the household decides each one.
3. `beliefs`: two people with identical holdings who differ only in what they believe about the lord's right
   to render receive the same order.
4. `forced`: take one kind of holding away and recompute options: each option lost must name the missing
   requirement in machine-readable form.
5. `counterfactual`: the same seeds with and without each entity; land, people and grain kept.
6. `delegation`: vary the reeve (loyalty, competence, relationship to the lord, recognition, skimming).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .world import Realm, load

DEARTH = {1: "failure", 2: "failure"}      # the second and third years' harvests fail; nothing else is scripted
VARIANTS = {"full": {}, "no_manor": {"no_manor": True}, "no_court": {"no_court": True},
            "no_community": {"no_community": True}}
OUTCOMES = ["hunger_months", "died_hunger", "left", "thefts", "relief_kg", "seized_kg", "evictions",
            "convictions_true", "convictions_false", "grain_gini", "orders"]
HOLDING_REQ = ("own:", "use:", "control:", "right:", "righttype:", "claimable:", "member:", "access:", "office",
               "delegated", "followers", "able_to_pay", "can_substitute")


# ---------------------------------------------------------------- ledger chains

def children(w: Realm) -> dict:
    out = defaultdict(list)
    for r in w.region.ledger:
        for c in r["causes"]:
            out[c].append(r)
    return out


def chains(w: Realm, pid: str, limit: int = 4) -> dict:
    """holding -> eligible action -> decision -> world change -> later consequence, by ledger id. A decision
    counts as `holding-based` when the chosen action had a requirement on a holding, office, right, membership
    or access."""
    kids = children(w)
    out, n_dec, n_hold, n_change, n_later = [], 0, 0, 0, 0
    for r in w.region.ledger:
        if r["kind"] != "decision" or r.get("actor") != pid:
            continue
        n_dec += 1
        req = [q for q in r.get("requires", []) if q.startswith(HOLDING_REQ)]
        change = [c for c in kids.get(r["id"], []) if c["kind"] not in ("decision",)]
        later = [g for c in change for g in kids.get(c["id"], [])]
        later += [g for c in kids.get(r["id"], []) if c["kind"] == "decision" for g in [c]]
        if req:
            n_hold += 1
        if change:
            n_change += 1
        if later:
            n_later += 1
        if req and change:
            out.append({"holdings": r.get("holdings"), "requires": req, "offered": r.get("offered"),
                        "decision": r["id"], "text": r["text"], "unit": r["unit"],
                        "world_change": [(c["id"], c["kind"], c["text"]) for c in change[:3]],
                        "later": [(g["id"], g["kind"], g["text"]) for g in later[:3]]})
    out.sort(key=lambda x: (not x["later"], x["unit"]))
    seen, ex = set(), []
    for x in out:                       # one example per kind of action, those with later consequences first
        k = x["text"].split(" chooses to ")[-1].split(" (")[0]
        if k not in seen and len(ex) < limit:
            seen.add(k)
            ex.append(x)
    out = ex
    return {"decisions": n_dec, "holding_based": n_hold, "with_world_change": n_change, "with_later_consequence": n_later,
            "examples": out}


# ---------------------------------------------------------------- acceptance 1: the same person

LADDER = {"A": "landless, no stores", "B": "inherits a 15-acre plot of manor land with a team share",
          "C": "comes by a 1200 kg grain store", "D": "appointed reeve of the manor",
          "E": "inherits the plot, loses it in year 4", "F": "inherits the plot, loses it in year 3, regains it in year 5"}


def subject(w: Realm):
    """The person the ladder follows: the first landless adult on their own (the first beggar)."""
    hid = sorted(h for h, k in w.kinds.items() if k == "landless")[0]
    return w.persons[w.heads[hid]]


def _cause(w: Realm, what: str) -> str:
    return f"fact:experiment:{what}:{w.u}"


def ladder_run(seed: int, case: str, pack=None, weather=None) -> dict:
    pack = pack or load()
    w = Realm(pack, seed=seed, weather=DEARTH if weather is None else weather)
    digest0 = w.region.digest()
    p = subject(w)
    hooks = {}
    y0 = w.years[0] * 12
    if case in ("B", "E", "F"):
        w.grant_plot(p, 15.0, _cause(w, "inherit_plot"))
    if case == "C":
        h = w.hh(p)
        h.store_kg += 1200.0
        w.record("grain_received", f"{p.name} comes by 1200 kg of grain from a kinsman outside the hundred",
                 [_cause(w, "grain_store")], dst=h.id, kg=1200.0)
    if case == "D":
        man = next(e for e in w.entities.values() if e.kind == "manor")
        w.appoint(man, "reeve", p, _cause(w, "appoint_reeve"), "appointed by the lord (experiment)")
    if case == "E":
        hooks[y0 + 36] = lambda ww: ww.take_plot(p, _cause(ww, "lose_plot"), "a kinsman's claim to it is upheld")
    if case == "F":
        hooks[y0 + 24] = lambda ww: ww.take_plot(p, _cause(ww, "lose_plot"), "a kinsman's claim to it is upheld")
        hooks[y0 + 48] = lambda ww: ww.grant_plot(p, 15.0, _cause(ww, "regain_plot"), why="wins the plot back")
    w.run(hooks=hooks)
    by_year = defaultdict(Counter)
    for r in w.region.ledger:
        if r["kind"] == "decision" and r.get("actor") == p.id:
            by_year[r["unit"] // 12 - w.years[0] + 1][r["action"]] += 1
    alive = p.id in w.region.people
    return {"case": case, "seed": seed, "person": p.name, "id": p.id, "digest_before": digest0,
            "describe_end": w.rank(p) if alive else ("died" if p.died else "left"),
            "alive": alive, "died": bool(p.died), "hunger_months": w.hungry[p.id], "health": p.health,
            "standing": round(p.standing, 3),
            "options": dict(w.offered[p.id]), "n_options": len(w.offered[p.id]),
            "opportunities": dict(w.opportunities[p.id]), "n_opportunities": sum(w.opportunities[p.id].values()),
            "chosen": dict(w.chosen[p.id]), "decisions_by_year": {k: dict(v) for k, v in sorted(by_year.items())},
            "could_not": w.could_not[p.id].most_common(8),
            "orders_received": w.duties[p.id]["received"], "orders_issued": w.duties[p.id]["issued"],
            "contacts": len(w.contacts[p.id]),
            "memberships": [e.kind for e in w.entities.values() if w.is_member(p, e)] if alive else [],
            "chains": chains(w, p.id), "violations": len(w.run_.violations), "digest": w.region.digest()}


def ladder(seeds=range(1, 6), pack=None, weather=None) -> dict:
    pack = pack or load()
    runs = {c: [ladder_run(s, c, pack, weather) for s in seeds] for c in LADDER}
    summary = {}
    base = {o for r in runs["A"] for o in r["options"]}
    for c, rs in runs.items():
        opts = {o for r in rs for o in r["options"]}
        summary[c] = {"what": LADDER[c], "n_options": round(mean(r["n_options"] for r in rs), 1),
                      "opportunities": round(mean(r["n_opportunities"] for r in rs), 1),
                      "situations": dict(sum((Counter(r["opportunities"]) for r in rs), Counter())),
                      "orders_received": round(mean(r["orders_received"] for r in rs), 1),
                      "orders_issued": round(mean(r["orders_issued"] for r in rs), 1),
                      "contacts": round(mean(r["contacts"] for r in rs), 1),
                      "hunger_months": round(mean(r["hunger_months"] for r in rs), 1),
                      "alive": sum(r["alive"] for r in rs), "died": sum(r["died"] for r in rs),
                      "holding_based_decisions": sum(r["chains"]["holding_based"] for r in rs),
                      "with_later_consequence": sum(r["chains"]["with_later_consequence"] for r in rs),
                      "options_gained_vs_A": sorted(opts - base), "options_lost_vs_A": sorted(base - opts),
                      "same_start": len({r["digest_before"] for r in rs}) == len(rs) or None}
    starts = {s: {runs[c][i]["digest_before"] for c in LADDER} for i, s in enumerate(seeds)}
    return {"seeds": list(seeds), "paired_start_identical": all(len(v) == 1 for v in starts.values()),
            "summary": summary, "runs": runs}


# ---------------------------------------------------------------- acceptance 2: competing rights

def competing(seeds=range(1, 6), month: int = 10, pack=None) -> dict:
    """In October of the first year (after the harvest and the render), three bodies claim the same
    household's grain at once: the manor's render again (a second demand), the community's collection and
    the court's fine. Each claim is issued by whoever holds the office that exercises it and decided by the
    household. Checks: every claim is a ledger record; the household never pays more than it had; grain
    paid equals grain received by the claimants; outcomes differ between claims and households."""
    pack = pack or load()
    rows, outcomes, position = [], Counter(), defaultdict(list)
    for seed in seeds:
        w = Realm(pack, seed=seed, weather={})
        stop = w.years[0] * 12 + month

        def clash(ww, seed=seed):
            man = next(e for e in ww.entities.values() if e.kind == "manor")
            com = next(e for e in ww.entities.values() if e.kind == "community" and e.places == man.places)
            court = next(e for e in ww.entities.values() if e.kind == "court")
            rights = [next(r for r in man.rights if r.kind == "render"), next(r for r in com.rights if r.kind == "collect"),
                      next(r for r in court.rights if r.kind == "fine")]
            tenants = [ww.persons[pid] for hid, pid in sorted(ww.heads.items())
                       if pid in ww.region.people and ww.tenant_of(ww.persons[pid]) == man.id
                       and not ww.offices_of(pid)]
            for i, t in enumerate(tenants):
                h = ww.hh(t)
                order_now = rights[i % 3:] + rights[:i % 3]      # who asks first rotates between households
                before = ww.available(h.id)
                stores0 = {r.id: ww.available(ww.dest(r)) for r in rights}
                total0 = ww.total_grain()
                claim = round(0.4 * before, 1)
                cause = _cause(ww, f"clash:{t.id}")
                orders = []
                for r in order_now:
                    iss = ww.exerciser(r)
                    if iss is None or iss.id == t.id:
                        continue
                    orders.append(ww.issue(r, iss, t, "grain", claim, cause))
                paid = round(sum(o.paid for o in orders), 1)
                got = round(sum(ww.available(ww.dest(r)) - stores0[r.id] for r in rights), 1)
                after = ww.available(h.id)
                row = {"seed": seed, "household": h.id, "head": t.name, "had": before, "claimed_each": claim,
                       "claims": len(orders), "claims_recorded": all(any(x["id"] == o.record for x in ww.region.ledger) for o in orders),
                       "asked_in_order": [o.right.kind for o in orders],
                       "statuses": {o.right.kind: o.status for o in orders},
                       "paid_each": {o.right.kind: o.paid for o in orders}, "paid": paid, "received": got,
                       "after": after, "paid_at_most_once": paid <= before + 0.5,
                       "conserved": abs((ww.total_grain() - total0)) < 1.0,
                       "recognition": {o.right.kind: round(ww.recog(t, o.right), 2) for o in orders}}
                rows.append(row)
                for k, o in enumerate(orders):
                    outcomes[(o.right.kind, o.status)] += 1
                    position[k].append(o.paid / claim if claim else 0.0)

        w.run(hooks={stop: clash})
    return {"rows": rows, "outcomes": {f"{k[0]}:{k[1]}": v for k, v in sorted(outcomes.items())},
            "all_recorded": all(r["claims_recorded"] for r in rows), "never_paid_twice": all(r["paid_at_most_once"] for r in rows),
            "conserved": all(r["conserved"] for r in rows),
            "not_automatic": len({k[1] for k in outcomes}) > 1,
            "share_paid_by_position": {k + 1: round(mean(v), 3) for k, v in sorted(position.items())}}


# ---------------------------------------------------------------- identical holdings, different beliefs

def beliefs(seeds=range(1, 11), pack=None) -> dict:
    """For every tenant household head in the first January: the same render order is put to them twice,
    from the same state, once believing the lord's right to render strongly (0.85) and once doubting it
    (0.15). Holdings are identical by construction; only the belief differs. Counts how often the choice
    differs and in which direction."""
    pack = pack or load()
    pairs, differ, toward = 0, 0, Counter()
    examples = []
    for seed in seeds:
        res = {}
        for conf in (0.85, 0.15):
            w = Realm(pack, seed=seed, weather={})
            man = next(e for e in w.entities.values() if e.kind == "manor")
            render = next(r for r in man.rights if r.kind == "render")
            iss = w.exerciser(render)
            for hid, pid in sorted(w.heads.items()):
                t = w.persons[pid]
                if w.tenant_of(t) != man.id or iss is None or t.id == iss.id:
                    continue
                w.believe_right(t, render, conf, "experiment", _cause(w, "belief"))
                snap = w.snapshot(t)
                o = w.issue(render, iss, t, "grain", round(0.3 * w.available(hid), 1), _cause(w, "order"))
                res.setdefault(pid, {})[conf] = (o.status, snap)
        for pid, r in res.items():
            if len(r) < 2:
                continue
            pairs += 1
            assert r[0.85][1] == r[0.15][1], "holdings must be identical"
            if r[0.85][0] != r[0.15][0]:
                differ += 1
                toward[f"{r[0.85][0]} -> {r[0.15][0]}"] += 1
                if len(examples) < 5:
                    examples.append({"seed": seed, "person": pid, "believes": r[0.85][0], "doubts": r[0.15][0]})
    return {"pairs": pairs, "different_decision": differ, "share": round(differ / pairs, 3) if pairs else None,
            "changes": dict(toward), "examples": examples}


# ---------------------------------------------------------------- removing a holding removes the option

def forced(seed: int = 1, month: int = 20, pack=None) -> dict:
    """At a fixed month, for every adult, compute the options of each self-detected situation with all their
    holdings, then with one kind of holding taken away. Every option lost must name a missing requirement
    (`missing:...`) that refers to what was removed."""
    pack = pack or load()
    w = Realm(pack, seed=seed, weather=DEARTH)
    out: dict = {}
    w.run(hooks={w.years[0] * 12 + month: lambda ww: _forced(ww, pack, out)})
    return out


def _forced(w: Realm, pack: dict, out: dict):
    sits = [s for s in pack["situation"] if s["id"] in ("hunger", "surplus", "dearth_in_office", "vacant")]
    removals = {"grain": ("own:grain", "control:grain", "use:grain"), "goods": ("own:goods", "can_substitute"),
                "land": ("own:land", "member:manor", "member:community", "member:court", "recognise:manor"),
                "office": ("right:", "righttype:", "claimable:", "office", "delegated", "member:", "control:")}
    for kind, words in removals.items():
        lost, named, persons = Counter(), 0, 0
        for p in sorted(w.living(), key=lambda q: q.id):
            if p.age(w.u) < 16:
                continue
            others = {r: w.find(p, r) for s in sits for r in w.roles(s)}
            before = {s["id"]: {o["id"] for o in w.options(p, s, others=others)[0]} for s in sits}
            undo = _remove(w, p, kind)
            after, codes = {}, {}
            for s in sits:
                o, c = w.options(p, s, others=others)
                after[s["id"]] = {x["id"] for x in o}
                codes.update({x["action"]: x["code"] for x in c})
            undo()
            gone = [a for sid in before for a in before[sid] - after[sid]]
            if gone:
                persons += 1
            for a in gone:
                lost[a] += 1
                if any(wd in codes.get(a, "") for wd in words):
                    named += 1
        out[kind] = {"people_losing_options": persons, "options_lost": dict(lost), "lost_total": sum(lost.values()),
                     "lost_with_reason_named": named}


def _remove(w: Realm, p, kind: str):
    """Take one kind of holding away from p's household (or p's offices) and return a function that puts it
    back. Not a world event: options are recomputed and the holding restored before anything else happens."""
    h = w.hh(p)
    if kind == "grain":
        saved = {}
        for c in w.controls(p) + [h.id]:
            obj, f = w._inv(c)
            saved[c] = (obj, f, getattr(obj, f))
            setattr(obj, f, 0.0)

        def undo():
            for obj, f, v in saved.values():
                setattr(obj, f, v)
        return undo
    if kind == "goods":
        g = h.goods_kg
        h.goods_kg = 0.0

        def undo():
            h.goods_kg = g
        return undo
    if kind == "land":
        a = h.land_acres
        h.land_acres = 0.0

        def undo():
            h.land_acres = a
        return undo
    offs = w.offices_of(p.id)
    for o in offs:
        o.holder = None

    def undo():
        for o in offs:
            o.holder = p.id
    return undo


# ---------------------------------------------------------------- entities present / absent

def poor_hunger(w: Realm) -> int:
    """Months hungry among people of households generated as cottages or landless."""
    return sum(n for pid, n in w.hungry.items() if w.kinds.get(w.persons[pid].household) in ("cottage", "landless"))


def entity_trace(w: Realm) -> dict:
    out = Counter()
    for o in w.orders:
        if o.right.entity:
            out[f"orders:{w.entities[o.right.entity].kind}:{o.status}"] += 1
    for k, v in w.stats.items():
        if k.startswith(("cases:", "policy:")):
            out[k] += v
    for eid, kg in w.relief.items():
        out[f"relief_kg:{w.entities[eid].kind if eid in w.entities else 'private'}"] += round(kg, 1)
    return dict(out)


def counterfactual(seeds=range(1, 11), weather=None, pack=None) -> dict:
    pack = pack or load()
    weather = DEARTH if weather is None else weather
    rows = {v: [] for v in VARIANTS}
    for s in seeds:
        for name, var in VARIANTS.items():
            w = Realm(pack, seed=s, variant=var, weather=weather).run()
            sm = w.summary()
            sm["poor_hunger"] = poor_hunger(w)
            sm["trace"] = entity_trace(w)
            sm["seed"] = s
            rows[name].append(sm)
    table = {name: {k: round(mean(r[k] for r in rs), 2) for k in OUTCOMES + ["poor_hunger", "alive"]} for name, rs in rows.items()}
    paired = {}
    for name in VARIANTS:
        if name == "full":
            continue
        diffs = {}
        for k in OUTCOMES + ["poor_hunger"]:
            d = [b[k] - a[k] for a, b in zip(rows["full"], rows[name])]
            diffs[k] = {"mean": round(mean(d), 2), "seeds_up": sum(x > 0 for x in d), "seeds_down": sum(x < 0 for x in d)}
        paired[name] = diffs
    return {"seeds": list(seeds), "weather": weather, "means": table, "paired": paired, "rows": rows}


# ---------------------------------------------------------------- delegation failure

REEVES = {"loyal_able": {"loyalty": 0.9, "stewardship": 0.9, "trust": 0.8, "recog": 0.7},
          "disloyal": {"loyalty": 0.1, "stewardship": 0.6, "trust": 0.5, "recog": 0.5},
          "incompetent": {"loyalty": 0.7, "stewardship": 0.1, "trust": 0.6, "recog": 0.5},
          "distrusted": {"loyalty": 0.6, "stewardship": 0.6, "trust": 0.0, "recog": 0.5},
          "unrecognised": {"loyalty": 0.6, "stewardship": 0.6, "trust": 0.6, "recog": 0.1}}


def delegation(seeds=range(1, 9), weather=None, pack=None) -> dict:
    """The same reeve (the one the lord appointed) with one trait set at the start: their loyalty and
    stewardship, the lord's trust in them, and how far the tenants recognise the delegated render."""
    pack = pack or load()
    weather = DEARTH if weather is None else weather
    out = {}
    for name, v in REEVES.items():
        rs = []
        for s in seeds:
            w = Realm(pack, seed=s, weather=weather)
            man = next(e for e in w.entities.values() if e.kind == "manor")
            reeve, lord = w.holder(man.id, "reeve"), w.holder(man.id, "lord")
            reeve.persona["loyalty"], reeve.skills["stewardship"] = v["loyalty"], v["stewardship"]
            w.rels.setdefault((lord.id, reeve.id), {"trust": 0.5, "affection": 0.4, "kin": 0})["trust"] = v["trust"]
            render = next(r for r in man.rights if r.kind == "render")
            for p in w.living():
                if w.is_member(p, man):
                    w.believe_right(p, render, v["recog"], "experiment", _cause(w, "recognition"))
            w.run()
            sm = w.summary()
            ex = w.exercised()[render.id]
            rs.append({"skimmed_kg": sm["skimmed_kg"], "reeves_dismissed": sm["reeves_dismissed"],
                       "render_compliance": ex["compliance"], "render_refused": ex["refused"], "seized_kg": sm["seized_kg"],
                       "evictions": sm["evictions"], "died_hunger": sm["died_hunger"], "manor_store_end": w.available(man.store)})
        out[name] = {k: round(mean(r[k] or 0 for r in rs), 2) for k in rs[0]}
    return out


# ---------------------------------------------------------------- decision opportunities by position

def by_rank(seeds=range(1, 6), weather=None, pack=None) -> dict:
    """Decision opportunities per adult over the run, grouped by a description read off their holdings at
    the start (reports only), with the kinds of situation they faced and how many distinct options they had."""
    pack = pack or load()
    weather = DEARTH if weather is None else weather
    groups = defaultdict(list)
    for s in seeds:
        w = Realm(pack, seed=s, weather=weather)
        start = {p.id: w.rank(p) for p in w.living() if p.age(w.u) >= 16}
        w.run()
        for pid, rk in start.items():
            groups[rk].append((sum(w.opportunities[pid].values()), len(w.opportunities[pid]), len(w.offered[pid]),
                               w.duties[pid]["issued"], w.duties[pid]["received"], w.opportunities[pid]))
    out = {}
    for rk, xs in sorted(groups.items()):
        sit = sum((Counter(x[5]) for x in xs), Counter())
        out[rk] = {"people": len(xs), "opportunities": round(mean(x[0] for x in xs), 1),
                   "situation_kinds": round(mean(x[1] for x in xs), 1), "distinct_options": round(mean(x[2] for x in xs), 1),
                   "orders_issued": round(mean(x[3] for x in xs), 1), "orders_received": round(mean(x[4] for x in xs), 1),
                   "situations": {k: round(v / len(xs), 1) for k, v in sit.most_common()}}
    return out


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Run the realm prototype's experiments and write the results as JSON.")
    ap.add_argument("--out", default="build/realm")
    ap.add_argument("--quick", action="store_true", help="fewer seeds")
    a = ap.parse_args(argv)
    n = 3 if a.quick else 10
    res = {"ladder": ladder(seeds=range(1, min(n, 6) + 1)), "competing": competing(seeds=range(1, min(n, 6) + 1)),
           "beliefs": beliefs(seeds=range(1, n + 1)), "forced": forced(), "by_rank": by_rank(seeds=range(1, min(n, 6) + 1)),
           "counterfactual": counterfactual(seeds=range(1, n + 1)), "delegation": delegation(seeds=range(1, n + 1))}
    res["counterfactual"].pop("rows")
    res["protection"] = protection_experiments(seeds=range(1, n + 1))
    res["tyrant"] = tyrant_experiments(seeds=range(1, n + 1))
    res["collective_action"] = collective_action_experiments(seeds=range(1, n + 1))
    res["living"] = living_experiments(seeds=range(1, n + 1))
    res["aid"] = aid_experiments(seeds=range(1, n + 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out / 'results.json'}")


# ================================================================ Regional Protection and Authority Emergence

REGION_PACK = Path(__file__).parent / "data" / "region.toml"
RESIST_PACK = Path(__file__).parent / "data" / "region_resist.toml"
REGION_WEATHER = {1: "failure"}            # the second year's harvest fails; nothing else is scripted


def region_run(seed: int, variant=None, pack=None, hooks=None, persona=None, weather=None):
    """One regional run. `persona` = (person id, {dimension: value}) set before the run starts (the same
    person, a different nature: used for the exploitative-protector branch)."""
    pack = pack or load(REGION_PACK)
    w = Realm(pack, seed=seed, weather=REGION_WEATHER if weather is None else weather, variant=variant or {})
    if persona:
        pid, vals = persona
        for k, v in vals.items():
            w.persons[pid].persona[k] = v
    w.run(hooks=hooks)
    return w


def region_summary(w) -> dict:
    sm, r = w.summary(), w.security.report()
    st = r["stats"]
    seized = sum(o.paid for o in w.orders if o.right.entity and o.right.entity.startswith("fellowship:")
                 and o.status == "enforced")
    statuses = Counter(o.status for o in w.orders if o.right.entity and o.right.entity.startswith("fellowship:"))
    return {"seed": w.seed, "violations": sm["violations"], "alive": sm["alive"], "died_hunger": sm["died_hunger"],
            "left": sm["left"], "raids": st.get("raids", 0), "repelled": st.get("raids_repelled", 0),
            "oxen_stolen": st.get("oxen_stolen", 0), "grain_raided_kg": st.get("grain_raided_kg", 0),
            "robberies": st.get("robberies", 0), "market_avoided": st.get("market_avoided", 0),
            "waylay": st.get("waylay", 0), "protectors": len(r["protections"]), "claims": st.get("claims", 0),
            "squeezes": sum(x["squeezes"] for x in r["protections"]), "due_orders": dict(statuses),
            "seized_by_fellowship_kg": round(seized, 1), "given_freely_kg": r["given_freely_kg"],
            "paid_under_demand_kg": r["paid_under_demand_kg"], "dependency": r["dependency_single_protector"],
            "active_at_end": r["active_at_end"], "history": r["history"],
            "most_at_once_in_a_village": _overlap(r["protections"], w.years[1] * 12 + 12), "by_rank": r["by_rank"],
            "protections": r["protections"], "digest": sm["digest"]}


def _overlap(prots: list, end: int) -> int:
    best = 0
    for v in {x["village"] for x in prots}:
        xs = [x for x in prots if x["village"] == v]
        for t in {x["since"] for x in xs}:
            best = max(best, sum(x["since"] <= t < (x["ended"] if x["ended"] is not None else end) for x in xs))
    return best


def _mean_rows(rows, keys):
    return {k: round(mean(r[k] or 0 for r in rows), 2) for k in keys}


REGION_KEYS = ["alive", "died_hunger", "left", "raids", "repelled", "oxen_stolen", "robberies", "market_avoided",
               "protectors", "claims", "squeezes", "given_freely_kg", "paid_under_demand_kg", "seized_by_fellowship_kg",
               "active_at_end", "most_at_once_in_a_village"]


EXPLOIT = {"morality": 0.05, "ambition": 0.95, "temperament": 0.9, "pride": 0.9}


def key_protection(s: dict) -> dict | None:
    """The run's most consequential protection: most raids driven off."""
    return max(s["protections"], key=lambda x: (x["repelled"], -int(x["id"].split(":")[1])), default=None)


def protection_experiments(seeds=range(1, 11), pack=None) -> dict:
    """The nine experiments of the review, from the same worlds (paired by seed):
    no protector / natural (one or competing protectors) / one protector at most / voluntary only / demanded
    (the natural runs where a due was claimed) / the key protector dies a year after starting / the key
    protector removed from the start / no community / the key protector made exploitative."""
    pack = pack or load(REGION_PACK)
    out, rows = {}, defaultdict(list)
    for s in seeds:
        base = region_summary(region_run(s, pack=pack))
        rows["natural"].append(base)
        for name, var in (("no_protection", {"no_protection": True}), ("one_protector", {"one_protector": True}),
                          ("voluntary_only", {"voluntary_only": True}), ("no_community", {"no_community": True})):
            rows[name].append(region_summary(region_run(s, var, pack)))
        k = key_protection(base)
        if k is None:
            continue
        founder_id = k["founder_id"]
        die_at = k["since"] + 12

        def kill(ww, pid=founder_id):
            ww.persons[pid].health = 0.0
        d = region_summary(region_run(s, pack=pack, hooks={die_at: kill}))
        d["died_at"], d["key"] = die_at, k["id"]
        rows["founder_dies"].append(d)
        # an institution's test: the founder of a fellowship that claimed a due dies a year after the claim
        # (in the natural run if a due was claimed there, else in the exploitative branch, which always claims)
        claimed = [x for x in base["protections"] if x["claimed_at"] is not None]
        src, persona = (base, None) if claimed else (None, None)
        if not claimed:
            ex = region_run(s, pack=pack, persona=(founder_id, EXPLOIT))
            claimed = [x for x in ex.security.report()["protections"] if x["claimed_at"] is not None]
            persona = (founder_id, EXPLOIT)
        if claimed:
            c = claimed[0]

            def kill2(ww, pid=c["founder_id"]):
                ww.persons[pid].health = 0.0
            d2 = region_summary(region_run(s, pack=pack, persona=persona, hooks={c["claimed_at"] + 12: kill2}))
            d2["key"], d2["branch"] = c["id"], "natural" if persona is None else "exploitative"
            rows["fellowship_founder_dies"].append(d2)
        rows["founder_removed"].append(region_summary(region_run(s, {"barred": founder_id}, pack)))
        rows["exploitative"].append(region_summary(region_run(
            s, pack=pack, persona=(founder_id, EXPLOIT))))
    for name, rs in rows.items():
        out[name] = {"means": _mean_rows(rs, REGION_KEYS), "runs": rs}
    # paired against the natural runs
    nat = {r["seed"]: r for r in rows["natural"]}
    paired = {}
    for name, rs in rows.items():
        if name == "natural":
            continue
        diffs = {}
        for k in ("died_hunger", "oxen_stolen", "robberies", "repelled", "market_avoided", "left"):
            d = [r[k] - nat[r["seed"]][k] for r in rs]
            diffs[k] = {"mean": round(mean(d), 2), "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)} if d else None
        paired[name] = diffs
    out["paired_vs_natural"] = paired
    out["histories"] = {r["seed"]: r["history"] for r in rows["natural"]}
    sig = [(k["origin"], k["village"], k["kind"]) for k in (key_protection(r) for r in rows["natural"]) if k]
    out["distinct_key_protections"] = {"seeds": len(sig), "distinct": len(set(sig)),
                                       "kinds": dict(Counter(x[2] for x in sig)), "origins": dict(Counter(x[0] for x in sig)),
                                       "villages": dict(Counter(x[1] for x in sig))}
    def fate(r):
        x = next((x for x in r["protections"] if x["id"] == r["key"]), {})
        return {"seed": r["seed"], "key": r["key"], "branch": r.get("branch"), "leaders": x.get("leaders"),
                "ended": x.get("end_how") or None, "survived_founder": x.get("survived_founder")}
    out["fellowship_survival"] = [fate(r) for r in rows["fellowship_founder_dies"]]
    out["survival"] = [{"seed": r["seed"], "key": r["key"],
                        "outcome": next((x for x in r["protections"] if x["id"] == r["key"]), {}).get("end_how") or
                        ("passed on" if next((x for x in r["protections"] if x["id"] == r["key"]), {}).get("survived_founder")
                         else "still running")} for r in rows["founder_dies"]]
    return out


# ================================================================ Protector, tyrant and community

# (name, variant). Every condition uses region_resist.toml and the same seeds, so runs are paired. "on"/"off" =
# collective resistance enabled / households answer only one by one.
TYRANT_CONDITIONS = [
    ("natural", {}), ("natural_off", {"no_collective": True}),
    ("voluntary", {"style": "voluntary"}), ("voluntary_off", {"style": "voluntary", "no_collective": True}),
    ("reciprocal", {"style": "reciprocal"}), ("reciprocal_off", {"style": "reciprocal", "no_collective": True}),
    ("exploitative", {"style": "exploitative"}), ("exploitative_off", {"style": "exploitative", "no_collective": True}),
    # capacity vs competition: one protector in the whole region / one per village (the same capacity per
    # village as competing protectors would mostly give, but no rival in the village) / natural (rivals allowed)
    ("one_protector", {"one_protector": True}), ("one_per_village", {"one_per_village": True}),
    ("exploitative_one_per_village", {"style": "exploitative", "one_per_village": True}),
    # controlled variables, each changed alone
    ("ox_market", {"ox_market": True}), ("wealth_draws", {"wealth_draws": True}),
]

TYRANT_KEYS = ["died_hunger", "left", "robberies", "oxen_stolen", "repelled", "protected_households", "excluded",
               "transferred_kg", "given_freely_kg", "paid_under_demand_kg", "punished_kg", "demands", "demands_not_paid_willingly",
               "struck_by_court", "leagues", "league_members_peak", "wealth_ratio"]

_PAID = {"complied", "part", "substituted"}


def tyrant_summary(w) -> dict:
    s = region_summary(w)
    r = w.security.report()
    res = r.get("resistance") or {"leagues": [], "punished_kg": 0.0, "successions": [], "oxen_bought": 0}
    sec = w.security
    orders = sorted((o for o in w.orders if o.right.entity and o.right.entity.startswith("fellowship:")), key=lambda o: o.unit)
    half = len(orders) // 2

    def paid_share(os):
        return round(sum(o.status in _PAID for o in os) / len(os), 3) if os else None
    wealth0 = sum(sec.res.wealth0.values()) if sec.res else None
    wealth1 = sum(sec.res.wealth(v) for v in w.eco.settlements) if sec.res else None
    s.update({
        "protected_households": sum(1 for v in sec.cover_months.values() if v > 0),
        "excluded": sum(g.get("excluded", 0) for g in s["by_rank"].values()),
        "punished_kg": res["punished_kg"],
        "transferred_kg": round(s["given_freely_kg"] + s["paid_under_demand_kg"] + res["punished_kg"], 1),
        "demands": len(orders),
        "demands_not_paid_willingly": sum(o.status not in _PAID for o in orders),
        "struck_by_court": sum(o.status == "struck" for o in orders),
        "paid_share_early": paid_share(orders[:half]), "paid_share_late": paid_share(orders[half:]),
        "leagues": len(res["leagues"]), "league_members_peak": max((l["members_peak"] for l in res["leagues"]), default=0),
        "league_outcomes": dict(Counter(l["outcome"] for l in res["leagues"])),
        "league_acts": dict(Counter(a for l in res["leagues"] for a in l["acts"])),
        "lord_forbade": len(res.get("banned", [])), "captain_conceded": len(res.get("conceded", [])),
        "oxen_bought": res["oxen_bought"], "successions": res["successions"],
        "wealth_ratio": round(wealth1 / wealth0, 3) if wealth0 else None,
    })
    return s


def _paired(rows: dict, a: str, b: str, keys) -> dict:
    """Per-seed differences a - b: mean, and how many seeds went up / down."""
    A, B = {r["seed"]: r for r in rows[a]}, {r["seed"]: r for r in rows[b]}
    out = {}
    for k in keys:
        d = [(A[s][k] or 0) - (B[s][k] or 0) for s in A if s in B]
        out[k] = {"mean": round(mean(d), 2), "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)} if d else None
    return out


def tyrant_experiments(seeds=range(1, 11), pack=None) -> dict:
    """"Protector, tyrant and community": protector styles with collective resistance on and off, capacity vs
    competition, ox replacement and wealth drawing raiders as separate switches, and succession (the founder of
    the first fellowship to claim a due dies a year after the claim) for the reciprocal and exploitative styles."""
    pack = pack or load(RESIST_PACK)
    rows = defaultdict(list)
    for s in seeds:
        for name, var in TYRANT_CONDITIONS:
            rows[name].append(tyrant_summary(region_run(s, var, pack)))
        for style in ("reciprocal", "exploitative"):
            base = next(r for r in rows[style] if r["seed"] == s)
            c = next((x for x in base["protections"] if x["claimed_at"] is not None), None)
            if c is None:
                continue

            def kill(ww, pid=c["founder_id"]):
                ww.persons[pid].health = 0.0
            d = tyrant_summary(region_run(s, {"style": style}, pack, hooks={c["claimed_at"] + 12: kill}))
            x = next(x for x in d["protections"] if x["id"] == c["id"])
            d["succession"] = {"key": c["id"], "founder": c["founder"], "leaders": x["leaders"], "ended": x["end_how"],
                               "survived_founder": x["survived_founder"], "inherited": [y for y in d["successions"] if y["protection"] == c["id"]]}
            rows[f"{style}_founder_dies"].append(d)
    out = {name: {"means": _mean_rows(rs, TYRANT_KEYS), "runs": rs} for name, rs in rows.items()}
    cmp_keys = ["died_hunger", "left", "transferred_kg", "paid_under_demand_kg", "punished_kg", "demands_not_paid_willingly",
                "repelled", "protected_households", "excluded"]
    out["paired"] = {
        "resistance_effect": {st: _paired(rows, st, f"{st}_off", cmp_keys) for st in ("natural", "voluntary", "reciprocal", "exploitative")},
        "exploitative_vs_natural": _paired(rows, "exploitative", "natural", cmp_keys),
        "reciprocal_vs_voluntary": _paired(rows, "reciprocal", "voluntary", cmp_keys),
        "one_protector_vs_natural": _paired(rows, "one_protector", "natural", cmp_keys),
        "one_per_village_vs_natural": _paired(rows, "one_per_village", "natural", cmp_keys),
        "one_protector_vs_one_per_village": _paired(rows, "one_protector", "one_per_village", cmp_keys),
        "exploitative_one_per_village_vs_exploitative": _paired(rows, "exploitative_one_per_village", "exploitative", cmp_keys),
        "ox_market_vs_natural": _paired(rows, "ox_market", "natural", ["died_hunger", "left", "oxen_stolen", "wealth_ratio"]),
        "wealth_draws_vs_natural": _paired(rows, "wealth_draws", "natural", ["died_hunger", "robberies", "oxen_stolen", "repelled",
                                                                             "wealth_ratio", "transferred_kg"]),
    }
    out["league_outcomes"] = {name: dict(sum((Counter(r["league_outcomes"]) for r in rs), Counter())) for name, rs in rows.items()}
    out["league_acts"] = {name: dict(sum((Counter(r["league_acts"]) for r in rs), Counter())) for name, rs in rows.items()}
    out["paid_share_early_late"] = {name: [(r["seed"], r["paid_share_early"], r["paid_share_late"]) for r in rs if r["demands"] >= 6]
                                    for name, rs in rows.items()}
    return out


# ================================================================ Collective action: information, coordination and retaliation

# Every arm is the exploitative-protector world with collective action on; each changes one identifiable
# circumstance (see realm/resistance.py). "off" is the counterfactual: the same world, households answer one by one.
# A_frozen is the resistance of commit 0a08e38 unchanged. A and B-F use the corrected information model
# (`honest_leaks`): the organiser never betrays their own league.
_H = {"honest_leaks": True}
COLLECTIVE_ARMS = [
    ("A_frozen", {}), ("A_baseline", _H), ("B_private", {**_H, "private": True}), ("C_delayed", {**_H, "delayed": True}),
    ("D_weak_enforcement", {**_H, "weak_enforcement": True}), ("E_outside_support", {**_H, "outside_support": True}),
    ("F_vetting", {**_H, "vetting": True}),
]


def _wealth_tracker(w_months: int):
    """Hooks that note every household's wealth (grain + goods + 250 per ox) before each month."""
    snaps = {}

    def snap(w):
        snaps[w.u] = {h.id: h.store_kg + h.goods_kg + 250 * h.livestock
                      for st in w.eco.settlements.values() for h in st.households}
    return {u: snap for u in range(w_months + 1)}, snaps


def _household_of(w, pid):
    return w.persons[pid].household


def league_dossiers(w, snaps, off_snaps, off_w) -> list:
    """One record per league: who proposed it, who joined and when, who was offered and declined (with the reason
    the ledger gives), who told the captain and how much they trusted him, what the captain did, what members did
    with demands while they were members, whether it survived, and whether members' households were better off
    than the same households in the paired run with no collective action (12 months after it ended, or at the end)."""
    res = w.security.res
    end_u = max(snaps)
    by_id = {r["id"]: r for r in w.region.ledger}
    declined = defaultdict(list)
    for r in w.region.ledger:
        if r["kind"] == "decision" and r.get("situation") == "oppressed" and "join_league" in r.get("offered", []) \
                and r["action"] != "join_league":
            declined[(w.persons[r["actor"]].household.split(":")[0], r["unit"])].append(
                {"who": r["actor"], "chose": r["action"], "why": r.get("why"), "unit": r["unit"]})
    out = []
    for l in sorted(res.leagues.values(), key=lambda l: l.id):
        stop = l.ended if l.ended is not None else end_u
        members = sorted(l.joined)
        hhs = sorted({_household_of(w, m) for m in members})
        orders = [o for o in w.orders if (o.right.entity or "").startswith("fellowship:") and o.receiver in l.joined
                  and l.joined[o.receiver][0] <= o.unit <= stop]
        t = min(end_u, stop + 12)
        diff = [snaps[t].get(h, 0.0) - off_snaps[t].get(h, 0.0) for h in hhs if h in snaps[t] or h in off_snaps[t]]
        mem = set(members)

        def hunger_deaths(ledger):
            return sum(1 for r in ledger if r["kind"] == "death" and "(hunger)" in r["text"] and r.get("actor") in mem
                       and l.since <= (r.get("unit") or 0) <= t)
        dead, dead_off = hunger_deaths(w.region.ledger), hunger_deaths(off_w.region.ledger)
        decl = [d for (v, u), ds in declined.items() if v == l.village and l.since <= u <= stop for d in ds
                if d["who"] not in l.joined or d["unit"] < l.joined[d["who"]][0]]
        out.append({
            "id": l.id, "village": l.village, "since": l.since, "ended": l.ended, "outcome": l.outcome or "still standing",
            "months": stop - l.since, "proposed_by": members[0] if members else None,
            "proposed_by_name": w.persons[min(l.joined, key=lambda m: l.joined[m][0])].name,
            "joined": len(members), "peak": l.peak,
            "joined_why": [by_id[by_id[rec]["causes"][0]].get("why") for m, (u, rec) in sorted(l.joined.items())
                           if by_id[rec]["causes"] and by_id[rec]["causes"][0] in by_id],
            "declined": len({d["who"] for d in decl}), "declined_why": dict(Counter(d["chose"] for d in {d["who"]: d for d in decl}.values())),
            "approached": len(l.approached), "informer_was": l.informer_was,
            "quit": dict(Counter(why for _, why in l.quit.values())),
            "informer": l.informer, "informer_trust": l.informer_trust, "heard_after": l.heard_after,
            "captain": [a for a, _ in l.acts if a in ("break_league", "concede", "ignore_league")],
            "league_acts": [a for a, _ in l.acts if a not in ("heard", "break_league", "concede", "ignore_league")],
            "member_responses": dict(Counter(o.status for o in orders)),
            "court": [a for a, _ in l.acts if a in ("upheld", "struck")],
            "wealth_vs_no_league_kg": round(sum(diff), 1), "wealth_vs_no_league_per_household": round(mean(diff), 1) if diff else 0.0,
            "better_off": sum(diff) > 0, "hunger_deaths": dead, "hunger_deaths_no_league": dead_off,
        })
    return out


def collective_action_experiments(seeds=range(1, 11), pack=None) -> dict:
    """Arms A-F against the paired no-collective-action run, all with an exploitative protector."""
    pack = pack or load(RESIST_PACK)
    rows, dossiers = defaultdict(list), defaultdict(list)
    months = None
    for s in seeds:
        months = months or (Realm(pack, seed=s).years[1] - Realm(pack, seed=s).years[0] + 1) * 12
        hooks, off_snaps = _wealth_tracker(months)
        off = region_run(s, {"style": "exploitative", "no_collective": True}, pack, hooks=hooks)
        rows["off"].append(tyrant_summary(off))
        for name, var in COLLECTIVE_ARMS:
            hooks, snaps = _wealth_tracker(months)
            w = region_run(s, {"style": "exploitative", **var}, pack, hooks=hooks)
            rows[name].append(tyrant_summary(w))
            for d in league_dossiers(w, snaps, off_snaps, off):
                dossiers[name].append({"seed": s, **d})
    keys = ["died_hunger", "left", "transferred_kg", "paid_under_demand_kg", "punished_kg", "demands_not_paid_willingly",
            "struck_by_court"]
    out = {"arms": {}, "paired_vs_off": {}, "paired_vs_A": {}}
    for name, _ in [("off", None)] + COLLECTIVE_ARMS:
        out["arms"][name] = {"means": _mean_rows(rows[name], TYRANT_KEYS)}
        if name == "off":
            continue
        ds = dossiers[name]
        heard = [d for d in ds if d["informer"]]
        out["arms"][name]["leagues"] = {
            "n": len(ds), "per_run": round(len(ds) / len(rows[name]), 2),
            "captain_heard": len(heard), "heard_after_months": round(mean(d["heard_after"] for d in heard), 1) if heard else None,
            "informer_trust": round(mean(d["informer_trust"] for d in heard), 3) if heard else None,
            "informer_was": dict(Counter(d["informer_was"] for d in heard)),
            "nobody_joined": sum(d["joined"] == 1 for d in ds), "heard_nobody_joined": sum(d["joined"] == 1 for d in heard),
            "joined_mean": round(mean(d["joined"] for d in ds), 2) if ds else 0, "declined": sum(d["declined"] for d in ds),
            "declined_as": dict(sum((Counter(d["declined_why"]) for d in ds), Counter())),
            "outcomes": dict(Counter(d["outcome"] for d in ds)),
            "captain": dict(Counter(a for d in ds for a in d["captain"])),
            "league_acts": dict(Counter(a for d in ds for a in d["league_acts"])),
            "court": dict(Counter(a for d in ds for a in d["court"])),
            "member_responses": dict(sum((Counter(d["member_responses"]) for d in ds), Counter())),
            "quit": dict(sum((Counter(d["quit"]) for d in ds), Counter())),
            "better_off": sum(d["better_off"] for d in ds),
            "better_off_without_concession": sum(d["better_off"] for d in ds if d["outcome"] != "the captain conceded" and not
                                                 (d["court"] and "struck" in d["court"])),
            "wealth_vs_no_league_per_household": round(mean(d["wealth_vs_no_league_per_household"] for d in ds), 1) if ds else 0,
            "member_hunger_deaths": sum(d["hunger_deaths"] for d in ds), "member_hunger_deaths_no_league": sum(d["hunger_deaths_no_league"] for d in ds),
        }
        out["paired_vs_off"][name] = _paired(rows, name, "off", keys)
        if name not in ("A_baseline", "A_frozen"):
            out["paired_vs_A"][name] = _paired(rows, name, "A_baseline", keys)
    out["paired_vs_A"]["A_frozen"] = _paired(rows, "A_frozen", "A_baseline", keys)
    out["dossiers"] = dossiers
    return out


# ================================================================ The living region (step 4 of the visual prototype)

LIVING_PACK = Path(__file__).parent / "data" / "region_living.toml"


def living_experiments(seeds=range(1, 11), pack=None) -> dict:
    """The living region against two counterfactuals from the same worlds: heads only (dependants do not decide)
    and no fortification (the lord never fortifies)."""
    pack = pack or load(LIVING_PACK)
    rows = defaultdict(list)
    for s in seeds:
        for name, var in (("living", {}), ("heads_only", {"heads_only": True}), ("no_fortify", {"no_fortify": True})):
            w = region_run(s, var, pack)
            sm = w.summary()
            L = w.region.ledger
            man_hh = {h.id for h in w.eco.settlements["ashby"].households}
            lost = sum(1 for r in L if r["kind"] in ("livestock_stolen", "grain_raided") and r.get("household") in man_hh)
            dep = Counter(r["action"] for r in L if r["kind"] == "decision" and r.get("situation") == "hunger"
                          and r.get("holdings", {}).get("land", 0) == 0 and r.get("holdings", {}).get("grain", 0) == 0
                          and r.get("holdings", {}).get("goods", 0) == 0)
            rep = w.liv.report()
            rows[name].append({"seed": s, "violations": sm["violations"], "died_hunger": sm["died_hunger"], "alive": sm["alive"],
                               "left": sm["left"], "left_alone": w.stats.get("left_alone", 0),
                               "coverage": w.liv.decision_coverage(), "manor_village_losses": lost,
                               "fortified_at": [b["at"] for b in rep["fortified"]],
                               "shelters": [b.get("shelters") for b in w.liv.buildings.values() if b["fortified"]],
                               "seat_held": rep["stats"].get("seat_held", 0), "empty_houses": rep["empty"],
                               "hunger_choices_without_holdings": dict(dep)})
    out = {k: rows[k] for k in rows}
    out["paired"] = {
        "living_vs_heads_only": _paired(rows, "living", "heads_only", ["died_hunger", "alive", "left", "left_alone"]),
        "living_vs_no_fortify": _paired(rows, "living", "no_fortify", ["manor_village_losses", "died_hunger", "alive"]),
    }
    return out


# ================================================================ Mutual aid: a temporary grain agreement

AID_PACK = Path(__file__).parent / "data" / "region_aid.toml"


AID_ARMS = {
    "A": {},                              # the agreement as built (control)
    "B": {"member_priority": True},       # members' needs held back before outsiders are served
    "C": {"nonmember_budget": True},      # outsiders limited to a share of the last autumn's put-in
    "D": {"keeper_challenge": True},      # an accused keeper can be voted out by the members
    "E": {"accurate_info": True},         # every member sees every contribution and withdrawal
    "F": {"shareout_net": True},          # sensitivity: share-out net of withdrawals
}


def _gini(xs) -> float:
    xs = sorted(max(0.0, v) for v in xs)
    n, t = len(xs), sum(xs)
    if n == 0 or t <= 0:
        return 0.0
    return round(sum((2 * i - n + 1) * v for i, v in enumerate(xs)) / (n * t), 3)


def _aid_follow(w, ever: set) -> dict:
    """Whole village and the two groups (households ever in a pool / all others), measured the same way in any run."""
    hunger = [r for r in w.region.ledger if r["kind"] == "death" and "(hunger)" in r["text"]]
    left = [r for r in w.region.ledger if r["kind"] in ("left", "left_alone")]
    stores = [x.store for x in w.liv.aid.pools.values() if x.ended is None] if w.liv and w.liv.aid else []
    hh = sorted(w.heads)
    grain = {h: w.available(h) for h in hh}
    sm = w.summary()
    def grp(inside):
        return {"hunger_deaths": sum(1 for r in hunger if (w.persons[r["actor"]].household in ever) == inside),
                "left": sum(1 for r in left if (r.get("household") in ever) == inside),
                "grain_end_kg": round(sum(v for h, v in grain.items() if (h in ever) == inside), 1),
                "households_end": sum(1 for h in hh if (h in ever) == inside)}
    return {"violations": sm["violations"], "died_hunger": sm["died_hunger"], "alive": sm["alive"], "left": sm["left"],
            "grain_end_kg": round(sum(grain.values()) + sum(w.available(s) for s in stores), 1),
            "grain_gini": _gini(grain.values()), "members": grp(True), "others": grp(False)}


def aid_experiments(seeds=range(1, 11), pack=None, arms=None) -> dict:
    """Grain agreements against the same worlds without them (`no_aid`), as a control arm A and single-change arms
    B-E (+ F, a share-out sensitivity). Every arm is paired with `no_aid` on the same seed; member households are those
    ever in a pool in that arm's run, followed the same way in the no-aid run."""
    pack = pack or load(AID_PACK)
    arms = arms or AID_ARMS
    out = {"arms": {}, "pools": {}}
    base = {s: region_run(s, {"no_aid": True}, pack) for s in seeds}
    for arm, var in arms.items():
        rows, pools = [], []
        for s in seeds:
            a = region_run(s, dict(var), pack)
            aid = a.liv.aid
            rep = aid.report()
            ever = set().union(*[x.ever for x in aid.pools.values()]) if aid.pools else set()
            fa, fb = _aid_follow(a, ever), _aid_follow(base[s], ever)
            nets, keeper_nets = [], []
            for x in aid.pools.values():
                f = aid.flows(x)
                for h, v in f["net"].items():
                    if h in x.ever:
                        (keeper_nets if h in f["keeper_households"] else nets).append(v)
            st = rep["stats"]
            rows.append({"seed": s, "aid": fa, "no_aid": fb, "stats": st, "information": rep["information"],
                         "net_member_mean_kg": round(sum(nets) / len(nets), 1) if nets else 0.0,
                         "net_keeper_mean_kg": round(sum(keeper_nets) / len(keeper_nets), 1) if keeper_nets else 0.0,
                         "net_gini": _gini([v - min(nets + keeper_nets + [0]) for v in nets + keeper_nets])})
            pools += [{"seed": s, **{k: v for k, v in p.items() if k != "net"}} for p in rep["pools"]]
        out["arms"][arm] = _aid_arm_summary(arm, var, rows, pools)
        out["pools"][arm] = pools
    return out


def _aid_arm_summary(arm, var, rows, pools) -> dict:
    n = len(rows)
    def mean(f):
        return round(sum(f(r) for r in rows) / n, 2)
    def diff(f):
        d = [f(r["aid"]) - f(r["no_aid"]) for r in rows]
        return {"mean": round(sum(d) / n, 2), "up": sum(1 for v in d if v > 0), "down": sum(1 for v in d if v < 0)}
    tot = lambda k: round(sum(r["stats"].get(k, 0) for r in rows), 1)
    inf = Counter()
    for r in rows:
        inf.update(r["information"])
    known = inf["beliefs_right"] + inf["beliefs_wrong"]
    seen = inf["put_in_known"] + inf["put_in_not_known"]
    return {
        "variant": var, "seeds": n, "violations": sum(r["aid"]["violations"] for r in rows),
        "village": {k: diff(lambda g, k=k: g[k]) for k in ("died_hunger", "alive", "left", "grain_end_kg", "grain_gini")},
        "members": {k: diff(lambda g, k=k: g["members"][k]) for k in ("hunger_deaths", "left", "grain_end_kg")},
        "others": {k: diff(lambda g, k=k: g["others"][k]) for k in ("hunger_deaths", "left", "grain_end_kg")},
        "net_benefit": {"member_mean_kg": mean(lambda r: r["net_member_mean_kg"]), "keeper_mean_kg": mean(lambda r: r["net_keeper_mean_kg"]),
                        "gini": mean(lambda r: r["net_gini"])},
        "flows": {"put_in_kg": tot("contributed_kg"), "given_to_members_kg": tot("given_to_members_kg"),
                  "outsider_relief_kg": round(sum(p["outsider_relief_kg"] for p in pools), 1),
                  "keeper_took_kg": round(sum(p["keeper_took_kg"] for p in pools), 1),
                  "members_took_without_putting_in_kg": round(sum(p["members_took_without_putting_in_kg"] for p in pools), 1),
                  "returned_kg": round(sum(p["returned_kg"] for p in pools), 1),
                  "members_took_without_putting_in": sum(p["members_took_without_putting_in"] for p in pools),
                  "of_which_could_have_put_in": sum(p["of_which_could_have_put_in"] for p in pools),
                  "of_which_could_have_put_in_kg": round(sum(p["of_which_could_have_put_in_kg"] for p in pools), 1),
                  "of_which_never_had_spare": sum(p["of_which_never_had_spare"] for p in pools),
                  "of_which_never_had_spare_kg": round(sum(p["of_which_never_had_spare_kg"] for p in pools), 1),
                  "outsider_households_helped": sum(p["outsider_households_helped"] for p in pools),
                  "contributors_received_nothing": sum(p["contributors_received_nothing"] for p in pools)},
        "pools": {"count": len(pools), "lasted_3_years": sum(1 for p in pools if p["months"] >= 36),
                  "outcomes": dict(Counter("shared out at a member's call" if p["outcome"].startswith("shared out") else p["outcome"] for p in pools)),
                  "keeper_took_in": sum(1 for p in pools if p["keeper_took_kg"] > 0), "new_keeper": sum(1 for p in pools if p["keepers"] > 1)},
        "conduct": {"asked": tot("asked"), "asked_outsiders": tot("asked_outsiders"), "refused": tot("refused"),
                    "refused_by_terms": tot("refused_by_terms"), "disputes": tot("disputes"), "disputes_true": tot("disputes_true"),
                    "disputes_false": tot("disputes_false"), "left_pool": tot("left_pool"), "held_back": tot("held_back"),
                    "declined": tot("declined"), "challenges": tot("challenges"), "keepers_replaced": tot("keepers_replaced")},
        "information": {**dict(inf), "held_beliefs_right_share": round(inf["beliefs_right"] / known, 3) if known else None,
                        "contributions_known_share": round(inf["put_in_known"] / seen, 3) if seen else None},
    }


if __name__ == "__main__":
    main()
