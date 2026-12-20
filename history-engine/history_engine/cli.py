"""Command line: fetch the sources, build a world, replay it, branch it."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import fetch
from .anchors import build_anchors
from .build import Window, build_world
from .engine import Intervention, compare, run


def _load(path):
    with open(path) as f:
        return json.load(f)


def cmd_build(a):
    w = Window(a.start, a.end)
    clio = fetch.fetch_cliopatria(a.cache)
    world = build_world(clio, None, None, w)
    qids = sorted({p["qid"] for p in world["polities"].values() if p["qid"]})
    rulers = fetch.fetch_rulers(qids, a.cache)
    inv = fetch.fetch_invadergis(a.cache)
    world = build_world(clio, rulers, inv, w)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(world, f)
    print(json.dumps(world["stats"], indent=1))


def cmd_replay(a):
    world = _load(a.world)
    anchors, stats = build_anchors(world)
    res = run(anchors, world)
    print(json.dumps({**stats, "fired": len(res.fired), "released": len(res.released),
                      "events": len(res.chronicle), "alive_at_end": len(res.alive)}, indent=1))
    if a.chronicle:
        with open(a.chronicle, "w") as f:
            for e in res.chronicle:
                f.write(json.dumps(e) + "\n")
    for e in res.chronicle:
        if a.polity and a.polity in e["entities"]:
            print(e["year"], e["text"])
    return 0 if not res.released else 1


def cmd_branch(a):
    world = _load(a.world)
    anchors, _ = build_anchors(world)
    base = run(anchors, world)
    iv = Intervention("1", a.year, a.kind, a.target)
    alt = run(anchors, world, [iv])
    out = compare(base, alt)
    out["intervention_applied"] = not alt.never_applied
    print(json.dumps(out, indent=1))
    if a.show:
        for e in alt.chronicle:
            if e["status"] == "alternative":
                print(e["year"], "ALT", e["text"])
        for aid, (why, ref) in sorted(alt.released.items(), key=lambda kv: kv[0])[:a.show]:
            print("released", aid, why, ref)


def _people(cache):
    people = json.load(open(fetch.fetch_people(cache)))
    return people


def cmd_enrich(a):
    from . import enrich
    world = _load(a.world)
    people = _people(a.cache)
    missing = sorted({r["person"] for p in world["polities"].values() for r in p.get("reigns", [])} - set(people))
    extra = json.load(open(fetch.fetch_people_by_id(missing, a.cache)))
    people.update({k: v for k, v in extra.items() if k not in people})
    kb, rep = enrich.run(world, people, a.ck3)
    os.makedirs("build", exist_ok=True)
    kb.save("build/kb_ew.jsonl")                              # includes private comparison records
    kb.save("build/kb_ew_public.jsonl", public_only=True)
    with open("build/enrich_ew.json", "w") as f:
        json.dump(rep, f, indent=1)
    cmd_coverage(a)


def cmd_coverage(a):
    rep = json.load(open("build/enrich_ew.json"))
    r = rep["ruler_coverage_region"]
    n = r["polity_years"]
    print(f"England and Wales, {rep['window'][0]}-{rep['window'][1]}: who ruled, by polity-year")
    print(f"  independent record          {r['independent']:5d}  {r['independent'] / n:5.0%}")
    print(f"  game proposal, person known {r['plus_game_proposals_person_matched']:5d}  {r['plus_game_proposals_person_matched'] / n:5.0%}")
    print(f"  game proposal only          {r['plus_game_only']:5d}  {r['plus_game_only'] / n:5.0%}")
    missing = n - r['independent'] - r['plus_game_proposals_person_matched'] - r['plus_game_only']
    print(f"  nothing                     {missing:5d}  {missing / n:5.0%}")
    for pid, c in rep["ruler_coverage_by_polity"].items():
        print(f"    {pid:28s} years {c['years']:3d}  independent {c['independent_ruler']:3d}  "
              f"matched proposal {c['game_proposal_person_matched']:3d}  game only {c['game_proposal_only']:3d}")
    for k in ("holder_records_by_support", "k_england_vs_independent_rulers_by_year",
              "parent_links_for_matched_people", "title_years_placed_in_a_polity", "dependencies_available"):
        print(k.replace("_", " ") + ":", json.dumps(rep[k]))


def cmd_baseline(a):
    import hashlib
    from .anchors import canonical
    world = _load(a.world)
    anchors, stats = build_anchors(world)
    res = run(anchors, world)
    now = {"anchors": len(anchors), "sha256": hashlib.sha256(canonical(anchors).encode()).hexdigest(),
           "polities": len(world["polities"]), "cause_links": stats["cause_links"],
           "released_untouched": len(res.released),
           "polity_years_with_ruler": world["stats"].get("polity_years_with_ruler")}
    if a.write:
        with open(a.file, "w") as f:
            json.dump({"name": "europe-1000-1499", **now}, f, indent=1)
        return 0
    ref = json.load(open(a.file))
    same = all(ref.get(k) == v for k, v in now.items())
    print(json.dumps({"baseline": {k: ref.get(k) for k in now}, "current": now, "identical": same}, indent=1))
    return 0 if same else 1


def cmd_chain(a):
    from .anchors import apply_overlay
    world = _load(a.world)
    path = a.overlay if os.path.exists(a.overlay) else os.path.join(os.path.dirname(__file__), "chains", a.overlay + ".json")
    ov = json.load(open(path))
    world["people"] = ov.get("people", {})
    anchors = apply_overlay(build_anchors(world)[0], ov)
    base = run(anchors, world)
    print(f"untouched: {len(anchors)} anchors, {len(base.released)} released")
    if not a.kill:
        return 0 if not base.released else 1
    alt = run(anchors, world, [Intervention("1", a.year, "kill_person", a.kill)])
    out = compare(base, alt)
    by_id = {x.id: x for x in anchors}
    print(json.dumps({k: out[k] for k in ("recorded_events_that_did_not_happen", "lost_by_kind",
                                          "polities_touched", "weakened_events")}, indent=1))
    print("untraced releases:", len(out["untraced_releases"]))
    for aid in a.why or []:
        if aid not in alt.released:
            print(f"\n{aid}: still happens")
            continue
        print(f"\n{aid}: does not happen, because")
        chain = alt.trace(aid)
        for cur, nxt in zip(chain, chain[1:]):
            link = next((x for x in by_id[cur].data.get("links", []) if x["anchor"] == nxt), None)
            how = f"{link['type']}, {link['basis']}" if link else alt.released[cur][0].replace("_", " ")
            print(f"  <- {nxt}   [{how}]")


def med2(v):
    import statistics
    return statistics.median(v) if v else 0


_HEAVY = {"contingents", "cohorts", "losses_by_settlement", "written_back", "outcomes"}


def _slim(x):
    """A copy without per-settlement lists (12,000 Domesday rows make them large)."""
    if isinstance(x, dict):
        return {k: _slim(v) for k, v in x.items() if k not in _HEAVY}
    if isinstance(x, list):
        return [_slim(v) for v in x]
    return x


def cmd_selfrun(a):
    """Let the simulation take over after one change, over many seeds."""
    from collections import Counter
    from .anchors import apply_overlay
    from .sim import Succession
    here = os.path.join(os.path.dirname(__file__), "chains")
    ov = json.load(open(os.path.join(here, a.overlay + ".json")))
    people = json.load(open(os.path.join(here, a.overlay + "_people.json")))
    cpath = os.path.join(here, a.overlay + "_commanders.json")
    commanders = json.load(open(cpath))["commanders"] if os.path.exists(cpath) else {}
    world = _load(a.world)
    world["people"] = {k: v["name"] for k, v in people.items()}
    anchors = apply_overlay(build_anchors(world)[0], ov)
    iv = Intervention("1", a.year, "block" if a.block else "kill_person", a.block or a.kill)
    base = run(anchors, world, until=a.until)
    geo = travel = graph = None
    if a.ground == "geography":
        from .geography import Geography
        from .travel import Travel
        geo = Geography.load()
        try:                                    # the transport graph, when this checkout has it
            from .routes import Graph
            graph = Graph.shared(a.evidence)       # seed + Gough roads + rivers, whatever is built
            print(f"route map: {'+'.join(graph.loaded)} ({len(graph.nodes)} places, {len(graph.edges)} links)")
            travel = Travel(graph, world)
        except ImportError:
            graph = None
    economy = None
    if getattr(a, "domesday", None) and graph is not None:
        from .settlements import Economy, from_domesday
        economy = Economy(0, graph=graph, keep_signals=False)
        for s in from_domesday(os.path.join(a.domesday, "records.jsonl"), graph=graph,
                               entities_path=os.path.join(a.domesday, "entities.jsonl"), year=a.year):
            economy.add(s)
        for y in range(a.year - a.warmup, a.year):     # harvests before the start, same world seed
            economy.step_harvest(y)
        print(f"settlements loaded from {a.domesday}: {len(economy.settlements)}")
    who = lambda e: e["text"].split(" is ")[0].split(" takes ")[0]
    first, final, conq, problems, untraced, events = Counter(), Counter(), Counter(), 0, 0, 0
    armies: list = []
    musters: list = []
    battles: list = []
    for seed in range(a.seeds):
        if economy is not None:
            economy.restore()                  # each seed starts from the same 1066 villages
            economy.mark()
        sim = Succession(dict(people), ov.get("pressures", []), a.scope, seed, {"strength": a.strength, "pack": a.pack, "recruit": a.recruit, "calendar": a.calendar == "on", "levy_gathers": a.levy}, commanders,
                         travel=travel, geography=geo, **({"settlements": economy} if economy else {}))
        res = run(anchors, world, [iv], sim=sim, until=a.until)
        armies += sim.armies
        musters += [_slim(m) for m in sim.musters]   # per-settlement detail is not summarised; drop it to save memory
        battles += [_slim(b) for b in sim.battles]
        gen = [e for e in res.chronicle if e["status"] == "generated"]
        acc = [e for e in gen if e["kind"] == "reign_start" and a.scope[0] in e["entities"]]
        if acc:
            first[who(acc[0])] += 1
            final[who([e for e in acc if e["year"] <= a.at][-1]) if [e for e in acc if e["year"] <= a.at] else "nobody"] += 1
        conq.update(who(e) for e in acc if "conquest" in e["text"])
        problems += len(sim.problems) + sum(sim.vacant_years.values())
        untraced += len(compare(base, res)["untraced_releases"]) + sum(1 for e in gen if res.trace(e["id"]) is None)
        events += len(gen)
        if seed == a.show:
            for e in res.chronicle:
                if e["status"] != "recorded":
                    print(e["year"], e["status"][:3], e["text"])
    print(json.dumps({"seeds": a.seeds, "first_chosen": first.most_common(5), f"ruler_in_{a.at}": final.most_common(),
                      "conquests": conq.most_common(5), "generated_events_per_run": round(events / a.seeds, 1),
                      "coherence_problems": problems, "untraced": untraced}, indent=1))
    if armies:
        import statistics
        for label, key, pick in (("attacking army", "attacker_men", "attacker"), ("fresh defending army", "defender_men", "defender")):
            by = {}
            for x in armies:
                if key == "attacker_men" or x["defender_already_fought"] == 0:
                    by.setdefault(x[pick], []).append(x[key])
            for q, v in sorted(by.items(), key=lambda kv: -len(kv[1]))[:3]:
                print(f"  {label}: {world['people'].get(q, q)}: median {statistics.median(v):,.0f} men over {len(v)} battles")
    if musters:
        import statistics
        seen = {}
        for m in musters:
            seen.setdefault((m["label"], m["service"]), []).append(m)
        for (label, service), ms in sorted(seen.items(), key=lambda kv: -len(kv[1]))[:4]:
            units = {u: round(statistics.median(m["units"].get(u, 0) for m in ms)) for u in sorted({u for m in ms for u in m["units"]})}
            print(f"  raised from settlements: {label} ({service}{', stand-in rows' if ms[0]['stand_in'] else ''}): median {units}, "
                  f"of {round(statistics.median(m['potential'] for m in ms)):,} owing service")
    if battles:
        nm = lambda q: world["people"].get(q, q)
        pairs = Counter()
        for b in battles:
            out = {"attacker": "attacker wins", "defender": "defender wins", None: "indecisive"}[b["winner"]]
            pairs[(nm(b["attacker"]), nm(b["defender"]), "fresh defender" if not b["fought_before"] else "defender fought earlier", out)] += 1
        print(f"  battles: {len(battles)}, mean rounds {sum(len(b['rounds']) for b in battles) / len(battles):.1f}, "
              f"terrain {dict(Counter(b['terrain'] for b in battles).most_common())}")
        cals = [b["calendar"] for b in battles if b.get("calendar")]
        if cals:
            import statistics
            med = lambda k: statistics.median([c[k] for c in cals if c.get(k) is not None] or [0])
            print(f"  calendar ({len(cals)} battles, medians): crossing {med('crossing_days'):g} d, news {med('news_days'):g} d, "
                  f"gathering {med('gather_days'):g} d (levy from within {med('levy_reach_km'):g} km of the march), march {med('march_days'):g} d; "
                  f"invader {med('attacker_days_in_field'):g} d in the field, supply {med('attacker_supply'):.2f}; "
                  f"defender {med('defender_days_in_field'):g} d, supply {med('defender_supply'):.2f}; "
                  f"battle months {dict(sorted(Counter(c['battle_month'] for c in cals).items()))}")
            fo = [c["foraged"] for c in cals if c.get("foraged")]
            if fo:
                print(f"  foraged ({len(fo)} battles with foraging, medians): asked {med2([f['asked_kg'] for f in fo]):,.0f} kg, "
                      f"taken {med2([f['taken_kg'] for f in fo]):,.0f} kg, found {med2([f['found'] for f in fo]):.2f}, "
                      f"places {med2([len(f.get('from', {})) for f in fo]):g}")
            bl: dict = {}
            for b in battles:
                for lv, n in ((b.get("raised") or {}).get("defender", {}).get("by_levy") or {}).items():
                    bl.setdefault(lv, []).append(n)
            if bl:
                print(f"  defender by levy (medians over battles that raised it): "
                      f"{ {k: round(med2(v)) for k, v in sorted(bl.items())} }")
            for side in ("attacker", "defender"):
                gh = [sum(b["raised"][side]["gone_home"].values()) for b in battles
                      if (b.get("raised") or {}).get(side, {}).get("gone_home")]
                print(f"  gone home before battle, {side}: median {med2(gh):,.0f} men in {len(gh)} of {len(battles)} battles")
        else:
            print("  calendar: none (no route graph, or switched off); supply by distance")
        print(f"  ground from: {dict(Counter(b['ground']['basis'] for b in battles))}; travel by: "
              f"{'routes' if travel else 'straight line'}; places {dict(Counter(b['ground'].get('place', 'not described') for b in battles).most_common(6))}")
        for (x, y, st, out), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:12]:
            print(f"    {x} attacks {y} ({st}): {out} {n}")
    return 0 if not problems and not untraced else 1


def cmd_battle(a):
    """Try the battle engine on its own: unit against unit, or culture against culture."""
    import random
    from collections import Counter
    from . import military as M
    pack = M.load_pack(a.pack)
    print(pack["name"], "-", pack["note"])
    if a.attacker and a.defender:
        skill = lambda v: {"skill": v, "boldness": 0.5}
        n = Counter()
        for s in range(a.seeds):
            rng = random.Random(f"battle:{s}")
            att = M.raise_army(pack, a.attacker, a.men, a.attacker, skill(a.attacker_skill))
            dfd = M.raise_army(pack, a.defender, a.defender_men or a.men, a.defender, skill(a.defender_skill))
            ter = a.terrain or M.choose_terrain(pack, "default", dfd, att, rng)
            res = M.fight(pack, att, dfd, ter, rng)
            n[res["winner"] or "indecisive"] += 1
            if s == a.show:
                print(M.describe(pack, res, a.attacker, a.defender))
                for r in res["rounds"]:
                    print("  round", r["round"], *(f"| {k}: {r[k]['tactic']}, dice {r[k]['dice']}, D={r[k]['B']}x{r[k]['R']}x{r[k]['T']}x{r[k]['C']}x{r[k]['S']}={r[k]['D']}, lost {r[k]['lost']}, morale {r[k]['morale']}" for k in ("attacker", "defender")))
        print(json.dumps({"battles": a.seeds, "attacker_wins": n["attacker"], "defender_wins": n["defender"], "indecisive": n["indecisive"]}))
        return 0
    m = M.matchups(pack, a.men, a.terrain or "open", a.seeds, random)
    units = list(pack["units"])
    print(f"Attacker (row) win share against defender (column), {a.men} men each on {a.terrain or 'open'}, {a.seeds} battles per cell:")
    print(" " * 16 + " ".join(f"{u[:14]:>14}" for u in units))
    for u in units:
        print(f"{u:16}" + " ".join(f"{m[(u, v)][0]:>14.2f}" for v in units))
    return 0


def cmd_find(a):
    world = _load(a.world)
    anchors, _ = build_anchors(world)
    for x in anchors:
        if a.text.lower() in (x.id + " " + str(x.data.get("name", ""))).lower():
            print(x.year, x.kind, x.id, x.data.get("name", ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="history_engine", description=__doc__)
    sub = p.add_subparsers(required=True)
    b = sub.add_parser("build", help="download sources and write a world file")
    b.add_argument("--cache", default="data_cache")
    b.add_argument("--out", default="build/world.json")
    b.add_argument("--start", type=int, default=1000)
    b.add_argument("--end", type=int, default=1499)
    b.set_defaults(fn=cmd_build)
    r = sub.add_parser("replay", help="untouched run; exit 1 if any anchor fails to fire")
    r.add_argument("--world", default="build/world.json")
    r.add_argument("--chronicle")
    r.add_argument("--polity", help="print this polity's chronicle")
    r.set_defaults(fn=cmd_replay)
    c = sub.add_parser("branch", help="apply one intervention and compare with the untouched run")
    c.add_argument("--world", default="build/world.json")
    c.add_argument("--kind", required=True, choices=["block", "end_polity", "end_reign", "kill_person"])
    c.add_argument("--target", required=True)
    c.add_argument("--year", type=int, default=0)
    c.add_argument("--show", type=int, default=0)
    c.set_defaults(fn=cmd_branch)
    f = sub.add_parser("find", help="search anchors by id or name")
    f.add_argument("text")
    f.add_argument("--world", default="build/world.json")
    f.set_defaults(fn=cmd_find)
    e = sub.add_parser("enrich", help="reconcile a local CK3 history folder with the independent record (England and Wales)")
    e.add_argument("--ck3", required=True, help="path to a local game folder containing history/ and common/")
    e.add_argument("--world", default="build/world.json")
    e.add_argument("--cache", default="data_cache")
    e.set_defaults(fn=cmd_enrich)
    cv = sub.add_parser("coverage", help="print the last enrichment's coverage report")
    cv.set_defaults(fn=cmd_coverage)
    bl = sub.add_parser("baseline", help="compare the current build with the frozen baseline; exit 1 if it differs")
    bl.add_argument("--world", default="build/world.json")
    bl.add_argument("--file", default="baseline/europe-1000-1499.json")
    bl.add_argument("--write", action="store_true")
    bl.set_defaults(fn=cmd_baseline)
    ch = sub.add_parser("chain", help="add a causal-chain overlay, replay it, and optionally kill someone early")
    ch.add_argument("--overlay", default="england_1066")
    ch.add_argument("--world", default="build/world.json")
    ch.add_argument("--kill", help="person id")
    ch.add_argument("--year", type=int, default=0)
    ch.add_argument("--why", nargs="*", help="anchor ids to explain")
    ch.set_defaults(fn=cmd_chain)
    sr = sub.add_parser("selfrun", help="change one thing and let the simulation continue the affected realms")
    sr.add_argument("--overlay", default="england_1066")
    sr.add_argument("--world", default="build/world.json")
    sr.add_argument("--kill", help="person id who dies at the start of --year")
    sr.add_argument("--block", help="anchor id that does not happen")
    sr.add_argument("--year", type=int, required=True)
    sr.add_argument("--scope", nargs="+", default=["kingdom_of_england", "duchy_of_normandy", "old_kingdom_of_norway"])
    sr.add_argument("--seeds", type=int, default=100)
    sr.add_argument("--until", type=int, default=1100)
    sr.add_argument("--at", type=int, default=1067, help="report who rules the first scope polity in this year")
    sr.add_argument("--show", type=int, default=-1, help="print this seed's chronicle")
    sr.add_argument("--strength", default="units", choices=["units", "population", "area"],
                    help="units = battles fought in rounds (version 2); population = one roll on army totals (version 1); area = version 0")
    sr.add_argument("--pack", default="nw_europe_1000_1100", help="content pack for the battle engine")
    sr.add_argument("--recruit", default="settlements", choices=["settlements", "shares"],
                    help="settlements = armies raised from settlements by the pack's institutions; shares = fixed culture proportions of a population levy")
    sr.add_argument("--evidence", help="evidence adapter folder (default $HISTORY_EVIDENCE or build/evidence): the shared route map")
    sr.add_argument("--domesday", help="evidence adapter folder for Domesday (build/evidence/dom): raise armies from its settlements")
    sr.add_argument("--warmup", type=int, default=10, help="harvests run before --year so stores and goods build up")
    sr.add_argument("--calendar", default="on", choices=["on", "off"],
                    help="on = month, travel days, gathering time and supply by days in the field (needs a route graph); off = supply by distance")
    sr.add_argument("--levy", default="march", choices=["march", "fight"],
                    help="march = local levies join along the host's march; fight = only those beside the battle")
    sr.add_argument("--ground", default="geography", choices=["geography", "regional"],
                    help="geography = battle ground from the land where the armies meet; regional = the pack's fixed weights")
    sr.set_defaults(fn=cmd_selfrun)
    bt = sub.add_parser("battle", help="try the battle engine: unit matchup table, or one culture's army against another's")
    bt.add_argument("--pack", default="nw_europe_1000_1100")
    bt.add_argument("--attacker", help="culture name from the pack")
    bt.add_argument("--defender", help="culture name from the pack")
    bt.add_argument("--men", type=int, default=5000)
    bt.add_argument("--defender-men", type=int, default=0)
    bt.add_argument("--attacker-skill", type=float, default=0.5)
    bt.add_argument("--defender-skill", type=float, default=0.5)
    bt.add_argument("--terrain", help="terrain name from the pack; default lets the defender choose")
    bt.add_argument("--seeds", type=int, default=200)
    bt.add_argument("--show", type=int, default=-1, help="print this battle round by round")
    bt.set_defaults(fn=cmd_battle)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
