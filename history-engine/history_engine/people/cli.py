"""People & Journeys command line: `python -m history_engine.people <command>`."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import follow
from .data import Date, attestation, datasets, load, load_sources
from .timeline import Change, simulate, unit_date
from .views import chronicle, compare, crossings, geojson, group_at, heard, journey, life, relationships

_cache: dict = {}


def _ds(name):
    if name not in _cache:
        _cache[name] = load(name)
    return _cache[name]


def find(ref: str):
    """'ptolemy', 'alexander:ptolemy_i' or a name fragment -> (dataset, person id)."""
    names = [ref.split(":")[0]] if ":" in ref else datasets()
    key = ref.split(":")[-1].lower()
    hits = []
    for n in names:
        ds = _ds(n)
        for pid, p in ds.people.items():
            if key == pid:
                return ds, pid
            if key in pid or key in p["name"].lower():
                hits.append((ds, pid))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        sys.exit(f"no person matches {ref!r}")
    sys.exit(f"{ref!r} is ambiguous: " + ", ".join(f"{d.id}:{p}" for d, p in hits[:12]))


def find_group(ref: str):
    names = [ref.split(":")[0]] if ":" in ref else datasets()
    key = ref.split(":")[-1]
    for n in names:
        ds = _ds(n)
        if key in ds.groups:
            return ds, key
    sys.exit(f"no group {ref!r}")


def scenario(ds, sid: str | None, seed=0):
    if not sid or sid == "recorded":
        return simulate(ds, (), "recorded", seed)
    for s in ds.raw.get("scenario", []):
        if s["id"] == sid:
            ch = [Change(f"{sid}:{i}", c["kind"], c["target"], c.get("date", ""), c.get("note", ""))
                  for i, c in enumerate(s["changes"])]
            return simulate(ds, ch, sid, seed)
    sys.exit(f"no scenario {sid!r}; have: recorded, " + ", ".join(s["id"] for s in ds.raw.get("scenario", [])))


def _mark(x):
    return "GEN" if x["origin"] != "recorded" else "rec"


def _print_lines(rows, keys):
    for r in rows:
        print("  " + "  ".join(str(r.get(k, "")) for k in keys))


def cmd_life(a):
    ds, pid = find(a.person)
    tl = scenario(ds, a.scenario, a.seed)
    p = ds.people[pid]
    print(f"{p['name']} · {'Generated character' if p['origin'] == 'generated' else 'Historical person'} · "
          f"timeline: {tl.name}")
    for x in life(tl, pid):
        print(f"  {str(x['date']):>18}  {_mark(x)}  {x['text']}")
        print(f"  {'':>18}       [{x['label']}; record status {x['status']}]")
        for v in x.get("versions", []):
            print(f"  {'':>18}       competing version: {v['value']} [{v['label']}] {v['note']}")


def cmd_journey(a):
    ds, pid = find(a.person)
    tl = scenario(ds, a.scenario, a.seed)
    if a.geojson:
        with open(a.geojson, "w") as f:
            json.dump(geojson(tl, [pid]), f, indent=1)
        print(f"wrote {a.geojson}")
        return
    print(f"{ds.name(pid)}: journey ({tl.name})")
    for x in journey(tl, pid):
        unc = f" ±{x['uncertainty_days']} d" if x["uncertainty_days"] else ""
        km_ = f" ±{x['km']} km" if x["km"] else ""
        print(f"  {str(x['from_date']):>14} – {str(x['to_date']):<14} {_mark(x)}  {x['name']}{km_}{unc}  "
              f"({x['how']}) [{x['label']}]")


def cmd_relations(a):
    ds, pid = find(a.person)
    tl = scenario(ds, a.scenario, a.seed)
    print(f"{ds.name(pid)}: relationships ({tl.name})")
    for r in relationships(tl, pid):
        span = f"{r['from'] or ''}–{r['to'] or ''}" if r["from"] or r["to"] else ""
        print(f"  {_mark(r)}  {r['kind']:<12} {r['name']:<28} {span:<30} [{r['label']}] {r['note']}")


def cmd_chronicle(a):
    ds, pid = find(a.person)
    tl = scenario(ds, a.scenario, a.seed)
    print(f"{ds.name(pid)}: chronicle ({tl.name})")
    for r in chronicle(tl, pid):
        print(f"  {str(r['date']):>18}  {_mark(r)}  {r['role']:<12} {r['name']}  [{r['label']}]")


def cmd_alt(a):
    ds, pid = find(a.person)
    ids = ["recorded"] + [s["id"] for s in ds.raw.get("scenario", [])] if a.scenarios == "all" else a.scenarios.split(",")
    tls = [scenario(ds, s, a.seed) for s in ids]
    people = [pid] + ([q for q in a.also.split(",") if q] if a.also else [])
    titles = {s["id"]: s["title"] for s in ds.raw.get("scenario", [])}
    for row in compare(tls, [find(q)[1] if q != pid else q for q in people]):
        print(f"\n{ds.name(row['person'])} across {len(tls)} timelines")
        for life_ in row["lives"]:
            t = titles.get(life_["timeline"], "the record")
            if not life_["born"]:
                print(f"  {t:<38} never born")
                continue
            d = life_["died"]
            death = ("death unknown" if d and d["date"] == "unknown" else
                     f"dies {d['date']} aged {d['age']} ({d['how']}; {d['origin']})" if d else "alive at the end of the run")
            off = f"; leaves the record {life_['off_record_from']}" if life_["off_record_from"] else ""
            held = f"; holds {', '.join(life_['held'])}" if life_["held"] else ""
            print(f"  {t:<38} {death}; {life_['places']} places{held}{off}")


def cmd_group(a):
    ds, gid = find_group(a.group)
    tl = scenario(ds, a.scenario, a.seed)
    g = ds.groups[gid]
    print(f"{g['name']} ({tl.name})")
    if a.date:
        for m in group_at(tl, gid, Date.parse(a.date)):
            print(f"  {m['name']:<22} {m['role']:<32} {m['place']}")
        return
    for m in g["members"]:
        print(f"  {ds.short(m['person']):<22} {str(m['from']):>14} – {str(m['to']):<14} {m.get('role', '')}"
              f"{'; ' + m['left_how'] if m.get('left_how') else ''}")
    if a.crossings:
        print("\nPaths joining and parting:")
        for c in crossings(tl, gid):
            print(f"  {str(c['date']):>14}  {c['text']}")


def cmd_follow(a):
    if a.action == "list":
        w = follow.load()
    elif a.action == "add":
        if a.group:
            find_group(a.ref)
        else:
            find(a.ref)
        w = follow.add("group" if a.group else "person", a.ref)
    else:
        w = follow.remove("group" if a.group else "person", a.ref)
    print(json.dumps(w, indent=1))


def cmd_watch(a):
    w = follow.load()
    if not w["people"] and not w["groups"]:
        print("Nothing followed yet: python -m history_engine.people follow add alexander_the_great")
    for ref in w["people"]:
        ds, pid = find(ref)
        tl = scenario(ds, a.scenario, a.seed)
        lines = life(tl, pid)
        print(f"\n{ds.name(pid)} ({tl.name}): {len(lines)} life entries; latest:")
        for x in lines[-3:]:
            print(f"  {str(x['date']):>18}  {_mark(x)}  {x['text'][:110]}")
    for ref in w["groups"]:
        ds, gid = find_group(ref)
        print(f"\n{ds.groups[gid]['name']}: {len(ds.groups[gid]['members'])} members over time")


def cmd_map(a):
    from .mapview import write_html
    ds = _ds(a.dataset)
    tls = [scenario(ds, s, a.seed) for s in a.scenarios.split(",")]
    people = [find(f"{ds.id}:{p}")[1] for p in a.people.split(",")] if a.people else list(ds.people)
    write_html(tls, people, a.out)
    print(f"wrote {a.out}")


def cmd_check(a):
    from .checks import run_checks
    ok = run_checks(seeds=a.seeds)
    sys.exit(0 if ok else 1)


def cmd_wikidata(a):
    from .wikidata import check
    check(a.dataset)


def cmd_datasets(a):
    src = load_sources()
    for n in datasets():
        ds = _ds(n)
        cls: dict = {}
        for e in ds.events.values():
            c = attestation(e.get("attested", []), src)["class"]
            cls[c] = cls.get(c, 0) + 1
        print(f"{n}: {ds.title}: {len(ds.people)} people, {len(ds.events)} events, {len(ds.places)} places, "
              f"{len(ds.groups)} groups; events by evidence: {cls}; scenarios: "
              f"{', '.join(s['id'] for s in ds.raw.get('scenario', []))}")


def _village(a):
    from .society import village_run
    return village_run(a.pack, a.scenario, a.seed, world_path=a.world, pick=a.pick, domesday=a.domesday)


def _who(v, ref: str) -> str:
    if ref in v.people:
        return ref
    hits = sorted(p.id for p in v.people.values() if p.name.lower() == ref.lower())
    if not hits:
        raise SystemExit(f"nobody called {ref!r}; try an id from `village --list`")
    return hits[0]


def cmd_village(a):
    """A generated village living inside a History Engine timeline."""
    from . import story
    v, _ = _village(a)
    if a.list:
        for p in sorted(v.people.values(), key=lambda p: p.born):
            if p.born <= v.start or a.all:
                print(f"{p.id:24} {p.name:12} b.{p.born // 12} {'d.' + str(p.died // 12) if p.died else 'alive'} {p.occupation}")
        return
    if a.household:
        import random
        hid = a.household
        if hid == "random":
            hid = random.Random(0).choice(sorted(h for h in v.founding if h != v.state.get("lord_house")
                                                 and v.house_history.get(h)))
        print("\n".join(story.household(v, hid, until=v.start + 12 * a.years if a.years else None)))
        return
    if a.follow:
        pid = _who(v, a.follow)
        until = v.start + 12 * a.years if a.years else None
        print("\n".join(story.follow(v, pid, until=until, why=not a.brief)))
        print("  threads:")
        print("\n".join(story.threads(v, pid)))
        return
    print(json.dumps(story.village_summary(v), indent=1, default=str))


def cmd_experiment(a):
    """Seeds, replay, random residents, relationships, knowledge, one intervention, traces."""
    from . import experiment
    if a.domesday != "auto":
        os.environ["HE_DOMESDAY"] = a.domesday or ""
    out, *_ = experiment.run(a.pack, tuple(range(1, a.seeds + 1)), a.residents, a.world, a.scenario, a.pick)
    os.makedirs("build", exist_ok=True)
    json.dump(out, open("build/village_experiment.json", "w"), indent=1, default=str)
    out.pop("lives")
    print(json.dumps(out, indent=1, default=str))
    ok = out["replay_identical"] and all(s["traces"]["untraced"] == 0 and s["traces"]["economy_changes_without_record"] == 0
                                         and s["traces"]["months_with_grain_unexplained"] == 0
                                         and s["knowledge"]["decisions_on_news_they_did_not_have"] == 0
                                         for s in out["seeds"])
    raise SystemExit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m history_engine.people")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def person_cmd(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("person")
        p.add_argument("--scenario", default="recorded")
        p.add_argument("--seed", type=int, default=0)
        p.set_defaults(fn=fn)
        return p

    person_cmd("life", cmd_life, "Life: birth, upbringing, major events, death")
    person_cmd("journey", cmd_journey, "Journey: places visited, with dates and uncertainty").add_argument("--geojson")
    person_cmd("relations", cmd_relations, "Relationships: family, friends, rivals, allies")
    person_cmd("chronicle", cmd_chronicle, "Chronicle: events taken part in, witnessed, ordered, heard of later")
    p = person_cmd("alt", cmd_alt, "Alternate lives: the same person across timelines")
    p.add_argument("--scenarios", default="all")
    p.add_argument("--also", default="", help="more people to compare, comma-separated")
    p = sub.add_parser("group", help="Follow a group: members over time, or at a date, and where paths cross")
    p.add_argument("group")
    p.add_argument("--date")
    p.add_argument("--crossings", action="store_true")
    p.add_argument("--scenario", default="recorded")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_group)
    p = sub.add_parser("follow", help="Watchlist: add, remove or list followed people and groups")
    p.add_argument("action", choices=["add", "remove", "list"])
    p.add_argument("ref", nargs="?", default="")
    p.add_argument("--group", action="store_true")
    p.set_defaults(fn=cmd_follow)
    p = sub.add_parser("watch", help="What's new for everyone you follow")
    p.add_argument("--scenario", default="recorded")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("map", help="Write an HTML map of journeys (opens in a browser)")
    p.add_argument("dataset")
    p.add_argument("--scenarios", default="recorded")
    p.add_argument("--people", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="build/journeys.html")
    p.set_defaults(fn=cmd_map)
    p = sub.add_parser("check", help="Validate datasets; every change in every dataset traces back")
    p.add_argument("--seeds", type=int, default=2)
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("check-wikidata", help="Compare dates and places with Wikidata (network)")
    p.add_argument("dataset")
    p.set_defaults(fn=cmd_wikidata)
    sub.add_parser("datasets", help="List datasets").set_defaults(fn=cmd_datasets)
    for name, fn, help_ in (("village", cmd_village, "A generated village inside a History Engine timeline"),
                            ("experiment", cmd_experiment, "The village experiment: seeds, replay, residents, news, intervention")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--pack", default="england_1066")
        p.add_argument("--scenario", default="record" if name == "village" else "normandy")
        p.add_argument("--world", default="build/world.json")
        p.add_argument("--pick", choices=["lean", "typical", "easy", "low", "high"],
                       help="the shared economy's inferred values (default: the pack's)")
        p.add_argument("--domesday", default="auto",
                       help="Domesday records.jsonl from the evidence adapter (default: build/evidence/dom if present; '' = typical village)")
        if name == "village":
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--follow", help="a resident's id or name")
            p.add_argument("--household", help="a household id, or 'random' (a founding household, fixed draw)")
            p.add_argument("--years", type=int, default=0, help="only the first N years")
            p.add_argument("--brief", action="store_true", help="leave out the why lines")
            p.add_argument("--list", action="store_true")
            p.add_argument("--all", action="store_true", help="with --list: everyone, not just the founders")
        else:
            p.add_argument("--seeds", type=int, default=5)
            p.add_argument("--residents", type=int, default=5)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
