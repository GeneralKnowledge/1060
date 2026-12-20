"""python -m atlas <command>

  check                  validate the catalogue and hypotheses
  report                 coverage by period, region, family, links, Wikidata
  why <event>            the causal chain behind an event
  pressure <event> [decay]  soft influence on later events, fading with distance (odds, never triggers)
  after <event> [--all]  what depends on an event (necessary/triggering; --all adds pressure links)
  block <event>          replay the Atlas in the History Engine with that event blocked
  kill <c:slug> <year>   replay with that person dying at the start of <year>
  entities               link participants to Wikidata (network) and rewrite entities.json
  export [path]          write the engine overlay (default build/atlas_overlay.json)
  places                 locate events, dated polity control, join polities to Cliopatria (needs data_cache/)
  split                  training view and held-out evaluation events (evaluation.toml)
  candidates             harvest unreviewed Wikidata events (network) into candidates.json.gz
  queue [n]              next candidates to review, by coverage gaps (region, period, family), sources and causal ties
  wikidata               match events to Wikidata (network) and rewrite wikidata_links.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import catalogue as cat
from .bridge import to_overlay
from .report import coverage, most_connected


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    events = cat.load_events()
    by_id = {e.id: e for e in events}
    if cmd == "check":
        errs = cat.validate(events, cat.load_hypotheses()) + cat.validate_links(events, cat.load_link_records()) \
            + cat.validate_effects(events, cat.load_effects())
        for e in errs:
            print(e)
        print(f"{len(events)} events, {sum(len(e.causes) for e in events)} causal links, "
              f"{len(cat.load_hypotheses())} hypotheses: {'OK' if not errs else f'{len(errs)} problems'}")
        return 1 if errs else 0
    if cmd == "report":
        print(json.dumps(coverage(events), indent=1, ensure_ascii=False))
        print("most consequential (direct effects):", most_connected(events))
        return 0
    if cmd == "why":
        e = by_id[rest[0]]
        print(f"{e.raw['name']} ({e.raw['start']})")
        for depth, c, link in cat.upstream(events, e.id):
            print("  " * depth + f"<- {link}: {by_id[c].raw['name']} ({by_id[c].raw['start']})")
        for f in e.raw.get("factors", []):
            print(f"  factor: {f}")
        return 0
    if cmd == "pressure":
        decay = float(rest[1]) if len(rest) > 1 else 0.3
        got = cat.pressure(events, cat.load_link_records(), rest[0], decay=decay)
        print(f"pressure from {rest[0]} (decay {decay}, floor 0.05): {len(got)} events")
        for eid, (val, path) in sorted(got.items(), key=lambda kv: -kv[1][0]):
            print(f"  {val:.2f}  {by_id[eid].raw['name']}   via {' > '.join(path[1:-1]) or '-'}")
        return 0
    if cmd == "after":
        hard = "--all" not in rest
        for eid, path in sorted(cat.downstream(events, rest[0], hard_only=hard).items(),
                                key=lambda kv: by_id[kv[0]].start.key()):
            print(f"{by_id[eid].raw['start']:>12}  {by_id[eid].raw['name']}   via {' > '.join(path[1:-1]) or '-'}")
        return 0
    if cmd == "block":
        sys.path.insert(0, str(cat.ROOT.parent))
        from history_engine.anchors import apply_overlay
        from history_engine.engine import Intervention, run
        anchors = apply_overlay([], to_overlay(events))
        world = {"polities": {}}
        base = run(anchors, world)
        target = f"atlas:{rest[0]}"
        res = run(anchors, world, [Intervention("x", by_id[rest[0]].start.year, "block", target)])
        print(f"untouched: {len(base.fired)} fired, {len(base.released)} released")
        print(f"block {rest[0]}: {len(res.released)} released, {len(res.weakened)} weakened")
        for aid in sorted(res.released, key=lambda a: by_id[a[6:]].start.key()):
            print(f"  released  {by_id[aid[6:]].raw['start']:>12}  {by_id[aid[6:]].raw['name']}")
        for aid in sorted(res.weakened, key=lambda a: by_id[a[6:]].start.key()):
            print(f"  weakened  {by_id[aid[6:]].raw['start']:>12}  {by_id[aid[6:]].raw['name']}")
        return 0
    if cmd == "kill":
        sys.path.insert(0, str(cat.ROOT.parent))
        from history_engine.anchors import apply_overlay
        from history_engine.engine import Intervention, run
        from .bridge import load_entities
        qid = load_entities()[rest[0]]["qid"]
        anchors = apply_overlay([], to_overlay(events))
        res = run(anchors, {"polities": {}}, [Intervention("x", int(rest[1]), "kill_person", qid)])
        print(f"{rest[0]} ({qid}) dies in {rest[1]}: {len(res.released)} released, {len(res.weakened)} weakened")
        gone = {a[6:] for a in res.released}
        for e in sorted(events, key=lambda x: x.start.key()):
            for r in e.roles:
                if r["person"] == rest[0] and not r["needed"] and e.start.year >= int(rest[1]) and e.id not in gone:
                    print(f"  role vacated  {e.raw['start']:>12}  {e.raw['name']} ({r['role']}): happens with someone else in the role")
        for kind, ids in (("released", res.released), ("weakened", res.weakened)):
            for aid in sorted(ids, key=lambda a: by_id[a[6:]].start.key()):
                print(f"  {kind:9} {by_id[aid[6:]].raw['start']:>12}  {by_id[aid[6:]].raw['name']}")
        return 0
    if cmd == "entities":
        from .entities import run as ent_run
        ents, problems = ent_run()
        print("\n".join(problems))
        print(f"{sum(1 for v in ents.values() if v.get('qid'))}/{len(ents)} linked")
        return 0
    if cmd == "export":
        out = Path(rest[0]) if rest else cat.ROOT / "build" / "atlas_overlay.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(to_overlay(events), indent=1, ensure_ascii=False), encoding="utf-8")
        from .candidates import to_overlay as cand_overlay
        cand = out.with_name("atlas_candidates_overlay.json")
        cand.write_text(json.dumps(cand_overlay(), ensure_ascii=False), encoding="utf-8")
        print(out, cand, sep="\n")
        return 0
    if cmd == "split":
        from .split import write
        n_train, n_eval = write()
        print(f"train: {n_train} events -> build/train_overlay.json; held out: {n_eval} -> build/eval_events.json")
        return 0
    if cmd == "places":
        from .places import build
        o = build()
        print(f"{len(o['locations'])} locations for {len(o['event_location'])} events; "
              f"{len(o['polities'])} Atlas polities joined to Cliopatria")
        return 0
    if cmd == "candidates":
        from .candidates import run as cand_run
        print(json.dumps(cand_run(), indent=1))
        return 0
    if cmd == "queue":
        from .candidates import load, review_queue
        for c in review_queue(load(), int(rest[0]) if rest else 30):
            why = " ".join(f"{k[:3]}={v}" for k, v in c["why"].items())
            print(f"{c['year']:>6}  {c['region']:22} {c['family']:12} {c['score']:>5}  {c['label'] or c['qid']}  ({c['qid']})  [{why}]")
        return 0
    if cmd == "wikidata":
        from .wikidata import run as wd_run
        links = wd_run()
        print(f"{sum(1 for v in links.values() if v.get('qid'))}/{len(links)} matched")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
