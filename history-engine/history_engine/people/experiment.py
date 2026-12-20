"""The village experiment: is it a simulation of lives, or colourful noise?

Runs the checks the user set out (2026-12-19):
- the same seed twice gives the same world (deterministic replay);
- several seeds give different lives for the same people;
- residents are sampled at random, not picked for interest;
- relationships form, last and break, measured from yearly censuses;
- people act only on news they could have had (and sometimes on wrong news);
- one intervention (a distant event in Normandy) and its downstream changes;
- every generated record traces to world-state causes; the historical layer is untouched.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from . import story
from .society import village_run, world_run
from .village import fmt, load_pack, ym


def signature(v) -> str:
    return hashlib.sha256("\n".join(f"{r.unit}|{r.text}|{r.why}" for r in v.records).encode()).hexdigest()[:16]


def sample_residents(v, n: int, seed: int = 0) -> list[str]:
    """Ordinary residents alive at the start, aged 8-40, not the lord: chosen at random, by a fixed draw."""
    pool = sorted(p.id for p in v.people.values() if p.born <= v.start and 8 <= p.age(v.start) <= 40
                  and p.role != "lord" and not p.flags.get("named_in_pack"))
    return random.Random(seed).sample(pool, min(n, len(pool)))


def relationships(v) -> dict:
    snaps = v.snapshots
    out = {}
    for kind in ("friends", "rivals", "debts"):
        runs: dict = {}
        ever = set()
        for i, s in enumerate(snaps):
            for pair in s[kind]:
                ever.add(pair)
                runs.setdefault(pair, []).append(i)
        lengths, broke = [], 0
        for pair, idx in runs.items():
            spans, cur = [], 1
            for a, b in zip(idx, idx[1:]):
                if b == a + 1:
                    cur += 1
                else:
                    spans.append(cur)
                    cur = 1
                    broke += 1
            spans.append(cur)
            lengths += spans
            last = idx[-1]
            if last < len(snaps) - 1:
                a, b = pair
                if kind != "debts" and v.people[a].alive(snaps[last + 1]["unit"]) and v.people[b].alive(snaps[last + 1]["unit"]) \
                        and v.people[a].present(snaps[last + 1]["unit"]) and v.people[b].present(snaps[last + 1]["unit"]):
                    broke += 1
        lengths.sort()
        out[kind] = {"pairs_ever": len(ever), "median_years": lengths[len(lengths) // 2] if lengths else 0,
                     "lasting_10y_plus": sum(1 for x in lengths if x >= 10), "broke_while_both_alive": broke}
    return out


def knowledge(v) -> dict:
    by = {r.id: r for r in v.records}
    world_ids = {r.id for r in v.records if r.kind == "world"}
    acted, wrong, violations = 0, 0, []
    for r in v.records:
        if r.kind != "decision":
            continue
        for c in r.cause:
            if c in world_ids:
                acted += 1
                a = v.people[r.actor]
                b = next((b for b in a.beliefs.values() if b["record"] == c), None)
                if b is None or b["unit"] > r.unit or not b["accepted"]:
                    violations.append(r.id)
                elif not b["true"]:
                    wrong += 1
        if "(which was wrong)" in r.acting_on:
            pass
    heard = [b for p in v.people.values() for b in p.beliefs.values()]
    return {"decisions_acting_on_news": acted, "of_which_wrong_version": wrong,
            "decisions_on_news_they_did_not_have": len(violations),
            "beliefs": len(heard), "wrong_versions_held": sum(1 for b in heard if not b["true"]),
            "dismissed_as_untrustworthy": sum(1 for b in heard if not b["accepted"]),
            "by_source": dict(Counter(b["source"] for b in heard))}


def traces(v, res) -> dict:
    engine = {e["id"] for e in res.chronicle} if res is not None else set()
    bad, roots = [], Counter()
    for r in v.records:
        for x in v.trace(r.id):
            ok = x.startswith("roll:") or x == "start" or x in engine or (x.endswith(":levy") and x[:-5] in engine)
            roots["roll" if x.startswith("roll:") else "start" if x == "start" else "engine"] += 1
            if not ok:
                bad.append((r.id, x))
    hist = [p.id for p in v.people.values() if p.origin != "generated" or not p.id.startswith("gen:")]
    return {"records": len(v.records), "untraced": len(bad), "examples": bad[:3], "root_kinds": dict(roots),
            "people_not_marked_generated": len(hist)}


def intervention(pack_name, seed, scenario, world_path):
    base, rb = village_run(pack_name, "record", seed, world_path=world_path)
    alt, ra = village_run(pack_name, scenario, seed, world_path=world_path)
    first = None
    for x, y in zip(base.records, alt.records):
        if (x.unit, x.text) != (y.unit, y.text):
            first = min(x.unit, y.unit)
            break
    founders = sorted(p for p in base.people if p in alt.people and base.people[p].born < base.start and not base.people[p].incomer)
    changed = [p for p in founders if story.life_summary(base, p) != story.life_summary(alt, p)]
    only_base = sorted(set(base.people) - set(alt.people))
    only_alt = sorted(set(alt.people) - set(base.people))
    engine_alt = {e["id"] for e in ra.chronicle if e["status"] != "recorded"}
    linked = [r for r in alt.records if r.kind == "decision" and any(x in engine_alt for x in alt.trace(r.id))]
    ex = []
    for r in sorted(linked, key=lambda r: r.unit)[:400]:
        c = story.path_to(alt, r.id, engine_alt)
        if len(c) >= 2 and not any(c[-1].situation == e[-1] for e in ex):
            ex.append([f"{fmt(x.unit)} [{story.STATUS.get(x.status, 'GEN') if x.kind == 'world' else 'GEN'}] {story.short(x.text, 80)}"
                       + (f" ({x.acting_on})" if x.acting_on else "") for x in c] + [c[-1].situation])
        if len(ex) >= 4:
            break
    return {"scenario": scenario, "title": load_pack(pack_name)["scenario"][scenario]["title"],
            "first_divergence": fmt(first) if first else None,
            "founders": len(founders), "founders_whose_lives_differ": len(changed),
            "people_born_only_in_record": len(only_base), "people_born_only_in_alternative": len(only_alt),
            "lords_record": base.state.get("lord"), "lords_alt": alt.state.get("lord"),
            "foreign_lord_record": base.world.get("foreign_lord"), "foreign_lord_alt": alt.world.get("foreign_lord"),
            "decisions_traced_to_the_distant_change": len(linked), "example_chains": ex}, base, alt


def run(pack_name="england_1066", seeds=(1, 2, 3, 4, 5), residents=5, world_path="build/world.json",
        scenario="normandy") -> dict:
    out: dict = {}
    v1, r1 = village_run(pack_name, "record", seeds[0], world_path=world_path)
    v1b, _ = village_run(pack_name, "record", seeds[0], world_path=world_path)
    out["replay_identical"] = signature(v1) == signature(v1b)
    res_before = json.dumps(r1.chronicle, sort_keys=True, default=str)
    out["engine_record"] = {"released": len(r1.released), "chronicle_unchanged_by_village": res_before == json.dumps(r1.chronicle, sort_keys=True, default=str),
                            "feed_all_recorded": all(e["status"] == "recorded" for e in v1.feed)}
    sample = sample_residents(v1, residents)
    out["residents"] = {pid: v1.people[pid].name for pid in sample}
    per_seed, lives = [], {pid: [] for pid in sample}
    vs = {}
    for s in seeds:
        v, res = (v1, r1) if s == seeds[0] else village_run(pack_name, "record", s, world_path=world_path)
        vs[s] = v
        summ = story.village_summary(v)
        per_seed.append({"seed": s, "alive_at_end": summ["alive_at_end"], "births": summ["births"],
                         "marriages": summ["marriages"], "left": dict(summ["left"]), "top_deaths": summ["deaths"][:4],
                         "relationships": relationships(v), "knowledge": knowledge(v), "traces": traces(v, res)})
        for pid in sample:
            lives[pid].append(story.life_summary(v, pid))
    out["seeds"] = per_seed
    out["distinct_lives"] = {v1.people[pid].name: len({json.dumps(x, sort_keys=True) for x in L}) for pid, L in lives.items()}
    out["lives"] = {v1.people[pid].name: L for pid, L in lives.items()}
    out["intervention"], base, alt = intervention(pack_name, seeds[0], scenario, world_path)
    return out, vs, sample, base, alt
