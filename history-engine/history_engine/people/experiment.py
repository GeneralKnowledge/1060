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
import os
import subprocess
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
                  and p.role != "lord" and not p.flags.get("named_in_pack") and not p.incomer)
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
            ok = x.startswith(("roll:", "fact:")) or x == "start" or x in engine or (x.endswith(":levy") and x[:-5] in engine)
            roots["roll" if x.startswith("roll:") else "economy fact" if x.startswith("fact:") else
                  "start" if x == "start" else "engine"] += 1
            if not ok:
                bad.append((r.id, x))
    hist = [p.id for p in v.people.values() if p.origin != "generated" or not p.id.startswith("gen:")]
    # every change to the shared economy made by the village names the record (or the harvest fact) behind it
    ids = {r.id for r in v.records}
    changes = [e for e in v.econ.log if e.get("kind") in ("action", "village") and e.get("record") is not None]
    loose = [e for e in changes if e["record"] not in ids and not str(e["record"]).startswith("fact:")]
    return {"records": len(v.records), "untraced": len(bad), "examples": bad[:3], "root_kinds": dict(roots),
            "economy_changes": len(changes), "economy_changes_without_record": len(loose),
            "months_with_grain_unexplained": len(v.audit),
            "economy_examples": loose[:3], "people_not_marked_generated": len(hist)}


def economy(v) -> dict:
    """The shared economy as the village lived it: harvests, hunger, rent, loans, seizures, land."""
    acts = Counter(e["id"].split(":")[1] for e in v.econ.log if "effect" in e and str(e.get("record", "")).startswith("v:"))
    sig = Counter(e["kind"] for e in v.econ.log if str(e.get("id", "")).startswith("sig:"))
    harvests = Counter(r.text.split(" is ")[-1].rstrip(".") for r in v.records if r.text.startswith("The harvest of"))
    deaths = Counter(p.death_cause for p in v.people.values() if p.died is not None)
    land: dict = {}
    for h in v.settlement.households:
        land.setdefault(h.cls, []).append(h.land_acres)
    st = v.settlement
    return {"settlement": st.id, "name": st.name, "source": st.source, "status": st.status, "note": st.note,
            "recorded_holder": st.recorded.get("holder_recorded"), "pick": v.pick,
            "harvests": dict(harvests), "signals": dict(sig),
            "ran_out_of_food": sum(1 for r in v.records if r.text.endswith("runs out of food.")),
            "hunger_deaths": deaths.get("of hunger", 0) + deaths.get("worn down by hardship", 0),
            "village_actions_in_the_economy": dict(acts),
            "land_at_end_by_class": {k: {"households": len(x), "acres": round(sum(x))} for k, x in sorted(land.items())},
            "demesne_acres_at_end": round(st.demesne_acres)}


def households(v) -> dict:
    """Every household's land and oxen against the economy's log, and how big households get."""
    bad = [h for h in v.houses if not all(story.household_check(v, h)[k] for k in ("land_consistent", "oxen_consistent"))]
    peak = max((len(x["people"]) for hs in v.house_history.values() for x in hs), default=0)
    sizes = sorted(len(x["people"]) for hs in v.house_history.values() for x in hs if x["people"])
    return {"households_ever": len(v.houses), "inconsistent_with_economy_log": len(bad), "examples": bad[:3],
            "largest_household": peak, "median_household": sizes[len(sizes) // 2] if sizes else 0}


def cohorts(v) -> list:
    return [{"battle": b, **{k: c.get(k) for k in ("asked", "sent", "able", "summoned", "fate",
                                                                  "engine_people", "village_people")}, "cohorts": c.get("cohorts")}
            for b, c in v.cohorts.items()]


def intervention(pack_name, seed, scenario, world_path, pick=None):
    base, rb = village_run(pack_name, "record", seed, world_path=world_path, pick=pick)
    alt, ra = village_run(pack_name, scenario, seed, world_path=world_path, pick=pick)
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
            "decisions_traced_to_the_distant_change": len(linked), "example_chains": ex,
            "village_men_in_engine_cohorts": cohorts(alt)}, base, alt


def _sha(path) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config(v, pack_name, seeds, scenario, world_path, battles, picks) -> dict:
    """Everything needed to rerun this experiment and know it is the same one."""
    from .. import settlements as S
    from .village import MODEL, PACKS
    st = v.settlement
    dom = v.domesday
    rep = os.path.join(os.path.dirname(dom), "report.json") if dom else None
    report = json.load(open(rep)) if rep and os.path.exists(rep) else {}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(__file__)).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True,
                                    cwd=os.path.dirname(os.path.dirname(__file__))).stdout.strip())
    except OSError:
        commit, dirty = None, None
    by = Counter(h.cls for h in st.households)
    return {"experiment": "village-experiment-v2", "model": MODEL, "code_commit": commit, "code_dirty": dirty,
            "pack": pack_name, "pack_sha256": _sha(os.path.join(PACKS, f"{pack_name}.toml")),
            "world_json_sha256": _sha(world_path), "seeds": list(seeds), "world_seed": v.world_seed,
            "intervention": scenario, "battles_scenario": battles, "pick": v.pick, "picks_compared": list(picks),
            "params": {k: S.param(k, v.pick) for k in S.PARAMS}, "holding_ranges_acres": S.HOLDING,
            "settlement": {"id": st.id, "name": st.name, "source": st.source, "status": st.status, "note": st.note,
                           "recorded": st.recorded,
                           "founding_households_by_class": dict(sorted(by.items())),
                           "founding_land_acres": round(sum(h.land_acres for h in st.households), 1),
                           "founding_demesne_acres": round(st.demesne_acres, 1),
                           "founding_people": len(v.living(v.start))},
            "domesday": None if not dom else {"records": dom, "records_sha256": _sha(dom),
                                               "report_sha256": _sha(rep), "adapter": report.get("adapter"),
                                               "dataset": report.get("name"), "sources": report.get("sources"),
                                               "zenodo_record": 25133458,
                                               "adapter_branch": "claude/project-thread-0jc986 (PR 69)"}}



def person_years(v) -> float:
    return sum(max(0, min(v.end, p.died if p.died is not None else v.end) - max(v.start, p.born)) for p in v.people.values()) / 12


def features(v) -> dict:
    """Does each built feature actually happen, and does it reach people? Situations resolved per 1,000
    person-years, the work loop's measures, the consequence ledger, personality movement, goals as reasons."""
    py = person_years(v) or 1
    res = {k[0]: n for k, n in v.sit_stats.items() if k[1] == "resolved"}
    sits = {s["id"]: round(1000 * res.get(s["id"], 0) / py, 2) for s in v.pack["situation"]}
    dec = [r for r in v.records if r.kind == "decision"]
    ad = [p for p in v.people.values() if p.persona0 and p.age(p.died if p.died is not None else v.end) >= 30]
    drift = {k: round(sum(abs(p.persona[k] - p.persona0[k]) for p in ad) / max(1, len(ad)), 3) for k in (ad[0].persona if ad else {})}
    out = {"person_years": round(py), "situations_per_1000_person_years": sits,
           "never_resolved": sorted(k for k, x in sits.items() if x == 0),
           "goal_is_a_reason": round(sum(1 for r in dec if "wants " in (r.why or "")) / max(1, len(dec)), 3),
           "persona_drift_mean_by_dimension": drift,
           "consequences": v.cons.summary()}
    if getattr(v, "work", None) is not None:
        w = v.work.summary()
        w.pop("days_by_occupation_season_activity", None)
        out["work"] = w
    out["structure"] = structure(v)
    return out


def structure(v) -> dict:
    """Story-structure measures (the study thread's baseline_metrics.py, same definitions), so the old core
    (624e94e) and the activity core compare like for like."""
    recs = {r.id: r for r in v.records}
    dec = [r for r in v.records if r.kind == "decision"]
    parents = lambda r: [c for c in r.cause if c in recs]
    with_prior = sum(1 for r in dec if any(recs[p].kind in ("decision", "life", "economy", "world") for p in parents(r)))
    only_roll = sum(1 for r in dec if not parents(r))
    last, rep = {}, 0
    for r in sorted(dec, key=lambda r: r.unit):
        k = (r.situation, r.actor, r.target)
        if k in last and r.unit - last[k] <= 24:
            rep += 1
        last[k] = r.unit
    hh = lambda pid: v.people[pid].household if pid in v.people else None
    cross = sum(1 for r in dec if r.target and hh(r.actor) != hh(r.target))
    children = {}
    for r in v.records:
        for p in parents(r):
            children.setdefault(p, []).append(r.id)
    spans = []
    for r in dec:
        if any(recs[p].kind == "decision" for p in parents(r)):
            continue
        seen, st = set(), [r.id]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            st.extend(children.get(x, []))
        hs = {hh(recs[x].actor) for x in seen if recs[x].actor} | {hh(recs[x].target) for x in seen if recs[x].target}
        hs.discard(None)
        spans.append(len(hs))
    n = max(1, len(dec))
    return {"decisions": len(dec), "situations_used": len({r.situation for r in dec}),
            "decisions_with_prior_cause": round(with_prior / n, 3),
            "decisions_rooted_only_in_chance": round(only_roll / n, 3),
            "repeat_same_situation_pair_24m": round(rep / n, 3),
            "cross_household_decisions": round(cross / n, 3),
            "chains_touching_3plus_households": sum(1 for s in spans if s >= 3), "chains": len(spans)}

def run(pack_name="england_1066", seeds=(1, 2, 3, 4, 5), residents=5, world_path="build/world.json",
        scenario="normandy", pick=None, picks=("lean", "easy"), battles="edward_1060") -> dict:
    out: dict = {}
    v1, r1 = village_run(pack_name, "record", seeds[0], world_path=world_path, pick=pick)
    fresh = __import__("history_engine.people.village", fromlist=["Village"]).Village(
        load_pack(pack_name), seeds[0], v1.world_seed, [], pick=pick, domesday=v1.domesday)   # the founding state
    out["config"] = config(fresh, pack_name, seeds, scenario, world_path, battles, picks)
    v1b, _ = village_run(pack_name, "record", seeds[0], world_path=world_path, pick=pick)
    out["replay_identical"] = signature(v1) == signature(v1b)
    res_before = json.dumps(r1.chronicle, sort_keys=True, default=str)
    out["engine_record"] = {"released": len(r1.released), "chronicle_unchanged_by_village": res_before == json.dumps(r1.chronicle, sort_keys=True, default=str),
                            "feed_all_recorded": all(e["status"] == "recorded" for e in v1.feed)}
    sample = sample_residents(v1, residents)
    out["residents"] = {pid: v1.people[pid].name for pid in sample}
    per_seed, lives = [], {pid: [] for pid in sample}
    vs = {}
    for s in seeds:
        v, res = (v1, r1) if s == seeds[0] else village_run(pack_name, "record", s, world_path=world_path, pick=pick)
        vs[s] = v
        summ = story.village_summary(v)
        per_seed.append({"seed": s, "alive_at_end": summ["alive_at_end"], "births": summ["births"],
                         "marriages": summ["marriages"], "left": dict(summ["left"]), "top_deaths": summ["deaths"][:4],
                         "relationships": relationships(v), "knowledge": knowledge(v), "traces": traces(v, res),
                         "economy": economy(v), "households": households(v), "features": features(v)})
        for pid in sample:
            lives[pid].append(story.life_summary(v, pid))
    out["seeds"] = per_seed
    out["distinct_lives"] = {v1.people[pid].name: len({json.dumps(x, sort_keys=True) for x in L}) for pid, L in lives.items()}
    out["lives"] = {v1.people[pid].name: L for pid, L in lives.items()}
    founders = sorted(h for h in v1.founding if h != v1.state.get("lord_house") and v1.house_history.get(h))
    hh = random.Random(0).choice(founders)
    out["household_followed"] = {"household": hh, "seed": seeds[0], "check": story.household_check(v1, hh),
                                 "history": v1.house_history[hh]}
    out["intervention"], base, alt = intervention(pack_name, seeds[0], scenario, world_path, pick)
    # the same village under the economy's hard and easy ends (every inferred value at once)
    out["economy_range"] = {}
    for pk in picks:
        v, res = village_run(pack_name, "record", seeds[0], world_path=world_path, pick=pk)
        summ = story.village_summary(v)
        out["economy_range"][pk] = {"alive_at_end": summ["alive_at_end"], "births": summ["births"],
                                    "top_deaths": summ["deaths"][:4], "left": dict(summ["left"]),
                                    "economy": economy(v), "untraced": traces(v, res)["untraced"]}
    if battles:                                   # a timeline with generated battles: the village's men in the cohorts
        v, res = village_run(pack_name, battles, seeds[0], world_path=world_path, pick=pick)
        out["battles"] = {"scenario": battles, "cohorts": cohorts(v), "untraced": traces(v, res)["untraced"],
                          "economy_changes_without_record": traces(v, res)["economy_changes_without_record"]}
    return out, vs, sample, base, alt
