"""W1: the first World History Store experiment, on the existing village.

    python -m history_engine.store w1 --seeds 1 2 3 --out build/store-w1

Per seed, in fresh processes (so Python's string hashing differs between the run and the checks):

A  the straight run, 1060-1160, written to `main/` with a snapshot every 5 years; it also notes the world's
   state hash at three random months, picks a random ordinary person and the record with the longest cause
   chain, and keeps what the in-memory village says about them (the answers the store must reproduce);
B  the checks, reading only the store:
   - restore the 1100 snapshot into a branch with no inputs and run to 1160: the ledger and later snapshots
     must be byte-identical to the straight run's;
   - load each probe month from its snapshot: the state hash must match;
   - rebuild the person's life, their household and the cause chain from the index, counting blocks read;
   - fork at 1100 with one recorded input (a working adult badly hurt in a fall in March 1100): the branch
     must hold nothing before the fork, keep the parent's ids for the shared past, and diverge after it;
   - refuse to restore under a different model version.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import resource
import shutil
import time
from pathlib import Path

from . import codec
from . import store as W

START, END, FORK = 1060 * 12, 1160 * 12 + 11, 1100 * 12


def _size(p: Path, pattern: str) -> int:
    return sum(f.stat().st_size for f in p.glob(pattern))


def straight(args) -> dict:
    out_dir, seed = args
    from ..people.personality import stable_rng
    from ..people.village import ym
    root = Path(out_dir) / f"seed{seed}"
    shutil.rmtree(root, ignore_errors=True)
    st = W.Store.create(root / "main", seed=seed)
    rng = stable_rng("w1", seed)
    probes = sorted(rng.randrange(START + 1, END - 1) for _ in range(3))
    v = W.new_village(st.manifest)
    hashes: dict = {}
    t = time.perf_counter()
    w = W.run(st, v, START, END, probes=set(probes), probe_out=hashes)
    secs = time.perf_counter() - t
    # a random ordinary person: not the lord's household, lived at least 20 years inside the run
    lord = v.state.get("lord_house")
    pool = sorted(p.id for p in v.people.values()
                  if p.household != lord and p.role != "lord" and
                  min(p.died if p.died is not None else END, END) - max(p.born, START) >= 240)
    pid = rng.choice(pool)
    p = v.people[pid]
    expected = sorted({w.local[r.id] for r in v.records if pid in (r.actor, r.target) or pid in r.involved})
    # the decision with the longest cause chain among a sample of the last decade's decisions
    decs = [r for r in v.records if r.kind == "decision" and r.unit >= END - 120]
    by = {r.id: r for r in v.records}

    def depth(rid):
        seen, todo = set(), [rid]
        while todo:
            x = todo.pop()
            if x in seen or x not in by:
                continue
            seen.add(x)
            todo.extend(by[x].cause)
        return len(seen)
    sample = [decs[i] for i in sorted({rng.randrange(len(decs)) for _ in range(200)})] if decs else []
    deep = max(sample, key=lambda r: depth(r.id)) if sample else None
    pop = {y: sum(1 for q in v.people.values() if q.alive(y * 12) and q.away in (None, "retinue"))
           for y in range(1060, 1161, 10)}
    arrived = dict(st.db.execute("SELECT id, first_unit FROM people"))     # incomers join after their birth
    alive_1100 = sorted(q.id for q in v.people.values() if q.alive(FORK + 24) and q.away is None
                        and arrived.get(q.id, END) <= FORK - 12
                        and 20 <= q.age(FORK) <= 40 and q.household != lord)
    injured = rng.choice(alive_1100) if alive_1100 else None
    main = root / "main"
    # what the last snapshot is made of: the world's state, or the history the village still holds in memory
    full = len(codec.pack(v))
    held = (v.records, v.cons.ledger, v.econ.log)
    v.records, v.cons.ledger, v.econ.log = [], [], []
    lean = len(codec.pack(v))
    v.records, v.cons.ledger, v.econ.log = held
    return {
        "snapshot_end_bytes": {"full": full, "without_records_and_ledgers": lean},
        "seed": seed, "hashseed": os.environ.get("PYTHONHASHSEED", "random"),
        "years": (END - START + 1) / 12, "secs": round(secs, 1), "secs_per_year": round(secs / 101, 3),
        "writer_secs": {k: round(x, 1) for k, x in w.secs.items()}, "counts": w.counts,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "people_ever": len(v.people), "population": pop, "records": len(v.records),
        "storage_bytes": {"segments": _size(main, "segments/*"), "index": _size(main, "index.sqlite"),
                          "snapshots": _size(main, "snapshots/*")},
        "snapshot_bytes": {u: m["bytes"] for u, m in st.manifest["snapshots"].items()},
        "probes": {str(u): h for u, h in hashes.items()},
        "person": {"id": pid, "name": p.name, "born": p.born, "died": p.died, "household": p.household,
                   "expected_events": expected},
        "deep": {"id": w.local[deep.id], "text": deep.text, "chain": depth(deep.id),
                 "roots": sorted(w.local.get(x, x) for x in v.trace(deep.id))} if deep else None,
        "injured": injured, "lord_house": lord,
    }


def checks(args) -> dict:
    out_dir, a = args
    root = Path(out_dir) / f"seed{a['seed']}"
    main = W.Store(root / "main")
    res: dict = {"hashseed": os.environ.get("PYTHONHASHSEED", "random")}

    # 1. restore the 1100 snapshot and continue: the same ledger and the same later snapshots
    t = time.perf_counter()
    rep, v = W.fork(main, root / "replay", FORK)
    W.run(rep, v, FORK, END, snapshot_first=False)
    res["replay_secs"] = round(time.perf_counter() - t, 1)
    segs_main = {y: s["lines"] for y, s in main.manifest["segments"].items() if int(y) >= FORK // 12}
    segs_rep = {y: s["lines"] for y, s in rep.manifest["segments"].items()}
    res["replay_same_ledger"] = segs_main == segs_rep
    res["replay_years_compared"] = len(segs_main)
    snaps_main = {u: m["sha256"] for u, m in main.manifest["snapshots"].items() if int(u) > FORK}
    snaps_rep = {u: m["sha256"] for u, m in rep.manifest["snapshots"].items()}
    res["replay_same_snapshots"] = snaps_main == snaps_rep and len(snaps_main) > 0

    # 2. load any month: nearest snapshot, then re-simulate to the month
    res["load"] = []
    for u, h in a["probes"].items():
        t = time.perf_counter()
        v = main.load(int(u))
        res["load"].append({"unit": int(u), "secs": round(time.perf_counter() - t, 2),
                            "same_state": codec.state_hash(v) == h})

    # 3. a random ordinary person, their household and a cause chain, from disk
    pid = a["person"]["id"]
    main.reset_stats()
    t = time.perf_counter()
    life = main.life(pid)
    res["life"] = {"name": a["person"]["name"], "secs": round(time.perf_counter() - t, 3), "read": main.stats(),
                   "total": main.totals(), "lines": len(life["items"]),
                   "events_found": sorted(x["id"] for x in life["items"] if x["t"] == "event"),
                   "spans": len(life["identity"]["spans"]), "children": len(life["children"])}
    res["life"]["all_events_found"] = set(a["person"]["expected_events"]) <= set(res["life"]["events_found"])
    res["life"]["expected"] = len(a["person"]["expected_events"])
    res["life"].pop("events_found")
    main.reset_stats()
    t = time.perf_counter()
    hh = main.household(a["person"]["household"])
    res["household"] = {"id": a["person"]["household"], "secs": round(time.perf_counter() - t, 3),
                        "members": len(hh["members"]), "lines": len(hh["items"]), "read": main.stats()}
    if a["deep"]:
        main.reset_stats()
        t = time.perf_counter()
        tr = main.trace(a["deep"]["id"])
        res["trace"] = {"secs": round(time.perf_counter() - t, 3), "chain": len(tr["chain"]),
                        "expected_chain": a["deep"]["chain"], "read": main.stats(),
                        "event_roots_same": sorted(r for r in tr["roots"]) == a["deep"]["roots"]}

    # 4. fork with one recorded input
    if a["injured"]:
        t = time.perf_counter()
        inp = [{"kind": "injure", "unit": FORK + 2, "person": a["injured"]}]
        br, v = W.fork(main, root / "fork", FORK, inputs=inp)
        W.run(br, v, FORK, END, snapshot_first=False)
        res_f = {"secs": round(time.perf_counter() - t, 1), "input": inp[0]}
        years = sorted(int(y) for y in br.manifest["segments"])
        res_f["branch_first_year"] = years[0]
        res_f["branch_bytes"] = _size(br.root, "segments/*") + _size(br.root, "snapshots/*") + _size(br.root, "index.sqlite")
        res_f["main_bytes"] = sum(a["storage_bytes"].values())
        q = "SELECT id FROM items WHERE unit >= ? AND unit < ? AND t='event'"
        diverged, shared, only = None, 0, 0
        for y in range(FORK // 12, END // 12 + 1):
            m_ids = {r[0] for r in main.db.execute(q, (y * 12, y * 12 + 12))}
            b_ids = {r[0] for r in br.db.execute(q, (y * 12, y * 12 + 12))}
            shared += len(m_ids & b_ids)
            only += len(b_ids - m_ids)
            if diverged is None and m_ids != b_ids:
                diverged = y
        res_f.update(first_year_different=diverged, events_same_id_as_parent=shared, events_new=only)
        br.reset_stats()
        L = br.life(a["injured"])
        pre_branch = sum(1 for x in L["items"] if x["unit"] < FORK)
        pre_main = sum(1 for x in main.life(a["injured"])["items"] if x["unit"] < FORK)
        res_f["injured_life_pre_fork_lines"] = [pre_branch, pre_main]
        res_f["injury_recorded"] = any("hurt in a fall" in (x.get("text") or "") for x in L["items"])
        res["fork"] = res_f

    # 5. a different model version is refused
    real = main.manifest["model"]
    main.manifest["model"] = {**real, "code": "0" * 16}
    try:
        main.load(FORK)
        res["other_model_refused"] = False
    except RuntimeError:
        res["other_model_refused"] = True
    main.manifest["model"] = real
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return res


def main(seeds=(1, 2, 3), out="build/store-w1"):
    out = str(Path(out).resolve())
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(len(seeds), os.cpu_count() or 1)) as pool:
        a = pool.map(straight, [(out, s) for s in seeds])
    with ctx.Pool(min(len(seeds), os.cpu_count() or 1)) as pool:
        b = pool.map(checks, [(out, x) for x in a])
    rows = []
    for x, y in zip(a, b):
        x = dict(x)
        x["person"] = {k: v for k, v in x["person"].items() if k != "expected_events"}
        rows.append({"run": x, "checks": y})
    Path(out, "w1.json").write_text(json.dumps(rows, indent=1, default=str))
    return rows
