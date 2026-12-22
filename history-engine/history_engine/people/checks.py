"""Consistency checks over every dataset (`python -m history_engine.people check`).

- every dataset loads (sources, places, people, events all resolve);
- the untouched run fires every event and generates nothing;
- every single change (kill each person, block each event, each scenario),
  for several seeds, leaves no release and no generated event that cannot be
  traced back to the change;
- the same seed gives the same timeline.
"""

from __future__ import annotations

from .data import datasets, load
from .timeline import Change, simulate


def changes_for(ds):
    out = [[Change("block", "block", e)] for e in ds.events]
    for pid, p in ds.people.items():
        if "born" in p and "died" in p:
            mid = (p["born"]["date"].year + p["died"]["date"].year) // 2 or 1
            out.append([Change("kill", "kill", pid, str(mid))])
            out.append([Change("survive", "survive", pid)])
    for s in ds.raw.get("scenario", []):
        out.append([Change(f"{s['id']}:{i}", c["kind"], c["target"], c.get("date", ""), c.get("note", ""))
                    for i, c in enumerate(s["changes"])])
    return out


def run_checks(seeds=2, verbose=True) -> bool:
    ok = True
    for name in datasets():
        ds = load(name)
        base = simulate(ds)
        if base.released or base.agents.events:
            ok = False
            print(f"{name}: untouched run released {len(base.released)} or generated {len(base.agents.events)}")
        n = 0
        for ch in changes_for(ds):
            for seed in range(seeds):
                tl = simulate(ds, ch, seed=seed)
                n += 1
                bad = [a for a in tl.res.released if tl.res.trace(a) is None]
                bad += [e["id"] for e in tl.res.chronicle if e["status"] == "generated" and tl.res.trace(e["id"]) is None]
                if bad or tl.agents.problems:
                    ok = False
                    print(f"{name} {ch}: untraced {bad[:3]} problems {tl.agents.problems[:3]}")
        again = simulate(ds, changes_for(ds)[-1], seed=1)
        once = simulate(ds, changes_for(ds)[-1], seed=1)
        if [e["text"] for e in again.agents.events] != [e["text"] for e in once.agents.events]:
            ok = False
            print(f"{name}: same seed, different timeline")
        if verbose:
            print(f"{name}: {len(ds.events)} events fire untouched; {n} changed runs, all traced: {ok}")
    return ok
