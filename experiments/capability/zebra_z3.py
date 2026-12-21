#!/usr/bin/env python3
"""Proves the ZebraLogic checker exact, puzzle by puzzle, with the Z3 solver (offline; the runtime checker stays
stdlib-only so it runs in the bare sandbox).

For each puzzle: encode zebra_check.parse()'s constraints (one position variable per value, all different per
attribute, one constraint per clue) and ask Z3 for every solution. If every clue parsed and there is exactly ONE
solution, then a candidate grid that is a valid assignment and satisfies every parsed clue IS that solution: the
checker's "pass" is then a proof of correctness, not a heuristic. The comparison with the gold grid is a second,
independent confirmation of the parser and is done only here, never in the runtime path.

  python zebra_z3.py --items DIR [--pools eval dev] [--out zebra_proved_v1.json]
Writes ids and verdicts only (no puzzle text: the repository is public).
"""
import argparse
import json
from pathlib import Path

import z3

import zebra_check


def solve_all(pz, limit=3):
    """Up to `limit` solutions of the parsed constraints, as {(attr, value): house}."""
    s = z3.Solver()
    var = {(k, v): z3.Int(f"{k}|{v}") for k, vs in pz.attrs.items() for v in vs}
    for x in var.values():
        s.add(x >= 1, x <= pz.n)
    for k, vs in pz.attrs.items():
        s.add(z3.Distinct(*[var[(k, v)] for v in vs]))
    for kind, a, b, k in pz.clues:
        A, B = var[a], (var[b] if b else None)
        s.add({"at": lambda: A == k, "not_at": lambda: A != k, "next": lambda: z3.Or(A - B == 1, B - A == 1),
               "gap": lambda: z3.Or(A - B == k, B - A == k), "dleft": lambda: B - A == 1, "left": lambda: A < B,
               "diff": lambda: A != B, "same": lambda: A == B}[kind]())
    sols = []
    while len(sols) < limit and s.check() == z3.sat:
        m = s.model()
        sol = {key: m[x].as_long() for key, x in var.items()}
        sols.append(sol)
        s.add(z3.Or(*[x != sol[key] for key, x in var.items()]))
    return sols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--pools", nargs="+", default=["eval", "dev"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "zebra_proved_v1.json"))
    a = ap.parse_args()
    res, tally = {}, {}
    for pool in a.pools:
        for line in open(Path(a.items) / f"zebra.{pool}.jsonl"):
            it = json.loads(line)
            hdr, rows = it["solution"]["header"], it["solution"]["rows"]
            pz = zebra_check.parse(it["puzzle"], hdr)
            gold = {(k, r[j + 1]): int(r[0]) for r in rows for j, k in enumerate(hdr[1:])}
            if pz.unparsed:
                v = "unparsed_clues"
            else:
                sols = solve_all(pz)
                v = ("no_solution" if not sols else "multiple_solutions" if len(sols) > 1 else
                     "proved" if sols[0] == {key: gold.get(key) for key in sols[0]} else "unique_but_not_gold")
            res[f"{pool}/{it['id']}"] = v
            tally[(pool, v)] = tally.get((pool, v), 0) + 1
    Path(a.out).write_text(json.dumps({"version": 1, "verdicts": res}, indent=0, sort_keys=True))
    for (pool, v), n in sorted(tally.items()):
        print(f"{pool:5} {v:22} {n}")


if __name__ == "__main__":
    main()
