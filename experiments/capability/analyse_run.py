#!/usr/bin/env python3
"""Stage 0 breakdown from a run dir's graded_<arm>.jsonl files (no reply text needed; CPU only, seconds).

  python3 analyse_run.py runs/<RUN> [--ref K0]

Per task and arm: accuracy, how wrong answers split into truncated (hit max_tokens), unparsed but finished,
and answered-but-wrong; accuracy on items that finished (what the arm does when the budget is not the limit);
paired gains/losses against the reference arm, also restricted to items both arms finished; token percentiles.
"""
import argparse
import json
from pathlib import Path


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref", default="K0")
    a = ap.parse_args()
    run = Path(a.run)
    arms = {f.stem[7:]: [json.loads(x) for x in open(f)] for f in sorted(run.glob("graded_*.jsonl"))}
    arms = {k: [r for r in v if r["sample"] == 0] for k, v in arms.items()}
    order = sorted(arms, key=lambda x: (x != a.ref, x))
    tasks = list(dict.fromkeys(r["task"] for v in arms.values() for r in v))
    print("## Where the wrong answers come from (counts per task)\n")
    print("| task | arm | n | correct | wrong: truncated | wrong: finished, unparsed | wrong: answered | acc | acc on finished | tokens p50/p90 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in tasks:
        for arm in order:
            rs = [r for r in arms[arm] if r["task"] == t]
            if not rs:
                continue
            ok = sum(r["ok"] for r in rs)
            trunc = sum(not r["ok"] and r["finish"] == "length" for r in rs)
            unp = sum(not r["ok"] and r["finish"] != "length" and not r.get("parsed") for r in rs)
            wrong = len(rs) - ok - trunc - unp
            fin = [r for r in rs if r["finish"] != "length"]
            facc = 100 * sum(r["ok"] for r in fin) / len(fin) if fin else float("nan")
            toks = [r["completion_tokens"] for r in rs]
            print(f"| {t} | {arm} | {len(rs)} | {ok} | {trunc} | {unp} | {wrong} | {100 * ok / len(rs):.1f} | "
                  f"{facc:.1f} (n={len(fin)}) | {pct(toks, .5)}/{pct(toks, .9)} |")
    if a.ref in arms:
        ref = {(r["task"], r["id"]): r for r in arms[a.ref]}
        print(f"\n## Paired against {a.ref}: items gained / lost (all items; items both finished)\n")
        print("| task | " + " | ".join(o for o in order[1:]) + " |")
        print("|---|" + "---|" * (len(order) - 1))
        for t in tasks:
            cells = []
            for arm in order[1:]:
                g = l = gf = lf = 0
                for r in arms[arm]:
                    b = ref.get((r["task"], r["id"]))
                    if r["task"] != t or not b:
                        continue
                    g += r["ok"] and not b["ok"]
                    l += b["ok"] and not r["ok"]
                    if r["finish"] != "length" and b["finish"] != "length":
                        gf += r["ok"] and not b["ok"]
                        lf += b["ok"] and not r["ok"]
                cells.append(f"+{g}/−{l} (finished: +{gf}/−{lf})")
            print(f"| {t} | " + " | ".join(cells) + " |")
    for arm in order:
        z = [r for r in arms[arm] if r["task"] == "zebra"]
        if z and "cell_acc" in z[0]:
            print(f"\nzebra {arm}: mean cell accuracy {100 * sum(r['cell_acc'] for r in z) / len(z):.1f}%")
        ie = [r for r in arms[arm] if r["task"] == "ifeval"]
        if ie and "inst_n" in ie[0]:
            print(f"ifeval {arm}: loose {100 * sum(r['loose_ok'] for r in ie) / len(ie):.1f}%, instruction-level "
                  f"{100 * sum(r['inst_ok'] for r in ie) / max(1, sum(r['inst_n'] for r in ie)):.1f}%")


if __name__ == "__main__":
    main()
