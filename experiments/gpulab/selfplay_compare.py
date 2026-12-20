#!/usr/bin/env python3
"""Self-play (R3) gates: GPU self-play vs CPU self-play on the same games.

Gate A: every GPU run's record_hash equals the CPU run's for the same (games, steps, seed), and the
         in-run CPU re-checks of GPU batches (SP_VERIFY) found 0 mismatches.
Gate B: S = GPU positions/s / CPU positions/s, end to end (move generation, features, upload,
         evaluation, readback, move choice all inside the timing), per game count.
Gate C: classes by mean batch (interactive <= 32 positions, bulk 64-4096, self-play >= 8192).
usage: selfplay_compare.py --cpu cpu.jsonl --gpu gpu.jsonl [--gpu more.jsonl] [--md out.md]
A missing or empty GPU file is reported NOT RUN, never as a failure of the gates.
"""
import argparse, json, os, sys


def rows(path):
    out = []
    if not path or not os.path.exists(path):
        return out
    for line in open(path):
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def cls(batch):
    return "interactive" if batch <= 32 else ("bulk" if batch <= 4096 else "self-play")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--gpu", action="append", default=[])
    ap.add_argument("--label", default="GPU")
    ap.add_argument("--md")
    a = ap.parse_args()
    cpu = {}
    for d in rows(a.cpu):          # best CPU configuration per game count (most threads wins ties)
        k = (d["games"], d["steps"], d["seed"])
        if k not in cpu or d["positions_per_s"] > cpu[k]["positions_per_s"]:
            cpu[k] = d
    L = [f"## Self-play (R3): {a.label} vs CPU, end to end", ""]
    summary = {"label": a.label, "runs": []}
    any_gpu = False
    for f in a.gpu:
        g = rows(f)
        if not g:
            L += [f"- `{os.path.basename(f)}`: NOT RUN (missing or empty)", ""]
            continue
        any_gpu = True
        L += [f"`{os.path.basename(f)}`", "",
              "| games | cohorts | gen thr | mean batch | class | GPU pos/s | CPU pos/s | S | step ms p50 / p90 | hash | verify |",
              "|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|"]
        for d in g:
            k = (d["games"], d["steps"], d["seed"]); c = cpu.get(k)
            S = d["positions_per_s"] / c["positions_per_s"] if c else None
            hash_ok = (c is not None and c["record_hash"] == d["record_hash"])
            ver = f'{d["verify_mismatches"]}/{d["verify_batches"]} b'
            r = dict(games=d["games"], cohorts=d["cohorts"], mean_batch=d["mean_batch"], cls=cls(d["mean_batch"]),
                     gpu=d["positions_per_s"], cpu=c and c["positions_per_s"], S=S,
                     hash="match" if hash_ok else ("no CPU ref" if c is None else "MISMATCH"),
                     verify_mismatches=d["verify_mismatches"], file=os.path.basename(f))
            summary["runs"].append(r)
            L.append(f'| {d["games"]} | {d["cohorts"]} | {d["gen_threads"]} | {d["mean_batch"]:.0f} | {r["cls"]} | '
                     f'{d["positions_per_s"]:,.0f} | {c["positions_per_s"]:,.0f} | {S:.2f} | ' if c else
                     f'| {d["games"]} | {d["cohorts"]} | {d["gen_threads"]} | {d["mean_batch"]:.0f} | {r["cls"]} | '
                     f'{d["positions_per_s"]:,.0f} | - | - | ')
            L[-1] += f'{d["step_ms_median"]:.2f} / {d["step_ms_p90"]:.2f} | {r["hash"]} | {ver} |'
        L.append("")
    runs = summary["runs"]
    if not any_gpu:
        gA = gB = "NOT RUN"
    else:
        bad = [r for r in runs if r["hash"] != "match" or r["verify_mismatches"]]
        gA = "PASS" if not bad else f"FAIL ({len(bad)} runs)"
        best = max((r for r in runs if r["S"]), key=lambda r: r["S"], default=None)
        gB = "NOT RUN" if not best else (f'{"PASS" if best["S"] >= 1 else "FAIL"} (best S {best["S"]:.2f} at '
                                         f'{best["games"]} games, cohorts {best["cohorts"]}, mean batch {best["mean_batch"]:.0f})')
        classes = sorted({r["cls"] for r in runs})
        summary["classes"] = classes
    summary.update(gate_a=gA, gate_b=gB)
    L += [f"- Gate A (records identical to CPU, in-run re-checks 0 mismatches): **{gA}**",
          f"- Gate B (S >= 1 end to end, best configuration): **{gB}**",
          f"- Gate C classes covered: {', '.join(summary.get('classes', [])) or 'none'}", ""]
    md = "\n".join(L)
    if a.md:
        open(a.md, "w").write(md + "\n")
    print(md)
    print(json.dumps(summary), file=sys.stderr)


if __name__ == "__main__":
    main()
