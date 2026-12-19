"""Pair benchmark results and apply the pre-registered gates (GATES in BENCHMARK_DESIGN.md).

python3 compare.py --cpu results/cpu.json [--gpu results/gpu_t4.json ...] [--pascal results/nnue_pascal.json]
                   [--search results/search_probe.json] [--tables results/poker_tables.json] --md out.md

Without a GPU file the GPU gates are listed as "not run". A GPU result is only compared with the
CPU result from the same host where one exists (fingerprints are printed side by side).
"""
from __future__ import annotations

import argparse
import json

MEM_LIMIT_MIB = 4096          # leaves headroom on the GTX 1060's 6 GiB
SPEEDUP = 2.0                 # "earns its keep": best GPU e2e >= 2x best CPU e2e, same host


def load(p):
    return json.load(open(p)) if p else None


def runs(res):
    return {r["workload"]: r for r in res["runs"]} if res else {}


def best(sweep, key="e2e_items_per_s", max_batch=None):
    rows = [x for x in sweep if max_batch is None or x["batch"] <= max_batch]
    return max(rows, key=lambda x: x[key]) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--gpu", nargs="*", default=[])
    ap.add_argument("--pascal", help="nnue_pascal JSON (no-CUDA GTX 1060 kernel)")
    ap.add_argument("--search", help="chess_search_probe.py JSON")
    ap.add_argument("--tables", help="poker_table_baseline.py JSON")
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    cpu = load(a.cpu)
    gpus = [load(p) for p in a.gpu]
    L, gates = [], []
    fp = cpu["fingerprint"]
    L.append(f"# Paired benchmark: chess NNUE + poker\n")
    L.append(f"CPU: {fp['cpu']}, {fp['torch_threads']} threads, torch {fp['torch']}")
    for g in gpus:
        f = g["fingerprint"]
        L.append(f"GPU: {f.get('gpu')} (sm {f.get('gpu_capability')}), torch {f['torch']} CUDA {f.get('cuda_runtime')}; host CPU {f['cpu']}")
    L.append("")
    cr = runs(cpu)
    thr = fp["torch_threads"]
    sp0 = load(a.search)

    def native_cpu(name, r):
        """The best non-torch CPU implementation the labs already use, scaled to all threads
        (perfect scaling assumed: generous to the CPU)."""
        if name.startswith("chess_nnue_nn") and sp0:
            ns = sp0["small_net_only"]["timed"]["eval_ns_per_call"]
            return 1e9 / ns * thr, f"Stockfish 18 incremental small-net eval {ns} ns x {thr} threads"
        if name.startswith("poker_equity"):
            dc = next((x.get("decision_cost_cpu") for x in cpu["runs"] if x.get("decision_cost_cpu")), None)
            if dc:
                return 1e6 / dc["equity_us_per_decision"] * thr, f"lab equity() {dc['equity_us_per_decision']} us x {thr} threads"
        if name.startswith("poker_hand_eval"):
            c = r["variants"]["exact"]["correctness"]
            return c["items"] / c["reference_seconds"] * thr, f"lab phevaluator ev() via Python x {thr} threads"
        return None, None
    for name, r in cr.items():
        L.append(f"## {name}\n")
        d = r["describe"]
        L.append("`" + json.dumps({k: v for k, v in d.items() if k not in ("exact_bounds",)}) + "`\n")
        for v, rec in r["variants"].items():
            c = rec["correctness"]
            ok = "PASS" if c["pass"] else "FAIL"
            gates.append((f"G0 correctness CPU {name}/{v}", ok, c.get("check", "")))
            L.append(f"**{v}** correctness {ok}: " + ", ".join(f"{k} {c[k]}" for k in c
                                                            if k not in ("check", "pass", "output_hash", "reference_hash")))
            L.append("")
            L.append("| batch | CPU e2e items/s | CPU us/call |" + "".join(f" {g['fingerprint'].get('gpu')} e2e items/s | us/call | peak MiB |" for g in gpus))
            L.append("|---:|---:|---:|" + "---:|---:|---:|" * len(gpus))
            gsw = []
            for g in gpus:
                gr = runs(g).get(name)
                gsw.append({x["batch"]: x for x in gr["variants"][v]["sweep"]} if gr and v in gr["variants"] else {})
            for x in rec["sweep"]:
                row = f"| {x['batch']} | {x['e2e_items_per_s']:,} | {x['e2e_us_per_call']} |"
                for s in gsw:
                    y = s.get(x["batch"])
                    row += f" {y['e2e_items_per_s']:,} | {y['e2e_us_per_call']} | {y['device_peak_mib']} |" if y else " - | - | - |"
                L.append(row)
            L.append("")
            bc = best(rec["sweep"])
            nat, nat_note = native_cpu(name, r)
            if nat:
                L.append(f"Native CPU reference: {nat:,.0f} items/s ({nat_note}); best torch CPU {bc['e2e_items_per_s']:,} items/s.\n")
            for g, s in zip(gpus, gsw):
                gr = runs(g)[name]["variants"][v]
                gname = g["fingerprint"].get("gpu")
                gc = gr["correctness"]
                gates.append((f"G0 correctness {gname} {name}/{v}", "PASS" if gc["pass"] else "FAIL", gc.get("check", "")))
                if v in ("exact",):
                    same = gc["output_hash"] == rec["correctness"]["output_hash"]
                    gates.append((f"G1 cross-device identical {gname} {name}/{v}", "PASS" if same else "FAIL",
                                  f"{gc['output_hash']} vs {rec['correctness']['output_hash']}"))
                bg = best(list(s.values()))
                ratio = bg["e2e_items_per_s"] / bc["e2e_items_per_s"]
                even = next((b for b in sorted(s) if s[b]["e2e_items_per_s"] >= bc["e2e_items_per_s"]), None)
                gates.append((f"G2 throughput {gname} {name}/{v}", "PASS" if ratio >= SPEEDUP else "FAIL",
                              f"best GPU {bg['e2e_items_per_s']:,}/s @ {bg['batch']} vs best CPU {bc['e2e_items_per_s']:,}/s "
                              f"@ {bc['batch']} = {ratio:.2f}x; break-even batch {even}"))
                if nat:
                    rn = bg["e2e_items_per_s"] / nat
                    gates.append((f"G2n vs native CPU {gname} {name}/{v}", "PASS" if rn >= SPEEDUP else "FAIL",
                                  f"{rn:.2f}x vs {nat_note}"))
                peak = max(y["device_peak_mib"] for y in s.values())
                gates.append((f"G4 memory {gname} {name}/{v}", "PASS" if peak <= MEM_LIMIT_MIB else "FAIL",
                              f"peak {peak} MiB (limit {MEM_LIMIT_MIB})"))
            if not gpus:
                gates.append((f"G1/G2/G4 {name}/{v}", "NOT RUN", "no GPU result yet"))
        extra = {k: r[k] for k in ("golden", "decision_cost_cpu") if r.get(k)}
        if extra:
            L.append("`" + json.dumps(extra) + "`\n")
    if cpu.get("stockfish_anchor"):
        L.append("## Stockfish 18 anchor (bench, depth 13)\n\n`" + json.dumps(cpu["stockfish_anchor"]) + "`\n")
    if a.search:
        sp = load(a.search)
        L.append("## Chess: evaluation inside real search (patched Stockfish 18, 1 thread)\n")
        L.append("| engine | nodes/s | eval calls/node | ns per eval | eval share of search |")
        L.append("|---|---:|---:|---:|---:|")
        for k in ("default_nets", "small_net_only"):
            t = sp[k]["timed"]
            L.append(f"| {k} | {sp[k]['plain']['nps']:,} | {t['eval_calls'] / t['nodes']:.2f} | {t['eval_ns_per_call']} | "
                     f"{t['eval_share_of_search']:.0%} |")
        L.append("")
        t = sp["small_net_only"]["timed"]
        rest_ns = (t["search_ms"] / 1e3 / t["nodes"] - t["eval_s"] / t["nodes"]) * 1e9
        L.append(f"Bound: with evaluation free, small-net search could reach at most "
                 f"{1e9 / rest_ns:,.0f} nodes/s ({(t['search_ms'] / 1e3 / t['nodes']) * 1e9 / rest_ns:.2f}x).\n")
        srcs = [("CPU torch", {x['batch']: x for x in cr[next(n for n in cr if n.startswith('chess_nnue_nn'))]['variants']['exact']['sweep']})]
        for g in gpus:
            gr = runs(g).get(next(n for n in cr if n.startswith("chess_nnue_nn")))
            if gr:
                srcs.append((g["fingerprint"].get("gpu") + " torch", {x["batch"]: x for x in gr["variants"]["exact"]["sweep"]}))
        pas = load(a.pascal)
        if pas:
            srcs.append(("GTX 1060 no-CUDA kernel", {x["batch"]: x for x in pas["batches"]}))
            gates.append(("G0 correctness no-CUDA kernel vs Stockfish outputs", "PASS" if pas["mismatches_vs_expected"] == 0 else "FAIL",
                          f"{pas['mismatches_vs_expected']} mismatches over {pas['positions']} positions"))
        L.append("Best-case search speed if every evaluation went to this backend in batches of b "
                 "(alpha-beta cannot actually batch without losing pruning, so this is an upper bound):\n")
        L.append("| backend | " + " | ".join(f"b={b}" for b in (1, 8, 32, 128, 512)) + " |")
        L.append("|---|" + "---:|" * 5)
        evals_per_node = t["eval_calls"] / t["nodes"]
        cpu_nps = t["nodes"] / (t["search_ms"] / 1e3)
        for label, sw in srcs:
            cells, ok_any = [], False
            for b in (1, 8, 32, 128, 512):
                x = sw.get(b)
                if not x:
                    cells.append("-"); continue
                us = x["e2e_us_per_call"] / b
                nps = 1e9 / (rest_ns + evals_per_node * us * 1e3)
                ok_any |= nps > cpu_nps
                cells.append(f"{nps:,.0f} ({us * 1e3:,.0f} ns/pos)")
            L.append(f"| {label} | " + " | ".join(cells) + " |")
            if label != "CPU torch":
                gates.append((f"G3 in-search {label}", "PASS" if ok_any else "FAIL",
                              f"best-case nodes/s above Stockfish's own {cpu_nps:,.0f} at some b <= 512"))
        L.append("")
    if a.tables:
        tb = load(a.tables)
        L.append("## Poker: table simulation (lab simulator, PokerKit)\n")
        L.append("| lineup | workers | hands/s | decisions/s |")
        L.append("|---|---:|---:|---:|")
        for x in tb["rows"]:
            L.append(f"| {x['lineup']} | {x['workers']} | {x['hands_per_s']} | {x['decisions_per_s']} |")
        L.append("\nWhere one table's time goes (neural lineup, 1 worker): `" + json.dumps(tb["profile_neural_x6_one_worker"]) + "`\n")
    L.append("## Gates\n")
    L.append("| gate | result | detail |")
    L.append("|---|---|---|")
    for g, r, d in gates:
        L.append(f"| {g} | {r} | {d} |")
    open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(f"{r:8s} {g}" for g, r, _ in gates))


if __name__ == "__main__":
    main()
