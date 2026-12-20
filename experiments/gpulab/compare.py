"""Pair benchmark results and apply the pre-registered gates (GATES in BENCHMARK_DESIGN.md).

python3 compare.py --cpu results/cpu.json [--gpu results/gpu_t4.json ...] [--pascal results/nnue_pascal.json]
                   [--search results/search_probe.json] [--tables results/poker_tables.json] --md out.md

Without a GPU file the GPU gates are listed as "not run". A GPU result is only compared with the
CPU result from the same host where one exists (fingerprints are printed side by side).
"""
from __future__ import annotations

import argparse
import json
import os

MEM_LIMIT_MIB = 4096          # leaves headroom on the GTX 1060's 6 GiB
SPEEDUP = 2.0                 # "earns its keep": best GPU e2e >= 2x best CPU e2e, same host
# Gate C classes (user 22:24Z): interactive / offline bulk / large-scale self-play, by batch size
CLASSES = (("interactive", 1, 32), ("offline bulk", 64, 4096), ("large-scale self-play", 8192, 1 << 30))


def batch_class(b):
    return next(c for c, lo, hi in CLASSES if lo <= b <= hi)


def gates_abc(label, rows, cpu_ref, cpu_note, mism_total, mism_detail, L, gates):
    """Gate A (numerical), B (end-to-end speedup S = T_CPU / T_GPU over the whole workload), C (scaling).
    rows: {batch: gpu e2e items/s}; cpu_ref: items/s (constant) or {batch: items/s}."""
    gates.append((f"A numerical {label}", "INCOMPLETE" if mism_total is None else "PASS" if mism_total == 0 else "FAIL",
                  mism_detail))
    ref = (lambda b: cpu_ref.get(b)) if isinstance(cpu_ref, dict) else (lambda b: cpu_ref)
    L.append(f"### {label}: end-to-end speedup S = T_CPU / T_GPU per batch (CPU = {cpu_note})\n")
    L.append("| batch | class | GPU e2e items/s | CPU items/s | S |")
    L.append("|---:|---|---:|---:|---:|")
    S = {}
    for b in sorted(rows):
        c = ref(b)
        if not c:
            continue
        S[b] = rows[b] / c
        L.append(f"| {b} | {batch_class(b)} | {rows[b]:,.0f} | {c:,.0f} | {S[b]:.2f} |")
    if not S:
        gates.append((f"B speedup {label}", "NOT RUN", "no paired CPU reference"))
        return S
    cross = next((b for b in sorted(S) if all(S[x] >= 1 for x in S if x >= b)), None)
    bb = max(S, key=S.get)
    L.append(f"\nCrossover batch (S >= 1 from here up): {cross if cross else 'none: the GPU never overtakes the CPU'}; "
             f"best S {S[bb]:.2f} at batch {bb}.\n")
    gates.append((f"B speedup {label}", "PASS" if S[bb] >= 1 else "FAIL",
                  f"best S {S[bb]:.2f} @ {bb}; crossover {cross}; vs {cpu_note}"))
    present = sorted({batch_class(b) for b in S})
    per = "; ".join(f"{c}: best S {max(S[b] for b in S if batch_class(b) == c):.2f}" for c in present)
    gates.append((f"C scaling {label}", "PASS" if len(S) >= 3 and len(present) >= 2 else "FAIL",
                  f"{len(S)} batch sizes, {len(present)} classes ({per})"))
    return S


def load(p):
    """A result file, or None if absent or unreadable (a crashed GPU run leaves an empty file)."""
    if not p:
        return None
    try:
        return json.load(open(p))
    except (OSError, ValueError) as e:
        print(f"note: {p} unreadable ({e.__class__.__name__}); treated as not run")
        return None


def runs(res):
    return {r["workload"]: r for r in res["runs"]} if res else {}


def best(sweep, key="e2e_items_per_s", max_batch=None):
    rows = [x for x in sweep if max_batch is None or x["batch"] <= max_batch]
    return max(rows, key=lambda x: x[key]) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--gpu", nargs="*", default=[])
    ap.add_argument("--pascal", help="nnue_pascal JSON (no-CUDA GTX 1060 kernel), real-search set")
    ap.add_argument("--pascal-edge", help="nnue_pascal JSON on the Gate A edge net + positions")
    ap.add_argument("--pascal-label", default="GTX 1060", help="GPU name for the no-CUDA kernel results")
    ap.add_argument("--packed", nargs="*", default=[], help="nnue_pascal_<variant>_<plain|packed>.json files")
    ap.add_argument("--monitor", help="nvidia-smi CSV log from run_laptop.sh")
    ap.add_argument("--status", help="STATUS file from run_laptop.sh (COMPLETED / ABORTED / REFUSED)")
    ap.add_argument("--search", help="chess_search_probe.py JSON")
    ap.add_argument("--tables", help="poker_table_baseline.py JSON")
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    cpu = load(a.cpu)
    gpus, missing = [], []
    for p in a.gpu:
        g = load(p)
        # a GPU file that is missing, empty or not a benchmark result is reported as NOT RUN, by file name
        if isinstance(g, dict) and isinstance(g.get("fingerprint"), dict) and isinstance(g.get("runs"), list):
            gpus.append(g)
        else:
            missing.append(p)
    L, gates = [], []
    fp = cpu["fingerprint"]
    L.append(f"# Paired benchmark: chess NNUE + poker\n")
    L.append(f"CPU: {fp['cpu']}, {fp['torch_threads']} threads, torch {fp['torch']}")
    for g in gpus:
        f = g["fingerprint"]
        L.append(f"GPU: {f.get('gpu')} (sm {f.get('gpu_capability')}), torch {f['torch']} CUDA {f.get('cuda_runtime')}; host CPU {f['cpu']}")
    for p in missing:
        L.append(f"GPU result `{p}`: NOT RUN (file missing, empty or unreadable)")
        gates.append((f"GPU run {p}", "NOT RUN", "result file missing, empty or unreadable; no GPU gate evaluated for it"))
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
                if not s:
                    continue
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
    pas = load(a.pascal)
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
        if pas:
            srcs.append((f"{a.pascal_label} no-CUDA kernel", {x["batch"]: x for x in pas["batches"]}))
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
    pas, pe = load(a.pascal), load(a.pascal_edge)
    if a.status:
        L.append("## " + a.pascal_label + " run status\n\n`" + open(a.status).read().strip() + "`\n")
    if a.monitor:
        try:
            rows_m = [l.split(",") for l in open(a.monitor) if l.strip()]
            tc = [float(r[1]) for r in rows_m]; ut = [float(r[2].strip().rstrip(" %")) for r in rows_m]
            L.append(f"GPU monitor: {len(rows_m)} samples, temperature max {max(tc):.0f} C, utilisation mean {sum(ut) / len(ut):.0f}% "
                     f"max {max(ut):.0f}%.\n")
        except Exception as e:  # monitor is informational
            L.append(f"GPU monitor unreadable: {e}\n")
    if a.pascal and not pas:
        gates.append((f"A/B/C {a.pascal_label} no-CUDA chess NNUE", "NOT RUN", "the GPU run produced no result (see run.log)"))
    if pas:
        L.append(f"## Chess NNUE on the {a.pascal_label} (no-CUDA kernel)\n")
        L.append(f"Dispatch round trip {pas['dispatch_round_trip_us']} us, read bandwidth {pas['read_bandwidth_gb_s']} GB/s, "
                 f"weights upload {pas['weights_upload_s']} s.\n")
        L.append("| batch | h2d us | launch+wait us | d2h us | d2h memcpy us | e2e us | kernel us (est) | e2e pos/s | "
                 "BAR1 d2h us | BAR1 e2e pos/s | resident pos/s | mismatches |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for x in pas["batches"]:
            g = lambda k: f"{x[k]:,}" if isinstance(x.get(k), (int, float)) else "-"
            L.append(f"| {x['batch']} | {g('h2d_us')} | {g('launch_wait_us')} | {g('d2h_us')} | {g('d2h_memcpy_us')} | "
                     f"{g('e2e_us_per_call')} | {g('kernel_us_est')} | {g('e2e_items_per_s')} | {g('bar1_d2h_us')} | "
                     f"{g('bar1_e2e_items_per_s')} | {g('resident_items_per_s')} | {x.get('mismatches', '-')} |")
        L.append("")
        mt = pas["mismatches_vs_expected"] + sum(x.get("mismatches", 0) for x in pas["batches"])
        det = (f"real-search set: {pas['mismatches_vs_expected']} / {pas['positions']} positions, "
               f"{sum(x.get('outputs_checked', 0) for x in pas['batches']):,} sweep outputs, "
               f"{pas.get('batches_with_mismatches', '?')} batch sizes with mismatches")
        if pe:
            mt += pe["mismatches_vs_expected"] + sum(x.get("mismatches", 0) for x in pe["batches"])
            det += (f"; edge set: {pe['mismatches_vs_expected']} / {pe['positions']} positions, "
                    f"{sum(x.get('outputs_checked', 0) for x in pe['batches']):,} sweep outputs, "
                    f"{pe.get('batches_with_mismatches', '?')} batch sizes with mismatches")
        else:
            det += "; edge set NOT RUN (Gate A needs it)"
            mt = mt if mt else None          # mismatches on the real set still FAIL; otherwise incomplete
        sp = load(a.search)
        rows = {x["batch"]: x["e2e_items_per_s"] for x in pas["batches"]}
        if sp:
            ns = sp["small_net_only"]["timed"]["eval_ns_per_call"]
            sf_ref = 1e9 / ns * 4
            sf_note = f"Stockfish 18 small-net eval {ns} ns x 4 cores (incremental; generous to the CPU)"
            gates_abc(f"{a.pascal_label} no-CUDA chess NNUE", rows, sf_ref, sf_note, mt, det, L, gates)
            ro = {x["batch"]: x["overlap_e2e_items_per_s"] for x in pas["batches"] if x.get("overlap_e2e_items_per_s")}
            if ro:
                gates_abc(f"{a.pascal_label} no-CUDA chess NNUE, overlapped stream (upload/readback alongside the kernel)",
                          ro, sf_ref, sf_note, mt, det, L, gates)
            rb = {x["batch"]: x["bar1_e2e_items_per_s"] for x in pas["batches"] if x.get("bar1_e2e_items_per_s")}
            if rb:
                gates_abc(f"{a.pascal_label} no-CUDA chess NNUE, outputs read through BAR1", rb, sf_ref, sf_note,
                          mt, det, L, gates)
            rr = {x["batch"]: x["resident_items_per_s"] for x in pas["batches"]}
            L.append(f"Ceiling if transfers were free (resident, NOT a Gate B result): best "
                     f"{max(rr.values()):,.0f} pos/s = {max(rr.values()) / sf_ref:.2f}x the CPU reference.\n")
            tc = next((n for n in cr if n.startswith("chess_nnue_nn")), None)
            if tc:
                tw = {x["batch"]: x["e2e_items_per_s"] for x in cr[tc]["variants"]["exact"]["sweep"]}
                gates_abc(f"{a.pascal_label} no-CUDA chess NNUE vs torch CPU", rows, tw, "torch CPU batched exact path, same batch",
                          mt, det, L, gates)
    pk = {}
    for p in a.packed:
        b = os.path.basename(p)[:-len(".json")].split("_", 2)[2]     # nnue_<pascal|t4>_<variant>_<mode>.json
        v, mode = b.rsplit("_", 1)
        pk.setdefault(v, {})[mode] = load(p)
    if pk:
        meta = load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sets", "packed_sets.json")) or {}
        L.append(f"## Packed feature-transformer rows on the {a.pascal_label} (k_nnue_eval_pk vs k_nnue_eval, same values)\n")
        L.append("| variant | formats | FT bytes/row (mean) | batch | plain e2e pos/s | packed e2e pos/s | plain resident | "
                 "packed resident | packed/plain resident | mismatches plain/packed |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for v in sorted(pk):
            pl, pa = pk[v].get("plain"), pk[v].get("packed")
            m = meta.get(v, {})
            fb = m.get("ft_row_bytes", {}).get("mean_bytes_per_row")
            for label, r in (("plain", pl), ("packed", pa)):
                if r is None:
                    gates.append((f"A numerical packed {v} ({label})", "NOT RUN", "no result"))
                else:
                    mt = r["mismatches_vs_expected"] + sum(x.get("mismatches", 0) for x in r["batches"])
                    gates.append((f"A numerical packed {v} ({label})", "PASS" if mt == 0 else "FAIL",
                                  f"{r['mismatches_vs_expected']}/{r['positions']} positions + sweep; Stockfish outputs"))
            if not (pl and pa):
                continue
            bp = {x["batch"]: x for x in pl["batches"]}
            for x in pa["batches"]:
                y = bp.get(x["batch"])
                if not y:
                    continue
                L.append(f"| {v} | {m.get('formats', '')} | {fb if fb is None else round(fb, 1)} | {x['batch']} | "
                         f"{y['e2e_items_per_s']:,} | {x['e2e_items_per_s']:,} | {y['resident_items_per_s']:,} | "
                         f"{x['resident_items_per_s']:,} | {x['resident_items_per_s'] / y['resident_items_per_s']:.2f} | "
                         f"{y.get('mismatches', '-')}/{x.get('mismatches', '-')} |")
        L.append("")
    for g in gpus:
        gname = g["fingerprint"].get("gpu")
        gr_all = runs(g)
        for name, r in cr.items():
            gr = gr_all.get(name)
            if not gr:
                continue
            nat, nat_note = native_cpu(name, r)
            for v, rec in gr["variants"].items():
                if v not in ("exact", "fp32"):
                    continue
                rows = {x["batch"]: x["e2e_items_per_s"] for x in rec["sweep"]}
                c = rec["correctness"]
                det = f"{c.get('mismatches', 0)} mismatches; " + c.get("check", "")
                if nat:
                    gates_abc(f"{gname} {name}/{v} vs native CPU", rows, nat, nat_note,
                              0 if c["pass"] else 1, det, L, gates)
                if v in r["variants"]:
                    tw = {x["batch"]: x["e2e_items_per_s"] for x in r["variants"][v]["sweep"]}
                    gates_abc(f"{gname} {name}/{v} vs torch CPU", rows, tw, "torch CPU, same batch",
                              0 if c["pass"] else 1, det, L, gates)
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
