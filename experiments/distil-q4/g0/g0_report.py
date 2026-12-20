#!/usr/bin/env python3
"""G0 report: teacher headroom over the Bonsai students on the frozen core, plus 2-bit teacher fidelity.

python3 g0_report.py <g0 output dir>   (reads core/summary.json, think/summary.json, fidelity/fidelity.json, loads.txt)
Gate (PLAN.md section 5): continue with the 4B student only if Qwen4 (T-iq2) beats Bonsai-2-4B (K4) on the core
macro average by >= 5 points AND the paired 95% CI on maths+code excludes 0; otherwise stop or move to the 9B shape.
"""
import json
import sys
from pathlib import Path

GATE_PTS = 5.0
REASONING = ("gsm8k", "math500", "mbppplus")


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def paired(d, a, b, reps=2000):
    """Per-task and macro paired difference a - b over items both arms answered (sample 0), bootstrap 95% CI."""
    import random
    fa, fb = d / f"graded_{a}.jsonl", d / f"graded_{b}.jsonl"
    if not (fa.exists() and fb.exists()):
        return None
    ra = {(r["task"], r["id"]): float(r["ok"]) for r in map(json.loads, open(fa)) if r["sample"] == 0}
    rb = {(r["task"], r["id"]): float(r["ok"]) for r in map(json.loads, open(fb)) if r["sample"] == 0}
    res = {}
    for t in sorted({k[0] for k in ra} | {"macro"}):
        keys = [k for k in ra if k in rb and (t == "macro" or k[0] == t)]
        if not keys:
            continue
        if t == "macro":   # mean of per-task means, as summary.json's macro_acc
            tl = sorted({k[0] for k in keys})
            per = {x: [ra[k] - rb[k] for k in keys if k[0] == x] for x in tl}
            m = sum(sum(v) / len(v) for v in per.values()) / len(per)
            rng, bs = random.Random(0), []
            for _ in range(reps):
                bs.append(sum(sum(rng.choice(v) for _ in v) / len(v) for v in per.values()) / len(per))
        else:
            dd = [ra[k] - rb[k] for k in keys]
            m = sum(dd) / len(dd)
            rng, bs = random.Random(0), []
            for _ in range(reps):
                bs.append(sum(rng.choice(dd) for _ in dd) / len(dd))
        bs.sort()
        g = sum(ra[k] > rb[k] for k in keys if t == "macro" or k[0] == t)
        l_ = sum(ra[k] < rb[k] for k in keys if t == "macro" or k[0] == t)
        res[t] = (m, bs[int(0.025 * reps)], bs[int(0.975 * reps)], g, l_)
    return res


def main():
    w = Path(sys.argv[1])
    core, think = load(w / "core" / "summary.json"), load(w / "think" / "summary.json")
    fid = load(w / "fidelity" / "fidelity.json")
    print("# G0: Qwen4 teacher headroom over Bonsai (capability benchmark v1, core tier)\n")
    if not core:
        print("No graded arms: see run.log, lane0.log, lane1.log.")
        return
    arms = [a for a in ("T-iq2", "T-q4", "C1-noPLE", "C2-G192", "C2-CM128", "C2-CM96", "K4", "K9", "F4") if a in core]
    tasks = list(next(iter(core.values()))["tasks"])
    print("Accuracy %, greedy, thinking off. T = Qwen4-35B-A3B (iq2 = UD-IQ2_XXS one T4, q4 = UD-Q4_K_XL two T4s), "
          "C1-noPLE = T-iq2 with the n-gram table zeroed (PLE removed), "
          "C2-x = T-iq2 with routed experts pruned (G192 general 192/256, CM128/CM96 maths+code keep lists), "
          "K4/K9 = Ternary-Bonsai-2-4B/9B Q2_0 (PrismML fork), F4 = Qwen3.5-4B Q8_0.\n")
    print("| task | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    for t in tasks:
        print(f"| {t} | " + " | ".join(pct(core[a]["tasks"].get(t, {}).get("acc")) for a in arms) + " |")
    print("| **macro** | " + " | ".join(f"**{pct(core[a]['macro_acc'])}**" for a in arms) + " |")
    print("| tokens | " + " | ".join(f"{core[a]['tokens_total']:,}" for a in arms) + " |")
    print("| tok/s (4 slots) | " + " | ".join(str(core[a].get("tok_per_s")) for a in arms) + " |")

    print("\n## Headroom vs K4 (paired, same items)\n")
    for a in arms:
        if a == "K4":
            continue
        s = core[a]
        dm = [s["tasks"][t]["delta_vs_ref"]["mean"] for t in tasks if "delta_vs_ref" in s["tasks"].get(t, {})]
        rs = [s["tasks"][t]["delta_vs_ref"] for t in REASONING if "delta_vs_ref" in s["tasks"].get(t, {})]
        lo = [r["ci95"][0] for r in rs]
        line = f"- {a}: macro {100 * (s['macro_acc'] - core['K4']['macro_acc']):+.1f} pts" if "K4" in core else f"- {a}"
        if rs:
            line += "; maths/code " + ", ".join(
                f"{t} {100 * r['mean']:+.1f} [{100 * r['ci95'][0]:+.0f}, {100 * r['ci95'][1]:+.0f}]"
                for t, r in zip([t for t in REASONING if "delta_vs_ref" in s["tasks"].get(t, {})], rs))
        print(line)
        if a == "T-iq2" and "K4" in core:
            head = 100 * (s["macro_acc"] - core["K4"]["macro_acc"])
            ok = head >= GATE_PTS and lo and all(x > 0 for x in lo)
            print(f"\n**Gate G0 (4B student): {'PASS' if ok else 'FAIL'}** "
                  f"(macro headroom {head:+.1f} vs >= {GATE_PTS:.0f} needed; maths/code CI lower bounds "
                  f"{', '.join(f'{100 * x:+.1f}' for x in lo) or 'n/a'} must all be > 0)")
            if "K9" in core:
                print(f"Headroom over the 9B shape (K9): {100 * (s['macro_acc'] - core['K9']['macro_acc']):+.1f} pts")
    c1 = paired(w / "core", "C1-noPLE", "T-iq2")
    if c1:
        print("\n## C1: Qwen4 without PLE vs with (paired, same items, 2-bit)\n")
        for t, (m, lo, hi, g, l_) in c1.items():
            print(f"- {t}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (+{g}/-{l_})")
    for arm in ("C2-G192", "C2-CM128", "C2-CM96"):
        c2 = paired(w / "core", arm, "T-iq2")
        if c2:
            print(f"\n## {arm}: pruned Qwen4 vs full (paired, same items, 2-bit)\n")
            for t, (m, lo, hi, g, l_) in c2.items():
                print(f"- {t}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (+{g}/-{l_})")
    ex = w / "experts" / "EXPERTS.md"
    if ex.exists():
        print("\n## Expert routing (C2 groundwork; teacher DEV replies, 2-bit)\n")
        print(ex.read_text())
    if think:
        print("\n## Thinking on (gsm8k, math500, mbppplus core; 4x token caps)\n")
        ta = list(think)
        print("| task | " + " | ".join(ta) + " |")
        print("|---|" + "---|" * len(ta))
        for t in REASONING:
            print(f"| {t} | " + " | ".join(pct(think[a]["tasks"].get(t, {}).get("acc")) for a in ta) + " |")
        print("| tokens | " + " | ".join(f"{think[a]['tokens_total']:,}" for a in ta) + " |")
    print("\n## 2-bit teacher fidelity (IQ2_XXS vs Q4_K_XL, teacher-forced on IQ2's greedy tokens)\n")
    if fid:
        print(f"- positions {fid['positions']}, top-1 agreement {pct(fid['top1_agree'])}%, "
              f"KL(q4||iq2) on top-20 union: mean {fid['kl_mean']:.4f}, p95 {fid['kl_p95']:.4f} nats; "
              f"Q4 log-prob gap of IQ2's token {fid['q4_logprob_gap_mean']:.3f} nats")
        print("- per task top-1: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in fid["per_task_top1"].items()))
    else:
        print("- not run (see fidelity_dump.log / fidelity_score.log)")
    for name in ("loads.txt",):
        p = w / name
        if p.exists():
            print("\nServer load times: " + "; ".join(p.read_text().split("\n")[:-1]))
    vr = sorted(w.glob("vram_*.txt"))
    if vr:
        print("VRAM used (MiB, per GPU): " + "; ".join(
            f"{f.stem[5:]} " + ",".join(x.split(",")[1].strip() for x in f.read_text().strip().split("\n") if "," in x)
            for f in vr))


if __name__ == "__main__":
    main()
