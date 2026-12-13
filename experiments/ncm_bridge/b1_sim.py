#!/usr/bin/env python3
"""NCM bridge B1a (quick): VERIFICATION CEILING of a plan used as a lossless draft for Bonsai-9B, simulated offline.

    python3 b1_sim.py --verifier answers_9b.jsonl --plans answers_27b.jsonl [--tokenizer 9B.gguf] > B1_SUMMARY.md

The verifier's greedy output (9B, our engine) is the target text; the plan is another model's answer to the same prompt
(27B, cached: its generation cost is NOT charged, so this is a ceiling, never an online speedup; B1b reports what the
plans cost to make). Mode L: a plan pass drafts the next k plan tokens; the verifier accepts the longest matching prefix
and adds its own token. After a mismatch the plan pointer re-anchors on the last 3 (then 2) output tokens, prompt-lookup
style; while it is not aligned, adaptive MTP runs at its measured speed on that prompt (one source per pass, MTP takes
over for free, plan section 4). Costs are B0's measurements (LVB_RESULTS.md): verify pass c(k), rollback either a ring
(about 0.89 ms per column, every plan pass) or save-and-replay (save 0.89 ms every plan pass, plus restore 0.95 ms and a
replay of a + 1 columns, 29 + 0.8 a ms, on each rejection); the cheaper of the two is reported per k.
Gate (plan section 9, B1a): go if the hybrid beats adaptive MTP alone by >= 1.3x on the prompt set; < 1.15x stops the
lossless track.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict

# B0 (run 20261212T1641Z), short prompts, ms per verify pass of k drafts (k + 1 columns); k = 15 extrapolated (one pass)
C_MEAS = {1: 31.0, 2: 31.8, 3: 32.5, 4: 33.5, 8: 38.4, 12: 44.1}
SAVE, RESTORE = 0.89, 0.95


def c_of(k):
    if k in C_MEAS:
        return C_MEAS[k]
    ks = sorted(C_MEAS)
    if k > ks[-1]:   # within one 16-column pass: extend the 8 -> 12 slope (k <= 15 only)
        s = (C_MEAS[12] - C_MEAS[8]) / 4
        return C_MEAS[12] + s * (k - 12)
    lo = max(x for x in ks if x < k); hi = min(x for x in ks if x > k)
    return C_MEAS[lo] + (C_MEAS[hi] - C_MEAS[lo]) * (k - lo) / (hi - lo)


def replay(a):
    return 29.0 + 0.8 * a


def anchor(out, plan, j_hint):
    """index in plan of the token after the last n output tokens (n = 3, then 2); search forward from j_hint first"""
    for n in (3, 2):
        if len(out) < n:
            continue
        tail = out[-n:]
        cands = [j for j in range(n, len(plan) + 1) if plan[j - n:j] == tail]
        if cands:
            fwd = [j for j in cands if j >= j_hint]
            return (fwd or cands)[0]
    return None


def simulate(G, P, k, rb, mtp_tpp, mtp_ms_tok, gate=0):
    """G: verifier tokens, P: plan tokens. Returns (ms, stats). rb: 'ring' or 'replay'. gate 1: after a plan pass that
    accepted no draft, run one MTP pass before trying the plan again (cool-down); 0: always use an aligned plan."""
    i, j, ms, frac, cool = 0, 0, 0.0, 0.0, 0
    out = []
    st = defaultdict(float)
    n = len(G)
    while i < n:
        if j is not None and j < len(P) and not cool:
            d = P[j:j + k]
            a = 0
            while a < len(d) and i + a < n and d[a] == G[i + a]:
                a += 1
            emit = min(a + 1, n - i)
            cost = c_of(len(d))
            cost += (len(d) + 1) * SAVE if rb == "ring" else SAVE + (RESTORE + replay(a) if a < len(d) else 0.0)
            ms += cost
            st["plan_passes"] += 1; st["plan_tokens"] += emit; st["plan_accepted"] += a; st["plan_drafted"] += len(d)
            st[f"acc_{a}"] += 1
            bonus_ok = a == len(d) and j + a < len(P) and i + a < n and P[j + a] == G[i + a]
            out += G[i:i + emit]; i += emit
            j = j + a + 1 if bonus_ok else anchor(out, P, j + a)
            if gate and a == 0:
                cool = 1
        else:
            frac += mtp_tpp   # one adaptive-MTP pass at its measured tokens per pass and ms per token on this prompt
            emit = max(1, int(frac)); frac -= emit
            emit = min(emit, n - i)
            ms += emit * mtp_ms_tok
            st["mtp_passes"] += 1; st["mtp_tokens"] += emit
            out += G[i:i + emit]; i += emit
            cool = 0
            j = anchor(out, P, j or 0)
    return ms, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", required=True); ap.add_argument("--plans", required=True)
    ap.add_argument("--plans-tokenizer", default="", help="re-encode plan text with this tokenizer source (9B gguf) "
                    "if the plan model's ids may differ; default: use the plan ids as they are")
    a = ap.parse_args()
    V = {r["id"]: r for r in map(json.loads, open(a.verifier)) if r.get("ids")}
    Pl = {r["id"]: r for r in map(json.loads, open(a.plans)) if r.get("ids")}
    enc = None
    if a.plans_tokenizer:
        sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "llmasm", "bonsai"))
        import serve
        enc = serve.Tokenizer(serve.gguf_meta(a.plans_tokenizer))
    ids = [i for i in V if i in Pl]
    out = ["# B1a (quick): verification ceiling of 27B plans as lossless drafts for the 9B", "",
           "VERIFICATION CEILING: the 27B plans are cached and free here. Not an online speedup (B1b below gives their cost).",
           "Costs from B0 (LVB_RESULTS.md, short prompts); MTP baseline = the 9B run's own measured ms/token and tokens/pass per prompt.", ""]
    rows = []
    for kk in (4, 8, 12, 15):
        for rb in ("ring", "replay"):
            for gate in (0, 1):
                tot_h = tot_m = 0.0
                agg = defaultdict(float)
                per_kind = defaultdict(lambda: [0.0, 0.0])
                for pid in ids:
                    v, p = V[pid], Pl[pid]
                    G = v["ids"]
                    P = enc.encode(p["text"], special=False) if enc else p["ids"]
                    ngen = max(1, v.get("ngen", len(G)))
                    mtp_ms_tok = v["decode_ms"] / max(1, ngen - 1) if v.get("decode_ms") else 12.75
                    mtp_tpp = ngen / max(1, v.get("passes", ngen)) if v.get("passes") else 2.3
                    ms, st = simulate(G, P, kk, rb, mtp_tpp, mtp_ms_tok, gate)
                    base = len(G) * mtp_ms_tok
                    tot_h += ms; tot_m += base
                    per_kind[v["kind"]][0] += ms; per_kind[v["kind"]][1] += base
                    for x, y in st.items():
                        agg[x] += y
                rows.append((kk, rb, gate, tot_m / tot_h, agg, {k_: b / h for k_, (h, b) in per_kind.items()}))
    out.append("## Hybrid (plan drafts + adaptive MTP) vs adaptive MTP alone\n")
    out.append("| k | rollback | gate | speed vs MTP | gsm8k | code | table | plan passes | tokens/plan pass | accepted/drafted | tokens via plan |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for kk, rb, gate, sp, ag, pk in rows:
        pp = ag["plan_passes"] or 1
        tot_tok = ag["plan_tokens"] + ag["mtp_tokens"]
        out.append(f"| {kk} | {rb} | {'cool-down' if gate else 'none'} | **{sp:.3f}x** | {pk.get('gsm8k', 0):.2f} | {pk.get('code', 0):.2f} | "
                   f"{pk.get('table', 0):.2f} | {int(ag['plan_passes'])} | {ag['plan_tokens'] / pp:.2f} | "
                   f"{int(ag['plan_accepted'])}/{int(ag['plan_drafted'])} | {ag['plan_tokens'] / max(1, tot_tok):.0%} |")
    best = max(rows, key=lambda r: r[3])
    verdict = ("GO (>= 1.3x)" if best[3] >= 1.3 else "STOP the lossless track (< 1.15x)" if best[3] < 1.15 else "grey zone (1.15-1.3x)")
    out.append(f"\nBest configuration: k {best[0]}, {best[1]}, gate {'cool-down' if best[2] else 'none'}: {best[3]:.3f}x -> **B1a: {verdict}**\n")
    # acceptance distribution of the best configuration
    ag = best[4]
    dist = ", ".join(f"{a_}: {int(ag.get(f'acc_{a_}', 0))}" for a_ in range(best[0] + 1))
    out.append(f"Accepted drafts per plan pass (best configuration): {dist}\n")
    # agreement: how much of the 9B output appears in the 27B plan at all
    same = sum(V[i]["ids"] == Pl[i]["ids"] for i in ids)
    out.append(f"Prompts: {len(ids)}; 27B answer identical to the 9B answer: {same}.\n")
    # B1b: what the plans cost to make
    w27 = [Pl[i].get("wall_s", 0) for i in ids]; w9 = [V[i].get("wall_s", 0) for i in ids]
    if any(w27):
        out.append("## B1b: deployment cost of these plans (not charged above)\n")
        out.append(f"- 27B wall time to write the plans: {sum(w27):.0f} s in total (median {statistics.median(w27):.1f} s per prompt); "
                   f"the 9B with adaptive MTP answered the same prompts in {sum(w9):.0f} s.")
        out.append("- So a 27B online planner costs more than the whole 9B answer: B1a is a ceiling for what a plan of 27B quality "
                   "could save, and only a predictor that costs a small fraction of the saved verify time can be deployed.")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
