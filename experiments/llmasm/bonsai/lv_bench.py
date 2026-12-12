#!/usr/bin/env python3
"""B0 of the NCM-to-LLM text bridge (plan v3.2, /mnt/project-files/ncm-bridge/plan.md): cost of verifying long
drafts and of rolling the DeltaNet state back, on Bonsai-9B in our engine (BONSAI_LV=1, lv_bench.h).

    python3 lv_bench.py run --model 9B.gguf --mtp MTP.gguf --out runs.jsonl [--ks 1,2,3,4,8,12,16,32] [--reps 5]
    python3 lv_bench.py report runs.jsonl > SUMMARY.md

run: starts bonsai_serve directly (stdin protocol), then per prompt (the 4 table prompts, thinking off, plus an
~8K-token prompt): SEQ, GEN G 96 with the default adaptive MTP (its decode time per token is the baseline to beat),
then LVB with the emitted tokens as the reference drafts. LVB times a verify pass of k drafts (k + 1 columns),
checks its argmax against the reference, and times rollback after a accepted drafts (restore + replay a + 1 columns)
for a = 0, k/4, k/2, 3k/4, k-1, each followed by a 4-column check that the rolled-back state continues the reference.
report: cost table c(k), rollback(k, a), ring proxy, the largest ring that fits, and the break-even accepted tokens
per pass against adaptive MTP. Everything here is a verification cost measurement: no drafter is involved.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def prompts(tok, tmpl, long_target):
    from table_bench import PROMPTS, filler_text
    out = [(f"table{i}", p) for i, p in enumerate(PROMPTS)]
    if long_target:
        notes = filler_text(tok, long_target, "lvb-b0")
        out.append((f"long{long_target}", notes + "\n\nNow go through the notes in order and restate each one in a full sentence of your own."))
    res = []
    for name, content in out:
        text = tmpl.render([{"role": "user", "content": content}], add_generation_prompt=True, enable_thinking=False)
        res.append((name, tok.encode(text, special=True)))
    return res


class Engine:
    def __init__(self, a):
        env = dict(os.environ, BONSAI_LV="1", BONSAI_MTP=a.mtp)
        cmd = [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, getattr(a, "cubin", None) or "bonsai_kernels.cubin"), str(a.ctx)]
        print("starting:", " ".join(cmd), flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        self.log = open(a.log, "a")
        while True:
            ln = self.line()
            if ln.startswith("READY"):
                return

    def line(self):
        ln = self.p.stdout.readline()
        if not ln:
            raise SystemExit(f"engine exited (code {self.p.wait()})")
        ln = ln.decode("utf-8", "replace").rstrip("\n")
        self.log.write(ln + "\n"); self.log.flush()
        if ln.startswith("[lvb]") or ln.startswith("[serve] long") or "ERR" in ln[:4]:
            print("   ", ln, flush=True)
        return ln

    def send(self, s):
        self.p.stdin.write((s + "\n").encode()); self.p.stdin.flush()

    def until(self, pred):
        lines = []
        while True:
            ln = self.line()
            lines.append(ln)
            if pred(ln):
                return lines


def cmd_run(a):
    import serve
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    eng = Engine(a)
    recs = []
    for name, ids in prompts(tok, tmpl, a.long):
        print(f"== {name}: {len(ids)} prompt tokens", flush=True)
        eng.send(f"SEQ {len(ids)} - " + ",".join(map(str, ids)))
        eng.until(lambda l: l.startswith("OK") or l.startswith("ERR"))
        eng.send(f"GEN G {a.gen} -")
        lines = eng.until(lambda l: l.startswith("DONE") or l.startswith("ERR"))
        gen = [int(x) for l in lines if l.startswith("T") for x in l.split()[1:]]
        d = lines[-1].split()
        rec = dict(prompt=name, prompt_n=len(ids), gen_n=len(gen))
        if d[0] == "DONE":
            ngen, decode_ms, passes, drafted, accepted = int(d[1]), float(d[5]), int(d[6]), int(d[7]), int(d[8])
            # decode_ms runs from the first decode pass's end, so it covers ngen - (tokens of the first pass)
            rec.update(mtp_decode_ms=decode_ms, mtp_passes=passes, mtp_drafted=drafted, mtp_accepted=accepted,
                       mtp_ms_per_token=decode_ms / max(1, ngen - 1))
            print(f"   adaptive MTP: {ngen} tokens, {decode_ms / max(1, ngen - 1):.2f} ms/token, {passes} passes, accepted {accepted}/{drafted}", flush=True)
        kmax = max(int(k) for k in a.ks.split(","))
        if len(gen) < kmax + 6:
            print(f"   only {len(gen)} tokens generated (EOS?): LVB limited", flush=True)
            ks = ",".join(k for k in a.ks.split(",") if int(k) + 6 <= len(gen))
        else:
            ks = a.ks
        if not ks:
            recs.append(rec); continue
        eng.send(f"LVB {a.reps} {ks} " + ",".join(map(str, gen)))
        lines = eng.until(lambda l: l.startswith("LVB done"))
        v, rb = {}, []
        for l in lines:
            m = re.search(r"VERIFY k (\d+) cols (\d+) verify_ms ([\d.]+) match (\d+)/(\d+)", l)
            if m:
                v[int(m[1])] = dict(ms=float(m[3]), match=int(m[4]), cols=int(m[5]))
            m = re.search(r"ROLLBACK k (\d+) accepted (\d+) restore_ms ([\d.]+) replay_ms ([\d.]+) replay_cols (\d+) check (-?\d+)/4", l)
            if m:
                rb.append(dict(k=int(m[1]), a=int(m[2]), restore_ms=float(m[3]), replay_ms=float(m[4]), check=int(m[6])))
            m = re.search(r"save_ms ([\d.]+) restore_ms ([\d.]+)", l)
            if m:
                rec.update(save_ms=float(m[1]), restore_ms=float(m[2]))
            m = re.search(r"state slot ([\d.]+) MiB, free VRAM (-?[\d.]+) MiB -> ring of up to (-?\d+) slots", l)
            if m:
                rec.update(slot_mib=float(m[1]), free_mib=float(m[2]), ring_fit=int(m[3]))
            m = re.search(r"NARROW k (\d+) cols (\d+) verify_ms ([\d.]+) g16_ms ([\d.]+) same_as_g16 (\d+)/\d+ match (\d+)/\d+", l)
            if m:
                rec.setdefault("narrow", {})[m[1]] = dict(cols=int(m[2]), ms=float(m[3]), g16_ms=float(m[4]), same=int(m[5]), match=int(m[6]))
            if "differs from the reference" in l:
                rec.setdefault("mismatch", []).append(l.split("] ", 1)[1])
        rec.update(verify={str(k): x for k, x in v.items()}, rollback=rb)
        recs.append(rec)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    eng.send("QUIT")
    try:
        eng.p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        eng.p.kill()
    return 0


def cmd_report(a):
    recs = [json.loads(l) for l in open(a.runs) if l.strip()]
    if not recs:
        print("no records"); return 1
    out = ["# B0: verification and rollback cost on Bonsai-9B (GTX 1060, our engine)", "",
           "Verification-cost measurement only (no drafter). Times are host wall-clock medians per pass. "
           "k = draft tokens, a pass has k + 1 columns. Plan: /mnt/project-files/ncm-bridge/plan.md (v3.2) step B0.", ""]
    mtp = [r["mtp_ms_per_token"] for r in recs if "mtp_ms_per_token" in r and not r["prompt"].startswith("long")]
    base = statistics.median(mtp) if mtp else None
    out.append("## Adaptive MTP baseline (same prompts, default engine path)\n")
    out.append("| prompt | prompt tokens | ms/token | tok/s | accepted/drafted |\n|---|---|---|---|---|")
    for r in recs:
        if "mtp_ms_per_token" in r:
            out.append(f"| {r['prompt']} | {r['prompt_n']} | {r['mtp_ms_per_token']:.2f} | {1000 / r['mtp_ms_per_token']:.1f} | {r['mtp_accepted']}/{r['mtp_drafted']} |")
    out.append("")
    ks = sorted({int(k) for r in recs for k in r.get("verify", {})})
    out.append("## c(k): verify pass time (ms) by draft length\n")
    hdr = "| prompt | " + " | ".join(f"k={k}" for k in ks) + " |"
    out.append(hdr); out.append("|---" * (len(ks) + 1) + "|")
    for r in recs:
        row = [f"{r['verify'][str(k)]['ms']:.1f}" if str(k) in r.get("verify", {}) else "-" for k in ks]
        out.append(f"| {r['prompt']} ({r['prompt_n']}) | " + " | ".join(row) + " |")
    out.append("")
    out.append("## Verify-pass argmax vs the reference (decode path)\n")
    out.append("Columns whose argmax matched the reference tokens, out of k + 1 (all should match unless a near-tie differs "
               "between the 16-column GEMM and the decode mat-vec).\n")
    for r in recs:
        ms = [f"k={k}: {r['verify'][str(k)]['match']}/{r['verify'][str(k)]['cols']}" for k in ks if str(k) in r.get("verify", {})]
        out.append(f"- {r['prompt']}: " + ", ".join(ms))
        for m in r.get("mismatch", []):
            out.append(f"  - {m}")
    out.append("")
    out.append("## Rollback: save-and-replay (ms)\n")
    out.append("restore + replay of a + 1 columns after a accepted drafts; check = 4 next tokens continue the reference.\n")
    out.append("| prompt | k | a | restore | replay | total | check |\n|---|---|---|---|---|---|---|")
    for r in recs:
        for x in r.get("rollback", []):
            out.append(f"| {r['prompt']} | {x['k']} | {x['a']} | {x['restore_ms']:.2f} | {x['replay_ms']:.1f} | {x['restore_ms'] + x['replay_ms']:.1f} | {x['check']}/4 |")
    out.append("")
    sv = [r["save_ms"] for r in recs if "save_ms" in r]
    if sv:
        s = statistics.median(sv)
        fit = [r.get("ring_fit") for r in recs if r.get("ring_fit") is not None]
        out.append("## Ring alternative (one state slot per column)\n")
        out.append(f"- Full recurrent state: {recs[0].get('slot_mib', 0):.1f} MiB; save {s:.2f} ms, restore {statistics.median([r['restore_ms'] for r in recs if 'restore_ms' in r]):.2f} ms.")
        out.append(f"- Ring rollback is free, but every column writes a full state: proxy {s:.2f} ms per column "
                   f"(upper bound; an in-kernel write-only state is roughly half). For k = 16: about {17 * s:.0f} ms extra per pass; k = 32: about {33 * s:.0f} ms.")
        out.append(f"- Largest ring that fit in free VRAM at the run's context: {min(fit) if fit else '?'} slots (free VRAM shrinks as the KV cache grows).")
        out.append("")
    if base:
        out.append("## Break-even against adaptive MTP\n")
        out.append(f"Adaptive MTP median on the short prompts: {base:.2f} ms/token. A drafter with k drafts beats it only if its "
                   "accepted tokens per pass (1 + accepted drafts) exceed c(k) / MTP ms/token, before rollback and drafting costs.\n")
        out.append("| k | median c(k) ms | tokens/pass needed | needed incl. save (save-and-replay) |\n|---|---|---|---|")
        for k in ks:
            cs = [r["verify"][str(k)]["ms"] for r in recs if str(k) in r.get("verify", {}) and not r["prompt"].startswith("long")]
            if not cs:
                continue
            c = statistics.median(cs)
            sv_ms = statistics.median(sv) if sv else 0
            out.append(f"| {k} | {c:.1f} | {c / base:.2f} | {(c + sv_ms) / base:.2f} |")
        out.append("\n(short prompts only; the long prompt's costs are in the tables above)")
    print("\n".join(out))
    return 0


# ---- verify-pass profile (Track A, 2026-12-12): where the ~29 ms fixed cost of a narrow verify pass goes ----
PGROUPS = [("attention", re.compile(r"^k_(attn|qk_rope)")), ("deltanet+conv", re.compile(r"^k_(delta|conv|gnorm)")),
           ("trunk gemm", re.compile(r"^k_(q2g|q2c|ptq1g|ptq1h|q4c|q8c)")), ("prep (act quant/norm)", re.compile(r"^k_prep")),
           ("head argmax", re.compile(r"^k_amax")), ("other", re.compile(r"."))]


def parse_prof(lines):
    """[prof] lines -> {segment: {"total": us, "kernels": {name: (count, us)}}}"""
    segs, cur = {}, None
    for l in lines:
        m = re.match(r"\[prof\] (.+?): (\d+) launches, ([\d.]+) us on the GPU", l)
        if m:
            cur = m[1]; segs[cur] = dict(total=float(m[3]), launches=int(m[2]), kernels={}); continue
        m = re.match(r"\[prof\]\s+(\S+)\s+x\s*(\d+)\s+([\d.]+) us", l)
        if m and cur:
            segs[cur]["kernels"][m[1]] = (int(m[2]), float(m[3]))
    return segs


def groups(kern):
    g = {k: 0.0 for k, _ in PGROUPS}
    for name, (_, us) in kern.items():
        g[next(n for n, rx in PGROUPS if rx.match(name))] += us
    return g


def cmd_prof(a):
    """PROF after a short prompt (and optionally a long one): per-kernel GPU time of the verify passes of 2 / 5 / 9 / 16
    columns (16-column GEMM, as B0) and of 2 / 5 columns with the narrow 8-column GEMM, plus the default decode
    segments for comparison. Writes the raw records (jsonl) and prints a summary."""
    os.environ["BONSAI_SV_PROFILE"] = "1"
    import serve
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    eng = Engine(a)
    recs = []
    want = ["table0"] + ([f"long{a.long}"] if a.long else [])
    for name, ids in prompts(tok, tmpl, a.long):
        if name not in want:
            continue
        print(f"== {name}: {len(ids)} prompt tokens", flush=True)
        eng.send(f"SEQ {len(ids)} - " + ",".join(map(str, ids)))
        eng.until(lambda l: l.startswith("OK") or l.startswith("ERR"))
        eng.send("GEN G 32 -")
        eng.until(lambda l: l.startswith("DONE") or l.startswith("ERR"))
        eng.send("PROF")
        lines = eng.until(lambda l: l.startswith("OK prof") or l.startswith("ERR"))
        segs = parse_prof(lines)
        if not any(k.startswith("lv verify") for k in segs):
            print("   no lv verify segments in the profile (engine without the hook?)", flush=True)
        rec = dict(prompt=name, prompt_n=len(ids), segs=segs)
        recs.append(rec)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    eng.send("QUIT")
    try:
        eng.p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        eng.p.kill()
    return 0


def cmd_profreport(a):
    recs = [json.loads(l) for l in open(a.runs) if l.strip()]
    out = ["# Verify-pass profile: where the fixed cost of a narrow verify pass goes (Bonsai-9B, GTX 1060)", "",
           "PROF (GPU timestamps after every launch, medians of 3), segments run back to back from the prompt's state. "
           "g16 = the 16-column GEMM for every width (what B0 timed); g8 = the narrow 8-column GEMM (k_q2g8). "
           "GPU time only: host submit/wait is not included (B0's wall-clock c(k) is), so the gap between the two is host overhead.", ""]
    for r in recs:
        segs = r["segs"]
        out.append(f"## {r['prompt']} ({r['prompt_n']} prompt tokens)\n")
        names = [n for n in segs if n.startswith("lv verify")] + [n for n in segs if n.startswith("decode")]
        gn = [g for g, _ in PGROUPS]
        out.append("| segment | launches | GPU ms | " + " | ".join(gn) + " |")
        out.append("|---" * (len(gn) + 3) + "|")
        for n in names:
            g = groups({k: tuple(v) for k, v in segs[n]["kernels"].items()})
            out.append(f"| {n} | {segs[n]['launches']} | {segs[n]['total'] / 1e3:.2f} | " + " | ".join(f"{g[x] / 1e3:.2f}" for x in gn) + " |")
        out.append("")
        # fixed + per-column fit over the g16 shapes
        pts = []
        for n in names:
            m = re.match(r"lv verify (\d+) cols g16", n)
            if m:
                pts.append((int(m[1]), groups({k: tuple(v) for k, v in segs[n]["kernels"].items()}), segs[n]["total"]))
        if len(pts) >= 2:
            def fit(xs):
                n = len(xs); mx = sum(x for x, _ in xs) / n; my = sum(y for _, y in xs) / n
                sxx = sum((x - mx) ** 2 for x, _ in xs) or 1
                b = sum((x - mx) * (y - my) for x, y in xs) / sxx
                return my - b * mx, b
            out.append("Linear fit over the g16 shapes (GPU ms = fixed + per column x columns):\n")
            out.append("| group | fixed ms | per column ms |\n|---|---|---|")
            for gname in gn:
                f0, f1 = fit([(c, g[gname] / 1e3) for c, g, _ in pts])
                out.append(f"| {gname} | {f0:.2f} | {f1:.3f} |")
            f0, f1 = fit([(c, t / 1e3) for c, _, t in pts])
            out.append(f"| **total** | **{f0:.2f}** | **{f1:.3f}** |\n")
        for c in (2, 5):
            a16, a8 = segs.get(f"lv verify {c} cols g16"), segs.get(f"lv verify {c} cols g8")
            if a16 and a8:
                g16 = groups({k: tuple(v) for k, v in a16["kernels"].items()}); g8 = groups({k: tuple(v) for k, v in a8["kernels"].items()})
                out.append(f"- {c} columns: g16 {a16['total'] / 1e3:.2f} ms vs g8 {a8['total'] / 1e3:.2f} ms "
                           f"(trunk gemm {g16['trunk gemm'] / 1e3:.2f} vs {g8['trunk gemm'] / 1e3:.2f}): "
                           f"the 16-wide tile costs {(a16['total'] - a8['total']) / 1e3:.2f} ms at this width.")
        top = sorted(segs.get("lv verify 5 cols g16", {}).get("kernels", {}).items(), key=lambda kv: -kv[1][1])[:10]
        if top:
            out.append("\nTop kernels, 5-column g16 pass (k = 4):\n")
            out.append("| kernel | launches | ms |\n|---|---|---|")
            for k, (cnt, us) in top:
                out.append(f"| {k} | {cnt} | {us / 1e3:.2f} |")
        out.append("")
    print("\n".join(out))
    return 0


# ---- narrow-tile verify (Track A, 2026-12-12, BONSAI_LV_NARROW=1 with the test cubin) ----
# tokens per pass with k drafts from our MTP head's conditional acceptance (fork draft log 2026-12-07: d1 0.84, d2 0.75,
# d3 0.70 measured; d4+ = 0.70, EXTRAPOLATED)
ACC = [0.84, 0.75, 0.70]


def tokens_per_pass(k):
    t, p = 1.0, 1.0
    for d in range(k):
        p *= ACC[d] if d < len(ACC) else ACC[-1]
        t += p
    return t


def cmd_narrowreport(a):
    recs = [json.loads(l) for l in open(a.runs) if l.strip()]
    out = ["# Narrow-tile verify pass vs the 16-column verify pass (Bonsai-9B, GTX 1060, BONSAI_LV_NARROW=1)", "",
           "Whole verify pass (embed, trunk, DeltaNet, attention, head GEMM, argmax), host wall-clock medians. "
           "'same' = columns whose argmax equals the 16-column pass (must be all: same arithmetic). "
           "'match' = leading columns equal to the decode path's tokens (a shortfall is a near-tie or a real difference).", ""]
    ok = True
    out.append("| prompt | k | cols | g16 ms | narrow ms | saved | same | match |\n|---|---|---|---|---|---|---|---|")
    for r in recs:
        for k, x in sorted(r.get("narrow", {}).items(), key=lambda kv: int(kv[0])):
            ok &= x["same"] == x["cols"]
            out.append(f"| {r['prompt']} | {k} | {x['cols']} | {x['g16_ms']:.2f} | {x['ms']:.2f} | {x['g16_ms'] - x['ms']:.2f} | {x['same']}/{x['cols']} | {x['match']}/{x['cols']} |")
    out.append("")
    mtp = [r["mtp_ms_per_token"] for r in recs if "mtp_ms_per_token" in r and not r["prompt"].startswith("long")]
    base = statistics.median(mtp) if mtp else None
    if base:
        out.append(f"## Against adaptive MTP (short prompts, measured {base:.2f} ms/token = {1000 / base:.1f} tok/s)\n")
        out.append(f"Model (NOT measured end to end): ms/token = (narrow verify ms + k x {a.draft_ms:.1f} ms per chained draft + (k + 1) x {a.ring_ms:.1f} ms ring state write) / tokens per pass. "
                   "Tokens per pass use measured acceptance for depths 1-3 and extrapolate depth 4+. No multi-draft serve loop exists yet.\n")
        out.append("| k | median narrow ms | tokens/pass | modelled ms/token | vs adaptive MTP |\n|---|---|---|---|---|")
        ks = sorted({int(k) for r in recs for k in r.get("narrow", {})})
        for k in ks:
            v = [r["narrow"][str(k)]["ms"] for r in recs if str(k) in r.get("narrow", {}) and not r["prompt"].startswith("long")]
            if not v:
                continue
            c = statistics.median(v); tp = tokens_per_pass(k); mt = (c + k * a.draft_ms + (k + 1) * a.ring_ms) / tp
            out.append(f"| {k} | {c:.2f} | {tp:.2f}{' (extrap.)' if k > 3 else ''} | {mt:.2f} | {base / mt:.3f}x |")
        out.append("")
    ok &= any(r.get("narrow") for r in recs)
    out.append("RESULT: " + ("PASS (narrow ids identical to g16 in every column)" if ok else "FAIL (a narrow column differs from g16)"))
    print("\n".join(out))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model", required=True); r.add_argument("--mtp", required=True)
    r.add_argument("--out", required=True); r.add_argument("--log", default="/dev/null")
    r.add_argument("--ks", default="1,2,3,4,8,12,16,32"); r.add_argument("--reps", type=int, default=5)
    r.add_argument("--gen", type=int, default=96); r.add_argument("--long", type=int, default=8000)
    r.add_argument("--ctx", type=int, default=16384); r.add_argument("--cubin", default="bonsai_kernels.cubin")
    p = sp.add_parser("report"); p.add_argument("runs")
    n = sp.add_parser("narrowreport"); n.add_argument("runs"); n.add_argument("--draft-ms", type=float, default=2.0); n.add_argument("--ring-ms", type=float, default=0.3)
    q = sp.add_parser("prof")
    q.add_argument("--model", required=True); q.add_argument("--mtp", required=True)
    q.add_argument("--out", required=True); q.add_argument("--log", default="/dev/null")
    q.add_argument("--long", type=int, default=0); q.add_argument("--ctx", type=int, default=16384)
    q = sp.add_parser("profreport"); q.add_argument("runs")
    a = ap.parse_args()
    return {"run": cmd_run, "report": cmd_report, "prof": cmd_prof, "profreport": cmd_profreport, "narrowreport": cmd_narrowreport}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
