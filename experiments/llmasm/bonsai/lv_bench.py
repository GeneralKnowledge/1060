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
        cmd = [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(a.ctx)]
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


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model", required=True); r.add_argument("--mtp", required=True)
    r.add_argument("--out", required=True); r.add_argument("--log", default="/dev/null")
    r.add_argument("--ks", default="1,2,3,4,8,12,16,32"); r.add_argument("--reps", type=int, default=5)
    r.add_argument("--gen", type=int, default=96); r.add_argument("--long", type=int, default=8000)
    r.add_argument("--ctx", type=int, default=16384)
    p = sp.add_parser("report"); p.add_argument("runs")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
