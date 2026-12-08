#!/usr/bin/env python3
"""split_ref.py - settle a Q2_0 vs PTQ1_0 greedy split with the fp32 CPU reference (ref_seq.py).

Both files hold the same weight values, so the two engines differ only in kernel arithmetic (float sum order,
then int8 activation rounding downstream). For each prompt that splits: the shared prefix (prompt + common
generated ids), the two candidates, and the fp32 reference's log-probabilities for both: which one an exact
computation prefers, and by how much (|gap| < 0.1 nats = a near-tie even in fp32).

    split_ref.py --q2 9B-Q2_0.gguf --ptq1 9B-PTQ1_0-repack.gguf --cubin bonsai_kernels.cubin [--prompts 0,1]
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..", "llmasm", "bonsai")
sys.path.insert(0, ENG); sys.path.insert(0, HERE)
import serve  # noqa: E402
import ptq1_cost as pc  # noqa: E402


def ids(exe, model, cubin, toks_list, ngen, log):
    E = pc.start(exe, model, cubin, "4096", {}, log)
    out = []
    for t in toks_list:
        E.send("RESET"); E.line()
        E.seq(t)
        g, _, _ = E.gen("G", ngen)
        out.append(g)
    E.quit()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2", required=True); ap.add_argument("--ptq1", required=True); ap.add_argument("--cubin", required=True)
    ap.add_argument("--exe", default=os.path.join(ENG, "bonsai_serve"))
    ap.add_argument("--prompts", default="0,1"); ap.add_argument("--ngen", type=int, default=128); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = serve.Tokenizer(serve.gguf_meta(a.q2))
    sel = [int(x) for x in a.prompts.split(",")]
    ptoks = [tok.encode(pc.PROMPTS[i]) for i in sel]
    A = ids(a.exe, a.q2, a.cubin, ptoks, a.ngen, os.path.join(a.out, "split_q2.log"))
    B = ids(a.exe, a.ptq1, a.cubin, ptoks, a.ngen, os.path.join(a.out, "split_ptq1.log"))
    for i, t, x, y in zip(sel, ptoks, A, B):
        d = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
        if d is None:
            print(f"prompt {i}: no split in {len(x)} tokens"); continue
        prefix = t + x[:d]
        print(f"prompt {i}: split at generated token {d} (prefix {len(prefix)} tokens): q2 {x[d]} vs ptq1 {y[d]}; "
              f"text so far: {tok.decode(x[:d])[-80:]!r}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(ENG, "ref_seq.py"), a.q2, ",".join(map(str, prefix)), f"{x[d]},{y[d]}"],
                           capture_output=True, text=True, cwd=ENG)
        print("  " + "\n  ".join((r.stdout or r.stderr).strip().splitlines()[-4:]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
