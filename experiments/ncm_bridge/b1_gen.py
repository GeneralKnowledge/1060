#!/usr/bin/env python3
"""NCM bridge B1 (quick): greedy answers of one model to the B1 prompt set, as exact token ids, straight from
bonsai_serve's stdin protocol (no HTTP), thinking off.

    python3 b1_gen.py --model M.gguf [--mtp MTP.gguf] --label 9b --ctx 4096 --max-new 512 --out answers.jsonl

Prompts: GSM8K first 50 (with the eval_tasks.py maths suffix), the 10 code tasks, the 4 table prompts.
Each line: label, id, kind, prompt_n, ids (generated token ids), text, finish, ngen, decode_ms, first_ms, passes,
drafted, accepted, wall_s. The 9B run (with its default adaptive MTP) is the verifier's output and the MTP baseline;
the 27B run gives the plans.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BONSAI = os.path.join(HERE, "..", "llmasm", "bonsai")
sys.path.insert(0, BONSAI)
MATH_SUFFIX = ("\n\nSolve the problem. Think step by step briefly, then give the final answer on the "
               "last line in the form 'Answer: <number>'.")


def prompt_set():
    out = []
    for ln in open(os.path.join(HERE, "gsm8k-test-first50.jsonl")):
        q = json.loads(ln)
        out.append((q["id"], "gsm8k", q["question"] + MATH_SUFFIX))
    for ln in open(os.path.join(HERE, "code-tasks-v0.jsonl")):
        c = json.loads(ln)
        out.append((c["id"], "code", c["prompt"]))
    from table_bench import PROMPTS
    out += [(f"table{i}", "table", p) for i, p in enumerate(PROMPTS)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--mtp", default="")
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--log", default="/dev/null"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import serve
    meta = serve.gguf_meta(a.model)
    tok, tmpl = serve.Tokenizer(meta), serve.Template(meta)
    stops = [t for t in {tok.eos, *[i for i, s in enumerate(tok.tokens) if s in ("<|im_end|>", "<|endoftext|>")]} if t is not None]
    env = dict(os.environ)
    env.pop("BONSAI_LV", None)
    if a.mtp:
        env["BONSAI_MTP"] = a.mtp
    else:
        env.pop("BONSAI_MTP", None)
    cmd = [os.path.join(BONSAI, "bonsai_serve"), a.model, os.path.join(BONSAI, "bonsai_kernels.cubin"), str(a.ctx)]
    print("starting:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
    logf = open(a.log, "a")

    def line():
        ln = p.stdout.readline()
        if not ln:
            raise SystemExit(f"engine exited (code {p.wait()})")
        ln = ln.decode("utf-8", "replace").rstrip("\n")
        logf.write(ln + "\n"); logf.flush()
        return ln

    def send(s):
        p.stdin.write((s + "\n").encode()); p.stdin.flush()

    while not line().startswith("READY"):
        pass
    ps = prompt_set()
    if a.limit:
        ps = ps[:a.limit]
    t_all = time.time()
    with open(a.out, "a") as f:
        for pid, kind, content in ps:
            text = tmpl.render([{"role": "user", "content": content}], add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(text, special=True)
            t0 = time.time()
            send("RESET"); line()
            send(f"SEQ {len(ids)} - " + ",".join(map(str, ids)))
            r = line()
            while not (r.startswith("OK") or r.startswith("ERR")):
                r = line()
            if r.startswith("ERR"):
                print(pid, r, flush=True); continue
            send(f"GEN G {a.max_new} " + ",".join(map(str, stops)))
            gen, d = [], None
            while True:
                r = line()
                if r.startswith("T"):
                    gen += [int(x) for x in r.split()[1:]]
                elif r.startswith("DONE") or r.startswith("ERR"):
                    d = r.split(); break
            rec = dict(label=a.label, id=pid, kind=kind, prompt_n=len(ids), ids=gen, text=tok.decode(gen), wall_s=time.time() - t0)
            if d[0] == "DONE":
                rec.update(ngen=int(d[1]), finish=d[2], first_ms=float(d[4]), decode_ms=float(d[5]), passes=int(d[6]),
                           drafted=int(d[7]), accepted=int(d[8]))
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"{a.label} {pid}: {len(gen)} tokens, {rec.get('finish')}, {rec['wall_s']:.1f} s", flush=True)
    send("QUIT")
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    print(f"{a.label}: {len(ps)} prompts in {time.time() - t_all:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
