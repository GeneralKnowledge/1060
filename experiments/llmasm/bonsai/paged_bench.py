#!/usr/bin/env python3
"""Paged K/V for the agent engine (BONSAI_AGENT_PAGED=1, multi_agent.h): ids identical to the contiguous layout,
requests that wait for a full pool, and what fits that did not before.

    python3 paged_bench.py --model 9B-Q2_0.gguf [--agents 8 --ctx 8192 --gen 128 --cap-agents 16 --cap-ctx 16384]

Every pass uses the 16-column GEMM (AGEMM 1 9), so a prompt's ids do not depend on how many agents run with it;
the attention split depends on the agent context, so ids are only compared at the same context.

  A contiguous K/V (BONSAI_AGENT_PAGED=0), N agents x ctx: the reference. Jobs: all N at once; staggered joins;
    a prefix pair (agent 0 saves the shared system prompt with K, agent 1 then starts from it: "prefix");
    a two-turn continuation (agent 2's second turn extends its first: "live").
  B paged K/V, same N and ctx, same jobs: every prompt's ids must equal A's (exact), with the same reuse kinds.
  C paged K/V with a pool of one agent's context only (BONSAI_AGENT_KV_MB = ctx/32 blocks of 1 MiB): all N at once
    and staggered with 8x --gen tokens (reservations of prompt + max_new exceed the pool), so requests wait for
    blocks; their first --gen ids must still equal A's. Reports how many requests waited and
    how many idle conversations were reclaimed (AKV).
  D capacity: cap-agents x cap-ctx with paged K/V (the contiguous layout needs 32 KiB x cap-ctx per agent up
    front; at 16 x 16K that is 8 GB, it does not fit). Admission line, memory, all at once vs each prompt alone
    (exact), speed. No checkpoint slots (BONSAI_AGENT_CKPT=0), like the 16 x 4K contiguous run.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_bench as mb   # noqa: E402
import scale_bench as sb   # noqa: E402


_rd0 = mb.Proc.rd
_watch = {"waits": 0, "tag": ""}


def _rd(p):   # counts requests that waited for K/V blocks (Proc.ready prints the setup lines)
    ln = _rd0(p)
    if "waits for K/V blocks" in ln:
        _watch["waits"] += 1
    return ln


mb.Proc.rd = _rd


class Eng(sb.Eng):
    def __init__(self, a, env, tag):
        old = dict(os.environ)
        os.environ.update(env)
        _watch.update(waits=0, tag=tag)
        try:
            super().__init__(a)
        finally:
            os.environ.clear(); os.environ.update(old)
        print(f"  {tag}: GPU memory used,total MiB after load: {self.mem}", flush=True)

    @property
    def waits(self):
        return _watch["waits"]

    def akv(self):
        f = self.cmd("AKV").split()   # OK kv free total waiting reclaimed
        return dict(free=int(f[2]), total=int(f[3]), waiting=int(f[4]), reclaimed=int(f[5]))


def jobs_for(N, G):
    return [("all at once", [(j, j, None) for j in range(N)]),
            ("staggered joins", [(j, j, None if j < N // 2 else (j - N // 2, G // 4)) for j in range(N)])]


def run_set(E, N, G, P, kinds, extra_tests):
    """the job set of A/B/C: returns {label: {prompt: ids}} and the reuse kinds"""
    out = {}
    E.cmd("AGEMM 1 9")
    for label, jobs in jobs_for(N, G):
        out[label], _ = E.go(jobs, label, G)
    if extra_tests:
        E.cmd("PCLEAR")
        ia, ib, kp, two, t2 = extra_tests
        out["prefix save"], _ = E.go([(0, ia, None)], f"prefix save (agent 0, K {kp})", G, extra={ia: f"K {kp}"})
        out["prefix use"], _ = E.go([(1, ib, None)], "prefix use (agent 1)", G)
        out["turn 1"], _ = E.go([(2, two, None)], "two turns: turn 1 (agent 2)", G)
        mb.TOKS[t2] = mb.TOKS[two] + out["turn 1"][two] + mb.TOKS[t2]   # turn 2 extends everything turn 1 produced
        out["turn 2"], _ = E.go([(2, t2, None)], "two turns: turn 2 (agent 2)", G)
        print(f"  reuse kinds: prefix use = {E.how.get(ib)}, turn 2 = {E.how.get(t2)}", flush=True)
    return out


def compare(tag, got, ref, kinds):
    bad = n = 0
    for label in ref:
        if label not in got:
            continue
        for pi, ids in ref[label].items():
            n += 1
            s = mb.first_split(got[label].get(pi, [])[:len(ids)], ids)   # C generates longer: its first tokens
            if s is not None:
                bad += 1
                print(f"  CHECK {tag} {label}, prompt {pi} ({kinds.get(pi, '?')}): SPLIT at token {s}", flush=True)
    print(f"  CHECK {tag}: {n - bad}/{n} exact vs contiguous", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--cap-agents", type=int, default=16)
    ap.add_argument("--cap-ctx", type=int, default=16384)
    ap.add_argument("--small-mb", type=int, default=0, help="pool of C (default ctx/32: one agent's context)")
    ap.add_argument("--skip", default="", help="letters of parts to skip (e.g. D)")
    ap.add_argument("--engine", default="")
    a = ap.parse_args()
    N, G = a.agents, a.gen
    a.slots = N
    a.engine_cmd = a.engine.split() if a.engine else [os.path.join(HERE, "bonsai_serve"), a.model, os.path.join(HERE, "bonsai_kernels.cubin")]
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P, kinds_l = sb.prompts(tok, serve, N, a.ctx, G)
    kinds = dict(enumerate(kinds_l))
    # extra prompts: two harness tasks sharing the system prompt (prefix pair), one short question + its follow-up
    enc = lambda m: tok.encode(serve.render_fallback(m, enable_thinking=False))
    ta = enc([{"role": "system", "content": mb.SYSTEM}, {"role": "user", "content": mb.TASKS[0] + " (prefix pair a)"}])
    tb = enc([{"role": "system", "content": mb.SYSTEM}, {"role": "user", "content": mb.TASKS[1] + " (prefix pair b)"}])
    kp = 0
    while kp < min(len(ta), len(tb)) and ta[kp] == tb[kp]:
        kp += 1
    kp = kp // 32 * 32
    q1 = enc([{"role": "user", "content": mb.PROMPTS[0]}])
    q2 = tok.encode("<|im_start|>user\nNow say it again in one sentence.<|im_end|>\n<|im_start|>assistant\n")
    base = len(P)
    toks0 = P + [ta, tb, q1, q2]
    ia, ib, two, t2 = base, base + 1, base + 2, base + 3
    kinds.update({ia: "prefix a", ib: "prefix b", two: "turn 1", t2: "turn 2"})
    extra = (ia, ib, kp, two, t2)
    print(f"== paged_bench: {N} agents x {a.ctx}, {G} tokens each; prompts {', '.join(f'{kinds[i]} {len(t)}' for i, t in enumerate(P))}; "
          f"shared system prompt {kp} tokens (whole blocks); GPU memory before: {mb.gpu_mem()}", flush=True)
    bad = 0

    mb.TOKS = list(toks0)
    print("== A. contiguous K/V (reference)", flush=True)
    E = Eng(a, {"BONSAI_AGENT_PAGED": "0"}, "contiguous")
    ref = run_set(E, N, G, P, kinds, extra)
    ref_how = dict(E.how)
    E.e.quit()

    if "B" not in a.skip:
        mb.TOKS = list(toks0)
        print("== B. paged K/V, same agents and context", flush=True)
        E = Eng(a, {"BONSAI_AGENT_PAGED": "1"}, "paged")
        got = run_set(E, N, G, P, kinds, extra)
        bad += compare("B paged", got, ref, kinds)
        for pi in (ib, t2):
            if E.how.get(pi) != ref_how.get(pi):
                bad += 1
                print(f"  CHECK B reuse kind of {kinds[pi]}: paged {E.how.get(pi)} vs contiguous {ref_how.get(pi)}", flush=True)
        print(f"  AKV at the end: {E.akv()}", flush=True)
        E.e.quit()

    if "C" not in a.skip:
        mb.TOKS = list(toks0)
        mbp = a.small_mb or a.ctx // 32
        print(f"== C. paged K/V, pool {mbp} MiB (one agent's context): requests wait for blocks", flush=True)
        E = Eng(a, {"BONSAI_AGENT_PAGED": "1", "BONSAI_AGENT_KV_MB": str(mbp)}, "paged small pool")
        got = run_set(E, N, 8 * G, P, kinds, None)   # 8x the tokens: each request reserves prompt + max_new, so the pool runs out
        bad += compare("C small pool", got, ref, kinds)
        k = E.akv()
        print(f"  requests that waited for blocks: {E.waits}; AKV {k}", flush=True)
        if E.waits == 0:
            bad += 1
            print("  CHECK C: no request had to wait, the wait path was not exercised", flush=True)
        if k["waiting"] != 0 or k["free"] > k["total"]:
            bad += 1
            print(f"  CHECK C: pool state after the runs is wrong: {k}", flush=True)
        E.e.quit()

    if "D" not in a.skip:
        NC, CC = a.cap_agents, a.cap_ctx
        print(f"== D. capacity: {NC} agents x {CC} context, paged (contiguous would need {NC * CC * 32 / 1024 / 1024:.1f} GB of K/V)", flush=True)
        b = argparse.Namespace(**vars(a)); b.slots = NC; b.ctx = CC
        P2, k2 = sb.prompts(tok, serve, NC, CC, G)
        mb.TOKS = P2
        E = Eng(b, {"BONSAI_AGENT_PAGED": "1", "BONSAI_AGENT_CKPT": "0"}, f"paged {NC}x{CC}")
        E.cmd("AGEMM 1 9")
        together, _ = E.go([(j, j, None) for j in range(NC)], f"{NC} agents at once", G)
        print(f"  AKV after {NC} at once: {E.akv()}; GPU memory {mb.gpu_mem()}", flush=True)
        alone = {}
        for i in range(NC):
            g, _ = E.go([(0, i, None)], f"alone, prompt {i} ({k2[i]})", G)
            alone.update(g)
        bad += compare(f"D {NC}x{CC}", {"x": together}, {"x": alone}, dict(enumerate(k2)))
        E.e.quit()

    print(f"RESULT: {'PASS' if not bad else 'FAIL'} (paged K/V)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
