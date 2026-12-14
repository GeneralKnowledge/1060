#!/usr/bin/env python3
"""Shared-tile attention: planner stress tests and divergence sweep (paper §5c, user 2026-12-13 07:40Z priorities 2-3).

    BONSAI_AGENT_SHATT=1 python3 shatt_stress.py --model 9B-Q2_0.gguf --parts stress,diverge [--dump-ids f.json]

Every check compares each agent's ids with the same prompt run ALONE in the same engine (one column: the planner finds
nothing to share), and records the planner's safety counters (ASCHED sh_verified / sh_invalid: plans re-checked just
before submission / plans dropped because positions or block ids changed; cow: copy-on-write copies of a shared
partial block). Kernels forced to the 16-column GEMM (AGEMM 1 9) so ids do not depend on the number of agents.

stress (shared context --stress-shared tokens, default 8192):
  recycle   small K/V pool (--recycle-mb): 16 agents at once on the pinned shared context, half wait for blocks; blocks
            of finished agents are released and reallocated to waiting agents while others still decode on the shared
            blocks. Every agent vs alone.
  inject    8 agents with ASHINJ: the planner's check is told a change happened after planning on every pass; every
            plan must be dropped (sh_invalid = passes) and every agent must still equal alone (per-agent path).
  gens      two context generations at once: 4 agents on generation 0 (shared), 4 on generation 1 (= generation 0 +
            1024 tokens, built from generation 0's snapshot so it shares its blocks). Every agent vs alone.
  replace   a different shared context of the same length (replaced) and the first half of the shared context
            (shortened, so no prefix entry matches and it is computed privately), each next to agents on the original.
  position  identical text at a different position: 2 agents on the shared context, 2 on [1000 other tokens + the
            same shared text]. Their block ids differ, so the planner must not put them in one run (sh_cols_max).
  midsplit  a second pinned context of shared + 96 tokens (block-aligned, ends inside a 256-position split).
  cow       (CKPT=1 engine) agent 1 saves an entry at S+32 and a checkpoint at S+16; its next turn diverges at S+16, so
            it resumes from the checkpoint inside block S/32, which the entry shares: copy-on-write. Agent 2 continues
            from the entry (the original block) at the same time. Checks: block ids / refcounts (ABLK) before and after, refcount audit + full release (AKVAUDIT),
            cow counter, both agents vs alone, agent 2's state fingerprint vs its solo run before the write.
  groups    two independent 8K contexts, 8 agents each, in one engine: columns contiguous (one run can share one group)
            and interleaved (no two consecutive columns share), against one group of 16. Every agent vs alone; agg /
            per-agent tok/s, Jain, ITL: the cost of the one-run, consecutive-columns planner.
diverge (--div-shared, default 16384; --div-private, default 64,256,1024,2048): 16 agents, fixed common prefix, each
  with its own private history of L tokens (a distinct slice of other text) before its question, then --div-gen
  tokens. Per L: aggregate and per-agent tok/s, decode pass ms, inter-token p50/p95, K/V GB the group required, GB
  not re-read, and useful reuse = not re-read / required.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import autotune as at   # noqa: E402
import pool_pressure as pp   # noqa: E402
import serve   # noqa: E402
import shared_ctx_bench as scb   # noqa: E402

log, pct = pp.log, pp.pct


def engine(a, n, ctx, extra_env=None):
    env = {"BONSAI_AGENT_PAGED": "1", "BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "6", "BONSAI_AGENT_FUSE": "0",
           "BONSAI_AGENT_SHATT": os.environ.get("BONSAI_AGENT_SHATT", "0"),
           "BONSAI_AGENT_SHATT_VW": os.environ.get("BONSAI_AGENT_SHATT_VW", "0")}
    env.update(extra_env or {})
    R = pp.Run(a, n, ctx, env)
    for ln in R.e.lines:
        if "config:" in ln or "paged K/V:" in ln:
            log("  " + ln)
    R.cmd("AGEMM 1 9")
    R.cmd("ASCHED P 0")
    return R


def alone(a, R, prompts, G, tag):
    out = {}
    for i, toks in prompts.items():
        r = scb.wait_done(R, [scb.ask(a, R, i, toks, G, tag=tag)])[0]
        out[i] = r["ids"]
    return out


LAST = {}


def together(a, R, prompts, G, tag):
    s0 = scb.sched(R)
    recs = scb.wait_done(R, [scb.ask(a, R, i, toks, G, tag=tag) for i, toks in prompts.items()])
    s1 = scb.sched(R)
    LAST["lat"] = lat(R, recs)
    return {r["agent"]: r["ids"] for r in recs}, recs, s0, s1


def lat(R, recs):
    """per-agent latency / fairness of one run: tok/s min / median / max, Jain index, inter-token p50 / p95"""
    tps = [r["tok_s"] for r in recs if r["tok_s"]]
    gaps = []
    for r in recs:
        ts = R.gen[r["agent"]][-len(r["ids"]):] if r["ids"] else []
        gaps += [(y - x) * 1e3 for x, y in zip(ts, ts[1:])]
    return {"agg_tok_s": scb.steady(R, recs), "per_agent_tok_s_min_med_max": (min(tps), pct(tps, 50), max(tps)) if tps else None,
            "jain": pp.jain(tps) if tps else None, "itl_p50_ms": round(pct(gaps, 50), 1) if gaps else None,
            "itl_p95_ms": round(pct(gaps, 95), 1) if gaps else None}


def blk(R, a_, k):
    f = R.cmd(f"ABLK {a_} {k}").split()   # OK blk a k id ref
    return (int(f[4]), int(f[5])) if len(f) >= 6 and f[0] == "OK" else None


def verdict(name, ref, got, s0, s1, extra=None):
    ex = [i for i in got if got[i] == ref[i]]
    first = []
    for i in got:
        if got[i] != ref[i]:
            j = next((j for j, (x, y) in enumerate(zip(got[i], ref[i])) if x != y), min(len(got[i]), len(ref[i])))
            first.append((i, j))
    row = {"exp": name, "exact_vs_alone": f"{len(ex)}/{len(got)}", "first_diff": first,
           "sh_plans": scb.d(s0, s1, "sh_plans"), "sh_hit": scb.d(s0, s1, "sh_hit"),
           "sh_cols_mean": round(scb.d(s0, s1, "sh_cols") / scb.d(s0, s1, "sh_hit"), 2) if scb.d(s0, s1, "sh_hit") else 0,
           "sh_verified": scb.d(s0, s1, "sh_verified"), "sh_invalid": scb.d(s0, s1, "sh_invalid"), "cow": scb.d(s0, s1, "cow"),
           "kv_gb_not_reread": round(scb.d(s0, s1, "shatt_gb"), 3), **LAST.pop("lat", {}), **(extra or {})}
    log(f"  {row}")
    return row


def fill(a, R, agent, toks, gen, n):
    r = scb.wait_done(R, [scb.ask(a, R, agent, toks, gen, k=n, tag="fill")])[0]
    R.cmd(f"PPIN {n}")
    return r


def stress(a, tok, rows, dump):
    a.shared, a.evidence, a.text_set = a.stress_shared, 1024, "src"
    shared, extra, tails = scb.build_text(a, tok)
    S, G = len(shared), a.stress_gen
    q = lambda i, base=None: (shared if base is None else base) + tails[i % len(tails)]
    ctx = S + 1024 + 1100 + 512
    ctx += -ctx % 256
    on = os.environ.get("BONSAI_AGENT_SHATT", "0")
    if "recycle" in a.stress:
        log(f"\n== stress recycle: 16 agents on {S} shared tokens, K/V pool {a.recycle_mb} MB")
        rctx = S + 512   # one agent's context must fit the small pool (admission): 8704 tokens = 272 blocks
        try:
            R = engine(a, 16, rctx, {"BONSAI_AGENT_KV_MB": str(a.recycle_mb)})
            fill(a, R, 0, q(0), 8, S)
            P = {i: q(i) for i in range(16)}
            ref = alone(a, R, P, G, "solo")
            got, recs, s0, s1 = together(a, R, P, G, "recycle")
            waited = sorted({e[2] for e in R.events if e[1] == "wait"})
            rows.append(verdict("recycle 16 agents, small pool", ref, got, s0, s1, {"agents_that_waited_for_blocks": len(waited)}))
            dump["recycle"] = {"ref": ref, "got": got}
            R.close()
        except (at.EngineDied, SystemExit) as ex:
            rows.append({"exp": "recycle", "error": str(ex)[:300]})
    if "cow" in a.stress:
        log("\n== stress cow: one agent writes into a shared partial block (checkpoint inside it), another keeps the original")
        try:
            R = engine(a, 4, S + 512, {"BONSAI_AGENT_CKPT": "1"})
            fill(a, R, 0, q(0), 8, S)
            X, Y, Z = list(extra[4000:4064]), list(extra[5000:5100]), list(extra[6000:6060])
            T1 = shared + X + tails[1]
            T2 = shared + X[:16] + Y + tails[2]   # diverges from T1 at S + 16: inside block S/32, which the entry shares
            T3 = shared + X[:32] + Z + tails[3]   # continues from the entry at S + 32 (the original block S/32)
            kb = S // 32
            r1 = R.cmd(f"ASEQ 1 {len(T1)} {','.join(map(str, T1))} K {S + 32} C {S + 16}").split()
            R.ids[1] = []; R.done.discard(1); R.e.tx(f"AGEN 1 {G} -")
            scb.wait_done(R, [{"agent": 1, "t": time.time(), "prompt": len(T1), "reuse": r1[4], "reuse_tok": int(r1[2]), "seq_ms": float(r1[3]), "gen": G, "tag": "t1"}])
            b0 = blk(R, 1, kb)
            ref3 = alone(a, R, {2: T3}, G, "solo")[2]
            fp3 = scb.fingerprint(R, 2, S)
            ref2 = alone(a, R, {3: T2}, G, "solo")[3]
            c0 = scb.sched(R)
            r2 = R.cmd(f"ASEQ 1 {len(T2)} {','.join(map(str, T2))}").split()   # checkpoint reuse at S + 16: copy-on-write here
            b1 = blk(R, 1, kb)
            b2 = blk(R, 2, kb)
            R.ids[1] = []; R.done.discard(1)
            n0 = len(R.e.lines)
            R.cmd(f"AHASHDONE {S}")
            t = time.time()
            R.e.tx(f"AGEN 1 {G} -")
            rec1 = {"agent": 1, "t": t, "prompt": len(T2), "reuse": r2[4], "reuse_tok": int(r2[2]), "seq_ms": float(r2[3]), "gen": G, "tag": "t2"}
            recs = scb.wait_done(R, [rec1, scb.ask(a, R, 2, T3, G, tag="t3")])
            R.cmd("AHASHDONE")
            c1 = scb.sched(R)
            hd = {}
            for ln in R.e.lines[n0:]:
                if ln.startswith("[agents] hash "):
                    f = ln.split(); hd[int(f[2])] = {"pos": int(f[3]), "from": int(f[4]), "kv": f[6], "conv": f[8], "ssm": f[10]}
            got = {r["agent"]: r["ids"] for r in recs}
            row = verdict("cow: write into a shared partial block", {1: ref2, 2: ref3}, got, c0, c1)
            row.update({"reuse_turn2": r2[4], "reuse_other": recs[1]["reuse"], "block_before": b0, "block_after_writer": b1,
                        "block_other": b2, "other_state_vs_solo": hd.get(2) == fp3,
                        "cow_ok": bool(b0 and b1 and b2 and b1[0] != b0[0] and b1[1] == 1 and b2[0] == b0[0] and row["cow"] >= 1)})
            # lifecycle: after the turns end, every reference is accounted for, and once all agents, the checkpoint and the
            # entry let go, every block is back on the free list (the copied block and the original included)
            def audit(arg=""):
                f = R.cmd(f"AKVAUDIT {arg}".strip()).split()   # OK kvaudit bad_ref bad_free nfree nblk held_agents held_entries
                return dict(zip(("bad_ref", "bad_free", "nfree", "nblk", "held_agents", "held_entries"), map(int, f[2:8]))) if f[:2] == ["OK", "kvaudit"] else None
            au0, au1 = audit(), audit("drop")
            row.update({"audit_after_turns": au0, "audit_after_release": au1,
                        "release_ok": bool(au0 and au1 and au0["bad_ref"] == 0 and au0["bad_free"] == 0 and au1["bad_ref"] == 0
                                           and au1["bad_free"] == 0 and au1["nfree"] == au1["nblk"] and au1["held_agents"] == 0
                                           and au1["held_entries"] == 0)})
            log(f"  {row}")
            rows.append(row)
            dump["cow"] = {"ref": {1: ref2, 2: ref3}, "got": got}
            R.close()
        except (at.EngineDied, SystemExit, IndexError, ValueError) as ex:
            rows.append({"exp": "cow", "error": str(ex)[:300]})
    try:
        R = engine(a, 16, ctx)
        fill(a, R, 0, q(0), 8, S)
        if "inject" in a.stress:
            log("\n== stress inject: 8 agents, every plan reported as changed after planning (ASHINJ)")
            P = {i: q(i) for i in range(8)}
            ref = alone(a, R, P, G, "solo")
            R.cmd("ASHINJ 1000000")
            got, recs, s0, s1 = together(a, R, P, G, "inject")
            R.cmd("ASHINJ 0")
            row = verdict("inject: every plan invalidated", ref, got, s0, s1)
            row["all_plans_dropped"] = row["sh_invalid"] == row["sh_hit"] if on == "1" else "n/a (SHATT off)"
            rows.append(row)
            dump["inject"] = {"ref": ref, "got": got}
        if "gens" in a.stress:
            log("\n== stress gens: generation 0 and generation 1 (= 0 + 1024 tokens, sharing 0's blocks) at once")
            g1 = shared + extra[:1024]
            fill(a, R, 8, g1 + tails[8], 8, len(g1))
            P = {i: (q(i) if i < 4 else q(i, g1)) for i in range(8)}
            ref = alone(a, R, P, G, "solo")
            got, recs, s0, s1 = together(a, R, P, G, "gens")
            rows.append(verdict("gens: 4 on gen 0 + 4 on gen 1", ref, got, s0, s1))
            dump["gens"] = {"ref": ref, "got": got}
        if "replace" in a.stress:
            log("\n== stress replace: original / replaced (other text, same length) / shortened (first half, private)")
            other = list(extra[1024:]) + list(reversed(shared))
            rep_ctx, short = other[:S], shared[:S // 2]
            fill(a, R, 9, rep_ctx + tails[9], 8, S)
            P = {0: q(0), 1: q(1), 2: q(2, rep_ctx), 3: q(3, rep_ctx), 4: q(4, short), 5: q(5, short)}
            ref = alone(a, R, P, G, "solo")
            got, recs, s0, s1 = together(a, R, P, G, "replace")
            rows.append(verdict("replace: 2 original + 2 replaced + 2 shortened", ref, got, s0, s1))
            dump["replace"] = {"ref": ref, "got": got}
        if "position" in a.stress:
            log("\n== stress position: the same shared text at position 0 and after 1000 other tokens")
            shifted = list(extra[2048:3048]) + shared
            P = {0: q(0), 1: q(1), 2: q(2, shifted), 3: q(3, shifted)}
            ref = alone(a, R, P, G, "solo")
            got, recs, s0, s1 = together(a, R, P, G, "position")
            row = verdict("position: same text, shifted by 1000", ref, got, s0, s1)
            row["note"] = "sh_cols_mean must be <= 2 (a run never spans both groups)"
            rows.append(row)
            dump["position"] = {"ref": ref, "got": got}
        if "groups" in a.stress:
            log("\n== stress groups: two independent shared contexts, 8 agents each (contiguous / interleaved), vs one group of 16")
            other = list(extra[1024:]) + list(reversed(shared))
            ctxB = other[:S]
            if "replace" not in a.stress:
                fill(a, R, 9, ctxB + tails[9], 8, S)
            ctxs = {"one": lambda i: q(i), "contiguous": lambda i: q(i) if i < 8 else q(i, ctxB),
                    "interleaved": lambda i: q(i) if i % 2 == 0 else q(i, ctxB)}
            refs = {}
            for name, f in ctxs.items():
                P = {i: f(i) for i in range(16)}
                need = {i: t for i, t in P.items() if (i, tuple(t[-80:]), len(t), t[S // 2]) not in refs}
                for i, ids in alone(a, R, need, G, "solo").items():
                    refs[(i, tuple(P[i][-80:]), len(P[i]), P[i][S // 2])] = ids
                ref = {i: refs[(i, tuple(t[-80:]), len(t), t[S // 2])] for i, t in P.items()}
                got, recs, s0, s1 = together(a, R, P, G, f"g_{name}")
                row = verdict(f"groups {name}: 16 agents", ref, got, s0, s1, {"dec_pass_ms": round(scb.d(s0, s1, "dec_ms") / scb.d(s0, s1, "dec_pass"), 1) if scb.d(s0, s1, "dec_pass") else None})
                rows.append(row)
                dump[f"groups_{name}"] = {"ref": ref, "got": got}
        if "midsplit" in a.stress:
            log("\n== stress midsplit: a second pinned context of shared + 96 tokens (ends inside a split)")
            m = shared + extra[3072:3168]
            fill(a, R, 10, m + tails[10], 8, len(m))
            P = {i: q(i, m) for i in range(8)}
            ref = alone(a, R, P, G, "solo")
            got, recs, s0, s1 = together(a, R, P, G, "midsplit")
            rows.append(verdict(f"midsplit: 8 agents on {len(m)} shared", ref, got, s0, s1))
            dump["midsplit"] = {"ref": ref, "got": got}
        R.close()
    except (at.EngineDied, SystemExit) as ex:
        rows.append({"exp": "stress", "error": str(ex)[:300]})


def diverge(a, tok, rows, dump):
    a.shared, a.evidence, a.text_set = a.div_shared, 1024, "src"
    Ls = [int(x) for x in a.div_private.split(",")]
    shared, extra, tails = scb.build_text(a, tok)
    S, G = len(shared), a.div_gen
    need = 16 * max(Ls)
    if len(extra) < need:
        extra = (extra * (need // max(1, len(extra)) + 1))
    ctx = S + max(Ls) + 128 + G + 64
    ctx += -ctx % 256
    log(f"\n== diverge: 16 agents, {S} shared tokens, private history {Ls} tokens each, {G} generated")
    try:
        R = engine(a, 16, ctx)
        fill(a, R, 0, shared + tails[0], 8, S)
        for L in Ls:
            P = {i: shared + list(extra[i * L:(i + 1) * L]) + tails[i % len(tails)] for i in range(16)}
            # synchronised start (val2 lesson: with staggered private prefills, early agents finished their tokens
            # before late ones started, so the sweep measured arrival spread, not divergence): every agent first
            # processes its whole prompt and emits one token; then all continue at once from their live
            # conversations (prompt + that token: only one new position each) and are measured together
            first = scb.wait_done(R, [scb.ask(a, R, i, toks, 1, tag=f"L{L}pre") for i, toks in P.items()])
            P2 = {r["agent"]: P[r["agent"]] + r["ids"][:1] for r in first}
            s0, t0 = scb.sched(R), time.time()
            recs = scb.wait_done(R, [scb.ask(a, R, i, toks, G, tag=f"L{L}") for i, toks in P2.items()])
            s1, t1 = scb.sched(R), time.time()
            gaps = []
            for r in recs:
                ts = R.gen[r["agent"]][-len(r["ids"]):]
                gaps += [(y - x) * 1e3 for x, y in zip(ts, ts[1:])]
            req, nr = scb.d(s0, s1, "kv_gb"), scb.d(s0, s1, "shatt_gb")
            dp, dm = scb.d(s0, s1, "dec_pass"), scb.d(s0, s1, "dec_ms")
            row = {"exp": f"diverge L={L}", "shared_frac_of_context": round(S / (S + L + len(tails[0])), 3),
                   "agg_tok_s": scb.steady(R, recs), "per_agent_tok_s": pct([r["tok_s"] for r in recs if r["tok_s"]], 50),
                   "dec_pass_ms": round(dm / dp, 1) if dp else None,
                   "itl_p50_ms": round(pct(gaps, 50), 1) if gaps else None, "itl_p95_ms": round(pct(gaps, 95), 1) if gaps else None,
                   "kv_gb_required": round(req, 2), "kv_gb_not_reread": round(nr, 2),
                   "useful_reuse": round(nr / req, 3) if req else None,
                   "sh_cols_mean": round(scb.d(s0, s1, "sh_cols") / scb.d(s0, s1, "sh_hit"), 2) if scb.d(s0, s1, "sh_hit") else 0,
                   "sh_invalid": scb.d(s0, s1, "sh_invalid"), "ttft_p95": pct([r["ttft"] for r in recs if r["ttft"]], 95),
                   "reuse": sorted({r["reuse"] for r in recs})}
            log(f"  {row}")
            rows.append(row)
            dump.setdefault("diverge", {})[str(L)] = {str(r["agent"]): r["ids"] for r in recs}
        R.close()
    except (at.EngineDied, SystemExit) as ex:
        rows.append({"exp": "diverge", "error": str(ex)[:300]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--parts", default="stress,diverge")
    ap.add_argument("--stress", default="recycle,inject,gens,replace,position,midsplit")   # also: cow, groups
    ap.add_argument("--stress-shared", type=int, default=8192)
    ap.add_argument("--stress-gen", type=int, default=96)
    ap.add_argument("--recycle-mb", type=int, default=300, help="pool for recycle: shared 256 blocks + room for ~7 agents")
    ap.add_argument("--div-shared", type=int, default=16384)
    ap.add_argument("--div-private", default="64,256,1024,2048")
    ap.add_argument("--div-gen", type=int, default=96)
    ap.add_argument("--dump-ids", default="")
    a = ap.parse_args()
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    rows, dump = [], {"shatt": os.environ.get("BONSAI_AGENT_SHATT", "0")}
    log(f"shatt_stress: SHATT={dump['shatt']} parts {a.parts}")
    if "stress" in a.parts:
        stress(a, tok, rows, dump)
    if "diverge" in a.parts:
        diverge(a, tok, rows, dump)
    if a.dump_ids:
        json.dump(dump, open(a.dump_ids, "w"))
    log("\n## summary")
    for r in rows:
        log("  " + json.dumps(r))
    bad = any("error" in r for r in rows) or any(str(r.get("exact_vs_alone", "1/1")).split("/")[0] != str(r.get("exact_vs_alone", "1/1")).split("/")[1] for r in rows) \
        or any(r.get("all_plans_dropped") is False for r in rows) or any(r.get("cow_ok") is False for r in rows) or any(r.get("release_ok") is False for r in rows) \
        or any(r.get("other_state_vs_solo") is False for r in rows)
    log("\nRESULT: " + ("PARTIAL (see above)" if bad else "DONE"))
    if bad:
        sys.exit(3)   # a failed check fails the run (val3: FAILS=0 did not by itself prove cow_ok / release_ok)


if __name__ == "__main__":
    main()
