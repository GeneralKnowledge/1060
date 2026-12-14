#!/usr/bin/env python3
"""64K shared context / many independent agents (thread "Keep the GPU busy with mixed 64K agents", 2026-12-07).

    python3 shared_ctx_bench.py --model 9B-Q2_0.gguf [--shared 65536] [--agents 16] [--parts fill,scale,mixed,update]

One engine (agent mode, paged K/V, BONSAI_AGENT_FUSE=0, no checkpoints) and one shared context: --shared tokens of this
repository's engine sources, rendered as the start of a user message. Agent 0 prefills it once and saves it as a pinned
prefix snapshot (generation 0: K/V blocks + recurrent state). Every other agent starts from that snapshot: its K/V
blocks are SHARED (refcounted, never copied); only the recurrent state (~50 MB) is copied, and each agent's own
question and answer get private blocks. Parts:

  fill    generation 0: one agent prefills --shared tokens (TTFT = the one-off cost), then decodes at that depth.
  scale   4 / 8 / 16 agents on generation 0, each with its own question, all decoding at once (GEMM trunk forced to the
          16-column kernel, AGEMM 1 9, so ids do not depend on the number of agents): aggregate and per-agent tok/s,
          TTFT, K/V blocks used vs what private 64K contexts would need, GPU busy / idle, bytes read per token.
          Exactness: agents 0-3's ids in every run vs each alone. Then 4 agents with the default kernel policy (speed).
  mixed   different task lengths: all agents run back-to-back tasks for --mixed-seconds (answers of 32..512 tokens,
          private prompts of 64..1536 tokens), under the old scheduler (fifo + 150 ms budget) and the work-conserving one
          (ASCHED P 1 + admission bypass): TTFT p50/p95/max, tokens per agent (Jain), waits for K/V, pool occupancy.
  update  incremental shared-context updates (context generations): while 8 agents decode on generation 0, one agent
          builds generation 1 = generation 0 + --evidence new tokens (only those are prefilled; the old blocks are
          shared), then new agents start on generation 1 while the old ones finish on generation 0; then generation 2.
          Once per scheduler (old / work-conserving): update time, longest decode pause, decode tok/s during the update,
          blocks added per generation. This is also the mixed prefill / decode test.
  equiv   (paper §5c step 2) every agent alone on generation 0 with --equiv-gen tokens, then 4 / 8 / 16 agents together
          with the same budget: EVERY agent's ids vs its own solo run (not only agents 0-3), longer continuations.
  prof    whole-pass GPU profile (needs BONSAI_AGENT_PROFILE=1): 4 and 16 agents decoding together, --prof-passes
          lockstep passes split at every launch, GPU us per kernel name (PROF lines).

--text-set picks the shared text (paper §5c step 3, three prompt sets): src = engine sources in name order (default,
the text of every earlier run), rev = the same files in reverse order, py = Python files first, then C and headers.
--dump-ids FILE writes every run's ids (JSON) so two engines (toggle on / off) can be compared agent by agent.

GPU utilisation: nvidia-smi sampled every 500 ms (utilisation, memory-controller utilisation, power), next to the
engine's own counters (ASCHED): GPU busy time (a pass running), idle time while work was ready (host gaps), decode
weight + K/V bytes per GPU second. Ends with one table and RESULT: DONE / PARTIAL; exactness is reported as
exact / differs (near-tie splits between kernel widths are accepted for joins; here the kernels are forced equal,
so a difference is a finding).
"""
import argparse
import glob
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import autotune as at   # noqa: E402
import pool_pressure as pp   # noqa: E402
import serve   # noqa: E402

log, pct, jain = pp.log, pp.pct, pp.jain

ROLES = [
    ("Logic", "Explain step by step how a waiting request gets its K/V blocks in the paged agent engine."),
    ("Coding", "Write a short Python function that parses the 'A a DONE ...' protocol line into a dict."),
    ("Research", "Which parts of this engine decide how many prefill passes run between two decode passes?"),
    ("Verification", "List three ways the prefix cache could return a wrong snapshot, and what prevents each."),
    ("Planning", "Propose a plan to add a new command to the agent protocol, file by file."),
    ("Tools", "Which environment variables change the agent engine's scheduling? One line each."),
    ("Logic", "Why must snapshot points be rounded down to a prefill boundary?"),
    ("Coding", "Write a C helper that counts the free blocks of the K/V pool by scanning the reference counts."),
    ("Research", "Summarise how the fused passes share one weight read between decode and prefill columns."),
    ("Verification", "What does the engine check after every prefill pass, and why?"),
    ("Planning", "How would you test that two agents never write into the same K/V block?"),
    ("Tools", "Which commands report statistics, and what does each print?"),
    ("Logic", "When is an idle agent's cached conversation reclaimed, and what does its next turn cost?"),
    ("Coding", "Write a Python generator that yields the token ids of 'A a T id' lines for one agent."),
    ("Research", "How does the engine decide between the mat-vec and the GEMM trunk for a pass?"),
    ("Verification", "Which settings are part of the prefix cache key, and why each one?"),
]


class Smi:
    """nvidia-smi every 500 ms: (t, gpu %, memory-controller %, power W, SM clock MHz)"""

    def __init__(self):
        self.s, self.p = [], None
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm",
                                       "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._rd, daemon=True).start()
        except OSError:
            self.p = None

    def _rd(self):
        for ln in self.p.stdout:
            f = [x.strip() for x in ln.split(",")]
            try:
                self.s.append((time.time(), float(f[0]), float(f[1]), float(f[2]), float(f[3])))
            except (ValueError, IndexError):
                pass

    def window(self, t0, t1):
        w = [x for x in self.s if t0 <= x[0] <= t1]
        if not w:
            return {}
        return {"smi_util": round(st.mean(x[1] for x in w)), "smi_mem": round(st.mean(x[2] for x in w)),
                "smi_w": round(st.mean(x[3] for x in w), 1), "smi_sm_mhz": round(st.mean(x[4] for x in w))}

    def close(self):
        if self.p:
            self.p.terminate()


def sched(R):
    f = R.cmd("ASCHED").split()   # OK sched policy p itl x wall .. busy .. key value pairs
    return {f[i]: float(f[i + 1]) for i in range(2, len(f) - 1, 2)}


def d(s0, s1, k):
    return s1.get(k, 0) - s0.get(k, 0)


def window_stats(R, s0, s1, smi, t0, t1, tokens):
    busy = s1["busy"] - s0["busy"]; idle = s1["idle"] - s0["idle"]; wall = (t1 - t0) * 1e3
    dms = s1["dec_ms"] - s0["dec_ms"]; dp = s1["dec_pass"] - s0["dec_pass"]
    kv = s1["kv_gb"] - s0["kv_gb"]
    return {"busy_pct": round(100 * busy / wall, 1) if wall else None, "idle_ready_ms": round(idle), "gap_max_ms": s1["gapmax"],
            "useful_tok_per_busy_s": round(tokens / (busy / 1e3), 1) if busy else None,
            "dec_pass_ms": round(dms / dp, 1) if dp else None, "kv_gb_read": round(kv, 2),
            "kv_gb_not_reread": round(s1.get("shatt_gb", 0) - s0.get("shatt_gb", 0), 2),   # BONSAI_AGENT_SHATT=1
            # in-process config + planner (ASCHED fields; absent in older engines): proves the shared kernel ran
            "engine_paged": s1.get("paged"), "engine_shatt": s1.get("shatt"),
            "sh_plans": d(s0, s1, "sh_plans"), "sh_hit": d(s0, s1, "sh_hit"),
            "sh_cols_mean": round(d(s0, s1, "sh_cols") / d(s0, s1, "sh_hit"), 2) if d(s0, s1, "sh_hit") else 0,
            "sh_splits_mean": round(d(s0, s1, "sh_splits") / d(s0, s1, "sh_hit"), 1) if d(s0, s1, "sh_hit") else 0,
            "kv_gb_shared_read_once": round(d(s0, s1, "sh_once_gb"), 2),
            "kv_gb_actually_read": round(kv - d(s0, s1, "shatt_gb"), 2),
            "launch_tps_tpx_tp": (d(s0, s1, "tps_launch"), d(s0, s1, "tpx_launch"), d(s0, s1, "tp_launch")),
            "dec_gbs": round(((dp * R.weights_gb) + kv) / (dms / 1e3), 1) if dms else None, **smi.window(t0, t1)}


def ask(a, R, i, toks, gen, k=None, tag=""):
    R.ids[i] = []
    R.done.discard(i)
    r = R.cmd(f"ASEQ {i} {len(toks)} {','.join(map(str, toks))}" + (f" K {k}" if k else ""), timeout=1200).split()
    t = time.time()
    R.e.tx(f"AGEN {i} {gen} -")
    return {"agent": i, "t": t, "prompt": len(toks), "reuse": r[4] if len(r) > 4 else "?", "reuse_tok": int(r[2]),
            "seq_ms": float(r[3]), "gen": gen, "tag": tag}


def wait_done(R, recs, timeout=3600, kv_every=0.5):
    t0, last = time.time(), 0
    while any(r["agent"] not in R.done for r in recs):
        R.pump(0.05)
        if time.time() - last >= kv_every:
            R.akv(); last = time.time()
        if time.time() - t0 > timeout:
            raise at.EngineDied("timeout waiting for agents")
    for r in recs:
        i = r["agent"]
        r["ids"] = list(R.ids[i])
        r["ttft"] = R.gen[i][-len(R.ids[i])] - r["t"] if R.ids[i] else None
        ts = R.gen[i][-len(R.ids[i]):] if R.ids[i] else []
        r["end"] = ts[-1] if ts else time.time()
        r["tok_s"] = round((len(ts) - 1) / (ts[-1] - ts[0]), 1) if len(ts) > 2 else None
        r["max_pause"] = round(max([y - x for x, y in zip(ts, ts[1:])] or [0]), 2)
    return recs


def steady(R, recs):
    """aggregate decode tok/s while every agent of the run was generating (first token of the last starter .. first DONE)"""
    a0 = max(R.gen[r["agent"]][-len(r["ids"])] for r in recs if r["ids"])
    a1 = min(r["end"] for r in recs if r["ids"])
    if a1 <= a0 + 0.5:   # nobody overlapped long enough: all tokens over first token .. last token
        a0 = min(R.gen[r["agent"]][-len(r["ids"])] for r in recs if r["ids"]); a1 = max(r["end"] for r in recs if r["ids"])
    n = sum(1 for r in recs for t in R.gen[r["agent"]][-len(r["ids"]):] if a0 <= t <= a1)
    return round(n / (a1 - a0), 1) if a1 > a0 else None


def kv_peak(R, t0, t1):
    w = [k for k in R.kv if t0 <= k[0] <= t1]
    return (min(k[1] for k in w), w[0][2]) if w else (None, None)


def fingerprint(R, i, frm):
    """AHASH: FNV-1a of agent i's K/V positions [frm, pos), conv slots and DeltaNet state (read-only); None if unsupported"""
    f = R.cmd(f"AHASH {i} {frm}").split()   # OK hash a pos from kv <h> conv <h> ssm <h>
    if len(f) < 11 or f[0] != "OK":
        return None
    return {"pos": int(f[3]), "from": int(f[4]), "kv": f[6], "conv": f[8], "ssm": f[10]}


def idfp(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def build_text(a, tok):
    """the shared context: this repository's engine sources (repository analysis), rendered as the start of a user message"""
    files = sorted(glob.glob(os.path.join(HERE, "*.h")) + glob.glob(os.path.join(HERE, "*.c")) + glob.glob(os.path.join(HERE, "*.py")))
    if a.text_set == "rev":
        files = files[::-1]
    elif a.text_set == "py":
        files = [f for f in files if f.endswith(".py")] + [f for f in files if not f.endswith(".py")]
    body, ids = "", []
    for f in files:
        try:
            body += f"\n\n===== {os.path.basename(f)} =====\n" + open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if len(body) > a.shared * 6:
            break
    split = "\x00SPLIT\x00"
    r = serve.render_fallback([{"role": "user", "content": "Repository under review:\n" + body + split + "QUESTION"}], enable_thinking=False)
    head = r[:r.index(split)]
    ids = tok.encode(head)
    need = a.shared + (3 * a.evidence + 1536 if ("mixed" in a.parts or "update" in a.parts) else 0)
    if len(ids) < need:
        raise SystemExit(f"shared text too short: {len(ids)} tokens < {need}")
    shared, extra = ids[:a.shared], ids[a.shared:]
    tail = r[r.index(split) + len(split):]   # 'QUESTION<|im_end|>\n<|im_start|>assistant\n...'
    tails = []
    for role, q in ROLES:
        tails.append(tok.encode(f"\n\n[{role} agent] " + q + tail.replace("QUESTION", ""), special=True))
    return shared, extra, tails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shared", type=int, default=65536, help="shared context tokens (multiple of 32)")
    ap.add_argument("--evidence", type=int, default=1024, help="tokens added per context generation")
    ap.add_argument("--private", type=int, default=2048, help="private tokens per agent (question + answer + task text)")
    ap.add_argument("--agents", default="16,12,8", help="engine sizes to try, first that starts")
    ap.add_argument("--parts", default="fill,scale,mixed,update")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--mixed-seconds", type=int, default=75)
    ap.add_argument("--text-set", choices=("src", "rev", "py"), default="src")
    ap.add_argument("--equiv-gen", type=int, default=512, help="tokens per agent in the equiv part")
    ap.add_argument("--equiv-widths", default="4,8,16")
    ap.add_argument("--prof-passes", type=int, default=24)
    ap.add_argument("--dump-ids", default="", help="write every run's ids here (JSON)")
    a = ap.parse_args()
    a.shared -= a.shared % 32
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    t = time.time()
    shared, extra, tails = build_text(a, tok)
    log(f"shared_ctx_bench: text set {a.text_set}, shared {len(shared)} tokens (tokenized in {time.time() - t:.0f} s), {len(tails)} agent questions "
        f"({min(map(len, tails))}-{max(map(len, tails))} tokens), parts {a.parts}")
    ctx = a.shared + 2 * a.evidence + a.private
    ctx += -ctx % 256
    R = None
    base_env = {"BONSAI_AGENT_PAGED": "1", "BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "4", "BONSAI_AGENT_FUSE": "0"}
    # autotune.Engine drops BONSAI_* from the caller's environment: pass the shared-tile toggle through explicitly
    base_env["BONSAI_AGENT_SHATT"] = os.environ.get("BONSAI_AGENT_SHATT", "0")
    base_env["BONSAI_AGENT_SHATT_VW"] = os.environ.get("BONSAI_AGENT_SHATT_VW", "0")   # variable-width shared tile
    if "prof" in a.parts:
        base_env["BONSAI_AGENT_PROFILE"] = "1"
    for n in map(int, a.agents.split(",")):
        try:
            R = pp.Run(a, n, ctx, base_env)
            break
        except (at.EngineDied, SystemExit) as ex:
            log(f"  {n} agents x {ctx} do not start: {str(ex)[:200]}")
            time.sleep(2)
    if R is None:
        log("RESULT: FAIL (engine does not start)")
        return
    plan = [ln for ln in R.e.lines if "plan:" in ln or "paged K/V:" in ln or "per agent" in ln or "shared-tile" in ln or "SHATT" in ln]
    for ln in plan:
        log("  " + ln)
    R.weights_gb = 0.0
    for ln in R.e.lines:
        if "(weights " in ln:
            try:
                R.weights_gb = float(ln.split("(weights ")[1].split(")")[0])
            except (IndexError, ValueError):
                pass
    N, blk_tok = R.n, 32
    log(f"engine: {N} agents x {ctx} context, pool {R.pool[1] if R.pool else '?'} tokens; weights {R.weights_gb} GB")
    smi = Smi()
    rows, res = [], {"agents": N, "ctx": ctx, "pool_tokens": R.pool[1] if R.pool else None}
    dump = {"shatt": base_env["BONSAI_AGENT_SHATT"], "text_set": a.text_set, "shared": len(shared), "runs": {}, "fp": {}}
    S0 = len(shared)
    def fp_run(run, agents, at_done=None):   # state fingerprints, private positions only (shared blocks are one copy)
        d_ = dump["fp"].setdefault(run, {})
        for i in agents:
            d_[str(i)] = at_done.get(i) if at_done is not None else fingerprint(R, i, S0)
        return d_

    def done_hashes(n0):   # "[agents] hash a pos from kv <h> conv <h> ssm <h>" printed by the engine at each DONE (AHASHDONE)
        out = {}
        for ln in R.e.lines[n0:]:
            if ln.startswith("[agents] hash "):
                f = ln.split()
                out[int(f[2])] = {"pos": int(f[3]), "from": int(f[4]), "kv": f[6], "conv": f[8], "ssm": f[10]}
        return out
    q = lambda i: shared + tails[i % len(tails)]
    try:
        R.cmd("AGEMM 1 9")   # every pass on the 16-column GEMM: ids independent of the number of agents
        R.cmd("ASCHED P 0")
        # ---- fill: generation 0 ----
        if True:   # generation 0 is needed by every other part
            log(f"\n== fill: agent 0 prefills the {len(shared)}-token shared context once (generation 0)")
            s0, t0 = sched(R), time.time()
            r = wait_done(R, [ask(a, R, 0, q(0), a.gen, k=len(shared), tag="fill")])[0]
            s1, t1 = sched(R), time.time()
            R.cmd(f"PPIN {len(shared)}")
            pl = R.cmd("PLIST")
            ref0 = r["ids"]
            dump["runs"]["fill"] = {"0": ref0}
            t = time.time()
            dump["fp"]["prefix"] = {"0": fingerprint(R, 0, 0)}   # the whole shared context's K/V as agent 0 wrote it
            log(f"  prefix fingerprint ({time.time() - t:.1f} s): {dump['fp']['prefix']['0']}")
            row = {"exp": "fill 1 agent", "ttft_s": round(r["ttft"], 1), "agg_tok_s": r["tok_s"], "per_agent_tok_s": r["tok_s"],
                   "used_blocks": s1["used"], **window_stats(R, s0, s1, smi, t0, t1, len(r["ids"]))}
            log(f"  {row}\n  prefix entries: {pl}")
            rows.append(row)
        refs = {0: ref0}
        if "scale" in a.parts:
            log("\n== alone references (agents 1-3 on generation 0, one at a time)")
            for i in (1, 2, 3):
                r = wait_done(R, [ask(a, R, i, q(i), a.gen, tag="ref")])[0]
                refs[i] = r["ids"]
                dump["runs"].setdefault("ref", {})[str(i)] = r["ids"]
                fp_run("ref", [i])
                log(f"  agent {i}: reuse {r['reuse']} {r['reuse_tok']} ({r['seq_ms']:.0f} ms), TTFT {r['ttft']:.2f} s, {r['tok_s']} tok/s")
            for k, mode in [(4, "exact"), (8, "exact"), (16, "exact"), (4, "default")]:
                if k > N:
                    log(f"\n== {k} agents: engine has {N}, skipped")
                    rows.append({"exp": f"{k} agents ({mode})", "error": f"engine started with {N}"})
                    continue
                if mode == "default":
                    R.cmd("AGEMM 5 0")
                log(f"\n== {k} agents on the shared context ({mode} kernels)")
                s0, t0 = sched(R), time.time()
                recs = wait_done(R, [ask(a, R, i, q(i), a.gen, tag=f"s{k}") for i in range(k)])
                s1, t1 = sched(R), time.time()
                free_min, total = kv_peak(R, t0, t1)
                used_peak = total - free_min if total else None
                private_equiv = sum((r["prompt"] + r["gen"] + 1 + blk_tok - 1) // blk_tok for r in recs)
                ex = [recs[i]["ids"] == refs[i] for i in range(min(4, k))]
                dump["runs"][f"s{k}_{mode}"] = {str(r["agent"]): r["ids"] for r in recs}
                fp_run(f"s{k}_{mode}", range(k))
                tt = [r["ttft"] for r in recs if r["ttft"] is not None]
                row = {"exp": f"{k} agents ({mode})", "agg_tok_s": steady(R, recs),
                       "per_agent_tok_s": pct([r["tok_s"] for r in recs if r["tok_s"]], 50),
                       "ttft_p50": pct(tt, 50), "ttft_p95": pct(tt, 95), "ttft_max": pct(tt, 100),
                       "state_copy_ms_p50": pct([r["seq_ms"] for r in recs], 50), "reuse": sorted({r["reuse"] for r in recs}),
                       "used_blocks_peak": used_peak, "private_ctx_blocks": private_equiv,
                       "mem_saved_gb": round((private_equiv - (used_peak or 0)) * 32 * 32768 / 2**30, 2) if used_peak else None,
                       "exact_vs_alone": f"{sum(ex)}/{len(ex)}" if mode == "exact" else "n/a (default kernels)",
                       **window_stats(R, s0, s1, smi, t0, t1, sum(len(r["ids"]) for r in recs))}
                log(f"  {row}")
                rows.append(row)
                if mode == "default":
                    R.cmd("AGEMM 1 9")
        # ---- every agent vs its own solo run, longer continuations (paper §5c step 2) ----
        if "equiv" in a.parts:
            G = a.equiv_gen
            log(f"\n== equiv: every agent alone ({N} agents, {G} tokens each, one at a time)")
            solo = {}
            for i in range(N):
                r = wait_done(R, [ask(a, R, i, q(i), G, tag="solo")])[0]
                solo[i] = r["ids"]
                f_ = fp_run("solo", [i])[str(i)]
                log(f"  agent {i} alone: {len(r['ids'])} tokens, {r['tok_s']} tok/s, ids {idfp(r['ids'])}, state {f_}")
            dump["runs"]["solo"] = {str(i): v for i, v in solo.items()}
            for k in map(int, a.equiv_widths.split(",")):
                if k > N:
                    continue
                log(f"\n== equiv: {k} agents together, {G} tokens each, every agent vs alone")
                hd = R.cmd(f"AHASHDONE {S0}")   # fingerprint each agent as it finishes (its blocks may be reclaimed after)
                n0 = len(R.e.lines)
                s0, t0 = sched(R), time.time()
                recs = wait_done(R, [ask(a, R, i, q(i), G, tag=f"e{k}") for i in range(k)])
                s1, t1 = sched(R), time.time()
                R.cmd("AHASHDONE")
                dump["runs"][f"e{k}"] = {str(r["agent"]): r["ids"] for r in recs}
                fe = fp_run(f"e{k}", range(k), at_done=done_hashes(n0) if hd.startswith("OK") else None)
                st_ex = [fe.get(str(r["agent"])) is not None and fe.get(str(r["agent"])) == dump["fp"]["solo"].get(str(r["agent"])) for r in recs]
                for r in recs:
                    log(f"    agent {r['agent']}: ids {idfp(r['ids'])} (alone {idfp(solo[r['agent']])}), state {fe.get(str(r['agent']))}")
                ex, first = [], []
                for r in recs:
                    ref = solo[r["agent"]]
                    ex.append(r["ids"] == ref)
                    if r["ids"] != ref:
                        j = next((j for j, (x, y) in enumerate(zip(r["ids"], ref)) if x != y), min(len(r["ids"]), len(ref)))
                        first.append((r["agent"], j))
                tt = [r["ttft"] for r in recs if r["ttft"] is not None]
                row = {"exp": f"equiv {k} agents x {G}", "agg_tok_s": steady(R, recs),
                       "per_agent_tok_s": pct([r["tok_s"] for r in recs if r["tok_s"]], 50),
                       "ttft_p50": pct(tt, 50), "ttft_p95": pct(tt, 95), "ttft_max": pct(tt, 100),
                       "exact_vs_alone": f"{sum(ex)}/{len(ex)}", "first_diff_agent_pos": first,
                       "state_exact_vs_alone": f"{sum(st_ex)}/{len(st_ex)}",
                       "tokens": sum(len(r["ids"]) for r in recs),
                       **window_stats(R, s0, s1, smi, t0, t1, sum(len(r["ids"]) for r in recs))}
                log(f"  {row}")
                rows.append(row)
        # ---- whole-pass profile: 4 vs 16 agents (fixed-cost hypothesis: the shared tile is always 64 rows) ----
        if "prof" in a.parts:
            for k in (4, 16):
                if k > N:
                    continue
                log(f"\n== prof: {k} agents, {a.prof_passes} lockstep passes split at every launch")
                recs = [ask(a, R, i, q(i), 96, tag=f"p{k}") for i in range(k)]
                tw = time.time()
                while min(len(R.ids[r["agent"]]) for r in recs) < 8 and time.time() - tw < 600:   # all decoding
                    R.pump(0.05)
                p = R.cmd(f"APROF {a.prof_passes}")
                log(f"  {p}")
                wait_done(R, recs)
                R.e.tx("APROF")
                prof, tw = [], time.time()
                while time.time() - tw < 60:
                    while not R.reply:
                        R._line(1.0)
                    ln = R.reply.pop(0)
                    if ln.startswith("OK prof") or ln.startswith("ERR"):
                        prof.append(ln)
                        break
                    prof.append(ln)
                for ln in prof:
                    log(f"  {ln}")
                rows.append({"exp": f"prof {k} agents", "prof_lines": len(prof)})
        # ---- mixed task lengths, old vs work-conserving scheduler ----
        if "mixed" in a.parts:
            gens, privs = [32, 64, 128, 512], [0, 64, 512, 1536]
            for pol in ("old", "wc"):
                R.cmd("ASCHED P 1 250 16 128" if pol == "wc" else "ASCHED P 0")
                R.cmd("ASCHED A 5000" if pol == "wc" else "ASCHED A 0")
                R.cmd("ASCHED S 512 50")   # tasks with > 512 private tokens left count as long (wc: >= 50% of prefill passes when both wait)
                log(f"\n== mixed task lengths, {N} agents, {a.mixed_seconds} s, scheduler {pol}")
                s0, t0 = sched(R), time.time()
                until, recs, cur, c = t0 + a.mixed_seconds, [], {}, 0
                def start(i):
                    nonlocal c
                    g, p = gens[(i + c) % 4], privs[(i * 3 + c) % 4]
                    c += 1
                    toks = shared + extra[3 * a.evidence: 3 * a.evidence + p][:max(0, a.private - g - len(tails[i % len(tails)]) - 8)] + tails[i % len(tails)]
                    cur[i] = ask(a, R, i, toks, g, tag=pol)
                for i in range(N):
                    start(i)
                last = 0
                while cur:
                    R.pump(0.05)
                    if time.time() - last >= 0.5:
                        R.akv(); last = time.time()
                    for i in list(cur):
                        if i in R.done:
                            r = wait_done(R, [cur.pop(i)])[0]
                            recs.append(r)
                            if time.time() < until:
                                start(i)
                s1, t1 = sched(R), time.time()
                tt = [r["ttft"] for r in recs if r["ttft"] is not None]
                per = [sum(len(r["ids"]) for r in recs if r["agent"] == i) for i in range(N)]
                w, still = pp.waits(R, t0, t1)
                free_min, total = kv_peak(R, t0, t1)
                kvw = [k for k in R.kv if t0 <= k[0] <= t1]
                row = {"exp": f"mixed lengths ({pol})", "tasks": len(recs), "agg_tok_s": round(sum(per) / (t1 - t0), 1),
                       "ttft_p50": pct(tt, 50), "ttft_p95": pct(tt, 95), "ttft_max": pct(tt, 100),
                       "ttft_long_answer_p95": pct([r["ttft"] for r in recs if r["gen"] >= 512 and r["ttft"]], 95),
                       "ttft_big_task_p95": pct([r["ttft"] for r in recs if r["prompt"] - len(shared) > 1000 and r["ttft"]], 95),
                       "tokens_min": min(per), "tokens_max": max(per), "jain": jain(per), "max_pause_s": max(r["max_pause"] for r in recs),
                       "waited": len(w) + still, "wait_p95_s": pct(w, 95), "wait_max_s": pct(w, 100),
                       "pool_occupancy_avg": round(st.mean(1 - k[1] / k[2] for k in kvw), 3) if kvw else None, "free_min": free_min,
                       "bypass": s1["bypass"] - s0["bypass"], "pf_long_short": (s1["pf_long"] - s0["pf_long"], s1["pf_short"] - s0["pf_short"]),
                       **window_stats(R, s0, s1, smi, t0, t1, sum(per))}
                log(f"  {row}")
                rows.append(row)
        # ---- incremental shared-context updates (context generations) = mixed prefill / decode ----
        if "update" in a.parts and N >= 9:
            for gi, pol in enumerate(("old", "wc")):
                R.cmd("ASCHED P 1 250 16 128" if pol == "wc" else "ASCHED P 0")
                R.cmd("ASCHED A 0")
                ev = extra[gi * a.evidence:(gi + 1) * a.evidence]   # a different update per scheduler (no reuse of the other's snapshot)
                ev2 = extra[2 * a.evidence: 3 * a.evidence] if gi == 0 else list(reversed(extra[2 * a.evidence: 3 * a.evidence]))
                gen1, gen2 = shared + ev, shared + ev + ev2
                log(f"\n== context generations ({pol} scheduler): 8 agents decode 512 on generation 0 while agent 8 builds generation 1 (+{len(ev)}), then 2")
                s0, t0 = sched(R), time.time()
                R.akv(); u0 = sched(R)["used"]
                old = [ask(a, R, i, q(i), 512, tag="gen0") for i in range(8)]
                tw = time.time()
                while time.time() - tw < 2.0:   # let them get going (pump: token times are read times)
                    R.pump(0.05)
                tu = tus = time.time()
                up1 = wait_done(R, [ask(a, R, 8, gen1 + tails[8], 1, k=len(gen1), tag="gen1")])[0]
                t_up1 = time.time() - tu
                R.akv(); u1 = sched(R)["used"]
                tu = time.time()
                up2 = wait_done(R, [ask(a, R, 8, gen2 + tails[9], 1, k=len(gen2), tag="gen2")])[0]
                t_up2 = time.time() - tu
                R.akv(); u2 = sched(R)["used"]
                new = [ask(a, R, 9 + j, (gen1 if j < 2 else gen2) + tails[10 + j], 64, tag="gen12") for j in range(min(4, N - 9))]
                wait_done(R, old + new)
                s1, t1 = sched(R), time.time()
                pl = R.cmd("PLIST")
                dec = [t for r in old for t in R.gen[r["agent"]][-len(r["ids"]):]]
                tue = tus + t_up1 + t_up2
                during = sum(1 for t in dec if tus <= t <= tue) / max(0.1, tue - tus)
                row = {"exp": f"generations ({pol})", "update1_s": round(t_up1, 1), "update2_s": round(t_up2, 1),
                       "update_tok": len(ev), "update_reuse": (up1["reuse"], up1["reuse_tok"], up2["reuse"], up2["reuse_tok"]),
                       "blocks_gen1": u1 - u0, "blocks_gen2": u2 - u1, "new_agents_reuse": [(r["reuse"], r["reuse_tok"]) for r in new],
                       "dec_tok_s_during_update": round(during, 1), "old_max_pause_s": max(r["max_pause"] for r in old),
                       "old_tok_s_p50": pct([r["tok_s"] for r in old if r["tok_s"]], 50),
                       "new_ttft_max": pct([r["ttft"] for r in new if r["ttft"]], 100), "prefix_entries": pl,
                       **window_stats(R, s0, s1, smi, t0, t1, sum(len(r["ids"]) for r in old + new))}
                log(f"  {row}")
                rows.append(row)
    except (at.EngineDied, AssertionError) as ex:
        log(f"  FAILED {str(ex)[:300]}")
        rows.append({"exp": "error", "error": str(ex)[:300]})
    smi.close()
    if a.dump_ids:
        with open(a.dump_ids, "w") as f:
            json.dump(dump, f)
        log(f"ids written to {a.dump_ids}")
    try:
        R.close()
    except Exception:
        pass
    log("\n## Shared-context summary")
    log(f"engine {N} agents x {ctx}, pool {res['pool_tokens']} tokens, shared context {len(shared)} tokens")
    cols = ["exp", "agg_tok_s", "per_agent_tok_s", "ttft_p50", "ttft_p95", "ttft_max", "used_blocks_peak", "private_ctx_blocks", "mem_saved_gb",
            "exact_vs_alone", "state_exact_vs_alone", "launch_tps_tpx_tp", "sh_cols_mean", "sh_splits_mean", "busy_pct", "idle_ready_ms", "gap_max_ms", "dec_pass_ms", "dec_gbs", "smi_util", "smi_mem", "jain", "waited",
            "max_pause_s", "update1_s", "blocks_gen1", "dec_tok_s_during_update", "old_max_pause_s"]
    log("| " + " | ".join(cols) + " |")
    log("|" + "---|" * len(cols))
    for r in rows:
        log("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    ex = [r["exact_vs_alone"].split("/") for r in rows if str(r.get("exact_vs_alone", "")).split("/")[0].isdigit()]
    sx = [r["state_exact_vs_alone"].split("/") for r in rows if "state_exact_vs_alone" in r]
    bad = any("error" in r for r in rows) or any(x[0] != x[1] for x in ex + sx)
    log("\nRESULT: " + ("PARTIAL (an experiment failed or ids differ from alone; see above)" if bad else "DONE"))


if __name__ == "__main__":
    main()
