#!/usr/bin/env python3
"""Autotune the no-CUDA Bonsai server engine (bonsai_serve) for this GPU and this model.

    python3 autotune.py --model 9B-Q2_0.gguf --mtp 9B-PQ2_0-MTP.gguf [--quick] [--rounds N]

Steps (AUTOTUNE.md has the details):
  1. machine   GPU name/driver/VRAM (nvidia-smi), model ids -> the profile key (tune_key.py)
  2. fit       largest context that fits: the engine's own cap, VRAM measured at two context sizes
               (fixed + per-token cost), a start at the chosen size and a long-prompt fill
  3. baseline  the engine's built-in defaults at that context: reference ids for 4 prompts (English,
               code, French, Chinese) and a long prompt, decode tok/s and prompt tok/s
  4. tune      one knob at a time (coordinate descent). Per knob, ROUNDS rounds; each round starts a fresh
               engine for the incumbent and for every candidate value, in alternating order (interleaved
               A/B, as hetero/stage1/run_ab.sh). A candidate wins on the median of per-round paired gains,
               if it is faster in every round (2 rounds) or most rounds (3+), by at least --min-gain, with
               no prompt language slower by more than 2%. Output gate (user rule 2026-12-06): its ids must
               equal the reference ids for every prompt, or split only at a near-tie (serve_check.tie_report:
               top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2). Nothing lossy is tried
               (no layer skip, no head-vocab trim, no coarser scales).
  5. confirm   defaults vs the tuned settings, interleaved, both workloads
  6. profile   ~/.local/share/bonsai/profiles/<key>.json (BONSAI_PROFILE_DIR overrides), which serve.py
               loads at start; also copied into the run directory with report.md and trials.jsonl

BONSAI_SERVE_EXE=<program> replaces the engine (serve_selftest/fake_engine.py for a CPU dry run).
"""
import argparse
import json
import math
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve           # noqa: E402  tokenizer + chat template (checked against llama.cpp)
import serve_check     # noqa: E402  Eng protocol client, probe(), tie_report()
import tune_key        # noqa: E402

# Knobs of bonsai_serve, all lossless by construction (kernel variants, scheduling, drafting); "default" is the
# engine's built-in value. workload: which measurement decides. needs: "mtp" (only with an MTP model),
# "pf" (only while batched prefill is on). quick: the candidates tried with --quick.
KNOBS = [
    dict(name="NVP_WAIT_US", default="50", cands=["0", "20", "100"], quick=["0", "100"], workload="both",
         what="host wait: sleep-poll interval in us (0 = spin)"),
    dict(name="BONSAI_ND", default="2", cands=["1", "off"], quick=["1"], workload="decode", needs="mtp",
         what="MTP drafts per pass (off = no MTP layer)"),
    dict(name="BONSAI_DRAFT_VOCAB", default="", cands=["32768", "65536"], quick=["32768"], workload="decode", needs="mtp", optin=True,
         what="draft head scores only ids < N (+ specials); output unchanged, but acceptance drops on French/Chinese, "
              "so it is tried only when named in --knobs (user review 2026-12-06: not a default)"),
    dict(name="BONSAI_PREFILL", default="16", cands=["8", "0"], quick=["8"], workload="prefill",
         what="prompt tokens per batched-prefill pass (0 = 4-token passes)"),
    dict(name="BONSAI_PF_WR", default="4", cands=["1", "2"], quick=["2"], workload="prefill", needs="pf",
         what="row groups per prefill GEMM CTA"),
    dict(name="BONSAI_PF_PREP_G", default="1", cands=["0", "2", "4"], quick=["2"], workload="prefill", needs="pf",
         what="CTAs per 4096 chunk in the prefill prep"),
    dict(name="BONSAI_PREP2", default="8", cands=["0"], quick=[], workload="prefill", needs="pf",
         what="0 = the prefill prep on 1 CTA per chunk (bonsai_serve uses k_prep2 only in the prefill builder; its "
              "multi-column decode never reads BONSAI_PREP2 or BONSAI_ADD_R, so those are not decode knobs here)"),
    dict(name="BONSAI_PF_PREP", default="3", cands=["2"], quick=[], workload="prefill", needs="pf",
         what="prefill prep kernel version"),
    dict(name="BONSAI_PF_DELTA", default="4", cands=["2", "1", "3"], quick=[], workload="prefill", needs="pf",
         what="prefill DeltaNet kernel version"),
    dict(name="BONSAI_MTP_PICK", default="1", cands=["0"], quick=[], workload="decode", needs="mtp",
         what="MTP draft head on the accepted column only (0 = all columns)"),
    dict(name="BONSAI_SV_PREP", default="3", cands=["1"], quick=[], workload="decode",
         what="decode prep kernel (3 = 64x64 FWHT k_prep_cols3, 1 = k_prep_cols)"),
    dict(name="BONSAI_FUSE_DELTA", default="1", cands=["0"], quick=[], workload="decode",
         what="decode conv + DeltaNet fused (0 = two kernels)"),
    dict(name="BONSAI_SV_ATT", default="2", cands=["1"], quick=[], workload="decode",
         what="decode attention (2 = tiled k_attn_fl16, 1 = split)"),
    dict(name="BONSAI_SV_GEMV", default="", cands=["hb"], quick=[], workload="decode",
         what="trunk mat-vecs with half a block per lane (fewer registers)"),
    dict(name="BONSAI_PF_ATT", default="3", cands=["2", "1"], quick=[], workload="prefill", needs="pf",
         what="prefill attention (2 = tiled, K/V read once per pass; 1 = split; 3 = tiled with V staged in shared memory)"),
    dict(name="NVP_L1", default="1", cands=["0"], quick=[], workload="both",
         what="L1 caching of global loads in every QMD"),
]

# Env variables the engine reads that are NOT speed knobs to search, with the reason. autotune.py scans the engine
# sources at start; a variable in neither table is reported as a NEW KNOB (in the log and report.md), so a feature
# added to the engine cannot be silently left out of tuning.
NOT_TUNED = {
    "BONSAI_MTP": "model file (the MTP GGUF), not a setting", "BONSAI_KV": "fp16 KV validated; 32 only doubles KV memory",
    "BONSAI_NCK": "prompt-reuse checkpoints: memory for reuse, not speed (stays 4)",
    "BONSAI_PF_R4": "only with BONSAI_PREFILL <= 8", "BONSAI_SV_DEBUG": "debug", "BONSAI_SV_PROFILE": "debug",
    "BONSAI_SERVE_TRACE": "debug", "BONSAI_DUMP": "debug", "BONSAI_PROFILE": "debug", "BONSAI_PF_PROFILE": "debug",
    "BONSAI_SKIP_LAYERS": "lossy (user rule)", "BONSAI_HEAD_VOCAB": "lossy (user rule)", "BONSAI_HEAD_TAIL0": "lossy (user rule)",
    "BONSAI_PF_SCALE": "lossy: per-64 prompt activation scales, default for Q2_0 by user decision (quality checked: TUNE_RESULTS run 12); 32 reverts",
    "BONSAI_SV_SCALE": "lossy: per-64 decode mat-vec scales; agent-mode default for Q2_0 by user decision 2026-12-13 (lossy_eval bundle 3), single-stream opt-in; 32 reverts",
    "BONSAI_UPSKIP_T": "lossy quality-only experiment (failed Tier 1, lossy_eval bundle 1)", "BONSAI_IMPORTANCE": "bench tool", "BONSAI_REPEAT": "bench tool",
    "BONSAI_PF_SCALE_GEMM32": "experiment isolation only", "BONSAI_PASS_LOG": "debug (identity tests)",
    "BONSAI_ND_DEPTH0": "B1 depth-0 arm, opt-in until its A/B", "BONSAI_ND_D0_MIN": "B1 hysteresis", "BONSAI_ND_D0_MARGIN": "B1 hysteresis",
    "BONSAI_ND_D0_PROBE": "B1 probe interval", "BONSAI_ND_D0_T1": "B1 start estimate",
    "BONSAI_K2": "K2 prompt-lookup drafts, opt-in until its A/B", "BONSAI_K2_MIN": "K2 match length",
    "BONSAI_PF_NARROW": "default 1 by user decision 2026-12-13 (faster prompts, layout-invariant checkpoints; near-tie splits only); 0 reverts",
    "BONSAI_AGENT_SHATT_VW": "default 1 with STA (exact, 0 reverts)",
    "BONSAI_AGENTS": "throughput stage", "BONSAI_AGENT_CTX": "throughput stage", "BONSAI_AGENT_RING": "A/B only (5 = old ring)",
    "BONSAI_PREFIX_SLOTS": "shared-prefix cache size (memory)", "BONSAI_PREFIX_CTX": "shared-prefix cache size (memory)",
    "BONSAI_VRAM_RESERVE_MB": "fit step (--reserve-mib)", "BONSAI_REPACK_THREADS": "load time only", "BONSAI_GPU_REPACK": "load time only",
    "BONSAI_SV_RING": "27B state layout", "BONSAI_EMB_VRAM": "27B embedding placement (memory)", "BONSAI_ARENA_MB": "27B arenas (memory)",
    "NVP_ALLOW_UNTESTED_DRIVER": "safety guard", "NVP_ALLOW_LOCAL": "safety guard", "NVP_KIND": "page kind (fault risk)",
    "NVP_GPU": "GPU index", "BONSAI_PTQ1_ADD": "bonsai_pascal only",
    "BONSAI_ADD_R": "bonsai_pascal decode only (bonsai_serve includes hetero_opts.h but its decode never reads it)",
    "BONSAI_MTP_Q4": "validated default (tune run 7: 4-bit MTP layer, ids exact); 0 = Q8 A/B only",
    "BONSAI_ND_ADAPT": "validated default (2026-12-07 A/B, ids exact): drafts per pass 1<->2 from acceptance and pass times; makes BONSAI_ND moot unless 0",
    "BONSAI_AGENT_CKPT": "throughput mode: turn-boundary checkpoints (memory for reuse)",
    "BONSAI_AGENT_PICK_MS": "throughput mode: host-pick wait (sampled requests), not a greedy speed knob",
    "BONSAI_AGENT_GEMM_MIN": "agent engine: GEMM trunk from n agents (scale_bench crossover sets the default)",
    "BONSAI_AGENT_GEMM_PAD": "agent engine: GEMM tile padding (scale_bench)",
    "BONSAI_AGENT_KV_MB": "agent engine: paged K/V pool size (memory, not speed)",
    "BONSAI_AGENT_MARGIN_MB": "agent engine: VRAM admission margin (memory, not speed)",
    "BONSAI_AGENT_PAGED": "agent engine: paged K/V (opt-in, A/B in run_paged.sh)",
    "BONSAI_AGENT_CHUNK": "agent engine: prefill chunk per joiner (run_join.sh compares; pass via --agent-env)",
    "BONSAI_AGENT_FIFO": "agent engine: chunk policy each/fifo (run_join.sh compares; pass via --agent-env)",
    "BONSAI_AGENT_CHUNK_MS": "agent engine: adaptive prefill chunk budget (run_join.sh compares; pass via --agent-env)",
    "BONSAI_AGENT_FOLLOW": "agent engine: shared system prompt in flight (default on; run_prefix.sh)",
    "BONSAI_AGENT_SPF": "agent engine: shared prefill, automatic common-prefix fork points (default on since 2026-12-13; spf_bench.py)",
    "BONSAI_AGENT_SPF_MIN": "agent engine: least shared tokens worth waiting for (64)",
    "BONSAI_AGENT_PROFILE": "agent engine: profiler (diagnostics, not speed)",
    "BONSAI_UPLOAD_PIPE": "27B load path (opt-in, run_start27.sh), not a speed knob for serving",
    "BONSAI_PTQ1_VEC": "27B (PTQ1_0) only: vectorised shared-memory loads, opt-in (run_matvec27.sh)",
    "BONSAI_PTQ1_VEC2": "27B (PTQ1_0) only: 2-column vector kernel (MTP), default on (o1hwaf bb379bd)",
    "BONSAI_AGENT_FUSE": "agent engine: fused prefill+decode passes, opt-in (run_fuse.sh; pass via --agent-env)",
    "BONSAI_PTQ1_DYN": "27B (PTQ1_0) only: mat-vec staging sized to K, A/B in run_matvec27.sh",
    "BONSAI_LIGHT_UPLOAD": "load time only", "BONSAI_PREFETCH_MB": "load time only",
    "BONSAI_AGENT_SRF": "agent mode join order (pool_pressure.py)", "BONSAI_AGENT_FUSE_WIN": "agent mode fused window (join_bench)", "BONSAI_AGENT_FUSE_MIN": "agent mode fused-pass threshold (join_bench)",
    "BONSAI_PF_PTQ1G": "27B (PTQ1_0) prefill only", "BONSAI_PTQ1_R": "27B (PTQ1_0) mat-vec only", "BONSAI_VRAM_REPORT": "debug",
    # merge wave 1 (integration plan, 2026-12-13): knobs from PR 32 (PTQ1_0 9B), PR 36, qoga3z/qzjcry (scheduler),
    # ic3som (shared-tile attention), hdurxi/qcz8ku (verify-pass profiling / narrow tiles). All opt-in or validated defaults.
    "BONSAI_PTQ1_RS": "PTQ1_0 only: validated default 1 (MTP A/B 2026-12-08, exact per column); 0 = g8w4 A/B",
    "BONSAI_PTQ1_C34": "PTQ1_0 only: 3-4 column kernel A/B (opt-in)", "BONSAI_PTQ1_DEC": "PTQ1_0 only: telescoping decode, bit-identical, opt-in",
    "BONSAI_PTQ1_SMALL": "PTQ1_0 only: small-row mat-vec, bit-identical, opt-in",
    "BONSAI_AGENT_PTQ1_RS": "agent mode PTQ1_0: default 1; 2 (ra5-7) = PR 36 candidate only (owner decision 2026-12-13), not a tuner choice",
    "BONSAI_AGENT_PTQ1_PAIRS": "agent mode PTQ1_0: default 0 by user card 2026-12-08",
    "BONSAI_AGENT_SHATT": "shared-tile attention: opt-in until paper sec 5c validation (user 2026-12-13); run_shatt_val.sh",
    "BONSAI_AGENT_SCHED": "scheduler (ASCHED), opt-in; run_sched*.sh", "BONSAI_AGENT_POLICY": "activity policy (step 3), opt-in; serve.py --agent-policy",
    "BONSAI_AGENT_TEL": "scheduler telemetry (diagnostics)", "BONSAI_AGENT_ITL_MS": "scheduler target (ASCHED only)",
    "BONSAI_AGENT_ADMIT_AGE_MS": "scheduler aging (ASCHED only)", "BONSAI_AGENT_CHUNK_MIN": "scheduler chunk bound (ASCHED only)",
    "BONSAI_AGENT_CHUNK_MAX": "scheduler chunk bound (ASCHED only)", "BONSAI_AGENT_SHORT_TOK": "scheduler class split (ASCHED only)",
    "BONSAI_AGENT_LONG_PCT": "scheduler long-prompt share (ASCHED only)",
    "BONSAI_AGENT_WIDTH": "adaptive execution width (step 4), opt-in; run_sched4.sh", "BONSAI_AGENT_WIDTH_GAIN": "AWIDTH only",
    "BONSAI_AGENT_WIDTH_HOLD_MS": "AWIDTH only", "BONSAI_AGENT_WIDTH_SOON_MS": "AWIDTH only",
    # merge wave 2 (2026-12-13)
    "BONSAI_AGENT_BG_MAX_PAUSE_MS": "activity policy (opt-in, scheduler)", "BONSAI_AGENT_FG_ITL_PCT": "activity policy (opt-in, scheduler)",
    "BONSAI_AGENT_HASH_AT_DONE": "validation only (shared-tile §5c fingerprints)", "BONSAI_AGENT_SHATT_VERIFY": "shared-tile run-time plan check (safety, not speed)",
    "BONSAI_SPILL_MB": "ASPILL host-RAM probe pool (memory)", "BONSAI_KV_V": "LOSSY quantized V (PR 33, opt-in)",
    "BONSAI_KVQ_K": "LOSSY quantized KV scheme (PR 33, opt-in)", "BONSAI_KVQ_V": "LOSSY quantized KV scheme (PR 33, opt-in)",
    "BONSAI_KVQ_CAL": "quantized KV calibration file (PR 33)", "BONSAI_KVQ_LAYERS": "quantized KV layer choice (PR 33)",
    "BONSAI_KVQ_MARGIN": "quantized KV calibration margin (PR 33)",
    "BONSAI_LV": "verify-pass bench/profile (lv_bench.h), not serving", "BONSAI_LV_NARROW": "narrow verify tiles: test cubin only (run_lvnarrow.sh)",
}


def engine_knobs():
    """env names read by bonsai_serve.c and the headers it includes (recursively, this directory and ../pascal)"""
    seen, names = set(), set()

    def scan(path):
        if path in seen or not os.path.exists(path):
            return
        seen.add(path)
        src = open(path, errors="replace").read()
        names.update(re.findall(r'"((?:BONSAI|NVP)_[A-Z0-9_]+)"', src))   # getenv / opt_env / tw_trim arguments
        for inc in re.findall(r'#include "([^"]+)"', src):
            scan(os.path.normpath(os.path.join(os.path.dirname(path), inc)))
    scan(os.environ.get("AUTOTUNE_ENGINE_SRC") or os.path.join(HERE, "bonsai_serve.c"))
    return names


PROMPTS = {   # user messages; rendered with the model's ChatML template, thinking off
    "en": "Here is a short story opening. Continue it for a few paragraphs, keeping the tone.\n\nThe lighthouse keeper had "
          "not spoken to anyone in eleven days when the boat appeared. It came out of the fog without a sound, its sail "
          "patched with what looked like a theatre curtain.",
    "code": "Write a Python function parse_duration(s) that turns ISO-8601 durations such as 'P3DT4H5M' or 'PT90S' into "
            "seconds, raising ValueError on bad input. Then write five pytest tests for it.",
    "fr": "Explique en quelques paragraphes comment fonctionne une écluse sur un canal, et pourquoi on en construit "
          "plutôt que de creuser plus profond.",
    "zh": "请用几段话解释潮汐是如何形成的，以及月亮和太阳各自起什么作用。最后举一个日常生活中的例子。",
}


def log(*a):
    print(*a, flush=True)


def gpu_now():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw",
                            "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=20)
        t, c, u, p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"temp": int(float(t)), "sm_mhz": int(float(c)), "used_mib": int(float(u)), "power_w": p}
    except Exception:
        return {}


def cool_down(max_c, resume_c, max_wait=600):
    g = gpu_now()
    if not g or g["temp"] < max_c:
        return g
    log(f"  GPU at {g['temp']} C (limit {max_c}): waiting until it is below {resume_c} C")
    t0 = time.time()
    while time.time() - t0 < max_wait:
        time.sleep(10)
        g = gpu_now()
        if g["temp"] < resume_c:
            break
    return g


class Engine(serve_check.Eng):
    """bonsai_serve with an explicit environment; protocol methods (seq, gen, tx) from serve_check.Eng.
    Engine log lines go to a file instead of the console."""

    def __init__(self, model, mtp, ctx, env, logf):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("BONSAI_", "NVP_")) or k in ("NVP_ALLOW_UNTESTED_DRIVER",)}
        e.update({k: v for k, v in env.items() if v != "" and k != "BONSAI_ND"})
        nd = env.get("BONSAI_ND", "2")
        if mtp and nd != "off":
            e["BONSAI_MTP"], e["BONSAI_ND"] = mtp, nd
        exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
        self.logf = logf
        self.lines = []
        self.p = subprocess.Popen([exe, model, os.path.join(HERE, "bonsai_kernels.cubin"), str(ctx)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, bufsize=0)
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("READY"):
                self.load_s = time.time() - t0
                break

    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise EngineDied(f"engine exited (code {self.p.poll()}): " + " | ".join(self.lines[-3:]))
            ln = ln.decode("utf-8", "replace").rstrip("\n")
            if ln.startswith("["):
                self.lines.append(ln)
                if self.logf:
                    self.logf.write(ln + "\n")
                if "FAIL" in ln:
                    raise EngineDied(ln)
                continue
            return ln

    def gpu_total_gb(self):
        for ln in self.lines:
            m = re.search(r"total on the GPU ([\d.]+) GB", ln)
            if m:
                return float(m.group(1))
        return None

    def close(self):
        try:
            self.tx("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
            self.p.wait()


class EngineDied(Exception):
    pass


def engine_cap(model, mtp):
    """the engine's own max_ctx limit, from its argument check (no GPU work happens before it). The probe value must
    stay above the cap: since 6e2c6fc the cap is 4095 * 256 = 1048320, so the old probe 999999 passed the check and
    the tuner fell back to 32768 (laptop run 20261207T0018Z)"""
    exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
    try:
        r = subprocess.run([exe, model, os.path.join(HERE, "bonsai_kernels.cubin"), "99999999"], capture_output=True,
                           text=True, timeout=30, stdin=subprocess.DEVNULL)
        m = re.search(r"max_ctx \d+: \d+ \.\. (\d+)", r.stdout + r.stderr)
        if m:
            return int(m.group(1)) // 256 * 256
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def run_workload(e, P, what, repeat, ngen):
    """one engine process: warm-up, then `repeat` measured passes. Returns metrics and ids."""
    res = {"decode": {}, "prefill": None, "ids": {}, "accept": {}}
    langs = list(P["chat"])

    def dec(lang):
        e.tx("RESET"); e.rd()
        e.seq(P["chat"][lang])
        g, t = e.gen("G", ngen)
        return g, (t["n"] - 1) / max(t["decode_ms"], 1e-6) * 1e3, (t["accepted"], t["drafted"], t["passes"], round(t["decode_ms"], 1))

    def pre():
        e.tx("RESET"); e.rd()
        e.seq(P["long"])
        g, t = e.gen("G", 16)
        return g, len(P["long"]) / max(t["prompt_ms"], 1e-6) * 1e3

    if what in ("decode", "both"):
        dec(langs[0])   # warm-up
        per = {l: [] for l in langs}
        for r in range(repeat):
            for l in langs:
                g, tps, acc = dec(l)
                per[l].append(tps)
                if r == 0:
                    res["ids"][l], res["accept"][l] = g, acc
                elif g != res["ids"][l]:
                    res["nondeterministic"] = l
        res["decode"] = {l: st.median(v) for l, v in per.items()}
    if what in ("prefill", "both"):
        pre()
        v = []
        for r in range(repeat):
            g, tps = pre()
            v.append(tps)
            if r == 0:
                res["ids"]["long"] = g
            elif g != res["ids"]["long"]:
                res["nondeterministic"] = "long"
        res["prefill"] = st.median(v)
    return res


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else 0.0


def score(res, what):
    """the number a knob is judged on: decode = geomean tok/s over the prompt languages, prefill = prompt tok/s"""
    d = geomean(res["decode"].values()) if res["decode"] else None
    if what == "decode":
        return d
    if what == "prefill":
        return res["prefill"]
    return geomean([d, res["prefill"]])


class Tuner:
    def __init__(self, a, P, out):
        self.a, self.P, self.out = a, P, out
        self.trials = open(os.path.join(out, "trials.jsonl"), "a")
        self.elog = open(os.path.join(out, "engine.log"), "a")
        self.ref_ids = None
        self.ctx = a.ctx
        self.notes = []

    def start(self, env, ctx=None):
        cool_down(self.a.max_temp, self.a.max_temp - 8)
        self.elog.write(f"=== start ctx {ctx or self.ctx} env {env}\n")
        return Engine(self.a.model, self.a.mtp, ctx or self.ctx, env, self.elog)

    def trial(self, label, env, what, rnd=0):
        g0 = gpu_now()
        rec = {"label": label, "env": env, "what": what, "round": rnd, "ctx": self.ctx, "gpu_before": g0}
        try:
            e = self.start(env)
            rec["load_s"] = round(e.load_s, 1)
            rec.update(run_workload(e, self.P, what, self.a.repeat, self.a.ngen))
            e.close()
            rec["ok"] = True
        except (EngineDied, SystemExit, AssertionError, OSError) as ex:
            rec["ok"], rec["error"] = False, str(ex)[:300]
        rec["gpu_after"] = gpu_now()
        rec["score"] = score(rec, what) if rec["ok"] else None
        self.trials.write(json.dumps(rec) + "\n"); self.trials.flush()
        tag = f"{rec['score']:.2f}" if rec["ok"] else "FAILED " + rec["error"][:80]
        dg = " ".join(f"{l} {v:.1f}" for l, v in rec.get("decode", {}).items())
        pf = f" prefill {rec['prefill']:.0f} tok/s" if rec.get("prefill") else ""
        log(f"    r{rnd} {label:28s} score {tag}  {('decode ' + dg) if dg else ''}{pf}  "
            f"[{rec['gpu_after'].get('temp', '?')} C {rec['gpu_after'].get('sm_mhz', '?')} MHz]")
        return rec

    def ids_differ(self, rec):
        """[(prompt, first differing index)] vs the reference ids"""
        out = []
        for k, ids in rec.get("ids", {}).items():
            ref = self.ref_ids.get(k)
            if ref is not None and ids != ref:
                n = next((i for i, (x, y) in enumerate(zip(ids, ref)) if x != y), min(len(ids), len(ref)))
                out.append((k, n))
        return out

    def near_tie(self, env, diffs, base_env):
        """probe both configurations' next-token logits at each divergence; True if every split is a near-tie"""
        pts = []
        for k, n in diffs:
            toks = (self.P["long"] if k == "long" else self.P["chat"][k]) + self.ref_ids[k][:n]
            pts.append((k, n, toks))
        try:
            ea = self.start(base_env)
            ca = [serve_check.probe(ea, t) for _, _, t in pts]
            ea.close()
            eb = self.start(env)
            cb = [serve_check.probe(eb, t) for _, _, t in pts]
            eb.close()
        except (EngineDied, SystemExit, AssertionError) as ex:
            log(f"    near-tie probe failed: {ex}")
            return False, [f"probe failed: {ex}"]
        ok, info = True, []
        for (k, n, _), x, y in zip(pts, ca, cb):
            t = serve_check.tie_report(f"{k} token {n}", x, y, la="reference", lb="candidate")
            ok &= t
            info.append(f"{k}@{n}: {'near-tie' if t else 'NOT a near-tie'}")
        return ok, info

    def ab(self, configs, what, rounds):
        """interleaved rounds over [(label, env)]; returns {label: [rec per round]}"""
        recs = {l: [] for l, _ in configs}
        for r in range(1, rounds + 1):
            order = configs if r % 2 else configs[::-1]
            for l, env in order:
                recs[l].append(self.trial(l, env, what, r))
        return recs

    def judge(self, recs, inc_label, what, rounds):
        """per candidate: paired gains vs the incumbent, per-language check, verdict"""
        out = {}
        inc = recs[inc_label]
        for l, rs in recs.items():
            if l == inc_label:
                continue
            v = {"label": l}
            pairs = [(c, i) for c, i in zip(rs, inc) if c["ok"] and i["ok"]]
            if len(pairs) < rounds or not all(c["ok"] for c in rs):
                v.update(ok=False, why="a run failed: " + next((c.get("error", "") for c in rs if not c["ok"]), "incumbent failed"))
                out[l] = v
                continue
            gains = [c["score"] / i["score"] - 1 for c, i in pairs]
            med = st.median(gains)
            wins = sum(g > 0 for g in gains)
            need = rounds if rounds <= 2 else (rounds // 2 + 1)
            worst_lang = None
            if what in ("decode", "both") and pairs[0][0]["decode"]:
                per_l = {lang: st.median([c["decode"][lang] / i["decode"][lang] - 1 for c, i in pairs]) for lang in pairs[0][0]["decode"]}
                worst_lang = min(per_l.items(), key=lambda kv: kv[1])
                v["per_language"] = {k: round(x * 100, 2) for k, x in per_l.items()}
            if what == "both":   # neither workload may get worse
                dg = st.median([geomean(c["decode"].values()) / geomean(i["decode"].values()) - 1 for c, i in pairs])
                pg = st.median([c["prefill"] / i["prefill"] - 1 for c, i in pairs])
                v["decode_gain"], v["prefill_gain"] = round(dg * 100, 2), round(pg * 100, 2)
            v.update(gain=med, gains=[round(g * 100, 2) for g in gains], wins=wins)
            nondet = next((c.get("nondeterministic") for c in rs if c.get("nondeterministic")), None)
            diffs = sorted({d for c in rs for d in self.ids_differ(c)})
            v["diffs"] = diffs
            if nondet:
                v.update(ok=False, why=f"ids changed between repeats of the same prompt ({nondet}) in one process")
            elif med < self.a.min_gain / 100 or wins < need:
                v.update(ok=False, why=f"not faster: median {med * 100:+.2f}% ({wins}/{len(gains)} rounds faster)")
            elif worst_lang and worst_lang[1] < -0.02:
                v.update(ok=False, why=f"{worst_lang[0]} slower by {worst_lang[1] * 100:.1f}%")
            elif what == "both" and min(v["decode_gain"], v["prefill_gain"]) < -1.0:
                v.update(ok=False, why=f"decode {v['decode_gain']:+.1f}% / prefill {v['prefill_gain']:+.1f}%: one got worse")
            else:
                v["ok"] = True
            out[l] = v
        return out


def tokenize_prompts(model, long_tokens):
    tok = serve.Tokenizer(serve.gguf_meta(model))
    chat = {k: tok.encode(serve.render_fallback([{"role": "user", "content": t}], enable_thinking=False)) for k, t in PROMPTS.items()}
    body = []
    for k in ("en", "code", "fr", "zh") * 64:
        body += tok.encode(PROMPTS[k] + "\n\n", special=False)
        if len(body) >= long_tokens:
            break
    return {"chat": chat, "long": body[:long_tokens], "tok": tok}


def fit_context(T, a, P, out):
    """largest max_ctx that fits next to everything else on the GPU, with --reserve-mib to spare"""
    log("\n== 2. fit: largest context that fits")
    cap = engine_cap(a.model, a.mtp) or 32768
    g = tune_key.gpu_info()
    res = {"engine_cap": cap}
    pts = []
    for c in sorted({2048, min(cap, 8192)}):
        before = gpu_now().get("used_mib")
        try:
            e = T.start({}, ctx=c)
        except (EngineDied, SystemExit) as ex:
            log(f"  ctx {c}: engine did not start: {ex}")
            continue
        time.sleep(1)
        after = gpu_now().get("used_mib")
        eng = e.gpu_total_gb()
        e.close()
        used = (after - before) if (before is not None and after is not None) else (eng * 1e9 / 2**20 + 64 if eng else None)
        log(f"  ctx {c}: engine reports {eng} GB, nvidia-smi +{after - before if before is not None and after is not None else '?'} MiB "
            f"(load {e.load_s:.1f} s)")
        if used is not None:
            pts.append((c, used))
        time.sleep(2)
    if len(pts) < 2 or not g:
        log(f"  cannot measure VRAM (nvidia-smi or engine numbers missing); keeping ctx {a.ctx or 32768}")
        res.update(ctx=a.ctx or 32768, measured=False)
        return res
    (c1, u1), (c2, u2) = pts
    slope = (u2 - u1) / (c2 - c1)           # MiB per token of context
    fixed = u1 - slope * c1
    others = gpu_now().get("used_mib", 0)    # what other processes (display, llama-server...) hold now
    free = g["total_mib"] - others - a.reserve_mib - fixed
    fit = int(free / slope) // 256 * 256 if slope > 0 else cap
    ctx = max(256, min(cap, fit, a.max_ctx or cap))
    res["cap_limited"] = fit > cap
    res.update(mib_per_1k_tokens=round(slope * 1024, 1), fixed_mib=round(fixed), gpu_total_mib=g["total_mib"],
               others_mib=others, reserve_mib=a.reserve_mib, fit_ctx=fit, measured=True)
    log(f"  VRAM model: {fixed:.0f} MiB fixed + {slope * 1024:.1f} MiB per 1K tokens; GPU {g['total_mib']} MiB, "
        f"others {others} MiB, reserve {a.reserve_mib} MiB -> fits {fit} tokens; engine cap {cap} -> ctx {ctx}"
        + (f"  [the ENGINE CAP is the limit: VRAM would hold {fit - cap} more tokens; raise MAXSEQ in bonsai_serve.c]" if fit > cap else ""))
    if a.ctx:
        log(f"  --ctx {a.ctx} given: using it (fit says {ctx})")
        ctx = a.ctx
    res["ctx"] = ctx
    # verify: start at that size and fill a long prompt; an out-of-memory start steps the context down 10%
    for attempt in range(5):
        T.ctx = ctx
        n = min(ctx - 64, a.fill)
        try:
            e = T.start({})
            time.sleep(1)
            used = gpu_now().get("used_mib")
            body = (P["long"] * (n // len(P["long"]) + 1))[:n]
            e.tx("RESET"); e.rd()
            t0 = time.time()
            e.seq(body)
            ids, t = e.gen("G", 8)
            e.close()
            res.update(ctx=ctx, verified=True, used_mib_at_ctx=used, fill_tokens=n, fill_s=round(time.time() - t0, 1),
                       fill_prompt_tok_s=round(n / t["prompt_ms"] * 1e3, 1))
            log(f"  ctx {ctx}: started, GPU memory used {used} of {g['total_mib']} MiB; filled {n} prompt tokens in "
                f"{res['fill_s']} s ({res['fill_prompt_tok_s']} tok/s), generated {len(ids)} tokens: OK")
            break
        except (EngineDied, SystemExit, AssertionError) as ex:
            oom = re.search(r"out of GPU memory|vram alloc", str(ex))
            if oom and attempt < 4:
                ctx = int(ctx * 0.9) // 256 * 256
                log(f"  out of GPU memory at ctx {T.ctx}; trying {ctx}")
                continue
            log(f"  ctx {T.ctx} FAILED ({ex}); falling back to 16384")
            res.update(verified=False, error=str(ex)[:300], ctx=min(16384, ctx))
            T.ctx = res["ctx"]
            break
    return res


def depth_curve(T, a, P, env):
    """decode tok/s after d tokens of context (filler text, then the English chat prompt), d up to the full context.
    One engine process; the fill also proves the attention at that depth runs."""
    depths = [0, 8192, 32768] if a.quick else [0, 8192, 32768, T.ctx - 1024]
    depths = sorted({d for d in depths if d + 1024 <= T.ctx})
    log(f"\n== 6. decode speed at depth {depths} (tuned settings, ctx {T.ctx})")
    pts = []
    try:
        e = T.start(env)
        for d in depths:
            fill = (P["long"] * (d // max(1, len(P["long"])) + 1))[:d]
            e.tx("RESET"); e.rd()
            e.seq(fill + P["chat"]["en"])
            g, t = e.gen("G", a.ngen)
            pt = {"depth": d, "decode_tok_s": round((t["n"] - 1) / max(t["decode_ms"], 1e-6) * 1e3, 1),
                  "prompt_s": round(t["prompt_ms"] / 1e3, 1), "accepted": t["accepted"], "drafted": t["drafted"]}
            pts.append(pt)
            log(f"  depth {d:6d}: decode {pt['decode_tok_s']} tok/s (drafts {t['accepted']}/{t['drafted']}), prompt {pt['prompt_s']} s")
        e.close()
    except (EngineDied, SystemExit, AssertionError) as ex:
        log(f"  depth curve stopped: {ex}")
        pts.append({"error": str(ex)[:300]})
    return pts


def agents_run(e, P, n, ngen):
    """n agents at once (prompt i % 4 each): ids per agent, aggregate and per-agent speed.
    decode_tok_s / per_agent_tok_s = steady state: tokens while ALL n agents generate (from the last agent's first
    token to the first agent's last one). With the fused + budget join scheduler (default 2026-12-07) the first
    agents decode while the others' prompts are still being read, so first token -> DONE per agent (the old
    measure, kept as decode_ramp_tok_s) mixes join passes into decode."""
    langs = list(P["chat"])
    for i in range(n):
        toks = P["chat"][langs[i % len(langs)]]
        e.tx(f"ASEQ {i} {len(toks)} {','.join(map(str, toks))}")
        r = e.rd().split()
        assert r[0] == "OK", r
    t0 = time.time()
    for i in range(n):
        e.tx(f"AGEN {i} {ngen} -")
    ids, done, tt = {i: [] for i in range(n)}, {}, {i: [] for i in range(n)}
    while len(done) < n:
        f = e.rd().split()
        if f[0] == "A" and f[2] == "T":
            ids[int(f[1])].append(int(f[3])); tt[int(f[1])].append(time.time())
        elif f[0] == "A" and f[2] == "DONE":
            done[int(f[1])] = {"n": int(f[3]), "prompt_ms": float(f[6]), "decode_ms": float(f[7])}
        elif f[0] not in ("STAT",):
            raise EngineDied("unexpected line " + " ".join(f)[:80])
    wall = time.time() - t0
    gen = sum(d["n"] for d in done.values())
    dec = max(d["decode_ms"] for d in done.values())
    ramp = round(sum(d["n"] - 1 for d in done.values()) / max(dec, 1e-6) * 1e3, 1)
    w0 = max(tt[i][0] for i in tt if tt[i]) if all(tt.values()) else None
    w1 = min(tt[i][-1] for i in tt if tt[i]) if all(tt.values()) else None
    r = {"ids": {i: ids[i] for i in ids}, "wall_tok_s": round(gen / wall, 1), "decode_ramp_tok_s": ramp}
    if w0 is not None and w1 - w0 >= 1.0:
        k = [sum(1 for t in tt[i] if w0 < t <= w1) for i in tt]
        r.update(decode_tok_s=round(sum(k) / (w1 - w0), 1), per_agent_tok_s=round(st.median(k) / (w1 - w0), 1), steady_s=round(w1 - w0, 1))
    else:   # too short a window (long prompts, few tokens): the old measure
        r.update(decode_tok_s=ramp, per_agent_tok_s=round(st.median([(d["n"] - 1) / max(d["decode_ms"], 1e-6) * 1e3 for d in done.values()]), 1),
                 steady_s=0.0)
    return r


def join_run(e, P, n, a, G=4096):
    """interactive check: n - 1 agents decode, then agent n - 1 joins with the long prompt (P["long"], cut to its context).
    Returns the joiner's TTFT (send -> first token), the running agents' decode rate in the 3 s before the join and
    while the joiner's prompt is processed, and the longest gap between two tokens of a running agent during the join
    (what a person watching that conversation sees as a freeze)."""
    langs = list(P["chat"])
    run = list(range(n - 1))
    # G: running agents' token budget, stopped with ASTOP once the joiner has its first token (paged K/V reserves
    # prompt + G per agent from the shared pool, so paged configs use a smaller G)
    for i in run:
        toks = P["chat"][langs[i % len(langs)]]
        e.tx(f"ASEQ {i} {len(toks)} {','.join(map(str, toks))}")
        r = e.rd().split()
        assert r[0] == "OK", r
    for i in run:
        e.tx(f"AGEN {i} {G} -")
    times = {i: [] for i in range(n)}
    done = {}

    def handle(f):
        ag = int(f[1])
        if f[2] == "T":
            times[ag].append(time.time())
        elif f[2] == "DONE":
            done[ag] = True
        elif f[2] == "ERR":
            raise EngineDied(" ".join(f)[:80])

    while run and min(len(times[i]) for i in run) < 24:   # let the running agents settle
        f = e.rd().split()
        if f[0] == "A":
            handle(f)
    j = n - 1
    jt = P["long"][: max(256, a.min_agent_ctx // 2)]
    tj = time.time()
    e.tx(f"ASEQ {j} {len(jt)} {','.join(map(str, jt))}")
    while True:
        f = e.rd().split()
        if f[0] == "OK":
            break
        if f[0] == "A":
            handle(f)
        elif f[0] not in ("STAT",):
            raise EngineDied("unexpected line " + " ".join(f)[:80])
    e.tx(f"AGEN {j} 16 -")
    while not times[j]:
        f = e.rd().split()
        if f[0] == "A":
            handle(f)
    tf = times[j][0]
    for i in run:   # finish the others
        e.tx(f"ASTOP {i}")
    while len([i for i in range(n) if i in done]) < n:
        f = e.rd().split()
        if f[0] == "A":
            handle(f)
    bef, dur, gap = [], [], 0.0
    for i in run:
        tb = [t for t in times[i] if tj - 3 <= t < tj]
        td = [t for t in times[i] if tj <= t <= tf]
        if len(tb) > 1:
            bef.append((len(tb) - 1) / (tb[-1] - tb[0]))
        if len(td) > 1:
            dur.append((len(td) - 1) / (td[-1] - td[0]))
        win = [t for t in times[i] if tj - 1 <= t <= tf + 1]
        gap = max([gap] + [y - x for x, y in zip(win, win[1:])])
    return {"join_prompt_tokens": len(jt), "join_ttft_s": round(tf - tj, 2),
            "rate_before": round(st.mean(bef), 1) if bef else None, "rate_during": round(st.mean(dur), 1) if dur else 0.0,
            "max_gap_s": round(gap, 2)}


def tune_agents(T, a, P, env):
    """Throughput mode: how many agents, with how much context each, give the most tokens per second in total.
    VRAM model from three starts (fixed + per agent + per agent-token), then every agent count at the context
    that fits it, interleaved rounds. Each agent's ids must equal its prompt run alone (agents are exact by design)."""
    log("\n== 7. throughput mode: several agents in lockstep (MTP off)")
    base = {k: v for k, v in env.items() if not k.startswith(("BONSAI_ND", "BONSAI_MTP", "BONSAI_DRAFT"))}
    aenv = dict(kv.split("=", 1) for kv in a.agent_env.split(",") if "=" in kv)
    if aenv:
        base.update(aenv)
        log(f"  agent engine settings: {aenv}")
    g = tune_key.gpu_info()
    counts = sorted({int(x) for x in a.agent_counts.split(",") if x.strip() and 1 <= int(x) <= 16} | {1})
    pts = {}
    for n, c in ((1, 2048), (4, 2048), (4, 8192)):
        before = gpu_now().get("used_mib")
        try:
            e = T.start({**base, "BONSAI_AGENTS": str(n), "BONSAI_AGENT_CTX": str(c)})
            time.sleep(1)
            after = gpu_now().get("used_mib")
            e.close()
        except (EngineDied, SystemExit) as ex:
            log(f"  {n} agents x {c}: engine did not start ({ex}); stage skipped")
            return {"error": str(ex)[:300]}
        if before is not None and after is not None:
            pts[(n, c)] = after - before
        time.sleep(2)
    res = {"gpu_total_mib": g.get("total_mib"), "agent_env": aenv}
    if len(pts) == 3 and g:
        k = (pts[(4, 8192)] - pts[(4, 2048)]) / (4 * 6144)              # MiB per agent-token
        s0 = (pts[(4, 2048)] - pts[(1, 2048)]) / 3 - 2048 * k           # MiB per agent besides its KV
        F = pts[(1, 2048)] - s0 - 2048 * k
        avail = g["total_mib"] - gpu_now().get("used_mib", 0) - a.reserve_mib
        cap = (engine_cap(a.model, "") or 32768)
        fit = {n: max(0, min(cap, int((avail - F - n * s0) / (n * k)) // 256 * 256)) for n in range(1, 17)}
        res.update(fixed_mib=round(F), per_agent_mib=round(s0), mib_per_1k_agent_tokens=round(k * 1024, 1), ctx_fit=fit)
        log(f"  VRAM: {F:.0f} MiB shared + {s0:.0f} MiB per agent + {k * 1024:.1f} MiB per 1K tokens of an agent's context")
        log("  context per agent that fits: " + ", ".join(f"{n} agents {fit[n]}" for n in counts))
    else:
        fit = {n: 8192 for n in range(1, 17)}
        log("  VRAM not measurable here; 8192 per agent")
        res["ctx_fit"] = fit
    # configurations: contiguous K/V (every agent owns its full context) at the context that fits, then paged K/V
    # (BONSAI_AGENT_PAGED=1: one pool of 32-position blocks, each request reserves prompt + max_new, a request waits
    # when the pool is full), where an agent may grow to a larger context than contiguous K/V could give every agent
    cfgs = [{"key": f"{n}", "agents": n, "ctx": fit[n], "env": {}, "kv": "contiguous"} for n in counts if fit[n] >= 1024]
    for spec in (x.strip() for x in a.paged_configs.split(",") if x.strip()):
        n, c = (int(v) for v in spec.split(":"))
        if not 2 <= n <= 16:
            continue
        pe = None
        for extra in ({}, {"BONSAI_AGENT_CKPT": "0"}, {"BONSAI_AGENT_CKPT": "0", "BONSAI_PREFIX_SLOTS": "0"}):
            env_p = {"BONSAI_AGENT_PAGED": "1", **extra}
            try:
                e = T.start({**base, **env_p, "BONSAI_AGENTS": str(n), "BONSAI_AGENT_CTX": str(c)})
                m = next((re.search(r"pool (\d+) blocks .* = (\d+) tokens shared", ln) for ln in e.lines if "paged K/V: blocks" in ln), None)
                e.close()
                pe = (env_p, int(m.group(2)) if m else None)
                break
            except (EngineDied, SystemExit) as ex:
                log(f"  paged {n} agents x {c} {extra or ''}: does not start ({str(ex)[:90]})")
            time.sleep(2)
        if pe:
            cfgs.append({"key": f"{n}p{c}", "agents": n, "ctx": c, "env": pe[0], "kv": "paged", "pool_tokens": pe[1]})
            log(f"  paged {n} agents x {c} with {pe[0]}: pool {pe[1]} tokens = {pe[1] // n if pe[1] else '?'} per agent when all are long")
    # join-scheduler variants (interactive mode: the join budget trades the newcomer's TTFT against the running
    # agents' rate): extra rows for the configurations that meet the capacity rule
    for jv in (x.strip() for x in a.join_variants.split(",") if x.strip()):
        jenv = dict(kv.split("=", 1) for kv in jv.split("+"))
        for c in [c for c in cfgs if c["agents"] > 1 and c["ctx"] >= a.min_agent_ctx
                  and (not c.get("pool_tokens") or c["pool_tokens"] // c["agents"] >= a.min_agent_ctx) and "join" not in c]:
            cfgs.append({**c, "key": c["key"] + "j" + jv, "env": {**c["env"], **jenv}, "join": jv})
    runs = {c["key"]: [] for c in cfgs}
    joins = {c["key"]: [] for c in cfgs}
    alone = None
    for r in range(1, a.rounds + 1):
        for cf in (cfgs if r % 2 else cfgs[::-1]):
            n, k = cf["agents"], cf["key"]
            env_n = {**base, **cf["env"], "BONSAI_AGENTS": str(n), "BONSAI_AGENT_CTX": str(cf["ctx"])}
            try:
                e = T.start(env_n)
                if n == 1:   # reference: each prompt alone
                    ref = {}
                    for i, l in enumerate(P["chat"]):
                        one = {l: P["chat"][l]}
                        ref[l] = agents_run(e, {"chat": one}, 1, a.agent_gen)["ids"][0]
                    alone = alone or ref
                    m = agents_run(e, P, 1, a.agent_gen)
                else:
                    m = agents_run(e, P, n, a.agent_gen)
                if n > 1 and not a.no_join:   # interactive mode: what a join costs the running conversations
                    try:
                        jr = join_run(e, P, n, a, G=1024 if cf["kv"] == "paged" else 4096)
                        joins[k].append(jr)
                        log(f"    r{r} {n} agents ({cf['kv']} x {cf['ctx']}), join of a {jr['join_prompt_tokens']}-token prompt: TTFT {jr['join_ttft_s']} s, running agents "
                            f"{jr['rate_before']} tok/s before, {jr['rate_during']} during, longest freeze {jr['max_gap_s']} s")
                    except (EngineDied, AssertionError) as ex:
                        log(f"    r{r} {n} agents: join test FAILED {str(ex)[:80]}")
                e.close()
            except (EngineDied, SystemExit, AssertionError) as ex:
                m = {"error": str(ex)[:300]}
            runs[k].append(m)
            log(f"    r{r} {n} agent(s) x {cf['ctx']} ({cf['kv']}): " + (f"total {m['decode_tok_s']} tok/s decode (steady {m.get('steady_s')} s; first token -> done {m.get('decode_ramp_tok_s')}), {m['wall_tok_s']} incl. prompts, "
                                                       f"{m['per_agent_tok_s']} per agent" if "error" not in m else "FAILED " + m["error"][:80]))
    langs = list(P["chat"])
    table = []
    for cf in cfgs:
        n, k = cf["agents"], cf["key"]
        ok = [m for m in runs[k] if "error" not in m]
        exact = bool(ok) and alone is not None and all(m["ids"][i] == alone[langs[i % len(langs)]] for m in ok for i in m["ids"])
        row = {"agents": n, "ctx_per_agent": cf["ctx"], "kv": cf["kv"], "env": cf["env"], "runs_ok": len(ok), "exact": exact}
        if cf.get("join"):
            row["join_cfg"] = cf["join"]
        if cf.get("pool_tokens"):
            row["pool_tokens"] = cf["pool_tokens"]
        if ok:
            row.update({k: round(st.median([m[k] for m in ok if k in m]), 1) for k in ("decode_tok_s", "wall_tok_s", "per_agent_tok_s", "decode_ramp_tok_s", "steady_s")
                        if any(k in m for m in ok)})
        if joins.get(k):
            row["join"] = {q: (round(st.median([j[q] for j in joins[k] if j[q] is not None]), 2) if any(j[q] is not None for j in joins[k]) else None)
                           for q in ("join_prompt_tokens", "join_ttft_s", "rate_before", "rate_during", "max_gap_s")}
        table.append(row)
    res["table"] = table
    split_ok = {int(x) for x in a.agent_split_ok.split(",") if x.strip()}
    for r in table:   # widths whose differences wide_split_probe.py classified as near-ties only (user rule 2026-12-06)
        r["ids_ok"] = bool(r.get("exact")) or (r["agents"] in split_ok and r["runs_ok"] > 0)
    good = [r for r in table if r["ids_ok"] and r["ctx_per_agent"] >= a.min_agent_ctx and r.get("decode_tok_s")]
    def pick(rows):   # most total decode; within 2% of it, the most context per agent (paged K/V vs contiguous at one count)
        if not rows:
            return None
        top = max(r["decode_tok_s"] for r in rows)
        return max((r for r in rows if r["decode_tok_s"] >= 0.98 * top), key=lambda r: (r["ctx_per_agent"], r["decode_tok_s"]))
    best = pick(good)
    res["recommended"] = best
    # interactive multi-session: the most total decode among counts where each conversation still reads well
    # (per-agent rate), a newcomer starts quickly (join TTFT) and running conversations do not freeze for long
    def inter_ok(r):
        j = r.get("join") or {}
        if a.interactive_kv != "any" and r.get("kv", "contiguous") != a.interactive_kv:
            return False   # user decision 2026-12-07 15:50Z: interactive = own memory per agent (no shared-pool waits)
        if r.get("pool_tokens") and r["pool_tokens"] // r["agents"] < a.min_agent_ctx:
            return False   # paged K/V: when every conversation is long at once, each must still get min_agent_ctx (pool_pressure.py S1)
        return (r["agents"] > 1 and r.get("per_agent_tok_s", 0) >= a.min_agent_rate and j.get("join_ttft_s") is not None
                and j["join_ttft_s"] <= a.max_join_ttft and j.get("max_gap_s") is not None and j["max_gap_s"] <= a.max_freeze)
    inter = [r for r in good if inter_ok(r)]
    ibest = pick(inter)
    res["interactive"] = ibest
    res["interactive_rule"] = {"kv": a.interactive_kv, "min_agent_rate": a.min_agent_rate, "paged_pool_share_min": a.min_agent_ctx, "max_join_ttft_s": a.max_join_ttft, "max_freeze_s": a.max_freeze,
                               "join_prompt_tokens": max(256, a.min_agent_ctx // 2)}
    for r in table:
        log(f"  {r['agents']} agents x {r['ctx_per_agent']} ({r['kv']}{', ' + r['join_cfg'] if r.get('join_cfg') else ''}{', pool ' + str(r['pool_tokens']) + ' tokens' if r.get('pool_tokens') else ''}): total {r.get('decode_tok_s', '-')} tok/s, per agent {r.get('per_agent_tok_s', '-')}, "
            f"ids {'exact' if r['exact'] else 'near-tie splits only (wide_split_probe)' if r['ids_ok'] else 'NOT exact vs alone'}")
    log(f"  -> throughput mode: {best['agents']} agents x {best['ctx_per_agent']} tokens ({best['kv']} K/V{', ' + best['join_cfg'] if best.get('join_cfg') else ''}), {best['decode_tok_s']} tok/s in total"
        if best else f"  -> no agent count passed (exact ids and >= {a.min_agent_ctx} tokens each)")
    log(f"  -> interactive mode: {ibest['agents']} agents x {ibest['ctx_per_agent']} tokens ({ibest['kv']} K/V{', ' + ibest['join_cfg'] if ibest.get('join_cfg') else ''}), {ibest['decode_tok_s']} tok/s in total, "
        f"{ibest['per_agent_tok_s']} each, join TTFT {ibest['join']['join_ttft_s']} s, longest freeze {ibest['join']['max_gap_s']} s"
        if ibest else f"  -> interactive mode: no count meets >= {a.min_agent_rate} tok/s each, join TTFT <= {a.max_join_ttft} s, "
                      f"freeze <= {a.max_freeze} s: interactive serving uses single-session mode")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--quick", action="store_true", help="fewer candidates, 2 rounds, 1 repeat, short fill (~15 min for 9B)")
    ap.add_argument("--rounds", type=int, default=None, help="interleaved rounds per knob (default 3, quick 2)")
    ap.add_argument("--repeat", type=int, default=None, help="measured passes per process after a warm-up (default 2, quick 1)")
    ap.add_argument("--ngen", type=int, default=None, help="greedy tokens per prompt (default 96, quick 64)")
    ap.add_argument("--agent-gen", type=int, default=256, help="tokens per agent in the agent stage (long enough for a steady window "
                    "where all agents generate, after the join scheduler has read every prompt)")
    ap.add_argument("--long", type=int, default=None, help="tokens of the prefill prompt (default 2048, quick 1024)")
    ap.add_argument("--ctx", type=int, default=0, help="skip the fit and use this context size")
    ap.add_argument("--max-ctx", type=int, default=0, help="never pick more context than this (0 = whatever VRAM holds)")
    ap.add_argument("--no-fit", action="store_true", help="skip the fit (ctx = --ctx or 32768)")
    ap.add_argument("--fill", type=int, default=None, help="prompt tokens of the fit check (default the whole context, quick 4096)")
    ap.add_argument("--reserve-mib", type=int, default=256, help="VRAM left free for the display and other programs")
    ap.add_argument("--min-gain", type=float, default=1.0, help="smallest median gain (%%) that counts")
    ap.add_argument("--max-temp", type=int, default=87, help="wait before a run while the GPU is this hot (C)")
    ap.add_argument("--knobs", default="", help="comma list: tune only these")
    ap.add_argument("--no-confirm", action="store_true")
    ap.add_argument("--no-depth", action="store_true", help="skip the decode-speed-at-depth curve")
    ap.add_argument("--no-agents", action="store_true", help="skip the multi-agent (throughput) stage")
    ap.add_argument("--min-agent-ctx", type=int, default=8192, help="smallest context per agent worth recommending")
    ap.add_argument("--paged-configs", default="16:16384,16:8192,8:32768",
                    help="agents:context pairs the throughput/modes stage also tries with paged K/V (BONSAI_AGENT_PAGED=1; '' = none). "
                         "If one does not start, it is retried without checkpoints, then without the prefix cache")
    ap.add_argument("--interactive-kv", default="contiguous", choices=["contiguous", "paged", "any"],
                    help="K/V layout the interactive mode may use (default contiguous: each agent owns its memory, user decision 2026-12-07)")
    ap.add_argument("--join-variants", default="BONSAI_AGENT_FUSE=0",
                    help="join-scheduler settings also tried (comma list of K=V+K=V) for configs that meet the capacity rule; '' = none")
    ap.add_argument("--agent-counts", default="1,2,3,4,8,16", help="agent counts the throughput stage measures (each where its context fits)")
    ap.add_argument("--agent-env", default="", help="comma list VAR=value for every agent-engine start (e.g. BONSAI_AGENT_CHUNK=64); saved with the modes")
    ap.add_argument("--agent-split-ok", default="2,3,4,8,16", help="agent counts whose id differences vs one agent are accepted (comma list; '' = exact only). "
                    "Default 8,16: user decision 2026-12-07 08:15Z after wide_split_probe.py (job 8: GEMM-trunk splits are top-2 swaps, "
                    "16 agents all near-tie, 8 agents 2 just past the 0.1 logit line)")
    ap.add_argument("--modes-only", action="store_true", help="re-run only the agent stage and rewrite the modes of this machine's existing profile")
    ap.add_argument("--no-join", action="store_true", help="skip the join test (interactive mode is then not chosen)")
    ap.add_argument("--min-agent-rate", type=float, default=12.0, help="interactive mode: decode tok/s each conversation must keep")
    ap.add_argument("--max-join-ttft", type=float, default=8.0, help="interactive mode: newcomer's time to first token (s), prompt of min-agent-ctx/2 tokens")
    ap.add_argument("--max-freeze", type=float, default=3.0, help="interactive mode: longest pause of a running conversation while a newcomer joins (s)")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry", action="store_true", help="print the plan and exit")
    a = ap.parse_args()
    q = a.quick
    a.rounds = a.rounds or (2 if q else 3)
    a.repeat = a.repeat or (1 if q else 2)
    a.ngen = a.ngen or (64 if q else 96)
    a.long = a.long or (1024 if q else 2048)
    a.fill = a.fill or (4096 if q else 10**6)
    out = a.out or os.path.join(HERE, "autotune_runs", time.strftime("%Y%m%dT%H%MZ", time.gmtime()))
    os.makedirs(out, exist_ok=True)
    tee = open(os.path.join(out, "autotune.log"), "a")
    so = sys.stdout

    class Tee:
        def write(self, s): so.write(s); tee.write(s)
        def flush(self): so.flush(); tee.flush()
    sys.stdout = Tee()

    eng = engine_knobs()
    absent = [k["name"] for k in KNOBS if eng and k["name"] not in eng]
    new_knobs = sorted(eng - {k["name"] for k in KNOBS} - set(NOT_TUNED))
    knobs = [k for k in KNOBS if ((k["name"] in a.knobs.split(",")) if a.knobs else not k.get("optin"))
             and (k.get("needs") != "mtp" or a.mtp) and k["name"] not in absent]
    plan = [(k["name"], k["quick"] if q else k["cands"]) for k in knobs]
    plan = [(n, c) for n, c in plan if c]
    log(f"== autotune {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}  out {out}")
    log(f"mode {'quick' if q else 'full'}: {a.rounds} rounds, {a.repeat} measured pass(es) per process, {a.ngen} tokens per prompt, "
        f"prefill prompt {a.long} tokens; min gain {a.min_gain}%")
    log("knobs: " + "; ".join(f"{n} {c}" for n, c in plan))
    if absent:
        log(f"not in this engine (skipped): {', '.join(absent)}")
    if new_knobs:
        log(f"NEW KNOB(S) the tuner does not cover yet: {', '.join(new_knobs)}  (add to KNOBS or NOT_TUNED in autotune.py)")
    agents_ok = "BONSAI_AGENTS" in eng and not a.no_agents
    nproc = sum(a.rounds * (1 + len(c)) for _, c in plan)
    log(f"about {nproc} engine starts for tuning (+ 3-4 for the fit, + {2 * a.rounds} to confirm, + 1 for the depth curve"
        + (f", + {3 + a.rounds * 4} for the multi-agent stage)" if agents_ok else "; no multi-agent stage: engine has no BONSAI_AGENTS)"))
    if a.dry:
        return 0

    # 1. machine
    log("\n== 1. machine")
    g = tune_key.gpu_info()
    git = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    machine = {"gpu": g, "model": os.path.basename(a.model), "model_id": tune_key.file_id(a.model),
               "mtp": os.path.basename(a.mtp) if a.mtp else "", "mtp_id": tune_key.file_id(a.mtp) if a.mtp else "none",
               "engine_git": git, "cubin_id": tune_key.file_id(os.path.join(HERE, "bonsai_kernels.cubin")),
               "key": tune_key.key(a.model, a.mtp, g)}
    log(json.dumps(machine, indent=1))
    P = tokenize_prompts(a.model, a.long)
    log("prompts: " + ", ".join(f"{k} {len(v)} tokens" for k, v in P["chat"].items()) + f", long {len(P['long'])} tokens")

    T = Tuner(a, P, out)
    t_start = time.time()
    if a.modes_only:   # refresh the agent stage + modes of this machine's existing profile; nothing else changes
        prof, ppath = tune_key.load_profile(a.model, a.mtp, g)
        if prof is None:
            log(f"--modes-only: no profile at {ppath}: run a full autotune first")
            return 1
        T.ctx = int(prof.get("ctx") or 32768)
        agents = tune_agents(T, a, P, {k: str(v) for k, v in (prof.get("env") or {}).items()})
        prof["throughput"], prof["modes"] = agents, modes_of(T.ctx, prof.get("env") or {}, agents)
        prof["new_knobs"], prof["absent_knobs"] = new_knobs, absent   # the old list was from the full run's engine
        prof["modes_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prof["modes_engine_git"] = git
        for p in (ppath, os.path.join(out, "profile.json")):
            with open(p, "w") as fh:
                json.dump(prof, fh, indent=1)
        write_report(out, prof, a)
        log(f"\nprofile updated (agent stage + modes only): {ppath}\nAUTOTUNE DONE (modes only) in {round((time.time() - t_start) / 60, 1)} min")
        return 0
    # 2. fit
    fit = {"ctx": a.ctx or 32768, "skipped": True} if (a.no_fit or a.ctx) else fit_context(T, a, P, out)
    T.ctx = fit["ctx"]

    # 3. baseline / reference ids
    log(f"\n== 3. baseline (engine defaults, ctx {T.ctx})")
    base = T.trial("defaults", {}, "both")
    if not base["ok"]:
        log("FAIL: the engine does not run with its defaults: " + base.get("error", ""))
        return 1
    T.ref_ids = base["ids"]
    acc = {l: f"{v[0]}/{v[1]}" for l, v in base.get("accept", {}).items()}
    log(f"  draft acceptance per prompt: {acc}")

    # 4. tune, one knob at a time
    log("\n== 4. tune (one knob at a time; interleaved rounds)")
    best = {}          # knob -> value; empty string / default = engine default
    decisions = []
    for k in knobs:
        cands = k["quick"] if q else k["cands"]
        name = k["name"]
        if not cands:
            continue
        if k.get("needs") == "mtp" and best.get("BONSAI_ND") == "off":
            decisions.append({"knob": name, "result": "skipped (MTP off)"}); continue
        if k.get("needs") == "pf" and best.get("BONSAI_PREFILL") == "0":
            decisions.append({"knob": name, "result": "skipped (batched prefill off)"}); continue
        inc_v = best.get(name, k["default"])
        log(f"\n-- {name} ({k['what']}): incumbent {inc_v or '(unset)'}, candidates {cands}  [{k['workload']}]")
        inc_env = dict(best)
        configs = [("incumbent", inc_env)] + [(f"{name}={c}", {**best, name: c}) for c in cands if c != inc_v]
        recs = T.ab(configs, k["workload"], a.rounds)
        verdict = T.judge(recs, "incumbent", k["workload"], a.rounds)
        winners = sorted([v for v in verdict.values() if v["ok"]], key=lambda v: -v["gain"])
        chosen = None
        for w in winners:
            env = dict(configs)[w["label"]]
            if w["diffs"]:
                tie, info = T.near_tie(env, w["diffs"], {})
                w["near_tie"] = info
                if not tie:
                    w.update(ok=False, why="ids differ and the split is NOT a near-tie: " + "; ".join(info))
                    continue
            chosen = w
            break
        for v in verdict.values():
            st_ = "WIN" if v is chosen else ("ok, smaller gain" if v["ok"] else "rejected")
            log(f"   {v['label']:28s} {st_:18s} gain {v.get('gain', 0) * 100:+.2f}% {v.get('gains', '')} "
                f"{'' if v['ok'] else v.get('why', '')}{'  ids: ' + str(v['diffs']) if v.get('diffs') else ''}")
        if chosen:
            best[name] = chosen["label"].split("=", 1)[1]
            log(f"   -> {name} = {best[name]}")
        else:
            log(f"   -> {name} stays {inc_v or '(unset)'}")
        decisions.append({"knob": name, "incumbent": inc_v, "result": best.get(name, inc_v), "verdicts": list(verdict.values())})

    tuned = {k["name"]: best.get(k["name"], k["default"]) for k in knobs}
    changed = {k: v for k, v in best.items() if v != next(x["default"] for x in KNOBS if x["name"] == k)}

    # 5. confirm
    confirm = None
    if not a.no_confirm and changed:
        log(f"\n== 5. confirm: defaults vs tuned {changed}")
        recs = T.ab([("defaults", {}), ("tuned", changed)], "both", a.rounds)
        confirm = T.judge(recs, "defaults", "both", a.rounds)["tuned"]
        med = lambda l, f: st.median([f(r) for r in recs[l] if r["ok"]]) if any(r["ok"] for r in recs[l]) else 0
        confirm["defaults"] = {"decode": med("defaults", lambda r: geomean(r["decode"].values())), "prefill": med("defaults", lambda r: r["prefill"])}
        for lab in ("defaults", "tuned"):   # draft acceptance and GPU time per pass (why a draft count wins)
            r0 = next((r for r in recs[lab] if r["ok"]), None)
            confirm[lab + "_passes"] = {l: {"accepted": v[0], "drafted": v[1], "passes": v[2], "ms_per_pass": round(v[3] / max(v[2] - 1, 1), 2)}
                                        for l, v in (r0 or {}).get("accept", {}).items() if len(v) >= 4}
        confirm["tuned"] = {"decode": med("tuned", lambda r: geomean(r["decode"].values())), "prefill": med("tuned", lambda r: r["prefill"])}
        log(f"  defaults: decode {confirm['defaults']['decode']:.1f} tok/s, prefill {confirm['defaults']['prefill']:.0f} tok/s")
        log(f"  tuned:    decode {confirm['tuned']['decode']:.1f} tok/s, prefill {confirm['tuned']['prefill']:.0f} tok/s "
            f"({confirm.get('decode_gain', 0):+.1f}% / {confirm.get('prefill_gain', 0):+.1f}%), ids {'identical' if not confirm['diffs'] else confirm['diffs']}")

    # 6. decode speed at depth (what a long conversation costs), with the tuned settings
    depth = None if a.no_depth else depth_curve(T, a, P, changed)
    # 7. throughput mode: several agents in lockstep (multi_agent.h), when the engine has it
    agents = tune_agents(T, a, P, changed) if agents_ok else None

    # 8. profile
    prof = {"schema": "bonsai.autotune/1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "key": machine["key"], "machine": machine, "mode": "quick" if q else "full", "rounds": a.rounds,
            "ctx": T.ctx, "fit": fit, "env": changed, "tuned_all": tuned,
            "baseline": {"decode": base["decode"], "prefill": base["prefill"], "accept": base.get("accept")},
            "confirm": confirm, "decisions": decisions, "depth": depth, "throughput": agents, "modes": modes_of(T.ctx, changed, agents),
            "new_knobs": new_knobs, "absent_knobs": absent, "minutes": round((time.time() - t_start) / 60, 1),
            "note": "serve.py applies env (unless already set in the environment) and ctx (unless --ctx is given)"}
    pdir = tune_key.PROFILE_DIR
    os.makedirs(pdir, exist_ok=True)
    ppath = os.path.join(pdir, machine["key"] + ".json")
    for p in (ppath, os.path.join(out, "profile.json")):
        with open(p, "w") as f:
            json.dump(prof, f, indent=1)
    write_report(out, prof, a)
    log(f"\nprofile written: {ppath}\nreport: {os.path.join(out, 'report.md')}")
    log(f"AUTOTUNE DONE in {prof['minutes']} min: ctx {T.ctx}, settings {changed or '(engine defaults are best)'}")
    return 0


def modes_of(ctx, env, agents):
    """serve.py --mode picks one of these (bonsai.autotune/1 profiles without "modes" still work: single only).
    single: one conversation at a time, MTP drafts, tuned env, fitted ctx (lowest latency for one person).
    throughput: the agent count with the most total decode tok/s (batch jobs; each conversation may be slow).
    interactive: the most total decode while each conversation keeps a readable rate and joins stay short."""
    m = {"single": {"agents": 0, "ctx": ctx, "why": "lowest latency for one conversation (MTP, tuned settings)"}}
    if agents and agents.get("recommended"):
        b = agents["recommended"]
        m["throughput"] = {"agents": b["agents"], "agent_ctx": b["ctx_per_agent"], "decode_tok_s": b["decode_tok_s"],
                           "env": {**(agents.get("agent_env") or {}), **(b.get("env") or {})}, "kv": b.get("kv", "contiguous"), "pool_tokens": b.get("pool_tokens"), "join_cfg": b.get("join_cfg"),
                           "per_agent_tok_s": b.get("per_agent_tok_s"), "why": "most total decode tok/s"}
    if agents and agents.get("interactive"):
        b = agents["interactive"]
        m["interactive"] = {"agents": b["agents"], "agent_ctx": b["ctx_per_agent"], "decode_tok_s": b["decode_tok_s"],
                            "env": {**(agents.get("agent_env") or {}), **(b.get("env") or {})}, "kv": b.get("kv", "contiguous"), "pool_tokens": b.get("pool_tokens"), "join_cfg": b.get("join_cfg"),
                            "per_agent_tok_s": b.get("per_agent_tok_s"), "join": b.get("join"), "rule": agents.get("interactive_rule"),
                            "why": "most total decode with readable per-conversation speed and short joins"}
    elif agents and "table" in agents:
        m["interactive"] = {"agents": 0, "ctx": ctx, "rule": agents.get("interactive_rule"),
                            "why": "no agent count met the interactive rule: one conversation at a time"}
    return m


def write_report(out, p, a):
    m = p["machine"]
    L = [f"# Autotune: {m['gpu'].get('name', '?')} (driver {m['gpu'].get('driver', '?')}), {m['model']}",
         "", f"{p['created_utc']}, {p['mode']} mode ({p['rounds']} rounds), {p['minutes']} min, engine {m['engine_git']}, key `{p['key']}`", ""]
    f = p["fit"]
    if f.get("measured"):
        L += ["## Context", "", f"VRAM model: {f['fixed_mib']} MiB fixed + {f['mib_per_1k_tokens']} MiB per 1K tokens; "
              f"GPU {f['gpu_total_mib']} MiB, other programs {f['others_mib']} MiB, reserve {f['reserve_mib']} MiB; fits {f['fit_ctx']} tokens, "
              f"engine cap {f['engine_cap']}. **ctx {p['ctx']}**" + (f", filled {f['fill_tokens']} tokens in {f['fill_s']} s: OK" if f.get("verified") else ""), ""]
    else:
        L += ["## Context", "", f"ctx {p['ctx']} (not measured)", ""]
    L += ["## Settings", "", "| knob | default | tuned | candidates (median gain, verdict) |", "|---|---|---|---|"]
    for d in p["decisions"]:
        if "verdicts" not in d:
            L.append(f"| {d['knob']} | | | {d['result']} |"); continue
        dflt = next(x["default"] for x in KNOBS if x["name"] == d["knob"])
        cs = "; ".join(f"{v['label'].split('=', 1)[1]}: {v.get('gain', 0) * 100:+.1f}% {'ok' if v['ok'] else v.get('why', '')}" for v in d["verdicts"])
        L.append(f"| {d['knob']} | {dflt or '(unset)'} | **{d['result'] or '(unset)'}** | {cs} |")
    b = p["baseline"]
    L += ["", "## Speed", "", f"Defaults: decode " + ", ".join(f"{k} {v:.1f}" for k, v in b["decode"].items()) + f" tok/s; prefill {b['prefill']:.0f} tok/s.", ""]
    c = p.get("confirm")
    if c:
        L += [f"Confirm (interleaved, {p['rounds']} rounds): defaults decode {c['defaults']['decode']:.1f} / prefill {c['defaults']['prefill']:.0f} tok/s; "
              f"tuned decode {c['tuned']['decode']:.1f} / prefill {c['tuned']['prefill']:.0f} tok/s "
              f"({c.get('decode_gain', 0):+.1f}% / {c.get('prefill_gain', 0):+.1f}%). Ids vs defaults: "
              f"{'identical on every prompt' if not c['diffs'] else c['diffs']}.", ""]
        if c.get("defaults_passes"):
            L += ["| prompt | defaults: drafts accepted | ms/pass | tuned: drafts accepted | ms/pass |", "|---|---|---|---|---|"]
            for l, d in c["defaults_passes"].items():
                t = c.get("tuned_passes", {}).get(l, {})
                L.append(f"| {l} | {d['accepted']}/{d['drafted']} | {d['ms_per_pass']} | {t.get('accepted', '?')}/{t.get('drafted', '?')} | {t.get('ms_per_pass', '?')} |")
            L.append("")
    else:
        L += ["No setting beat the defaults by the margin: the profile keeps them (and the fitted context).", ""]
    if p.get("depth"):
        L += ["## Speed at depth (tuned settings)", "", "| context already used | decode tok/s | drafts accepted | prompt s |", "|---:|---:|---|---:|"]
        L += [f"| {d['depth']} | {d['decode_tok_s']} | {d['accepted']}/{d['drafted']} | {d['prompt_s']} |" for d in p["depth"] if "depth" in d]
        L.append("")
    t = p.get("throughput")
    if t and t.get("table"):
        L += ["## Throughput mode (several agents, MTP off)", ""]
        if "fixed_mib" in t:
            L += [f"VRAM: {t['fixed_mib']} MiB shared + {t['per_agent_mib']} MiB per agent + {t['mib_per_1k_agent_tokens']} MiB per 1K tokens per agent.", ""]
        L += ["| agents | context each | K/V | total decode tok/s | incl. prompts | per agent | ids = alone | join TTFT s | running agents before / during join | longest freeze s |",
              "|---:|---:|---|---:|---:|---:|---|---:|---|---:|"]
        for r in t["table"]:
            j = r.get("join") or {}
            kv = r.get("kv", "contiguous") + (f" (pool {r['pool_tokens']} tokens)" if r.get("pool_tokens") else "") + (f", {r['join_cfg']}" if r.get("join_cfg") else "")
            L.append(f"| {r['agents']} | {r['ctx_per_agent']} | {kv} | {r.get('decode_tok_s', '-')} | {r.get('wall_tok_s', '-')} | {r.get('per_agent_tok_s', '-')} | "
                     f"{'yes' if r['exact'] else 'near-tie' if r.get('ids_ok') else 'NO'} | {j.get('join_ttft_s', '-')} | {j.get('rate_before', '-')} / {j.get('rate_during', '-')} | {j.get('max_gap_s', '-')} |")
        b = t.get("recommended")
        L += ["", f"Throughput mode: **{b['agents']} agents x {b['ctx_per_agent']} tokens**" if b else "No agent count passed.", ""]
    md = p.get("modes") or {}
    if md:
        L += ["## Modes (`serve.py --mode ...`)", "", "| mode | setting | why |", "|---|---|---|"]
        for k, v in md.items():
            sett = (f"{v['agents']} agents x {v['agent_ctx']}" + (f", paged K/V (pool {v.get('pool_tokens')} tokens)" if v.get("kv") == "paged" else "") + (f", joins {v['join_cfg']}" if v.get("join_cfg") else "")) if v.get("agents") else f"one conversation, ctx {v.get('ctx')}"
            L.append(f"| {k} | {sett} | {v.get('why', '')} |")
        if md.get("interactive", {}).get("rule"):
            r = md["interactive"]["rule"]
            L += ["", f"Interactive rule: >= {r['min_agent_rate']} tok/s per conversation, join of a {r['join_prompt_tokens']}-token prompt "
                  f"<= {r['max_join_ttft_s']} s to first token, running conversations never pause > {r['max_freeze_s']} s."]
        L.append("")
    if p.get("new_knobs"):
        L += [f"**New engine knobs not covered by the tuner:** {', '.join(p['new_knobs'])}", ""]
    if f.get("cap_limited"):
        L += [f"**Context is limited by the engine (MAXSEQ), not VRAM:** VRAM would fit {f['fit_ctx']} tokens.", ""]
    L += ["Gate: ids identical to the defaults on every prompt (en, code, fr, zh, long), or a split only at a near-tie. "
          "Lossy toggles are never tried.", ""]
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())

