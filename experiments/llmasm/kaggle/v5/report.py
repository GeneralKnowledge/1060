#!/usr/bin/env python3
"""Kaggle bundle v5: consolidated report from the per-experiment results.
   report.py RES_DIR   ->  RES_DIR/REPORT.md, RES_DIR/results.json (and REPORT.md printed)
Reads RES_DIR/<lane>/<experiment>/{status.json,log.txt} and RES_DIR/manifest*.json. Never decides a result
itself: statuses come from each experiment's exit code (exp.sh), and the id checks are copied as the tools
printed them, with exact / near-tie / genuine counted separately (a near-tie split is never folded into
"exact", and a genuine disagreement is never hidden by a PASS elsewhere)."""
import glob, json, os, re, sys

RES = sys.argv[1]
ORDER = ["PASS", "FAIL", "TIMEOUT", "SKIPPED", "INCONCLUSIVE"]
# lines worth keeping per experiment (prefix match on the experiment name)
PICK = {
    "a_qwen3":   r"tok/s|identical|near-tie|MISMATCH|llama.cpp |RESULT|FAIL|speed-up",
    "b_9b":      r"^no-CUDA engine :|^llama.cpp CUDA :|^speed-up|uploaded in|ready after|identical|near-tie|MISMATCH|INCOMPLETE|BENCH (OK|FAILED)",
    "c_9b_mtp":  r"MTP ND|accepted|one-token|vs llama|identical|near-tie|MISMATCH|MTP (OK|FAILED)|^#####|prompt \(",
    "d_":        r"first difference|no divergence|prefers|verdict|near-tie|genuine|worst|position|SELFTEST|FAIL|rel",
    "e_27b_layers": r"worst layer|LAYERS OK|LAYER CHECK FAILED|token 0|uploaded in|FAIL",
    "e_27b_bench":  r"^no-CUDA engine :|^llama.cpp CUDA :|^speed-up|uploaded in|ready after|identical|near-tie|MISMATCH|INCOMPLETE|BENCH (OK|FAILED)",
    "e_27b_":    r"first difference|no divergence|prefers|verdict|near-tie|genuine|worst|position|SELFTEST|FAIL",
    "f_tune":    r"^STAGE|^RESULT|INFO (CORRECTNESS|MONITOR) SUMMARY|INFO defaults vs|INFO ACCEPT|speed|TTFT|x \(|paired|ALL OK|spill|occupancy|FAIL",
    "g_t4":      r"^dec_|^pre_|default|identical|differ|FAIL",
    "h_multi":   r"agents?|total|tok/s|identical|RESULT|capacity|GB|FAIL",
    "t_q2bench": r"k_q2m|k_q2g16w4_|\.weight|ALL OK|FAIL",
    "t_tune":    r"^STAGE|^RESULT|INFO (CORRECTNESS|MONITOR) SUMMARY|INFO ACCEPT|tensor cores|speed|TTFT|x \(|paired|FAIL",
    "t_autotune": r"^==|fit|ctx|VRAM|keep|reject|gain|chosen|mode|agents|tok/s|RESULT|FAIL",
    "i_serve":   r"^STAGE|RESULT|SUMMARY|exact|near-tie|genuine|TTFT|tok/s|needle|FAIL",
}
CLASSIFY = [   # (regex on a log line, class) for the id checks; first match wins
    (re.compile(r"greedy tokens identical: (\d+)/(\d+)|token ids identical|no divergence"), "exact"),
    (re.compile(r"near-tie at position|split at a near-tie"), "near-tie"),
    (re.compile(r"MISMATCH at position"), "genuine"),
]
SUMMARY_RX = re.compile(r"INFO (CORRECTNESS|MONITOR|REUSE ALIGNMENT) SUMMARY.*?(\d+) exact.*?(\d+) near-tie.*?(\d+) genuine")

def pick(name):
    for k in sorted(PICK, key=len, reverse=True):
        if name.startswith(k): return re.compile(PICK[k])
    return re.compile(r"RESULT|FAIL|PASS")

exps = []
for st in sorted(glob.glob(os.path.join(RES, "*", "*", "status.json"))):
    d = os.path.dirname(st); s = json.load(open(st))
    log = open(os.path.join(d, "log.txt"), errors="replace").read() if os.path.exists(os.path.join(d, "log.txt")) else ""
    lines = [l.rstrip() for l in log.replace("\r", "\n").split("\n")]
    rx = pick(s["name"])
    key = [l for l in lines if rx.search(l)]
    s["key_lines"] = key[:60] + ([f"... {len(key) - 60} more in log.txt"] if len(key) > 60 else [])
    s["tail"] = [l for l in lines if l.strip()][-8:]
    ids = {"exact": 0, "near-tie": 0, "genuine": 0}
    for l in lines:
        if l.startswith("INFO"): continue
        for r, c in CLASSIFY:
            if r.search(l): ids[c] += 1; break
    s["suite_summaries"] = [{"what": m.group(1).lower(), "exact": int(m.group(2)), "near_tie": int(m.group(3)), "genuine": int(m.group(4))}
                            for m in map(SUMMARY_RX.search, lines) if m]
    # a suite that prints its own totals (tune_check, serve_check) is counted from those totals only: its
    # per-check lines are already in them; MONITOR (fr / zh) and reuse-alignment totals are shown, not counted
    cor = [x for x in s["suite_summaries"] if x["what"] == "correctness"]
    if cor:
        ids = {"exact": sum(x["exact"] for x in cor), "near-tie": sum(x["near_tie"] for x in cor), "genuine": sum(x["genuine"] for x in cor)}
    s["id_checks"] = ids
    exps.append(s)

man = {}
for f in ("manifest.json", "manifest_start.json"):
    p = os.path.join(RES, f)
    if os.path.exists(p): man = json.load(open(p)); break
count = {k: sum(1 for e in exps if e["status"] == k) for k in ORDER}
tot = {"exact": 0, "near-tie": 0, "genuine": 0}
for e in exps:
    for k in tot: tot[k] += e["id_checks"][k]

out = []
w = out.append
git = man.get("git", {}) if isinstance(man.get("git"), dict) else {}
w(f"# Kaggle T4 bundle report (plan {man.get('env', {}).get('PLAN', 'v5')})\n")
w(f"- Commit {git.get('commit', '?')} ({git.get('branch', '?')}), tree hash {man.get('tree_hash', '?')}, manifest {man.get('time_utc', '?')}")
gp = [l for l in str(man.get("gpus", "")).split("\n")[1:] if l.strip()]
for g in gp: w(f"- GPU {g}")
for n, mm in sorted(man.get("models", {}).items()):
    if isinstance(mm, dict) and "sha256" in mm: w(f"- Model {n}: {mm['bytes'] / 1e9:.2f} GB, sha256 {mm['sha256'][:16]}, {mm['hf']}")
w(f"- Experiments: " + ", ".join(f"{count[k]} {k}" for k in ORDER if count[k]))
w(f"- Id checks over all experiments (each counted once, as the tools printed them; suite summaries are the "
  f"tools' own totals): {tot['exact']} exact, {tot['near-tie']} near-tie, {tot['genuine']} genuine")
w("")
w("| Lane | Experiment | Status | Time | Exact | Near-tie | Genuine | Note |")
w("|---|---|---|---|---|---|---|---|")
for e in sorted(exps, key=lambda e: (e["lane"], e["name"])):
    i = e["id_checks"]
    w(f"| {e['lane']} | {e['name']} | {e['status']} | {e.get('seconds', 0) // 60} min | {i['exact']} | {i['near-tie']} | {i['genuine']} | {e.get('note', '')} |")
w("\nThe 27B layer check (e_27b_layers) covers token 0 only, layer by layer; the multi-position checks are d_9b_drift and e_27b_drift.")
for e in sorted(exps, key=lambda e: (e["lane"], e["name"])):
    w(f"\n## {e['lane']} / {e['name']}: {e['status']}\n")
    if e.get("cmd"): w(f"`{e.get('env', '')} {e['cmd']}`".replace("``", "`") + "\n")
    for s in e["suite_summaries"]:
        w(f"- {s['what']} summary: {s['exact']} exact, {s['near_tie']} near-tie, {s['genuine']} genuine")
    body = e["key_lines"] or e["tail"]
    if body: w("```\n" + "\n".join(body) + "\n```")
md = "\n".join(out) + "\n"
open(os.path.join(RES, "REPORT.md"), "w").write(md)
json.dump({"manifest": {k: man.get(k) for k in ("time_utc", "git", "tree_hash", "gpus", "models", "env", "cubin_stamp")},
           "counts": count, "id_checks_total": tot, "experiments": exps}, open(os.path.join(RES, "results.json"), "w"), indent=1)
print(md)
print(f"REPORT: {os.path.join(RES, 'REPORT.md')}  results: {os.path.join(RES, 'results.json')}")
