#!/bin/bash
# Prompt-processing rate at ~4K context: the fork's llama-bench pp512 (512-token batches) vs our engine's 16-token
# prefill pass, to check how much of the concurrent-prefill gap (summarisation test, 8 agents x 3.7K: fork 94 s vs
# ours 124 s) is GEMM speed. ~10 min.
#   1 fork llama-bench -p 512 -n 0 at depth 0 and 4096 (-d); if this build has no -d: -p 4096 and -p 4608, the
#     marginal rate of the last 512 tokens = 512 / (t4608 - t4096)
#   2 ours, prefill_profile.py --lens 4096: TTFT + PROF of one 16-token pass at position ~4K (kernel split: GEMM,
#     attention, DeltaNet, prep), with (a) single-session defaults and (b) the agent engine's prefill kernels
#     (BONSAI_PF_SCALE=32 BONSAI_PF_ATT=2 BONSAI_PF_DELTA=2, what the 8-agent summarisation run used)
# Env: MODEL, FORK (dir with llama-bench). Log: pp_runs/<time>/run.log
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
OUT="$HERE/pp_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_ppcompare.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) fork ${FORK:-NOT FOUND}"
RC=0
if [ -x "$FORK/llama-bench" ]; then
  echo "== 1. fork llama-bench pp512 at depth 0 / 4096"
  if ! "$FORK/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 512 -n 0 -d 0,4096 -r 3 2>&1 | grep -E "model|pp512|---|error"; then
    echo "   (no -d in this build) -p 4096,4608:"
    "$FORK/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 4096,4608 -n 0 -r 3 -o csv 2>/dev/null | tee "$OUT/fork.csv" | grep -E "pp|n_prompt" | head -5
    python3 - "$OUT/fork.csv" <<'PY'
import csv, sys
rows = {int(r["n_prompt"]): float(r["avg_ts"]) for r in csv.DictReader(open(sys.argv[1])) if r.get("n_prompt", "0") != "0"}
if 4096 in rows and 4608 in rows:
    t1, t2 = 4096 / rows[4096], 4608 / rows[4608]
    print(f"FORK marginal 4096->4608: {512 / (t2 - t1):.1f} tok/s (pp4096 {rows[4096]:.1f}, pp4608 {rows[4608]:.1f} tok/s)")
PY
  fi
else echo "FORK llama-bench not found (FORK=dir)"; RC=1; fi
echo; echo "== 2a. ours, single-session defaults, 16-token pass at ~4K"
python3 "$HERE/prefill_profile.py" --model "$MODEL" --lens 4096 2>&1 | grep -vE "^\[" | tail -25 || RC=1
echo; echo "== 2b. ours, agent-engine prefill kernels (PF_SCALE 32, PF_ATT 2, PF_DELTA 2)"
BONSAI_PF_SCALE=32 BONSAI_PF_ATT=2 BONSAI_PF_DELTA=2 python3 "$HERE/prefill_profile.py" --model "$MODEL" --lens 4096 2>&1 | grep -vE "^\[" | tail -25 || RC=1
echo; echo "RESULT: $([ $RC = 0 ] && echo DONE || echo "FAIL ($RC)")"
exit $RC
