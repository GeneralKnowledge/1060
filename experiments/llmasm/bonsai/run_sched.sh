#!/bin/bash
# Scheduler telemetry + arrival-pattern benchmark (thread "Build a self-organising multi-agent scheduler", 2026-12-12).
#   0  CPU self-test (agent_scheduler_bench against serve_selftest/fake_sched.py, ~1 min)
#   1  build bonsai_serve (host code only: ATEL telemetry; the cubin is unchanged)
#   2  agent_scheduler_bench.py: policies x scenarios S1-S8 on the 9B (8 slots x 8K; without checkpoints if admission refuses)
# Env: MODEL, AGENTS (8), CTX (8192), WINDOW (30), DRAIN (45), POLICIES (single,fixed,default,wc), SCENARIOS (all), ARGS.
# ~30-35 min with the defaults; WINDOW=20 POLICIES=single,default,wc ~18-20 min. Log + results: sched_runs/<time>/
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="${OUT:-$HERE/sched_runs/$(date -u +%Y%m%dT%H%MZ)}"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_sched.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
FAKE_TIME_SCALE=0.02 timeout 600 python3 "$HERE/agent_scheduler_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_sched.py" \
  --window 10 --drain 20 --out "$T/o" | grep RESULT | sed 's/^/selftest: /' | grep -q DONE || { echo "RESULT: FAIL (self-test)"; exit 1; }
echo "selftest: DONE"; rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
[ -n "$ENGINE" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. agent_scheduler_bench"
timeout 3600 python3 "$HERE/agent_scheduler_bench.py" --model "$MODEL" --agents "${AGENTS:-8}" --ctx "${CTX:-8192}" --window "${WINDOW:-30}" \
  --drain "${DRAIN:-45}" --policies "${POLICIES:-single,fixed,default,wc}" ${SCENARIOS:+--scenarios $SCENARIOS} --out "$OUT" ${ENGINE:+--engine "$ENGINE"} ${ARGS:-}
RC=$?
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC, summary $OUT/SUMMARY.txt)"
