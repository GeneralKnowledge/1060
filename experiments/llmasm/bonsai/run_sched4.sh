#!/bin/bash
# Step 4 (adaptive concurrency, BONSAI_AGENT_WIDTH=1, opt-in) on the laptop, ~15-20 min:
#   0  CPU self-test: bench default vs width on the fake engine (S10), exactness under AGEMM 1 9 must be "0 differ"
#   1  build bonsai_serve (host code only; cubin unchanged)
#   2  performance: default vs width on S2, S3c, S6, S8, S10 (default kernels), 8 slots x 8K, window 30 s;
#      eas vs easw on S9 (background requests held, interactive never)
#   3  exactness: default vs width on S10 with AGEMM 1 9 (ids must not depend on holding)
# The SUMMARY's "width" lines give how often requests were held and the learned pass-time model t(w) (width:ms:passes).
# Env: MODEL, ENGINE (cloud tests), OUT. Log + results: sched_runs/<time>-step4/
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="${OUT:-$HERE/sched_runs/$(date -u +%Y%m%dT%H%MZ)-step4}"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_sched4.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
FAKE_TIME_SCALE=0.02 timeout 600 python3 "$HERE/agent_scheduler_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_sched.py" \
  --window 20 --drain 20 --policies default,width --scenarios S10 --agemm "1 9" --out "$T/o" | grep -E "RESULT|exactness" | sed 's/^/selftest: /'
grep -q "0 differ" "$T/o/SUMMARY.txt" || { echo "RESULT: FAIL (bench self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
[ -n "$ENGINE" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. default vs width"
timeout 2400 python3 "$HERE/agent_scheduler_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --window "${WINDOW:-30}" --drain 45 \
  --policies default,width --scenarios "${SCENARIOS:-S2,S3c,S6,S8,S10}" --out "$OUT/perf" ${ENGINE:+--engine "$ENGINE"}; RC1=$?
timeout 1200 python3 "$HERE/agent_scheduler_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --window "${WINDOW:-30}" --drain 45 \
  --policies eas,easw --scenarios S9 --out "$OUT/bg" ${ENGINE:+--engine "$ENGINE"}; RC2=$?
echo "== 3. exactness (AGEMM 1 9)"
timeout 1200 python3 "$HERE/agent_scheduler_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --window "${WINDOW:-30}" --drain 45 \
  --policies default,width --scenarios S10 --agemm "1 9" --out "$OUT/exact" ${ENGINE:+--engine "$ENGINE"}; RC3=$?
{ for d in perf bg exact; do echo "## $d"; cat "$OUT/$d/SUMMARY.txt" 2>/dev/null || echo "(no SUMMARY)"; done; } > "$OUT/SUMMARY.txt"
echo "RESULT: $([ $RC1 = 0 ] && [ $RC2 = 0 ] && [ $RC3 = 0 ] && echo PASS || echo FAIL) (perf rc $RC1, bg rc $RC2, exact rc $RC3, summary $OUT/SUMMARY.txt)"
