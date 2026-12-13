#!/bin/bash
# Step 3 (scheduling contract, opt-in) on the laptop, ~15-20 min:
#   0  CPU self-tests: serve.py --agents 2 --agent-policy (fields, warm-state protection, cancel) + bench on fake_sched
#   1  build bonsai_serve (host code only; cubin unchanged)
#   2  spill_probe.py: host-RAM state tier (save / restore an agent's state + K/V, round trip checked), ~1 min
#   3  agent_scheduler_bench.py default vs eas on S4, S5, S9 with AGEMM 1 9 (ids comparable across policies:
#      exactness of pausing / HRRN order), 8 slots x 8K, window 30 s
# Env: MODEL, WINDOW (30), SCENARIOS (S4,S5,S9), POLICIES (default,eas). Log + results: sched_runs/<time>-step3/
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="${OUT:-$HERE/sched_runs/$(date -u +%Y%m%dT%H%MZ)-step3}"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_sched3.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-tests"
AGENTS=2 POLICY=1 bash "$HERE/serve_selftest/run.sh" > "$OUT/selftest_serve.log" 2>&1 || { tail -20 "$OUT/selftest_serve.log"; echo "RESULT: FAIL (serve self-test)"; exit 1; }
echo "selftest serve.py --agent-policy: $(grep -c '^PASS' "$OUT/selftest_serve.log") checks passed"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
FAKE_TIME_SCALE=0.02 timeout 600 python3 "$HERE/agent_scheduler_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_sched.py" \
  --window 10 --drain 20 --policies default,eas --scenarios S5,S9 --agemm "1 9" --out "$T/o" | grep -E "RESULT|exactness" | sed 's/^/selftest: /'
grep -q "0 differ" "$T/o/SUMMARY.txt" || { echo "RESULT: FAIL (bench self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
[ -n "$ENGINE" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. spill probe"
timeout 300 python3 "$HERE/spill_probe.py" --model "$MODEL" --out "$OUT" ${ENGINE:+--engine "$ENGINE"}; RC1=$?
echo "== 3. default vs eas"
timeout 2400 python3 "$HERE/agent_scheduler_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --window "${WINDOW:-30}" --drain 45 \
  --policies "${POLICIES:-default,eas}" --scenarios "${SCENARIOS:-S4,S5,S9}" --agemm "1 9" --out "$OUT" ${ENGINE:+--engine "$ENGINE"}; RC2=$?
echo "RESULT: $([ $RC1 = 0 ] && [ $RC2 = 0 ] && echo PASS || echo FAIL) (spill rc $RC1, bench rc $RC2, summary $OUT/SUMMARY.txt)"
