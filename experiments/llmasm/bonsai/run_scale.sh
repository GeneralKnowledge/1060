#!/bin/bash
# 8 and 16 agents (agent table + GEMM decode, multi_agent.h): one bundled laptop run, ~20-25 minutes.
#   0  CPU self-tests: serve.py (default and --agents 4), multi_bench and scale_bench against protocol fakes
#   1  build bonsai_serve
#   2  multi_bench at 4 agents (now through the agent table, mat-vec trunk): ids vs the stock engine and vs alone
#   3  scale_bench 8 agents x 8K: crossover (4 agents mat-vec vs GEMM, 8- vs 16-column tiles), ids exact vs alone
#      with uniform kernels (all at once, staggered joins with long prompts, other slots), default policy speed,
#      fairness at joins, VRAM
#   4  scale_bench 16 agents x 4K (no checkpoint / prefix slots, to fit); if admission refuses it, 16 x 3K
#   5  (SERVE=1) serve_agents_check.py with --agents 8
# Env: MODEL, GEN (128), SERVE=1. Log: scale_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/scale_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_scale.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
G=${GEN:-128}; RC=0
if [ -z "$NIGHT" ]; then   # NIGHT=1: run_night.sh already built and self-tested this checkout
echo "== 0. CPU self-tests"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null; ST=0
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest serve.py: /' || ST=1
AGENTS=4 bash "$HERE/serve_selftest/run.sh" | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest serve.py --agents 4: /' || ST=1
python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 | grep RESULT | sed 's/^/selftest multi_bench: /' || ST=1
python3 "$HERE/scale_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest scale_bench: /' || ST=1
rm -rf "$T"; [ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }
fi
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
[ -n "$NIGHT" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. multi_bench, 4 agents through the agent table (mat-vec trunk): ids vs stock and vs alone"
timeout 1200 python3 "$HERE/multi_bench.py" --model "$MODEL" --gen "$G" --ctx 8192 || RC=1
echo "== 3. scale_bench, 8 agents x 8K"
timeout 1500 python3 "$HERE/scale_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --gen "$G" || RC=1
echo "== 4. scale_bench, 16 agents x 4K (BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0)"
BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0 timeout 1800 python3 "$HERE/scale_bench.py" --model "$MODEL" --agents 16 --ctx 4096 --gen "$G" 2>&1 | tee "$OUT/s16.log"
S16=$?
if grep -q "ADMISSION REFUSED" "$OUT/s16.log"; then
  echo "== 4b. 16 x 4K refused by admission: 16 agents x 3K"
  BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0 timeout 1800 python3 "$HERE/scale_bench.py" --model "$MODEL" --agents 16 --ctx 3072 --gen "$G"; S16=$?
fi
[ $S16 = 0 ] || RC=1
if [ -n "$SERVE" ]; then
  echo "== 5. serve.py --agents 8 vs the default server"
  timeout 2400 python3 "$HERE/serve_agents_check.py" --model "$MODEL" --agents 8 --gen "$G" --out "$OUT" || RC=1
fi
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
