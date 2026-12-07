#!/bin/bash
# Joins on a busy 16-agent engine: prefill chunk size / policy (ACHUNK) and fused passes (AFUSE), ~15-20 min.
#   0  CPU self-test (join_bench against the protocol fake)
#   1  build bonsai_serve
#   2  join_bench 16 agents x 4K (BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0; 16 x 3K if admission refuses):
#      8 agents generate 512 tokens while 8 join with 0.7-3K-token prompts (staggered, burst); chunk 16/32/64/128
#      x each/fifo + fused; ids exact across configurations; aggregate tok/s incl. prompts, running agents'
#      slowdown during joins, joiner TTFT, admission window, per-agent rates
# Env: MODEL, GEN (128), LONG_GEN (512), CONFIGS, SCENARIOS (staggered,burst,cold). Log: join_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/join_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_join.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
timeout 600 python3 "$HERE/join_bench.py" --model "$T/tiny.gguf" --agents 16 --gen 40 --long-gen 300 --configs "chunk 16 each,chunk 64 fifo,fused 16-w" \
  --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest join_bench: /' || { echo "RESULT: FAIL (self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. join_bench, 16 agents x 4K"
export BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0
timeout 2400 python3 "$HERE/join_bench.py" --model "$MODEL" --agents 16 --ctx 4096 --gen "${GEN:-128}" --long-gen "${LONG_GEN:-512}" --configs "${CONFIGS:-}" --scenarios "${SCENARIOS:-staggered,burst,cold}" 2>&1 | tee "$OUT/j16.log"
RC=$?
if grep -q "ADMISSION REFUSED" "$OUT/j16.log"; then
  echo "== 2b. 16 x 4K refused by admission: 16 x 3K"
  timeout 2400 python3 "$HERE/join_bench.py" --model "$MODEL" --agents 16 --ctx 3072 --gen "${GEN:-128}" --long-gen "${LONG_GEN:-512}" --configs "${CONFIGS:-}" --scenarios "${SCENARIOS:-staggered,burst,cold}"; RC=$?
fi
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
