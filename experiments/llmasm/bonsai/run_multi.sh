#!/bin/bash
# Several 9B agents on one GPU (BONSAI_AGENTS, multi_agent.h): one bundled laptop run, ~5 minutes.
#   0  CPU self-test of multi_bench.py against a protocol fake (no GPU)
#   1  build bonsai_serve
#   2  multi_bench.py: stock engine ids (MTP off) + MTP speed, then 1/2/3/4 agents and a staggered run,
#      every agent's ids vs the same prompt alone and vs the stock engine; speed per agent and in total; GPU memory
#   3  capacity: does the agent engine load with 4 agents x 16K and 2 agents x 32K context (memory only)
# Env: MODEL, MTP, GEN (192), CTX (8192 per agent), SKIP_CAPACITY=1. Log: multi_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUT="$HERE/multi_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_multi.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
[ -f "$MTP" ] || { echo "no MTP file at $MTP: skipping the MTP speed reference"; MTP=""; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 | grep RESULT | sed 's/^/selftest: /'
ST=$?; FAKE_SPLIT=1 python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 --skip-stock | grep -q "RESULT: FAIL" || { echo "selftest: split not detected"; ST=1; }
rm -rf "$T"; [ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. multi_bench"
timeout 1200 python3 "$HERE/multi_bench.py" --model "$MODEL" ${MTP:+--mtp "$MTP"} --gen "${GEN:-192}" --ctx "${CTX:-8192}"
RC=$?
if [ -z "$SKIP_CAPACITY" ]; then
  echo "== 3. capacity (load only)"
  for sc in "4 16384" "2 32768"; do
    set -- $sc
    (sleep 55; echo "capacity $1 x $2: nvidia-smi used,total MiB $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)") &
    (sleep 60; echo QUIT) | BONSAI_AGENTS=$1 BONSAI_AGENT_CTX=$2 timeout 120 "$HERE/bonsai_serve" "$MODEL" "$HERE/bonsai_kernels.cubin" 2>&1 \
      | grep -E "^\[agents\]|READY|rror|FAIL|DIE" | sed "s/^/capacity $1 x $2: /"
    wait
  done
fi
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (multi_bench rc $RC)"
