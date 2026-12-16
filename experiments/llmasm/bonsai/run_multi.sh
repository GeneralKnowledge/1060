#!/bin/bash
# Several 9B agents on one GPU (BONSAI_AGENTS, multi_agent.h): one bundled laptop run, ~10 minutes.
#   0  CPU self-test of multi_bench.py against a protocol fake (no GPU)
#   1  build bonsai_serve
#   2  multi_bench.py: stock engine ids (MTP off) + MTP speed, then 1/2/3/4 agents and a staggered run,
#      every agent's ids vs the same prompt alone and vs the stock engine; speed per agent and in total; GPU memory
#   2b the same prompts alone with the old 5-slot DeltaNet ring (BONSAI_AGENT_RING=5): ids must match, memory per agent
#   4  width sweep (q2_bench WIDTH=1): are 5-8 column mat-vecs worth it vs 4 columns, on real 9B tensors
#   3  capacity: does the agent engine load with 4 agents x 16K, 4 x 32K and 2 x 32K context (memory only)
#   5  throughput mode through the HTTP server (serve_agents_check.py): serve.py --agents 4 vs the default server
#      (answers, single-request latency, total tok/s, JSON-schema requests at once, two-turn continuation, queueing)
# Env: MODEL, MTP, GEN (192), CTX (8192 per agent), SKIP_RING5=1, SKIP_CAPACITY=1, SKIP_WIDTH=1, SKIP_SERVE=1,
#      FROM_STEP=3 (skip the self-test and steps 2/2b: build, then capacity + width sweep only). Log: multi_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUT="$HERE/multi_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_multi.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
[ -f "$MTP" ] || { echo "no MTP file at $MTP: skipping the MTP speed reference"; MTP=""; }
RC=0
if [ "${FROM_STEP:-0}" -lt 3 ]; then
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 | grep RESULT | sed 's/^/selftest: /'
ST=$?
# capture first, then grep: with pipefail, "bench | grep -q" took the bench's own exit status (1 on the expected
# FAIL, or SIGPIPE once grep -q quit), so a correctly detected split looked like a failed self-test
SPLIT_OUT=$(FAKE_SPLIT=1 python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 --skip-stock 2>&1)
echo "$SPLIT_OUT" | grep -q "RESULT: FAIL" && echo "selftest: deliberate split detected (RESULT: FAIL as expected)" || { echo "selftest: split not detected"; ST=1; }
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest serve.py: /' || ST=1
AGENTS=4 bash "$HERE/serve_selftest/run.sh" | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest serve.py --agents 4: /' || ST=1
rm -rf "$T"; [ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }
fi
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
[ -n "$NIGHT" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
if [ "${FROM_STEP:-0}" -lt 3 ]; then
echo "== 2. multi_bench"
timeout 1200 python3 "$HERE/multi_bench.py" --model "$MODEL" ${MTP:+--mtp "$MTP"} --gen "${GEN:-192}" --ctx "${CTX:-8192}" --ids-out "$OUT/ids_ring1.json"
RC=$?
if [ -z "$SKIP_RING5" ]; then
echo "== 2b. A/B: the server's 5-slot DeltaNet ring (BONSAI_AGENT_RING=5) vs the default 1 slot in place: same ids, memory"
BONSAI_AGENT_RING=5 timeout 600 python3 "$HERE/multi_bench.py" --model "$MODEL" --gen "${GEN:-192}" --ctx "${CTX:-8192}" --skip-stock --alone-only --ids-ref "$OUT/ids_ring1.json"
RC2=$?; [ $RC = 0 ] && RC=$RC2
fi
else echo "FROM_STEP=$FROM_STEP: self-test and steps 2/2b skipped"; fi
if [ -z "$SKIP_CAPACITY" ]; then
  echo "== 3. capacity (load only)"
  for sc in "4 16384" "4 32768" "2 32768"; do
    set -- $sc
    (sleep 55; echo "capacity $1 x $2: nvidia-smi used,total MiB $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)") &
    SMI=$!
    (sleep 60; echo QUIT) | BONSAI_AGENTS=$1 BONSAI_AGENT_CTX=$2 timeout 120 "$HERE/bonsai_serve" "$MODEL" "$HERE/bonsai_kernels.cubin" 2>&1 \
      | grep -E "^\[agents\]|READY|rror|FAIL|DIE" | sed "s/^/capacity $1 x $2: /"
    wait $SMI   # not a bare wait: that also waits for the exec > >(tee ...) logger and never returns (hung run 20261206T2219Z)
  done
fi
if [ -z "$SKIP_WIDTH" ]; then
  echo "== 4. width sweep: k_q2c1..4 vs wider k_q2c5..8 and the GEMMs at 5..16 columns (per pass and per column-token)"
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/q2_bench" "$HERE/q2_bench.c" -lm && \
  NO_COLS=1 NO_GEMM=1 WIDTH=1 REPS=${REPS:-30} timeout 600 "$HERE/q2_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" \
      blk.0.attn_qkv.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight blk.0.ffn_down.weight token_embd.weight \
    | grep -vE "^    k_q2_r[124] "
  WRC=${PIPESTATUS[0]}; [ "$WRC" = 0 ] || { echo "width sweep failed (exit $WRC)"; RC=1; }
fi
if [ -z "$SKIP_SERVE" ]; then
  echo "== 5. throughput mode through serve.py (--agents 4) vs the default server"
  timeout 2400 python3 "$HERE/serve_agents_check.py" --model "$MODEL" ${MTP:+--mtp "$MTP"} --agents 4 --gen "${SERVE_GEN:-128}" --out "$OUT"
  SRC=$?; [ $SRC = 0 ] || { echo "serve_agents_check failed (exit $SRC)"; RC=1; }
fi
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
