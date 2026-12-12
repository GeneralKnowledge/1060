#!/bin/bash
# The 9B comparison table in one bundled laptop run (~45 min; no sudo, no downloads). Every row is measured from
# the client side the same way (table_bench.py: same 4 chat prompts, greedy, thinking off, 256 tokens; fresh
# prompts for TTFT), servers started one at a time, configurations interleaved over ROUNDS rounds (order rotated
# each round) and reported as the median of the round medians. Writes table_runs/<time>/run.log + TABLE.md.
#
# Rows (decode: total and per-conversation tok/s):
#   fork-plain     PrismML fork llama-server, Q2_0 9B                        (-ngl 99 -fa 1 -np 1)
#   fork-mtp1/2    fork llama-server, PQ2_0-MTP 9B, --spec-type draft-mtp, n-max 1 / 2 (the daily setup is 2)
#   fork-np4       fork llama-server, Q2_0, 4 parallel slots (-np 4 -c 32768), 3 and 4 concurrent conversations
#   ours-plain     serve.py, no MTP (one token per pass)
#   ours-nd1/nd2   serve.py, MTP (4-bit MTP layer = default), 1 / 2 drafts per pass
#   ours-agents4   serve.py --agents 4 (throughput mode): 1, 2, 3 and 4 concurrent conversations
#   ours-adapt     serve.py, MTP with the default adaptive draft count (1 or 2 per pass; BONSAI_ND_ADAPT=1)
#   with MODEL_PTQ1 (the lossless PTQ1_0 repack of MODEL; port thread, Kaggle v8):
#   fork-p1        fork llama-server on the PTQ1_0 repack         ours-p1 / ours-p1adapt  serve.py on it, plain / MTP adaptive
#   (PTQ1_0 rows are compared with the Q2_0 references: same weight values, other summation order -> near-ties expected)
# TTFT: ~256-token prompts every round (fork-plain, fork-mtp2, ours-plain, ours-nd1), then one ~30K-token prompt
# on fork-plain and ours-nd1 (ctx 32768 both). Correctness: ours-* texts vs ours-plain and fork-mtp* vs fork-plain
# (greedy MTP and agents must be identical to plain).
# Env: MODEL, MODEL_PTQ1 (optional), MTP, FORK (dir with llama-server), ROUNDS (3), GEN (256), LONG (30000; 0 skips), SKIP_FORK=1,
#      SKIP_AGENTS=1, ONLY="cfg cfg" (subset), PORT (8099)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin \
                     $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin 2>/dev/null | head -1)}
ROUNDS=${ROUNDS:-3}; GEN=${GEN:-256}; LONG=${LONG:-30000}; PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT
OUT="$HERE/table_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
echo "== run_table.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
echo "fork: ${FORK:-NOT FOUND}"; [ -n "$FORK" ] && "$FORK/llama-server" --version 2>&1 | tail -2
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
[ -z "$FORK" ] && [ -z "$SKIP_FORK" ] && { echo "RESULT: FAIL (no fork llama-server; FORK=dir or SKIP_FORK=1)"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.mem --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest: /'
AGENTS=4 PORT=8318 bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest agents: /'

SP=
stop() {   # the server and its engine child (serve.py starts bonsai_serve); wait until both are gone
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() {   # wait for /health; 0 = up
  for i in $(seq 1 600); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1
}
start() {   # start <cfg> [ctx]: one server for a configuration
  local cfg=$1 ctx=${2:-8192} log="$OUT/server_$1_$(date +%H%M%S).log"
  stop; gpu_wait >/dev/null
  case $cfg in
    fork-plain) GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" -ngl 99 -fa 1 -np 1 -c $ctx --jinja --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
    fork-mtp1|fork-mtp2) GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MTP" -ngl 99 -fa 1 -np 1 -c $ctx --jinja --host 127.0.0.1 --port $PORT \
                   --spec-type draft-mtp --spec-draft-n-max ${cfg#fork-mtp} > "$log" 2>&1 & SP=$! ;;
    fork-np4)   GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" -ngl 99 -fa 1 -np 4 -c 32768 --jinja --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-plain) python3 "$HERE/serve.py" --model "$MODEL" --profile off --ctx $ctx --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-nd1|ours-nd2) BONSAI_ND_ADAPT=0 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --nd ${cfg#ours-nd} --profile off --ctx $ctx --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-adapt) python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --profile off --ctx $ctx --port $PORT > "$log" 2>&1 & SP=$! ;;
    fork-p1)    GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL_PTQ1" -ngl 99 -fa 1 -np 1 -c $ctx --jinja --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-p1)    python3 "$HERE/serve.py" --model "$MODEL_PTQ1" --profile off --ctx $ctx --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-p1adapt) python3 "$HERE/serve.py" --model "$MODEL_PTQ1" --mtp "$MTP" --profile off --ctx $ctx --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-agents4) python3 "$HERE/serve.py" --model "$MODEL" --profile off --agents 4 --agent-ctx 8192 --port $PORT > "$log" 2>&1 & SP=$! ;;
  esac
  local t0=$(date +%s.%N)
  if up; then echo "[$(ts)] $cfg up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s"; return 0; fi
  echo "[$(ts)] FAIL $cfg did not start:"; tail -8 "$log"; stop; return 1
}

CFGS="fork-plain fork-mtp1 fork-mtp2 fork-np4 ours-plain ours-nd1 ours-nd2 ours-adapt ours-agents4"
[ -n "$MODEL_PTQ1" ] && { [ -f "$MODEL_PTQ1" ] || { echo "RESULT: FAIL (missing $MODEL_PTQ1)"; exit 1; }; CFGS="$CFGS fork-p1 ours-p1 ours-p1adapt"; }
[ -n "$SKIP_FORK" ] && CFGS=$(echo $CFGS | tr ' ' '\n' | grep -v '^fork' | tr '\n' ' ')
[ -n "$SKIP_AGENTS" ] && CFGS=$(echo $CFGS | tr ' ' '\n' | grep -v 'agents' | tr '\n' ' ')
[ -n "$ONLY" ] && CFGS="$ONLY"
read -ra C <<< "$CFGS"; N=${#C[@]}; FAILS=0
for r in $(seq 1 $ROUNDS); do
  echo; echo "===== [$(ts)] round $r of $ROUNDS"
  for k in $(seq 0 $((N - 1))); do
    cfg=${C[$(( (k + r - 1) % N ))]}   # rotate the order each round
    start $cfg || { FAILS=$((FAILS + 1)); continue; }
    case $cfg in
      fork-np4)     for c in 3 4; do python3 "$HERE/table_bench.py" decode --url $URL --label $cfg --round $r --conc $c --gen $GEN --out "$J" || FAILS=$((FAILS + 1)); done ;;
      ours-agents4) for c in 1 2 3 4; do python3 "$HERE/table_bench.py" decode --url $URL --label $cfg --round $r --conc $c --gen $GEN --out "$J" || FAILS=$((FAILS + 1)); done ;;
      *)            python3 "$HERE/table_bench.py" decode --url $URL --label $cfg --round $r --gen $GEN --out "$J" || FAILS=$((FAILS + 1)) ;;
    esac
    case $cfg in fork-plain|fork-mtp2|ours-plain|ours-nd1|ours-p1|fork-p1)
      python3 "$HERE/table_bench.py" ttft --url $URL --label $cfg --round $r --tokens 256 --reps 3 --model "$MODEL" --out "$J" || FAILS=$((FAILS + 1)) ;;
    esac
    [ $cfg = ours-agents4 ] && grep -E "^\[agents\] [0-9]+ agents" "$OUT"/server_ours-agents4_*.log | tail -1
  done
  stop
done

if [ "$LONG" != 0 ]; then
  echo; echo "===== [$(ts)] long prompt: ~$LONG tokens, ctx 32768, fresh prompt, one request each"
  for cfg in $( [ -z "$SKIP_FORK" ] && echo fork-plain ) ours-nd1 ${MODEL_PTQ1:+ours-p1}; do
    start $cfg 32768 || { FAILS=$((FAILS + 1)); continue; }
    python3 "$HERE/table_bench.py" ttft --url $URL --label $cfg --round 1 --tokens $LONG --reps 1 --timeout 1200 --model "$MODEL" --out "$J" || FAILS=$((FAILS + 1))
    stop
  done
fi
stop
echo; echo "Xid lines since start:"; xid
python3 "$HERE/table_bench.py" report "$J" > "$OUT/TABLE.md"
echo; cat "$OUT/TABLE.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; log $OUT/run.log"
[ $FAILS = 0 ] && echo "RESULT: PASS (all measurements taken)" || echo "RESULT: PARTIAL ($FAILS failed steps)"
