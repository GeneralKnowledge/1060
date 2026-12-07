#!/bin/bash
# Summarise a long story (The Little Merchants, ~29K tokens): one standard run vs splitting it across agents.
# One bundled laptop run (~25-30 min with ROUNDS=2; no sudo, no downloads). Writes summ_runs/<time>/{run.log,
# runs.jsonl,SUMMARY.md,SUMMARIES.md}. Same model (Bonsai-2-9B), same text, chunks, prompts, greedy sampling and
# token caps on every server; servers start one at a time, config order rotated each round.
#
#   fork-single   PrismML fork llama-server, Q2_0, one conversation, whole text (how most people run it)
#   fork-mtp      the same with the PQ2_0-MTP model and 2 MTP drafts (our daily fork setup)
#   ours-single   serve.py, one conversation, MTP, settings from the laptop's autotune profile (else --nd 1)
#   ours-s32      ours-single with prompt activation scales per 32 (BONSAI_PF_SCALE=32, the pre-10:23Z default):
#                 does the per-64 default change long-prompt summaries?
#   fork-split8   fork llama-server -np 8: 8 parts summarised at once, then one reduce request
#   ours-split8   serve.py --mode throughput (the profile's agent setup, e.g. 16 x 16K paged; else --agents 8):
#                 the same 8-part split on our multi-agent engine
# TASK=qa: instead of summaries, 20 short reading questions after the whole story (fork-single, ours-single,
#   ours-s32; ~10 min with ROUNDS=1): a per-64 vs per-32 long-prompt check with more than one sample.
# Env: TASK, MODEL, MTP, FORK (dir with llama-server), ROUNDS (2), PARTS (8), ONLY="cfg cfg", PORT (8099)
set -o pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"; HERE="$B/summ"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin \
                     $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin 2>/dev/null | head -1)}
ROUNDS=${ROUNDS:-2}; PARTS=${PARTS:-8}; PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT
CTX=36864; ACTX=6144   # whole story ~29K tokens + 900 out; one part ~4K + 400 out, the reduce ~2.5K + 900
OUT="$HERE/summ_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_summ.sh $(date -u +%FT%TZ) git $(git -C "$B" rev-parse --short HEAD) out $OUT"
echo "fork: ${FORK:-NOT FOUND}"
for f in "$MODEL" "$MTP" "$FORK/llama-server"; do [ -e "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.mem,temperature.gpu --format=csv,noheader
. "$B/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
python3 "$HERE/summ_bench.py" chunks --parts $PARTS
# our engine runs as the laptop's autotune profile says (single = the tuned one-conversation setup, split = the
# profile's throughput mode, e.g. 16 agents x 16K paged, fed the same 8 parts); without a profile: --nd 1 / 8 x 6144
PROF=$(cd "$B" && python3 -c "import sys, tune_key; p, _ = tune_key.load_profile(sys.argv[1], sys.argv[2]); print('yes' if p and ((p.get('modes') or {}).get('throughput') or {}).get('agents') else 'no')" "$MODEL" "$MTP" 2>/dev/null || echo no)
echo "autotune profile with a throughput mode: $PROF"

SP=
stop() {
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() { for i in $(seq 1 600); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1; }
start() {
  local cfg=$1 log="$OUT/server_$1_$(date +%H%M%S).log"
  stop; gpu_wait >/dev/null
  case $cfg in
    fork-single) GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" -ngl 99 -fa 1 -np 1 -c $CTX --jinja --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
    fork-mtp)    GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MTP" -ngl 99 -fa 1 -np 1 -c $CTX --jinja --host 127.0.0.1 --port $PORT \
                   --spec-type draft-mtp --spec-draft-n-max 2 > "$log" 2>&1 & SP=$! ;;
    fork-split*) GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" -ngl 99 -fa 1 -np $PARTS -c $((ACTX * PARTS)) --jinja --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-single) if [ $PROF = yes ]; then python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --port $PORT > "$log" 2>&1 & SP=$!
                 else python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --nd 1 --profile off --ctx $CTX --port $PORT > "$log" 2>&1 & SP=$!; fi ;;
    ours-s32)    if [ $PROF = yes ]; then BONSAI_PF_SCALE=32 python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --port $PORT > "$log" 2>&1 & SP=$!
                 else BONSAI_PF_SCALE=32 python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --nd 1 --profile off --ctx $CTX --port $PORT > "$log" 2>&1 & SP=$!; fi ;;
    ours-split*) if [ $PROF = yes ]; then python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --mode throughput --port $PORT > "$log" 2>&1 & SP=$!
                 else python3 "$B/serve.py" --model "$MODEL" --profile off --agents $PARTS --agent-ctx $ACTX --port $PORT > "$log" 2>&1 & SP=$!; fi ;;
  esac
  local t0=$(date +%s.%N)
  if up; then echo "[$(ts)] $cfg up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s"
             grep -hE "profile:|agents x|paged K/V" "$log" | head -4 | sed 's/^/    /'; return 0; fi
  echo "[$(ts)] FAIL $cfg did not start:"; tail -8 "$log"; stop; return 1
}

CFGS="fork-single fork-mtp ours-single ours-s32 fork-split$PARTS ours-split$PARTS"
[ "$TASK" = qa ] && CFGS="fork-single ours-single ours-s32"   # TASK=qa: 20 reading questions after the whole story
[ -n "$ONLY" ] && CFGS="$ONLY"
read -ra C <<< "$CFGS"; N=${#C[@]}; FAILS=0
for r in $(seq 1 $ROUNDS); do
  echo; echo "===== [$(ts)] round $r of $ROUNDS ($(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C)"
  for k in $(seq 0 $((N - 1))); do
    cfg=${C[$(( (k + r - 1) % N ))]}
    start $cfg || { FAILS=$((FAILS + 1)); continue; }
    case $cfg in
      *split*) python3 "$HERE/summ_bench.py" run --url $URL --label $cfg --mode split --parts $PARTS --round $r --out "$J" || FAILS=$((FAILS + 1)) ;;
      *)       [ "$TASK" = qa ] && { python3 "$HERE/summ_bench.py" run --url $URL --label $cfg-qa --mode qa --round $r --out "$J" || FAILS=$((FAILS + 1)); continue; }
               python3 "$HERE/summ_bench.py" run --url $URL --label $cfg --mode single --round $r --out "$J" || FAILS=$((FAILS + 1)) ;;
    esac
  done
  stop
done
stop
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
python3 "$HERE/summ_bench.py" report "$J" > /dev/null
echo; cat "$OUT/SUMMARY.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; summaries in $OUT/SUMMARIES.md"
[ $FAILS = 0 ] && echo "RESULT: PASS (all runs finished)" || echo "RESULT: PARTIAL ($FAILS failed steps)"
