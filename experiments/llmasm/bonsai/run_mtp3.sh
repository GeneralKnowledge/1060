#!/bin/bash
# Track A 3-draft serving loop A/B (~12-15 min, 2026-12-13): fixed 3 drafts per pass (BONSAI_ND=3, 4-column decode pass,
# second chained MTP step; TEST cubin q2width_test.cubin) vs today's adaptive drafts (1-2, default) and fixed 2 drafts, all on
# the same test cubin. Our server (serve.py, profile off, ctx 32768), 2 interleaved rounds of: the 4 table prompts (story, code,
# maths, planning; 256 tokens) + decode after a ~8K-token prompt (128 tokens). Report: tok/s per prompt group, accepted/drafted,
# texts vs adaptive (must be identical: the trunk verifies every draft). Default paths unchanged.
# Env: MODEL, MTP, PORT (8099), ROUNDS (2), LONG (8000; comma list, empty = short prompts only)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT; ROUNDS=${ROUNDS:-2}; LONG=${LONG-8000}
OUT="$HERE/mtp3_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_mtp3.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL" "$MTP" "$HERE/q2width_test.cubin"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
SP=
stop() {
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() { for i in $(seq 1 600); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1; }
FAILS=0
C=(ours-adapt ours-nd2 ours-nd3); CUB="--cubin q2width_test.cubin"
for r in $(seq 1 $ROUNDS); do
  echo; echo "===== [$(ts)] round $r of $ROUNDS"
  for k in 0 1 2; do
    cfg=${C[$(( (k + r - 1) % 3 ))]}   # rotate the order each round
    stop; gpu_wait >/dev/null
    log="$OUT/server_${cfg}_r$r.log"
    case $cfg in
      ours-adapt) BONSAI_ND_ADAPT=1 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --nd 2 --profile off --ctx 32768 --port $PORT $CUB > "$log" 2>&1 & SP=$! ;;
      ours-nd2)   BONSAI_ND_ADAPT=0 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --nd 2 --profile off --ctx 32768 --port $PORT $CUB > "$log" 2>&1 & SP=$! ;;
      ours-nd3)   BONSAI_ND_ADAPT=0 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --nd 3 --profile off --ctx 32768 --port $PORT $CUB > "$log" 2>&1 & SP=$! ;;
    esac
    if up; then
      echo "[$(ts)] $cfg up"
      python3 "$HERE/mtp_probe.py" ours --url $URL --label $cfg --round $r --model "$MODEL" --long "$LONG" --out "$J" || FAILS=$((FAILS + 1))
      grep -h "adaptive drafts" "$log" | tail -6
    else echo "FAIL $cfg did not start"; tail -8 "$log"; FAILS=$((FAILS + 1)); fi
  done
done
stop
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
python3 "$HERE/mtp_probe.py" abreport "$J" --ref ours-adapt > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; out $OUT"
[ $FAILS = 0 ] && grep -q "RESULT: EXACT" "$OUT/SUMMARY.md" && echo "RESULT: PASS" || echo "RESULT: FAIL ($FAILS failed steps, or texts differ: see SUMMARY)"
