#!/bin/bash
# MTP probe (~15 min): sizes confidence-gated drafts and an MTP depth cutoff before any engine change.
#   1. fork llama-server, PQ2_0-MTP 9B, --spec-type draft-mtp, n-max 3, LLAMA_MTP_DRAFT_LOG: 4 table prompts, 256 tokens
#   2. ours plain / ND1 / ND2 (serve.py, profile off, ctx 32768): 4 table prompts, then decode after ~16K and ~30K tokens
#   3. mtp_probe.py report -> SUMMARY.md (depth table, draft confidence vs correctness, simulated gating)
# Env: MODEL, MTP, FORK (dir with llama-server), PORT (8099), SKIP_FORK=1, SKIP_LONG=1 (short prompts only)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin \
                     $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin 2>/dev/null | head -1)}
PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT
OUT="$HERE/mtp_probe_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"; DL="$OUT/draft_log.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_mtp_probe.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
echo "fork: ${FORK:-NOT FOUND}"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
[ -z "$FORK" ] && [ -z "$SKIP_FORK" ] && { echo "RESULT: FAIL (no fork llama-server; FORK=dir or SKIP_FORK=1)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
[ -n "$NIGHT" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }

SP=
stop() {
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() { for i in $(seq 1 600); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1; }
FAILS=0

if [ -z "$SKIP_FORK" ]; then
  echo; echo "===== [$(ts)] fork draft-mtp n-max 3 with draft log"
  stop; gpu_wait >/dev/null
  LLAMA_MTP_DRAFT_LOG="$DL" GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MTP" -ngl 99 -fa 1 -np 1 -c 8192 --jinja \
      --host 127.0.0.1 --port $PORT --spec-type draft-mtp --spec-draft-n-max 3 > "$OUT/server_fork.log" 2>&1 & SP=$!
  if up; then python3 "$HERE/mtp_probe.py" fork --url $URL --out "$J" || FAILS=$((FAILS + 1))
  else echo "FAIL fork did not start"; tail -8 "$OUT/server_fork.log"; FAILS=$((FAILS + 1)); fi
  stop
  echo "draft log: $(wc -l < "$DL" 2>/dev/null || echo 0) lines"
fi

for cfg in ours-plain ours-nd1 ours-nd2; do
  echo; echo "===== [$(ts)] $cfg"
  stop; gpu_wait >/dev/null
  case $cfg in
    ours-plain) python3 "$HERE/serve.py" --model "$MODEL" --profile off --ctx 32768 --port $PORT > "$OUT/server_$cfg.log" 2>&1 & SP=$! ;;
    *)          BONSAI_ND_ADAPT=0 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --nd ${cfg#ours-nd} --profile off --ctx 32768 --port $PORT > "$OUT/server_$cfg.log" 2>&1 & SP=$! ;;
  esac
  if up; then python3 "$HERE/mtp_probe.py" ours --url $URL --label $cfg --model "$MODEL" --out "$J" ${SKIP_LONG:+--short-only} || FAILS=$((FAILS + 1))
  else echo "FAIL $cfg did not start"; tail -8 "$OUT/server_$cfg.log"; FAILS=$((FAILS + 1)); fi
done
stop
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
python3 "$HERE/mtp_probe.py" report "$J" --draft-log "$DL" > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; out $OUT"
[ $FAILS = 0 ] && echo "RESULT: PASS" || echo "RESULT: PARTIAL ($FAILS failed steps)"
