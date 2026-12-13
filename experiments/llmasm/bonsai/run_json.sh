#!/bin/bash
# JSON-format (response_format json_schema) replies, greedy: GEN S (BONSAI_JSON_GREEDY=0) vs GEN C (default since 2026-12-08: argmax per
# column + adaptive drafts) on our server, the same requests without a schema, and the PrismML fork llama-server
# (PQ2_0-MTP, 2 drafts) with the schema. C must give the same texts as S. ~15 min.
#   ./run_json.sh            # SKIP_FORK=1 to leave the fork out
# Paste back: everything after "PASTE BACK".
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT; REPS=${REPS:-2}
OUT="$HERE/json_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_json.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
source "$HERE/gpu_wait.sh"; gpu_wait
BONSAI_JSON_GREEDY=0 bash "$HERE/serve_selftest/run.sh" | tail -1 && BONSAI_JSON_GREEDY=1 bash "$HERE/serve_selftest/run.sh" | tail -1 || { echo "RESULT: FAIL (selftest)"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
FAILS=0
stop() {
  [ -n "$SP" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }; SP=   # never a bare wait: it would wait for tee
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
up() {   # label: wait for /health
  for i in $(seq 1 300); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; sleep 1; done
  echo "$1: server did not start"; tail -20 "$OUT/server_$1.log"; FAILS=$((FAILS + 1)); return 1
}
trap stop EXIT
for cfg in ours-S ours-C fork; do
  log="$OUT/server_$cfg.log"
  case $cfg in
    ours-S) BONSAI_JSON_GREEDY=0 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --ctx 32768 --port $PORT > "$log" 2>&1 & SP=$! ;;
    ours-C) BONSAI_JSON_GREEDY=1 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --ctx 32768 --port $PORT > "$log" 2>&1 & SP=$! ;;
    fork) [ -n "$SKIP_FORK" ] || [ ! -x "$FORK/llama-server" ] && { echo "fork skipped"; continue; }
          GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MTP" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 256 -np 1 -c 32768 --jinja \
            --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port $PORT > "$log" 2>&1 & SP=$! ;;
  esac
  up $cfg || { stop; continue; }
  python3 "$HERE/json_bench.py" --url $URL --label $cfg --reps $REPS --out "$J" || FAILS=$((FAILS + 1))
  [ $cfg = ours-C ] && { python3 "$HERE/json_bench.py" --url $URL --label ours-noschema --reps $REPS --no-schema --out "$J" || FAILS=$((FAILS + 1)); }
  grep -E "adaptive drafts:|Traceback|ERR|DIE" "$log" | tail -3
  stop
done
echo; echo "===== PASTE BACK ====="
python3 "$HERE/json_bench.py" --compare "$J" --ref ours-S | tee "$OUT/compare.txt"
grep -q "FAIL" "$OUT/compare.txt" && FAILS=$((FAILS + 1))
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (out $OUT)"
