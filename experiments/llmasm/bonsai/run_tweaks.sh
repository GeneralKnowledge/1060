#!/bin/bash
# Quick test of the easy speed toggles (tweaks.h) on Bonsai-9B in the no-CUDA engine, MTP 2 drafts. ~15 min.
#   1. tokenizes two teacher texts (a maths answer, a code answer of the 9B itself) and measures which
#      output-head sizes cover English + code (llama-server /tokenize on the CPU)
#   2. layer importance (block influence) on both texts -> which layers to try skipping
#   3. each config on both texts: agreement with the untouched model at every teacher position, accuracy
#      against the text, decode tok/s, MTP acceptance
# No sudo, no downloads, nothing written outside this directory and $LOG. Waits for a free GPU.
#   CONFIGS="name:ENV=..;ENV=.. ..." overrides the config list; RUNS timed runs after a warm-up; NGEN tokens
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
NGEN=${NGEN:-128}; RUNS=${RUNS:-2}; PORT=${PORT:-8191}
OUT=${OUT:-$HERE/tweaks_runs/$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "FAIL: not found: $f"; exit 1; }; done
echo "results in $OUT"

echo "=== 1. tokenize + head coverage ==="
SRV=$(tool llama-server); [ -n "$SRV" ] || { echo "FAIL: no llama-server build found"; exit 1; }
"$SRV" -m "$MODEL" -ngl 0 -np 1 -c 512 --port $PORT --host 127.0.0.1 >"$OUT/tokenizer_server.log" 2>&1 & TPID=$!
for i in $(seq 1 240); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.5; done
python3 "$HERE/tweaks_tool.py" prep $PORT "$HERE/tweaks_data" "$OUT"; RC=$?
kill $TPID 2>/dev/null; wait $TPID 2>/dev/null
[ $RC = 0 ] || { echo "FAIL: tokenizing"; exit 1; }

. "$HERE/gpu_wait.sh"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
START=$(date +%s)
eng() { gpu_wait; timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$1" "$NGEN" 1024 2>&1 | tr '\r' '\n' > "$2"; }

echo "=== 2. layer importance ==="
for t in math code; do
  BONSAI_IMPORTANCE=2 eng "$(cat "$OUT/teacher_$t.ids")" "$OUT/importance_$t.log" || { echo "FAIL: importance run ($t)"; tail -5 "$OUT/importance_$t.log"; exit 1; }
  grep -m1 'sampled positions' "$OUT/importance_$t.log"
done
python3 "$HERE/tweaks_tool.py" rank "$OUT" "$OUT"/importance_*.log || exit 1
S2=$(cat "$OUT/skip_2.txt"); S4=$(cat "$OUT/skip_4.txt"); S6=$(cat "$OUT/skip_6.txt")

echo "=== 3. configs (MTP, 2 drafts per pass; $RUNS timed runs after a warm-up) ==="
CONFIGS=${CONFIGS:-"base: draft32k:BONSAI_DRAFT_VOCAB=32768 head32k:BONSAI_HEAD_VOCAB=32768 head64k:BONSAI_HEAD_VOCAB=65536 skip2:BONSAI_SKIP_LAYERS=$S2 skip4:BONSAI_SKIP_LAYERS=$S4 skip6:BONSAI_SKIP_LAYERS=$S6 head64k+skip4:BONSAI_HEAD_VOCAB=65536;BONSAI_SKIP_LAYERS=$S4"}
: > "$OUT/results.txt"; FAIL=0
for t in math code; do
  for cfg in $CONFIGS; do
    name=${cfg%%:*}; envs=${cfg#*:}
    log="$OUT/cfg_${t}_${name}.log"
    ( IFS=';'; for e in $envs; do [ -n "$e" ] && export "$e"; done
      BONSAI_MTP="$MTP" BONSAI_ND=2 BONSAI_REPEAT=$((RUNS + 1)) eng "$(cat "$OUT/teacher_$t.ids")" "$log" ) || { echo "$t $name FAILED"; tail -4 "$log"; FAIL=1; continue; }
    python3 "$HERE/tweaks_tool.py" row "$OUT" "$t:$name" "$OUT/cfg_${t}_base.log" "$log"
  done
done
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5 || true
echo "=== summary ($OUT) ==="
cat "$OUT/coverage.txt"; grep -E 'least important|^skip' "$OUT/importance.txt"; cat "$OUT/results.txt"
[ $FAIL = 0 ] && echo "TWEAKS OK" || { echo "TWEAKS FAILED"; exit 1; }
