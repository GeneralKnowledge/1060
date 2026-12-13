#!/bin/bash
# Verify-pass profile (~5-10 min, Track A 2026-12-12): per-kernel GPU time of the long-verify passes of 2 / 5 / 9 / 16
# columns (16-column GEMM, as B0) and of 2 / 5 columns with the narrow 8-column GEMM, after a short prompt
# (LONG=8000 adds an ~8K prompt). Splits B0's ~29 ms fixed cost into DeltaNet / attention / GEMM (trunk + head) /
# prep / argmax and shows the padded-tile share. Profiling only (BONSAI_LV=1 + BONSAI_SV_PROFILE=1); no default path changes.
# Env: MODEL, MTP, LONG (0), CTX (16384)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
LONG=${LONG:-0}; CTX=${CTX:-16384}
OUT="$HERE/lvprof_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_lvprof.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
python3 "$HERE/lv_bench.py" prof --model "$MODEL" --mtp "$MTP" --out "$OUT/prof.jsonl" --log "$OUT/engine.log" --long "$LONG" --ctx "$CTX"
RC=$?
pkill -x bonsai_serve 2>/dev/null
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ -s "$OUT/prof.jsonl" ] && python3 "$HERE/lv_bench.py" profreport "$OUT/prof.jsonl" > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md" 2>/dev/null
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; out $OUT"
[ $RC = 0 ] && [ -s "$OUT/prof.jsonl" ] && grep -q "lv verify" "$OUT/SUMMARY.md" && echo "RESULT: PASS" || echo "RESULT: FAIL (rc $RC)"
