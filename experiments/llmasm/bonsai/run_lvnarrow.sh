#!/bin/bash
# Track A narrow-tile verify A/B (~10-15 min, 2026-12-12): the whole verify pass of k = 1..7 drafts with the 16-column GEMM
# (as B0) vs the narrow 4 / 6 / 8-column tiles of the same arithmetic (BONSAI_LV_NARROW=1), after the 4 table prompts and an
# ~8K prompt; adaptive MTP decode on the same prompts is the baseline. Narrow ids must equal g16 in every column (PASS).
# Uses the TEST cubin q2width_test.cubin (the served bonsai_kernels.cubin lacks the narrow kernels); no default path changes.
# Env: MODEL, MTP, KS (1,2,3,4,5,7), REPS (5), LONG (8000), CTX (16384)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
KS=${KS:-1,2,3,4,5,7}; REPS=${REPS:-5}; LONG=${LONG:-8000}; CTX=${CTX:-16384}
OUT="$HERE/lvnarrow_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_lvnarrow.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL" "$MTP" "$HERE/q2width_test.cubin"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
BONSAI_LV_NARROW=1 python3 "$HERE/lv_bench.py" run --model "$MODEL" --mtp "$MTP" --out "$OUT/runs.jsonl" --log "$OUT/engine.log" \
  --ks "$KS" --reps "$REPS" --long "$LONG" --ctx "$CTX" --cubin q2width_test.cubin
RC=$?
pkill -x bonsai_serve 2>/dev/null
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ -s "$OUT/runs.jsonl" ] && python3 "$HERE/lv_bench.py" narrowreport "$OUT/runs.jsonl" > "$OUT/SUMMARY.md"
NR=$?
echo; cat "$OUT/SUMMARY.md" 2>/dev/null
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; out $OUT"
[ $RC = 0 ] && [ -s "$OUT/runs.jsonl" ] && [ $NR = 0 ] && grep -q "NARROW\|narrow" "$OUT/run.log" && echo "RESULT: PASS" || echo "RESULT: FAIL (rc $RC, report $NR)"
