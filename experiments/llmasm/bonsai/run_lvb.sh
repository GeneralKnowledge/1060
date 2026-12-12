#!/bin/bash
# NCM-to-LLM bridge B0 (~10-15 min): cost of verifying long drafts (k = 1..32 drafts, k + 1 columns through the
# batched prefill GEMM + head) and of DeltaNet rollback (save-and-replay at 5 rejection positions; ring proxy and
# the largest ring that fits), on Bonsai-9B with BONSAI_LV=1 (opt-in; default engine paths unchanged).
# Baseline: adaptive MTP decode on the same prompts (4 table prompts + an ~8K-token prompt).
# Env: MODEL, MTP, KS (1,2,3,4,8,12,16,32), REPS (5), LONG (8000; 0 = short prompts only), CTX (16384)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
KS=${KS:-1,2,3,4,8,12,16,32}; REPS=${REPS:-5}; LONG=${LONG:-8000}; CTX=${CTX:-16384}
OUT="$HERE/lvb_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_lvb.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
python3 "$HERE/lv_bench.py" run --model "$MODEL" --mtp "$MTP" --out "$OUT/runs.jsonl" --log "$OUT/engine.log" \
  --ks "$KS" --reps "$REPS" --long "$LONG" --ctx "$CTX"
RC=$?
pkill -x bonsai_serve 2>/dev/null
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ -s "$OUT/runs.jsonl" ] && python3 "$HERE/lv_bench.py" report "$OUT/runs.jsonl" > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md" 2>/dev/null
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; out $OUT"
[ $RC = 0 ] && [ -s "$OUT/runs.jsonl" ] && echo "RESULT: PASS" || echo "RESULT: FAIL (rc $RC)"
