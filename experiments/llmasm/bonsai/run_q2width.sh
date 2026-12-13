#!/bin/bash
# Verify-width test (~5-10 min, Track A 2026-12-12): kernel-only timing of the trunk mat-muls of Bonsai-9B at 2-8
# columns. k_q2g16w4_set (the verifier's GEMM) vs narrower bit-identical tiles (k_q2g{8,6,4}w4*, no zero-fill staging,
# higher occupancy) and the decode mat-vecs k_q2c*. Uses the TEST cubin q2width_test.cubin (built in the cloud with
# -DQ2_VERIFY_WIDTH_TEST); the served bonsai_kernels.cubin and every engine path are untouched.
# Env: MODEL, REPS (40)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/q2width_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s)
echo "== run_q2width.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/q2_bench" "$HERE/q2_bench.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
T="blk.0.attn_qkv.weight blk.0.attn_gate.weight blk.0.ssm_out.weight blk.3.attn_q.weight blk.3.attn_k.weight blk.3.attn_v.weight blk.3.attn_output.weight blk.0.ffn_gate.weight blk.0.ffn_down.weight"
VSWEEP=1 NO_GEMM=1 REPS=${REPS:-40} timeout 1200 "$HERE/q2_bench" "$MODEL" "$HERE/q2width_test.cubin" $T > "$OUT/q2_bench.txt" 2>&1
RC=$?
tail -3 "$OUT/q2_bench.txt"
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
python3 "$HERE/q2width_report.py" "$OUT/q2_bench.txt" > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md"
echo; echo "done in $(( ($(date +%s) - START) / 60 )) min; out $OUT"
grep -q "VSWEEP" "$OUT/q2_bench.txt" && ! grep -q " DIFF " "$OUT/q2_bench.txt" && [ $RC = 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL (rc $RC; DIFF = a narrow GEMM not bit-identical)"
