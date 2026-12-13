#!/bin/bash
# PTQ1_0 mat-vec cost per number of columns (1/2/3/4/8) on 9B tensors: engine kernels (d, c2, vc2, vc3/vc4/vp, GEMM g8w4/h16)
# vs the lab row-per-lane k_ptq1rt* (warp-broadcast activations, bit-identical per column to solo decode).
#   M9P (9B PTQ1_0 repack GGUF)   OUT=dir   REPS=40   ROUNDS=3
# About 3-5 minutes, GPU only. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MD=${MD:-$HOME/1060/models}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/littlebit-runs/width-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o width_bench width_bench.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# PTQ1_0 width bench ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; echo '```'; } > "$S"
gpu_wait
REPS=${REPS:-40} ROUNDS=${ROUNDS:-3} timeout 900 ./width_bench "$M9P" bonsai_kernels.cubin > "$OUT/width.txt" 2>&1 || { echo "FAIL: width_bench exit $?"; FAILS=$((FAILS + 1)); }
cat "$OUT/width.txt" >> "$S"; echo '```' >> "$S"
grep -q "^ALL OK" "$OUT/width.txt" || FAILS=$((FAILS + 1))
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
