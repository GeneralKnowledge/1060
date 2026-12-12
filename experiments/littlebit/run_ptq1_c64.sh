#!/bin/bash
# 9B PTQ1_0 prefill with per-64 activation scales (k_ptq1g16w4c), the lossy prefill setting Q2_0 9B already uses
# by default (user decision 2026-12-07). Prefill profile 12:33Z: Q2_0 uses k_q2g16w4c (per-64), PTQ1_0 the per-32
# GEMM, which was the whole 38% prompt gap.
#   gemm  ptq1_bench coarse section: per-32 vs c vs r2c kernels on per-64 input, vs a CPU reference (9B + 27B shapes)
#   e2e   serve q2 (default) vs dyn (per-32) vs c64 (BONSAI_PF_SCALE=64), 3 short prompts + LONG tokens, ROUNDS alternating
#   About 15-20 min. Exit = failures.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/littlebit-runs/c64-$(date -u +%Y%m%dT%H%M%SZ)}
LONG=${LONG:-1024}; ROUNDS=${ROUNDS:-4}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
. "$ENG/gpu_wait.sh"
cd "$ENG"
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL: ptq1_bench build"; exit 99; }
S="$OUT/SUMMARY.md"
echo "# 9B PTQ1_0 per-64 prefill ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))" > "$S"
gpu_wait
REPS=12 timeout 900 ./ptq1_bench "$M9P" bonsai_kernels.cubin blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.0.attn_qkv.weight > "$OUT/gemm.txt" 2>&1 || fail "ptq1_bench exit $?"
grep -q "ALL OK" "$OUT/gemm.txt" || fail "ptq1_bench checks"
{ echo; echo "## GEMM on per-64 input (9B tensors)"; echo '```'; grep -E '^\S+\.weight|coarse|k_ptq1g16w4 |BAD' "$OUT/gemm.txt"; echo '```'; } >> "$S"
gpu_wait
timeout 2400 python3 "$HERE/ptq1_cost.py" --q2 "$M9Q2" --ptq1 "$M9P" --cubin bonsai_kernels.cubin --configs q2,dyn,c64 \
    --ngen 64 --rounds "$ROUNDS" --long "$LONG" --out "$OUT/e9" > "$OUT/e9.txt" 2>&1 || fail "e2e exit $?"
{ echo; echo "## 9B e2e (decode tok/s; prompt ms per prompt; ids)"; echo '```'; grep -vE '^JSON|^\[' "$OUT/e9.txt" | sed -n '/== end-to-end/,/== GPU time/p'; echo '```'; } >> "$S"
echo; echo "FAILS=$FAILS  out: $OUT" | tee -a "$S"
exit $FAILS
