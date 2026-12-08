#!/bin/bash
# Half-block PTQ1_0 prefill GEMM (k_ptq1h16*, user chose "fix prompt speed first" 2026-12-08 15:42Z):
#   gemm  ptq1_bench GEMM variants (g16w4 default, h16r1w4, h16r2w4; coarse: + h16r2w4c) vs the CPU reference, 9B + 27B
#   e2e   9B: q2, dyn (default), h1, h2, h2c64 (per-64 + half-block); 27B: dyn, h2. Prompt ms incl. a long prompt,
#         decode tok/s, ids (h* may split at near-ties: float order differs). ROUNDS alternating.
#   About 30-35 min. Exit = failures.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
M27P=${M27P:-$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1)}
OUT=${OUT:-$HOME/littlebit-runs/hgemm-$(date -u +%Y%m%dT%H%M%SZ)}
LONG9=${LONG9:-1024}; LONG27=${LONG27:-512}; ROUNDS=${ROUNDS:-4}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
. "$ENG/gpu_wait.sh"
cd "$ENG"
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL: ptq1_bench build"; exit 99; }
S="$OUT/SUMMARY.md"
echo "# PTQ1_0 half-block prefill GEMM ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))" > "$S"
gpu_wait
REPS=12 timeout 1200 ./ptq1_bench "$M9P" bonsai_kernels.cubin blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.0.attn_qkv.weight blk.0.ssm_out.weight > "$OUT/gemm9.txt" 2>&1 || fail "ptq1_bench 9B exit $?"
REPS=8 NO_COARSE=1 timeout 1200 ./ptq1_bench "$M27P" bonsai_kernels.cubin blk.0.ffn_gate.weight blk.0.ssm_out.weight > "$OUT/gemm27.txt" 2>&1 || fail "ptq1_bench 27B exit $?"
for m in 9 27; do
  grep -q "ALL OK" "$OUT/gemm$m.txt" || fail "ptq1_bench ${m}B checks"
  { echo; echo "## ${m}B GEMM variants (T=16 and T=5; coarse = per-64 input)"; echo '```'; grep -E '^\S+\.weight|k_ptq1[gh]16|coarse|BAD' "$OUT/gemm$m.txt" | grep -v 'g16w8\|g16w2\|g16r2w4 ' | sed -E 's/\(worst rel err ([^ ]+) at row [0-9]+ col [0-9]+; add ([^)]*)\)/(err \1, add \2)/'; echo '```'; } >> "$S"
done
gpu_wait
timeout 3000 python3 "$HERE/ptq1_cost.py" --q2 "$M9Q2" --ptq1 "$M9P" --cubin bonsai_kernels.cubin --configs q2,dyn,h1,h2,h2c64 \
    --ngen 64 --rounds "$ROUNDS" --long "$LONG9" --out "$OUT/e9" > "$OUT/e9.txt" 2>&1 || fail "9B e2e exit $?"
gpu_wait
timeout 3000 python3 "$HERE/ptq1_cost.py" --q2 "$M27P" --ptq1 "$M27P" --cubin bonsai_kernels.cubin --configs dyn,h2 \
    --ngen 32 --rounds 2 --long "$LONG27" --ctx 2048 --out "$OUT/e27" > "$OUT/e27.txt" 2>&1 || fail "27B e2e exit $?"
for m in 9 27; do
  { echo; echo "## ${m}B e2e (decode tok/s; prompt ms per prompt; ids)"; echo '```'; grep -vE '^JSON|^\[' "$OUT/e$m.txt" | sed -n '/== end-to-end/,/== GPU time/p'; echo '```'; } >> "$S"
done
echo; echo "FAILS=$FAILS  out: $OUT" | tee -a "$S"
exit $FAILS
