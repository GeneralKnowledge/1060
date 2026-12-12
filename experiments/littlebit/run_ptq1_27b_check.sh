#!/bin/bash
# 27B check of the PTQ1_0 kernel changes d4cfd2b + 1d69137 (mat-vecs, MTP 2-column, prefill GEMM) (x*3 as shift+add, running pointers in k_ptq1d_* / k_ptq1c2_*),
# before it is used by default for the 27B as well:
#   kernel  ptq1_bench on the 27B PTQ1_0 tensors: k_ptq1d_* and the 2-column MTP kernel k_ptq1c2_set must be
#           bit-identical to the untouched k_ptq1_r* reference; GB/s per tensor
#   e2e     bonsai_serve 27B decode, new cubin (dyn) vs the cubin of 350a25b (dyn_old), alternating order:
#           greedy ids must be identical, tok/s
#   M27P / OUT / NGEN=96 / ROUNDS=2 / CTX=2048. About 15 min (27B load ~3 min per engine start). Exit = failures.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M27P=${M27P:-$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1)}
OUT=${OUT:-$HOME/littlebit-runs/cost27-$(date -u +%Y%m%dT%H%M%SZ)}
NGEN=${NGEN:-96}; ROUNDS=${ROUNDS:-2}; CTX=${CTX:-2048}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
[ -f "$M27P" ] || { echo "FAIL: no 27B PTQ1_0 model"; exit 99; }
. "$ENG/gpu_wait.sh"
cd "$ENG"
git -C "$HERE" show 350a25b:experiments/llmasm/bonsai/bonsai_kernels.cubin > "$OUT/old.cubin" || { echo "FAIL: old cubin"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL: ptq1_bench build"; exit 99; }
S="$OUT/SUMMARY.md"
echo "# 27B PTQ1_0 kernel check ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD), $(basename "$M27P"))" > "$S"
gpu_wait
NO_GEMM=1 REPS=20 timeout 1200 ./ptq1_bench "$M27P" bonsai_kernels.cubin blk.0.attn_qkv.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight \
    blk.0.ffn_down.weight blk.3.attn_q.weight blk.3.attn_k.weight blk.3.attn_output.weight output.weight > "$OUT/ptq1_bench.txt" 2>&1 || fail "ptq1_bench exit $?"
grep -q "ALL OK" "$OUT/ptq1_bench.txt" || fail "ptq1_bench checks"
# prefill GEMM (k_ptq1g*, changed in 1d69137) against the CPU reference, two tensors
REPS=10 timeout 900 ./ptq1_bench "$M27P" bonsai_kernels.cubin blk.0.ssm_out.weight blk.3.attn_k.weight > "$OUT/ptq1_bench_gemm.txt" 2>&1 || fail "ptq1_bench gemm exit $?"
grep -q "ALL OK" "$OUT/ptq1_bench_gemm.txt" || fail "ptq1_bench gemm checks"
{ echo; echo "## kernel (27B tensors; d/c2 must be bit-identical to k_ptq1_r*)"; echo '```'
  grep -E '^\S+\.weight|k_ptq1_r4 |k_ptq1_r8 |k_ptq1d_r4|k_ptq1d_r8|k_ptq1c2_set|BAD|ALL OK|FAILED' "$OUT/ptq1_bench.txt"
  echo "-- prefill GEMM --"; grep -E '^\S+\.weight|k_ptq1g|BAD|ALL OK|FAILED' "$OUT/ptq1_bench_gemm.txt"; echo '```'; } >> "$S"
gpu_wait
timeout 3000 python3 "$HERE/ptq1_cost.py" --q2 "$M27P" --ptq1 "$M27P" --cubin bonsai_kernels.cubin --cubin-old "$OUT/old.cubin" \
    --configs dyn,dyn_old --ngen "$NGEN" --rounds "$ROUNDS" --ctx "$CTX" --out "$OUT" --json "$OUT/cost.jsonl" > "$OUT/cost.txt" 2>&1 || fail "ptq1_cost exit $?"
grep -q "MISMATCH" "$OUT/cost.txt" && fail "27B ids differ between old and new kernels"
{ echo; echo "## e2e 27B decode, new (dyn) vs old cubin (dyn_old)"; echo '```'; grep -vE '^JSON|^\[' "$OUT/cost.txt" | sed -n '/== end-to-end/,/== weight kernels/p'; echo '```'; } >> "$S"
echo; echo "FAILS=$FAILS  out: $OUT" | tee -a "$S"
exit $FAILS
