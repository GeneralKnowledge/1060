#!/bin/bash
# Prefill A/B for the PTQ1_0 kernel change (27B check 2026-12-08 12:00Z: prompt ms 350.6 new vs 260.0 old on short
# prompts, decode +11%). New cubin (branch head) vs the cubin of 350a25b, alternating order:
#   gemm   ptq1_bench prefill GEMM timings (k_ptq1g*, T=16 and 5) on 9B + 27B tensors, old vs new cubin
#   e2e    bonsai_serve prompt ms on the 3 short prompts + one LONG-token prompt, 9B (q2, dyn, dyn_old) and 27B (dyn, dyn_old)
#   M9Q2 / M9P / M27P / OUT / LONG9=1024 / LONG27=512 / ROUNDS=4. About 20-25 min. Exit = failures.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
M27P=${M27P:-$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1)}
OUT=${OUT:-$HOME/littlebit-runs/prefill-$(date -u +%Y%m%dT%H%M%SZ)}
LONG9=${LONG9:-1024}; LONG27=${LONG27:-512}; ROUNDS=${ROUNDS:-4}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
. "$ENG/gpu_wait.sh"
cd "$ENG"
git -C "$HERE" show 350a25b:experiments/llmasm/bonsai/bonsai_kernels.cubin > "$OUT/old.cubin" || { echo "FAIL: old cubin"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL: ptq1_bench build"; exit 99; }
S="$OUT/SUMMARY.md"
echo "# PTQ1_0 prefill A/B, new cubin vs 350a25b ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))" > "$S"
gpu_wait
for m in 9 27; do
  M=$([ $m = 9 ] && echo "$M9P" || echo "$M27P"); T=$([ $m = 9 ] && echo "blk.0.ffn_gate.weight blk.0.ssm_out.weight" || echo "blk.0.ffn_gate.weight blk.0.ssm_out.weight")
  for c in new old; do
    CB=$([ $c = new ] && echo bonsai_kernels.cubin || echo "$OUT/old.cubin")
    REPS=12 timeout 900 ./ptq1_bench "$M" "$CB" $T > "$OUT/gemm_${m}b_$c.txt" 2>&1 || fail "ptq1_bench ${m}B $c exit $?"
  done
  { echo; echo "## ${m}B prefill GEMM, new vs old cubin"; echo '```'
    paste -d'|' <(grep -E '^\S+\.weight|k_ptq1g' "$OUT/gemm_${m}b_new.txt" | sed -E 's/\(worst[^)]*\)//') \
                <(grep -E '^\S+\.weight|k_ptq1g' "$OUT/gemm_${m}b_old.txt" | sed -E 's/.*  ([0-9.]+ us).*/old \1/'); echo '```'; } >> "$S"
done
gpu_wait
timeout 2400 python3 "$HERE/ptq1_cost.py" --q2 "$M9Q2" --ptq1 "$M9P" --cubin bonsai_kernels.cubin --cubin-old "$OUT/old.cubin" \
    --configs q2,dyn,dyn_old --ngen 32 --rounds "$ROUNDS" --long "$LONG9" --out "$OUT/e9" > "$OUT/e9.txt" 2>&1 || fail "9B e2e exit $?"
gpu_wait
timeout 3000 python3 "$HERE/ptq1_cost.py" --q2 "$M27P" --ptq1 "$M27P" --cubin bonsai_kernels.cubin --cubin-old "$OUT/old.cubin" \
    --configs dyn,dyn_old --ngen 32 --rounds "$ROUNDS" --long "$LONG27" --ctx 2048 --out "$OUT/e27" > "$OUT/e27.txt" 2>&1 || fail "27B e2e exit $?"
for m in 9 27; do
  grep -q MISMATCH "$OUT/e$m.txt" && fail "${m}B ids differ old vs new"
  { echo; echo "## ${m}B e2e (decode tok/s; prompt ms per prompt)"; echo '```'; grep -vE '^JSON|^\[' "$OUT/e$m.txt" | sed -n '/== end-to-end/,/== GPU time/p'; echo '```'; } >> "$S"
done
echo; echo "FAILS=$FAILS  out: $OUT" | tee -a "$S"
exit $FAILS
