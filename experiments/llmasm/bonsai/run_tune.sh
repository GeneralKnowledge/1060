#!/bin/bash
# Tune thread: one bundled laptop run (~30 min; no sudo, no downloads). Writes tune_runs/<time>/run.log and prints
# a summary at the end. Steps:
#   1  kernel audit: registers / shared memory / occupancy per kernel (kernel_audit.py, from the cubin) and the
#      instruction mix (cuobjdump -sass: dp4a, float, I2F, shared/global loads, integer/logic) of the hot kernels
#   2  tune_test: fused conv+DeltaNet bit-identical to the separate kernels, decode prep cols3 vs cols, tiled vs
#      split attention at positions up to 30K (fp16 + fp32 KV), with times
#   3  q2_bench: real 9B tensors; decode mat-vec variants and the
#      prefill GEMM tile / warp sweep (16 vs 32 columns, 4 vs 8 warps, 3 CTAs), correctness + us + GB/s + dp4a/s
#   4  tune_check.py: prompt suite per toggle (exact / near-tie / genuine counted separately), speeds old vs new
#      (decode, TTFT 2K / 16K / 30K), per-kernel GPU profiles
# Env: A_ONLY (phase A config regex), MODEL, MTP, CTX (32768; 65280 for 60K prompts), LONG ("16000,30000"; "" = 2K only), PHASES ("ABC"; H = trunk mat-vec hb vs defaults; M = MTP picked column vs all columns; Q = MTP layer Q4 vs Q8; D = prefill DeltaNet v4 vs v2), PROF_KEYS ("new,old"; phase C), Q2_TENSORS (q2_bench tensor list), SKIP_Q2=1 (bench: q8_bench only), M_LONG ("8000"; phase M lengths besides 2K), SKIP_BENCH=1, SKIP_TEST=1, MMA=1 (Turing: tensor-core prefill GEMM configs in phase A; PHASES T = its TTFT A/B), TC_ARGS (extra tune_check args)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
LONG=${LONG-16000,30000}; PHASES=${PHASES:-ABC}
OUT="$HERE/tune_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
STAGES=(); stage() { STAGES+=("$1:$2"); echo "STAGE $1: $2"; }
rc_stage() { if [ "$2" = 0 ]; then stage "$1" PASS; else stage "$1" "FAIL(exit $2)"; fi; }
echo "== run_tune.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader

CF="-O2 -Wall -Wno-unused-function"
[ -n "$NIGHT" ] || { gcc $CF -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm && gcc $CF -o "$HERE/q2_bench" "$HERE/q2_bench.c" -lm \
  && gcc $CF -o "$HERE/tune_test" "$HERE/tune_test.c" -lm && gcc $CF -o "$HERE/q8_bench" "$HERE/q8_bench.c" -lm; }   # NIGHT=1: built by run_night.sh
BRC=$?; rc_stage build $BRC
[ $BRC = 0 ] || { echo "RESULT: FAIL (build)"; exit 1; }

echo; echo "== 1. kernel audit (cubin)"
HOT='k_q2c3_(set|add|arg|argm|r4)$|k_q8c[13]_set|k_q2g|k_attn_(split|fl)|k_cdelta|k_conv_cols|k_delta_(cols|pf)|k_prep_cols'
python3 "$HERE/kernel_audit.py" "$HERE/bonsai_kernels.cubin" --only "$HOT" | tee "$OUT/audit.txt"
CUOBJ=$(command -v cuobjdump || ls /usr/local/cuda*/bin/cuobjdump 2>/dev/null | head -1)
if [ -n "$CUOBJ" ]; then
  "$CUOBJ" -sass "$HERE/bonsai_kernels.cubin" > "$OUT/sass.txt" 2>&1 && \
    python3 "$HERE/kernel_audit.py" "$HERE/bonsai_kernels.cubin" --sass "$OUT/sass.txt" --only "$HOT" | tee "$OUT/sass_mix.txt"
  rc_stage sass $?
else
  echo "cuobjdump not found: no SASS instruction mix"; stage sass SKIPPED
fi
journal_since=$(date +%s)

. "$HERE/gpu_wait.sh"; gpu_wait
if [ -z "$SKIP_TEST" ]; then
  echo; echo "== 2. tune_test (new kernels vs old, random 9B-shaped data)"
  timeout 600 "$HERE/tune_test" "$HERE/bonsai_kernels.cubin" | tee "$OUT/tune_test.txt"; rc_stage tune_test $?
fi
if [ -z "$SKIP_BENCH" ]; then
  echo; echo "== 3. q2_bench (real tensors; GEMV occupancy + GEMM tile sweep)"
  if [ -z "$SKIP_Q2" ]; then
    timeout 900 "$HERE/q2_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" $Q2_TENSORS | tee "$OUT/q2_bench.txt"; rc_stage q2_bench $?
  fi
  echo; echo "== 3b. q8_bench (MTP layer mat-vecs, Q8_0 and Q4_0, 9B shapes, random data)"
  timeout 600 "$HERE/q8_bench" "$HERE/bonsai_kernels.cubin" | tee "$OUT/q8_bench.txt"; rc_stage q8_bench $?
fi

echo; echo "== 4. tune_check (toggles: correctness, speed, profiles)"
TOKS=$(cd "$HERE" && python3 -c '
import sys, serve
tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1]))
msgs = [{"role": "user", "content": "Here is a short story opening. Continue it for a few paragraphs, keeping the tone.\n\n"
         "The lighthouse keeper had not spoken to anyone in eleven days when the boat appeared. It came out of the fog "
         "without a sound, its sail patched with what looked like a theatre curtain, red velvet faded to the colour of "
         "old brick. A girl of perhaps twelve sat at the tiller, and beside her, wrapped in oilskins, a dog with one ear."}]
print(",".join(map(str, tok.encode(serve.render_fallback(msgs, enable_thinking=False)))))' "$MODEL")
[ -n "$TOKS" ] || { stage tune_check "FAIL(tokenize)"; }
if [ -n "$TOKS" ]; then
  timeout ${TC_TIMEOUT:-3600} python3 "$HERE/tune_check.py" --model "$MODEL" --mtp "$MTP" --toks "$TOKS" --ctx "${CTX:-32768}" --rounds "${ROUNDS:-5}" --f-long "${F_LONG-16000}" --long "$LONG" --m-long "${M_LONG-8000}" --prof-keys "${PROF_KEYS:-new,old}" --phases "$PHASES" --a-only "${A_ONLY:-}" ${MMA:+--mma} ${TC_ARGS:-} | tee "$OUT/tune_check.txt"
  rc_stage tune_check $?   # read right after the pipeline (an earlier version read the status of a [ test here)
fi
journalctl -k --since "@$journal_since" --no-pager 2>/dev/null | grep -i xid | head -5 | sed 's/^/XID: /'

echo; echo "================ SUMMARY ($OUT)"
echo "-- occupancy (hot kernels)"; grep -E '^k_' "$OUT/audit.txt" | sed 's/^/  /'
[ -f "$OUT/sass_mix.txt" ] && { echo "-- SASS mix"; grep -E '^k_q2c3_set |^k_q2g16w4_set|^k_q2g32|^k_q2g16w8|^k_attn_(split|fl)' "$OUT/sass_mix.txt" | sed 's/^/  /'; }
[ -f "$OUT/tune_test.txt" ] && { echo "-- tune_test"; grep -E 'attention|prep|DeltaNet|coarse|TUNE KERNEL' "$OUT/tune_test.txt" | sed 's/^/  /' | head -40; }
[ -f "$OUT/q2_bench.txt" ] && { echo "-- q2_bench sweep"; grep -E '^[a-z].*\.weight|k_q2c3_(r4|set)|k_q2g16w4_set|k_q2g16w8r1|k_q2g32|lb3|COARSE|coarse|ALL OK|FAIL' "$OUT/q2_bench.txt" | sed 's/^/  /'; }
[ -f "$OUT/tune_check.txt" ] && { echo "-- tune_check"; grep -E '^RESULT|^  engine: \[prof\] (decode|prefill)|FAIL|TUNE CHECK' "$OUT/tune_check.txt" | sed 's/^/  /'; }
echo "-- stages: ${STAGES[*]}"
case "${STAGES[*]}" in *FAIL*) echo "RESULT: FAIL (see stages)"; exit 1;; *) echo "RESULT: DONE";; esac
