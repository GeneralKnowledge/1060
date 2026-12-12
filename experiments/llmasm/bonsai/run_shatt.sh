#!/bin/bash
# Shared-tile attention (BONSAI_AGENT_SHATT=1, opt-in; thread "Build a novel idea into an informal paper"):
# agents decoding on one shared paged context read each shared K/V tile once per pass instead of once per agent.
#   1  shatt_test: kernel level, random data, 64K context, 4/8/16 agents + edge cases. Every split partial and every
#      attention output must be BIT-identical to k_attn_tp. GPU time per attention layer, before / after. (~3-5 min)
#   2  shared_ctx_bench.py --parts fill,scale with SHATT=1, then the same with SHATT=0 (control, same session):
#      64K shared context, 4/8/16 agents, aggregate tok/s, exact vs alone. (~15 min each)
#   MODEL (9B Q2_0 GGUF)   OUT=dir   SKIP_E2E=1: step 1 only   SKIP_KERNEL=1: step 2 only   E2E_MODES ("1 0")   REPS=n
# GPU only, no sudo. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/shatt-runs/shatt-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
CF="-O2 -Wall -Wno-unused-function"
gcc $CF -o bonsai_serve bonsai_serve.c -lm && gcc $CF -o shatt_test shatt_test.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Shared-tile attention ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"

echo "== 1. kernel test =="
gpu_wait
if [ -z "${SKIP_KERNEL:-}" ]; then REPS=${REPS:-20} timeout 900 ./shatt_test bonsai_kernels.cubin > "$OUT/shatt_test.txt" 2>&1 || fail "shatt_test exit $?"; else echo "skipped (SKIP_KERNEL=1)" > "$OUT/shatt_test.txt"; fi
{ echo "## 1. Kernel test (one attention layer, 9B shapes, fp16 paged K/V)"; echo '```'; cat "$OUT/shatt_test.txt"; echo '```'; } >> "$S"
[ -z "${SKIP_KERNEL:-}" ] && { grep -q "ALL PASS" "$OUT/shatt_test.txt" || fail "kernel bit checks"; }

if [ -z "${SKIP_E2E:-}" ] && { [ -n "${SKIP_KERNEL:-}" ] || grep -q "ALL PASS" "$OUT/shatt_test.txt"; }; then
  for on in ${E2E_MODES:-1 0}; do
    echo "== 2. shared_ctx_bench fill,scale SHATT=$on =="
    gpu_wait
    BONSAI_AGENT_SHATT=$on timeout 2400 python3 ./shared_ctx_bench.py --model "$MODEL" --parts fill,scale > "$OUT/sharedctx_shatt$on.log" 2>&1 || fail "sharedctx SHATT=$on exit $?"
    { echo; echo "## 2. 64K shared context, BONSAI_AGENT_SHATT=$on"; echo '```'
      grep -E "^== |\{.exp.|RESULT|shared-tile|SHATT" "$OUT/sharedctx_shatt$on.log" | cut -c1-700
      echo '```'; } >> "$S"
  done
fi
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
