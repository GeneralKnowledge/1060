#!/bin/bash
# PR 36 gate: width-specialised exact PTQ1_0 activation reuse (k_ptq1ra3..8), laptop part. Cloud Stage A (build,
# ptxas resources, spills) is in ra_gate/RA_GATE.md.
#   C  ra_bench: every ra kernel bit-identical per column to the solo kernel (set and add, 4 activation patterns,
#      7 tensor shapes of the 9B), padding untouched; GPU us per launch, interleaved rounds. Engine cubin, then the
#      Stage B cubin (launch-bound variants _m1/_m2/_m3; spilling variants are skipped, nvp refuses them). (~5 min)
#   E  only if C passes: ra_ab.py, BONSAI_AGENT_PTQ1_RS=0/1/2 interleaved by engine restart, widths 3-8, 2 rounds:
#      aggregate / per-agent tok/s, ms per pass, inter-token p50/p95, exact vs alone, VRAM. (~15-20 min)
#   M9P (9B PTQ1_0 repack GGUF)  OUT=dir  REPS ROUNDS  SKIP_E2E=1
# GPU only, no sudo. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MD=${MD:-$HOME/1060/models}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/ra-runs/ragate-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
CF="-O2 -Wall -Wno-unused-function"
gcc $CF -o ra_bench ra_bench.c -lm && gcc $CF -o bonsai_serve bonsai_serve.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# PR 36 gate ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
for c in ${RA_CUBINS:-bonsai_kernels ra_stageB}; do   # RA_CUBINS=bonsai_kernels on the T4 (ra_stageB.cubin is sm_61 only)
  echo "== C. ra_bench $c.cubin =="
  gpu_wait
  REPS=${REPS:-40} ROUNDS=${ROUNDS:-5} timeout 1200 ./ra_bench "$M9P" $c.cubin > "$OUT/ra_bench_$c.txt" 2>&1 || fail "ra_bench $c exit $?"
  { echo "## C. Kernel exactness + time, $c.cubin"; echo '```'; cat "$OUT/ra_bench_$c.txt"; echo '```'; echo; } >> "$S"
done
GATE=1; for c in ${RA_CUBINS:-bonsai_kernels ra_stageB}; do grep -q "^ALL OK" "$OUT/ra_bench_$c.txt" || GATE=0; done
if [ $GATE = 1 ] && [ -z "${SKIP_E2E:-}" ]; then
  echo "== E. ra_ab RS=0/1/2 =="
  gpu_wait
  timeout 3000 python3 ./ra_ab.py --model "$M9P" --out "$OUT/ra_ab.json" > "$OUT/ra_ab.log" 2>&1 || fail "ra_ab exit $?"
  { echo "## E. End to end, interleaved RS=0/1/2"; echo '```'; grep -E "GPU memory|CHECK|NOTE|RESULT|Traceback|Error" "$OUT/ra_ab.log" | head -40; echo '```'
    sed -n '/^## ra_ab summary/,/^RESULT/p' "$OUT/ra_ab.log"; } >> "$S"
elif [ $GATE = 0 ]; then echo "E skipped: kernel gate failed" >> "$S"; fi
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
