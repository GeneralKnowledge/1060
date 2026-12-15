#!/bin/bash
# Variable-width shared tiles (BONSAI_AGENT_SHATT_VW=1, opt-in; user go 2026-12-14 18:22Z). Rerun 2: the tile is chosen
# by the RUN's column count (MaTab sv16 / sv32 / sP), so the exactness arms (every pass padded to width 16) use it too.
# k_attn_tps16 (1-4 agents)
# and k_attn_tps32 (5-8) are the 64-row k_attn_tps through attn_fl<__half, 16 / 32>; old kernels' .text unchanged.
#   1  shatt_test: every case, A (k_attn_tp) vs B (k_attn_tps, 64 rows) vs C (variable width): split partials and
#      outputs of B AND C must be bit-identical to A; GPU time per attention layer for each.          (~5 min)
#   2  64K shared, same session: SHATT=1 VW=1 / SHATT=1 VW=0 / SHATT=0, parts fill,scale,prof (4/8/16 agents,
#      aggregate tok/s, exact vs alone, whole-pass profile); ids VW=1 vs VW=0 compared agent by agent.   (~45 min)
#   3  16K shared, SHATT=1 VW=1 vs VW=0, fill,scale; ids compared.                                     (~12 min)
#   MODEL  OUT=dir  SKIP1=1 SKIP2=1 SKIP3=1.  GPU only, no sudo. Estimated ~60-65 min. Output: $OUT/SUMMARY.md.
#   Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/shatt-runs/vw-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
CF="-O2 -Wall -Wno-unused-function"
gcc $CF -o bonsai_serve bonsai_serve.c -lm && gcc $CF -o shatt_test shatt_test.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Shared-tile attention, variable-width tiles ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  echo "cubin sha256 $(sha256sum bonsai_kernels.cubin | cut -c1-16)"
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
if [ -z "${SKIP1:-}" ]; then
  gpu_wait
  { echo "## 1. kernel test (A = k_attn_tp, B = 64-row tile, C = variable width)"; echo '```'
    REPS=${REPS:-20} timeout 900 ./shatt_test bonsai_kernels.cubin 2>&1 | tee "$OUT/kernel.log" | cut -c1-400
    echo '```'; } >> "$S"
  grep -q "ALL PASS" "$OUT/kernel.log" || fail "kernel test"
fi
one() {   # one(tag, shatt, vw, shared, parts)
  local tag=$1 on=$2 vw=$3 sh=$4 parts=$5
  echo "== $tag SHATT=$on VW=$vw shared=$sh parts=$parts =="
  gpu_wait
  BONSAI_AGENT_SHATT=$on BONSAI_AGENT_SHATT_VW=$vw timeout 3600 python3 ./shared_ctx_bench.py --model "$MODEL" --shared "$sh" \
      --parts "$parts" --dump-ids "$OUT/ids_${tag}_s${on}v${vw}.json" > "$OUT/${tag}_s${on}v${vw}.log" 2>&1 || fail "$tag SHATT=$on VW=$vw exit $?"
  { echo; echo "## $tag: shared $sh, SHATT=$on VW=$vw, parts $parts"; echo '```'
    grep -E "^== |\{.exp.|RESULT|shared-tile|SHATT|config:|^  PROF|^  OK prof|agent [0-9]+ alone" "$OUT/${tag}_s${on}v${vw}.log" | cut -c1-900
    echo '```'; } >> "$S"
}
cmp_vw() {   # cmp_vw(tag): ids VW=1 vs VW=0 (both SHATT=1)
  { echo; echo "### $1: ids, VW=1 vs VW=0, every agent"; echo '```'
    python3 ./compare_shatt_ids.py "$OUT/ids_$1_s1v1.json" "$OUT/ids_$1_s1v0.json" 2>&1 || fail "$1 ids VW=1 vs VW=0 differ or missing"
    echo '```'; } >> "$S"
}
if [ -z "${SKIP2:-}" ]; then
  one A64 1 1 65536 fill,scale,prof
  one A64 1 0 65536 fill,scale,prof
  one A64 0 0 65536 fill,scale
  cmp_vw A64
fi
if [ -z "${SKIP3:-}" ]; then
  one B16 1 1 16384 fill,scale
  one B16 1 0 16384 fill,scale
  cmp_vw B16
fi
grep -h "RESULT: PARTIAL" "$OUT"/*.log > /dev/null 2>&1 && fail "a run reported PARTIAL (failed experiment or ids differ from alone)"
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
