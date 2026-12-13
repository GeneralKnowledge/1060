#!/bin/bash
# Paper §5c steps 2-3 + whole-pass profile (thread "Build a novel idea into an informal paper"; user go 2026-12-13
# 00:07Z). Harness only: engine and kernels are those of the measured end-to-end run (a01dd60).
#   A  64K, text set src, SHATT=1 then SHATT=0, each fill,scale,equiv,prof: every agent vs its own solo run (512-token
#      continuations, 4/8/16 together), ids + state fingerprints (AHASH: private K/V, conv, DeltaNet; shared prefix
#      K/V once), APROF whole-pass profile at 4 and 16 agents. Both arms compared agent by agent (ids + states).
#   B  sweep: src at 8K/16K/32K, rev and py at 64K (three prompt sets at 64K), each SHATT=1 then 0, fill,scale,
#      ids compared on vs off.
#   MODEL   OUT=dir   PARTS_B="8192:src 16384:src 32768:src 65536:rev 65536:py"   SKIP_A=1   SKIP_B=1
# GPU only, no sudo. Estimated 2.5-3 h. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/shatt-runs/val-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Shared-tile attention validation, paper §5c steps 2-3 ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
one() {   # one(tag, shatt, shared, set, parts)
  local tag=$1 on=$2 sh=$3 set=$4 parts=$5
  echo "== $tag SHATT=$on shared=$sh set=$set parts=$parts =="
  gpu_wait
  BONSAI_AGENT_SHATT=$on timeout 5400 python3 ./shared_ctx_bench.py --model "$MODEL" --shared "$sh" --text-set "$set" \
      --parts "$parts" --dump-ids "$OUT/ids_${tag}_shatt$on.json" > "$OUT/${tag}_shatt$on.log" 2>&1 || fail "$tag SHATT=$on exit $?"
  { echo; echo "## $tag: shared $sh, set $set, SHATT=$on, parts $parts"; echo '```'
    grep -E "^== |\{.exp.|RESULT|shared-tile|SHATT|^  PROF|^  OK prof|agent [0-9]+ alone|^    agent |prefix fingerprint" "$OUT/${tag}_shatt$on.log" | cut -c1-900
    echo '```'; } >> "$S"
}
cmp_ids() {   # cmp_ids(tag)
  { echo; echo "### $1: ids, SHATT=1 vs SHATT=0, every agent"; echo '```'
    python3 ./compare_shatt_ids.py "$OUT/ids_$1_shatt1.json" "$OUT/ids_$1_shatt0.json" 2>&1 || fail "$1 ids on vs off differ or missing"
    echo '```'; } >> "$S"
}
if [ -z "${SKIP_A:-}" ]; then
  one A64src 1 65536 src fill,scale,equiv,prof
  one A64src 0 65536 src fill,scale,equiv,prof
  cmp_ids A64src
fi
if [ -z "${SKIP_B:-}" ]; then
  for p in ${PARTS_B:-8192:src 16384:src 32768:src 65536:rev 65536:py}; do
    sh=${p%%:*}; set=${p##*:}; tag="B$((sh / 1024))$set"
    one "$tag" 1 "$sh" "$set" fill,scale
    one "$tag" 0 "$sh" "$set" fill,scale
    cmp_ids "$tag"
  done
fi
grep -h "RESULT: PARTIAL" "$OUT"/*.log > /dev/null && fail "a run reported PARTIAL (failed experiment or ids differ from alone)"
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
