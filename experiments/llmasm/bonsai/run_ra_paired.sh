#!/bin/bash
# PR 36 follow-up (user 2026-12-13 00:21Z): paired RS=1 vs RS=2 at 5-8 agents with enough rounds to resolve the
# +0.9..2.9% against noise, split classification (near-tie / genuine) for every split, whole-pass profile by width.
# Kernel exactness (Stage C) already passed at af8fe16 and the cubin is unchanged, so only the end-to-end part runs.
#   ra_ab.py --modes 1,2 --widths 5,6,7,8 --rounds ROUNDS(6) --classify --prof
#   M9P (9B PTQ1_0 repack GGUF)  OUT=dir  ROUNDS  NOPROF=1 (skip the profile)
#   Classification only (a few minutes): ROUNDS=1 NOPROF=1 ./run_ra_paired.sh
# GPU only, no sudo. Estimated ~20-25 min. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MD=${MD:-$HOME/1060/models}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/ra-runs/rapaired-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# PR 36 paired follow-up ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
PROFARG=--prof; [ -n "${NOPROF:-}" ] && PROFARG=""
gpu_wait
timeout 3600 python3 ./ra_ab.py --model "$M9P" --modes 1,2 --widths 5,6,7,8 --rounds "${ROUNDS:-6}" --classify $PROFARG \
    --out "$OUT/ra_paired.json" > "$OUT/ra_paired.log" 2>&1 || fail "ra_ab exit $?"
{ echo '```'; grep -E "GPU memory|CHECK|NOTE|SPLIT|RESULT|Traceback|Error" "$OUT/ra_paired.log" | head -60; echo '```'
  sed -n '/^## ra_ab summary/,$p' "$OUT/ra_paired.log"; } >> "$S"
grep -q "GENUINE" "$OUT/ra_paired.log" && fail "a genuine split (not a near-tie)"
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
