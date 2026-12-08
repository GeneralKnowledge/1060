#!/bin/bash
# Bonsai family rerun with the optimised PTQ1_0 path (user order 2026-12-08 18:14Z: after the decode kernels, re-run
# 4B / 9B / 27B for speed, VRAM, context capacity and fidelity). The first family run (run_ptq1_family.sh) used
# bonsai_pascal = the old k_ptq1_r4 kernels; this one uses the server engine's defaults (k_ptq1d_r8 decode with mul3,
# half-block prompt GEMM), i.e. what is actually served.
# Per model, ptq1_cost.py (alternating config order, 4 rounds): decode tok/s, prompt ms (3 short + one 1024-token
# prompt), greedy ids with split classes (exact / near-tie < 0.1 nats / genuine), per-kernel profile; then the
# context that fits the free VRAM (bonsai_serve max_ctx auto) and the VRAM in use for each format.
#   4B, 9B: Q2_0 vs our lossless PTQ1_0 repack.
#   27B:    its Q2_0 (7.6 GB) cannot be resident on 6 GB, so PrismML's published PTQ1_0 vs our repack (same values:
#           ids must be identical; the speed of both is the PTQ1_0 path).
# Env: FAMILY ("4b 9b 27b"), ROUNDS (4), NGEN (128), OUT, MD. ~35-45 min.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FAMILY=${FAMILY:-"4b 9b 27b"}; ROUNDS=${ROUNDS:-4}; NGEN=${NGEN:-128}
OUT=${OUT:-$HOME/littlebit-runs/family2-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_ptq1_family2.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD); out $OUT"
. "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
FAILS=0
for m in $FAMILY; do
  case $m in
    4b)  A=$MD/Ternary-Bonsai-2-4B-Q2_0.gguf; B=$MD/Ternary-Bonsai-2-4B-PTQ1_0-repack.gguf; TA=q2; LONG=1024 ;;
    9b)  A=$MD/Ternary-Bonsai-2-9B-Q2_0.gguf; B=$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf; TA=q2; LONG=1024 ;;
    27b) A=$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1); B=$(ls $MD/*27B*PTQ1_0-repack*.gguf 2>/dev/null | head -1); TA=prism; LONG=512 ;;
    *) echo "unknown model $m"; FAILS=$((FAILS + 1)); continue ;;
  esac
  for f in "$A" "$B"; do [ -f "$f" ] || { echo "FAIL $m: missing $f"; FAILS=$((FAILS + 1)); continue 2; }; done
  echo; echo "== $m: $TA = $(basename "$A") ($(stat -c %s "$A") B), ptq1 = $(basename "$B") ($(stat -c %s "$B") B)"
  mkdir -p "$OUT/$m"
  timeout 2400 python3 "$HERE/ptq1_cost.py" --q2 "$A" --ptq1 "$B" --cubin "$ENG/bonsai_kernels.cubin" --configs q2,dyn \
      --rounds "$ROUNDS" --ngen "$NGEN" --long "$LONG" --out "$OUT/$m" --json "$OUT/$m/cost.json" > "$OUT/$m/cost.log" 2>&1 \
      || { echo "FAIL $m: ptq1_cost exit $?"; FAILS=$((FAILS + 1)); }
  for t in a b; do
    M=$A; tag=$TA; [ $t = b ] && { M=$B; tag=ptq1; }
    L="$OUT/$m/auto_$tag.log"
    echo QUIT | timeout 900 "$ENG/bonsai_serve" "$M" "$ENG/bonsai_kernels.cubin" auto > "$L.raw" 2>&1; rc=$?
    tr '\r' '\n' < "$L.raw" > "$L"; rm -f "$L.raw"
    [ $rc = 0 ] || { echo "FAIL $m $tag: bonsai_serve auto exit $rc"; FAILS=$((FAILS + 1)); }
  done
done
{
  echo "# Bonsai family, Q2_0 vs PTQ1_0 on the served path ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))"
  for m in $FAMILY; do
    [ -d "$OUT/$m" ] || continue
    echo; echo "## $m"; echo '```'
    sed -n '/^== end-to-end decode/,$p' "$OUT/$m/cost.log" 2>/dev/null | grep -vE '^\s*$|^JSON' | head -70
    grep -q '^== end-to-end decode' "$OUT/$m/cost.log" 2>/dev/null || tail -25 "$OUT/$m/cost.log"
    for L in "$OUT/$m"/auto_*.log; do
      [ -f "$L" ] || continue
      echo "$(basename "$L" .log): $(grep -E 'max_ctx|weights uploaded|VRAM|^READY' "$L" | cut -c1-220 | tr '\n' ' ')"
    done
    echo '```'
  done
} > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) ($FAILS failed; out $OUT)"
