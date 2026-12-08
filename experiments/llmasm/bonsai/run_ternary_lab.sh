#!/bin/bash
# Precomputed ternary execution lab (thread "Cut GPU work per token for ternary Bonsai"): A control (engine PTQ1_0
# shift-add decode) vs B two planes, C 4-weight subset LUT (rows per table 8..128), D tiled LUT (tables built once
# per activation), E 2-bit codes in dp4a shape. Every variant must be BIT-identical to A.
#   M9P (9B PTQ1_0 repack GGUF)   M27 (27B PTQ1_0 GGUF, optional: A/B/E only, its K/128 is not a multiple of 32)
#   OUT=dir   REPS=40   ROUNDS=3
#   SKIP_SINGLE=1: only the multi-column section (A vs E vs F at 1/2/4/8 columns sharing each weight read; 9B only)
# About 5-8 minutes, GPU only (no sudo). Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MD=${MD:-$HOME/1060/models}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
M27=${M27:-$MD/Ternary-Bonsai-2-27B-PTQ1_0.gguf}
OUT=${OUT:-$HOME/littlebit-runs/tlab-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o ternary_lab ternary_lab.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Ternary execution lab ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"

echo "== 9B (blk.0 FFN gate/up/down, DeltaNet qkv/out, attention k) =="
gpu_wait
REPS=${REPS:-40} ROUNDS=${ROUNDS:-3} timeout 900 ./ternary_lab "$M9P" ternary_lab.cubin ${TENSORS9:-} > "$OUT/lab9b.txt" 2>&1 || fail "ternary_lab 9B exit $?"
{ echo "## 9B"; echo '```'; cat "$OUT/lab9b.txt"; echo '```'; } >> "$S"
if [ -f "$M27" ] && [ -z "${SKIP_SINGLE:-}" ]; then
  echo "== 27B (blk.0 FFN) =="
  gpu_wait
  REPS=${REPS:-40} ROUNDS=${ROUNDS:-3} timeout 900 ./ternary_lab "$M27" ternary_lab.cubin blk.0.ffn_gate.weight blk.0.ffn_up.weight blk.0.ffn_down.weight > "$OUT/lab27b.txt" 2>&1 || fail "ternary_lab 27B exit $?"
  { echo; echo "## 27B"; echo '```'; cat "$OUT/lab27b.txt"; echo '```'; } >> "$S"
fi
# exact SASS instruction mix per kernel, when the laptop has the toolkit's cuobjdump
CUOBJ=$(command -v cuobjdump || ls /usr/lib/nvidia-cuda-toolkit/bin/cuobjdump 2>/dev/null | head -1)
if [ -n "$CUOBJ" ]; then
  "$CUOBJ" -sass ternary_lab.cubin > "$OUT/sass.txt" 2>&1
  python3 - "$OUT/sass.txt" >> "$S" <<'PY'
import re, sys
from collections import Counter
cur, ks = None, {}
for ln in open(sys.argv[1], errors="replace"):
    m = re.search(r"Function : (\w+)", ln)
    if m: cur = m.group(1); ks[cur] = []; continue
    m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", ln)
    if m and cur: ks[cur].append(m.group(1))
print("\n## SASS (static) per kernel: total, and top ops\n```")
for k in sorted(ks):
    ops = [o for o in ks[k] if not o.startswith("NOP")]
    c = Counter(o.split(".")[0] for o in ops)
    print(f"{k:12s} {len(ops):5d}  " + " ".join(f"{o}:{n}" for o, n in c.most_common(12)))
print("```")
PY
fi
grep -q "^ALL OK" "$OUT/lab9b.txt" || fail "bit checks 9B"
[ -f "$OUT/lab27b.txt" ] && { grep -q "^ALL OK" "$OUT/lab27b.txt" || fail "bit checks 27B"; }
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
