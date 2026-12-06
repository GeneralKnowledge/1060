#!/bin/bash
# Multi-token (T-column) trunk path check + timing: the 12-token sequence is processed T = 1..4 tokens
# per pass; argmax per position must equal the one-token engine's, and the per-pass time shows what a
# speculative verify of T tokens costs vs one token. ~2 min. No sudo, no downloads.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
SEQ=${SEQ:-760,6511,314,9338,369,11751,13,198,760,6511,314,9338}
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
START=$(date +%s); FAIL=0
timeout 300 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$SEQ" 1 1024 2>&1 | tr '\r' '\n' > "$HERE/multitok_ref.log" || { echo "one-token engine failed"; tail -5 "$HERE/multitok_ref.log"; exit 1; }
REF=$(grep 'argmax per position' "$HERE/multitok_ref.log" | sed 's/.*position: //')
grep -E 'decode' "$HERE/multitok_ref.log"
echo "one-token argmax: $REF"
for T in 1 2 3 4; do
  BONSAI_T=$T timeout 300 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$SEQ" 1 1024 2>&1 | tr '\r' '\n' > "$HERE/multitok_T$T.log"
  RC=$?
  grep -E 'T=|FAIL' "$HERE/multitok_T$T.log"
  GOT=$(grep 'argmax per position' "$HERE/multitok_T$T.log" | sed 's/.*position: //')
  if [ $RC = 0 ] && [ "$GOT" = "$REF" ]; then echo "T=$T: argmax per position identical to the one-token engine"
  else echo "T=$T: MISMATCH or failure (exit $RC): $GOT"; FAIL=1; fi
done
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ $FAIL = 0 ] && echo "MULTITOKEN OK" || { echo "MULTITOKEN FAILED"; exit 1; }
