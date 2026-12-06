#!/bin/bash
# Where does the 9B engine's long-context drift start? GPU x per layer (BONSAI_DUMP) at several positions
# of the run_mtp.sh English sequence vs ONE batched fp32 reference pass, then the same against a reference
# that emulates the engine's int8 activations. GPU: seconds. CPU: two reference passes, 2 BLAS threads.
set -o pipefail
export OMP_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2}
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
TOKS=${TOKS:-760,6511,314,9338,369}
AT=${AT:-"24 48 64 80 95 106"}
OURS=$(grep generated: "$HERE/mtp_base.log" | sed 's/.*generated: //')
[ -n "$OURS" ] || { echo "run run_mtp.sh first (needs mtp_base.log)"; exit 1; }
SEQ="$TOKS,$OURS"
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
ARGS=()
for pos in $AT; do
  P=$(echo "$SEQ" | cut -d, -f1-$((pos + 1)))
  rm -f "$HERE/drift_$pos.bin"
  BONSAI_DUMP="$HERE/drift_$pos.bin" timeout 600 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$P" 1 1024 2>&1 | tr '\r' '\n' | grep -E 'FAIL'
  [ -f "$HERE/drift_$pos.bin" ] || { echo "FAIL: no dump at $pos"; exit 1; }
  ARGS+=("$HERE/drift_$pos.bin:$pos")
done
echo "GPU dumps done at positions: $AT"
cd "$HERE" && python3 ref_seq.py --multi "$MODEL" "$SEQ" "${ARGS[@]}" 2>/dev/null
