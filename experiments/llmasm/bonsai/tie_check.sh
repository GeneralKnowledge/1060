#!/bin/bash
# Where our 9B greedy output first differs from llama.cpp's, ask the fp32 reference which of the two
# tokens it prefers. Needs mtp_base.log and mtp_llama.json from run_mtp.sh. CPU only (no GPU), ~1.5 GB
# RAM, ~5-10 min: a selftest of the batched reference on 3 tokens, then one batched pass.
set -o pipefail
# CPU-heavy NumPy: cap BLAS threads (laptop CPU reached 99 C under sustained load); THREADS=n to change
export OMP_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2}
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
TOKS=${TOKS:-760,6511,314,9338,369}
OURS=$(grep generated: "$HERE/mtp_base.log" | sed 's/.*generated: //')
[ -n "$OURS" ] && [ -f "$HERE/mtp_llama.json" ] || { echo "run run_mtp.sh first"; exit 1; }
read -r PREFIX CANDS < <(python3 - "$TOKS" "$OURS" "$HERE/mtp_llama.json" <<'PY'
import json, sys
p = sys.argv[1].split(","); ours = sys.argv[2].split(",")
ref = [str(x["id"]) for x in json.load(open(sys.argv[3]))["completion_probabilities"]]
i = next((k for k, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
if i is None: print("SAME SAME"); sys.exit()
print(",".join(p + ours[:i]), f"{ours[i]},{ref[i]}")
PY
)
[ "$PREFIX" = SAME ] && { echo "no divergence"; exit 0; }
echo "first difference after $(( $(echo "$PREFIX" | tr ',' '\n' | wc -l) )) tokens: ours,llama = $CANDS"
cd "$HERE" || exit 1
if [ -n "$SELFTEST_N" ]; then   # batched reference vs token-by-token, x per layer, on the first SELFTEST_N tokens
  python3 ref_seq.py --selftest-layers "$MODEL" "$(echo "$PREFIX" | cut -d, -f1-$SELFTEST_N)" 2>/dev/null || { echo "SELFTEST FAILED"; exit 1; }
fi
[ -z "$SKIP_TIE" ] && { python3 ref_seq.py "$MODEL" "$PREFIX" "$CANDS" 2>/dev/null || exit 1; }
# LAYERS=1: which layer drifts? GPU x after every layer at that position (BONSAI_DUMP) vs the fp32 reference
# LAYERS_AT="16 48": also at those prefix lengths, to see how the error grows with position
if [ -n "$LAYERS" ]; then
  . "$HERE/gpu_wait.sh"; gpu_wait
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
  for n in ${LAYERS_AT:-} full; do
    P="$PREFIX"; [ "$n" != full ] && P=$(echo "$PREFIX" | cut -d, -f1-$n)
    rm -f "$HERE/tie_dump.bin"
    BONSAI_DUMP="$HERE/tie_dump.bin" timeout 600 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$P" 1 1024 2>&1 | tr '\r' '\n' | grep -E 'argmax|FAIL'
    [ -f "$HERE/tie_dump.bin" ] || { echo "FAIL: no dump"; exit 1; }
    python3 ref_seq.py --layers "$MODEL" "$P" "$HERE/tie_dump.bin" 2>/dev/null
  done
fi
