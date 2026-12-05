#!/bin/bash
# Is the prefill path's 3.6% layer difference (37-token prompt) a bug or this prompt's sensitivity?
# GPU dumps of x after every layer at the last of 37 prompt tokens for: token by token (reference),
# token by token with the pre-audit prep (BONSAI_PREP2=0: a different but known-good rounding path,
# i.e. the noise floor), and batched prefill with T = 1, 4, 8, 16. Each is compared with the reference.
# T = 1 runs the same GEMM code with one column: if T = 1 matches but T > 1 does not, the bug is in
# how columns interact. About 2 min, GPU only.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-pfdiag"; mkdir -p "$OUT"
FORCE=${FORCE:-}; . "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
BASE="760,6511,314,9338,369"
NP=${NP:-37}
P=$(python3 -c "t='$BASE'.split(','); print(','.join((t*20)[:$NP]))")
for cfg in tok tok_prep0 pf1 pf4 pf8 pf16; do
  case $cfg in tok) E="";; tok_prep0) E="BONSAI_PREP2=0";; pf*) E="BONSAI_PREFILL=${cfg#pf}";; esac
  env $E BONSAI_DUMP="$OUT/$cfg.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P" 1 > "$OUT/$cfg.log" 2>&1
  echo "$cfg (exit $?): $(grep -o 'argmax [0-9]*' "$OUT/$cfg.log")"
done
python3 - "$OUT" <<'PY' | tee "$OUT/diag.txt"
import sys, os, numpy as np
out = sys.argv[1]
def load(n):
    f = f"{out}/{n}.bin"
    if not os.path.exists(f): return None
    a = np.fromfile(f, np.uint32); D = int(a[1]); return a[4:].view(np.float32).reshape(-1, D)
ref = load("tok"); cfgs = ["tok_prep0", "pf1", "pf4", "pf8", "pf16"]
X = {c: load(c) for c in cfgs}
print("relative difference from token-by-token (%), row 0 = embedding")
print("row " + "".join(f"{c:>11}" for c in cfgs))
for i in range(len(ref)):
    cells = []
    for c in cfgs:
        x = X[c]
        cells.append(f"{100 * np.linalg.norm(x[i] - ref[i]) / (np.linalg.norm(ref[i]) + 1e-30):11.4f}" if x is not None and i < len(x) else f"{'-':>11}")
    print(f"{i:3d} " + "".join(cells))
PY
rm -f "$OUT"/*.bin
echo "results in $OUT"
