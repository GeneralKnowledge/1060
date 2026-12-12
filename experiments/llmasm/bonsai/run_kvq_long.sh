#!/bin/bash
# Quantized K/V cache vs fp16 on the 9B, long contexts (run 2, ~2 h 15 min; no sudo, no downloads). Thread "Test 8-bit KV
# cache quality on the 9B". LOSSY formats, opt-in only; fp16 stays the default.
#   stage 64: fp16, q8rot (run 1's best), K 8-bit / V 4-bit mixes (the 256K candidates), q4lm:
#             prose @ 8K (teacher-forced 1024-token window) and @ 64K (window 1024, greedy 128, needles at 5 depths,
#             2-hop facts, verbatim recall, decode speed); a second book (prose2, The Fair Maid of Perth) @ 32K, window 1024
#             (the PPL check on another long document)
#   stage 120: fp16 + q8rot + the better K8/V4 mix (by 64K KL): prose @ 120K (same tasks)
# Env: MODEL, STAGES ("64 120"), N_LONG (122880), OUT, SERVE (CPU self-test: kvq_selftest/fake_serve.sh)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
[ -f "$MODEL" ] || MODEL=$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B model at $MODEL)"; exit 1; }
STAGES=${STAGES:-"64 120"}; N_LONG=${N_LONG:-122880}
OUT=${OUT:-$HERE/kvq_runs/long-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_kvq_long.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) model $MODEL out $OUT"
. "$HERE/gpu_wait.sh"; gpu_wait
SERVE=${SERVE:-$HERE/bonsai_serve}
[ "$SERVE" = "$HERE/bonsai_serve" ] && { gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }; }
EV="python3 $HERE/kv8_eval.py --model $MODEL --serve $SERVE"
CFG=("fp16:" "q8rot:KV=8,K=tok+rot,V=tok+rot" "k8v4rot:KV=8,VB=4,K=tok+rot,V=g32+rot" "k8v4lm:KV=8,VB=4,K=tok+rot,V=g32+lm+rot"
     "q4lm:KV=4,K=g32+lm+rot,V=g32+lm+rot")
if [[ " $STAGES " == *" 64 "* ]]; then
  P64="prose@8192:tf;prose2@32768:tf;prose@65536:tf+greedy+qa+speed"
  echo; echo "== stage 64: ${#CFG[@]} configs, $P64"
  mkdir -p "$OUT/64"
  $EV --out "$OUT/64" run --plan "$P64" --window 1024 --configs "${CFG[@]}"
  $EV --dir "$OUT/64" report --plan "$P64" --window 1024 > /dev/null
  head -40 "$OUT/64/SUMMARY.md"
fi
if [[ " $STAGES " == *" 120 "* ]]; then
  MIX=$(python3 - "$OUT/64" <<'EOF'
import json, math, os, sys
d = sys.argv[1]
def kl(p, q, lp, lq):
    qd = dict(map(tuple, q)); qmin = min(l for _, l in q)
    return sum(math.exp(l - lp) * ((l - lp) - (qd.get(i, qmin) - lq)) for i, l in p)
try:
    base = json.load(open(os.path.join(d, "fp16.json")))["tasks"]["prose@65536"]["tf"]["steps"]
except Exception:
    print("k8v4rot:KV=8,VB=4,K=tok+rot,V=g32+rot"); sys.exit()
best = None
for name, c in (("k8v4rot", "k8v4rot:KV=8,VB=4,K=tok+rot,V=g32+rot"), ("k8v4lm", "k8v4lm:KV=8,VB=4,K=tok+rot,V=g32+lm+rot")):
    try: s = json.load(open(os.path.join(d, name + ".json")))["tasks"]["prose@65536"]["tf"]["steps"]
    except Exception: continue
    m = min(len(s), len(base)); v = sum(kl(base[i][3], s[i][3], base[i][2], s[i][2]) for i in range(m)) / m
    if best is None or v < best[0]: best = (v, c)
print(best[1] if best else "k8v4rot:KV=8,VB=4,K=tok+rot,V=g32+rot")
EOF
)
  P120="prose@$N_LONG:tf+greedy+qa+speed"
  echo; echo "== stage 120: fp16, q8rot, $MIX; $P120"
  mkdir -p "$OUT/120"
  $EV --out "$OUT/120" run --plan "$P120" --window 1024 --configs "fp16:" "q8rot:KV=8,K=tok+rot,V=tok+rot" "$MIX"
  $EV --dir "$OUT/120" report --plan "$P120" --window 1024 > /dev/null
  head -30 "$OUT/120/SUMMARY.md"
fi
# one table per config across N (this run + run 1's 8K / 32K dirs), and cold prefill by context
$EV trend --dirs $(ls -d "$HERE"/kvq_runs/2026*/A "$HERE"/kvq_runs/2026*/B 2>/dev/null) "$OUT/64" "$OUT/120" --out-md "$OUT/TREND.md" > /dev/null
echo; echo "== done $(date -u +%FT%TZ); summaries: $OUT/64/SUMMARY.md $OUT/120/SUMMARY.md $OUT/TREND.md"
