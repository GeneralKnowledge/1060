#!/bin/bash
# Quantized K/V cache (8 / 4 / 3 bits) vs fp16 on the 9B: quick quality run (~45 min, no sudo, no downloads).
# Thread "Test 8-bit KV cache quality on the 9B". LOSSY formats, opt-in only (BONSAI_KV=8|4|3); fp16 stays the default.
#   0  build bonsai_serve (the committed cubin has the kv8_kernels.cuh kernels)
#   1  calibration: fp16 over 4K tokens of a different book (static per-tensor / per-head / per-channel schemes)
#   2  stage A, prose @ 2K (write-path check: dequantized cache vs numpy simulation) and @ 8K (teacher-forced 256-token
#      window, greedy 128, needles / 2-hop / verbatim recall, decode speed) for fp16 and 12 schemes
#   3  stage B: fp16 + the best scheme of each bit width (by stage A KL): prose @ 32K (window 512, greedy, QA, speed)
#      and code @ 8K (window 256, greedy)
#   4  SUMMARY.md (raw tables, nothing collapsed into one score) + the JSON per config
# Env: MODEL (default the PTQ1_0 repack 9B, else Q2_0), STAGES ("A B"), N_B (32768), OUT
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
[ -f "$MODEL" ] || MODEL=$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B model at $MODEL)"; exit 1; }
STAGES=${STAGES:-"A B"}; N_B=${N_B:-32768}
OUT=${OUT:-$HERE/kvq_runs/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_kvq.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) model $MODEL out $OUT"
python3 -c 'import numpy; print("numpy", numpy.__version__)' || { echo "RESULT: FAIL (numpy missing)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
SERVE=${SERVE:-$HERE/bonsai_serve}   # SERVE=kvq_selftest/fake_serve.sh: CPU self-test of this script
[ "$SERVE" = "$HERE/bonsai_serve" ] && { gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }; }
E="python3 $HERE/kv8_eval.py --model $MODEL --serve $SERVE --out $OUT --dir $OUT"
CAL=$OUT/cal.txt
echo; echo "== 1. calibration (fp16, 4096 tokens of kvq_corpus/calib)"
$E calib --out "$CAL" --n 4096 || { echo "RESULT: FAIL (calibration)"; exit 1; }

# 12 schemes: name:KV=bits,K=scheme,V=scheme ('+' joins scheme items)
CFG_A=("fp16:"
  "q8tok:KV=8,K=tok,V=tok" "q8head:KV=8,K=head,V=head,CAL=$CAL" "q8tensor:KV=8,K=tensor,V=tensor,CAL=$CAL"
  "q8chan:KV=8,K=chan,V=tok,CAL=$CAL" "q8smooth:KV=8,K=tokchan,V=tok,CAL=$CAL" "q8rot:KV=8,K=tok+rot,V=tok+rot"
  "q4g32:KV=4,K=g32,V=g32" "q4rot:KV=4,K=g32+rot,V=g32+rot" "q4lm:KV=4,K=g32+lm+rot,V=g32+lm+rot"
  "q3g32:KV=3,K=g32,V=g32" "q3rot:KV=3,K=g32+rot,V=g32+rot" "q3lm:KV=3,K=g32+lm+rot,V=g32+lm+rot")
PLAN_A="prose@2048:tf+dump;prose@8192:tf+greedy+qa+speed"
if [[ " $STAGES " == *" A "* ]]; then
  echo; echo "== 2. stage A: ${#CFG_A[@]} configs, $PLAN_A"
  $E run --plan "$PLAN_A" --window 256 --configs "${CFG_A[@]}"
  $E sim --ref "$OUT/dump_fp16_prose2048.bin" --cal "$CAL" --doc prose2048 --configs "${CFG_A[@]}" > "$OUT/sim_prose2048.txt"
  grep " L0 " "$OUT/sim_prose2048.txt"
  rm -f "$OUT"/dump_*.bin
  (cd "$OUT" && mkdir -p A && mv -f ./*.json A/ 2>/dev/null; cp -f sim_prose2048.json A/ 2>/dev/null)
  $E report --dir "$OUT/A" --plan "$PLAN_A" --window 256 --sim-doc prose2048 > /dev/null
  cat "$OUT/A/SUMMARY.md" | head -60
fi
if [[ " $STAGES " == *" B "* ]]; then
  # best of each bit width by mean KL vs fp16 on prose@8192 (stage A)
  BEST=$(python3 - "$OUT/A" "${CFG_A[@]}" <<'EOF'
import json, os, sys
d, cfgs = sys.argv[1], sys.argv[2:]
import math
def kl(p, q, lp, lq):
    qd = dict(map(tuple, q)); qmin = min(l for _, l in q)
    return sum(math.exp(l - lp) * ((l - lp) - (qd.get(i, qmin) - lq)) for i, l in p)
base = json.load(open(os.path.join(d, "fp16.json")))["tasks"]["prose@8192"]["tf"]["steps"]
best = {}
for c in cfgs[1:]:
    name = c.split(":")[0]; bits = c.split("KV=")[1].split(",")[0]
    try: s = json.load(open(os.path.join(d, name + ".json")))["tasks"]["prose@8192"]["tf"]["steps"]
    except Exception: continue
    m = min(len(s), len(base)); v = sum(kl(base[i][3], s[i][3], base[i][2], s[i][2]) for i in range(m)) / m
    if bits not in best or v < best[bits][0]: best[bits] = (v, c)
for b in sorted(best, reverse=True): print(best[b][1])
EOF
)
  echo; echo "== 3. stage B: fp16 + best per bit width: $(echo $BEST | tr '\n' ' ')"
  mapfile -t CFG_B < <(echo "fp16:"; echo "$BEST")
  PLAN_B="prose@$N_B:tf+greedy+qa+speed;code@8192:tf+greedy"
  mkdir -p "$OUT/B"
  python3 "$HERE/kv8_eval.py" --model "$MODEL" --serve "$SERVE" --out "$OUT/B" --dir "$OUT/B" run --plan "$PLAN_B" --window 512 --configs "${CFG_B[@]}"
  python3 "$HERE/kv8_eval.py" --model "$MODEL" --dir "$OUT/B" report --plan "$PLAN_B" --window 512 > /dev/null
  cat "$OUT/B/SUMMARY.md" | head -40
fi
echo; echo "== done $(date -u +%FT%TZ); summaries: $OUT/A/SUMMARY.md $OUT/B/SUMMARY.md"
