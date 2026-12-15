#!/bin/bash
# Shared-tile attention, paper §5c next steps 1-3 (user 2026-12-13 07:40Z: close the fingerprint gap, planner
# stress tests with runtime checks, then the divergence sweep; implementation frozen, no kernel or cubin change).
#   1  64K, all 16 agents x 512 tokens vs their own solo runs, state fingerprints taken by the engine at each
#      agent's completion (AHASHDONE), SHATT=1 then 0, ids + states compared agent by agent.        (~50 min)
#   2  shatt_stress.py stress (recycle / inject / gens / replace / position / midsplit), SHATT=1 then 0. (~25 min)
#   3  shatt_stress.py diverge: 16 agents, 16K shared, private history 64/256/1024/2048, SHATT=1 then 0;
#      useful reuse = K/V not re-read / required; ids on vs off compared.                           (~10 min)
#   MODEL  OUT=dir  SKIP1=1 SKIP2=1 SKIP3=1
# GPU only, no sudo. Estimated ~1.5 h. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/shatt-runs/val2-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Shared-tile attention validation 2 ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
sect() { { echo; echo "## $1"; echo '```'; grep -E "$2" "$3" | cut -c1-900; echo '```'; } >> "$S"; }
if [ -z "${SKIP1:-}" ]; then
  for on in 1 0; do
    echo "== 1. equiv 64K SHATT=$on =="; gpu_wait
    BONSAI_AGENT_SHATT=$on timeout 5400 python3 ./shared_ctx_bench.py --model "$MODEL" --shared 65536 --parts fill,equiv \
        --equiv-widths 16 --dump-ids "$OUT/ids_eq_shatt$on.json" > "$OUT/eq_shatt$on.log" 2>&1 || fail "equiv SHATT=$on exit $?"
    sect "1. 64K equiv 16 x 512, SHATT=$on" "^== |\{.exp.|RESULT|SHATT|^    agent |prefix fingerprint" "$OUT/eq_shatt$on.log"
  done
  { echo; echo "### 1. ids + states, SHATT=1 vs 0"; echo '```'
    python3 ./compare_shatt_ids.py "$OUT/ids_eq_shatt1.json" "$OUT/ids_eq_shatt0.json" 2>&1 || fail "equiv on vs off"
    echo '```'; } >> "$S"
fi
for step in 2 3; do
  v=SKIP$step; [ -n "${!v:-}" ] && continue
  part=$([ $step = 2 ] && echo stress || echo diverge)
  for on in 1 0; do
    echo "== $step. $part SHATT=$on =="; gpu_wait
    BONSAI_AGENT_SHATT=$on timeout 3600 python3 ./shatt_stress.py --model "$MODEL" --parts $part \
        --dump-ids "$OUT/ids_${part}_shatt$on.json" > "$OUT/${part}_shatt$on.log" 2>&1 || fail "$part SHATT=$on exit $?"
    sect "$step. $part, SHATT=$on" "^== |^  \{|RESULT|config:|paged K/V:|Traceback|Error" "$OUT/${part}_shatt$on.log"
  done
  { echo; echo "### $step. $part ids, SHATT=1 vs 0"; echo '```'
    python3 - "$OUT/ids_${part}_shatt1.json" "$OUT/ids_${part}_shatt0.json" <<'PY' 2>&1 || fail "$part ids on vs off"
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
tot = same = 0
for k in a:
    if k == "shatt" or k not in b:
        continue
    for sub in a[k]:
        x, y = a[k][sub], b[k].get(sub, {})
        for ag in x:
            tot += 1; same += x[ag] == y.get(ag)
print(f"COMPARE {same}/{tot} agent sequences identical (on vs off)")
sys.exit(0 if tot and same == tot else 1)
PY
    echo '```'; } >> "$S"
done
grep -h "RESULT: PARTIAL" "$OUT"/*.log > /dev/null && fail "a run reported PARTIAL"
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
