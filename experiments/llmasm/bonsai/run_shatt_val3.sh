#!/bin/bash
# Shared-tile attention: copy-on-write under real sharing + two independent sharing groups (user 2026-12-13 18:28Z;
# implementation frozen: harness + two read-only engine commands, no kernel or cubin change).
#   shatt_stress.py --parts stress --stress cow,groups, SHATT=1 then 0; ids on vs off compared.
#   MODEL  OUT=dir  STRESS=cow (one scenario only).  GPU only, no sudo. Estimated ~20 min. Output: $OUT/SUMMARY.md. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/shatt-runs/val3-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
cd "$HERE"
. ./gpu_wait.sh
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "FAIL: build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# Shared-tile attention validation 3: copy-on-write + two groups ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"
for on in 1 0; do
  echo "== stress cow,groups SHATT=$on =="; gpu_wait
  BONSAI_AGENT_SHATT=$on timeout 3600 python3 ./shatt_stress.py --model "$MODEL" --parts stress --stress "${STRESS:-cow,groups}" \
      --dump-ids "$OUT/ids_shatt$on.json" > "$OUT/stress_shatt$on.log" 2>&1 || fail "stress SHATT=$on exit $?"
  { echo; echo "## SHATT=$on"; echo '```'; grep -E "^== |^  \{|RESULT|config:|paged K/V:|Traceback|Error" "$OUT/stress_shatt$on.log" | cut -c1-1200; echo '```'; } >> "$S"
done
{ echo; echo "## ids, SHATT=1 vs 0"; echo '```'
  python3 - "$OUT/ids_shatt1.json" "$OUT/ids_shatt0.json" <<'PY' 2>&1 || fail "ids on vs off"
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
grep -h "RESULT: PARTIAL" "$OUT"/*.log > /dev/null && fail "a run reported PARTIAL"
echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
