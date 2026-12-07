#!/bin/bash
# Autotune bonsai_serve for this GPU + model (autotune.py; AUTOTUNE.md). Builds the engine, waits for a free GPU,
# runs the tuner, prints the report. QUICK=1 (default) ~15 min for 9B; QUICK=0 is the full search (~45-60 min, ask first).
#   MODEL, MTP (9B Q2_0 + PQ2_0-MTP by default), EXTRA="--knobs ... --ctx N ..." passed to autotune.py
# The profile lands in ~/.local/share/bonsai/profiles/ (shared by every checkout on this machine) and serve.py
# picks it up at start; the run directory autotune_runs/<time>/ keeps the log, trials.jsonl, report.md, profile.json.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
QUICK=${QUICK:-1}
for f in "$MODEL" ${MTP:+"$MTP"}; do [ -f "$f" ] || { echo "FAIL missing $f"; exit 1; }; done
. "$HERE/gpu_wait.sh"; gpu_wait
[ -n "$NIGHT" ] || gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "FAIL build bonsai_serve"; exit 1; }
OUT="$HERE/autotune_runs/$(date -u +%Y%m%dT%H%MZ)"
python3 "$HERE/autotune.py" --model "$MODEL" ${MTP:+--mtp "$MTP"} $([ "$QUICK" = 1 ] && echo --quick) --out "$OUT" $EXTRA
RC=$?
journalctl -k --since "-2h" --no-pager 2>/dev/null | grep -i xid | tail -3
echo; echo "===== REPORT (paste back from here) ====="
cat "$OUT/report.md" 2>/dev/null
echo; echo "RESULT: $([ $RC = 0 ] && echo DONE || echo "FAIL (exit $RC)")   log: $OUT/autotune.log"
exit $RC
