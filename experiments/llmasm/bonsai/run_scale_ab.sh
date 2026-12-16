#!/bin/bash
# Per-32 vs per-64 agent-mode scales on the SAME requests in ONE session, ALTERNATING (user 2026-12-13 19:46Z + 19:51Z:
# paired comparison, separate scaling effects from session variability, top-2 gap distribution of changed decisions).
# ROUNDS=2 (default) runs the order 32 64 64 32 (ABBA, balances clock/thermal drift), ~60-70 min, GPU to itself, no sudo.
# Each run: agent_split_probe (4 agents vs the single-stream engine) and wide_split_probe (8 and 16 agents vs one agent
# alone), BONSAI_SV_SCALE / BONSAI_PF_SCALE = 32 or 64 (64 = the default since wave 2). Same prompts, greedy, fresh
# server per probe. Output ~/wave-runs/scaleab-<UTC>/
# SUMMARY.md with split_table.py tables (picks, both top-2 gaps, largest logit difference, class) and counts.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"; . ./gpu_wait.sh
MD=${MD:-$HOME/1060/models}; M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/wave-runs/scaleab-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"; S="$OUT/SUMMARY.md"; FAILS=0
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "build FAILED"; exit 99; }
{ echo "# Agent scales per-32 vs per-64, same requests ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader; echo; } > "$S"
ROUNDS=${ROUNDS:-2}; ORDER=""; for r in $(seq 1 "$ROUNDS"); do if [ $((r % 2)) = 1 ]; then ORDER="$ORDER 32:$r 64:$r"; else ORDER="$ORDER 64:$r 32:$r"; fi; done
echo "order:$ORDER" >> "$S"
for it in $ORDER; do sc=${it%:*}; r=${it#*:}
  gpu_wait; BONSAI_SV_SCALE=$sc BONSAI_PF_SCALE=$sc timeout 1500 python3 ./agent_split_probe.py --model "$M9" > "$OUT/probe_${sc}_r$r.log" 2>&1
  gpu_wait; BONSAI_SV_SCALE=$sc BONSAI_PF_SCALE=$sc timeout 1800 python3 ./wide_split_probe.py --model "$M9" > "$OUT/wide_${sc}_r$r.log" 2>&1
done
L32=$(ls "$OUT"/*_32_r*.log | paste -sd,); L64=$(ls "$OUT"/*_64_r*.log | paste -sd,)
{ echo "## Summaries"; echo '```'
  for f in "$OUT"/probe_*.log "$OUT"/wide_*.log; do echo "-- $(basename "$f")"; grep -hE "^SPLIT SUMMARY|^STATE|^RESULT|LOSSY|Traceback|Error" "$f"; done; echo '```'; echo
  python3 split_table.py per32="$L32" per64="$L64"
  echo "(probe = 4 agents vs the single-stream engine, which stays per-32 for Q2_0 prompts' decode path; wide = 8/16 agents vs one agent alone in the same agent engine)"
  echo "(the probes exit 1 whenever any split crosses the 0.1-nat line; gkdu7e itself does, see wave 1 w1-20261213T121523Z)"; } >> "$S"
grep -L "^RESULT" "$OUT"/*.log | sed "s/^/NO RESULT LINE (probe crashed?): /" >> "$S"
cat "$S"
