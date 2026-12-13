#!/bin/bash
# Per-32 vs per-64 agent-mode scales on the SAME requests in ONE session (user 2026-12-13 19:46Z: quantify PR 43's
# quality trade-off with split counts and logit gaps). ~30-35 min, GPU to itself, no sudo. For each setting
# (BONSAI_SV_SCALE / BONSAI_PF_SCALE = 32, then 64 = the default since wave 2): agent_split_probe (4 agents vs the
# single-stream engine) and wide_split_probe (8 and 16 agents vs one agent alone). Output ~/wave-runs/scaleab-<UTC>/
# SUMMARY.md with split_table.py tables (picks, both top-2 gaps, largest logit difference, class) and counts.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"; . ./gpu_wait.sh
MD=${MD:-$HOME/1060/models}; M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/wave-runs/scaleab-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"; S="$OUT/SUMMARY.md"; FAILS=0
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "build FAILED"; exit 99; }
{ echo "# Agent scales per-32 vs per-64, same requests ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader; echo; } > "$S"
for sc in 32 64; do
  gpu_wait; BONSAI_SV_SCALE=$sc BONSAI_PF_SCALE=$sc timeout 1500 python3 ./agent_split_probe.py --model "$M9" > "$OUT/probe_$sc.log" 2>&1 || FAILS=$((FAILS + 1))
  gpu_wait; BONSAI_SV_SCALE=$sc BONSAI_PF_SCALE=$sc timeout 1800 python3 ./wide_split_probe.py --model "$M9" > "$OUT/wide_$sc.log" 2>&1 || FAILS=$((FAILS + 1))
done
{ echo "## Summaries"; echo '```'
  for sc in 32 64; do echo "-- per-$sc"; grep -hE "^SPLIT SUMMARY|^STATE|^RESULT|LOSSY" "$OUT/probe_$sc.log" "$OUT/wide_$sc.log"; done; echo '```'; echo
  python3 split_table.py per32="$OUT/probe_32.log,$OUT/wide_32.log" per64="$OUT/probe_64.log,$OUT/wide_64.log"
  echo "(probe = 4 agents vs the single-stream engine, which stays per-32 for Q2_0 prompts' decode path; wide = 8/16 agents vs one agent alone in the same agent engine)"
  echo "(the probes exit 1 whenever any split crosses the 0.1-nat line; gkdu7e itself does, see wave 1 w1-20261213T121523Z)"; } >> "$S"
cat "$S"
