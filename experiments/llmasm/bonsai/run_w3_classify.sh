#!/bin/bash
# Classify the wave 3 gate's report-only differences (w3-20261215T212212Z: plain9 p0@484 p1@151, ptq9 p0@506 p1@51
# p3@278, plain27 p0@338; every PF_NARROW=0 config identical to gkdu7e). Same tree, same 4 prompts as wave_ab.py, cold
# engines: A = BONSAI_PF_NARROW=0 (= gkdu7e's prompt layout), B = trial default (narrow prompt passes). Each first
# divergent token is classified with the top-64 logits of both engines at the split (near-tie rule of serve_check:
# both top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2), plus the pass layout at the split.
# GPU only, no sudo, ~20-25 min. Out: ~/wave-runs/w3cls-<UTC>/SUMMARY.md.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"; . ./gpu_wait.sh
MD=${MD:-$HOME/1060/models}
OUT=${OUT:-$HOME/wave-runs/w3cls-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"; S="$OUT/SUMMARY.md"
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "build FAILED"; exit 99; }
f() { ls "$MD"/$1 2>/dev/null | grep -viE "$2" | head -1; }
M9=$MD/Ternary-Bonsai-2-9B-Q2_0.gguf; MTP=$(f "*9B*PQ2_0-MTP*" "^$"); P9=$(f "*9B*PTQ1_0*" "mtp"); M27=$(f "*27B*PTQ1_0*" "mtp")
{ echo "# Wave 3 report-only differences: narrow prompt passes vs PF_NARROW=0 ($(date -u +%FT%TZ), $(git rev-parse --short HEAD))"; echo
  echo "models: $(basename "$M9") + $(basename "${MTP:-none}"), $(basename "${P9:-none}"), $(basename "${M27:-none}")"; echo; } > "$S"
run() {  # label model ctx gen extra-env
  local lab=$1 m=$2 ctx=$3 gen=$4 x=$5
  [ -n "$m" ] && [ -f "$m" ] || { echo "SKIP $lab: model missing" >> "$S"; return; }
  gpu_wait
  timeout 2400 python3 engine_identity.py --model "$m" --label "$lab" --prompt-set table --ctx "$ctx" --gen "$gen" --modes G \
    --a-name narrow0 --a-env "BONSAI_PF_NARROW=0${x:+,$x}" --b-name narrow1 --b-env "$x" > "$OUT/$lab.log" 2>&1
  { echo "## $lab"; echo '```'; grep -E "FIRST DIVERGENT|pass config|near-tie|GENUINE|SPLIT SUMMARY|^RESULT|Traceback|Error" "$OUT/$lab.log" | cut -c1-420; echo '```'; echo; } >> "$S"
}
run plain9 "$M9" 8192 160 "${MTP:+BONSAI_MTP=$MTP}"
run ptq9 "$P9" 8192 160 ""
run plain27 "$M27" 2048 96 ""
cat "$S"
