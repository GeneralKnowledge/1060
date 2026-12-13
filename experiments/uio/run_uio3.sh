#!/bin/bash
# UIO bundle 3: four-arm reuse test (user review 2026-12-13 21:17Z), Bonsai-9B, ~55-65 min.
# Arms, one engine per STA setting, same prompts:
#   C       FOLLOW (today's path without either optimisation: the server's K hint only)
#   D       shared prefill (ASPF 1)
#   C+STA   STA only (BONSAI_AGENT_SHATT=1)
#   D+STA   shared prefill + STA
# Long shared prefix: 6,000-token document (~6.3K-token prompts), 128 generated tokens, ctx 8192, paged K/V.
# W1 flat at 4 / 8 / 16 agents; W2 nested (4 documents) at 8 / 16 agents. Every agent's ids vs its solo run.
# Out: ~/uio-runs/reuse-<UTC>/run.log ; prints every run's summary table.
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=~/uio-runs/reuse-$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
echo "== run_uio3.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
( set -o pipefail
  [ -f "$MODEL" ] || { echo "missing $MODEL"; exit 13; }
  . "$B/gpu_wait.sh"; gpu_wait
  gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || exit 14
  run() { echo "== reuse: $1 agents, $2"; timeout 3000 python3 "$B/spf_bench.py" --model "$MODEL" --agents $1 --ctx 8192 --gen 128 --doc 6000 \
            --parts "$2" --arms "C D" --shatt --refs "$OUT/refs.json"; }
  run 4 W1 && run 8 W1 && run 16 W1 && run 8 W2 && run 16 W2
) > "$OUT/run.log" 2>&1
r=$?
awk '/^== reuse/ || /^  CHECK/ {print; next} /^== summary/ {s=1} s {print} /^RESULT/ {s=0}' "$OUT/run.log"
grep -E "Traceback|SystemExit|FAIL" "$OUT/run.log" | head -5
echo "UIO3 DONE rc $r"
exit $r
