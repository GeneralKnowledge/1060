#!/bin/bash
# Stage 1: where does the 1060 wait? Per-kernel GPU timeline of one decode token on the PR 21
# no-CUDA engine (experiments/llmasm/bonsai/prof.h), for each model in MODELS.
# Writes hetero/results/stage1/<UTC>/<model>.profile.json + .log, with nvidia-smi samples.
# Read-only on the machine: no sudo, no clock/power changes. ~1 min per model (mostly weight upload).
#   MODELS="path.gguf ..."  (default: Bonsai 4B and 9B Q2_0)   TOKENS=8 profiled tokens   FORCE=1 ignore busy GPU
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
M=$HOME/1060/models
MODELS=${MODELS:-"$M/Ternary-Bonsai-2-4B-Q2_0.gguf $M/Ternary-Bonsai-2-9B-Q2_0.gguf"}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$OUT"
if { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f '(^|/)(bonsai_pascal|q2_bench|qwen3_pascal|ptq1_bench[0-9]*|tprobe|test-backend-ops|llama-server|llama-bench|llama-cli|llama-perplexity|llama-completion)( |$)' >/dev/null; } && [ -z "${FORCE:-}" ]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  echo "GPU busy (see above); rerun with FORCE=1 if that is fine"; exit 1; fi
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
TOKS="760,6511,314,9338,369"   # "The capital of France is" (Qwen3.5 tokenizer, as run_bonsai.sh)
for MODEL in $MODELS; do
  [ -f "$MODEL" ] || { echo "missing $MODEL"; continue; }
  NAME=$(basename "$MODEL" .gguf)
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,pcie.link.gen.current,clocks_event_reasons.active \
    --format=csv,noheader -lms 250 > "$OUT/$NAME.smi.csv" 2>/dev/null & SMI=$!
  START=$(date +%s)
  BONSAI_PROFILE="$OUT/$NAME.profile.json" BONSAI_PROFILE_TOKENS=${TOKENS:-8} timeout 600 \
    "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$TOKS" 128 1024 2>&1 | tr "\r" "\n" | tee "$OUT/$NAME.log" | grep -E 'uploaded|pushbuffer|profile|FAIL|DIE|error'
  kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
  journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5
done
python3 "$HERE/summarize_profile.py" "$OUT"/*.profile.json | tee "$OUT/SUMMARY.md"
echo "results in $OUT"
