#!/bin/bash
# Lossy speedups, bundle 2 (user card 2026-12-12 23:44Z: "Agent mode + 27B context"). ~30 min. All opt-in; agent-mode
# defaults are unchanged (per-32 scales, GEMM trunk from 5 agents). Parts (PARTS, default "agents 27b"):
#   agents (~16-18 min): 9B Q2_0, 8 agent slots (ctx 3072), 2 interleaved rounds, configs:
#            base | pf64 (BONSAI_PF_SCALE=64: per-64 prompt + GEMM-decode scales, as the accepted single-stream default)
#            | gm4 (BONSAI_AGENT_GEMM_MIN=4: GEMM trunk from 4 agents, the 8/16-agent kernel class) | sv64 (BONSAI_SV_SCALE=64:
#            per-64 scales in the 1-4 agent mat-vec passes) | all (pf64 + gm4 + sv64)
#            scenarios: 4 agents decoding, 8 decoding, 8 cold ~2K-token prompts at once (prefill-bound)
#   27b    (~10 min): 27B PTQ1_0 fp16 vs 8-bit KV (q8rot): max context + teacher-forced fidelity at 2K, no checkpoints
# Out: lossy_runs/<UTC>/SUMMARY.md. Run it in ~/1060-lossy.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PARTS=${PARTS:-"agents 27b"}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HERE/lossy_runs/b2-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_lossy2.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts '$PARTS'"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B Q2_0 model at $MODEL)"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
STAGES=()
has() { [[ " $PARTS " == *" $1 "* ]]; }
if has agents; then
  echo; echo "== agents"
  python3 "$HERE/lossy_eval.py" agents --model "$MODEL" --out "$OUT/agents" --rounds ${ROUNDS:-2} --tokens 256 \
    --configs "base:" "pf64:PFS=64" "gm4:BONSAI_AGENT_GEMM_MIN=4" "sv64:SVS=64" "all:PFS=64,BONSAI_AGENT_GEMM_MIN=4,SVS=64"
  STAGES+=("agents:$?")
fi
if has 27b; then
  echo; echo "== 27b"
  PARTS=27b OUT="$OUT" "$HERE/run_lossy1.sh" > "$OUT/27b.log" 2>&1; STAGES+=("27b:$?")
  grep -E "max_ctx|kv cache:" "$OUT/fid27/"*.log 2>/dev/null | head; tail -5 "$OUT/27b.log"
fi
echo; echo "================ SUMMARY ($OUT)"
python3 "$HERE/lossy_eval.py" summary --out "$OUT" --ref base_d0 --extra "$OUT/fid27/SUMMARY.md" > /dev/null
cat "$OUT/SUMMARY.md"; echo "stages: ${STAGES[*]}"
