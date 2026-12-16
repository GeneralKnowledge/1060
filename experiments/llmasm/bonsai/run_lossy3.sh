#!/bin/bash
# Lossy speedups, bundle 3 (user card 2026-12-13 07:12Z: "Test sv64+pf64 with a quality check"). ~30 min, opt-in only.
#   27b        (first, before the 9B fills the page cache; ~10 min): 27B PTQ1_0 fp16 vs 8-bit KV, max context + fidelity at 2K
#   agents     (~7 min): 8 slots, base vs sp (BONSAI_SV_SCALE=64 + BONSAI_PF_SCALE=64), 2 interleaved rounds
#   agenttasks (~10 min): GSM8K first 50 + 10 code tasks answered 4 at a time by lockstep agents, greedy, thinking off:
#              base | sp | gm4 (GEMM trunk from 4 agents: an accepted kernel-class change, as the flip-noise reference)
# Out: lossy_runs/b3-<UTC>/SUMMARY.md. Run it in ~/1060-lossy.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PARTS=${PARTS:-"27b agents agenttasks"}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HERE/lossy_runs/b3-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_lossy3.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts '$PARTS'"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B Q2_0 model at $MODEL)"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
LB="$HERE/lowbit"; mkdir -p "$LB"
git -C "$HERE" fetch -q origin claude/project-thread-wjkljw || echo "fetch of the eval scripts failed"
for f in eval_tasks.py run_prompts.py gsm8k-test-first50.jsonl code-tasks-v0.jsonl; do
  git -C "$HERE" show "FETCH_HEAD:experiments/lowbit/$f" > "$LB/$f" || echo "cannot get $f"; done
. "$HERE/gpu_wait.sh"; gpu_wait
STAGES=()
has() { [[ " $PARTS " == *" $1 "* ]]; }
SP="sp:SVS=64,PFS=64"
if has 27b; then
  echo; echo "== 27b"
  PARTS=27b OUT="$OUT" "$HERE/run_lossy1.sh" > "$OUT/27b.log" 2>&1; STAGES+=("27b:$?")
  tail -4 "$OUT/27b.log"
fi
if has agents; then
  echo; echo "== agents (speed)"
  python3 "$HERE/lossy_eval.py" agents --model "$MODEL" --out "$OUT/agents" --rounds ${ROUNDS:-2} --tokens 256 --configs "base:" "$SP"
  STAGES+=("agents:$?")
fi
if has agenttasks; then
  echo; echo "== agenttasks (quality on the agent path)"
  python3 "$HERE/lossy_eval.py" agenttasks --model "$MODEL" --out "$OUT/agenttasks" --lowbit "$LB" --math-limit 50 --code-limit 10 \
    --max-tokens 384 --agent-ctx 2048 --configs "base:" "$SP" "gm4:BONSAI_AGENT_GEMM_MIN=4"
  STAGES+=("agenttasks:$?")
fi
echo; echo "================ SUMMARY ($OUT)"
python3 "$HERE/lossy_eval.py" summary --out "$OUT" --ref base_d0 --extra "$OUT/fid27/SUMMARY.md" > /dev/null
cat "$OUT/SUMMARY.md"; echo "stages: ${STAGES[*]}"
