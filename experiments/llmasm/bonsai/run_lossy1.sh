#!/bin/bash
# Lossy-but-quality-preserving speedups, bundle 1 (thread "Find quality-preserving non-exact speedups", 2026-12-12;
# plan /mnt/project-files/lossy-speedups/plan.md). Every config = the engine's exact defaults + named LOSSY toggles;
# nothing changes a default. ~45-55 min. Parts (PARTS, default "fid tasks speed 27b"):
#   fid    Tier 1, 9B Q2_0 (~18 min): teacher-forced KL / top-1 / PPL (block-bootstrap CI) + greedy divergence vs base on
#          prose@8192 + code@4096 for: pf32 (previous prompt-scale default = an accepted difference, for scale), sv64
#          (BONSAI_SV_SCALE=64: per-64 activation scales on decode / verify mat-vecs), us02/us05/us10 (BONSAI_UPSKIP_T:
#          quality-only gate-threshold up-row mask, reports sparsity), pf4k (per-4096 prompt scales), q8rot (8-bit KV),
#          then stack = sv64 + best passing mask + q8rot. -> GATE.md
#   tasks  Tier 2 (~15 min): GSM8K first 30 + 10 code tasks, greedy, thinking off, MTP on, host-sampled 3-column passes:
#          base and stack (sv64 + best mask + q8rot), each at delta 0 (exact) and lenient acceptance delta 0.3 (base also 1.0)
#   speed  Tier 3 (~7 min): decode tok/s (adaptive MTP) short + after 8K, 2 interleaved rounds: base, sv64, sv64 + q8rot
#   27b    (~10 min): 27B PTQ1_0 8-bit KV (q8rot) vs fp16: max context + teacher-forced fidelity at 2K
# Out: lossy_runs/<UTC>/SUMMARY.md (+ fid/, tasks/, speed/, fid27/). Run it in its own worktree (e.g. ~/1060-lossy).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PARTS=${PARTS:-"fid tasks speed 27b"}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
M27=${M27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
OUT=${OUT:-$HERE/lossy_runs/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_lossy1.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts '$PARTS' 9B $MODEL 27B ${M27:-none}"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B Q2_0 model at $MODEL)"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
LB="$HERE/lowbit"; mkdir -p "$LB"
git -C "$HERE" fetch -q origin claude/project-thread-wjkljw || echo "fetch of the eval scripts failed"
for f in eval_tasks.py run_prompts.py gsm8k-test-first50.jsonl code-tasks-v0.jsonl; do
  git -C "$HERE" show "FETCH_HEAD:experiments/lowbit/$f" > "$LB/$f" || echo "cannot get $f"; done
. "$HERE/gpu_wait.sh"; gpu_wait
LE="python3 $HERE/lossy_eval.py --model $MODEL --mtp $MTP"
Q8="KV=8,K=tok+rot,V=tok+rot"
STAGES=()
has() { [[ " $PARTS " == *" $1 "* ]]; }

if has fid; then
  echo; echo "== fid (Tier 1, 9B)"
  $LE fid --out "$OUT/fid" --window ${W:-768} --plan "${PLAN:-prose@8192:tf+greedy;code@4096:tf}" \
    --configs "base:" "pf32:PFS=32" "sv64:SVS=64" "us02:UPSKIP=0.02" "us05:UPSKIP=0.05" "us10:UPSKIP=0.1" "pf4k:PFS=4096" "q8rot:$Q8" \
    --stack "stack:SVS=64,UPSKIP={T},$Q8"
  STAGES+=("fid:$?")
fi
BEST=$(cat "$OUT/fid/best_upskip.txt" 2>/dev/null | tr -d '[:space:]')
STACK="stack:SVS=64,$Q8${BEST:+,UPSKIP=$BEST}"
echo "stack for tasks: $STACK"

if has tasks; then
  echo; echo "== tasks (Tier 2, lenient acceptance)"
  $LE tasks --out "$OUT/tasks" --lowbit "$LB" --math-limit ${MATHN:-30} --code-limit 10 --max-tokens 384 --deltas 0,0.3,1.0 --configs "base:"
  STAGES+=("tasks_base:$?")
  $LE tasks --out "$OUT/tasks" --lowbit "$LB" --math-limit ${MATHN:-30} --code-limit 10 --max-tokens 384 --deltas 0,0.3 --configs "$STACK"
  STAGES+=("tasks_stack:$?")
fi

if has speed; then
  echo; echo "== speed (Tier 3)"
  $LE speed --out "$OUT/speed" --rounds ${ROUNDS:-2} --long 8000 --tokens 200 --configs "base:" "sv64:SVS=64" "sv64q8:SVS=64,$Q8"
  STAGES+=("speed:$?")
fi

if has 27b; then
  echo; echo "== 27b (8-bit KV: context + fidelity)"
  if [ -f "$M27" ]; then
    # bundle 1 (20261212T2257Z): kv8_eval's default 2 checkpoints left 27B fp16 only 1024 positions -> no checkpoints here
    # bundle 2: pinned embedding allocation failed once after the 9B runs (page cache full) -> one retry after 20 s
    for try in 1 2; do
    BONSAI_NCK=${NCK27:-0} python3 "$HERE/kv8_eval.py" --model "$M27" --serve "$HERE/bonsai_serve" --out "$OUT/fid27" run --plan "prose@2048:tf+greedy" --window 256 \
      --configs "fp16:" "q8rot:$Q8"
    if grep -q '"error"' "$OUT/fid27/fp16.json" 2>/dev/null || [ ! -f "$OUT/fid27/fp16.json" ]; then rc=1; else rc=0; fi
    [ $rc = 0 ] && break; echo "27b try $try failed (engine did not start?)"; rm -f "$OUT/fid27/"*.json; sleep 20
    done
    STAGES+=("27b:$rc")
    python3 "$HERE/kv8_eval.py" --dir "$OUT/fid27" report --plan "prose@2048:tf+greedy" --window 256 > /dev/null
  else echo "no 27B PTQ1_0 GGUF found (set M27=...)"; STAGES+=("27b:skipped"); fi
fi

echo; echo "================ SUMMARY ($OUT)"
$LE summary --out "$OUT" --ref base_d0 --extra "$OUT/fid27/SUMMARY.md" > /dev/null
cat "$OUT/SUMMARY.md"
echo "stages: ${STAGES[*]}"
[[ " ${STAGES[*]} " == *":1 "* || " ${STAGES[*]} " == *":1" ]] && exit 1 || exit 0
