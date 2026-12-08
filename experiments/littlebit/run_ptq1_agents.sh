#!/bin/bash
# Multi-agent execution with the PTQ1_0 repack (user order 2026-12-08: after decode + prompt speed, port multi-agent and
# re-establish the private-state and shared-context benchmarks with PTQ1_0; MTP after). 9B Q2_0 vs 9B PTQ1_0, same engine.
#   build   a detached worktree of this commit MERGED with the shared-context branch (qoga3z: pinned context
#           generations + shared_ctx_bench.py; host-only, merges cleanly), so PR 32 stays free of that work
#   multi   multi_bench, 4 slots x 8K (private state): every agent vs the same prompt alone and vs the one-agent
#           server, lockstep tok/s by width, shared system prompt, two-turn flow; PTQ1_0 alone ids vs Q2_0 alone = INFO
#   scale   scale_bench 8 agents x 8K (private state): crossover mat-vec vs GEMM, ids exact vs alone (uniform kernels),
#           default-policy speed, joins/fairness, VRAM
#   shared  shared_ctx_bench --parts fill,scale: one 64K shared context, 16/12/8 agents (paged pool = free VRAM, so
#           the PTQ1_0 file's ~560 MB saving shows up as pool blocks), exactness of agents 0-3 vs alone, tok/s, TTFT
# Env: M9Q2 / M9P (models), PARTS ("multi scale shared"), FORMATS ("q2 ptq1"), GEN (128), SHARED (65536), OUT. ~50-60 min with all parts.
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
MD=${MD:-$HOME/1060/models}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
PARTS=${PARTS:-multi scale shared}; G=${GEN:-128}; SH=${SHARED:-65536}
OUT=${OUT:-$HOME/littlebit-runs/agents-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
for m in "$M9Q2" "$M9P"; do [ -f "$m" ] || { echo "RESULT: FAIL (missing $m)"; exit 1; }; done
WT=$HOME/ptq1-agents-wt
git -C "$REPO" worktree remove --force "$WT" 2>/dev/null; rm -rf "$WT"
git -C "$REPO" fetch -q origin claude/project-thread-qoga3z || { echo "RESULT: FAIL (fetch qoga3z)"; exit 1; }
QG=$(git -C "$REPO" rev-parse FETCH_HEAD)   # FETCH_HEAD is per worktree: resolve it here, not in $WT
git -C "$REPO" worktree add -q --detach "$WT" HEAD || { echo "RESULT: FAIL (worktree)"; exit 1; }
git -C "$WT" -c user.name=runner -c user.email=runner@localhost merge -q --no-edit "$QG" || { echo "RESULT: FAIL (merge qoga3z)"; exit 1; }
B="$WT/experiments/llmasm/bonsai"
echo "== run_ptq1_agents.sh $(date -u +%FT%TZ) head $(git -C "$REPO" rev-parse --short HEAD) + qoga3z ${QG:0:7} = $(git -C "$WT" rev-parse --short HEAD); parts: $PARTS; out $OUT"
. "$B/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
cd "$B" || exit 1
RC=0
for part in $PARTS; do
  for fm in ${FORMATS:-q2 ptq1}; do
    M=$M9Q2; [ $fm = ptq1 ] && M=$M9P
    L="$OUT/$part-$fm.log"; echo; echo "== $part $fm ($(basename "$M")) $(date -u +%TZ)"
    case $part in
      multi)  timeout 1500 python3 ./multi_bench.py --model "$M" --gen "$G" --ctx 8192 --ids-out "$OUT/alone-$fm.json" > "$L" 2>&1 ;;
      scale)  timeout 1500 python3 ./scale_bench.py --model "$M" --agents 8 --ctx 8192 --gen "$G" > "$L" 2>&1 ;;
      shared) timeout 2400 python3 ./shared_ctx_bench.py --model "$M" --shared "$SH" --parts fill,scale --gen "$G" > "$L" 2>&1 ;;
      *) echo "unknown part $part"; RC=1; continue ;;
    esac
    r=$?; echo "  exit $r: $(grep -E '^RESULT' "$L" | tail -1)"; [ $r = 0 ] || RC=1
  done
done
{
  echo "# PTQ1_0 multi-agent, 9B Q2_0 vs PTQ1_0 ($(date -u +%FT%TZ), $(git -C "$WT" rev-parse --short HEAD))"
  for part in $PARTS; do for fm in q2 ptq1; do
    L="$OUT/$part-$fm.log"; [ -f "$L" ] || continue
    echo; echo "## $part $fm"; echo '```'
    case $part in
      multi)  grep -E "ready in|GPU memory|^== [0-9]|wall .* tok/s|CHECK .*(SPLIT|DIFFERENT)|CHECK alone vs|^== agent runs|^RESULT|Traceback|Error" "$L" | cut -c1-400 | head -60 ;;
      scale)  grep -E "GPU memory|^== [0-9]|wall .* tok/s|CHECK [^,]*:|SPLIT|INFO|^RESULT|Traceback|Error" "$L" | cut -c1-400 | head -60 ;;
      shared) grep -E "^(shared_ctx|engine|  \[agents\]|==|  \{|  FAILED|  .*do not start)|pool|VRAM|Traceback|Error" "$L" | cut -c1-500 | head -50
              sed -n '/^## Shared-context summary/,$p' "$L" ;;
    esac
    echo '```'
  done; done
  if [ -f "$OUT/alone-q2.json" ] && [ -f "$OUT/alone-ptq1.json" ]; then   # fidelity, kept apart from speed (classify with split_ref.py)
    echo; echo "## INFO PTQ1_0 agent-alone ids vs Q2_0 agent-alone ids (different weights' arithmetic: splits expected, not a failure)"
    python3 -c "
import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
for k in sorted(a, key=int):
    s=next((i for i,(x,y) in enumerate(zip(a[k],b[k])) if x!=y), None)
    print(f'  prompt {k}: ' + ('exact' if s is None and len(a[k])==len(b[k]) else f'split at token {s if s is not None else min(len(a[k]),len(b[k]))}'))
" "$OUT/alone-q2.json" "$OUT/alone-ptq1.json"
  fi
} > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC; out $OUT)"
