#!/bin/bash
# Exact column-reuse kernels in agent mode (ternary lab thread, user card 2026-12-08 19:28Z): 9B PTQ1_0 only,
# default agent passes (BONSAI_AGENT_PTQ1_PAIRS=0: widths 3-4 and 5-8 on the T <= 8 GEMM k_ptq1g8w4) vs
# BONSAI_AGENT_PTQ1_RS=1 (k_ptq1ra3 / ra4 for 3-4 agents, k_ptq1ra8 for 5-8: activation chunk staged once in shared
# memory for all columns, one row per lane, per column bit-identical to k_ptq1d_r8 alone; no weight copy).
#   multi   multi_bench 4 slots x 8K: every agent vs the same prompt alone (exact / split), lockstep tok/s by width
#   scale   scale_bench 8 agents x 8K: ids exact vs alone, mat-vec vs GEMM crossover, default-policy speed
# Env: M9P, PARTS ("multi scale"), CONFIGS ("base rs"), GEN (128), OUT. ~40-50 min.
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
MD=${MD:-$HOME/1060/models}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
PARTS=${PARTS:-multi scale}; G=${GEN:-128}; SH=${SHARED:-65536}
OUT=${OUT:-$HOME/littlebit-runs/agentsrs-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
for m in "$M9P"; do [ -f "$m" ] || { echo "RESULT: FAIL (missing $m)"; exit 1; }; done
WT=$HOME/ptq1-agents-wt
git -C "$REPO" worktree remove --force "$WT" 2>/dev/null; rm -rf "$WT"
git -C "$REPO" fetch -q origin claude/project-thread-qoga3z || { echo "RESULT: FAIL (fetch qoga3z)"; exit 1; }
QG=$(git -C "$REPO" rev-parse FETCH_HEAD)   # FETCH_HEAD is per worktree: resolve it here, not in $WT
git -C "$REPO" worktree add -q --detach "$WT" HEAD || { echo "RESULT: FAIL (worktree)"; exit 1; }
git -C "$WT" -c user.name=runner -c user.email=runner@localhost merge -q --no-edit "$QG" || { echo "RESULT: FAIL (merge qoga3z)"; exit 1; }
B="$WT/experiments/llmasm/bonsai"
echo "== run_ptq1_rs_agents.sh $(date -u +%FT%TZ) head $(git -C "$REPO" rev-parse --short HEAD) + qoga3z ${QG:0:7} = $(git -C "$WT" rev-parse --short HEAD); parts: $PARTS; out $OUT"
. "$B/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
cd "$B" || exit 1
RC=0
for part in $PARTS; do
  for fm in ${CONFIGS:-base rs}; do
    M=$M9P; export BONSAI_AGENT_PTQ1_RS=0; [ $fm = rs ] && export BONSAI_AGENT_PTQ1_RS=1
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
  echo "# PTQ1_0 agents, default (GEMM 3-8 columns) vs BONSAI_AGENT_PTQ1_RS=1 (exact k_ptq1ra*) ($(date -u +%FT%TZ), $(git -C "$WT" rev-parse --short HEAD))"
  for part in $PARTS; do for fm in ${CONFIGS:-base rs}; do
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
  if [ -f "$OUT/alone-base.json" ] && [ -f "$OUT/alone-rs.json" ]; then   # the alone runs use width 1 in both configs: must match
    echo; echo "## CHECK agent-alone ids, base vs rs (same kernels at width 1: expected exact)"
    cmp -s "$OUT/alone-base.json" "$OUT/alone-rs.json" && echo "  exact" || echo "  DIFFERENT"
  fi
} > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC; out $OUT)"
