#!/usr/bin/env bash
# E10: E9's hard set (30 MATH-500 L4-5 + 8 hard code tasks, greedy, thinking off, 2048-token cap, ctx 4096) on our
# no-CUDA engine (serve.py + bonsai_serve via the llama_compat llama-server stand-in), so the 27B finishes all 38 items.
#   1. 27B PTQ1_0 fully on the GPU, no MTP (~35-40 min)
#   2. 9B Q2_0 + its PQ2_0-MTP drafter on the same engine (~8 min; SKIP_9B=1 skips)
#   3. e10_compare.py: scores, per item, vs E9 (fork) incl. whether the 27B text matches E9's fork text
# Run on the laptop from anywhere: bash e10_run.sh. Worktree ~/1060-e10 at the integration branch (gkdu7e).
# Memory watchdog as E9: stops the eval if MemAvailable < 300 MiB. Out: ~/e10/out/<UTC>/run.log, last line "done; results in".
set -uo pipefail
: "${FORCE:=}" "${GPU_WAIT_MAX:=1800}"
BR=${BR:-claude/project-thread-gkdu7e}
REPO=~/1060; WT=~/1060-e10; LB=~/1060/models
M27=${M27:-$LB/Ternary-Bonsai-2-27B-PTQ1_0.gguf}
M9=${M9:-$LB/Ternary-Bonsai-2-9B-Q2_0.gguf}; MTP9=${MTP9:-$LB/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUT=~/e10/out/$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
for f in "$M27" "$M9" "$MTP9"; do [ -f "$f" ] || { log "missing $f"; exit 1; }; done
git -C "$REPO" fetch -q origin "$BR" claude/project-thread-wjkljw || { log "fetch failed"; exit 1; }
if [ ! -d "$WT" ]; then git -C "$REPO" worktree add -q --detach "$WT" "origin/$BR" || exit 1
else git -C "$WT" fetch -q origin "$BR" && git -C "$WT" checkout -q --detach FETCH_HEAD || exit 1; fi
# the eval scripts come from the low-bit branch (same files as E9 plus later fixes)
LOWBIT="$OUT/lowbit"; mkdir -p "$LOWBIT"
for f in eval_tasks.py run_prompts.py e10_compare.py math500-l45-int-first30.jsonl code-tasks-hard-v0.jsonl; do
  git -C "$REPO" show "origin/claude/project-thread-wjkljw:experiments/lowbit/$f" > "$LOWBIT/$f" || { log "cannot get $f"; exit 1; }; done
git -C "$REPO" show "origin/claude/project-thread-wjkljw:experiments/lowbit/e9/20261124T134108Z-27b-vs-9b/eval_27b.jsonl" > "$LOWBIT/e9_27b.jsonl"
git -C "$REPO" show "origin/claude/project-thread-wjkljw:experiments/lowbit/e9/20261124T134108Z-27b-vs-9b/eval_9b.jsonl" > "$LOWBIT/e9_9b.jsonl"
ENG="$WT/experiments/llmasm/bonsai"
log "engine $(git -C "$WT" log -1 --format='%h %s' | cut -c1-80); eval scripts $(git -C "$REPO" rev-parse --short origin/claude/project-thread-wjkljw)"
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm || { log "build failed"; exit 1; }
. "$ENG/gpu_wait.sh"; gpu_wait
nvidia-smi --query-gpu=name,memory.used,temperature.gpu,clocks.sm,clocks.mem --format=csv,noheader | tee -a "$OUT/run.log"; free -m | tee -a "$OUT/run.log"
HARD=(--math "$LOWBIT/math500-l45-int-first30.jsonl" --code "$LOWBIT/code-tasks-hard-v0.jsonl" --max-tokens 2048 --ctx 4096)

run_eval() {  # tag, then env assignments for the stand-in; runs eval_tasks with a memory watchdog
  local tag=$1; shift
  ( env "$@" python3 "$LOWBIT/eval_tasks.py" --bin "$ENG/llama_compat" --out "$OUT" "${HARD[@]}" --tag "$tag" \
      --models "$MODEL" > "$OUT/eval_progress_$tag.log" 2>&1 ) & local P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 30
    local avail; avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S) MemAvailable ${avail} MiB swap $(free -m | awk '/Swap:/{print $3}') MiB" >> "$OUT/mem_$tag.log"
    if [ "$avail" -lt 300 ]; then log "WATCHDOG: MemAvailable ${avail} MiB < 300, stopping $tag"; pkill -TERM -P $P; kill $P; fi
  done
  wait $P; local rc=$?
  log "$tag eval exit $rc"; grep -E '^\S+ \{' "$OUT/eval_progress_$tag.log" | tee -a "$OUT/run.log"
}

log "1. 27B PTQ1_0 on our engine, all 38 items"
MODEL=$M27 run_eval 27b BONSAI_MODEL="$M27" BONSAI_MTP=none
if [ -z "${SKIP_9B:-}" ]; then
  gpu_wait
  log "2. 9B Q2_0 + MTP on our engine, all 38 items"
  MODEL=$M9 run_eval 9b BONSAI_MODEL="$M9" BONSAI_MTP="$MTP9"
fi
log "3. comparison"
python3 "$LOWBIT/e10_compare.py" "$OUT" "$LOWBIT" | tee "$OUT/SUMMARY.md" | tee -a "$OUT/run.log"
log "done; results in $OUT/run.log"
