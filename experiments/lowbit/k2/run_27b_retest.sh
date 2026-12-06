#!/usr/bin/env bash
# K2: re-test Bonsai-2-27B PTQ1_0 with everything built since K1 (2026-12-06), in one bundled run.
#   1. our no-CUDA engine (PR 21 branch, bonsai_pascal) with the 27B fully in VRAM: load, VRAM, decode tok/s,
#      64 greedy tokens compared with the stock fork's llama-server (-ngl 62) on the same prompt
#   2. the per-kernel GPU profile of one 27B decode token (hetero/stage1/run_profile.sh, prof.h)
#   3. control: the K1 fork build (Pascal PTQ1_0 mat-vec on) llama-bench tg64 at ngl 62, today's thermals
# Run on the laptop from anywhere:  bash run_27b_retest.sh      (about 15-20 min; CHECK=1 adds the slow
# per-layer NumPy check of step 1). No sudo, no installs. Touches only ~/1060-27b (detached worktree of
# claude/project-thread-09vybx) and ~/k2/out. Waits for a free GPU first (the 27B needs nearly all VRAM).
set -uo pipefail
: "${FORCE:=}" "${GPU_WAIT_MAX:=900}"   # gpu_wait.sh (sourced) reads these without defaults
REPO=~/1060
WT=~/1060-27b
M=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf}
STOCK=$(ls -d ~/1060/backends/builds/prism-d7b289683/build/bin ~/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)
K1=$(ls -d ~/1060/backends/builds/prism-d7b289683-k1/build/bin ~/1060/backends/builds/prism-d7b289683-k1/bin 2>/dev/null | head -1)
OUT=~/k2/out/$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
export GGML_NO_BACKTRACE=1
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
[ -f "$M" ] || { log "no 27B model at $M"; exit 1; }

log "worktree $WT at origin/claude/project-thread-09vybx"
git -C "$REPO" fetch -q origin claude/project-thread-09vybx || { log "fetch failed"; exit 1; }
if [ ! -d "$WT" ]; then git -C "$REPO" worktree add -q --detach "$WT" FETCH_HEAD || exit 1
else git -C "$WT" fetch -q origin claude/project-thread-09vybx && git -C "$WT" checkout -q --detach FETCH_HEAD || exit 1; fi
log "engine commit $(git -C "$WT" log -1 --format='%h %s' | cut -c1-90)"
ENG="$WT/experiments/llmasm/bonsai"
. "$ENG/gpu_wait.sh"; gpu_wait
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv,noheader | tee -a "$OUT/run.log"
free -m | tee -a "$OUT/run.log"

log "1. no-CUDA engine, 27B fully on the GPU: 64 greedy tokens, then the stock fork's llama-server ids"
( cd "$ENG" && FORK="$STOCK" NGEN=64 PROMPT="The three most important ideas in computer science are" \
    CHECK= bash run_27b.sh ) > "$OUT/engine.log" 2>&1
log "engine exit $?"
grep -vE "^\s*$" "$OUT/engine.log" | grep -E "model:|prompt:|PTQ1|layers,|uploaded in|arena|decode|peak VRAM|Maximum resident|Elapsed|text:|tok/s|identical|near-tie|MISMATCH|INCOMPLETE|failed|DIE|error|Xid|xid" | tee -a "$OUT/run.log"
cp "$ENG/bonsai27_run.log" "$ENG/llama27_run.json" "$OUT/" 2>/dev/null

if [ -n "${CHECK:-}" ]; then
  log "1b. per-layer check vs the fp32 NumPy reference (slow)"
  ( cd "$ENG" && FORK="$STOCK" CHECK=1 bash run_27b.sh ) > "$OUT/check.log" 2>&1
  log "check exit $?"; tail -25 "$OUT/check.log" | tee -a "$OUT/run.log"
fi

log "2. per-kernel GPU profile of 27B decode tokens"
gpu_wait
MODELS="$M" TOKENS=8 bash "$WT/hetero/stage1/run_profile.sh" > "$OUT/profile.log" 2>&1
log "profile exit $?"
P=$(grep -o 'results in .*' "$OUT/profile.log" | tail -1 | sed 's/results in //')
[ -n "$P" ] && cp -r "$P" "$OUT/profile" && cat "$P/SUMMARY.md" | tee -a "$OUT/run.log"
grep -E "FAIL|DIE|error|Xid" "$OUT/profile.log" | head -5 | tee -a "$OUT/run.log"

log "3. control: K1 fork build, llama-bench tg64 at ngl 62 (Pascal PTQ1_0 path on, then off, then on)"
gpu_wait
for f in 1 0 1; do
  GGML_CUDA_PTQ1_PASCAL=$f "$K1/llama-bench" -m "$M" -ngl 62 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 128 -p 0 -n 64 -r 2 -o md 2>/dev/null \
    | grep -E "tg64" | sed "s/^/path=$f /" | tee -a "$OUT/run.log"
done
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv,noheader | tee -a "$OUT/run.log"
log "done; results in $OUT/run.log"
