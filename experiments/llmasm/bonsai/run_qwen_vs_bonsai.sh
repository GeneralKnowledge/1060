#!/usr/bin/env bash
# E11: stock Qwen3.5-9B (unsloth Q4_K_M, fully on the GPU) on STOCK llama.cpp vs Bonsai-2-9B (Q2_0) on our no-CUDA
# engine. One bundled laptop run; no sudo. Downloads the Qwen GGUF (~5.7 GB) on first use only.
#
#   0. Qwen GGUF: download if missing (wget -c), sha256, fit check (-ngl 99, ctx 4096, must serve one request).
#      If Q4_K_M does not fit, falls back to IQ4_XS (one more ~5.2 GB download) and says so.
#   speed  table_bench.py (same client-side measure for every server; 3 interleaved rounds, order rotated):
#            qwen-stock  stock llama-server  -ngl 99 -fa on -np 1, Qwen Q4_K_M
#            ours-plain  serve.py, no MTP, --profile off (one token per pass: the like-for-like engine number)
#            ours-mtp    serve.py with the PQ2_0-MTP drafter, tuned profile (the daily setup)
#          decode: 4 chat prompts, greedy, thinking off, 256 tokens; TTFT: fresh ~256 and ~3000-token prompts.
#          Plus llama-bench tg128 / pp512 for Qwen (llama.cpp's own number, no HTTP).
#   easy   eval_tasks.py: GSM8K first 50 + 10 code tasks, greedy, thinking off, 512-token cap, ctx 4096 (E2/E3/E8 set)
#   hard   eval_tasks.py: 30 MATH-500 L4-5 + 8 hard code tasks, 2048-token cap, ctx 4096 (E9/E10 set)
#   Both quality parts run both models with the same prompts, sampling and caps; Bonsai runs through the
#   llama_compat stand-in exactly as in E10 (Q2_0 + MTP; MTP output = plain on our engine).
#   report qwen_vs_bonsai.py: speed table + per item: Qwen right / Bonsai wrong, and the reverse (cap hits marked).
#
# Estimated ~60-70 min (speed ~12, easy ~15, hard ~35; Qwen decodes at ~25 tok/s). PARTS="speed easy" = ~30 min.
# Env: PARTS ("speed easy hard"), ROUNDS (3), QUANT (Q4_K_M), STOCK (dir with stock llama-server), FORCE, GPU_WAIT_MAX.
# Run on the laptop from anywhere: bash run_qwen_vs_bonsai.sh. Worktree ~/1060-e11 at this branch.
# Out: ~/e11/out/<UTC>/run.log and SUMMARY.md; last line "RESULT: ...".
set -uo pipefail
: "${FORCE:=}" "${GPU_WAIT_MAX:=1800}"
PARTS=${PARTS:-"speed easy hard"}; ROUNDS=${ROUNDS:-3}; QUANT=${QUANT:-Q4_K_M}
BR=${BR:-claude/project-thread-6va9v4}
REPO=~/1060; WT=~/1060-e11; LB=~/1060/models
M9=${M9:-$LB/Ternary-Bonsai-2-9B-Q2_0.gguf}; MTP9=${MTP9:-$LB/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
STOCK=${STOCK:-$REPO/backends/builds/d2db58ba90808f32/build/bin}
OUT=~/e11/out/$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"; J="$OUT/speed.jsonl"
START=$(date +%s)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
FAILS=0
for f in "$M9" "$MTP9" "$STOCK/llama-server" "$STOCK/llama-bench"; do [ -e "$f" ] || { log "missing $f"; echo "RESULT: FAIL" | tee -a "$OUT/run.log"; exit 1; }; done

git -C "$REPO" fetch -q origin "$BR" claude/project-thread-wjkljw || { log "fetch failed"; exit 1; }
if [ ! -d "$WT" ]; then git -C "$REPO" worktree add -q --detach "$WT" "origin/$BR" || exit 1
else git -C "$WT" fetch -q origin "$BR" && git -C "$WT" checkout -q --detach FETCH_HEAD || exit 1; fi
ENG="$WT/experiments/llmasm/bonsai"
LOWBIT="$OUT/lowbit"; mkdir -p "$LOWBIT"   # eval scripts + task sets from the low-bit branch (as E10)
for f in eval_tasks.py run_prompts.py gsm8k-test-first50.jsonl code-tasks-v0.jsonl math500-l45-int-first30.jsonl code-tasks-hard-v0.jsonl; do
  git -C "$REPO" show "origin/claude/project-thread-wjkljw:experiments/lowbit/$f" > "$LOWBIT/$f" || { log "cannot get $f"; exit 1; }; done
log "engine $(git -C "$WT" log -1 --format='%h %s' | cut -c1-80); eval scripts $(git -C "$REPO" rev-parse --short origin/claude/project-thread-wjkljw)"
log "stock llama.cpp: $("$STOCK/llama-server" --version 2>&1 | grep -i version | head -1)"
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm || { log "build failed"; exit 1; }
. "$ENG/gpu_wait.sh"; gpu_wait
nvidia-smi --query-gpu=name,driver_version,memory.used,temperature.gpu,power.limit --format=csv,noheader | tee -a "$OUT/run.log"
free -m | tee -a "$OUT/run.log"; df -h "$LB" | tail -1 | tee -a "$OUT/run.log"

PORT=8121; URL=http://127.0.0.1:$PORT; SP=
stop() {
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() { for i in $(seq 1 1200); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

# ---- 0. the Qwen model: download, hash, fit check
QW=""
for q in $QUANT IQ4_XS; do
  f="$LB/Qwen3.5-9B-$q.gguf"
  if [ ! -s "$f" ]; then
    log "downloading unsloth/Qwen3.5-9B-GGUF $q"
    wget -q -c -O "$f.part" "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-$q.gguf" && mv "$f.part" "$f" \
      || { log "download of $q failed"; continue; }
  fi
  log "$(stat -c '%n %s bytes' "$f"); sha256 $(sha256sum "$f" | cut -c1-16)"
  stop; gpu_wait >/dev/null
  GGML_NO_BACKTRACE=1 "$STOCK/llama-server" -m "$f" -ngl 99 -fa on -np 1 -c 4096 --jinja --host 127.0.0.1 --port $PORT > "$OUT/fit_$q.log" 2>&1 & SP=$!
  if up && curl -sf $URL/v1/chat/completions -H 'Content-Type: application/json' \
       -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' >/dev/null; then
    off=$(grep -oE 'offloaded [0-9]+/[0-9]+ layers' "$OUT/fit_$q.log" | tail -1)
    log "fit $q: OK, ${off:-offload line not found}, VRAM used $(vram) MiB of 6144"
    grep -E 'CUDA0 (model|KV|compute) buffer size' "$OUT/fit_$q.log" | sed 's/^/   /' | tee -a "$OUT/run.log"
    QW=$f; QN=$q; stop; break
  fi
  log "fit $q: FAILED at -ngl 99 ctx 4096:"; grep -iE 'error|out of memory|failed' "$OUT/fit_$q.log" | head -5 | tee -a "$OUT/run.log"; stop
done
[ -z "$QW" ] && { log "no Qwen quant fits"; echo "RESULT: FAIL (Qwen does not fit)" | tee -a "$OUT/run.log"; exit 1; }
echo "$QN" > "$OUT/qwen_quant.txt"

start() {   # start <cfg>
  local cfg=$1 lg="$OUT/server_$1_$(date +%H%M%S).log"
  stop; gpu_wait >/dev/null
  case $cfg in
    qwen-stock) GGML_NO_BACKTRACE=1 "$STOCK/llama-server" -m "$QW" -ngl 99 -fa on -np 1 -c 4096 --jinja --host 127.0.0.1 --port $PORT > "$lg" 2>&1 & SP=$! ;;
    ours-plain) python3 "$ENG/serve.py" --model "$M9" --profile off --ctx 4096 --port $PORT > "$lg" 2>&1 & SP=$! ;;
    ours-mtp)   python3 "$ENG/serve.py" --model "$M9" --mtp "$MTP9" --ctx 4096 --port $PORT > "$lg" 2>&1 & SP=$! ;;
  esac
  local t0=$(date +%s.%N)
  if up; then log "$cfg up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s, VRAM $(vram) MiB"; return 0; fi
  log "FAIL $cfg did not start:"; tail -8 "$lg" | tee -a "$OUT/run.log"; stop; return 1
}

# ---- speed
if [[ " $PARTS " == *" speed "* ]]; then
  log "speed: llama-bench tg128/pp512 (Qwen $QN, stock)"
  stop; gpu_wait >/dev/null
  "$STOCK/llama-bench" -m "$QW" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o md 2>/dev/null | tee "$OUT/llama_bench_qwen.md" | tee -a "$OUT/run.log" || FAILS=$((FAILS + 1))
  C=(qwen-stock ours-plain ours-mtp); N=${#C[@]}
  for r in $(seq 1 $ROUNDS); do
    log "speed round $r of $ROUNDS"
    for k in $(seq 0 $((N - 1))); do
      cfg=${C[$(( (k + r - 1) % N ))]}
      start $cfg || { FAILS=$((FAILS + 1)); continue; }
      python3 "$ENG/table_bench.py" decode --url $URL --label $cfg --round $r --gen 256 --out "$J" >> "$OUT/run.log" 2>&1 || FAILS=$((FAILS + 1))
      for t in 256 3000; do
        python3 "$ENG/table_bench.py" ttft --url $URL --label $cfg --round $r --tokens $t --reps 2 --model "$M9" --out "$J" >> "$OUT/run.log" 2>&1 || FAILS=$((FAILS + 1))
      done
    done
  done
  stop
  python3 "$ENG/table_bench.py" report "$J" > "$OUT/SPEED.md"; cat "$OUT/SPEED.md" >> "$OUT/run.log"
fi

# ---- quality: one eval per model and set, with the E9/E10 memory watchdog
run_eval() {  # tag model bin [env...]
  local tag=$1 model=$2 bin=$3; shift 3
  stop; gpu_wait >/dev/null
  ( env "$@" python3 "$LOWBIT/eval_tasks.py" --bin "$bin" --out "$OUT" "${SET[@]}" --tag "$tag" --models "$model" \
      > "$OUT/eval_progress_$tag.log" 2>&1 ) & local P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 20
    local avail; avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S) MemAvailable ${avail} MiB" >> "$OUT/mem_$tag.log"
    [ "$avail" -lt 800 ] && { ps -eo rss=,comm= --sort=-rss | head -6 | awk '{printf "   %6d MiB %s\n", $1/1024, $2}'; grep -E '^(Cached|Shmem|Mlocked|AnonPages):' /proc/meminfo; } >> "$OUT/mem_$tag.log"
    if [ "$avail" -lt 300 ]; then log "WATCHDOG: MemAvailable ${avail} MiB < 300, stopping $tag"; pkill -TERM -P $P; kill $P; fi
  done
  wait $P; local rc=$?
  [ $rc = 0 ] || FAILS=$((FAILS + 1))
  log "$tag exit $rc: $(grep -E '^\S+ \{' "$OUT/eval_progress_$tag.log" | tail -1)"
}
for part in easy hard; do
  [[ " $PARTS " == *" $part "* ]] || continue
  if [ $part = easy ]; then SET=(--math "$LOWBIT/gsm8k-test-first50.jsonl" --code "$LOWBIT/code-tasks-v0.jsonl" --max-tokens 512 --ctx 4096)
  else SET=(--math "$LOWBIT/math500-l45-int-first30.jsonl" --code "$LOWBIT/code-tasks-hard-v0.jsonl" --max-tokens 2048 --ctx 4096); fi
  log "$part set: Qwen $QN on stock llama.cpp"
  run_eval ${part}_qwen "$QW" "$STOCK"
  log "$part set: Bonsai 9B Q2_0 + MTP on our engine"
  run_eval ${part}_bonsai "$M9" "$ENG/llama_compat" BONSAI_MODEL="$M9" BONSAI_MTP="$MTP9"
done
stop

python3 "$ENG/qwen_vs_bonsai.py" "$OUT" > "$OUT/SUMMARY.md" || FAILS=$((FAILS + 1))
cat "$OUT/SUMMARY.md" | tee -a "$OUT/run.log"
log "done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; results in $OUT"
[ $FAILS = 0 ] && echo "RESULT: PASS" | tee -a "$OUT/run.log" || echo "RESULT: PARTIAL ($FAILS failed steps)" | tee -a "$OUT/run.log"
