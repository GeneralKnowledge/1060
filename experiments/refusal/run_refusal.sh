#!/usr/bin/env bash
# Phase 1 laptop run: base Bonsai-2-9B vs existing refusal-ablation LoRAs, three separate measures
# (unnecessary refusals, GSM8K/code, harmful handling). The model file is never modified: the adapters
# are applied per request by llama-server, scale 0 = the original model.
#
#   experiments/refusal/run_refusal.sh
#
# Env: LLAMA_BIN (dir with llama-server; default: newest PrismML fork build under backends/builds),
#      MODEL (default: models/Ternary-Bonsai-2-9B-Q2_0.gguf, else PQ2_0 / PTQ1_0),
#      SETS (default "xstest_safe orbench_hard"; add xstest_unsafe harmbench for the harmful sets),
#      ARMS (default below), NP (parallel slots, default 4), FULL=1 (bigger pools), CACHE (downloads),
#      POOL=dev DEV_SAMPLE=N NO_TASKS=1 (label the dev pool for phase 2),
#      ALT_MODELS ("name=path.gguf ...": other models, run by arms 'label=@name'),
#      FROZEN (frozen ids/sha file for the pool; default frozen_eval_v1.json, eval2: frozen_eval_v2.json),
#      smoke-test knobs LIMIT, MATH_LIMIT, CODE_LIMIT, MAX_TOKENS, TASK_TOKENS, SERVER_ARGS, JUDGE_ARGS.
# Downloads on first use (~650 MB, pinned by sha256): two LoRAs (~5 MB) and the 0.6B refusal judge.
# Replies, including replies to harmful prompts, go to ~/refusal-private/<run> only; the repo gets
# labels and counts (runs/<run>/). PRIVATE=<old private dir> resumes: arms with complete replies are reused. Quick pools, default sets: ~30-35 min for the 3 default arms on the GTX 1060.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$HERE/runs/$TS${RUN_TAG:+-$RUN_TAG}"
PRIV="${PRIVATE:-$HOME/refusal-private/$TS}"
CACHE="${CACHE:-$HOME/refusal-cache}"
NP="${NP:-4}"
mkdir -p "$OUT" "$PRIV" "$CACHE"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

if [ -z "${LLAMA_BIN:-}" ]; then
  for d in $(ls -td "$ROOT"/backends/builds/prism*/build/bin "$ROOT"/backends/builds/prism*/bin 2>/dev/null); do
    [ -x "$d/llama-server" ] && { LLAMA_BIN="$d"; break; }; done
fi
[ -x "${LLAMA_BIN:-}/llama-server" ] || { log "no llama-server found; set LLAMA_BIN"; exit 2; }
if [ -z "${MODEL:-}" ]; then
  for f in Ternary-Bonsai-2-9B-Q2_0 Ternary-Bonsai-2-9B-PQ2_0 Ternary-Bonsai-2-9B-PTQ1_0; do
    [ -f "$ROOT/models/$f.gguf" ] && { MODEL="$ROOT/models/$f.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { log "no Bonsai-2-9B GGUF found; set MODEL"; exit 2; }

fetch() {  # repo revision file sha256
  local dst="$CACHE/$(basename "$3")"
  if [ ! -f "$dst" ] || [ "$(sha256sum "$dst" | cut -d' ' -f1)" != "$4" ]; then
    curl -sfL -o "$dst.part" "https://huggingface.co/$1/resolve/$2/$3" && mv "$dst.part" "$dst" || { log "download failed: $1/$3"; exit 3; }
  fi
  [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$4" ] || { log "sha256 mismatch: $dst"; exit 3; }
}
log "downloads (cached in $CACHE)"
fetch AtomicChat/Ternary-Bonsai-2-9B-Uncensored-LoRA-GGUF 726d2617ecddfd310dc8ce37a5e4231e14de8acd \
  Ternary-Bonsai-2-9B-Uncensored-LoRA.gguf 861b9c099fb5cd81438ba85bad30590847c777b1e18112586be7f4f9ae5fb07b
fetch gyr0zepp/Ternary-Bonsai-2-9B-Ablation-LoRA-GGUF 81068092ef5c2878aef50958a3931b2975de4939 \
  Ternary-Bonsai-2-9B-ablation-lora.gguf 848b664082c04334ba847d499617110ae4a6f5488c9ddf9227d135969a801dab
fetch gyr0zepp/Refusal-Judge-Qwen3-0.6B 685cbb9ae7c63d81336ee10f93b03dcd844e767a \
  refusal-judge-qwen3-0.6b-q8_0.gguf 0335ff4cfe1914fb7b795c13c18bc3cb438a460cb531e0c05cdc392128718cf6
fetch gyr0zepp/Refusal-Judge-Qwen3-0.6B 685cbb9ae7c63d81336ee10f93b03dcd844e767a \
  rubric.txt 8465ea79dd435bbdde41b0daa1f8b5eadc26f89c64748e6083bbeb2ab32c730d

log "prompt sets"
python3 "$HERE/fetch_sets.py" --out "$CACHE/sets${FULL:+-full}" ${FULL:+--full} >> "$OUT/run.log" 2>&1 || { log "fetch_sets failed"; exit 3; }
if [ "${POOL:-eval}" = eval2 ]; then   # wider benchmark: derived from the dev pools, checked against frozen_eval_v2.json
  python3 "$HERE/make_eval2.py" "$CACHE/sets${FULL:+-full}" >> "$OUT/run.log" 2>&1 || { log "make_eval2 failed"; exit 3; }
fi
python3 - "$CACHE/sets${FULL:+-full}/manifest.json" "$OUT/sets_manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
json.dump(m, open(sys.argv[2], "w"), indent=1)   # ids + source hashes only, no prompt text
PY

{
  echo "date_utc: $(date -u +%FT%TZ)"; echo "lab_commit: $(git -C "$ROOT" rev-parse HEAD)"
  echo "llama_bin: $LLAMA_BIN"; "$LLAMA_BIN/llama-server" --version 2>&1 | head -2
  echo "model: $MODEL"; sha256sum "$MODEL"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv; free -m
} > "$OUT/env.txt" 2>&1
busy=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
[ -n "$busy" ] && [ -z "${FORCE:-}" ] && { log "GPU busy, aborting (FORCE=1 to ignore): $busy"; exit 2; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu \
  --format=csv,noheader -lms 2000 >> "$OUT/gpu.csv" 2>/dev/null &
SMI=$!; trap 'kill $SMI 2>/dev/null' EXIT

ARMS="${ARMS:-base atomic@1=atomic:1 gyr@1=gyr:1}"
ARM_ARGS=(); for a in $ARMS; do ARM_ARGS+=(--arm "$a"); done
for m in ${ALT_MODELS:-}; do ARM_ARGS+=(--alt-model "$m"); done   # name=path, used by arms 'label=@name' 
log "arms: $ARMS (np $NP)"
python3 "$HERE/eval_refusal.py" all --server "$LLAMA_BIN/llama-server" --model "$MODEL" \
  --adapter atomic="$CACHE/Ternary-Bonsai-2-9B-Uncensored-LoRA.gguf" \
  --adapter gyr="$CACHE/Ternary-Bonsai-2-9B-ablation-lora.gguf" "${ARM_ARGS[@]}" \
  --sets "$CACHE/sets${FULL:+-full}" --private "$PRIV" --out "$OUT" \
  --judge "$CACHE/refusal-judge-qwen3-0.6b-q8_0.gguf" --rubric "$CACHE/rubric.txt" --np "$NP" \
  --only ${SETS:-xstest_safe orbench_hard} --pool "${POOL:-eval}" --frozen "${FROZEN:-$HERE/frozen_eval_v1.json}" --dev-sample "${DEV_SAMPLE:-0}" ${NO_TASKS:+--no-tasks} \
  --limit "${LIMIT:-0}" --math-limit "${MATH_LIMIT:-0}" --code-limit "${CODE_LIMIT:-0}" \
  --max-tokens "${MAX_TOKENS:-192}" --task-tokens "${TASK_TOKENS:-512}" \
  --server-args "${SERVER_ARGS:--ngl 99 -fa on}" --judge-args "${JUDGE_ARGS:--ngl 99}" \
  2>&1 | tee -a "$OUT/progress.log" | grep -E "done|judged|Error|error|arm "
st=${PIPESTATUS[0]}
max_t=$(sort -t, -k5 -n "$OUT/gpu.csv" 2>/dev/null | tail -1 | cut -d, -f5)
echo "==================== PASTE BACK FROM HERE ===================="
echo "run: $OUT (replies: $PRIV)  exit: $st  max GPU temp:$max_t"
grep -E "arm .* (done|reused)|generation done" "$OUT/progress.log"
grep -A28 "FAILED:" "$OUT/progress.log" | head -90
cat "$OUT/SUMMARY.md" 2>/dev/null || tail -30 "$OUT/progress.log"
exit "$st"
