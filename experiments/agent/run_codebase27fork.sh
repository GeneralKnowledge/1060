#!/usr/bin/env bash
# Coding agent on our own code, 27B with room to think: Bonsai-27B PTQ1_0 on the PrismML fork llama-server with a
# 16K context (some layers on the CPU to make room for the KV cache), on the same two tasks (json_arrays,
# json_enums). Our engine's 27B holds only ~5.9K, and the 2026-12-08 run showed that budget, not the model, decided
# it (both 27B and 9B spent their steps re-reading). Here the harness is as for the 9B: whole-file reads; the
# budget (13000 tokens) only trims if a prompt would overflow 16K. llama-server keeps its own prompt cache.
#   experiments/agent/run_codebase27fork.sh     (~40-45 min: up to 20 min per task; MAX_S=seconds per task)
# Paste back: the part after "PASTE BACK FROM HERE".
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/experiments/agent"
BONSAI="$ROOT/experiments/llmasm/bonsai"
M27="${M27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}"
FORK="${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}"
TASKS="${TASKS:-json_arrays json_enums}"
MAX_S="${MAX_S:-1200}"
CTX="${CTX:-16384}"
OUT="${OUT:-$HERE/runs/codebase27fork-$(date -u +%Y%m%dT%H%MZ)}"
[[ -f "$M27" ]] || { echo "no 27B PTQ1_0 GGUF in ~/1060/models (set M27=...)"; exit 1; }
[[ -x "$FORK/llama-server" ]] || { echo "no fork llama-server (set FORK=...)"; exit 1; }
[[ -f "$ROOT/experiments/STOP" || -f "$HOME/1060/experiments/STOP" ]] && { echo "experiments/STOP exists, not starting"; exit 1; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "== run_codebase27fork.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) out $OUT"
echo "27B: $M27"; echo "fork: $FORK"
python3 "$HERE/agent_bench.py" --fake --out "$OUT/fake" --tasks $TASKS | tail -1 || { echo "RESULT: FAIL (self-check)"; exit 1; }
source "$BONSAI/gpu_wait.sh"
gpu_wait
{ free -m; nvidia-smi --query-gpu=name,temperature.gpu,power.limit,memory.used --format=csv; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
# ngl 62 filled the 6 GB at 4K context; 16K q8_0 KV needs ~0.4 GB more (~4-5 layers' worth). Try 57, then fewer.
for NGL in ${NGLS:-57 53 49}; do
  echo; echo "--- 27B fork, -ngl $NGL, ctx $CTX"
  GGML_NO_BACKTRACE=1 python3 "$HERE/agent_bench.py" --out "$OUT" --models "$M27" --tag "fork-27b-ngl$NGL" --tasks $TASKS \
    --max-task-s "$MAX_S" --max-steps 24 --max-tokens 2000 --ctx "$CTX" --ctx-budget 13000 --bin "$FORK" \
    --server-args "-ngl $NGL -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 256 -np 1"
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if sys.argv[2] in s else 1)' "$OUT/summary.json" "fork-27b-ngl$NGL" 2>/dev/null && break
  echo "server did not come up at -ngl $NGL (see $OUT/server_fork-27b-ngl$NGL.log): $(grep -iE 'out of memory|failed|error' "$OUT/server_fork-27b-ngl$NGL.log" | head -2)"
done
python3 "$HERE/report.py" "$OUT" > "$OUT/report.txt"
python3 "$HERE/report.py" "$OUT" --diffs > "$OUT/diffs.txt"
echo; echo "===== PASTE BACK FROM HERE ====="
cat "$OUT/report.txt"
python3 - "$OUT/summary.json" <<'PY'
import json, sys
for tag, s in json.load(open(sys.argv[1])).items():
    print(f"{tag}: max prompt {s.get('max_prompt_tokens')}, compactions {s.get('compactions')}, prompt tokens processed "
          f"{s.get('prompt_tokens_processed')} in {s.get('prompt_s')} s, gen {s.get('gen_tokens')} tok at {s.get('gen_tok_s')} tok/s, wall {s.get('wall_s')} s")
PY
grep -hE "ctx_checkpoints|checkpoint|n_ctx_slot|offloaded" "$OUT"/server_fork-27b-*.log 2>/dev/null | sort | uniq -c | sort -rn | head -6
echo "max GPU temp: $(awk -F', ' 'NR>1{gsub(/ /,"",$2); if($2>m)m=$2} END{print m}' "$OUT/gpu.csv") C"
echo "===== (diffs: $OUT/diffs.txt; transcripts: $OUT/transcripts.jsonl) ====="
