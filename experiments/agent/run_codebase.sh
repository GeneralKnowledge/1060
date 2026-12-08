#!/usr/bin/env bash
# Coding agent on our own code: Bonsai-9B, served by OUR no-CUDA engine (serve.py, daily single-chat setup:
# Q2_0 trunk + 4-bit MTP, tuned profile, 32K context), changes json_constraint.py (the JSON-schema checker cut
# from serve.py) to close two real gaps: json_arrays (minItems/maxItems/minLength) and json_enums (non-string
# enum/const accept anything; mixed string+null enums crash). Hidden tests decide. Then the same with the
# PrismML fork llama-server (PQ2_0-MTP, 2 drafts) for comparison. Up to 8 min per task: ~35 min worst case.
#   experiments/agent/run_codebase.sh            # SKIP_FORK=1 for ours only (~17 min)
# Paste back: the part after "PASTE BACK FROM HERE".
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/experiments/agent"
BONSAI="$ROOT/experiments/llmasm/bonsai"
MODEL="${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}"
MTP="${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}"
FORK="${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}"
TASKS="${TASKS:-json_arrays json_enums}"
MAX_S="${MAX_S:-480}"
OUT="${OUT:-$HERE/runs/codebase-$(date -u +%Y%m%dT%H%MZ)}"
[[ -f "$MODEL" && -f "$MTP" ]] || { echo "missing model: $MODEL / $MTP"; ls "$HOME/1060/models" | grep -i 9b; exit 1; }
[[ -f "$ROOT/experiments/STOP" || -f "$HOME/1060/experiments/STOP" ]] && { echo "experiments/STOP exists, not starting"; exit 1; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "== run_codebase.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) out $OUT"

# the harness itself, no model: reference edits pass the hidden tests, unchanged code fails them
python3 "$HERE/agent_bench.py" --fake --out "$OUT/fake" --tasks $TASKS | tail -1 || { echo "RESULT: FAIL (self-check)"; exit 1; }

source "$BONSAI/gpu_wait.sh"
gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BONSAI/bonsai_serve" "$BONSAI/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
{ free -m; nvidia-smi --query-gpu=name,temperature.gpu,power.limit,memory.used --format=csv; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

go() {  # tag model "server-cmd" | "" (fork)
  local extra=(--server-cmd "$3")
  [[ -z "$3" ]] && extra=(--bin "$FORK" --server-args "-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 256 -np 1 --spec-type draft-mtp --spec-draft-n-max 2")
  python3 "$HERE/agent_bench.py" --out "$OUT" --models "$2" --tag "$1" --tasks $TASKS --max-task-s "$MAX_S" \
    --max-steps 24 --max-tokens 4000 --ctx 32768 "${extra[@]}"
}
go ours-9b-mtp "$MODEL" "python3 $BONSAI/serve.py --model {model} --mtp $MTP --ctx 32768 --port {port}"
if [[ -z "${SKIP_FORK:-}" ]]; then
  if [[ -n "$FORK" && -x "$FORK/llama-server" ]]; then go fork-9b-mtp "$MTP" ""; else echo "no fork llama-server, skipped"; fi
fi
python3 "$HERE/report.py" "$OUT" > "$OUT/report.txt"
python3 "$HERE/report.py" "$OUT" --diffs > "$OUT/diffs.txt"
echo; echo "===== PASTE BACK FROM HERE ====="; cat "$OUT/report.txt"
echo "max GPU temp: $(awk -F', ' 'NR>1{gsub(/ /,"",$2); if($2>m)m=$2} END{print m}' "$OUT/gpu.csv") C"
echo "===== (diffs of what each model changed: $OUT/diffs.txt; transcripts: $OUT/transcripts.jsonl) ====="
