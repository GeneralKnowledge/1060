#!/usr/bin/env bash
# Real use case: the everyday server setup (PrismML fork, Bonsai-2-9B PQ2_0 + MTP) as a coding agent.
# It builds a small CLI tool (budget_cli, up to 30 actions / 15 min), then three C0 tasks to compare with
# the earlier plain-Q2_0 runs (up to 14 actions / 5 min each). Hidden tests decide. ~15-25 min, hard cap ~30.
#   experiments/agent/real_run.sh            # waits up to 30 min for a free GPU
# Paste back: the report.txt it prints at the end.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${BIN:-$HOME/1060/backends/builds/prism-d7b289683/bin}"
MODEL="${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}"
TASKS="${TASKS:-budget_cli roman lru csv_stats}"
SPEC="${SPEC---spec-type draft-mtp --spec-draft-n-max 2}"
OUT="${OUT:-$ROOT/experiments/agent/runs/real-$(date -u +%Y%m%dT%H%MZ)}"
export GGML_NO_BACKTRACE=1
[[ -x "$BIN/llama-server" ]] || { echo "no llama-server in $BIN"; exit 1; }
[[ -f "$MODEL" ]] || { echo "no model $MODEL"; ls "$HOME/1060/models" | grep -i 9b; exit 1; }
[[ -f "$ROOT/experiments/STOP" || -f "$HOME/1060/experiments/STOP" ]] && { echo "experiments/STOP exists, not starting"; exit 1; }

for i in $(seq 60); do   # another thread's run may hold the GPU: wait, don't share it
  busy=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)
  [[ -z "$busy" ]] && break
  [[ $i == 60 ]] && { echo "GPU still busy after 30 min, not starting:"; echo "$busy"; exit 2; }
  echo "$(date -u +%H:%M:%S)Z GPU busy, waiting: $busy"; sleep 30
done

mkdir -p "$OUT"
{ date -u +%FT%TZ; git -C "$ROOT" rev-parse HEAD; "$BIN/llama-server" --version 2>&1 | tail -2; free -m
  nvidia-smi --query-gpu=name,temperature.gpu,power.limit,memory.used --format=csv; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

go() {  # tag "spec args"
  python3 "$ROOT/experiments/agent/agent_bench.py" --bin "$BIN" --out "$OUT" --models "$MODEL" --tag "$1" \
    --tasks $TASKS --max-task-s 300 --max-tokens 3000 --ctx 16384 \
    --server-args "-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 256 -np 1 $2" 2>&1 | tee -a "$OUT/log.txt"
}
go 9b-mtp "$SPEC"
# If the server refused speculative decoding together with the JSON grammar, run once more without MTP.
if [[ -n "$SPEC" ]] && head -1 "$OUT/runs.jsonl" 2>/dev/null | grep -q '"finished": "server error'; then
  echo "server error with MTP + grammar: rerunning without MTP" | tee -a "$OUT/log.txt"
  mv "$OUT/runs.jsonl" "$OUT/runs-mtp-error.jsonl"; mv "$OUT/summary.json" "$OUT/summary-mtp-error.json" 2>/dev/null
  go 9b-nomtp ""
fi
python3 "$ROOT/experiments/agent/report.py" "$OUT" > "$OUT/report.txt"
echo; echo "===== PASTE BACK FROM HERE ====="; cat "$OUT/report.txt"; tail -3 "$OUT/gpu.csv"
echo "===== (full transcripts: $OUT/transcripts.jsonl) ====="
