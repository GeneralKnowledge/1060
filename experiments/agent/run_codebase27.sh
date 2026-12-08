#!/usr/bin/env bash
# Coding agent on our own code, 27B edition: Bonsai-27B PTQ1_0 on OUR no-CUDA engine (serve.py, server mode, whole
# model on the GPU, MTP off, context auto = what is left of the 6 GB, ~5.9K) on the same two tasks the 9B failed
# (json_arrays, json_enums: change json_constraint.py, hidden tests decide), then the 9B again with the SAME small
# prompt budget, so the comparison is the model and not the context.
#   ~5.9K context cannot hold the 9B's 12-15K prompts, so this run uses the harness's budget mode:
#   --ctx-budget auto  every prompt fits n_ctx - replies (sticky compaction: shorten old results, drop old steps)
#   --read-lines 120   a read shows 120 lines at most, ranges "json_constraint.py:121-240"
#   BONSAI_CK_HOST=1 BONSAI_NCK=3  state checkpoints in pinned host RAM (not VRAM), so each step re-processes only
#                      the newest reply + result (~0.5-1K tokens) instead of the whole ~4K prompt at 67 tok/s.
#                      Checked first (serve27_check --ck, E + F: restored state == fresh run); if that fails the
#                      27B runs without checkpoints (slower, same answers).
#   experiments/agent/run_codebase27.sh      (~35-45 min; SKIP_9B=1: 27B only; MAX_S=seconds per 27B task, 900)
# Paste back: the part after "PASTE BACK FROM HERE".
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/experiments/agent"
BONSAI="$ROOT/experiments/llmasm/bonsai"
M27="${M27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}"
M9="${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}"
MTP9="${MTP9:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}"
TASKS="${TASKS:-json_arrays json_enums}"
MAX_S="${MAX_S:-900}"; MAX_S9="${MAX_S9:-480}"
OUT="${OUT:-$HERE/runs/codebase27-$(date -u +%Y%m%dT%H%MZ)}"
[[ -f "$M27" ]] || { echo "no 27B PTQ1_0 GGUF in ~/1060/models (set M27=...)"; ls "$HOME/1060/models"; exit 1; }
[[ -f "$ROOT/experiments/STOP" || -f "$HOME/1060/experiments/STOP" ]] && { echo "experiments/STOP exists, not starting"; exit 1; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "== run_codebase27.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) out $OUT"
echo "27B: $M27"

python3 "$HERE/agent_bench.py" --fake --out "$OUT/fake" --tasks $TASKS | tail -1 || { echo "RESULT: FAIL (self-check)"; exit 1; }
source "$BONSAI/gpu_wait.sh"
gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BONSAI/bonsai_serve" "$BONSAI/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
{ free -m; nvidia-smi --query-gpu=name,temperature.gpu,power.limit,memory.used --format=csv; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

echo; echo "--- 1. checkpoints in host RAM on the 27B (E: restore = first run; F: mid-prompt restore + new tokens = fresh run)"
CK_ENV="BONSAI_CK_HOST=1 BONSAI_NCK=3"
env $CK_ENV timeout 900 python3 "$BONSAI/serve27_check.py" "$M27" "$BONSAI/bonsai_kernels.cubin" --ck --ngen 32 \
    --log "$OUT/ck_engine.log" --json "$OUT/ck.json" > "$OUT/ck.txt" 2>&1
grep -E "^\[check\]|checkpoints:|max_ctx auto" "$OUT/ck.txt" "$OUT/ck_engine.log" 2>/dev/null | sed 's/^[^:]*://' | grep -v "text:"
if grep -q "E  checkpoint restore: .*IDENTICAL" "$OUT/ck.txt" && grep -q "F  mid-prompt.*PASS" "$OUT/ck.txt"; then
  echo "checkpoint check PASS: 27B runs with host-RAM checkpoints"
else
  echo "checkpoint check FAILED: 27B runs WITHOUT checkpoints (whole prompt re-processed each step)"; CK_ENV="BONSAI_NCK=0"
fi

go() {  # tag model "server-cmd" max_s budget [env]
  env ${6:-} python3 "$HERE/agent_bench.py" --out "$OUT" --models "$2" --tag "$1" --tasks $TASKS --max-task-s "$4" \
    --max-steps 24 --max-tokens 1200 --ctx-budget "$5" --read-lines 120 --server-cmd "$3"
}
echo; echo "--- 2. 27B agent ($CK_ENV)"
go ours-27b "$M27" "python3 $BONSAI/serve.py --model {model} --profile off --ctx 0 --port {port}" "$MAX_S" auto "$CK_ENV"
B=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ours-27b"]["ctx_budget"] or "")' "$OUT/summary.json" 2>/dev/null)
if [[ -z "${SKIP_9B:-}" && -f "$M9" && -f "$MTP9" ]]; then
  echo; echo "--- 3. 9B agent, same prompt budget (${B:-4600}) and read limit"
  go ours-9b-mtp-small "$M9" "python3 $BONSAI/serve.py --model {model} --mtp $MTP9 --ctx 32768 --port {port}" "$MAX_S9" "${B:-4600}"
fi
python3 "$HERE/report.py" "$OUT" > "$OUT/report.txt"
python3 "$HERE/report.py" "$OUT" --diffs > "$OUT/diffs.txt"
echo; echo "===== PASTE BACK FROM HERE ====="
grep -E "checkpoint check|E  checkpoint|F  mid-prompt|max_ctx auto" "$OUT/log.txt" | head -5
cat "$OUT/report.txt"
python3 - "$OUT/summary.json" <<'PY'
import json, sys
for tag, s in json.load(open(sys.argv[1])).items():
    print(f"{tag}: budget {s.get('ctx_budget')}, max prompt {s.get('budget_max_prompt')}, compactions {s.get('compactions')}, "
          f"prompt tokens processed {s.get('prompt_tokens_processed')} in {s.get('prompt_s')} s, gen {s.get('gen_tokens')} tok at {s.get('gen_tok_s')} tok/s, wall {s.get('wall_s')} s")
PY
echo "max GPU temp: $(awk -F', ' 'NR>1{gsub(/ /,"",$2); if($2>m)m=$2} END{print m}' "$OUT/gpu.csv") C"
echo "===== (diffs: $OUT/diffs.txt; transcripts: $OUT/transcripts.jsonl) ====="
