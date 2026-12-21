#!/usr/bin/env bash
# Workbench stage 2 on the laptop: Bonsai-2-9B (our engine, serve.py --agents 8 --agent-policy) drives the recursive
# solver on 3 small goals (wordfreq, inventory, plan), once with one sample per attempt and once with best-of-4
# (the runtime's own checks pick the candidate). Code checks and the hidden tests run in the bubblewrap sandbox,
# so run it as the normal user, never root. Estimated 40-70 min (6 runs, 20 min cap each, most finish sooner).
#
#   experiments/workbench/run_workbench.sh
#   GOALS="wordfreq" SAMPLES="1 4" MINUTES=15 experiments/workbench/run_workbench.sh
# Env: MODEL (Ternary-Bonsai-2-9B-Q2_0.gguf), AGENTS (8), AGENT_CTX (8192), PORT (8196), OUT.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BON="$ROOT/experiments/llmasm/bonsai"
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="${OUT:-$HERE/runs/$TS}"
AGENTS="${AGENTS:-8}"; AGENT_CTX="${AGENT_CTX:-8192}"; PORT="${PORT:-8196}"; URL="http://127.0.0.1:$PORT"
GOALS="${GOALS:-wordfreq inventory plan}"; SAMPLES="${SAMPLES:-1 4}"; MINUTES="${MINUTES:-20}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_workbench.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) goals '$GOALS' samples '$SAMPLES'"
[ "$(id -u)" = 0 ] && { echo "RESULT: FAIL (run as the normal user: the sandbox refuses root)"; exit 2; }
python3 "$ROOT/experiments/agent/sandbox.py" > "$OUT/sandbox.json" 2>&1 || {
  echo "RESULT: FAIL (sandbox self-check; see $OUT/sandbox.json)"; cat "$OUT/sandbox.json"; exit 2; }
(cd "$HERE" && python3 -W ignore -m unittest discover -s tests -q 2>&1 | tail -3) || { echo "RESULT: FAIL (unit tests)"; exit 3; }

if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "RESULT: FAIL (Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL)"; exit 2; }

source "$BON/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (engine build)"; exit 3; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 5000 \
  >> "$OUT/gpu.csv" 2>/dev/null & SMI=$!
python3 "$BON/serve.py" --model "$MODEL" --agents "$AGENTS" --agent-ctx "$AGENT_CTX" --agent-policy --port "$PORT" \
  > "$OUT/serve.log" 2>&1 & SP=$!
trap 'kill $SP $SMI 2>/dev/null; wait $SP 2>/dev/null' EXIT
ok=
for i in $(seq 1 600); do curl -sf "$URL/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
[ -z "$ok" ] && { echo "RESULT: FAIL (server did not start)"; tail -20 "$OUT/serve.log"; exit 3; }

python3 -W ignore "$HERE/run_bonsai.py" --url "$URL" --root "$OUT/wb" --goals $GOALS --samples $SAMPLES \
  --agents 3 --minutes "$MINUTES" > "$OUT/driver.log" 2>&1
RC=$?
echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "out: $OUT  driver exit $RC  max GPU temp: $(cut -d, -f5 "$OUT/gpu.csv" 2>/dev/null | sort -n | tail -1)"
grep -E "Traceback|DIE|admission" "$OUT/serve.log" | tail -3
cat "$OUT/wb/SUMMARY.md" 2>/dev/null || tail -30 "$OUT/driver.log"
python3 "$HERE/wb.py" --root "$OUT/wb" runs | head -8
python3 "$HERE/wb.py" --root "$OUT/wb" stats
LAST=$(python3 "$HERE/wb.py" --root "$OUT/wb" runs | awk 'NR==1{print $1}')
[ -n "$LAST" ] && python3 "$HERE/wb.py" --root "$OUT/wb" show "$LAST" | head -40
