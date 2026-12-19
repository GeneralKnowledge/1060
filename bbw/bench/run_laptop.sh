#!/bin/bash
# Benchmark run on the laptop (APPROVED by the user 2026-12-19 09:36Z). Needs: frozen cases
# (bench/freeze.py check passes), ANTHROPIC_API_KEY in the environment, the Bonsai-9B model.
# Runs every case on Bonsai-9B (llama-server, thinking off) and on Claude, then scores.
# Env: CASES (all), CLAUDE_MODEL (claude-opus-5-5), EFFORT (medium), PORT (8097), CTX (16384)
set -o pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; cd "$HERE"
PORT=${PORT:-8097}; CTX=${CTX:-16384}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/bench/results/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== bench run $(date -u +%FT%TZ) git $(git rev-parse --short HEAD)"
.venv/bin/pip install -q trafilatura langgraph langgraph-checkpoint-sqlite anthropic jsonschema >/dev/null 2>&1 || { echo "RESULT: FAIL pip"; exit 1; }
PY=.venv/bin/python
$PY bench/freeze.py check || { echo "RESULT: FAIL cases not frozen"; exit 1; }
# key from the environment, else from an env file (value never printed)
if [ -z "$ANTHROPIC_API_KEY" ]; then
  for f in ${ENV_FILE:-} $HOME/1060/.env $HOME/.env "$HERE/.env"; do
    [ -f "$f" ] && grep -q '^ *\(export \)\?ANTHROPIC_API_KEY=' "$f" && { set -a; . "$f"; set +a; echo "key loaded from $f"; break; }
  done
fi
[ -n "$ANTHROPIC_API_KEY" ] || { echo "RESULT: FAIL ANTHROPIC_API_KEY not set (export it or ENV_FILE=path)"; exit 1; }
srv() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/prism*/build/bin $HOME/1060/backends/builds/*/build/bin; do [ -x "$d/llama-server" ] && { echo "$d/llama-server"; return; }; done; }
LS=$(srv); [ -n "$LS" ] || { echo "RESULT: FAIL no llama-server"; exit 1; }
[ -f "$HOME/1060/experiments/llmasm/bonsai/gpu_wait.sh" ] && . "$HOME/1060/experiments/llmasm/bonsai/gpu_wait.sh" && gpu_wait
"$LS" -m "$MODEL" -ngl 99 -c $CTX --port $PORT --jinja -fa on > "$OUT/llama-server.log" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null' EXIT
for i in $(seq 1 240); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 0.5; done
curl -sf localhost:$PORT/health >/dev/null || { echo "RESULT: FAIL server did not start"; exit 1; }
C=${CASES:+--cases $CASES}
BBW_LLM_URL=http://127.0.0.1:$PORT/v1 BBW_CLAUDE_MODEL=${CLAUDE_MODEL:-claude-opus-5-5} \
  timeout 10800 $PY bench/run_bench.py --approved-by "user 2026-12-19T09:36Z" --out "$OUT" $C \
  --config bonsai=openai --config "claude=anthropic:BBW_CLAUDE_EFFORT=${EFFORT:-medium}"
kill $SP 2>/dev/null
$PY bench/score.py "$OUT"
echo "== SUMMARY (public-safe: no article text) =="
cat "$OUT/SUMMARY.md"
echo "RESULT: DONE $OUT"
