#!/usr/bin/env bash
# Bonsai tool-use benchmark on the laptop: Bonsai-9B served by OUR no-CUDA engine (serve.py, Q2_0 trunk + MTP,
# tuned profile), 40 scenarios in 10 categories (selection, arguments, no-tool, multi-step, batched, recovery,
# stateful, discovery, permission, long-running) through the governed runtime, in several reply formats:
#   native  Bonsai's own chat-template tool format (<tool_call><function=..>), tools in the request
#   schema  one JSON action per reply, JSON-schema constrained
#   strict  constrained action + tool names, then each tool's own argument schema       (FULL=1)
#   free    the JSON action format without constraint                                    (FULL=1)
# Then the chess skill demo: 8 moves, the 9B writes the commentary (~2 min).
# Default (native + schema) ~15-20 min; FULL=1 ~35-40 min. Thinking off, greedy. Nothing real is touched: the
# tools act on a simulated world.
#   experiments/tooluse/run_tooluse.sh            # FULL=1 for all four formats, ONLY="selection recovery" to narrow
#   MODES=native ONLY="discovery no_tool selection" DISCOVERY="none hint retrieve both" ...   # discovery fixes
#   SUITES="abilities creation" MODES=native ...   # ability experiment (abilities/): 10 tasks x tools|abilities, and
#                                                  # ability creation; model code runs only in the sandbox (refused
#                                                  # without it, so those parts then fail as "sandbox_unavailable")
# Paste back: the part after "PASTE BACK FROM HERE".
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/experiments/tooluse"
BONSAI="$ROOT/experiments/llmasm/bonsai"
MODEL="${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}"
MTP="${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}"
PORT="${PORT:-8391}"
MODES="${MODES:-native schema}"
[[ -n "${FULL:-}" ]] && MODES="native schema strict free"
OUT="${OUT:-$HERE/runs/tooluse-$(date -u +%Y%m%dT%H%MZ)}"
[[ -f "$MODEL" && -f "$MTP" ]] || { echo "missing model: $MODEL / $MTP"; ls "$HOME/1060/models" | grep -i 9b; exit 1; }
[[ -f "$ROOT/experiments/STOP" || -f "$HOME/1060/experiments/STOP" ]] && { echo "experiments/STOP exists, not starting"; exit 1; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "== run_tooluse.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) modes: $MODES out $OUT"

# 1. no model: runtime unit tests, oracle 40/40 in every format, serve.py self-test (incl. tools in the template)
( cd "$HERE" && python3 -m unittest -q test_runtime 2>&1 | tail -1 ) || { echo "RESULT: FAIL (unit tests)"; exit 1; }
python3 "$HERE/bench.py" --model oracle --out "$OUT/oracle" | grep "| all" || { echo "RESULT: FAIL (oracle)"; exit 1; }
bash "$BONSAI/serve_selftest/run.sh" | tail -1 || { echo "RESULT: FAIL (serve self-test)"; exit 1; }

# 2. the server
source "$BONSAI/gpu_wait.sh"
gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BONSAI/bonsai_serve" "$BONSAI/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
{ free -m; nvidia-smi --query-gpu=name,temperature.gpu,power.limit,memory.used --format=csv; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$OUT/gpu.csv" &
SMI=$!
SRV=
trap 'kill $SMI $SRV 2>/dev/null || true' EXIT
start_server() {   # extra serve.py flags
  python3 "$BONSAI/serve.py" --model "$MODEL" --mtp "$MTP" --ctx 16384 --port "$PORT" "$@" >> "$OUT/server.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && kill -0 $SRV 2>/dev/null || { echo "RESULT: FAIL (server did not start, or port $PORT is taken)"; tail -20 "$OUT/server.log"; exit 1; }
}
start_server
TK=$(curl -s "http://127.0.0.1:$PORT/props" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("template_kind"))')
echo "server up after ${i} s; template: $TK"
# does Bonsai's own template render tools? (native mode depends on it)
curl -s "http://127.0.0.1:$PORT/apply-template" -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],
  "tools":[{"type":"function","function":{"name":"get_time","description":"time","parameters":{"type":"object","properties":{}}}}],
  "chat_template_kwargs":{"enable_thinking":false}}' > "$OUT/template_tools.json"
python3 -c "import json,sys; p=json.load(open(sys.argv[1]))['prompt']; print('template renders tools:', '<tools>' in p, '| call format:', 'function=' if '<function=' in p else ('json' if '\"name\"' in p else '?'))" "$OUT/template_tools.json"
if ! grep -q '<tools>' "$OUT/template_tools.json"; then   # the GGUF's template ignores tools: use serve.py's Qwen3.5-format fallback
  echo "GGUF template has no tool support: restarting with --builtin-template (Qwen3.5 tool format)"
  kill $SRV; wait $SRV 2>/dev/null; start_server --builtin-template
fi

# 3. the benchmark (SUITES: tooluse = the 42 scenarios; abilities = tools vs abilities; creation = ability creation)
SUITES="${SUITES:-tooluse}"
SANDBOX="$(python3 "$ROOT/experiments/agent/sandbox.py" > "$OUT/sandbox.txt" 2>&1 && echo ok || echo unavailable)"
echo "sandbox: $SANDBOX"
if [[ " $SUITES " == *" tooluse "* ]]; then
  # DISCOVERY="none hint retrieve both": one pass per discovery variant (tags bonsai9b, bonsai9b-hint, ...)
  for DV in ${DISCOVERY:-none}; do
    TAG=bonsai9b; [[ "$DV" != none ]] && TAG="bonsai9b-$DV"
    python3 "$HERE/bench.py" --url "http://127.0.0.1:$PORT" --tag "$TAG" --discovery "$DV" --modes $MODES --out "$OUT" \
      ${ONLY:+--only $ONLY} | grep -v PASS
  done
  python3 "$HERE/report.py" "$OUT" > "$OUT/report.txt"
fi
if [[ " $SUITES " == *" abilities "* ]]; then
  python3 -m unittest discover -s "$HERE/abilities" -p 'test_*.py' 2>&1 | tail -1
  python3 "$HERE/abilities/ability_bench.py" --model oracle --out "$OUT/abilities-oracle" --modes native | grep "| all" | tail -1
  python3 "$HERE/abilities/ability_bench.py" --url "http://127.0.0.1:$PORT" --tag bonsai9b --modes $MODES \
    --out "$OUT/abilities" | grep -v PASS > /dev/null
  python3 "$HERE/report.py" "$OUT/abilities" > "$OUT/abilities/report.txt"
fi
if [[ " $SUITES " == *" creation "* ]]; then
  # a proposal carries code and tests in one call: 700 tokens (the bench default) truncated all 3 in the first run
  python3 "$HERE/abilities/creation.py" --url "http://127.0.0.1:$PORT" --tag bonsai9b --modes $MODES --max-tokens 2048 \
    --out "$OUT/creation" | grep -v PASS > /dev/null
  python3 "$HERE/report.py" "$OUT/creation" > "$OUT/creation/report.txt"
fi
# 4. the chess skill with the 9B adding the commentary (needs python-chess + Stockfish; skipped if missing)
if python3 -c "import chess" 2>/dev/null && { [ -n "${STOCKFISH:-}" ] || command -v stockfish >/dev/null || [ -x /usr/games/stockfish ]; }; then
  python3 -m unittest discover -s "$HERE/skills/chess" -p 'test_*.py' 2>&1 | tail -1
  python3 "$HERE/skills/chess/demo_chess.py" --url "http://127.0.0.1:$PORT" --moves 8 --out "$OUT/chess" > "$OUT/chess.txt" 2>&1
  CHESS="ran ($(grep -c '^bonsai:' "$OUT/chess.txt") messages)"
else
  CHESS="skipped: needs 'pip install --user chess' and 'sudo apt install stockfish'"
fi
echo; echo "===== PASTE BACK FROM HERE ====="
echo "run_tooluse $(git -C "$ROOT" rev-parse --short HEAD) modes: $MODES"
echo "sandbox: $SANDBOX"
for d in "$OUT" "$OUT/abilities" "$OUT/creation"; do
  [ -f "$d/SUMMARY.md" ] && { echo "--- $d"; cat "$d/SUMMARY.md"; echo; cat "$d/report.txt"; }
done
echo; echo "chess skill: $CHESS"; [ -f "$OUT/chess.txt" ] && grep -E '^(---|draft:|bonsai:|result:)' "$OUT/chess.txt"
echo "max GPU temp: $(awk -F', ' 'NR>1{gsub(/ /,"",$2); if($2>m)m=$2} END{print m}' "$OUT/gpu.csv") C"
echo "===== (traces: $OUT/runs.jsonl; server log: $OUT/server.log) ====="
