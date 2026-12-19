#!/usr/bin/env bash
# Research Workbench RW1 laptop gate: Bonsai-2-9B (our engine, serve.py --agents 8 --agent-policy) answers research
# objectives over ~30 of this repo's result documents through the whole RW path (inbox -> dispatcher -> Workbench run
# -> research brain -> tool runtime -> claims check -> report -> project memory), scored by code (stress.py).
# Run as the normal user, never root: the coding test (5) needs the bubblewrap sandbox.
#
#   experiments/workbench/run_rw1.sh                # QUICK: tests 1 (5 questions), 4, 9   ~25-40 min
#   FULL=1 experiments/workbench/run_rw1.sh         # FULL: tests 1 (20 questions), 3, 4, 5, 9   ~1.5-2.5 h
# Env: MODEL (Ternary-Bonsai-2-9B-Q2_0.gguf), AGENTS (5; 8 x 16K does not fit next to the 9B in 6 GB), AGENT_CTX (16384), PORT (8196), OUT, TESTS, QUESTIONS, K.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BON="$ROOT/experiments/llmasm/bonsai"
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="${OUT:-$HOME/rw-runs/rw1-$TS}"
AGENTS="${AGENTS:-5}"; AGENT_CTX="${AGENT_CTX:-16384}"; PORT="${PORT:-8196}"; URL="http://127.0.0.1:$PORT"
if [ -n "${FULL:-}" ]; then TESTS="${TESTS:-1 3 4 5 9}"; QUESTIONS="${QUESTIONS:-20}"
else TESTS="${TESTS:-1 4 9}"; QUESTIONS="${QUESTIONS:-5}"; fi
K="${K:-1}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_rw1.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) tests '$TESTS' questions $QUESTIONS k $K"
[ "$(id -u)" = 0 ] && { echo "RESULT: FAIL (run as the normal user: the sandbox refuses root)"; exit 2; }
python3 "$ROOT/experiments/agent/sandbox.py" > "$OUT/sandbox.json" 2>&1 || {
  echo "RESULT: FAIL (sandbox self-check; see $OUT/sandbox.json)"; cat "$OUT/sandbox.json"; exit 2; }
(cd "$HERE" && python3 -W ignore -m unittest discover -s tests -q 2>&1 | tail -3) || { echo "RESULT: FAIL (unit tests)"; exit 3; }
python3 "$HERE/stress/check_gold.py" || { echo "RESULT: FAIL (gold questions no longer match the documents)"; exit 3; }

if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "RESULT: FAIL (Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL)"; exit 2; }

source "$BON/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (engine build)"; exit 3; }
python3 "$BON/serve.py" --model "$MODEL" --agents "$AGENTS" --agent-ctx "$AGENT_CTX" --agent-policy --port "$PORT" \
  > "$OUT/serve.log" 2>&1 & SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ok=
for i in $(seq 1 600); do curl -sf "$URL/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
[ -z "$ok" ] && { echo "RESULT: FAIL (server did not start)"; tail -20 "$OUT/serve.log"; exit 3; }

# the dispatcher samples GPU/RAM/temperature every 5 s into $OUT/rw/resources.csv
RW_TRANSCRIPT="$OUT/transcript.jsonl" python3 -W ignore "$HERE/stress.py" --root "$OUT/rw" --url "$URL" --tests $TESTS --questions "$QUESTIONS" --k "$K" \
  --agents 3 --max-steps 6 --max-run-s 1800 > "$OUT/driver.log" 2>&1
RC=$?
echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "out: $OUT  driver exit $RC"
grep -E "Traceback|DIE|admission" "$OUT/serve.log" | tail -3
cat "$OUT/rw/stress/SUMMARY.md" 2>/dev/null || tail -30 "$OUT/driver.log"
python3 "$HERE/rw.py" --root "$OUT/rw" diag stress | head -40
python3 -c "import sys,json; sys.path.insert(0,'$HERE'); import diag; print(json.dumps(diag.resources('$OUT/rw/resources.csv')))"
