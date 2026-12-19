#!/bin/bash
# BBW first real run on the laptop (~25-35 min GPU): discover N BBC UK stories, archive the ones
# robots.txt lets us fetch, and run the full agent newsroom on them with Bonsai-9B (llama-server,
# PrismML fork, thinking off). Nothing is posted anywhere: the site is written to bbw/site/ locally.
# Prints a public-safe summary (short excerpts only) at the end.
# Env: N (3), MODEL, PORT (8097), CTX (16384)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
N=${N:-3}; PORT=${PORT:-8097}; CTX=${CTX:-16384}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_bbw.sh $(date -u +%FT%TZ) git $(git rev-parse --short HEAD) N=$N"
python3 -m venv .venv >/dev/null 2>&1 || true
.venv/bin/pip install -q trafilatura langgraph langgraph-checkpoint-sqlite jsonschema >/dev/null 2>&1 || { echo "RESULT: FAIL pip install"; exit 1; }
PY=.venv/bin/python
# a run the user asked for: one robots rule (BBW-research + Claude-User) for BBC and evidence fetches
export BBW_FETCH_MODE=user_requested
srv() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/prism*/build/bin $HOME/1060/backends/builds/*/build/bin; do [ -x "$d/llama-server" ] && { echo "$d/llama-server"; return; }; done; }
LS=$(srv); [ -n "$LS" ] || { echo "RESULT: FAIL no llama-server build found"; exit 1; }
[ -f "$MODEL" ] || { echo "RESULT: FAIL missing $MODEL"; exit 1; }
[ -f "$HOME/1060/experiments/llmasm/bonsai/gpu_wait.sh" ] && . "$HOME/1060/experiments/llmasm/bonsai/gpu_wait.sh" && gpu_wait
echo "== 1. scout (RSS + robots.txt; fetch only where permitted)"
$PY -m bbw scout --requested > "$OUT/scout.log" 2>&1; RC=$?
tail -3 "$OUT/scout.log"
[ $RC -eq 0 ] || { echo "RESULT: FAIL scout (exit $RC)"; tail -20 "$OUT/scout.log"; exit 1; }
$PY -c "
import sys; sys.path.insert(0,'.')
from bbw import db
c=db.connect()
for r in c.execute('SELECT id,state,title,note FROM stories'): print(r['id'], r['state'], r['title'][:70], (r['note'] or '')[:160])
"
echo "== 2. Bonsai-9B server ($LS)"
"$LS" -m "$MODEL" -ngl 99 -c $CTX --port $PORT --jinja -fa on > "$OUT/llama-server.log" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null' EXIT
for i in $(seq 1 240); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 0.5; done
curl -sf localhost:$PORT/health >/dev/null || { echo "RESULT: FAIL server did not start"; tail -20 "$OUT/llama-server.log"; exit 1; }
echo "== 3. newsroom (N=$N)"
T0=$(date +%s)
BBW_BACKEND=openai BBW_LLM_URL=http://127.0.0.1:$PORT/v1 timeout 3000 $PY -m bbw analyse $N > "$OUT/analyse.txt"; RC=$?
cat "$OUT/analyse.txt"
[ $RC -eq 0 ] || { echo "RESULT: FAIL analyse (exit $RC)"; exit 1; }
OK=$(grep -cvE " (paused|retry|failed)$" "$OUT/analyse.txt")
echo "analysed $OK of $(wc -l < "$OUT/analyse.txt")"
[ "$OK" -gt 0 ] || { $PY -m bbw status | head -$N; echo "RESULT: FAIL no story analysed"; exit 1; }
echo "analyse took $(( $(date +%s) - T0 )) s"
echo "== 4. public-safe summary (PASTE BACK FROM HERE)"
$PY -m bbw.report || { echo "RESULT: FAIL report"; exit 1; }
grep -E "eval time|prompt eval time" "$OUT/llama-server.log" | tail -4
echo "site: $HERE/site/index.html"
echo "RESULT: DONE"
