#!/usr/bin/env bash
# Laptop step 1 of the broadcast: what the studio costs the 9B. ~15 min (8 phases x ~100 s + start-up).
# Starts the usual 9B server (serve.py, single mode, profile defaults) on PORT, waits for the GPU queue, runs
# tools/measure_cost.py, stops the server. No streaming, no encoding, no Twitch, no sudo.
# Env: MODEL (Ternary-Bonsai-2-9B-Q2_0.gguf), MTP (optional MTP GGUF), BON (folder with serve.py and
#      bonsai_serve.c; default: a checkout of the engine branch), PORT (8197), OUT, PHASE_S (90), ROUNDS (2),
#      BROWSER, CHESSBOT (URL, optional).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="${OUT:-$HOME/broadcast-runs/cost-$TS}"; PORT="${PORT:-8197}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_measure.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD)"
[ "$(id -u)" = 0 ] && { echo "RESULT: FAIL (run as the normal user)"; exit 2; }
if [ -z "${BON:-}" ]; then
  for d in "$HOME/1060-table/experiments/llmasm/bonsai" "$HOME/1060/experiments/llmasm/bonsai"; do
    [ -f "$d/serve.py" ] && { BON="$d"; break; }; done
fi
[ -f "${BON:-}/serve.py" ] || { echo "RESULT: FAIL (serve.py not found; set BON to the engine's bonsai folder)"; exit 2; }
if [ -z "${MODEL:-}" ]; then
  for d in "$HOME/1060/models" "$(dirname "$(dirname "$(dirname "$BON")")")/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "RESULT: FAIL (Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL)"; exit 2; }
(cd "$HERE" && python3 -W ignore -m unittest discover -s tests -q 2>&1 | tail -2) || { echo "RESULT: FAIL (unit tests)"; exit 3; }
[ -f "$BON/gpu_wait.sh" ] && { source "$BON/gpu_wait.sh"; gpu_wait; }
[ -x "$BON/bonsai_serve" ] || gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm \
  || { echo "RESULT: FAIL (engine build)"; exit 3; }
echo "engine: $BON @ $(git -C "$BON" rev-parse --short HEAD 2>/dev/null) model $(basename "$MODEL") mtp ${MTP:-none}"
python3 "$BON/serve.py" --model "$MODEL" ${MTP:+--mtp "$MTP"} --port "$PORT" > "$OUT/serve.log" 2>&1 & SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ok=
for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
[ -z "$ok" ] && { echo "RESULT: FAIL (9B server did not start)"; tail -20 "$OUT/serve.log"; exit 3; }
python3 "$HERE/tools/measure_cost.py" --serve-url "http://127.0.0.1:$PORT" --out "$OUT" \
  --phase-s "${PHASE_S:-90}" --rounds "${ROUNDS:-2}" ${BROWSER:+--browser "$BROWSER"} ${CHESSBOT:+--chessbot "$CHESSBOT"}
RC=$?
echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "out: $OUT  exit $RC"
grep -E "Traceback|DIE|Xid" "$OUT/serve.log" | tail -3
cat "$OUT/SUMMARY.md" 2>/dev/null
exit $RC
