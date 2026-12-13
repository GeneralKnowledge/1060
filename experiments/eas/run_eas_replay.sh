#!/bin/bash
# EAS real-engine replay on the laptop (~15 min with MINUTES=6): the busiest MINUTES of the simulated 4x "hungry
# entity" trace, replayed in real time against serve.py --agents 8, first with today's default scheduling, then with
# --agent-policy (scheduler step 3: interactive first, background paused, cost-based state choice). Identical arrivals.
# Measures per class: TTFT p50/p95, total time, generated tokens (= background progress), plus the engine's ATEL.
# Env: MODEL, MINUTES (6), WINDOW (busiest), DRAIN (600), SPEED (1), TRACE, AGENTS (8), AGENT_CTX (8192), POLICIES ("default eas").
# Output: experiments/eas/replay_runs/<time>/{default,eas}.json, server logs, SUMMARY.txt
EAS="$(cd "$(dirname "$0")" && pwd)"; B="$EAS/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
TRACE=${TRACE:-$EAS/traces/hungry-4x-seed1.jsonl}; MINUTES=${MINUTES:-6}; PORT=${PORT:-8461}
OUT="$EAS/replay_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_eas_replay.sh $(date -u +%FT%TZ) git $(git -C "$EAS" rev-parse --short HEAD) out $OUT"
if [ -z "$BONSAI_SERVE_EXE" ]; then
  [ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
  [ -f "$B/gpu_wait.sh" ] && { . "$B/gpu_wait.sh"; gpu_wait; }
  gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
fi
for pol in ${POLICIES:-default eas}; do
  flag=""; [ "$pol" = eas ] && flag="--agent-policy"
  python3 "$B/serve.py" --model "$MODEL" --profile off --agents ${AGENTS:-8} --agent-ctx ${AGENT_CTX:-8192} --port $PORT $flag > "$OUT/server_$pol.log" 2>&1 & SP=$!
  for i in $(seq 1 600); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  curl -sf localhost:$PORT/health >/dev/null || { tail -20 "$OUT/server_$pol.log"; echo "RESULT: FAIL (server $pol did not start)"; exit 1; }
  echo "== $pol: replay ${MINUTES} min"
  timeout $(( MINUTES * 60 + ${DRAIN:-600} + 300 )) python3 "$EAS/eas_replay.py" --drain ${DRAIN:-600} --trace "$TRACE" --url http://127.0.0.1:$PORT/v1/chat/completions \
    --minutes $MINUTES --max-prompt $(( ${AGENT_CTX:-8192} - 900 )) --out "$OUT/$pol.json" ${SPEED:+--speed $SPEED} ${WINDOW:+--window $WINDOW}
  kill $SP; wait $SP 2>/dev/null
  grep -E "\[tel\]|ATEL" "$OUT/server_$pol.log" | tail -5
done
python3 "$EAS/eas_replay.py" --compare "$OUT/default.json" "$OUT/eas.json" | tee "$OUT/SUMMARY.txt"
python3 - "$OUT" <<'PY' | tee -a "$OUT/SUMMARY.txt"
import json, sys
for p in ("default", "eas"):
    d = json.load(open(f"{sys.argv[1]}/{p}.json"))
    bad = [r for r in d["requests"] if not r["ok"]]
    print(f"{p}: {len(d['requests'])} requests, {len(bad)} failed{(': ' + bad[0]['error']) if bad else ''}")
PY
echo "RESULT: done (summary $OUT/SUMMARY.txt)"
