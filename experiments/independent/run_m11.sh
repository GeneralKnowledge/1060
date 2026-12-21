#!/usr/bin/env bash
# Bonsai Independent M1 v1.1 on the laptop (PREREG_M1_1.md): the confidence x evidence grid, S0 vs S2 / S2-strict
# / S3 (one S2x run writes all three), on harder generated dev questions. Same engine and settings as the v1 pilot
# (serve.py, 8 agents, greedy, thinking off). Steps, each short so a fault shows up early:
#
#   CALIB=1 experiments/independent/run_m11.sh           # natural answers only, 200 questions at levels 1-4 (~15 min)
#           -> prints accuracy per family x level and the freeze11 line (levels picked by the pre-registered rule)
#   SMOKE=1 experiments/independent/run_m11.sh           # after freeze11: 5 questions x 17 conversations, both arms
#   CHUNK=0..3 experiments/independent/run_m11.sh        # pilot quarters (~45 min each); health lines only
#   FINAL=1 experiments/independent/run_m11.sh           # score all quarters -> runs/m11-pilot/SUMMARY.md
# Resumable: rerun the same line after a crash. Env: MODEL, AGENTS (8), AGENT_CTX (4096), RUN.
# Replies stay in ~/independent-private/<run>; the repo gets per-conversation results and costs only.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BON="$ROOT/experiments/llmasm/bonsai"
ARMS="${ARMS:-S0 S2x}"; NCH=4; AGENTS="${AGENTS:-8}"; CTX="${AGENT_CTX:-4096}"
PORT="${PORT:-8198}"; URL="http://127.0.0.1:$PORT"
ORIG_SHA=1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d
if [ -n "${CALIB:-}" ]; then RUN="${RUN:-m11-calib}"; SET=calib; CH=
elif [ -n "${SMOKE:-}" ]; then RUN="${RUN:-m11-smoke-$(date -u +%Y%m%dT%H%MZ)}"; SET=smoke11; CH=
else RUN="${RUN:-m11-pilot}"; SET=pilot11
  if [ -z "${FINAL:-}" ]; then
    [[ "${CHUNK:-}" =~ ^[0-3]$ ]] || { echo "RESULT: FAIL (set CALIB=1, SMOKE=1, CHUNK=0..3 or FINAL=1)"; exit 2; }
    CH="--chunk $CHUNK/$NCH"
  fi
fi
OUT="$HERE/runs/$RUN"; PRIV="${PRIVATE:-$HOME/independent-private/$RUN}"
mkdir -p "$OUT" "$PRIV"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_m11.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) set $SET ${CH:-} arms '$ARMS'"
python3 "$HERE/run_m1.py" check || { echo "RESULT: FAIL (frozen items or prompts changed)"; exit 3; }
if [ "$SET" != calib ] && ! python3 -c "import json,sys; sys.exit(0 if 'pilot11' in json.load(open('$HERE/frozen_m11.json'))['sets'] else 1)"; then
  echo "RESULT: FAIL (pilot11 not frozen yet: run CALIB=1 first, then freeze11 with the printed levels)"; exit 2
fi
if [ -n "${FINAL:-}" ]; then
  echo; echo "==================== PASTE BACK FROM HERE ===================="
  python3 "$HERE/run_m1.py" score11 --out "$OUT" --arms S0,S2,S2s,S3 && echo "RESULT: PASS (out $OUT)"
  exit
fi
if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "RESULT: FAIL (Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL)"; exit 2; }
[ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$ORIG_SHA" ] || { echo "RESULT: FAIL ($MODEL is not the frozen parent)"; exit 2; }
# S2 runs model-written code only inside the capability study's bubblewrap sandbox; no sandbox, no run
python3 -c "import sys; sys.path.insert(0, '$ROOT/experiments/capability'); import tasks; ok, why = tasks.sandbox_check(); print('sandbox:', why); sys.exit(0 if ok else 1)" \
  || { echo "RESULT: FAIL (no working bubblewrap sandbox; sudo apt install bubblewrap)"; exit 4; }
source "$BON/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (engine build)"; exit 3; }
{ echo "date_utc: $(date -u +%FT%TZ)"; echo "lab_commit: $(git -C "$ROOT" rev-parse HEAD)"; echo "model: $MODEL sha256 $ORIG_SHA"
  echo "server: serve.py --agents $AGENTS --agent-ctx $CTX"; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
  free -m; } > "$OUT/env_${CHUNK:-$SET}.txt" 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 5000 \
  >> "$OUT/gpu.csv" 2>/dev/null & SMI=$!
LOG="$PRIV/server_${CHUNK:-$SET}.log"
python3 "$BON/serve.py" --model "$MODEL" --agents "$AGENTS" --agent-ctx "$CTX" --port "$PORT" > "$LOG" 2>&1 & SP=$!
trap 'kill $SP $SMI 2>/dev/null; wait $SP 2>/dev/null' EXIT
ok=
for i in $(seq 1 600); do curl -sf "$URL/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
[ -z "$ok" ] && { echo "RESULT: FAIL (server did not start)"; tail -20 "$LOG"; exit 3; }
FAILS=0; T0=$(date +%s)
if [ "$SET" = calib ]; then
  python3 "$HERE/run_m1.py" calibrate --url "$URL" --private "$PRIV" --out "$OUT" --np "$AGENTS" > "$OUT/calib.txt" \
    || FAILS=$((FAILS + 1))
  ARMS=
fi
for arm in $ARMS; do
  echo "##### arm $arm $(date -u +%H:%M:%S)"
  python3 "$HERE/run_m1.py" run --url "$URL" --arm "$arm" --set "$SET" $CH --private "$PRIV" --out "$OUT" --np "$AGENTS" \
    || FAILS=$((FAILS + 1))
done
grep -E "Traceback|DIE|admission" "$LOG" | tail -3
echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "run: $OUT  part: ${CHUNK:-$SET}  minutes: $(( ($(date +%s) - T0) / 60 ))  max GPU temp: $(cut -d, -f5 "$OUT/gpu.csv" 2>/dev/null | sort -n | tail -1)"
[ "$SET" = calib ] && sed -n '/| Family/,$p' "$OUT/calib.txt"
python3 - "$OUT" $(echo " $ARMS " | sed 's/ S2x / S2 S2s S3 /') <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for arm in sys.argv[2:]:
    f = out / f"results_{arm}.jsonl"
    rs = [json.loads(l) for l in open(f)] if f.exists() else []
    c = [r.get("cost") or {} for r in rs]
    n = max(len(rs), 1)
    # health only (no accuracy until FINAL): counts, errors, hedges, cut replies, cost
    print(f"{arm}: {len(rs)} conversations, {sum(1 for r in rs if r.get('error'))} errors, "
          f"{sum(1 for r in rs if not r['parsed'])} without a final answer, {sum(x.get('cut', 0) for x in c)} cut at cap, "
          f"{sum(x.get('calls', 0) for x in c) / n:.2f} calls, {sum(x.get('completion_tokens', 0) for x in c) / n:.0f} tokens, "
          f"{sum(r.get('wall_s', 0) for r in rs) / n:.1f} s per conversation, {sum(x.get('tool_calls', 0) for x in c)} tool runs"
          + (f", S3 gate open {sum(1 for r in rs if r.get('s3_gate'))}" if arm == "S3" else ""))
PY
[ -n "${SMOKE:-}" ] && python3 "$HERE/run_m1.py" score11 --out "$OUT" --arms S0,S2,S2s,S3 --reps 200 >/dev/null \
  && echo "(smoke scores written to $OUT/SUMMARY.md: plumbing only, 5 questions, not a result)"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (out $OUT)"
