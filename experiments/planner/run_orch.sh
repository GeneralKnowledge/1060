#!/bin/bash
# Steps 2-4 first laptop test (thread "Build a 27B planner with 9B worker agents"): the orchestrator on a real task
# from our own code (serve.py's JSON-schema checker: json_enums, which the 9B alone failed twice), ~30 min:
#   9B serve.py --agents 4 (GPU) started FIRST, then the 27B llama-server (patched CPU build, -t 4 -ub 64 -c 8192);
#   fake self-check of the orchestrator; then orchestrator.py --task $TASK for up to MAX_S seconds (default 1200).
# Memory monitor + guard as in run_feas.sh. Out: experiments/planner/orch_runs/<time>/ (events.jsonl, summary.json,
# planner_conversation.json, final_json_constraint.py, run.log).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; BON="$HERE/../llmasm/bonsai"
MODEL27=${MODEL27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
MODEL9=${MODEL9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
BIN=${BIN:-$HOME/1060/backends/builds/prism-ptq1cpu/bin}
TASK=${TASK:-json_arrays}; MAX_S=${MAX_S:-1800}; AGENTS=${AGENTS:-2}; ACTX=${ACTX:-24576}
P27=8097; P9=8098
OUT="$HERE/orch_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; PH="$OUT/phase"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_orch.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) task $TASK max ${MAX_S}s out $OUT"
[ -x "$BIN/llama-server" ] || { echo "RESULT: FAIL (no patched build at $BIN: run run_cpukern.sh PARTS=build)"; exit 1; }
[ -f "$MODEL27" ] && [ -f "$MODEL9" ] || { echo "RESULT: FAIL (models)"; exit 1; }
python3 "$HERE/orchestrator.py" --task $TASK --fake --out "$OUT/fake" > "$OUT/fake.log" 2>&1; tail -1 "$OUT/fake.log"
grep -q "RESULT: PASS" "$OUT/fake.log" || { echo "RESULT: FAIL (self-check)"; exit 1; }
free -m | sed -n 2,3p
. "$BON/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
SP9=; SP27=; MONP=
cleanup() { [ -n "$SP27" ] && kill $SP27 2>/dev/null; [ -n "$SP9" ] && { pkill -TERM -P $SP9 2>/dev/null; kill $SP9 2>/dev/null; }
            [ -n "$MONP" ] && kill $MONP 2>/dev/null; sleep 2; }
trap cleanup EXIT
echo load > "$PH"
python3 "$HERE/feas_probe.py" mon --out "$OUT/mon.jsonl" --phase-file "$PH" --guard-mib 250 --guard-kill llama-server & MONP=$!
up() { for i in $(seq 1 1200); do curl -sf http://127.0.0.1:$1/health >/dev/null && return 0; kill -0 $2 2>/dev/null || return 1; sleep 0.5; done; return 1; }
for ctx in $ACTX 16384; do
  echo "[$(ts)] 9B: serve.py --agents $AGENTS --agent-ctx $ctx"
  python3 "$BON/serve.py" --model "$MODEL9" --profile off --agents $AGENTS --agent-ctx $ctx --port $P9 > "$OUT/server9.log" 2>&1 & SP9=$!
  up $P9 $SP9 && break
  echo "9B did not start at ctx $ctx:"; tail -4 "$OUT/server9.log"; SP9=
done
[ -n "$SP9" ] || { echo "RESULT: FAIL (9B server)"; exit 1; }
echo "[$(ts)] 9B up; 27B: llama-server -t 4 -ub 64 -c 8192"
"$BIN/llama-server" -m "$MODEL27" -ngl 0 -t 4 -ub 64 -c 8192 -np 1 --jinja --host 127.0.0.1 --port $P27 > "$OUT/server27.log" 2>&1 & SP27=$!
up $P27 $SP27 || { echo "RESULT: FAIL (27B server)"; tail -8 "$OUT/server27.log"; exit 1; }
echo "[$(ts)] both up"; free -m | sed -n 2,3p
echo run > "$PH"
python3 "$HERE/orchestrator.py" --task $TASK --planner-url http://127.0.0.1:$P27 --worker-url http://127.0.0.1:$P9 \
  --workers $AGENTS --max-s $MAX_S --out "$OUT" > "$OUT/orch.log" 2>&1
echo end > "$PH"
grep -E '"src": "27B"|"ev": "(EVIDENCE|TURN|CANCELLED|BADLINE)"' "$OUT/orch.log" | cut -c1-300 | tail -60
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
mon = [json.loads(l) for l in open(f"{out}/mon.jsonl") if l.strip()]
run = [r for r in mon if r["phase"] == "run"] or mon
print(f"memory during run: min MemAvailable {min(r['avail'] for r in run)} MiB, max swap {max(r['swap'] for r in run)} MiB, "
      f"major faults {run[-1]['pgmajfault'] - run[0]['pgmajfault']}, guard {'FIRED' if any(r.get('guard') for r in mon) else 'no'}")
s = json.load(open(f"{out}/summary.json"))
print("SUMMARY", json.dumps({k: v for k, v in s.items() if k != 'hidden_tail'}))
print("hidden tests tail:", s["hidden_tail"][-400:])
PY
echo "-- invalid worker replies (first 3, 200 chars each):"
python3 - "$OUT" <<'PY'
import json, glob, sys
n = 0
for f in sorted(glob.glob(f"{sys.argv[1]}/workers/*.json")):
    h = json.load(open(f))
    for i, m in enumerate(h):
        if m["role"] == "user" and m["content"].startswith("That was not one valid JSON action") and n < 3:
            print(f"  {f.rsplit('/', 1)[1]}: {h[i - 1]['content'][:200]!r} -> {m['content'][:80]!r}"); n += 1
PY
tail -1 "$OUT/orch.log"
echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; out $OUT"
