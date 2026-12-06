#!/bin/bash
# Reproduce and classify a cached-vs-cold mismatch of the server (e.g. run_serve's "interleaved conversations"):
# serve.py with an engine trace (BONSAI_SERVE_TRACE), the same request history as run_serve step 3
# (serve_compare collect --ours), then replay_trace.py replays the trace into a fresh engine and puts every
# cached-vs-cold difference through the near-tie rule (exact / near-tie / genuine). ~20 min with the default
# needles (NEEDLES="" ~8 min, but a different cache history from run_serve).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
CTX=${CTX:-32768}; NEEDLES=${NEEDLES-"4000 8000 15000 30000"}; PORT=${PORT:-8099}
OUT="$HERE/serve_runs/$(date -u +%Y%m%dT%H%MZ)-repro"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== reuse_repro.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || exit 1
PROF_ARG=$(python3 "$HERE/serve.py" --help 2>/dev/null | grep -q -- '--profile' && echo "--profile off")
BONSAI_SERVE_TRACE="$OUT/trace.txt" python3 "$HERE/serve.py" $PROF_ARG --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --port $PORT > "$OUT/serve.log" 2>&1 & SP=$!
for i in $(seq 1 720); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.5; done
(cd "$HERE" && timeout 2400 python3 serve_compare.py collect --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/ours.json" --ours --needles $NEEDLES) \
  | grep -E '^multi:' | sed 's/^/collect: /'
kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "trace: $(grep -c '^SEQ' "$OUT/trace.txt") requests"
(cd "$HERE" && timeout 3600 python3 replay_trace.py --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --trace "$OUT/trace.txt") 2>&1 | grep -vE '^  engine: \[nvp\]'
RC=${PIPESTATUS[0]}
echo "RESULT: $([ "$RC" = 0 ] && echo PASS || echo FAIL)   full log: $OUT/run.log"
exit $RC
