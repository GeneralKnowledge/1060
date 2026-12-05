#!/bin/bash
# Like-for-like decode benchmark: this engine vs llama.cpp CUDA (llama-server), same GGUF, same prompt
# token ids, same number of generated tokens, greedy, a warm-up run each, ROUNDS interleaved rounds
# of RUNS timed runs each. Load time is reported separately from steady-state decode.
# ~5 min with the defaults. No sudo, no downloads.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FAIL=0
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
NGEN=${NGEN:-128}; ROUNDS=${ROUNDS:-3}; RUNS=${RUNS:-3}; PORT=${PORT:-8189}
TOKS=${TOKS:-760,6511,314,9338,369}    # "The capital of France is"
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
SERVER=$(tool llama-server)
echo "model: $MODEL | prompt ids: $TOKS | gen $NGEN | $ROUNDS rounds x $RUNS timed runs (+1 warm-up) per engine"
echo "llama-server: $SERVER"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$FORCE" ]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  echo "GPU busy (see above); rerun with FORCE=1 if that is fine"; exit 1; fi
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
OURS=(); LLAMA=(); OUR_IDS=""; LLAMA_IDS=""
for r in $(seq 1 "$ROUNDS"); do
  echo "=== round $r: no-CUDA engine ==="
  BONSAI_REPEAT=$((RUNS + 1)) timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" "$NGEN" 1024 2>&1 | tr '\r' '\n' > "$HERE/bench_ours_$r.log"
  RC=$?; if [ $RC != 0 ]; then echo "ENGINE FAILED in round $r (exit $RC; 124 = timeout)"; tail -5 "$HERE/bench_ours_$r.log"; FAIL=1; fi
  grep -q 'token ids identical in every run' "$HERE/bench_ours_$r.log" || { echo "repeat runs did not reproduce the same tokens in round $r"; FAIL=1; }
  grep -E 'uploaded in|decode|runs, token|FAIL' "$HERE/bench_ours_$r.log"
  for v in $(grep -E 'run [0-9]+: decode' "$HERE/bench_ours_$r.log" | tail -n +2 | sed 's/.*(\([0-9.]*\) tok\/s.*/\1/'); do OURS+=("$v"); done
  OUR_IDS=$(grep generated: "$HERE/bench_ours_$r.log" | sed 's/.*generated: //')
  echo "=== round $r: llama.cpp CUDA (llama-server) ==="
  T0=$(date +%s.%N)
  "$SERVER" -m "$MODEL" -ngl 99 -np 1 -c 1024 --port $PORT --host 127.0.0.1 >"$HERE/bench_server_$r.log" 2>&1 & SPID=$!
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.5; done
  curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo "llama-server did not start in round $r"; tail -5 "$HERE/bench_server_$r.log"; kill $SPID 2>/dev/null; FAIL=1; continue; }
  echo "llama-server ready after $(echo "$(date +%s.%N) - $T0" | bc) s"
  for k in $(seq 0 "$RUNS"); do
    curl -sf http://127.0.0.1:$PORT/completion -H 'Content-Type: application/json' \
      -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"n_probs\": 1, \"ignore_eos\": true}" > /tmp/bench_llama.json
    V=$(python3 -c 'import json; r=json.load(open("/tmp/bench_llama.json")); t=r["timings"]; print("%.2f %d" % (t["predicted_per_second"], t["predicted_n"]))') || { echo "llama request $k failed"; FAIL=1; continue; }
    [ "${V#* }" = "$NGEN" ] || { echo "llama generated ${V#* } tokens, expected $NGEN"; FAIL=1; }
    echo "llama run $k: decode ${V#* } tokens: ${V%% *} tok/s$([ $k = 0 ] && echo ' (warm-up, not counted)')"
    [ "$k" != 0 ] && LLAMA+=("${V%% *}")
    LLAMA_IDS=$(python3 -c 'import json; r=json.load(open("/tmp/bench_llama.json")); print(",".join(str(p["id"]) for p in r.get("completion_probabilities", [])))')
  done
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
done
python3 - "${OURS[*]}" "${LLAMA[*]}" "$OUR_IDS" "$LLAMA_IDS" <<'PY'
import statistics, sys
o = [float(x) for x in sys.argv[1].split()]; l = [float(x) for x in sys.argv[2].split()]
def s(v): return f"median {statistics.median(v):.2f}, min {min(v):.2f}, max {max(v):.2f} (n={len(v)})" if v else "no data"
print("=== summary (steady-state decode tok/s, warm-ups excluded) ===")
print("no-CUDA engine :", s(o))
print("llama.cpp CUDA :", s(l))
if o and l: print(f"speed-up (medians): {statistics.median(o) / statistics.median(l):.2f}x")
a = [x for x in sys.argv[3].split(",") if x]; b = [x for x in sys.argv[4].split(",") if x]
n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
print(f"greedy tokens identical for the first {n} of {min(len(a), len(b))} (ours {len(a)}, llama.cpp {len(b)})")
ok = bool(o) and bool(l) and len(a) == len(b) and n == len(a) and len(a) > 0
sys.exit(0 if ok else 1)
PY
[ $? = 0 ] || { echo "token mismatch, incomplete output or missing timings"; FAIL=1; }
[ $FAIL = 0 ] && echo "BENCH OK" || { echo "BENCH FAILED"; exit 1; }
