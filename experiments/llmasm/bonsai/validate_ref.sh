#!/bin/bash
# Step 3 gate: does the fp32 NumPy reference (ref_qwen35.py) produce the same greedy tokens as llama.cpp
# on a real Bonsai Q2_0 model? Only once it does do we write GPU kernels against it.
# A few minutes: llama-server for ~20 s on the GPU, then NumPy on the CPU. No downloads, no sudo.
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-4B-Q2_0.gguf}
[ -f "$MODEL" ] || MODEL=$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf
PROMPT=${PROMPT:-"The capital of France is"}
NGEN=${NGEN:-6}
PORT=${PORT:-8187}
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
SERVER=$(tool llama-server)
GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py $HOME/1060/backends/src/*/gguf-py 2>/dev/null | head -1)}
export GGUF_PY
echo "model: $MODEL"; echo "server: $SERVER"; echo "gguf-py: $GGUF_PY"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$FORCE" ]; then
  echo "GPU busy (see above); rerun with FORCE=1 if that is fine"; exit 1; fi
"$SERVER" -m "$MODEL" -ngl 99 -np 1 -c 512 --port $PORT --host 127.0.0.1 >/tmp/validate_ref_server.log 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo "server did not start:"; tail -20 /tmp/validate_ref_server.log; exit 1; }
TOKS=$(curl -s http://127.0.0.1:$PORT/tokenize -H 'Content-Type: application/json' \
  -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1], "add_special": True}))' "$PROMPT")" \
  | python3 -c 'import json,sys; print(",".join(str(t) for t in json.load(sys.stdin)["tokens"]))')
echo "prompt: \"$PROMPT\" -> $TOKS"
curl -s http://127.0.0.1:$PORT/completion -H 'Content-Type: application/json' \
  -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"n_probs\": 2, \"cache_prompt\": false, \"return_tokens\": true}" \
  > /tmp/validate_ref_llama.json
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; trap - EXIT
python3 - /tmp/validate_ref_llama.json <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("llama.cpp text:", repr(r.get("content")))
ids = []
for p in r.get("completion_probabilities", []):
    tops = p.get("top_logprobs") or p.get("probs") or []
    def lp(t): return t.get("logprob", t.get("prob"))
    gap = (lp(tops[0]) - lp(tops[1])) if len(tops) > 1 else float("nan")
    ids.append(p.get("id", tops[0].get("id") if tops else None))
    print(f"  llama {ids[-1]} (top-2 {'logprob' if 'logprob' in (tops[0] if tops else {}) else 'prob'} gap {gap:.3f})")
if not ids: ids = r.get("tokens", [])
print("llama ids:", ",".join(map(str, ids)))
PY
echo "=== fp32 NumPy reference (slow on CPU) ==="
( cd "$HERE" && /usr/bin/time -f "reference took %e s, max RSS %M KB" python3 ref_qwen35.py "$MODEL" "$TOKS" "$NGEN" 2>&1 | tail -$((NGEN + 4)) )
