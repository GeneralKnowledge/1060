#!/bin/bash
# Step 3 on the laptop: Ternary-Bonsai (Qwen3.5, Q2_0) on the no-CUDA Pascal engine vs llama.cpp CUDA.
#   CHECK=1   last prompt token launch by launch (earlier ones build DeltaNet/conv/KV state), x after every
#             layer vs the fp32 NumPy reference; fails on NaN, >1% error or a different argmax (~2-5 min CPU)
#   default   generate NGEN tokens, print text, tok/s; then llama.cpp greedy ids + llama-bench tg128
#   SKIP_LLAMA=1 skips llama.cpp. MODEL=... picks the GGUF (default 9B Q2_0). No sudo, no downloads.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
PROMPT=${PROMPT:-"The capital of France is"}
NGEN=${NGEN:-64}
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
TOKENIZE=$(tool llama-tokenize); BENCH=$(tool llama-bench); SERVER=$(tool llama-server)
GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py 2>/dev/null | head -1)}; export GGUF_PY
echo "model: $MODEL"
nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw --format=csv,noheader
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$FORCE" ]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  echo "GPU busy (see above); rerun with FORCE=1 if that is fine"; exit 1; fi
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
[ -n "$TOKENIZE" ] && TOKS=$("$TOKENIZE" -m "$MODEL" -p "$PROMPT" --ids 2>/dev/null | tail -1 | tr -d '[] ')
[ -z "$TOKS" ] && { PROMPT="The capital of France is"; TOKS="760,6511,314,9338,369"; }
echo "prompt: \"$PROMPT\" -> $TOKS"
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
if [ -n "$CHECK" ]; then
  rm -f "$HERE/bonsai_dump.bin"
  BONSAI_DUMP="$HERE/bonsai_dump.bin" timeout 600 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 1 2>&1 | tr "\r" "\n" | tee "$HERE/bonsai_check.log"
  ERC=$?; [ $ERC = 0 ] || { echo "engine failed (exit $ERC; 124 = timeout)"; xid; exit 1; }
  [ -f "$HERE/bonsai_dump.bin" ] || { echo "engine stopped before dumping (see above)"; xid; exit 1; }
  GA=$(grep -o 'argmax [0-9]*; dumped' "$HERE/bonsai_check.log" | awk '{print $2}' | tr -d ';')
  ( cd "$HERE" && python3 check_layers.py "$MODEL" "$HERE/bonsai_dump.bin" "$TOKS" "$GA" ); RC=$?
  xid; exit $RC
fi
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" "$NGEN" 1024 2>&1 | tr "\r" "\n" > "$HERE/bonsai_run.log"
ERC=$?
grep -E 'layers|hadamard|uploaded in|pushbuffer|prompt|decode|generated|FAIL|nvp|DIE|error' "$HERE/bonsai_run.log"
xid
[ $ERC = 0 ] || { echo "engine failed (exit $ERC; 124 = timeout)"; exit 1; }
IDS=$(grep generated: "$HERE/bonsai_run.log" | sed 's/.*generated: //')
[ -n "$IDS" ] && { echo "=== our text ==="; python3 "$HERE/../pascal/detok.py" "$MODEL" "$IDS" | head -c 800; echo; }
[ -n "$SKIP_LLAMA" ] && exit 0
if [ -n "$SERVER" ]; then
  echo "=== llama.cpp greedy ids (same GGUF, CUDA) ==="
  "$SERVER" -m "$MODEL" -ngl 99 -np 1 -c 1024 --port 8188 --host 127.0.0.1 >/tmp/run_bonsai_server.log 2>&1 & SPID=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8188/health >/dev/null && break; sleep 1; done
  curl -s http://127.0.0.1:8188/completion -H 'Content-Type: application/json' \
    -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"n_probs\": 1}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print("ids:", ",".join(str(p["id"]) for p in r.get("completion_probabilities", []))); print("text:", repr(r.get("content")))' | tee "$HERE/llama_ids.log"
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  python3 - "$IDS" "$(grep '^ids:' "$HERE/llama_ids.log" | sed 's/ids: //')" <<'PY'
import sys
a, b = [s.split(",") for s in sys.argv[1:3]]
n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
print(f"same greedy tokens as llama.cpp for the first {n} of {min(len(a), len(b))}")
sys.exit(0 if a and len(a) == len(b) and n == len(a) else 1)
PY
  MRC=$?
fi
[ -n "$BENCH" ] && { echo "=== llama-bench tg128 (CUDA) ==="; "$BENCH" -m "$MODEL" -ngl 99 -p 0 -n 128 -r 2 2>/dev/null | grep -E 'model|tg128|---'; }
[ "${MRC:-0}" = 0 ] || { echo "MISMATCH with llama.cpp"; exit 1; }
