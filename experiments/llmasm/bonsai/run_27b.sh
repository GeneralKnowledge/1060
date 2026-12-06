#!/bin/bash
# Ternary-Bonsai-2-27B PTQ1_0 fully on the GPU in the no-CUDA engine (hetero thread, "27B on the GPU").
#   default   generate NGEN tokens: load time, VRAM, decode tok/s, text; then the PrismML fork's llama-server
#             (-ngl 62, the E6 setting) greedy ids on the same prompt for comparison (SKIP_LLAMA=1 skips it)
#   CHECK=1   per-layer check of the last prompt token vs the fp32 NumPy reference (slow on the CPU: minutes)
# Loads ~5.4 GB from the HDD (1-2 min cold). Needs the GPU to itself (VRAM is nearly full). No sudo.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
PROMPT=${PROMPT:-"The capital of France is"}
NGEN=${NGEN:-32}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py 2>/dev/null | head -1)}; export GGUF_PY
echo "model: $MODEL"; echo "fork: ${FORK:-not found}"
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm,clocks.mem,power.draw --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
TOKS=""
[ -x "$FORK/llama-tokenize" ] && TOKS=$("$FORK/llama-tokenize" -m "$MODEL" -p "$PROMPT" --ids 2>/dev/null | tail -1 | tr -d '[] ')
[ -z "$TOKS" ] && { PROMPT="The capital of France is"; TOKS="760,6511,314,9338,369"; }
echo "prompt: \"$PROMPT\" -> $TOKS"
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
if [ -n "$CHECK" ]; then
  rm -f "$HERE/bonsai_dump.bin"
  BONSAI_DUMP="$HERE/bonsai_dump.bin" timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 1 2>&1 | tr "\r" "\n" | tee "$HERE/bonsai27_check.log" | grep -v "uploaded [0-9]*/"
  ERC=$?; [ $ERC = 0 ] || { echo "engine failed (exit $ERC; 124 = timeout)"; xid; exit 1; }
  [ -f "$HERE/bonsai_dump.bin" ] || { echo "engine stopped before dumping (see above)"; xid; exit 1; }
  GA=$(grep -o 'argmax [0-9]*; dumped' "$HERE/bonsai27_check.log" | awk '{print $2}' | tr -d ';')
  ( cd "$HERE" && python3 check_layers.py "$MODEL" "$HERE/bonsai_dump.bin" "$TOKS" "$GA" ); RC=$?
  xid; exit $RC
fi
( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > /tmp/run27b_vram.txt 2>/dev/null & VPID=$!
/usr/bin/time -v timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" "$NGEN" 1024 > "$HERE/bonsai27_run.log" 2> /tmp/run27b_time.txt
ERC=$?
kill $VPID 2>/dev/null
tr "\r" "\n" < "$HERE/bonsai27_run.log" | grep -E 'layers,|PTQ1|hadamard|uploaded in|pushbuffer|prompt|decode|generated|FAIL|nvp|DIE|error|arena|unsupported|missing'
echo "peak VRAM used (nvidia-smi, MiB): $(sort -n /tmp/run27b_vram.txt | tail -1)  of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
grep -E 'Maximum resident|Elapsed' /tmp/run27b_time.txt
xid
[ $ERC = 0 ] || { echo "engine failed (exit $ERC; 124 = timeout)"; exit 1; }
IDS=$(grep generated: "$HERE/bonsai27_run.log" | sed 's/.*generated: //')
[ -n "$IDS" ] && { echo "=== our text ==="; python3 "$HERE/../pascal/detok.py" "$MODEL" "$IDS" | head -c 800; echo; }
[ -n "$SKIP_LLAMA" ] && exit 0
if [ -x "$FORK/llama-server" ]; then
  echo "=== PrismML fork llama-server greedy ids (-ngl 62, same GGUF) ==="
  GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" -ngl 62 -fa 1 -np 1 -c 1024 --port 8189 --host 127.0.0.1 >/tmp/run27b_server.log 2>&1 & SPID=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:8189/health >/dev/null && break; sleep 1; done
  curl -s http://127.0.0.1:8189/completion -H 'Content-Type: application/json' \
    -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"n_probs\": 2, \"ignore_eos\": true}" > "$HERE/llama27_run.json"
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print("text:", repr(r.get("content"))); t=r.get("timings",{}); print("fork decode tok/s:", round(t.get("predicted_per_second",0),2))' "$HERE/llama27_run.json"
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  python3 "$HERE/compare_ids.py" "$IDS" "$HERE/llama27_run.json"
fi
