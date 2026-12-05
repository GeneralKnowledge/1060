#!/bin/bash
# Step 2 on the laptop: Qwen3-0.6B Q8_0 on the no-CUDA Pascal path vs llama.cpp CUDA, same GGUF.
# Downloads Qwen3-0.6B-Q8_0.gguf (~640 MB) once. No sudo; nothing persists on the GPU.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf}
BIN=${LLAMA_BIN:-$(ls -d $HOME/1060/backends/builds/*/build/bin 2>/dev/null | while read d; do [ -x "$d/llama-bench" ] && [ -x "$d/llama-tokenize" ] && echo "$d"; done | head -1)}
GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py $HOME/1060/backends/src/*/gguf-py 2>/dev/null | head -1)}
export GGUF_PY
PROMPT=${PROMPT:-"Once upon a time, in a small village by the sea,"}
NGEN=${NGEN:-128}
echo "llama.cpp bin: $BIN"; echo "gguf-py: $GGUF_PY"
if [ ! -f "$MODEL" ]; then
  mkdir -p "$(dirname "$MODEL")"
  curl -L --fail -o "$MODEL.part" https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf && mv "$MODEL.part" "$MODEL"
fi
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,clocks.sm,clocks.mem,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_pascal" "$HERE/qwen3_pascal.c"
TOKS=$("$BIN/llama-tokenize" -m "$MODEL" -p "$PROMPT" --ids --log-disable 2>/dev/null | tail -1 | tr -d '[] ')
echo "prompt tokens: $TOKS"
echo "=== no-CUDA Pascal engine (3 runs) ==="
for i in 1 2 3; do
  timeout 300 "$HERE/qwen3_pascal" "$MODEL" "$HERE/qwen3_kernels.cubin" "$TOKS" "$NGEN" 1024 | tee "$HERE/qwen3_run$i.log" | grep -E 'layers|uploaded|pushbuffer|prompt|decode'
done
IDS=$(grep generated: "$HERE/qwen3_run1.log" | sed 's/.*generated: //')
echo "=== our text ==="
python3 "$HERE/detok.py" "$MODEL" "$IDS" | head -c 600; echo
echo "=== llama.cpp greedy text (CUDA, same GGUF) ==="
"$BIN/llama-simple" -m "$MODEL" -n 64 -ngl 99 "$PROMPT" 2>/dev/null | head -c 800; echo
echo "=== llama-bench tg$NGEN, CUDA, all layers on GPU ==="
"$BIN/llama-bench" -m "$MODEL" -ngl 99 -p 0 -n "$NGEN" -r 3 2>/dev/null | grep -E 'model|tg|---'
"$BIN/llama-bench" -m "$MODEL" -ngl 99 -p 0 -n "$NGEN" -r 3 -fa 1 2>/dev/null | grep -E 'tg'
journalctl -k -n 10 --no-pager 2>/dev/null | grep -i xid || echo "no Xid in the last kernel log lines"
