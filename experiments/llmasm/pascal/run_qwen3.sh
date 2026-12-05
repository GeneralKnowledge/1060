#!/bin/bash
# Step 2 on the laptop: Qwen3-0.6B Q8_0 on the no-CUDA Pascal path vs llama.cpp CUDA, same GGUF.
# Downloads Qwen3-0.6B-Q8_0.gguf (~640 MB) once. No sudo; nothing persists on the GPU.

HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf}
# find each llama.cpp tool in any of our builds (the pinned build only has some targets)
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
BENCH=$(tool llama-bench); TOKENIZE=$(tool llama-tokenize); SIMPLE=$(tool llama-simple); COMPLETION=$(tool llama-completion); CLI=$(tool llama-cli)
GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py $HOME/1060/backends/src/*/gguf-py 2>/dev/null | head -1)}
export GGUF_PY
PROMPT=${PROMPT:-"Once upon a time, in a small village by the sea,"}
NGEN=${NGEN:-128}
echo "llama-bench: $BENCH | tokenize: $TOKENIZE | simple: $SIMPLE | completion: $COMPLETION | cli: $CLI"; echo "gguf-py: $GGUF_PY"
if [ ! -f "$MODEL" ]; then
  mkdir -p "$(dirname "$MODEL")"
  curl -L --fail -o "$MODEL.part" https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf && mv "$MODEL.part" "$MODEL"
fi
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,clocks.sm,clocks.mem,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_pascal" "$HERE/qwen3_pascal.c" -lm
if [ -n "$TOKENIZE" ]; then TOKS=$("$TOKENIZE" -m "$MODEL" -p "$PROMPT" --ids 2>/dev/null | tail -1 | tr -d '[] '); fi
if [ -z "$TOKS" ]; then PROMPT="Hello, world!"; TOKS="9707,11,1879,0"; echo "(no llama-tokenize: using the known ids of \"$PROMPT\")"; fi
echo "prompt tokens: $TOKS"
START=$(date +%s)
if [ -n "$UNIT" ]; then   # seconds: quantize kernels on a known vector, with and without L1 global caching
  for l1 in 1; do echo "=== UNIT, NVP_L1=$l1 ==="; NVP_L1=$l1 QWEN3_UNIT=1 timeout 60 "$HERE/qwen3_pascal" "$MODEL" "$HERE/qwen3_kernels.cubin" 1 | grep -vE '^\[qwen3\] [0-9]+ layers'; done
  journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -20 || true
  exit 0
fi
if [ -n "$CHECK" ]; then   # kernel-by-kernel check of the first token against NumPy
  echo "=== CHECK: dump every buffer after each launch of token 0, compare with NumPy ==="
  QWEN3_DUMP="$HERE/qwen3_dump.bin" timeout 600 "$HERE/qwen3_pascal" "$MODEL" "$HERE/qwen3_kernels.cubin" "$TOKS" 4 1024 | grep -E 'staging|uploaded|dumped|FAIL|nvp'
  python3 "$HERE/check_ref.py" "$MODEL" "$HERE/qwen3_dump.bin" "${TOKS%%,*}" 2>&1 | cut -c1-220
  journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -20 || true
  exit 0
fi
RUNS=${RUNS:-1}
echo "=== no-CUDA Pascal engine ($RUNS run(s)) ==="
for i in $(seq 1 "$RUNS"); do
  timeout 300 "$HERE/qwen3_pascal" "$MODEL" "$HERE/qwen3_kernels.cubin" "$TOKS" "$NGEN" 1024 | tee "$HERE/qwen3_run$i.log" | grep -E 'layers|staging|uploaded|pushbuffer|prompt|decode|FAIL|nvp'
done
IDS=$(grep generated: "$HERE/qwen3_run1.log" | sed 's/.*generated: //')
echo "=== our text ==="
python3 "$HERE/detok.py" "$MODEL" "$IDS" | head -c 600; echo
if [ -n "$REF" ]; then
  echo "=== fp32 NumPy greedy reference, first ${REF_N:-16} tokens (slow: ~5-10 s per token) ==="
  ( cd "$HERE" && python3 ref_generate.py "$MODEL" "$TOKS" "${REF_N:-16}" "$IDS" 2>&1 | tail -3 ) | tee "$HERE/ref_free.log"
  # teacher-forced: our engine and the reference read the same sequence (prompt + reference tokens)
  RIDS=$(grep 'reference ids:' "$HERE/ref_free.log" | sed 's/reference ids: //')
  SEQ="$TOKS,$RIDS"
  OURS=$("$HERE/qwen3_pascal" "$MODEL" "$HERE/qwen3_kernels.cubin" "$SEQ" 1 1024 | grep 'argmax per position' | sed 's/.*position: //')
  echo "=== teacher-forced comparison over $(echo "$SEQ" | tr ',' '\n' | wc -l) positions ==="
  ( cd "$HERE" && python3 ref_generate.py --forced "$MODEL" "$SEQ" "$OURS" 2>&1 | tail -25 )
fi
if [ -z "$SKIP_LLAMA" ]; then
echo "=== llama.cpp greedy text (CUDA, same GGUF) ==="
if [ -n "$SIMPLE" ]; then "$SIMPLE" -m "$MODEL" -n 64 -ngl 99 "$PROMPT" 2>/dev/null | head -c 800
elif [ -n "$COMPLETION" ]; then "$COMPLETION" -m "$MODEL" -n 64 -ngl 99 --temp 0 -no-cnv -p "$PROMPT" 2>/dev/null </dev/null | head -c 800
elif [ -n "$CLI" ]; then "$CLI" -m "$MODEL" -n 64 -ngl 99 --temp 0 -no-cnv -p "$PROMPT" 2>/dev/null </dev/null | head -c 800
else echo "(no llama-simple/completion/cli binary found)"; fi
echo "=== llama-bench tg$NGEN, CUDA, all layers on GPU ==="
"$BENCH" -m "$MODEL" -ngl 99 -p 0 -n "$NGEN" -r 3 2>/dev/null | grep -E 'model|tg|---'
"$BENCH" -m "$MODEL" -ngl 99 -p 0 -n "$NGEN" -r 3 -fa 1 2>/dev/null | grep -E 'tg'
fi
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -20 || true
echo "(Xid lines above, if any, are from this run only)"
