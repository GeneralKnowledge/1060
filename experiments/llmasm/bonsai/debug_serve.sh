#!/bin/bash
# ~3 min: isolates the sampled-path and checkpoint-reuse failures of run_serve.sh (serve_debug.py).
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}; MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || exit 1
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve
tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1]))
print(",".join(map(str, tok.encode(serve.render_fallback([{"role": "user", "content": "Write a short story about a lighthouse keeper who finds a girl and a one-eared dog on the beach."}], enable_thinking=False)))))' "$MODEL")
cd "$HERE" && BONSAI_SV_DEBUG=5 timeout 900 python3 serve_debug.py --model "$MODEL" --mtp "$MTP" --toks "$TOKS" 2>&1 | grep -v 'engine: \[nvp\]' | tee /tmp/debug_serve.log | grep -E 'RESULT|^==' ; echo "--- trace (paste back from here) ---"; grep -E '\[dbg\]|ids' /tmp/debug_serve.log | sed 's/  engine: //' | head -90
