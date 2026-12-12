#!/usr/bin/env bash
# Start the assistant on the laptop for talking to it: the 9B (serve.py, ctx 8K) + the browser page.
# Needs the setup that run_mm.sh made once (~/mm-venv, ~/mm-models, a llama-mtmd-cli). Stop with Ctrl-C.
# Then on your own computer: ssh -N -L 8091:127.0.0.1:8091 red@<laptop>  and open http://localhost:8091
HERE="$(cd "$(dirname "$0")" && pwd)"; BONSAI="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
VENV=${VENV:-$HOME/mm-venv}; MD=${MM_MODELS:-$HOME/mm-models}; PORT=${PORT:-8099}; WEB_PORT=${WEB_PORT:-8091}
if [ -z "$VISION_BIN" ]; then
  for d in $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin $HOME/mm-llama.cpp/build/bin; do
    [ -x "$d/llama-mtmd-cli" ] && { VISION_BIN="$d/llama-mtmd-cli"; break; }; done
fi
[ -x "$VENV/bin/python" ] && [ -x "$VISION_BIN" ] || { echo "run experiments/multimodal/run_mm.sh once first (setup)"; exit 1; }
[ -x "$BONSAI/bonsai_serve" ] || gcc -O2 -Wall -Wno-unused-function -o "$BONSAI/bonsai_serve" "$BONSAI/bonsai_serve.c" -lm || exit 1
python3 "$BONSAI/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "${MM_CTX:-8192}" --port "$PORT" > /tmp/mm-serve.log 2>&1 & SPID=$!
trap 'kill $SPID 2>/dev/null' EXIT
echo "loading the 9B (~30 s; log /tmp/mm-serve.log)..."
for i in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; kill -0 $SPID 2>/dev/null || { tail /tmp/mm-serve.log; exit 1; }; sleep 1; done
MM_VISION_BIN="$VISION_BIN" MM_VISION_MODEL="$MD/SmolVLM-500M-Instruct-Q8_0.gguf" \
MM_VISION_MMPROJ="$MD/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf" MM_KOKORO_MODEL="$MD/kokoro-v1.0.int8.onnx" \
MM_KOKORO_VOICES="$MD/voices-v1.0.bin" MM_WHISPER_DIR="$MD/whisper" MM_SERVER="http://127.0.0.1:$PORT" \
  "$VENV/bin/python" -I "$HERE/web.py" --port "$WEB_PORT"
