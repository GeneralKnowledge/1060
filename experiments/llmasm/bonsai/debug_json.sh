#!/bin/bash
# Quick look at GEN C on the GPU: one short greedy JSON request, the first 40 passes as serve.py sees them. ~2 min.
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
PORT=${PORT:-8099}; L=/tmp/debug_json_$$.log
source "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || exit 1
for g in 1 0; do
  BONSAI_JSON_GREEDY=$g BONSAI_JSON_DEBUG=40 python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --ctx 8192 --port $PORT > $L 2>&1 & SP=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
  echo "=== BONSAI_JSON_GREEDY=$g"
  curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Rate how risky it is to rewrite a JSON parser in assembly, as JSON with severity, ok and a reason."}],"temperature":0,"max_tokens":60,"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object","properties":{"severity":{"enum":[1,2,3,5,8]},"ok":{"type":"boolean"},"reason":{"type":"string","maxLength":300}},"required":["severity","ok","reason"]}}}}' | cut -c1-900
  echo; grep -E "json [CS] pass|Traceback|Error|ERR" $L | head -45
  kill $SP; wait $SP 2>/dev/null
  for i in $(seq 1 30); do pgrep -x bonsai_serve >/dev/null || break; sleep 1; done
done
rm -f $L
