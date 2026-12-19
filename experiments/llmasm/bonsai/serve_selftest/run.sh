#!/bin/bash
# CPU-only self-test of serve.py (no GPU, no model): a synthetic tokenizer GGUF and a protocol emulator of
# bonsai_serve stand in for the engine. Checks tokenizer round trips, greedy/stream/stop/max_tokens,
# JSON-schema constrained decoding (greedy and sampled), thinking split, template. ~10 s.
# POLICY=1 (with AGENTS=2): + the scheduling contract (--agent-policy: fields, warm-state protection, cancel; client_policy.py).
# AGENTS=4: the same in throughput mode (serve.py --agents 4) + concurrent requests and continuation (client_agents.py).
# VISION=1: + image input (--mmproj with fake_embed.py, 64-row pool; client_vision.py) on a second server.
set -o pipefail
D="$(cd "$(dirname "$0")" && pwd)"; T=$(mktemp -d); PORT=${PORT:-8317}
python3 "$D/make_gguf.py" "$T/tiny.gguf" >/dev/null || exit 1
python3 "$D/template_tools.py" ${Q35_TEMPLATE:-} | grep -E '^(PASS|FAIL)' || exit 1
printf '#!/bin/bash\nexec python3 "%s/fake_engine.py" "$@"\n' "$D" > "$T/fake_serve"; chmod +x "$T/fake_serve"
BONSAI_SERVE_EXE="$T/fake_serve" python3 "$D/../serve.py" --model "$T/tiny.gguf" --ctx 4096 --max-body-mb 1 --port $PORT ${AGENTS:+--agents $AGENTS} ${POLICY:+--agent-policy} > "$T/server.log" 2>&1 & SP=$!
for i in $(seq 1 40); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.25; done
timeout 120 python3 "$D/client_test.py" $PORT | grep -E '^(PASS|FAIL|ALL|SOME)'; RC=$?
if [ -n "$AGENTS" ]; then timeout 120 python3 "$D/client_agents.py" $PORT | grep -E '^(PASS|FAIL|INFO|ALL|SOME)' || RC=1; fi
if [ -n "$POLICY" ]; then timeout 120 python3 "$D/client_policy.py" $PORT | grep -E '^(PASS|FAIL|INFO|ALL|SOME)' || RC=1; fi
kill $SP 2>/dev/null; wait $SP 2>/dev/null
if [ -n "$VISION" ]; then
    printf '#!/bin/bash\nexec python3 "%s/fake_embed.py" "$@"\n' "$D" > "$T/fake_embed"; chmod +x "$T/fake_embed"
    BONSAI_SERVE_EXE="$T/fake_serve" python3 "$D/../serve.py" --model "$T/tiny.gguf" --ctx 4096 --port $PORT --builtin-template \
        --mmproj "$T/tiny.gguf" --embed-bin "$T/fake_embed" --img-rows 64 > "$T/server_v.log" 2>&1 & SP=$!
    for i in $(seq 1 40); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.25; done
    timeout 120 python3 "$D/client_vision.py" $PORT | grep -E '^(PASS|FAIL|ALL|SOME)' || RC=1
    kill $SP 2>/dev/null; wait $SP 2>/dev/null
fi
 [ -n "$KEEP_LOG" ] && grep -E "disconnect|413" "$T/server.log"; rm -rf "$T"; exit $RC
