#!/bin/bash
# A group of agents sharing a system prompt joins at once (BONSAI_AGENT_FOLLOW / AFOLLOW): ~5-8 minutes.
#   0  CPU self-test (prefix_bench against the protocol fake)
#   1  build bonsai_serve
#   2  prefix_bench 16 agents x 3K (BONSAI_AGENT_CKPT=0, 1 prefix slot): alone reference, all at once computed by
#      each / following the first / prefix already saved; ids exact, wall, TTFT, tok/s
# Env: MODEL, GEN (64). Log: prefix_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/prefix_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_prefix.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
timeout 300 python3 "$HERE/prefix_bench.py" --model "$T/tiny.gguf" --agents 16 --gen 20 --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest prefix_bench: /' || { echo "RESULT: FAIL (self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. prefix_bench, 16 agents x 3K"
BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=1 timeout 1800 python3 "$HERE/prefix_bench.py" --model "$MODEL" --agents 16 --ctx 3072 --gen "${GEN:-64}"; RC=$?
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
