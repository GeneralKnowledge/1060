#!/bin/bash
# Chunked prefill alongside decode (fused passes, BONSAI_AGENT_FUSE / AFUSE, opt-in): one bundled laptop run, ~10-15 min.
#   0  CPU self-tests (serve.py, scale_bench, fuse_bench against the protocol fakes)
#   1  build bonsai_serve
#   2  fuse_bench 8 agents x 8K: each prompt alone (reference), long-prompt joins while 4 agents generate with
#      separate vs fused passes (ids exact, running agents' tok/s during joins, joiner TTFT), a burst of 7 joins,
#      the default policy (speed, ids INFO), paged K/V + fused
# Env: MODEL, GEN (128), LONG_GEN (384). Log: fuse_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/fuse_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_fuse.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-tests"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null; ST=0
FAKE="python3 $HERE/serve_selftest/fake_agents.py"
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest serve.py: /' || ST=1
AGENTS=4 bash "$HERE/serve_selftest/run.sh" | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest serve.py --agents 4: /' || ST=1
python3 "$HERE/scale_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --engine "$FAKE" | grep RESULT | sed 's/^/selftest scale_bench: /' || ST=1
python3 "$HERE/fuse_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --long-gen 100 --paged --engine "$FAKE" | grep RESULT | sed 's/^/selftest fuse_bench: /' || ST=1
rm -rf "$T"; [ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. fuse_bench"
timeout 2400 python3 "$HERE/fuse_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --gen "${GEN:-128}" --long-gen "${LONG_GEN:-384}" --paged; RC=$?
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
